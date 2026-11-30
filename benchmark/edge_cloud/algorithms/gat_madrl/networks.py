"""Shared message actors, one GAT round, shared solution actors and central Q."""
import torch
from torch import nn
from .physics import decode_physical


def mlp(in_dim, widths, out_dim, activation=None):
    layers=[]
    for width in widths:
        layers += [nn.Linear(in_dim, width), nn.ReLU()]
        in_dim=width
    layers.append(nn.Linear(in_dim, out_dim))
    if activation is not None: layers.append(activation)
    return nn.Sequential(*layers)


class CooperativeActor(nn.Module):
    def __init__(self, c):
        super().__init__(); self.c=c
        h=c.hidden; m=c.message_dim; e=c.feature_dim
        self.id_message=mlp(7,[h,h],m,nn.ReLU())
        self.uav_feature=mlp(3,[h,h],e,nn.ReLU())
        self.id_feature=mlp(m,[h,h],e,nn.ReLU())
        self.attention=mlp(2*e,[h,h],1)
        self.motion_head=mlp(2*e,[h,h,h],3,nn.Tanh())
        self.cpu_head=mlp(e,[h,h,h],1,nn.ReLU())
        self.offload_head=mlp(e,[h,h,h],1,nn.Sigmoid())
        # Avoid a dead all-zero ReLU allocation head on initialization.
        nn.init.constant_(self.cpu_head[-2].bias, .1)

    def forward(self, uav, ids, mask, noise_std=0.):
        if not torch.all(mask.sum(-1)>0): raise ValueError('Each graph needs at least one active ID')
        active=mask.unsqueeze(-1)
        uplink=self.id_message(ids)*active
        if noise_std:
            uplink=(uplink+noise_std*torch.randn_like(uplink)).clamp_min(0)*active
        features=torch.cat((self.uav_feature(uav).unsqueeze(1),self.id_feature(uplink)*active),1)
        b,n,e=features.shape
        pairs=torch.cat((features.unsqueeze(2).expand(-1,-1,n,-1),features.unsqueeze(1).expand(-1,n,-1,-1)),-1)
        scores=self.attention(pairs).squeeze(-1)
        all_mask=torch.cat((torch.ones_like(mask[:,:1]),mask),1)
        weights=scores.masked_fill(~all_mask[:,None,:],float('-inf')).softmax(-1)
        context=(weights@features)*all_mask.unsqueeze(-1)
        # One uplink followed by a downlink vector for each active ID (22)-(27).
        downlink=context[:,1:]
        if noise_std:
            downlink=(downlink+noise_std*torch.randn_like(downlink)).clamp_min(0)*active
        motion=(self.motion_head(torch.cat((context[:,0],downlink.sum(1)),-1))+1)/2
        raw_cpu=self.cpu_head(downlink).squeeze(-1)*mask
        fraction=self.offload_head(downlink).squeeze(-1)*mask
        if noise_std:
            motion=(motion+noise_std*torch.randn_like(motion)).clamp(0,1)
            raw_cpu=(raw_cpu+noise_std*torch.randn_like(raw_cpu)).clamp_min(0)*mask
            fraction=(fraction+noise_std*torch.randn_like(fraction)).clamp(0,1)*mask
        # Eq. (31), explicit uniform fallback for the undefined 0/0 case.
        total=raw_cpu.sum(-1,keepdim=True)
        shares=torch.where(total>1e-12,raw_cpu/total.clamp_min(1e-12),mask/mask.sum(-1,keepdim=True))
        physical=decode_physical(uav,ids,mask,motion,shares,fraction,self.c)
        # Global action contains both message and physical solution actions (21),(34).
        per_id=torch.cat((shares.unsqueeze(-1),physical['offload'].unsqueeze(-1),uplink,downlink),-1)*active
        vector=torch.cat((motion,per_id.flatten(1)),1)
        return dict(vector=vector,physical=physical,uplink=uplink,downlink=downlink,
                    weights=weights,motion=motion)


class CentralCritic(nn.Module):
    def __init__(self,c):
        super().__init__()
        state_dim=3+7*c.n_max
        action_dim=3+c.n_max*(2+c.message_dim+c.feature_dim)
        self.net=mlp(state_dim+action_dim,[512,256,128,64],1)

    def forward(self,uav,ids,mask,action):
        state=torch.cat((uav,(ids*mask.unsqueeze(-1)).flatten(1)),1)
        return self.net(torch.cat((state,action),1)).squeeze(-1)
