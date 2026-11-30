# -*- coding: utf-8 -*-
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ValueNet(nn.Module):
    def __init__(self, global_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(global_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


class PriorityAwareActor(nn.Module):
    """DPTORA-style actor.

    It has (i) a dynamic-priority gate and (ii) candidate self-attention, so that
    offloading logits are conditioned on task urgency and resource competition.
    """
    def __init__(self, obs_dim=24, hidden_dim=128):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.cand_embed = nn.Sequential(nn.Linear(obs_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.priority_gate = nn.Sequential(nn.Linear(6, hidden_dim), nn.Sigmoid())
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, cand_obs):
        # cand_obs: [B,A,D] or [A,D]
        squeeze = False
        if cand_obs.dim() == 2:
            cand_obs = cand_obs.unsqueeze(0); squeeze=True
        x = self.cand_embed(cand_obs)
        pf = cand_obs[..., -6:].mean(dim=1)
        gate = self.priority_gate(pf).unsqueeze(1)
        x = x * (0.5 + gate)
        y, _ = self.attn(x, x, x, need_weights=False)
        logits = self.out(y).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads=4, dropout=0.05):
        super().__init__()
        self.heads = int(heads)
        self.out_dim = int(out_dim)
        assert out_dim % heads == 0
        self.dh = out_dim // heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dh))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh))
        self.leaky = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)

    def forward(self, x):
        # x: [B,N,F]
        B,N,_ = x.shape
        h = self.W(x).view(B,N,self.heads,self.dh).transpose(1,2)  # [B,H,N,D]
        e_src = (h * self.a_src.view(1,self.heads,1,self.dh)).sum(-1) # [B,H,N]
        e_dst = (h * self.a_dst.view(1,self.heads,1,self.dh)).sum(-1)
        e = self.leaky(e_src.unsqueeze(-1) + e_dst.unsqueeze(-2)) # [B,H,N,N]
        attn = torch.softmax(e, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, h)  # [B,H,N,D]
        return out.transpose(1,2).contiguous().view(B,N,self.out_dim)


class CooperativeGATActor(nn.Module):
    """Cooperative GAT-MADRL actor.

    The network encodes a task-server-cloud graph. It explicitly produces a
    message embedding and a solution head; destination logits are generated for
    server/cloud nodes. This is closer to cooperative MADRL than a plain MLP.
    """
    def __init__(self, node_dim=16, hidden_dim=96, heads=4):
        super().__init__()
        self.node_dim = int(node_dim); self.hidden_dim = int(hidden_dim); self.heads=int(heads)
        self.input = nn.Linear(node_dim, hidden_dim)
        self.gat1 = GraphAttentionLayer(hidden_dim, hidden_dim, heads=heads)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim, heads=heads)
        self.message_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.solution_head = nn.Sequential(nn.LayerNorm(hidden_dim*2), nn.ReLU(), nn.Linear(hidden_dim*2, 1))

    def forward(self, node_feats):
        # node_feats: [B,N,F] or [N,F]
        squeeze=False
        if node_feats.dim()==2:
            node_feats=node_feats.unsqueeze(0); squeeze=True
        x = F.relu(self.input(node_feats))
        x = F.relu(self.gat1(x))
        x = F.relu(self.gat2(x))
        task = x[:,0:1,:]
        dest = x[:,1:,:]
        msg = self.message_head(dest.mean(dim=1, keepdim=True))
        task_msg = task + msg
        query = task_msg.expand(-1, dest.size(1), -1)
        logits = self.solution_head(torch.cat([dest, query], dim=-1)).squeeze(-1)
        return logits.squeeze(0) if squeeze else logits
