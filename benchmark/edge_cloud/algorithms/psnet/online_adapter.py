"""Inference-only, disclosed environment adapter for the reproduced PSNET core.
No optimizer, backward, private simulator or objective evaluation is used here.
"""
from __future__ import annotations
from types import SimpleNamespace
from pathlib import Path
import hashlib
import numpy as np
import torch
from .actor import ActorNet
from .handler import Handler

ADAPTER_VERSION='psnet-arrived-original-features-firstfit-v1'
WEIGHT_FORMAT='psnet-supplied-original-batch-v1'

def parameter_hash(actors):
    h=hashlib.sha256()
    for actor in actors:
        for name,tensor in sorted(actor.state_dict().items()):
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class PSNETAlignedPolicy:
    def __init__(self, config, checkpoint=None, verification_only=False, seed=None, decode='sampling'):
        if not verification_only:
            raise ValueError('PSNET alignment v1 is inference verification only. Use verify_psnet_alignment.py; formal training/freeze has not been completed.')
        if decode not in ('sampling','greedy'):raise ValueError('Unsupported decode')
        self.cfg=config;self.seed=config.seed if seed is None else int(seed)
        self.verification_only=True;self.training=False;self.trace=[]
        self.checkpoint_dataset=None
        self.source=dict(kind='fixed_random_initialization',seed=self.seed)
        arch=dict(batch=1,task_n=0,embed=128,hidden=128,init_min=-.08,init_max=.08,clip_logits=10,
                  softmax_T=1.,n_glimpse=1,n_process=3,decode_type=decode,delay=config.network_delay)
        state=None
        if checkpoint:
            path=Path(checkpoint);state=torch.load(path,map_location='cpu',weights_only=True)
            if state.get('format')!=WEIGHT_FORMAT:raise ValueError('Expected reproduction-v1 checkpoint; old pilot .pt is incompatible')
            original=state['config']
            for k in ('embed','hidden','init_min','init_max','clip_logits','softmax_T','n_glimpse','n_process'):
                arch[k]=original[k]
            if arch['embed']!=128 or arch['hidden']!=128:raise ValueError('Expected restored original 128-dimensional architecture')
            self.checkpoint_dataset=state['dataset']
            self.source=dict(kind='reproduction_checkpoint_for_verification_only',path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),dataset=state['dataset'])
        self.network_config=SimpleNamespace(**arch)
        # Isolate model initialization and sampling from global training/other policy RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.actors=[ActorNet(self.network_config) for _ in range(2)]
            if state:
                self.actors[0].load_state_dict(state['actor']);self.actors[1].load_state_dict(state['actor2'])
            self.rng_state=torch.get_rng_state().clone()
        for a in self.actors:
            a.eval()
            for p in a.parameters():p.requires_grad_(False)
        self.initial_parameter_hash=parameter_hash(self.actors)
        self.contract=dict(version=ADAPTER_VERSION,decode=decode,inputs='all arrived pending tasks; sorted by arrival,id; no 32-task truncation',
            features='resources unchanged; abs(arrival-last_pending_arrival), duration unchanged; no time_scale normalization',
            core='original dual pointers, np.argsort rank sum, edge if actor1 rank <= actor2 rank',
            placement='first feasible fully-observed edge by index; reserve same-batch resources; otherwise wait',
            fallback='cloud preference when cloud disabled -> edge/wait; task fitting no edge at all -> cloud if enabled',
            execution='simenv.Environment only',metrics='simenv.metrics and independent step5_audit',
            decision_timing='existing Environment event/control ticks; no artificial waiting window',
            weights=self.source,formal_experiment_ready=False,training_performed=False)

    def decide(self,obs):
        tasks=sorted(obs['pending'],key=lambda r:(r['arrival'],r['id']))
        if not tasks:return []
        if len({r['id'] for r in tasks})!=len(tasks):raise ValueError('Duplicate pending IDs')
        if any(r['arrival']>obs['time']+1e-9 for r in tasks):raise ValueError('Future task supplied to PSNET')
        raw=np.asarray([r['resources']+[r['arrival'],r['duration']] for r in tasks],dtype=np.float64)
        if raw.shape!=(len(tasks),6) or not np.isfinite(raw).all():raise ValueError('Invalid six-feature pending input')
        raw[:,4]=np.abs(raw[:,4]-raw[-1,4])
        x=torch.as_tensor(raw,dtype=torch.float32).unsqueeze(0)
        with torch.random.fork_rng(devices=[]),torch.inference_mode():
            torch.set_rng_state(self.rng_state)
            outputs=[a(x,torch.device('cpu')) for a in self.actors]
            self.rng_state=torch.get_rng_state().clone()
        sequences=[o[0][0].tolist() for o in outputs]
        for seq in sequences:
            if sorted(seq)!=list(range(len(tasks))):raise RuntimeError('Invalid pointer permutation')
        # Delegate fusion to the restored original function; never call its private reward simulator.
        order=Handler(self.network_config).score_handler([sequences[0]],[sequences[1]])[0]
        ranks=[np.argsort(s) for s in sequences]
        usage=np.array(obs['usage'],dtype=float,copy=True);capacity=np.asarray(obs['capacity'],dtype=float)
        valid=np.asarray(obs['valid'],dtype=bool);actions=[];details=[]
        for idx in order:
            r=tasks[idx];need=np.asarray(r['resources'],dtype=float)
            prefer_edge=bool(ranks[0][idx]<=ranks[1][idx])
            fits_ever=bool(np.any(np.all(need<=capacity+1e-9,axis=1)))
            if not prefer_edge and obs['cloud_enabled']:
                target='cloud';reason='original_cloud_preference'
            elif not fits_ever and obs['cloud_enabled']:
                target='cloud';reason='no_edge_can_ever_fit'
            else:
                possible=np.flatnonzero(np.all(valid,axis=1)&np.all(usage+need<=capacity+1e-9,axis=1))
                target=int(possible[0]) if len(possible) else None
                reason=('edge_first_fit' if prefer_edge else 'cloud_disabled_edge_first_fit') if target is not None else 'wait_for_feasible_edge'
                if target is not None:usage[target]+=need
            actions.append((int(r['id']),target))
            details.append(dict(task_id=int(r['id']),prefer_edge=prefer_edge,target=target,reason=reason))
        self.trace.append(dict(time=float(obs['time']),pending_ids=[int(r['id']) for r in tasks],
            pending_arrivals=[float(r['arrival']) for r in tasks],input_features=raw.tolist(),
            actor1_permutation=sequences[0],actor2_permutation=sequences[1],final_order=order,placements=details))
        return actions

class TrainedPSNETPolicy(PSNETAlignedPolicy):
    """加载已训练的公共在线环境 PSNET 权重，仅用于推理。"""

    def __init__(self, config, checkpoint=None, seed=None, dataset=None):
        if checkpoint is None:
            raise ValueError("PSNET requires an explicit trained checkpoint")

        path = Path(checkpoint).resolve()
        state = torch.load(path, map_location="cpu", weights_only=True)

        if state.get("format") != "psnet-common-online-v2":
            raise ValueError("Expected psnet-common-online-v2 checkpoint")

        if state.get("environment_signature") != config.signature():
            raise ValueError("PSNET checkpoint/environment mismatch")

        checkpoint_dataset = state.get("dataset")
        if not checkpoint_dataset:
            raise ValueError("PSNET checkpoint has no dataset metadata")
        if dataset is not None and checkpoint_dataset != dataset:
            raise ValueError("PSNET checkpoint dataset mismatch")

        # 与训练端 OnlinePSNET 使用相同的网络初始化与解码方式。
        super().__init__(
            config,
            verification_only=True,
            seed=config.seed if seed is None else seed,
            decode="sampling",
        )

        self.actors[0].load_state_dict(state["actor"], strict=True)
        self.actors[1].load_state_dict(state["actor2"], strict=True)

        for actor in self.actors:
            actor.eval()
            for parameter in actor.parameters():
                parameter.requires_grad_(False)

        self.checkpoint_dataset = checkpoint_dataset
        self.initial_parameter_hash = parameter_hash(self.actors)
        self.source = {
            "kind": "common_online_trained_checkpoint",
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "dataset": checkpoint_dataset,
        }
        self.verification_only = False
        self.training = False
        self.contract.update(
            weights=self.source,
            training_performed=True,
            formal_experiment_ready=False,
        )