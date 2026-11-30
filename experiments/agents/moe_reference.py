"""Trusted standalone reference. The exporter attaches 256-expert routing fixtures."""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
import torch


@lru_cache(maxsize=64)
def fixture(key):
    path,digest=FIT[key]
    raw=Path(__file__).parent/path
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=digest:
        raise ValueError("router fixture changed")
    ids=np.load(raw,allow_pickle=False)
    flat=ids.ravel()
    groups=[(e,np.flatnonzero(flat==e)) for e in np.unique(flat)]
    return torch.from_numpy(ids),groups


@lru_cache(maxsize=64)
def device_groups(key,device):
    _,groups=fixture(key)
    tokens,maximum,_,_=key
    token_idx=np.zeros((256,maximum),dtype=np.int64)
    inverse=np.empty(tokens*8,dtype=np.int64)
    for expert,assignments in groups:
        token_idx[expert,:len(assignments)]=assignments//8
        inverse[assignments]=expert*maximum+np.arange(len(assignments))
    return torch.as_tensor(token_idx,device=device),torch.as_tensor(inverse,device=device)


def make_inputs(shape,dtype,device,generator,buffers=None):
    t=shape["T"]
    if buffers is None:
        buffers=(torch.empty((t,2048),device=device,dtype=dtype),
                 torch.empty((256,1024,2048),device=device,dtype=dtype),
                 torch.empty((256,2048,512),device=device,dtype=dtype),
                 torch.empty((t,8),device=device,dtype=torch.int32),
                 torch.empty((t,8),device=device,dtype=torch.float32))
    if torch.device(device).type!="meta":
        x,w1,w2,ids,w=buffers
        x.normal_(generator=generator)
        w1.normal_(std=2048**-.5,generator=generator)
        w2.normal_(std=512**-.5,generator=generator)
        key=tuple(shape[k] for k in ("T","C","A","S"))
        ids.copy_(fixture(key)[0])
        device_groups(key,str(x.device))
        w.uniform_(.1,1.1,generator=generator)
        w.div_(w.sum(dim=1,keepdim=True))
    return buffers


def reference(inputs,shape):
    x,w1,w2,ids,weights=inputs
    if x.is_meta:
        return (torch.empty_like(x),)
    token_idx,inverse=device_groups(tuple(shape[k] for k in ("T","C","A","S")),str(x.device))
    packed=x[token_idx].float()
    gate,up=torch.bmm(packed,w1.float().transpose(1,2)).chunk(2,dim=-1)
    h=torch.nn.functional.silu(gate)*up
    projection=torch.bmm(h,w2.float().transpose(1,2))
    per_assignment=projection.reshape(-1,2048)[inverse].reshape(shape["T"],8,2048)
    return ((per_assignment*weights[:,:,None]).sum(1).to(x.dtype),)
