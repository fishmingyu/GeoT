"""Full BF16 routed FFN baseline using two DeepGEMM masked expert projections."""
import math

import torch
import triton
import triton.language as tl

from experiments.agents.moe_seed.packing import _count
from geot.workloads.base import Variant


@triton.jit
def _scatter(X,Id,Slot,A,M:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    f=tl.program_id(1)*B+tl.arange(0,B)
    dst=tl.load(Id+r)*M+tl.load(Slot+r)
    tl.store(A+dst*2048+f,tl.load(X+(r//8)*2048+f))


@triton.jit
def _activation(Gate,Id,Slot,Y,M:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)
    f=tl.program_id(1)*B+tl.arange(0,B)
    dst=tl.load(Id+r)*M+tl.load(Slot+r)
    g=tl.load(Gate+dst*1024+f).to(tl.float32)
    u=tl.load(Gate+dst*1024+512+f).to(tl.float32)
    tl.store(Y+dst*512+f,g*tl.sigmoid(g)*u)


@triton.jit
def _gather(Y,Id,Slot,Weights,Out,M:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0)
    f=tl.program_id(1)*B+tl.arange(0,B)
    r=t*8+tl.arange(0,8)
    dst=tl.load(Id+r)*M+tl.load(Slot+r)
    data=tl.load(Y+dst[:,None]*2048+f[None,:]).to(tl.float32)
    w=tl.load(Weights+r)
    tl.store(Out+t*2048+f,tl.sum(data*w[:,None],0))


def build(inp):
    import deep_gemm
    gemm=deep_gemm.m_grouped_bf16_gemm_nt_masked
    x,w1,w2,ids,w=inp.hidden,inp.w1,inp.w2,inp.topk_ids,inp.topk_weights
    t=x.shape[0]
    if (x.shape[1],*w2.shape,ids.shape[1])!=(2048,256,2048,512,8):
        raise ValueError("expected the Qwen3.5 routed expert dimensions")
    e,rows=256,t*8
    # Each expert appears at most once per token. Reserve on this bound,
    # with padded row stride to support the masked tensor-core layouts.
    m=triton.cdiv(t,128)*128
    expected=max(1,math.ceil(rows/e))
    counts=torch.empty(e,device=x.device,dtype=torch.int32)
    slots=torch.empty(rows,device=x.device,dtype=torch.int32)
    a=torch.empty((e,m,2048),device=x.device,dtype=x.dtype)
    gate=torch.empty((e,m,1024),device=x.device,dtype=x.dtype)
    hidden=torch.empty((e,m,512),device=x.device,dtype=x.dtype)
    out=torch.empty_like(x)
    def run():
        counts.zero_()
        _count[(triton.cdiv(rows,128),)](ids,counts,slots,rows,128)
        _scatter[(rows,8)](x,ids,slots,a,m,256)
        gemm(a,w1,gate,counts,expected)
        _activation[(rows,2)](gate,ids,slots,hidden,m,256)
        # Input packing has finished, so its buffer can now receive the down projection.
        gemm(hidden,w2,a,counts,expected)
        _gather[(t,16)](a,ids,slots,w,out,m,128)
        return out
    return run


def variant():
    return Variant("deepgemm_bf16_masked",build,family="deepgemm")
