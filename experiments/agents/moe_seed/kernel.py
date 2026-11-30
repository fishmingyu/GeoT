"""Grouped expert projections for the full Qwen3.5-35B-A3B routed FFN."""
import triton
import triton.language as tl
from .packing import run_moe


@triton.jit
def _project(X,W,Order,Count,Start,Out,K:tl.constexpr,N:tl.constexpr,
             BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,UP:tl.constexpr):
    e,block,tile=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    count=tl.load(Count+e)
    if block*BM<count:
        m=block*BM+tl.arange(0,BM)
        start=tl.load(Start+e)
        assignment=tl.load(Order+start+m,m<count,0)
        if UP:
            src=assignment//8
            dest=start+m
        else:
            src=start+m
            dest=assignment
        n=tile*BN+tl.arange(0,BN)
        k=tl.arange(0,BK)
        acc=tl.full((BM,BN),0,tl.float32)
        for i in range(0,K,BK):
            lhs=tl.load(X+src[:,None]*K+i+k[None,:],(m<count)[:,None],0)
            rhs=tl.load(W+(e*N+n[:,None])*K+i+k[None,:],(n<N)[:,None],0)
            acc+=tl.dot(lhs,tl.trans(rhs))
        tl.store(Out+dest[:,None]*N+n[None,:],acc,(m<count)[:,None] & (n<N)[None,:])


def launch(inputs, outputs, shape):
    run_moe(inputs,outputs,shape,_project,16,64,64,4)
