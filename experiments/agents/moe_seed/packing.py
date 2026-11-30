"""Shared routing, activation and combination for generated grouped GEMM implementations."""
import torch
import triton
import triton.language as tl


@triton.jit
def _count(Id, Count, Slot, R: tl.constexpr, B: tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    e=tl.load(Id+r,r<R,0)
    local=tl.atomic_add(Count+e,1,mask=r<R,sem="relaxed")
    tl.store(Slot+r,local,r<R)


@triton.jit
def _prefix(Count, Start):
    e=tl.arange(0,256)
    c=tl.load(Count+e)
    tl.store(Start+e,tl.cumsum(c,0)-c)


@triton.jit
def _order(Id, Slot, Start, Order, R: tl.constexpr, B: tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    e=tl.load(Id+r,r<R,0)
    pos=tl.load(Start+e)+tl.load(Slot+r,r<R,0)
    tl.store(Order+pos,r,r<R)


@triton.jit
def _activate(A,Hid,R:tl.constexpr, B:tl.constexpr):
    idx=tl.program_id(0)*B+tl.arange(0,B)
    row, f = idx//512,idx%512
    gate=tl.load(A+row*1024+f,row<R,0).to(tl.float32)
    up=tl.load(A+row*1024+512+f,row<R,0).to(tl.float32)
    tl.store(Hid+idx,gate*tl.sigmoid(gate)*up,row<R)


@triton.jit
def _combine(Y, Weights, Out, B:tl.constexpr):
    tok,f=tl.program_id(0),tl.program_id(1)*B+tl.arange(0,B)
    j=tl.arange(0,8)
    a=tl.load(Y+(tok*8+j[:,None])*2048+f[None,:]).to(tl.float32)
    w=tl.load(Weights+tok*8+j)
    tl.store(Out+tok*2048+f,tl.sum(a*w[:,None],0))


def run_moe(inputs, outputs, shape, project, bm, bn, bk, warps):
    x,w1,w2,ids,weights=inputs
    tokens=shape["T"]
    rows=tokens*8
    counts=torch.zeros((256,),device=x.device,dtype=torch.int32)
    starts=torch.empty_like(counts)
    slots=torch.empty((rows,),device=x.device,dtype=torch.int32)
    order=torch.empty_like(slots)
    _count[(triton.cdiv(rows,128),)](ids,counts,slots,rows,128)
    _prefix[(1,)](counts,starts)
    _order[(triton.cdiv(rows,128),)](ids,slots,starts,order,rows,128)
    gate=torch.empty((rows,1024),device=x.device,dtype=x.dtype)
    hidden=torch.empty((rows,512),device=x.device,dtype=x.dtype)
    y=torch.empty((rows,2048),device=x.device,dtype=x.dtype)
    # Bound a group's occupancy by its declared maximum across all experts.
    # Both source and deployment provide the same scalar metadata.
    blocks=triton.cdiv(shape["C"],bm)
    project[(256,blocks,triton.cdiv(1024,bn))](x,w1,order,counts,starts,gate,2048,1024,bm,bn,bk,True,num_warps=warps)
    _activate[(triton.cdiv(rows*512,256),)](gate,hidden,rows,256)
    project[(256,blocks,triton.cdiv(2048,bn))](hidden,w2,order,counts,starts,y,512,2048,bm,bn,bk,False,num_warps=warps)
    _combine[(tokens,16)](y,weights,outputs[0],128)
