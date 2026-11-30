"""Two-pass paged decode seed. Split context into independent online-softmax reductions."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, L, Pages, Tmp, W: tl.constexpr, NS: tl.constexpr,
             SPLIT: tl.constexpr, TILE: tl.constexpr):
    b, h, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d = tl.arange(0, 256)
    length = tl.load(L+b)
    q = tl.load(Q+(b*16+h)*256+d).to(tl.float32) * 0.0625
    numerator = tl.full((256,),0,tl.float32)
    scale = 0.0
    peak = -float("inf")
    for t in range(s*SPLIT, tl.minimum((s+1)*SPLIT,length), TILE):
        pos = t + tl.arange(0,TILE)
        valid = (pos < length) & (pos < (s+1)*SPLIT)
        page = tl.load(Pages+b*W+pos//16, valid, 0)
        base = ((page*16+pos%16)*2+h//8)*256
        k = tl.load(K+base[:,None]+d[None,:], valid[:,None], 0).to(tl.float32)
        v = tl.load(V+base[:,None]+d[None,:], valid[:,None], 0).to(tl.float32)
        score = tl.where(valid,tl.sum(k*q[None,:],1),-float("inf"))
        new_peak = tl.maximum(peak,tl.max(score,0))
        prob = tl.exp(score-new_peak)
        old_weight = tl.exp(peak-new_peak)
        numerator = numerator*old_weight + tl.sum(prob[:,None]*v,0)
        scale = scale*old_weight + tl.sum(prob,0)
        peak = new_peak
    base = ((b*16+h)*NS+s)*258
    tl.store(Tmp+base+d,numerator)
    tl.store(Tmp+base+256,tl.where(scale>0,peak,-float("inf")))
    tl.store(Tmp+base+257,scale)


@triton.jit
def _merge(Tmp, Out, NS: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.arange(0,BLOCK)
    d = tl.arange(0,256)
    base = (bh*NS+s)*258
    peak = tl.load(Tmp+base+256,s<NS,-float("inf"))
    denominator = tl.load(Tmp+base+257,s<NS,0)
    weight = tl.exp(peak-tl.max(peak,0))
    total = tl.sum(weight*denominator,0)
    partial = tl.load(Tmp+base[:,None]+d[None,:],(s<NS)[:,None],0)
    output = tl.sum(weight[:,None]*partial,0)/total
    tl.store(Out+bh*256+d,output)


def launch(inputs, outputs, shape):
    q, k, v, lens, pages = inputs
    b, w = shape["B"], shape["W"]
    split = 512
    count = triton.cdiv(w*16,split)
    tmp = torch.empty((b,16,count,258),device=q.device,dtype=torch.float32)
    _partial[(b,16,count)](q,k,v,lens,pages,tmp,w,count,split,32,num_warps=4)
    _merge[(b*16,)](tmp,outputs[0],count,triton.next_power_of_2(count),num_warps=4)
