"""Trusted paged-decode source task. Exporter appends only the fit KV length vectors."""
import torch


def make_inputs(shape, dtype, device, generator, buffers=None):
    b,p,w = (shape[k] for k in ("B","P","W"))
    if buffers is None:
        buffers = (torch.empty((b,16,256),dtype=dtype,device=device),
                   torch.empty((p,16,2,256),dtype=dtype,device=device),
                   torch.empty((p,16,2,256),dtype=dtype,device=device),
                   torch.empty(b,dtype=torch.int32,device=device),
                   torch.empty((b,w),dtype=torch.int32,device=device))
    if torch.device(device).type == "meta":
        return buffers
    q,k,v,lens,pages=buffers
    for tensor in (q,k,v):
        tensor.normal_(generator=generator)
    lengths=FIT[(b,p,w)]
    lens.copy_(torch.tensor(lengths,dtype=torch.int32))
    perm=torch.randperm(p,device=device,generator=generator,dtype=torch.int32)
    pages.zero_()
    offset=0
    for i,length in enumerate(lengths):
        n=(length+15)//16
        pages[i,:n].copy_(perm[offset:offset+n])
        offset+=n
    return buffers


def reference(inputs, shape):
    q,k,v,lens,pages = inputs
    if q.is_meta:
        return (torch.empty_like(q),)
    out=torch.empty_like(q)
    lengths = FIT[tuple(shape[k] for k in ("B","P","W"))]
    for b,length in enumerate(lengths):
        ids=pages[b,:(length+15)//16].long()
        keys=k[ids].reshape(-1,2,256)[:length].float()
        vals=v[ids].reshape(-1,2,256)[:length].float()
        logits=torch.einsum("hgd,lhd->hgl",q[b].float().reshape(2,8,256),keys)*0.0625
        out[b]=torch.einsum("hgl,lhd->hgd",logits.softmax(-1),vals).reshape(16,256)
    return (out,)
