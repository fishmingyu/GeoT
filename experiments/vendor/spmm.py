"""Prepared cuSPARSE descriptors, blocked ELL conversion and PyG fused sparse matmul."""
import ctypes as ct
import json
from pathlib import Path
from functools import lru_cache
import time

import numpy as np
import torch

from geot.workloads.base import Variant
from geot.workloads.spmm import SpMMWorkload


@lru_cache(maxsize=2)
def load(path):
    lib=ct.CDLL(str(path))
    p=ct.c_void_p
    lib.prepared_create.argtypes=[ct.c_int]*3+[ct.c_int64]*4+[p]*6
    lib.prepared_create.restype=p
    lib.prepared_run.argtypes=[p];lib.prepared_run.restype=ct.c_int
    lib.prepared_free.argtypes=[p];lib.prepared_free.restype=None
    lib.prepared_workspace.argtypes=[p];lib.prepared_workspace.restype=ct.c_size_t
    lib.prepared_error.restype=ct.c_char_p
    return lib


def ell_layout(graph,block):
    n,m=graph.n_rows,graph.n_cols
    nr,nc=(n+block-1)//block,(m+block-1)//block
    row=np.repeat(np.arange(n),np.diff(graph.rowptr))
    col=graph.col
    blocks,inverse=np.unique((row//block)*nc+col//block,return_inverse=True)
    br=blocks//nc
    sizes=np.bincount(br,minlength=nr)
    starts=np.cumsum(sizes)-sizes
    slots=np.arange(len(blocks))-starts[br]
    max_blocks=int(sizes.max())
    columns=np.full((nr,max_blocks),-1,dtype=np.int32)
    columns[br,slots]=blocks%nc
    width=max_blocks*block
    pos=row*width+slots[inverse]*block+col%block
    return nr*block,nc*block,width,columns,pos


class Prepared:
    def __init__(self,lib,inp,block,algorithm,wide=False):
        self.lib=lib
        self.plan=None
        self.x=inp.x
        self.input=inp.x
        self.wide=wide
        n,m=inp.n_rows,len(inp.x)
        dev=self.x.device
        self.vals=inp.val
        self.ptr=None
        if block:
            n,m,entries,columns,pos=ell_layout(inp.rec.graph,block)
            self.idx=torch.from_numpy(columns).to(dev)
            self.vals=torch.zeros(n*entries,device=dev,dtype=torch.float64 if wide else inp.val.dtype)
            self.vals.index_add_(0,torch.from_numpy(pos).to(dev),inp.val.to(self.vals.dtype))
            if wide or m!=len(self.x):
                self.x=torch.zeros((m,inp.feat_dim),device=dev,dtype=self.vals.dtype)
        else:
            self.idx=inp.col.int()
            self.ptr=inp.rowptr.int()
            entries=len(self.idx)
        self.full_out=self.x.new_empty((n,self.x.shape[1]))
        self.out=self.full_out[:inp.n_rows]
        self.output32=inp.x.new_empty(self.out.shape) if wide else self.out
        self.plan=lib.prepared_create(block,algorithm,int(wide),n,m,self.x.shape[1],entries,
                    self.ptr.data_ptr() if self.ptr is not None else None,
                    self.idx.data_ptr(),self.vals.data_ptr(),self.x.data_ptr(),self.full_out.data_ptr(),
                    torch.cuda.current_stream().cuda_stream)
        if not self.plan:
            raise RuntimeError(lib.prepared_error().decode())
        self.format_bytes=self.vals.nbytes+self.idx.nbytes+(self.ptr.nbytes if self.ptr is not None else 0)
        self.workspace_bytes=lib.prepared_workspace(self.plan)

    def __call__(self):
        if self.x is not self.input:
            self.x[:len(self.input)].copy_(self.input)
        if self.lib.prepared_run(self.plan):
            raise RuntimeError(self.lib.prepared_error().decode())
        if self.wide:
            self.output32.copy_(self.out)
        return self.output32

    def __del__(self):
        if self.plan:
            self.lib.prepared_free(self.plan)


class VendorSpMM(SpMMWorkload):
    def __init__(self,lib,include_library=False):
        self.include_library=include_library
        self.lib=load(lib)
        self.setup={}

    def variants(self):
        base=next(v for v in super().variants() if v.name=="cusparse_csr")
        if self.include_library:
            initial=Path(__file__).resolve().parents[2]/"paper/evidence/graph_protocol.json"
            accepted=set(json.loads(initial.read_text())["candidates"])
            accepted.add("torch_scatter_segment_csr")
            accepted.update(f"tr_bsr{b}_f{f}" for b in (16,32) for f in (32,64,128))
            result=[v for v in super().variants() if v.name in accepted]
            if {v.name for v in result}!=accepted:
                raise ValueError("missing a registered graph baseline")
        else:
            result=[base]
        for block,algorithm,label,wide in [(0,4,"csr_alg1",False),(0,6,"csr_alg2",False),
                                      (8,13,"ell8",False),(16,13,"ell16",False),
                                      (8,13,"ell8_fp64",True),(16,13,"ell16_fp64",True)]:
            def build(inp,block=block,algorithm=algorithm,label=label,wide=wide):
                torch.cuda.synchronize()
                t=time.perf_counter()
                fn=Prepared(self.lib,inp,block,algorithm,wide)
                torch.cuda.synchronize()
                self.setup[label]=dict(setup_ms=(time.perf_counter()-t)*1000,format_bytes=fn.format_bytes,
                                       workspace_bytes=fn.workspace_bytes)
                return fn
            result.append(Variant(label,build,family="cusparse_prepared"))
        def pyg(inp):
            from torch_sparse import SparseTensor
            a=SparseTensor(rowptr=inp.rowptr,col=inp.col,value=inp.val,sparse_sizes=(inp.n_rows,len(inp.x)),
                           is_sorted=True,trust_data=True)
            return lambda:a.matmul(inp.x)
        result.append(Variant("torch_sparse_matmul",pyg,family="pyg",requires=("torch_sparse",)))
        return result
