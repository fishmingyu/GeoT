"""v2 workloads: each defines records, reference, features and variants."""
from .base import Variant, Workload

__all__ = ["Variant", "Workload", "get_workload"]


def get_workload(name: str):
    if name == "spmm":
        from .spmm import SpMMWorkload
        return SpMMWorkload()
    if name in ("moe", "moe_gemm"):
        from .moe_gemm import MoEWorkload
        return MoEWorkload()
    if name in ("attn", "decode_attn"):
        from .decode_attn import DecodeAttnWorkload
        return DecodeAttnWorkload()
    raise KeyError(name)
