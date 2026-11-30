"""Unit-routed sparse decode attention (segment-reduce summaries + gather attention)."""
from .kernels import reference_routed_attention, route_units, routed_decode_attention, unit_summaries

__all__ = ["unit_summaries", "route_units", "routed_decode_attention", "reference_routed_attention"]
