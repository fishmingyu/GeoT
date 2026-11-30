import importlib
import os.path as osp
import warnings

import torch

from .index_scatter import index_scatter
from .gather_scatter import gather_scatter
from .gather_weight_scatter import gather_weight_scatter
from .mh_spmm import mh_spmm, mh_spmm_transposed
from .csr_gws import csr_gws
from .match_replace.format_transform import coo_to_csr

__version__ = '0.0.1'

# The CUDA extension is optional for the v2 tooling (harness / workloads /
# traces / portfolio), which only needs it for the GeoT CUDA baseline. The
# v1 ops above call torch.ops.geot.* lazily, so they still fail loudly if the
# extension is missing and one of them is actually used.
library = '_C'
spec = importlib.machinery.PathFinder().find_spec(library, [osp.dirname(__file__)])
HAS_C_EXT = spec is not None
if HAS_C_EXT:
    torch.ops.load_library(spec.origin)
else:
    warnings.warn(
        f"GeoT CUDA extension '{library}' not found in {osp.dirname(__file__)}; "
        "v1 ops (index_scatter, gather_scatter, ...) are unavailable. "
        "Build with `python setup.py build_ext --inplace`.",
        stacklevel=2,
    )

__all__ = [
    'index_scatter', 'gather_scatter', 'gather_weight_scatter', 'mh_spmm',
    'mh_spmm_transposed', 'csr_gws', 'coo_to_csr', 'HAS_C_EXT',
]
