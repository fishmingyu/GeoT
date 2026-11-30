# Load the system libstdc++ before torch so FlashInfer's JIT-built ops (compiled
# by the system g++) resolve GLIBCXX symbols missing from conda's copy.
import ctypes
import os

_SYS_STDCXX = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(_SYS_STDCXX):
    try:
        ctypes.CDLL(_SYS_STDCXX, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass
