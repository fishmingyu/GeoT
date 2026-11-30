"""Load source-selected SpMM implementations from a frozen, hash-checked manifest."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

from geot.workloads.base import Variant
from geot.workloads.spmm import SpMMWorkload


class FrozenSpMM(SpMMWorkload):
    def __init__(self, manifest, candidate=None):
        spec = json.loads(manifest.read_text())
        self.generated = []
        for entry in spec["candidates"]:
            if candidate and entry["name"] != candidate:
                continue
            artifact = manifest.parent / entry["path"]
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"frozen kernel changed: {artifact}")
            module_name = "geot_frozen_" + digest
            loader = importlib.util.spec_from_file_location(module_name, artifact)
            module = importlib.util.module_from_spec(loader)
            sys.modules[module_name] = module
            loader.loader.exec_module(module)
            self.generated.append(self._variant(entry["name"], module.launch))

    @staticmethod
    def _variant(name, launch):
        def build(inp):
            inputs = (inp.rowptr, inp.row, inp.col, inp.val, inp.x)
            shape = dict(N=inp.n_rows, M=inp.x.shape[0], E=inp.col.numel(), F=inp.feat_dim)
            out = torch.full((inp.n_rows, inp.feat_dim), float("nan"), device=inp.x.device)
            outputs = (out,)

            def run():
                launch(inputs, outputs, shape)
                return out

            return run
        return Variant(name, build, family="source_agent")

    def variants(self):
        return super().variants() + self.generated
