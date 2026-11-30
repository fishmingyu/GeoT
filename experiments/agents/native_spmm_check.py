"""Source-side correctness and timing test supplied to the public KernelAgent."""
import sys
from pathlib import Path

import torch
import yaml

from kernel import kernel_function

sys.path.insert(0, "/source/tasks/products_spmm")
sys.path.insert(0, "/source/seed")
from ref import make_inputs, reference
from seed_kernel import launch as seed_launch


def elapsed(fn):
    for _ in range(3):
        fn()
    events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(9)]
    for start, stop in events:
        start.record()
        fn()
        stop.record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) for a,b in events)[len(events)//2]


def main():
    spec = yaml.safe_load(Path("/source/tasks/products_spmm/task.yaml").read_text())
    gen = torch.Generator(device="cuda").manual_seed(333)
    logs = []
    for shape in spec["shapes"]["full"]:
        inputs = make_inputs(shape,torch.float32,"cuda",gen)
        expected, = reference(inputs,shape)
        output = torch.full_like(expected, float("nan"))
        # The wrapper fills the supplied [N,F] output buffer completely.
        kernel_function(*inputs,output)
        torch.testing.assert_close(output,expected,atol=1e-4,rtol=1e-4)
        seed_ms = elapsed(lambda:seed_launch(inputs,(output,),shape))
        candidate_ms = elapsed(lambda:kernel_function(*inputs,output))
        from math import log
        logs.append(log(candidate_ms/seed_ms))
    from math import exp
    ratio = exp(sum(logs)/len(logs))
    print(f"Geometric-mean source latency relative to seed: {ratio:.4f}",flush=True)
    if ratio > 1.0:
        raise RuntimeError("source candidate slower than seed")


if __name__ == "__main__":
    main()
