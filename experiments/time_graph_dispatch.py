"""Time native host dispatch with cached graph statistics or a fresh host CSR scan."""
import argparse
import ctypes
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

CPP = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
extern "C" __attribute__((noinline)) int choose(const double *x) { return TREE; }
__attribute__((noinline)) int scan(const int64_t *p, int64_t n, int64_t m, int f) {
    double ss = 0;
    int64_t empty = 0, max_degree = 0;
    for (int64_t i=0; i<n; ++i) {
        const int64_t d = p[i+1] - p[i];
        empty += (d == 0);
        max_degree = std::max(max_degree,d);
        ss += static_cast<double>(d)*d;
    }
    const double mean = static_cast<double>(p[n])/n;
    double x[] = {double(n),double(m),double(p[n]),double(f),mean,
                  mean ? std::sqrt(std::max(0.,ss/n-mean*mean))/mean : 0.,
                  mean ? max_degree/mean : 0.,double(empty)/n};
    return choose(x);
}
extern "C" double measure(const double *x, const int64_t *p, int count, int fresh, int *answer) {
    using clock = std::chrono::steady_clock;
    int j = 0;
    auto start = clock::now();
    for (int i=0; i<count; ++i) {
        asm volatile("" ::: "memory");
        j = fresh ? scan(p, int64_t(x[0]), int64_t(x[1]), int(x[3])) : choose(x);
        asm volatile("" : : "r"(j));
    }
    auto stop = clock::now();
    *answer = j;
    return std::chrono::duration<double,std::nano>(stop-start).count()/count;
}
"""


def run(args):
    policy = next(p for p in json.loads((args.analysis/"policies.json").read_text())
                  if p["fold"] == "products_transfer")
    # Compile our exported tree from the fitted model. Only indices and literal
    # thresholds from this run are emitted in the expression.
    root = Path(__file__).resolve().parents[1]
    import sys
    sys.path.insert(0, str(root))
    from experiments.analyze_graph_shift import panel, FEATURES
    from geot.portfolio.dispatch import fit_regret_tree
    raw = pd.read_csv(args.table)
    meta, times, names, _ = panel(raw)
    x = np.ascontiguousarray(meta[FEATURES].to_numpy())
    train = meta.index.get_indexer(policy["fit_ids"])
    subset = [names.index(n) for n in policy["portfolio"]]
    tree = fit_regret_tree(x[train],times[train],subset)
    if tree.cpp() != policy["cpp_tree"] or FEATURES != policy["features"]:
        raise ValueError("frozen tree does not match timings")
    graphs = json.loads(args.manifest.read_text())["graphs"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = folder/"selector.cpp"
        source.write_text(CPP.replace("TREE",tree.cpp()))
        binary = folder/"selector.so"
        subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC",str(source),"-o",str(binary)],check=True)
        dll = ctypes.CDLL(str(binary))
        dll.measure.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
                                np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS"),
                                ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
        dll.measure.restype = ctypes.c_double
        rows = []
        rng = np.random.default_rng(17)
        for idx in rng.permutation(len(graphs)):
            graph = graphs[idx]
            if graph["split"] == "fit":
                continue
            with np.load(args.manifest.parent/graph["path"]) as z:
                ptr = np.ascontiguousarray(z["rowptr"])
            for width in raw.feat_dim.unique():
                name = graph["name"] + f"_F{int(width)}"
                i = meta.index.get_loc(name)
                predicted = tree.choose(x[i])
                for fresh in (0,1):
                    count = 65536 if not fresh else max(12, 250000//len(ptr))
                    latencies = []
                    for _ in range(11):
                        answer = ctypes.c_int()
                        ns = dll.measure(x[i],ptr,count,fresh,ctypes.byref(answer))
                        if answer.value != predicted:
                            raise RuntimeError(f"native feature/selector mismatch on {name}")
                        latencies.append(ns)
                    median = np.median(latencies[1:])
                    rows.append(dict(input_id=name,source=graph["family"],fresh=bool(fresh),
                                     median_ns=median,picked=names[predicted],kernel_ms=times[i,predicted],
                                     frac=median/(1e6*times[i,predicted]),samples_ns=latencies[1:]))
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/"dispatch_cost.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    (args.out/"dispatch_host.json").write_text(json.dumps(dict(cpu=cpu,platform=platform.platform(),
        compiler=subprocess.check_output(["c++","--version"],text=True).splitlines()[0],flags=["-std=c++17","-O3","-shared","-fPIC"]),indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path("data/traces/graph_shift/manifest.json"))
    p.add_argument("--table",type=Path,default=Path("paper/evidence/graph_shift.csv.gz"))
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
