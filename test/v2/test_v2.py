"""Tests for the v2 tooling: metrics, set cover, traces, and every available variant.

    LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 pytest test/v2 -q
(the preload is only needed for FlashInfer's JIT ops in conda environments).
"""
import math

import numpy as np
import pytest
import torch

from geot.harness import metrics as M
from geot.harness.correctness import check_close
from geot.portfolio import greedy_cover, k_for_coverage
from geot.traces import attn_lengths as A
from geot.traces import graphs as G
from geot.traces import moe_routing as R

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


# ---------------------------------------------------------------- metrics
def test_gap_and_cover():
    inf = math.inf
    # 3 inputs x 3 variants; variant 0 best on inputs 0-1, variant 2 on input 2.
    T = np.array([[1.0, 2.0, 4.0],
                  [1.0, 1.5, 3.0],
                  [4.0, inf, 1.0]])
    oracle = M.oracle_times(T)
    assert np.allclose(oracle, [1.0, 1.0, 1.0])
    s0 = M.static_policy(T, 0)
    assert s0["gap"] == pytest.approx(4.0 ** (1 / 3) - 1)
    assert M.static_policy(T, 1)["fail_rate"] == pytest.approx(1 / 3)
    j, _ = M.best_static(T)
    assert j in (0, 2)
    assert M.coverage(T, [0]) == pytest.approx(2 / 3)
    assert M.coverage(T, [0, 2]) == 1.0
    steps = greedy_cover(T, k_max=3)
    assert steps[0].added == 0 and steps[1].added == 2
    assert k_for_coverage(steps, 0.95) == 2
    assert steps[-1].gap == pytest.approx(0.0)


def test_check_close():
    ref = torch.randn(64, 32)
    assert check_close(ref + 1e-6, ref).ok
    assert not check_close(ref + 1.0, ref).ok
    assert not check_close(ref[:10], ref).ok


# ---------------------------------------------------------------- traces
def test_graph_generators_are_csr():
    for g in [G.powerlaw_graph(2000, 8, 2.1), G.radius_graph(1500, 5.0, 0.08),
              G.bipartite_graph(2000, 500, 6)]:
        assert g.rowptr[0] == 0 and g.rowptr[-1] == g.nnz
        assert np.all(np.diff(g.rowptr) >= 0)
        assert g.col.max() < g.n_cols
    # radius graphs are near-regular, power-law graphs are not
    cv = lambda g: g.degrees().std() / g.degrees().mean()
    assert cv(G.radius_graph(4000, 5.0, 0.08)) < 0.5 < cv(G.powerlaw_graph(4000, 8, 2.1))


def test_synthetic_routing_distinct_and_skewed():
    ids = R.synthetic_routing(512, 64, 8, zipf_s=1.5, seed=0)
    assert ids.shape == (512, 8)
    assert all(len(set(r)) == 8 for r in ids)
    counts = np.bincount(ids.ravel(), minlength=64)
    assert counts.max() / counts.mean() > 2.0


def test_continuous_batching_steady_state():
    reqs = A.synthetic_requests("chat", 2000, seed=0)
    snaps = A.simulate_continuous_batching(reqs, max_batch=64)
    assert snaps and all(s.size == 64 for s in snaps)
    recs = A.records_from_requests(reqs, "chat", n_records=4, max_batch=64, batch_caps=(8, 64))
    assert [r.kv_lens.size for r in recs] == [8, 64, 8, 64]


# ---------------------------------------------------------------- workloads
def _assert_all_variants_correct(workload, records):
    from geot.harness.runner import run_workload
    df = run_workload(workload, records, warmup=1, reps=3, verbose=False)
    ran = df[df.status != "unsupported"]
    bad = ran[ran.status != "ok"]
    assert bad.empty, bad[["input_id", "variant", "status"]].to_string()
    assert len(ran) > 0


@cuda
def test_spmm_variants():
    from geot.workloads.spmm import SpMMWorkload, records
    gs = [G.powerlaw_graph(3000, 8, 2.1, seed=1), G.radius_graph(1500, 5.0, 0.08),
          G.bipartite_graph(2000, 700, 5)]
    _assert_all_variants_correct(SpMMWorkload(), records(gs, (32, 80)))


@cuda
@pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason="needs torch._grouped_mm")
def test_moe_variants():
    pytest.importorskip("vllm")
    from geot.workloads.moe_gemm import MoEWorkload
    recs = [R.MoERecord(f"t{T}", "syn", R.synthetic_routing(T, 16, 4, 1.0, seed=T), 16, 256, 128)
            for T in (1, 33, 300)]
    _assert_all_variants_correct(MoEWorkload(), recs)


@cuda
def test_decode_attn_variants():
    pytest.importorskip("flashinfer")
    from geot.workloads.decode_attn import DecodeAttnWorkload
    recs = [A.DecodeRecord("u", "t", np.full(16, 700)),
            A.DecodeRecord("skew", "t", np.array([9000] + [50] * 7))]
    _assert_all_variants_correct(DecodeAttnWorkload(), recs)


# ---------------------------------------------------------------- v2 additions
def test_history_requests():
    convs = [[("system", "s" * 40), ("user", "u" * 40), ("ai", "a" * 8), ("user", "o" * 400), ("ai", "b" * 4)]]
    reqs = A._history_requests(convs, None, {"ai"})
    # ~4 chars/token: prompt = everything before each model turn
    assert reqs == [(20, 2), (122, 1)]


def test_crystal_graph_is_near_regular():
    pytest.importorskip("ase")
    g = G.crystal_radius_graph("Cu", 4000, cutoff=5.0, rattle=0.05)
    d = g.degrees()
    assert d.std() / d.mean() < 0.1 and 35 < d.mean() < 55  # fcc Cu: ~43 neighbours within 5 A


def test_e1_drift_proxy():
    import importlib.util
    import pandas as pd
    spec = importlib.util.spec_from_file_location(
        "e1", __file__.replace("test/v2/test_v2.py", "experiments/e1_drift.py"))
    e1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e1)
    # variant "a" is best on source A, "b" on source B: tuning on A loses 2x on B.
    rows = []
    for i in range(4):
        rows += [{"input_id": f"A{i}", "source": "A", "variant": "a", "time_ms": 1.0},
                 {"input_id": f"A{i}", "source": "A", "variant": "b", "time_ms": 2.0},
                 {"input_id": f"B{i}", "source": "B", "variant": "a", "time_ms": 2.0},
                 {"input_id": f"B{i}", "source": "B", "variant": "b", "time_ms": 1.0}]
    r = e1.drift(pd.DataFrame(rows), "A", "B", k=1)
    assert r["static_variant_A"] == "a" and r["gap_A"] == pytest.approx(0.0)
    assert r["gap_B"] == pytest.approx(1.0) and r["gap_B_tuned"] == pytest.approx(0.0)
    assert r["drift"] == pytest.approx(1.0)


@cuda
@pytest.mark.skipif(not hasattr(torch, "_grouped_mm"), reason="needs torch._grouped_mm")
def test_moe_variants_capture_in_cuda_graphs():
    pytest.importorskip("vllm")
    from geot.harness.runner import run_workload
    from geot.workloads.moe_gemm import MoEWorkload
    recs = [R.MoERecord("t8", "syn", R.synthetic_routing(8, 16, 4, 1.0), 16, 256, 128)]
    df = run_workload(MoEWorkload(), recs, warmup=1, reps=3, verbose=False, cuda_graph="require")
    ran = df[df.status != "unsupported"]
    assert (ran.status == "ok").all(), ran[["variant", "status"]].to_string()
    assert (ran.timing_mode == "graph").all()


@cuda
def test_other_gpu_processes_excludes_self():
    import os
    from geot.harness.exclusive import other_gpu_processes, wait_for_exclusive
    torch.zeros(1, device="cuda")
    others = other_gpu_processes()
    assert os.getpid() not in others
    assert isinstance(wait_for_exclusive(max_wait_s=0), list)  # other processes may come and go


def test_roofline_models_and_fraction():
    from geot.harness.roofline import sol_fraction
    from geot.workloads import get_workload
    peaks = {"hbm_bytes_per_s": 2e12, "l2_bytes_per_s": 6e12, "bf16_flops": 5e14, "fp32_flops": 4e13}
    # memory-bound: 2 GB at 2 TB/s = 1 ms -> running in 2 ms is 50% of the ceiling
    assert sol_fraction({"dram_bytes": 2e9, "flops": 1e9}, 2.0, peaks, "bf16_flops") == pytest.approx(0.5)
    # compute-bound: 5e14 flops at 5e14 flop/s = 1 s
    assert sol_fraction({"dram_bytes": 1.0, "flops": 5e14}, 1000.0, peaks, "bf16_flops") == pytest.approx(1.0)
    # no-reuse ceiling: 12 GB through L2 at 6 TB/s = 2 ms
    m = {"dram_bytes": 2e9, "flops": 0.0, "l2_bytes": 12e9}
    assert sol_fraction(m, 4.0, peaks, "fp32_flops") == pytest.approx(0.25)
    assert sol_fraction(m, 4.0, peaks, "fp32_flops", reuse=False) == pytest.approx(0.5)
    spmm = get_workload("spmm").roofline({"feat_dim": 64, "nnz": 1000, "n_rows": 100, "n_cols": 100})
    assert spmm == {"dram_bytes": 1000 * 12 + 101 * 8 + 200 * 64 * 4, "flops": 2.0 * 1000 * 64,
                    "l2_bytes": 1000 * 64 * 4.0}
    moe = get_workload("moe").roofline({"assignments": 8, "active_experts": 8, "tokens": 1,
                                        "hidden": 2048, "intermediate": 512})
    assert moe["dram_bytes"] > 8 * 3 * 2048 * 512 * 2 and moe["flops"] == 2.0 * 8 * 3 * 2048 * 512
    attn = get_workload("attn").roofline({"kv_total": 1000, "batch": 2, "gqa_ratio": 8, "kv_heads": 2, "head_dim": 256})
    assert attn["dram_bytes"] == 1000 * 2 * 256 * 4 + 2 * 16 * 256 * 4


def test_gpu_lease_is_exclusive(tmp_path):
    import fcntl
    from geot.harness.exclusive import gpu_lease
    path = tmp_path / "gpu.lock"
    with gpu_lease(str(path)):
        with open(path, "a+") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(path, "a+") as other:  # released on exit
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with gpu_lease(None):  # disabled
        pass


@cuda
def test_bsr_tensor_core_spmm_on_spatially_ordered_graph():
    from geot.harness.runner import run_workload
    from geot.workloads.spmm import SpMMWorkload, bsr_fill, records
    g = G.spatial_order(G.radius_graph(3000, 5.0, 0.08, seed=2))
    assert bsr_fill(g, 16)[1] >= 0.05  # Morton order makes 16 x 16 blocks dense enough
    names = [f"tr_bsr{bs}_f{bf}" for bs in (16, 32) for bf in (32, 64)]
    df = run_workload(SpMMWorkload(), records([g], (48,)), variant_names=names, warmup=1, reps=3, verbose=False)
    ran = df[df.status != "unsupported"]
    assert len(ran) > 0 and (ran.status == "ok").all(), ran[["variant", "status"]].to_string()


@cuda
def test_rowblock_spmm_with_heavy_rows():
    from geot.harness.runner import run_workload
    from geot.workloads.spmm import SpMMWorkload, records
    rng = np.random.default_rng(3)
    # 4000 short rows plus two rows longer than the 512-nonzero heavy threshold
    row = np.concatenate([rng.integers(0, 4000, 20000), np.zeros(2000, int), np.full(700, 7)])
    col = rng.integers(0, 3000, row.size)
    g = G.from_coo("heavy_rows", "test", row, col, 4000, 3000)
    assert g.degrees().max() > 512
    names = [f"tr_rowblock_r{r}_k{k}_f{f}" for r, k in ((16, 8), (16, 16), (8, 16)) for f in (32, 64)]
    names += ["tr_rowblock_w4k_r16_k8_f32", "tr_rowblock_w4k_r16_k16_f32"]
    df = run_workload(SpMMWorkload(), records([g], (40, 64)), variant_names=names, warmup=1, reps=3, verbose=False)
    ran = df[df.status != "unsupported"]
    assert len(ran) > 0 and (ran.status == "ok").all(), ran[["variant", "status"]].to_string()


@cuda
def test_routed_decode_attention_matches_reference():
    from geot.routing import reference_routed_attention, route_units, routed_decode_attention, unit_summaries
    torch.manual_seed(0)
    for B, L, unit, n_sel, sink, recent in ((2, 2048, 4, 40, 64, 64), (1, 4096, 16, 9, 0, 0), (3, 1024, 64, 2, 32, 16)):
        k = torch.randn(B, L, 4, 256, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        q = torch.randn(B, 16, 256, device="cuda", dtype=torch.bfloat16)
        units = route_units(q, unit_summaries(k, unit), n_sel)
        out = routed_decode_attention(q, k, v, units, unit, sink=sink, recent=recent)
        ref = reference_routed_attention(q, k, v, units, unit, sink=sink, recent=recent)
        assert (out.float() - ref).abs().max().item() < 2e-2
