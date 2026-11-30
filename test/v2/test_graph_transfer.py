import gzip

import numpy as np
import pandas as pd
import pytest
import torch

from geot.harness.metrics import coverage, static_policy
from geot.harness.correctness import check_close
from geot.harness.runner import to_matrix
from geot.portfolio import greedy_cover
from geot.portfolio.dispatch import fit_regret_tree
from geot.traces.measured_graphs import foreign_key_graph, molecular_batch, product_blocks
from geot.traces.attn_lengths import simulate_continuous_batching


@pytest.mark.parametrize("bad", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_reference_cannot_validate_a_candidate(bad):
    chk = check_close(torch.tensor([1.0]), torch.tensor([bad]))
    assert not chk.ok and chk.msg == "non-finite reference"


def test_invalid_timing_is_never_an_oracle_winner():
    table = pd.DataFrame({"input_id": ["bad", "bad", "ok", "ok"], "variant": ["a", "b"]*2,
                          "time_ms": [0, 1, -1, 2], "status": ["ok", "wrong", "ok", "ok"],
                          "correct": [True, False, True, True]})
    t, ids, names = to_matrix(table)
    assert ids == ["bad", "ok"] and names == ["a", "b"]
    assert np.isinf(t[0]).all()
    assert coverage(t, [0, 1]) == .5
    assert greedy_cover(t)[-1].coverage == .5
    assert static_policy(t, 1)["fail_rate"] == .5
    with pytest.raises(ValueError):
        to_matrix(pd.concat([table, table.iloc[:1]]))


def test_tree_split_minimizes_regret_with_correctness_priority():
    x = np.array([0, 1, 2, 3, 4, 5]).reshape(-1, 1)
    t = np.array([[1, 1.01], [1, 1.01], [10, 1], [1, np.inf], [1, 9], [1, 9]])
    tree = fit_regret_tree(x, t, [0, 1], max_depth=1, min_leaf=2)
    assert [tree.choose(row) for row in x] == [1, 1, 1, 0, 0, 0]
    assert tree.feature == 0 and tree.cpp().count("?") == 1


def test_product_blocks_match_official_inverse_edge_convention(tmp_path):
    n = 4
    for key, data in [("num-node-list", str(n)), ("edge", "0,1\n0,2\n2,1\n0,1\n")]:
        with gzip.open(tmp_path / (key + ".csv.gz"), "wt") as f:
            f.write(data)
    expected = np.eye(n, dtype=bool)
    for a, b in [(0, 1), (0, 2), (2, 1)]:
        expected[a, b] = expected[b, a] = True
    seen = set()
    for g, rows in product_blocks(tmp_path, [2, 2], seed=22):
        assert seen.isdisjoint(rows)
        seen.update(rows)
        dense = np.zeros((g.n_rows, g.n_cols), dtype=bool)
        dense[np.repeat(np.arange(g.n_rows), g.degrees()), g.col] = True
        panel = expected[rows]
        np.testing.assert_array_equal(dense, panel[:, panel.any(axis=0)])
    assert seen == set(range(n))


def test_radius_batch_never_connects_two_molecules():
    xyz = np.array([[[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [5, 0, 0]]], dtype=float)
    g = molecular_batch("two", xyz, cutoff=1.)
    assert g.rowptr.tolist() == [0, 1, 2, 2, 2] and g.col.tolist() == [1, 0]


def test_key_edges_retain_isolates_and_skip_null_children():
    keys = pd.Series([20, 10, 30])
    g = foreign_key_graph("r", keys, pd.Series([10, 20, None, 10]))
    assert g.rowptr.tolist() == [0, 1, 3, 3] and g.col.tolist() == [1, 0, 3] and g.n_cols == 4
    with pytest.raises(ValueError, match="unresolved foreign key"):
        foreign_key_graph("r", keys, pd.Series([40]))


def test_decode_admission_reserves_future_tokens():
    snaps = simulate_continuous_batching([(1, 10)] * 3, max_batch=3, max_kv_tokens=12,
                                         snapshot_every=1, steady_only=False)
    assert len(snaps) == 30 and all(len(s) == 1 for s in snaps)
    with pytest.raises(ValueError, match="cannot fit"):
        simulate_continuous_batching([(12, 2)], max_kv_tokens=12)


def test_paired_degree_control_preserves_the_edge_stream_dimensions():
    from experiments.prepare_degree_control import row_pointers
    ptr = np.array([0, 1, 1, 9, 11], dtype=np.int64)
    controls = dict(row_pointers(ptr, np.random.default_rng(5)))
    np.testing.assert_array_equal(controls["observed"], ptr)
    np.testing.assert_array_equal(np.sort(np.diff(controls["permuted"])), np.sort(np.diff(ptr)))
    assert np.ptp(np.diff(controls["balanced"])) == 1
    assert all(p.shape == ptr.shape and p[0] == 0 and p[-1] == ptr[-1] for p in controls.values())


def test_routing_groups_share_only_the_anchor_and_never_reuse_documents():
    from experiments.routing_controls import batches
    offsets = np.arange(0, 51, 5)
    groups = list(batches(offsets, 3, 8))
    assert len(groups) == 3
    used = set()
    for _, documents, contiguous, interleaved in groups:
        assert used.isdisjoint(documents)
        used.update(documents)
        assert set(contiguous) & set(interleaved) == {contiguous[0]}
        assert contiguous[0] == interleaved[0]
        assert np.unique(np.searchsorted(offsets[1:], interleaved, side="right")).size == 3


def test_blocked_ell_position_matches_block_row_layout_and_keeps_duplicate_weights():
    from experiments.vendor.spmm import ell_layout
    from geot.traces.graphs import Graph
    rowptr=np.array([0,2,4,4,5])
    col=np.array([0,2,1,1,4])
    weights=np.array([1,2,3,4,5])
    g=Graph("small","test",rowptr,col,5)
    rows,cols,width,indices,pos=ell_layout(g,2)
    vals=np.zeros(rows*width)
    np.add.at(vals,pos,weights)
    recon=np.zeros((rows,cols))
    for r in range(rows):
        for slot,b in enumerate(indices[r//2]):
            if b>=0:
                recon[r,b*2:b*2+2]=vals.reshape(rows,width)[r,slot*2:slot*2+2]
    expected=np.zeros((rows,cols))
    np.add.at(expected,(np.repeat(np.arange(4),np.diff(rowptr)),col),weights)
    np.testing.assert_array_equal(recon,expected)


def test_frozen_identical_fallback_uses_canonical_latency_and_retains_repeat_control(tmp_path):
    from experiments.agents.analyze_transfer import analyze
    runs = []
    for split, domain in [("fit", "chat/prefill"), ("source_test", "chat/prefill"), ("target", "code/decode")]:
        for arm, latency in [("library", 2.), ("shared_seed", 3.), ("generated", 1.), ("fallback", .1)]:
            runs.append(dict(input_id=split, split=split, unit=split, tokens=32, source=domain, variant=arm,
                             round=0, tensor_seed=42, correct=True, status="ok", time_ms=latency))
    frozen = {"candidates": [
        {"name":"shared_seed","sha256":{"kernel.py":"same"},"outcome":"seed"},
        {"name":"generated","sha256":{"kernel.py":"new"},"outcome":"generated"},
        {"name":"fallback","sha256":{"kernel.py":"same"},"outcome":"retained seed"}]}
    summary = analyze(pd.DataFrame(runs), {"rounds":1,"library":["library"]}, frozen, tmp_path)
    target = summary.query("domain == 'code/decode'").set_index(["arm","oracle_set"])
    assert target.loc[("generated","library"),"gap"] == -.5
    assert target.loc[("generated","joint"),"gap"] == 0.
    assert target.loc[("fallback","joint"),"gap"] == pytest.approx(2.)
    np.testing.assert_allclose(pd.read_csv(tmp_path/"duplicate_repeatability.csv").repeat_ratio, .1/3)
    assert (tmp_path/"matched_32_tokens.csv").exists()
