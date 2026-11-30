"""Recompute principal manuscript quantities from bundled measurement rows."""
import argparse
import json
import hashlib
import gzip
import tarfile
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/"experiments")]
from analyze_graph_shift import panel
from analyze_degree_control import analyze as degree_analysis
from analyze_routing_controls import analyze as routing_analysis
from geot.harness.metrics import best_static
from geot.harness.runner import to_matrix


def within_round(table,expected_n):
    if len(table)!=expected_n or table.duplicated(["input_id","variant","round"]).any():
        raise ValueError("duplicate or missing measurement rows")
    ok=table.status.eq("ok")
    if not (table.loc[ok,"correct"].all() and table.loc[ok,"time_ms"].gt(0).all()
            and np.isfinite(table.loc[ok,"time_ms"]).all()):
        raise ValueError("invalid accepted timing")
    if "contended" in table and table.contended.eq(True).any():
        raise ValueError("contended timing in release")


def verify():
    evidence=HERE/"evidence"
    runtime=json.loads((evidence/"runtime_manifest.json").read_text())
    with tarfile.open(evidence/"timing_runtime.tar.gz") as bundle:
        for member,fingerprint in runtime["files"].items():
            assert hashlib.sha256(bundle.extractfile(member).read()).hexdigest()==fingerprint
    for op in ("moe","decode"):
        identity=json.loads(gzip.decompress((evidence/f"{op}_machine_code.json.gz").read_bytes()))["ddot"]
        assert identity["same_device_sections"] and identity["same_host_ast"]
        assert identity["seed_programs"]==identity["candidate_programs"]
        assert identity["seed_host"]==identity["candidate_host"]
    for size,reason in [("7b","multiple values"),("30b","unwritten output")]:
        attempt=json.loads(gzip.decompress((evidence/f"kernelagent_format_check_{size}.json.gz").read_bytes()))
        assert attempt["score"]["s4_validated"] is False and reason in attempt["score"]["error"]
    for size,expected in [("v1",203.34),("30b",137.06)]:
        bundle=evidence/f"frozen_spmm_{size}"
        doc=json.loads((bundle/"frozen.json").read_text())
        winner=next(c for c in doc["candidates"] if c["name"].startswith("ddot"))
        assert hashlib.sha256((bundle/winner["path"]).read_bytes()).hexdigest()==winner["sha256"]
        np.testing.assert_allclose(winner["source_us"],expected,atol=.0051)
    with zipfile.ZipFile(evidence/"graph_inputs.zip") as z:
        doc=json.loads(z.read("manifest.json"))
        assert doc==json.loads((evidence/"graph_manifest.json").read_text())
        assert len(doc["graphs"])==36
        for graph_info in doc["graphs"]:
            assert hashlib.sha256(z.read(graph_info["path"])).hexdigest()==graph_info["sha256"]
    graph=pd.read_csv(evidence/"graph_shift.csv.gz")
    within_round(graph,15120)
    meta,values,names,_=panel(graph)
    static,_=best_static(values[meta.split.eq("fit")])
    ratio=values[:,static]/values.min(axis=1)
    for source,expected in [("ogbn-products",12.4),("rmd17",81.0),("rel-f1",16.9)]:
        sel=meta.source.eq(source)&~meta.split.eq("fit")
        observed=100*np.expm1(np.log(ratio[sel]).mean())
        np.testing.assert_allclose(observed,expected,atol=.051)
    with tempfile.TemporaryDirectory() as temp:
        degree=pd.read_csv(evidence/"degree_control.csv.gz")
        within_round(degree,7560)
        result=degree_analysis(degree,[dict(fold="products_transfer",fallback=names[static])],Path(temp))
        gaps=result.set_index("treatment").gap_pct
        np.testing.assert_allclose(gaps[["observed","permuted","balanced"]],[12.46,12.45,41.42],atol=.0051)
        routing=pd.read_csv(evidence/"routing_controls_v1.csv.gz")
        within_round(routing,4032)
        fit,_,pairs=routing_analysis(routing,Path(temp))
        detail=pd.read_csv(Path(temp)/"per_input.csv")
        assert len(detail)==168 and (detail.ratio<=1.05).all()
        paired=detail.pivot(index=["source","group","layer"],columns="grouping",values="ratio")
        relative=(paired.interleaved/paired.contiguous).groupby(level="source").apply(lambda g:np.exp(np.log(g).mean()))
        assert (relative-1).abs().max()<.003
        change=pairs.interleaved_over_contiguous.groupby("source").apply(lambda s:np.exp(np.log(s).mean()))
        np.testing.assert_allclose(change.loc[["chat","code","math","multilingual"]],[1.435,1.219,1.223,1.518],atol=.001)
    audit=pd.read_csv(evidence/"strict_spmm.csv.gz")
    assert set(audit.arm)=={"shared_seed","ddot_spmm"} and len(audit)==720
    assert not audit.duplicated(["arm","input_id","trial"]).any() and not audit.inputs_modified.any()
    assert audit.numerically_correct.all() and audit.max_error_over_tolerance.le(1).all()
    assert audit.groupby("arm").input_id.nunique().eq(180).all()
    np.testing.assert_allclose(audit.loc[audit.arm=="ddot_spmm","max_error_over_tolerance"].max(),.242,atol=.0005)
    for op,n in [("attn",320),("moe",1792)]:
        frame=pd.read_csv(evidence/f"e0_{op}.csv.gz")
        assert len(frame)==n and frame.status.eq("ok").all() and frame.timing_mode.eq("graph").all()
        assert not frame.contended.any()
    for name in ("moe","decode"):
        with zipfile.ZipFile(evidence/f"{name}_serving_inputs.zip") as z:
            for source,entries in pd.DataFrame(json.loads(z.read("panel.json"))["records"]).groupby("source"):
                sets={r.unit:tuple(r.documents) for r in entries.itertuples()}
                assert sum(map(len,sets.values()))==len(set().union(*sets.values()))
    print("Verified runtime and graph fixtures, numerical audits, executable equivalence, source timings, graph gaps, matched interventions and disjoint document splits.")


if __name__=="__main__":
    verify()
