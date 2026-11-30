"""Regenerate source-test contrasts and the cross-workload decision from complete released rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from experiments.agents.analyze_transfer import analyze

PANELS={
    "spmm":("Graph", "ogbn-products", [("rel-f1","Rel-F1"),("rmd17","rMD17")]),
    "moe":("MoE", "chat/prefill", [("code/decode","Code decode")]),
    "decode":("Attention", "sharegpt", [("swe-agent","SWE-agent")]),
}


def render(out, names):
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for key in names:
        label,source,targets=PANELS[key]
        manifest=HERE/"evidence"/f"frozen_{key}_v1"/"frozen.json"
        frozen=json.loads(manifest.read_text())
        audit_path=manifest.parent/"execution_identity.json"
        global_file=HERE/"evidence"/"serving_execution_identity.json"
        existing=json.loads(global_file.read_text()) if global_file.exists() else {}
        execution=json.loads(audit_path.read_text()) if audit_path.exists() else existing.get(key,{})
        protocol=json.loads((HERE/"evidence"/f"agent_{key}_protocol.json").read_text())
        if hashlib.sha256(manifest.read_bytes()).hexdigest()!=protocol["frozen_sha256"]:
            raise ValueError("frozen source manifest differs from measurement protocol")
        data=pd.read_csv(HERE/"evidence"/f"agent_{key}.csv.gz")
        full=analyze(data,protocol,frozen,out/key)
        panels=[("all",full)]
        if key=="moe":
            panels.append(("T32",pd.read_csv(out/key/"matched_32_tokens.csv")))
        for scope,frame in panels:
            for arm,group in frame.groupby("arm"):
                native=next(a for a in frozen["candidates"] if a["name"]==arm)
                seed=next(a for a in frozen["candidates"] if a["name"]=="shared_seed")
                changed=native["sha256"]!=seed["sha256"]
                identity=execution.get(arm,{})
                audited_source=identity.get("candidate_source_sha256")
                if audited_source is not None and native["sha256"]!=audited_source:
                    raise ValueError("machine-code audit does not cover the frozen policy")
                generated=changed and not (identity.get("same_device_sections") and identity.get("same_host_ast"))
                for oracle_set,timings in group.groupby("oracle_set"):
                    for target,display in targets:
                        rows=timings.set_index("domain")
                        a,b=rows.loc[source],rows.loc[target]
                        records.append(dict(workload=key,label=label,panel=scope,arm=arm,
                            outcome=native["outcome"],changed_source=changed,distinct_generated=generated,oracle=oracle_set,
                            source=source,target=target,display=display,source_n=int(a.n),target_n=int(b.n),
                            source_gap_pct=100*a.gap,target_gap_pct=100*b.gap,
                            difference_pp=b.gap_difference_pp,normalized_latency=b.normalized_latency_ratio,
                            target_p90=b.p90_ratio,source_failure_rate=a.fail_rate,target_failure_rate=b.fail_rate,
                            target_over_seed=b.ratio_to_shared_seed,
                            qualifies=generated and a.fail_rate==0 and b.fail_rate==0 and b.gap_difference_pp>15,
                            qualifies_multiplicative=generated and a.fail_rate==0 and b.fail_rate==0 and
                                                    b.normalized_latency_ratio>1.15))
    all_arms=pd.DataFrame(records)
    all_arms.to_csv(out/"contrasts.csv",index=False)
    primary=all_arms.arm.isin(["ddot_spmm","ddot"])
    eligible=all_arms.loc[primary & all_arms.oracle.eq("library") & all_arms.panel.eq("all")]
    decision=dict(primary_arm="ddot, 7B; no cross-agent substitution",workloads_evaluated=names,generated_complete_workloads=sorted(eligible.loc[
        eligible.distinct_generated & eligible.target_failure_rate.eq(0) & eligible.source_failure_rate.eq(0),
        "workload"].unique()),workloads_above_15pp=sorted(eligible.loc[eligible.qualifies,"workload"].unique()),
        workloads_above_1_15=sorted(eligible.loc[eligible.qualifies_multiplicative,"workload"].unique()))
    (out/"decision.json").write_text(json.dumps(decision,indent=2)+"\n")
    if set(names)==set(PANELS):
        main=all_arms[all_arms.arm.isin(["ddot_spmm","ddot"]) & all_arms.oracle.eq("library")]
        rows=[]
        for row in main.itertuples():
            scope=" (32 tokens)" if row.panel=="T32" else ""
            fallback="" if row.distinct_generated else r"$^{*}$"
            rows.append(f"{row.label}{fallback} & {row.display}{scope} & {row.source_gap_pct:.1f} & "
                        f"{row.target_gap_pct:.1f} & {row.difference_pp:+.1f} & {row.normalized_latency:.2f} & "
                        f"{row.target_p90:.2f} & {100*row.target_failure_rate:.0f}" + r" \\")
        (HERE/"agent_rows.tex").write_text("\n".join(rows)+"\n")
    return decision


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE.parent/"results/agent_report")
    p.add_argument("--panels",choices=list(PANELS),nargs="+",default=list(PANELS))
    a=p.parse_args()
    print(json.dumps(render(a.out,a.panels),indent=2))
