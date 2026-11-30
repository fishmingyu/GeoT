"""Compare structural pair and tile densities on identical questions at two prompt lengths."""
import argparse
import json
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from masks import density, mask, prepare_prompt
from prepare import snapshot


def summarize(panel, tokenizer, cap, selected):
    for row in panel:
        if row["id"] not in selected:
            continue
        prompt = prepare_prompt(row, tokenizer, cap)
        sparse = mask(prompt, "incidence", row["id"])
        num = density(sparse)
        yield {
            "id": row["id"],
            "cap": cap,
            "tokens": len(prompt.ids),
            "facts": len(prompt.facts),
            "logical_pct": 100 * num["logical_pairs"] / num["causal_pairs"],
            "tile_pct": 100 * num["active_tiles"] / num["causal_tiles"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--long", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text())["records"]
    long = json.loads(args.long.read_text())["records"]
    ids = {row["id"] for row in long}
    if ids != {row["id"] for row in primary[: len(long)]}:
        raise ValueError("different sensitivity question IDs")
    tokenizer = AutoTokenizer.from_pretrained(snapshot("Qwen/Qwen2.5-7B-Instruct"))
    rows = [
        *summarize(primary, tokenizer, 3072, ids),
        *summarize(long, tokenizer, 8192, ids),
    ]
    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame.groupby("cap")[["tokens", "facts", "logical_pct", "tile_pct"]].median())


if __name__ == "__main__":
    main()
