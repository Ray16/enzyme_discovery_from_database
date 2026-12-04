#!/usr/bin/env python
"""Paired reaction-group bootstrap CIs for saved production-validation queries.

Intervals are descriptive, unadjusted 95% intervals. Related enzymes, families
and studies are not independent groups here; no family-generalization or
multiple-comparison significance claim is made.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation_utils import write_manifest

ROOT = Path(__file__).resolve().parent.parent


def paired_interval(differences, seed=20261203, n_bootstrap=10000):
    differences = np.asarray(differences, dtype=float)
    if not len(differences) or not np.isfinite(differences).all():
        raise ValueError("Finite, nonempty paired differences required")
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(n_bootstrap, len(differences)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return float(differences.mean()), float(lo), float(hi)


def main():
    output_dir = ROOT / "benchmarks/outputs"
    query_path = output_dir / "production_validation_queries.tsv"
    source_manifest = output_dir / "production_validation_manifest.json"
    rows = pd.read_csv(query_path, sep="\t")
    rows = rows[rows.split == "evaluation"]
    result = []
    for metric in ("pfam_top1", "pfam_hit20", "pfam_mrr20", "sprot_hit20"):
        pivot = rows.pivot(index="query_group", columns="method", values=metric)
        if pivot.isna().any().any():
            raise ValueError("Methods must be paired on all evaluation reaction groups")
        for baseline in sorted(set(pivot.columns) - {"production_gated"}):
            point, lo, hi = paired_interval(pivot.production_gated - pivot[baseline])
            result.append({"metric": metric, "baseline": baseline, "n_reaction_groups": len(pivot),
                           "production_minus_baseline": point, "ci95_low": lo, "ci95_high": hi,
                           "interval_scope": "descriptive_unadjusted_reaction_group_bootstrap"})
    path = output_dir / "production_validation_paired.tsv"
    frame = pd.DataFrame(result)
    frame.to_csv(path, sep="\t", index=False)
    write_manifest(output_dir / "production_validation_paired_manifest.json", ROOT,
                   [query_path, source_manifest],
                   [Path(__file__), ROOT / "benchmarks/evaluation_utils.py"],
                   {"seed": 20261203, "n_bootstrap": 10000, "interval": "unadjusted 95% descriptive",
                    "resampling_unit": "direction/charge/stereo-invariant reaction group"}, [path])
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
