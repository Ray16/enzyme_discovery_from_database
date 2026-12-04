#!/usr/bin/env python
"""Production retrieval on shared candidates, with held-out probability calibration.

This is an annotation-recovery development benchmark, not an activity benchmark.
All methods see the same RXNFP-complete, Pfam-annotated candidate universe.
Direction/charge/stereo-equivalent reactions are removed before retrieval.
One query per equivalence group prevents groups crossing calibration/evaluation.
"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bench_ec_free_pfam import load_corpus_with_pfam
from bench_nonnative_wetlab import _rxn_2d_key
from evaluation_utils import (calibrated_probabilities, fit_bin_calibrator,
                              probability_metrics, selective_metrics, write_manifest)
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.fingerprints import drfp_tanimoto_batch

ROOT = Path(__file__).resolve().parent.parent


def run(n_queries=1000, seed=20261203):
    out = ROOT / "benchmarks/outputs"
    db, fp = ROOT / "data/transformation_search.db", ROOT / "data/fingerprints.npz"
    corpus = ROOT / "data/modelseed_reactions.tsv"
    annotations = ROOT / "benchmarks/external/rhea_sprot_pfam.tsv.gz"
    eng = TransformationSearchEngine(db_path=db, fp_path=fp, read_only=True)
    try:
        meta = load_corpus_with_pfam(db, corpus, annotations)
        keys = [_rxn_2d_key(s or c) for s, c in zip(meta.stripped_rxn_smiles, meta.canonical_rxn_smiles)]
        groups = {}
        for i, key in enumerate(keys):
            if key != ("", ""):
                groups.setdefault(key, []).append(i)
        valid = np.where((meta.has_wildcard.values == 0) & meta.pfam_set.map(bool).values & eng.rxnfp_mask)[0]
        valid_set = set(valid.tolist())
        # Do not condition inclusion on existence of a recoverable family/catalyst.
        representatives = [next((i for i in idxs if i in valid_set), None) for idxs in groups.values()]
        representatives = sorted(i for i in representatives if i is not None)
        rng = np.random.default_rng(seed)
        queries = rng.permutation(representatives)[:n_queries]
        if len(queries) < 20:
            raise ValueError("At least 20 reaction groups required")
        n_dev = max(10, int(.3 * len(queries)))
        universe = {str(meta.iloc[i].rxn_id) for i in valid}
        records = []
        for number, q in enumerate(queries):
            qr = meta.iloc[q]
            excluded = set(groups[keys[q]])
            candidates = np.array([i for i in valid if i not in excluded], dtype=int)
            start = time.perf_counter()
            res = eng.search_similar_reactions(
                rxn_id=qr.rxn_id, metric="substrate", top_k=20, broaden=True,
                energy_coupling="auto", deduplicate_scaffolds=True,
                allowed_rxn_ids=universe,
                exclude_rxn_ids={str(meta.iloc[i].rxn_id) for i in excluded})
            elapsed = time.perf_counter() - start
            rankings = {}
            scores = {
                "raw_drfp": drfp_tanimoto_batch(eng.drfp_packed[q], int(eng.drfp_popcount[q]),
                                               eng.drfp_packed[candidates], eng.drfp_popcount[candidates]),
                "chiral_ecfp4_diff": np.clip(eng.ecfp4_diff_unit[candidates] @ eng.ecfp4_diff_unit[q], 0., 1.),
                "rxnfp": np.clip(eng.rxnfp_unit[candidates] @ eng.rxnfp_unit[q], 0., 1.)}
            for method, values in scores.items():
                ranking = np.argsort(-values, kind="stable")[:20]
                rankings[method] = (candidates[ranking].tolist(), float(values[ranking[0]]), None)
            ids = {str(rid): i for i, rid in enumerate(meta.rxn_id)}
            hits = res["hits"]
            rankings["production_gated"] = ([ids[h["rxn_id"]] for h in hits],
                                                float(hits[0]["score"]) if hits else 0., elapsed)
            for method, (ranked, confidence, seconds) in rankings.items():
                pf = [bool(qr.pfam_set & meta.iloc[i].pfam_set) for i in ranked]
                sp = [bool(qr.sprot_set & meta.iloc[i].sprot_set) for i in ranked]
                records.append({"query_id": qr.rxn_id, "query_group": json.dumps(keys[q]),
                                "split": "calibration" if number < n_dev else "evaluation",
                                "method": method, "score": confidence,
                                "pfam_top1": int(bool(pf) and pf[0]),
                                "pfam_hit20": int(any(pf)), "sprot_hit20": int(any(sp)),
                                "pfam_mrr20": next((1 / (i + 1) for i, hit in enumerate(pf) if hit), 0.),
                                "n_returned": len(ranked), "search_seconds": seconds,
                                "ranked_rxn_ids": ";".join(str(meta.iloc[i].rxn_id) for i in ranked)})
            if (number + 1) % 100 == 0:
                print(f"Evaluated {number + 1}/{len(queries)} queries", flush=True)
    finally:
        eng.close()
    rows = pd.DataFrame(records)
    summaries, calibrators = [], {}
    for method, subset in rows.groupby("method"):
        dev = subset[subset.split == "calibration"]
        test = subset[subset.split == "evaluation"]
        rates = fit_bin_calibrator(dev.score, dev.pfam_top1)
        calibrators[method] = rates.tolist()
        rows.loc[test.index, "pfam_probability"] = calibrated_probabilities(test.score, rates)
        summaries.append({"method": method, "n_calibration": len(dev), "n_evaluation": len(test),
                          "pfam_p1": test.pfam_top1.mean(), "pfam_hit20": test.pfam_hit20.mean(),
                          "pfam_mrr20": test.pfam_mrr20.mean(), "sprot_hit20": test.sprot_hit20.mean(),
                          "empty_rate": (test.n_returned == 0).mean(),
                          **selective_metrics(test.pfam_top1, test.score),
                          **probability_metrics(test.pfam_top1, rows.loc[test.index, "pfam_probability"])})
    paths = [out / "production_validation_queries.tsv", out / "production_validation_summary.tsv"]
    rows.to_csv(paths[0], sep="\t", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(paths[1], sep="\t", index=False)
    sources = list((ROOT / "src/enzyme_discovery").rglob("*.py"))
    sources += list((ROOT / "src/enzyme_discovery").rglob("*.json"))
    sources += [Path(__file__), ROOT / "benchmarks/evaluation_utils.py",
                ROOT / "benchmarks/bench_ec_free_pfam.py", ROOT / "benchmarks/bench_nonnative_wetlab.py"]
    write_manifest(out / "production_validation_manifest.json", ROOT,
                   [db, fp, corpus, annotations], sources,
                   {"seed": seed, "n_queries": len(queries), "calibration_fraction": .3,
                    "bin_rates": calibrators, "label": "any Pfam overlap",
                    "candidate_pool": "nonwildcard, Pfam annotated, RXNFP available",
                    "exclusion": "direction/charge/stereo-equivalent stripped reaction",
                    "query_sampling": "one per equivalence group, no recoverability requirement"}, paths)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    run(args.n_queries, args.seed)
