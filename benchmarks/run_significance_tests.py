#!/usr/bin/env python
"""Compute paired statistical significance tests (McNemar exact + Wilcoxon signed-rank)
comparing weight-free `enzyme_discovery` (gated_substrate_tanimoto) against
Raw DRFP, Chiral ECFP4-diff, and RXNFP on ModelSEED LORO (n=720), TECRDB (n=202),
and EC-Free Rhea->Pfam (n=800).

Outputs `benchmarks/outputs/significance_tests.tsv`.
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
import pandas as pd

from bench_ablation import load_corpus_metadata, eval_ranked_hits
from bench_ec_free_pfam import load_corpus_with_pfam
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.fingerprints import compute_whole_substrate_similarity, drfp_tanimoto_batch
from enzyme_discovery.retrieval.ranking import rank_gated_candidates
from stats_utils import mcnemar_pvalue, wilcoxon_pvalue

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"
CORPUS_TSV = REPO_ROOT / "data" / "modelseed_reactions.tsv"
RHEA_PFAM = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
TECRDB_PQ = REPO_ROOT.parent / "data" / "shift_tecrdb.parquet"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"


def _run_paired_ec(eng, meta, query_idxs, dataset_name: str) -> list[dict]:
    exact_mask = (meta["has_wildcard"].values == 0)
    exact_idxs = np.where(exact_mask)[0]
    rxnfp_idxs = np.where(exact_mask & eng.rxnfp_mask)[0]
    tid_arr = meta["transformation_id"].values
    coup_arr = meta["energy_coupling"].values
    ec4_arr = meta["ec4_set"].tolist()
    ec3_arr = meta["ec3_set"].tolist()
    canon_arr = meta["canonical_rxn_smiles"].values
    strip_arr = meta["stripped_rxn_smiles"].values

    by_tid = collections.defaultdict(list)
    by_tc = collections.defaultdict(list)
    for i in exact_idxs.tolist():
        by_tid[tid_arr[i]].append(i)
        by_tc[(tid_arr[i], coup_arr[i])].append(i)
    by_tid = {k: np.array(v, dtype=np.int32) for k, v in by_tid.items()}
    by_tc = {k: np.array(v, dtype=np.int32) for k, v in by_tc.items()}

    per_m = {m: {"q": [], "p1": [], "mrr": [], "sub": []} for m in ("raw_drfp", "raw_ecfp4_diff", "raw_rxnfp", "ours")}
    for q_idx in query_idxs:
        q_ec4, q_ec3, q_tid, q_coup = ec4_arr[q_idx], ec3_arr[q_idx], tid_arr[q_idx], coup_arr[q_idx]
        q_canon, q_strip = canon_arr[q_idx], strip_arr[q_idx]

        def _nl(pool):
            m = pool != q_idx
            if q_canon:
                m &= canon_arr[pool] != q_canon
            if q_strip:
                m &= strip_arr[pool] != q_strip
            return m

        def _tk(pool, sc):
            m = _nl(pool)
            pf, sf = pool[m], sc[m]
            return pf[np.argsort(-sf, kind="mergesort")[:20]] if len(pf) else np.array([], dtype=np.int32)

        s1 = drfp_tanimoto_batch(eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]), eng.drfp_packed[exact_idxs], eng.drfp_popcount[exact_idxs])
        r_drfp = _tk(exact_idxs, s1)

        s2 = eng.ecfp4_diff_unit[exact_idxs] @ eng.ecfp4_diff_unit[q_idx]
        s2 = np.zeros_like(s2) if float(eng.ecfp4_diff_norm[q_idx]) <= 0 else np.where(eng.ecfp4_diff_norm[exact_idxs] > 0, s2, 0.0)
        r_ecfp = _tk(exact_idxs, s2)

        r_rxnfp = None
        if eng.rxnfp_mask[q_idx]:
            r_rxnfp = _tk(rxnfp_idxs, eng.rxnfp_unit[rxnfp_idxs] @ eng.rxnfp_unit[q_idx])

        p5 = by_tc.get((q_tid, q_coup), np.array([], dtype=np.int32))
        if not np.any(_nl(p5)):
            p5 = by_tid.get(q_tid, exact_idxs)
        if not np.any(_nl(p5)):
            p5 = exact_idxs
        p5_f = p5[_nl(p5)]
        if len(p5_f) > 320:
            s5 = drfp_tanimoto_batch(eng.stripped_drfp_packed[q_idx], int(eng.stripped_drfp_popcount[q_idx]), eng.stripped_drfp_packed[p5_f], eng.stripped_drfp_popcount[p5_f])
            cand = p5_f[np.argsort(-s5, kind="mergesort")[:320]]
        else:
            cand = p5_f
        r_ours, _, _, _ = rank_gated_candidates(
            cand_idxs=cand, scope_map={int(i): "same_type" for i in cand.tolist()}, fg_jacc_map={int(i): 1.0 for i in cand.tolist()},
            metric="substrate", top_k=20, query_stripped_smi=q_strip, cand_stripped_smiles=strip_arr,
            q_drfp_packed=eng.stripped_drfp_packed[q_idx], q_drfp_pop=int(eng.stripped_drfp_popcount[q_idx]),
            drfp_mat=eng.stripped_drfp_packed, drfp_pop_arr=eng.stripped_drfp_popcount,
            q_ecfp_unit=eng.stripped_ecfp4_diff_unit[q_idx], q_ecfp_norm=float(eng.stripped_ecfp4_diff_norm[q_idx]),
            ecfp_unit_mat=eng.stripped_ecfp4_diff_unit, ecfp_norm_arr=eng.stripped_ecfp4_diff_norm,
        )

        for name, ranked in (("raw_drfp", r_drfp), ("raw_ecfp4_diff", r_ecfp), ("raw_rxnfp", r_rxnfp), ("ours", r_ours)):
            if ranked is None or len(ranked) == 0:
                continue
            ev = eval_ranked_hits(ranked, q_ec4, q_ec3, q_coup, ec4_arr, ec3_arr, coup_arr)
            sub1 = float(compute_whole_substrate_similarity(q_strip, strip_arr[int(ranked[0])])["sp_rms_tanimoto"])
            per_m[name]["q"].append(q_idx)
            per_m[name]["p1"].append(ev["ec4_p1"])
            per_m[name]["mrr"].append(ev["ec4_mrr"])
            per_m[name]["sub"].append(sub1)

    rows = []
    ours_df = pd.DataFrame(per_m["ours"]).set_index("q")
    for base_m in ("raw_drfp", "raw_ecfp4_diff", "raw_rxnfp"):
        bdf = pd.DataFrame(per_m[base_m]).set_index("q")
        common = ours_df.index.intersection(bdf.index)
        a, b = ours_df.loc[common], bdf.loc[common]
        rows.append({
            "dataset": dataset_name,
            "baseline": base_m,
            "n_paired": len(common),
            "ours_p1": round(float(a["p1"].mean()), 4),
            "base_p1": round(float(b["p1"].mean()), 4),
            "mcnemar_p1_pval": f"{mcnemar_pvalue(a['p1'].values, b['p1'].values):.2e}",
            "ours_mrr": round(float(a["mrr"].mean()), 4),
            "base_mrr": round(float(b["mrr"].mean()), 4),
            "wilcoxon_mrr_pval": f"{wilcoxon_pvalue(a['mrr'].values, b['mrr'].values):.2e}",
            "ours_sub_tan": round(float(a["sub"].mean()), 4),
            "base_sub_tan": round(float(b["sub"].mean()), 4),
            "wilcoxon_sub_pval": f"{wilcoxon_pvalue(a['sub'].values, b['sub'].values):.2e}",
        })
    return rows


def _run_paired_pfam(eng, meta, query_idxs, dataset_name: str) -> list[dict]:
    pool_mask = (meta["has_wildcard"].values == 0) & np.array([len(s) > 0 for s in meta["pfam_set"]], dtype=bool)
    pool_idxs = np.where(pool_mask)[0]
    rxnfp_idxs = np.where(pool_mask & eng.rxnfp_mask)[0]
    tid_arr = meta["transformation_id"].values
    coup_arr = meta["energy_coupling"].values
    canon_arr = meta["canonical_rxn_smiles"].values
    strip_arr = meta["stripped_rxn_smiles"].values
    pfam_arr = meta["pfam_set"].tolist()

    by_tid = collections.defaultdict(list)
    by_tc = collections.defaultdict(list)
    for i in pool_idxs.tolist():
        by_tid[tid_arr[i]].append(i)
        by_tc[(tid_arr[i], coup_arr[i])].append(i)
    by_tid = {k: np.array(v, dtype=np.int32) for k, v in by_tid.items()}
    by_tc = {k: np.array(v, dtype=np.int32) for k, v in by_tc.items()}

    per_m = {m: {"q": [], "p1": [], "mrr": [], "sub": []} for m in ("raw_drfp", "raw_ecfp4_diff", "raw_rxnfp", "ours")}
    for q_idx in query_idxs:
        q_pfam, q_tid, q_coup = pfam_arr[q_idx], tid_arr[q_idx], coup_arr[q_idx]
        q_canon, q_strip = canon_arr[q_idx], strip_arr[q_idx]

        def _nl(pool):
            m = pool != q_idx
            if q_canon:
                m &= canon_arr[pool] != q_canon
            if q_strip:
                m &= strip_arr[pool] != q_strip
            return m

        def _tk(pool, sc):
            m = _nl(pool)
            pf, sf = pool[m], sc[m]
            return pf[np.argsort(-sf, kind="mergesort")[:20]] if len(pf) else np.array([], dtype=np.int32)

        r_drfp = _tk(pool_idxs, drfp_tanimoto_batch(eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]), eng.drfp_packed[pool_idxs], eng.drfp_popcount[pool_idxs]))
        s2 = eng.ecfp4_diff_unit[pool_idxs] @ eng.ecfp4_diff_unit[q_idx]
        s2 = np.zeros_like(s2) if float(eng.ecfp4_diff_norm[q_idx]) <= 0 else np.where(eng.ecfp4_diff_norm[pool_idxs] > 0, s2, 0.0)
        r_ecfp = _tk(pool_idxs, s2)
        r_rxnfp = _tk(rxnfp_idxs, eng.rxnfp_unit[rxnfp_idxs] @ eng.rxnfp_unit[q_idx]) if eng.rxnfp_mask[q_idx] else None

        p5 = by_tc.get((q_tid, q_coup), np.array([], dtype=np.int32))
        if not np.any(_nl(p5)):
            p5 = by_tid.get(q_tid, pool_idxs)
        if not np.any(_nl(p5)):
            p5 = pool_idxs
        p5_f = p5[_nl(p5)]
        if len(p5_f) > 320:
            s5 = drfp_tanimoto_batch(eng.stripped_drfp_packed[q_idx], int(eng.stripped_drfp_popcount[q_idx]), eng.stripped_drfp_packed[p5_f], eng.stripped_drfp_popcount[p5_f])
            cand = p5_f[np.argsort(-s5, kind="mergesort")[:320]]
        else:
            cand = p5_f
        r_ours, _, _, _ = rank_gated_candidates(
            cand_idxs=cand, scope_map={int(i): "same_type" for i in cand.tolist()}, fg_jacc_map={int(i): 1.0 for i in cand.tolist()},
            metric="substrate", top_k=20, query_stripped_smi=q_strip, cand_stripped_smiles=strip_arr,
            q_drfp_packed=eng.stripped_drfp_packed[q_idx], q_drfp_pop=int(eng.stripped_drfp_popcount[q_idx]),
            drfp_mat=eng.stripped_drfp_packed, drfp_pop_arr=eng.stripped_drfp_popcount,
            q_ecfp_unit=eng.stripped_ecfp4_diff_unit[q_idx], q_ecfp_norm=float(eng.stripped_ecfp4_diff_norm[q_idx]),
            ecfp_unit_mat=eng.stripped_ecfp4_diff_unit, ecfp_norm_arr=eng.stripped_ecfp4_diff_norm,
        )

        for name, ranked in (("raw_drfp", r_drfp), ("raw_ecfp4_diff", r_ecfp), ("raw_rxnfp", r_rxnfp), ("ours", r_ours)):
            if ranked is None or len(ranked) == 0:
                continue
            p1 = 1.0 if (q_pfam & pfam_arr[int(ranked[0])]) else 0.0
            mrr = 0.0
            for rk, i in enumerate(ranked[:20], start=1):
                if q_pfam & pfam_arr[int(i)]:
                    mrr = 1.0 / rk
                    break
            sub1 = float(compute_whole_substrate_similarity(q_strip, strip_arr[int(ranked[0])])["sp_rms_tanimoto"])
            per_m[name]["q"].append(q_idx)
            per_m[name]["p1"].append(p1)
            per_m[name]["mrr"].append(mrr)
            per_m[name]["sub"].append(sub1)

    rows = []
    ours_df = pd.DataFrame(per_m["ours"]).set_index("q")
    for base_m in ("raw_drfp", "raw_ecfp4_diff", "raw_rxnfp"):
        bdf = pd.DataFrame(per_m[base_m]).set_index("q")
        common = ours_df.index.intersection(bdf.index)
        a, b = ours_df.loc[common], bdf.loc[common]
        rows.append({
            "dataset": dataset_name,
            "baseline": base_m,
            "n_paired": len(common),
            "ours_p1": round(float(a["p1"].mean()), 4),
            "base_p1": round(float(b["p1"].mean()), 4),
            "mcnemar_p1_pval": f"{mcnemar_pvalue(a['p1'].values, b['p1'].values):.2e}",
            "ours_mrr": round(float(a["mrr"].mean()), 4),
            "base_mrr": round(float(b["mrr"].mean()), 4),
            "wilcoxon_mrr_pval": f"{wilcoxon_pvalue(a['mrr'].values, b['mrr'].values):.2e}",
            "ours_sub_tan": round(float(a["sub"].mean()), 4),
            "base_sub_tan": round(float(b["sub"].mean()), 4),
            "wilcoxon_sub_pval": f"{wilcoxon_pvalue(a['sub'].values, b['sub'].values):.2e}",
        })
    return rows


def main() -> None:
    eng = TransformationSearchEngine(db_path=DB_PATH, fp_path=FP_PATH, read_only=True)
    all_rows: list[dict] = []

    # 1. ModelSEED LORO (seed=42, 300 per EC1 -> up to 1,800) & TECRDB (202)
    meta_ec = load_corpus_metadata(DB_PATH)
    exact_df = meta_ec[meta_ec["has_wildcard"] == 0]
    ec4_counts = collections.Counter(e for s in exact_df["ec4_set"] for e in s)
    eligible_by_ec1 = collections.defaultdict(list)
    for row in exact_df.itertuples(index=False):
        if row.ec1 in {"1", "2", "3", "4", "5", "6"} and any(ec4_counts[e] >= 2 for e in row.ec4_set):
            eligible_by_ec1[row.ec1].append(int(row.fp_idx))
    rng = np.random.default_rng(42)
    q_ms = []
    for ec1 in sorted(eligible_by_ec1):
        pool = eligible_by_ec1[ec1]
        q_ms.extend(rng.choice(pool, size=min(300, len(pool)), replace=False).tolist())
    all_rows.extend(_run_paired_ec(eng, meta_ec, q_ms, "ModelSEED_LORO_EC4"))

    if TECRDB_PQ.is_file():
        tecr = pd.read_parquet(TECRDB_PQ)
        rxn_to_fp = dict(zip(exact_df["rxn_id"], exact_df["fp_idx"]))
        q_tecr, seen = [], set()
        for rid in tecr["ms_rxn"].dropna().astype(str):
            fp_i = rxn_to_fp.get(rid)
            if fp_i is not None and fp_i not in seen:
                ec4s = meta_ec.iloc[int(fp_i)]["ec4_set"]
                if ec4s and any(ec4_counts[e] >= 2 for e in ec4s):
                    q_tecr.append(int(fp_i))
                    seen.add(fp_i)
        all_rows.extend(_run_paired_ec(eng, meta_ec, q_tecr, "TECRDB_EC4"))

    # 2. EC-Free Rhea -> Pfam (seed=42, n=2000)
    meta_pf = load_corpus_with_pfam(DB_PATH, CORPUS_TSV, RHEA_PFAM)
    exact_pf = meta_pf[(meta_pf["has_wildcard"] == 0) & (meta_pf["pfam_set"].map(len) > 0)]
    pf_to_canon = collections.defaultdict(set)
    for row in exact_pf.itertuples(index=False):
        key = row.stripped_rxn_smiles or row.canonical_rxn_smiles or row.rxn_id
        for pf in row.pfam_set:
            pf_to_canon[pf].add(key)
    elig_pf = [int(r.fp_idx) for r in exact_pf.itertuples(index=False) if any(len(pf_to_canon[pf]) >= 2 for pf in r.pfam_set)]
    rng_pf = np.random.default_rng(42)
    q_pf = rng_pf.choice(elig_pf, size=min(2000, len(elig_pf)), replace=False).tolist()
    all_rows.extend(_run_paired_pfam(eng, meta_pf, q_pf, "EC_Free_Rhea_Pfam"))

    eng.close()
    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_DIR / "significance_tests.tsv", sep="\t", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
