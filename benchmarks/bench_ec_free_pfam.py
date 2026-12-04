#!/usr/bin/env python
"""Tier-2 Large-Scale EC-Free Protein-Family (Pfam) & Swiss-Prot Retrieval Benchmark.

Evaluates `enzyme_discovery` vs. Raw DRFP, Chiral ECFP4-diff, and RXNFP strictly
on **EC-free biological ground truth** derived from direct ModelSEED -> Rhea ->
UniProt Swiss-Prot -> Pfam domain links (`rhea_sprot_pfam.tsv.gz`).

Zero EC numbers are used in either retrieval or evaluation. Strict zero-SMILES
leakage is enforced (any candidate sharing identical canonical or stripped
reaction SMILES with the query is excluded).

Evaluates:
  1. Stratified Rhea -> Swiss-Prot Pfam LORO (n=800 across coupling/transformation classes)
  2. EC-Unannotated ModelSEED subset (reactions lacking any EC annotation in ModelSEED)

Metrics (100% EC-free):
  - Pfam Family Precision@1, Precision@5, MRR
  - Promiscuous Swiss-Prot Enzyme Hit@5 (exact shared UniProt accession across distinct reactions)
  - Thermodynamic Coupling Accuracy@1
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import csv
import gzip
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from enzyme_discovery.mapping.enzyme_mapper import parse_aliases
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.fingerprints import (
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
)
from enzyme_discovery.retrieval.ranking import rank_gated_candidates

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "data" / "transformation_search.db"
DEFAULT_FP = REPO_ROOT / "data" / "fingerprints.npz"
DEFAULT_CORPUS = REPO_ROOT / "data" / "modelseed_reactions.tsv"
DEFAULT_RHEA_PFAM = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

RHEA_NUM_RE = re.compile(r"RHEA:(\d+)")
PFAM_RE = re.compile(r"PF\d{5}")


def load_rhea_to_sprot_pfam(gz_path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return `(rhea_id -> set(Pfam), rhea_id -> set(SwissProt_accession))`."""
    rhea_pfams: dict[str, set[str]] = collections.defaultdict(set)
    rhea_accs: dict[str, set[str]] = collections.defaultdict(set)
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            acc = (row.get("Entry") or "").strip()
            pfams = PFAM_RE.findall(row.get("Pfam") or "")
            rheas = RHEA_NUM_RE.findall(row.get("Rhea ID") or "")
            if not acc or not rheas:
                continue
            for rid in rheas:
                rhea_accs[rid].add(acc)
                if pfams:
                    rhea_pfams[rid].update(pfams)
    return rhea_pfams, rhea_accs


def load_corpus_with_pfam(
    db_path: Path, corpus_tsv: Path, rhea_pfam_gz: Path
) -> pd.DataFrame:
    rhea_pfams, rhea_accs = load_rhea_to_sprot_pfam(rhea_pfam_gz)

    rxn_rhea: dict[str, list[str]] = {}
    with open(corpus_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            al = parse_aliases(row.get("aliases", ""))
            if al.get("Rhea"):
                rxn_rhea[row["rxn_id"]] = al["Rhea"]

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    df = pd.read_sql_query(
        """
        SELECT rxn_id, transformation_id, energy_coupling, ec,
               canonical_rxn_smiles, stripped_rxn_smiles, has_wildcard, fp_idx
        FROM reactions
        WHERE status = 'ok' AND fp_idx IS NOT NULL
        ORDER BY fp_idx
        """,
        conn,
    )
    conn.close()

    pfam_sets: list[frozenset[str]] = []
    acc_sets: list[frozenset[str]] = []
    for rid in df["rxn_id"]:
        pfs: set[str] = set()
        accs: set[str] = set()
        for rhea_id in rxn_rhea.get(rid, ()):
            pfs.update(rhea_pfams.get(rhea_id, ()))
            accs.update(rhea_accs.get(rhea_id, ()))
        pfam_sets.append(frozenset(pfs))
        acc_sets.append(frozenset(accs))

    df["pfam_set"] = pfam_sets
    df["sprot_set"] = acc_sets
    df["has_ec"] = df["ec"].fillna("").astype(str).str.strip().ne("")
    return df


def eval_ec_free_queries(
    eng: TransformationSearchEngine,
    meta: pd.DataFrame,
    query_fp_idxs: list[int],
    top_k: int = 20,
    rerank_pool: int = 80,
) -> pd.DataFrame:
    exact_mask = (meta["has_wildcard"].values == 0)
    # Restrict candidate pool to Rhea-linked exact reactions with Pfam annotations
    # so every candidate has an observable protein-family label (fair to all methods)
    has_pfam_mask = np.array([len(s) > 0 for s in meta["pfam_set"]], dtype=bool)
    pool_mask = exact_mask & has_pfam_mask
    pool_idxs = np.where(pool_mask)[0]

    tid_arr = meta["transformation_id"].values
    coup_arr = meta["energy_coupling"].values
    canon_arr = meta["canonical_rxn_smiles"].values
    strip_arr = meta["stripped_rxn_smiles"].values
    pfam_arr = meta["pfam_set"].tolist()
    sprot_arr = meta["sprot_set"].tolist()

    by_tid: dict[str, np.ndarray] = {}
    by_tid_coup: dict[tuple[str, str], np.ndarray] = {}
    tmp_tid: dict[str, list[int]] = collections.defaultdict(list)
    tmp_tc: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for i in pool_idxs:
        ii = int(i)
        tmp_tid[tid_arr[ii]].append(ii)
        tmp_tc[(tid_arr[ii], coup_arr[ii])].append(ii)
    for k, v in tmp_tid.items():
        by_tid[k] = np.array(v, dtype=np.int32)
    for k, v in tmp_tc.items():
        by_tid_coup[k] = np.array(v, dtype=np.int32)

    rxnfp_pool_idxs = np.where(pool_mask & eng.rxnfp_mask)[0]

    methods = [
        "1_raw_drfp",
        "2_raw_ecfp4_diff",
        "3_raw_rxnfp",
        "4_stage1_fg_drfp",
        "5_stage1_fg_ec_stripped_drfp",
        "6_gated_substrate_tanimoto",
        "7_gated_substrate_min",
    ]
    rows: list[dict] = []

    for q_idx in query_fp_idxs:
        q_pfam = pfam_arr[q_idx]
        q_sprot = sprot_arr[q_idx]
        q_tid = tid_arr[q_idx]
        q_coup = coup_arr[q_idx]
        q_canon = canon_arr[q_idx]
        q_strip = strip_arr[q_idx]

        def _non_leaky(pool: np.ndarray) -> np.ndarray:
            m = pool != q_idx
            if q_canon:
                m &= canon_arr[pool] != q_canon
            if q_strip:
                m &= strip_arr[pool] != q_strip
            return m

        def _top_k(pool: np.ndarray, scores: np.ndarray) -> np.ndarray:
            m = _non_leaky(pool)
            pf, sf = pool[m], scores[m]
            if len(pf) == 0:
                return np.array([], dtype=np.int32)
            return pf[np.argsort(-sf, kind="mergesort")[:top_k]]

        # 1. Raw DRFP
        s1 = drfp_tanimoto_batch(
            eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]),
            eng.drfp_packed[pool_idxs], eng.drfp_popcount[pool_idxs],
        )
        r1 = _top_k(pool_idxs, s1)

        # 2. Raw chiral ECFP4-diff
        s2 = eng.ecfp4_diff_unit[pool_idxs] @ eng.ecfp4_diff_unit[q_idx]
        if float(eng.ecfp4_diff_norm[q_idx]) <= 0.0:
            s2 = np.zeros_like(s2)
        else:
            s2 = np.where(eng.ecfp4_diff_norm[pool_idxs] > 0.0, s2, 0.0)
        r2 = _top_k(pool_idxs, s2)

        # 3. Raw RXNFP
        if eng.rxnfp_mask[q_idx]:
            s3 = eng.rxnfp_unit[rxnfp_pool_idxs] @ eng.rxnfp_unit[q_idx]
            r3 = _top_k(rxnfp_pool_idxs, s3)
        else:
            r3 = None

        # 4. Stage-1 FG + DRFP
        p4 = by_tid.get(q_tid, np.array([], dtype=np.int32))
        if not np.any(_non_leaky(p4)):
            p4 = pool_idxs
        s4 = drfp_tanimoto_batch(
            eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]),
            eng.drfp_packed[p4], eng.drfp_popcount[p4],
        )
        r4 = _top_k(p4, s4)

        # 5. Stage-1 FG + Coupling + Stripped DRFP
        p5 = by_tid_coup.get((q_tid, q_coup), np.array([], dtype=np.int32))
        if not np.any(_non_leaky(p5)):
            p5 = p4
        s5 = drfp_tanimoto_batch(
            eng.stripped_drfp_packed[q_idx], int(eng.stripped_drfp_popcount[q_idx]),
            eng.stripped_drfp_packed[p5], eng.stripped_drfp_popcount[p5],
        )
        r5 = _top_k(p5, s5)

        # 6 & 7. Production weight-free gated substrate ranking (NO composite weights!)
        m5 = _non_leaky(p5)
        p5_f, s5_f = p5[m5], s5[m5]
        if len(p5_f) == 0:
            r6 = np.array([], dtype=np.int32)
            r7 = np.array([], dtype=np.int32)
        else:
            if len(p5_f) > max(rerank_pool * 4, 320):
                pre_ord = np.argsort(-s5_f, kind="mergesort")[: max(rerank_pool * 4, 320)]
                cand_idxs = p5_f[pre_ord]
            else:
                cand_idxs = p5_f
            scope_m = {int(i): "same_type" for i in cand_idxs.tolist()}
            fg_m = {int(i): 1.0 for i in cand_idxs.tolist()}
            r6, _, sub_cache, _ = rank_gated_candidates(
                cand_idxs=cand_idxs,
                scope_map=scope_m,
                fg_jacc_map=fg_m,
                metric="substrate",
                top_k=top_k,
                query_stripped_smi=q_strip,
                cand_stripped_smiles=strip_arr,
                q_drfp_packed=eng.stripped_drfp_packed[q_idx],
                q_drfp_pop=int(eng.stripped_drfp_popcount[q_idx]),
                drfp_mat=eng.stripped_drfp_packed,
                drfp_pop_arr=eng.stripped_drfp_popcount,
                q_ecfp_unit=eng.stripped_ecfp4_diff_unit[q_idx],
                q_ecfp_norm=float(eng.stripped_ecfp4_diff_norm[q_idx]),
                ecfp_unit_mat=eng.stripped_ecfp4_diff_unit,
                ecfp_norm_arr=eng.stripped_ecfp4_diff_norm,
            )
            r7, _, _, _ = rank_gated_candidates(
                cand_idxs=cand_idxs,
                scope_map=scope_m,
                fg_jacc_map=fg_m,
                metric="substrate_min",
                top_k=top_k,
                query_stripped_smi=q_strip,
                cand_stripped_smiles=strip_arr,
                q_drfp_packed=eng.stripped_drfp_packed[q_idx],
                q_drfp_pop=int(eng.stripped_drfp_popcount[q_idx]),
                drfp_mat=eng.stripped_drfp_packed,
                drfp_pop_arr=eng.stripped_drfp_popcount,
                q_ecfp_unit=eng.stripped_ecfp4_diff_unit[q_idx],
                q_ecfp_norm=float(eng.stripped_ecfp4_diff_norm[q_idx]),
                ecfp_unit_mat=eng.stripped_ecfp4_diff_unit,
                ecfp_norm_arr=eng.stripped_ecfp4_diff_norm,
                sub_metrics_cache=sub_cache,
            )

        for mname, ranked in zip(methods, (r1, r2, r3, r4, r5, r6, r7)):
            if ranked is None or len(ranked) == 0:
                continue
            top1 = int(ranked[0])
            pf1 = 1.0 if (q_pfam & pfam_arr[top1]) else 0.0
            pf5 = float(np.mean([1.0 if (q_pfam & pfam_arr[int(i)]) else 0.0 for i in ranked[:5]]))
            mrr = 0.0
            for rk, i in enumerate(ranked[:20], start=1):
                if q_pfam & pfam_arr[int(i)]:
                    mrr = 1.0 / rk
                    break
            sprot_hit5 = 1.0 if any(q_sprot & sprot_arr[int(i)] for i in ranked[:5]) else 0.0
            coup1 = 1.0 if (coup_arr[top1] == q_coup) else 0.0
            sm1 = compute_whole_substrate_similarity(q_strip, strip_arr[top1])
            rows.append({
                "method": mname,
                "pfam_p1": pf1,
                "pfam_p5": pf5,
                "pfam_mrr": mrr,
                "sprot_hit5": sprot_hit5,
                "coupling_acc1": coup1,
                "top1_sub_tan": float(sm1["sp_rms_tanimoto"]),
                "top1_charge_ok": 1.0 if sm1["charge_compatible"] else 0.0,
            })

    res_df = pd.DataFrame(rows)
    rng_boot = np.random.default_rng(12345)

    def _boot_ci(vals: np.ndarray, n_boot: int = 500) -> float:
        if len(vals) < 2:
            return 0.0
        idx = rng_boot.integers(0, len(vals), size=(n_boot, len(vals)))
        return round(float(1.96 * vals[idx].mean(axis=1).std(ddof=1)), 4)

    out_rows = []
    for m in methods:
        sub = res_df[res_df["method"] == m]
        if sub.empty:
            continue
        out_rows.append({
            "method": m,
            "n_queries": len(sub),
            "pfam_p1": round(float(sub["pfam_p1"].mean()), 4),
            "pfam_p1_ci95": _boot_ci(sub["pfam_p1"].values),
            "pfam_p5": round(float(sub["pfam_p5"].mean()), 4),
            "pfam_mrr": round(float(sub["pfam_mrr"].mean()), 4),
            "sprot_hit5": round(float(sub["sprot_hit5"].mean()), 4),
            "coupling_acc1": round(float(sub["coupling_acc1"].mean()), 4),
            "top1_sub_tan": round(float(sub["top1_sub_tan"].mean()), 4),
            "top1_charge_ok": round(float(sub["top1_charge_ok"].mean()), 4),
        })
    return pd.DataFrame(out_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run EC-free Pfam & Swiss-Prot retrieval benchmark")
    ap.add_argument("--n-queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng = TransformationSearchEngine(db_path=DEFAULT_DB, fp_path=DEFAULT_FP, read_only=True)
    meta = load_corpus_with_pfam(DEFAULT_DB, DEFAULT_CORPUS, DEFAULT_RHEA_PFAM)

    exact_pfam = meta[(meta["has_wildcard"] == 0) & (meta["pfam_set"].map(len) > 0)]
    print(
        f"Exact ModelSEED reactions with direct Rhea->Swiss-Prot Pfam ground truth: {len(exact_pfam):,} "
        f"(of which {int((~exact_pfam['has_ec']).sum()):,} have NO EC annotation in ModelSEED)",
        flush=True,
    )

    # Identify reactions whose Pfam family appears in >= 2 distinct non-duplicate-SMILES reactions
    pfam_to_canon: dict[str, set[str]] = collections.defaultdict(set)
    for row in exact_pfam.itertuples(index=False):
        key = row.stripped_rxn_smiles or row.canonical_rxn_smiles or row.rxn_id
        for pf in row.pfam_set:
            pfam_to_canon[pf].add(key)

    eligible = [
        int(row.fp_idx)
        for row in exact_pfam.itertuples(index=False)
        if any(len(pfam_to_canon[pf]) >= 2 for pf in row.pfam_set)
    ]
    eligible_no_ec = [
        int(row.fp_idx)
        for row in exact_pfam[~exact_pfam["has_ec"]].itertuples(index=False)
        if any(len(pfam_to_canon[pf]) >= 2 for pf in row.pfam_set)
    ]

    rng = np.random.default_rng(args.seed)
    q_main = rng.choice(eligible, size=min(args.n_queries, len(eligible)), replace=False).tolist()
    print(f"Running EC-free Pfam/Swiss-Prot benchmark on {len(q_main)} reactions (zero EC used)...", flush=True)
    df_main = eval_ec_free_queries(eng, meta, q_main)
    df_main.to_csv(OUT_DIR / "ec_free_pfam_benchmark.tsv", sep="\t", index=False)
    print("\n=== EC-Free Rhea -> Swiss-Prot Pfam Retrieval (All Eligible) ===")
    print(df_main.to_string(index=False))

    if len(eligible_no_ec) >= 20:
        q_no_ec = rng.choice(eligible_no_ec, size=min(1000, len(eligible_no_ec)), replace=False).tolist()
        print(f"\nRunning EC-Unannotated ModelSEED subset ({len(q_no_ec)} reactions with NO EC)...", flush=True)
        df_noec = eval_ec_free_queries(eng, meta, q_no_ec)
        df_noec.to_csv(OUT_DIR / "ec_free_pfam_no_ec_subset.tsv", sep="\t", index=False)
        print("\n=== EC-Unannotated ModelSEED Subset (No EC in ModelSEED) ===")
        print(df_noec.to_string(index=False))

    eng.close()
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
