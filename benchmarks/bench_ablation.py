#!/usr/bin/env python
"""JCIM Multi-EC & TECRDB Ablation Benchmark for `enzyme_discovery`.

Compares 6 retrieval configurations across all 6 EC1 enzyme classes on:
  1. ModelSEED leave-one-reaction-out (stratified across EC 1..6)
  2. External TECRDB thermodynamic reaction benchmark (514 curated reactions)

Outputs clean TSV tables and a compact publication figure to `benchmarks/outputs/`.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import re
import sqlite3
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.fingerprints import (
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
    hybrid_cosine_batch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = REPO_ROOT / "data" / "transformation_search.db"
DEFAULT_FP = REPO_ROOT / "data" / "fingerprints.npz"
DEFAULT_TECRDB = REPO_ROOT.parent / "data" / "shift_tecrdb.parquet"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

EC4_RE = re.compile(r"\b([1-6]\.\d+\.\d+\.\d+)\b")
EC1_NAMES = {
    "1": "EC 1\nOxidoreduct.",
    "2": "EC 2\nTransfer.",
    "3": "EC 3\nHydrol.",
    "4": "EC 4\nLyases",
    "5": "EC 5\nIsomer.",
    "6": "EC 6\nLigases",
}


def extract_ec4_set(ec_raw: str) -> set[str]:
    return set(EC4_RE.findall(ec_raw or ""))


def ec3_set(ec4s: set[str]) -> set[str]:
    return {".".join(e.split(".")[:3]) for e in ec4s}


def load_corpus_metadata(db_path: Path) -> pd.DataFrame:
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
    df["ec4_set"] = [extract_ec4_set(s) for s in df["ec"]]
    df["ec3_set"] = [ec3_set(s) for s in df["ec4_set"]]
    df["ec1"] = [sorted(s)[0].split(".")[0] if s else "" for s in df["ec4_set"]]
    return df


def eval_ranked_hits(
    ranked_fp_idxs: np.ndarray,
    q_ec4: set[str],
    q_ec3: set[str],
    q_coupling: str,
    ec4_arr: list[set[str]],
    ec3_arr: list[set[str]],
    coupling_arr: np.ndarray,
) -> dict[str, float]:
    if len(ranked_fp_idxs) == 0:
        return {"ec4_p1": 0.0, "ec4_p5": 0.0, "ec4_mrr": 0.0, "ec3_p1": 0.0, "coup_acc1": 0.0}
    top1 = int(ranked_fp_idxs[0])
    ec4_p1 = 1.0 if (q_ec4 & ec4_arr[top1]) else 0.0
    ec3_p1 = 1.0 if (q_ec3 & ec3_arr[top1]) else 0.0
    coup_acc1 = 1.0 if (coupling_arr[top1] == q_coupling) else 0.0

    top5 = ranked_fp_idxs[:5]
    ec4_p5 = float(np.mean([1.0 if (q_ec4 & ec4_arr[int(i)]) else 0.0 for i in top5]))

    mrr = 0.0
    for rank, idx in enumerate(ranked_fp_idxs[:20], start=1):
        if q_ec4 & ec4_arr[int(idx)]:
            mrr = 1.0 / rank
            break
    return {
        "ec4_p1": ec4_p1,
        "ec4_p5": ec4_p5,
        "ec4_mrr": mrr,
        "ec3_p1": ec3_p1,
        "coup_acc1": coup_acc1,
    }


def run_ablation_on_queries(
    eng: TransformationSearchEngine,
    meta: pd.DataFrame,
    query_fp_idxs: list[int],
    top_k: int = 20,
    rerank_pool: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_all = len(meta)
    exact_mask = (meta["has_wildcard"].values == 0)
    exact_idxs = np.where(exact_mask)[0]

    tid_arr = meta["transformation_id"].values
    coup_arr = meta["energy_coupling"].values
    ec4_arr = meta["ec4_set"].tolist()
    ec3_arr = meta["ec3_set"].tolist()
    ec1_arr = meta["ec1"].values
    canon_arr = meta["canonical_rxn_smiles"].values
    strip_arr = meta["stripped_rxn_smiles"].values

    # Pre-index exact fp_idxs by (tid) and (tid, energy_coupling)
    by_tid: dict[str, np.ndarray] = {}
    by_tid_coup: dict[tuple[str, str], np.ndarray] = {}
    tmp_tid: dict[str, list[int]] = collections.defaultdict(list)
    tmp_tc: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for i in exact_idxs:
        ii = int(i)
        tmp_tid[tid_arr[ii]].append(ii)
        tmp_tc[(tid_arr[ii], coup_arr[ii])].append(ii)
    for k, v in tmp_tid.items():
        by_tid[k] = np.array(v, dtype=np.int32)
    for k, v in tmp_tc.items():
        by_tid_coup[k] = np.array(v, dtype=np.int32)

    rxnfp_exact_idxs = np.where(exact_mask & eng.rxnfp_mask)[0]

    methods = [
        "1_raw_drfp",
        "2_raw_ecfp4_diff",
        "3_raw_rxnfp",
        "4_stage1_fg_drfp",
        "5_stage1_fg_ec_stripped_drfp",
        "6_full_pipeline_combined",
    ]
    records: list[dict] = []

    for q_idx in query_fp_idxs:
        q_ec4 = ec4_arr[q_idx]
        q_ec3 = ec3_arr[q_idx]
        q_ec1 = ec1_arr[q_idx]
        q_tid = tid_arr[q_idx]
        q_coup = coup_arr[q_idx]
        q_canon = canon_arr[q_idx]
        q_strip = strip_arr[q_idx]

        def _non_leaky_mask(pool: np.ndarray) -> np.ndarray:
            """Strict leakage guard: exclude self rxn_id AND any duplicate
            ModelSEED reaction sharing identical canonical or cofactor-stripped
            reaction SMILES with the query."""
            m = pool != q_idx
            if q_canon:
                m &= canon_arr[pool] != q_canon
            if q_strip:
                m &= strip_arr[pool] != q_strip
            return m

        def _top_k_excl(pool: np.ndarray, scores: np.ndarray, k: int = top_k) -> np.ndarray:
            mask = _non_leaky_mask(pool)
            pool_f = pool[mask]
            sc_f = scores[mask]
            if len(pool_f) == 0:
                return np.array([], dtype=np.int32)
            order = np.argsort(-sc_f, kind="mergesort")[:k]
            return pool_f[order]

        # 1. Raw DRFP (global)
        s1 = drfp_tanimoto_batch(
            eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]),
            eng.drfp_packed[exact_idxs], eng.drfp_popcount[exact_idxs],
        )
        r1 = _top_k_excl(exact_idxs, s1)

        # 2. Raw chiral ECFP4-diff cosine (global)
        s2 = eng.ecfp4_diff_unit[exact_idxs] @ eng.ecfp4_diff_unit[q_idx]
        if float(eng.ecfp4_diff_norm[q_idx]) <= 0.0:
            s2 = np.zeros_like(s2)
        else:
            s2 = np.where(eng.ecfp4_diff_norm[exact_idxs] > 0.0, s2, 0.0)
        r2 = _top_k_excl(exact_idxs, s2)

        # 3. Raw RXNFP (global, when aligned)
        if eng.rxnfp_mask[q_idx]:
            s3 = eng.rxnfp_unit[rxnfp_exact_idxs] @ eng.rxnfp_unit[q_idx]
            r3 = _top_k_excl(rxnfp_exact_idxs, s3)
        else:
            r3 = None

        # 4. Stage-1 FG gate + full DRFP
        p4 = by_tid.get(q_tid, np.array([], dtype=np.int32))
        if len(p4) <= 1:
            p4 = exact_idxs
        s4 = drfp_tanimoto_batch(
            eng.drfp_packed[q_idx], int(eng.drfp_popcount[q_idx]),
            eng.drfp_packed[p4], eng.drfp_popcount[p4],
        )
        r4 = _top_k_excl(p4, s4)

        # 5. Stage-1 FG + energy_coupling gate + cofactor-stripped DRFP
        p5 = by_tid_coup.get((q_tid, q_coup), np.array([], dtype=np.int32))
        if len(p5) <= 1:
            p5 = p4
        s5 = drfp_tanimoto_batch(
            eng.stripped_drfp_packed[q_idx], int(eng.stripped_drfp_popcount[q_idx]),
            eng.stripped_drfp_packed[p5], eng.stripped_drfp_popcount[p5],
        )
        r5 = _top_k_excl(p5, s5)

        # 6. Full pipeline: Stage-1 FG + energy_coupling + Stage-2a/2b combined
        # Rerank top `rerank_pool` by 0.35*stripped_drfp + 0.25*max(0,stripped_ecfp4_diff) + 0.40*substrate_tanimoto
        mask5 = _non_leaky_mask(p5)
        p5_f = p5[mask5]
        s5_f = s5[mask5]
        if len(p5_f) == 0:
            r6 = np.array([], dtype=np.int32)
        else:
            pre_ord = np.argsort(-s5_f, kind="mergesort")[:rerank_pool]
            cand_idxs = p5_f[pre_ord]
            cand_drfp = s5_f[pre_ord]
            if float(eng.stripped_ecfp4_diff_norm[q_idx]) > 0.0:
                raw_ec = eng.stripped_ecfp4_diff_unit[cand_idxs] @ eng.stripped_ecfp4_diff_unit[q_idx]
                cand_ecfp = np.where(eng.stripped_ecfp4_diff_norm[cand_idxs] > 0.0, np.maximum(0.0, raw_ec), 0.0)
            else:
                cand_ecfp = np.zeros(len(cand_idxs), dtype=np.float32)
            comb = np.zeros(len(cand_idxs), dtype=np.float32)
            for pos, c_idx in enumerate(cand_idxs):
                ws = compute_whole_substrate_similarity(q_strip, strip_arr[int(c_idx)])
                comb[pos] = (
                    0.35 * float(cand_drfp[pos])
                    + 0.25 * float(cand_ecfp[pos])
                    + 0.40 * float(ws["substrate_tanimoto"])
                )
            r6 = cand_idxs[np.argsort(-comb, kind="mergesort")[:top_k]]

        for mname, ranked in zip(methods, (r1, r2, r3, r4, r5, r6)):
            if ranked is None:
                continue
            ev = eval_ranked_hits(ranked, q_ec4, q_ec3, q_coup, ec4_arr, ec3_arr, coup_arr)
            ev["method"] = mname
            ev["ec1"] = q_ec1
            ev["q_idx"] = q_idx
            records.append(ev)

    res_df = pd.DataFrame(records)
    summary = (
        res_df.groupby("method", as_index=False)[
            ["ec4_p1", "ec4_p5", "ec4_mrr", "ec3_p1", "coup_acc1"]
        ]
        .agg(["mean", "count"])
    )
    # Flatten multi-index columns cleanly
    flat_rows = []
    for m in methods:
        sub = res_df[res_df["method"] == m]
        flat_rows.append({
            "method": m,
            "n_queries": len(sub),
            "ec4_p1": round(float(sub["ec4_p1"].mean()), 4),
            "ec4_p5": round(float(sub["ec4_p5"].mean()), 4),
            "ec4_mrr": round(float(sub["ec4_mrr"].mean()), 4),
            "ec3_p1": round(float(sub["ec3_p1"].mean()), 4),
            "coupling_acc1": round(float(sub["coup_acc1"].mean()), 4),
        })
    summary_df = pd.DataFrame(flat_rows)

    by_ec1_rows = []
    for ec1 in sorted(res_df["ec1"].unique()):
        for m in methods:
            sub = res_df[(res_df["ec1"] == ec1) & (res_df["method"] == m)]
            if sub.empty:
                continue
            by_ec1_rows.append({
                "ec1": ec1,
                "method": m,
                "n_queries": len(sub),
                "ec4_p1": round(float(sub["ec4_p1"].mean()), 4),
                "ec4_mrr": round(float(sub["ec4_mrr"].mean()), 4),
                "ec3_p1": round(float(sub["ec3_p1"].mean()), 4),
                "coupling_acc1": round(float(sub["coup_acc1"].mean()), 4),
            })
    by_ec1_df = pd.DataFrame(by_ec1_rows)
    return summary_df, by_ec1_df


def make_ablation_figure(summary_df: pd.DataFrame, by_ec1_df: pd.DataFrame, out_png: Path) -> None:
    labels = {
        "1_raw_drfp": "Raw DRFP",
        "2_raw_ecfp4_diff": "Raw ECFP4-diff",
        "3_raw_rxnfp": "RXNFP",
        "4_stage1_fg_drfp": "+Stage-1 FG",
        "5_stage1_fg_ec_stripped_drfp": "+FG +Coupling\n+Strip DRFP",
        "6_full_pipeline_combined": "Full Pipeline\n(Combined)",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Overall Ablation
    x = np.arange(len(summary_df))
    w = 0.26
    ax1.bar(x - w, summary_df["ec4_p1"], width=w, label="EC4 P@1", color="#3b6fb6")
    ax1.bar(x, summary_df["ec4_mrr"], width=w, label="EC4 MRR", color="#7aa6d6")
    ax1.bar(x + w, summary_df["coupling_acc1"], width=w, label="Coupling Acc@1", color="#c94c4c")
    ax1.set_xticks(x)
    ax1.set_xticklabels([labels[m] for m in summary_df["method"]], fontsize=8.5, rotation=18, ha="right")
    ax1.set_ylim(0, 1.16)
    ax1.set_ylabel("Score")
    ax1.set_title("A. Multi-EC Ablation (ModelSEED LORO)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Per-EC1 EC4 P@1 comparison (Raw DRFP vs RXNFP vs Full Pipeline)
    ec1s = sorted(by_ec1_df["ec1"].unique())
    x2 = np.arange(len(ec1s))
    w2 = 0.26
    for offset, m, col, lbl in [
        (-w2, "1_raw_drfp", "#9bb7d4", "Raw DRFP"),
        (0.0, "3_raw_rxnfp", "#6c8ebf", "RXNFP"),
        (w2, "6_full_pipeline_combined", "#b83b3b", "Full Pipeline"),
    ]:
        vals = [
            float(by_ec1_df[(by_ec1_df["ec1"] == e) & (by_ec1_df["method"] == m)]["ec4_p1"].iloc[0])
            for e in ec1s
        ]
        ax2.bar(x2 + offset, vals, width=w2, label=lbl, color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([EC1_NAMES.get(e, f"EC {e}") for e in ec1s], fontsize=8.5)
    ax2.set_ylim(0, 1.16)
    ax2.set_ylabel("EC4 Precision@1")
    ax2.set_title("B. Generalizability Across All 6 EC Classes", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run JCIM multi-EC & TECRDB ablation benchmark")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--fp", type=Path, default=DEFAULT_FP)
    ap.add_argument("--tecrdb", type=Path, default=DEFAULT_TECRDB)
    ap.add_argument("--per-ec1", type=int, default=120, help="Stratified queries per EC1 class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    t0 = time.time()
    args.outdir.mkdir(parents=True, exist_ok=True)
    eng = TransformationSearchEngine(db_path=args.db, fp_path=args.fp, read_only=True)
    meta = load_corpus_metadata(args.db)

    # Identify exact reactions with EC4 occurring >= 2 times in exact corpus
    exact_df = meta[meta["has_wildcard"] == 0]
    ec4_counts: collections.Counter[str] = collections.Counter()
    for s in exact_df["ec4_set"]:
        for e in s:
            ec4_counts[e] += 1

    eligible_by_ec1: dict[str, list[int]] = collections.defaultdict(list)
    for row in exact_df.itertuples(index=False):
        if row.ec1 in {"1", "2", "3", "4", "5", "6"} and any(ec4_counts[e] >= 2 for e in row.ec4_set):
            eligible_by_ec1[row.ec1].append(int(row.fp_idx))

    rng = np.random.default_rng(args.seed)
    query_idxs: list[int] = []
    for ec1 in sorted(eligible_by_ec1):
        pool = eligible_by_ec1[ec1]
        take = min(args.per_ec1, len(pool))
        chosen = rng.choice(pool, size=take, replace=False).tolist()
        query_idxs.extend(chosen)

    print(f"Running ModelSEED stratified LORO ablation on {len(query_idxs)} queries across EC 1-6...", flush=True)
    summary_df, by_ec1_df = run_ablation_on_queries(eng, meta, query_idxs)
    summary_df.to_csv(args.outdir / "ablation_modelseed_summary.tsv", sep="\t", index=False)
    by_ec1_df.to_csv(args.outdir / "ablation_modelseed_by_ec1.tsv", sep="\t", index=False)
    print("\n=== ModelSEED Multi-EC LORO Ablation ===")
    print(summary_df.to_string(index=False))

    # External TECRDB benchmark (map ms_rxn -> fp_idx for exact reactions with EC4 >= 2)
    if args.tecrdb.is_file():
        tecr = pd.read_parquet(args.tecrdb)
        rxn_to_fp = dict(zip(exact_df["rxn_id"], exact_df["fp_idx"]))
        tecr_idxs = []
        seen = set()
        for rid in tecr["ms_rxn"].dropna().astype(str):
            fp_i = rxn_to_fp.get(rid)
            if fp_i is not None and fp_i not in seen:
                ec4s = meta.iloc[int(fp_i)]["ec4_set"]
                if ec4s and any(ec4_counts[e] >= 2 for e in ec4s):
                    tecr_idxs.append(int(fp_i))
                    seen.add(fp_i)
        if tecr_idxs:
            print(f"\nRunning external TECRDB ablation on {len(tecr_idxs)} curated reactions...", flush=True)
            tecr_sum, _ = run_ablation_on_queries(eng, meta, tecr_idxs)
            tecr_sum.to_csv(args.outdir / "ablation_tecrdb_summary.tsv", sep="\t", index=False)
            print("\n=== TECRDB Thermodynamic Benchmark ===")
            print(tecr_sum.to_string(index=False))

    fig_path = args.outdir / "fig_jcim_ablation.png"
    make_ablation_figure(summary_df, by_ec1_df, fig_path)
    eng.close()
    print(f"\nSaved outputs + figure to {args.outdir} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
