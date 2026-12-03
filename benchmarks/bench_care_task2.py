#!/usr/bin/env python
"""Official CARE Task 2 (Reaction-to-EC Retrieval) Benchmark vs. Existing Methods.

Evaluates `enzyme_discovery` strictly on the official CARE Task 2 Easy, Medium,
and Hard splits (Yang et al., NeurIPS 2024; `jsunn-y/CARE`), using ONLY each
split's official `*_reaction_train.csv` as the reference database (zero external
data, zero test leakage), and compares directly against the official CARE
baseline predictions:
  - CLIPZyme (3D protein + 2D reaction contrastive model)
  - CREEP (ProtT5 + RXNFP contrastive pretraining)
  - CREEP_text (CREEP with textual reaction descriptions)
  - Similarity (CARE DRFP reaction similarity baseline)
  - ChatGPT (LLM reaction-to-EC)
  - random

Per-reaction features (Stage-1 FG signature, energy_coupling, full & stripped
DRFP) depend ONLY on the individual reaction SMILES, so the union of unique
CARE reaction SMILES is featurized once and then strictly partitioned into
each split's official train/test indices with zero cross-split leakage.

Outputs:
  - benchmarks/outputs/care_task2_comparison.tsv
  - benchmarks/outputs/fig_care_task2.png
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import multiprocessing as mp
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from enzyme_discovery.chemistry import fg_panel as F
from enzyme_discovery.retrieval.fingerprints import (
    PACKED_BYTES,
    canonicalize_direction,
    compute_drfp_packed,
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CARE_DIR = REPO_ROOT / "benchmarks" / "external" / "care_task2"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"


def ec_level(ec: str, level: int) -> str:
    parts = str(ec).strip().split(".")
    if len(parts) < level:
        return ""
    return ".".join(parts[:level])


def evaluate_care_baseline_csv(csv_path: Path) -> dict[str, float]:
    """Compute exact CARE Level 1-4 Top-1 accuracy and Level-4 Top-5 accuracy."""
    df = pd.read_csv(csv_path, low_memory=False)
    true_ecs = df["EC number"].astype(str).str.strip().tolist()
    pred_cols = [c for c in ("0", "1", "2", "3", "4") if c in df.columns]
    top1 = df["0"].astype(str).str.strip().tolist()
    top5 = [
        [str(df.iloc[i][c]).strip() for c in pred_cols]
        for i in range(len(df))
    ]
    n = len(true_ecs)
    res = {"n_test": n}
    for lvl in (4, 3, 2, 1):
        hits = sum(
            1 for t, p in zip(true_ecs, top1) if ec_level(t, lvl) and ec_level(t, lvl) == ec_level(p, lvl)
        )
        res[f"ec{lvl}_top1"] = round(hits / max(1, n), 4)
    hits5 = sum(
        1 for t, ps in zip(true_ecs, top5) if any(ec_level(t, 4) == ec_level(p, 4) for p in ps)
    )
    res["ec4_top5"] = round(hits5 / max(1, n), 4)
    return res


def _featurize_species_worker(smis: list[str]) -> dict[str, dict]:
    return {s: F.featurize_species(s, wildcard="balanced_methyl") for s in smis}


def _drfp_chunk_worker(chunk: list[tuple[int, str, str]]):
    idxs = [c[0] for c in chunk]
    full_smis = [c[1] for c in chunk]
    strip_smis = [c[2] for c in chunk]
    fp_full, pop_full = compute_drfp_packed(full_smis)
    fp_strip, pop_strip = compute_drfp_packed(strip_smis)
    return idxs, fp_full, pop_full, fp_strip, pop_strip


def featurize_reaction_union(
    rxn_smiles_list: list[str],
    cof_table: dict,
    workers: int = 8,
):
    """Featurize every unique reaction SMILES once (purely per-reaction, zero label use)."""
    t0 = time.time()
    uniq_sp: set[str] = set()
    for smi in rxn_smiles_list:
        sp = F.split_rxn(smi)
        if sp:
            uniq_sp.update(sp[0])
            uniq_sp.update(sp[1])
    sp_list = sorted(uniq_sp)
    print(f"Featurizing {len(sp_list):,} unique species across {len(rxn_smiles_list):,} unique CARE reactions...", flush=True)
    chunk_sz = max(1, (len(sp_list) + workers * 8 - 1) // (workers * 8))
    sp_chunks = [sp_list[i : i + chunk_sz] for i in range(0, len(sp_list), chunk_sz)]
    feats: dict[str, dict] = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for part in pool.imap_unordered(_featurize_species_worker, sp_chunks):
            feats.update(part)
    print(f"  species done in {time.time() - t0:.1f}s; assembling Stage-1 signatures...", flush=True)

    records = []
    fp_jobs = []
    for idx, smi in enumerate(rxn_smiles_list):
        r = F.assemble(smi, feats, cof_table, wildcard="balanced_methyl")
        if r.status == "ok":
            sig_tup = F.signature(r.delta)
            canon_sig, flipped = F.fold(sig_tup) if sig_tup else ((), False)
            canon_full = canonicalize_direction(smi, int(flipped))
            canon_strip = canonicalize_direction(r.stripped_smiles or smi, int(flipped))
            signed_tokens = frozenset((t, int(s)) for t, s in canon_sig)
            records.append({
                "status": "ok",
                "canon_sig": canon_sig,
                "signed_tokens": signed_tokens,
                "energy_coupling": r.energy_coupling,
                "exact_cofactors": frozenset(r.exact_cofactor.keys()),
                "canon_full": canon_full,
                "canon_strip": canon_strip,
            })
            fp_jobs.append((idx, canon_full, canon_strip))
        else:
            records.append({
                "status": r.status,
                "canon_sig": (),
                "signed_tokens": frozenset(),
                "energy_coupling": "",
                "exact_cofactors": frozenset(),
                "canon_full": smi,
                "canon_strip": smi,
            })
            fp_jobs.append((idx, smi, smi))

    n_ok = sum(1 for r in records if r["status"] == "ok")
    print(f"  Stage-1 classified {n_ok:,}/{len(records):,} ({100.0*n_ok/max(1,len(records)):.1f}%). Computing DRFP...", flush=True)

    t_fp = time.time()
    n = len(rxn_smiles_list)
    drfp_full = np.zeros((n, PACKED_BYTES), dtype=np.uint8)
    pop_full = np.zeros((n,), dtype=np.int32)
    drfp_strip = np.zeros((n, PACKED_BYTES), dtype=np.uint8)
    pop_strip = np.zeros((n,), dtype=np.int32)
    fp_chunks = [fp_jobs[i : i + 128] for i in range(0, n, 128)]
    done = 0
    with mp.get_context("fork").Pool(workers) as pool:
        for idxs, ff, pf, fs, ps in pool.imap_unordered(_drfp_chunk_worker, fp_chunks):
            drfp_full[idxs] = ff
            pop_full[idxs] = pf
            drfp_strip[idxs] = fs
            pop_strip[idxs] = ps
            done += len(idxs)
            if done % 10240 < 128 or done == n:
                print(f"  DRFP {done:,}/{n:,} ({time.time() - t_fp:.1f}s)", flush=True)

    return records, drfp_full, pop_full, drfp_strip, pop_strip


def evaluate_split_from_cache(
    split: str,
    smi_to_uid: dict[str, int],
    all_recs: list[dict],
    drfp_full: np.ndarray,
    pop_full: np.ndarray,
    drfp_strip: np.ndarray,
    pop_strip: np.ndarray,
    rerank_pool: int = 60,
) -> dict[str, float]:
    t0 = time.time()
    tr_df = pd.read_csv(CARE_DIR / f"{split}_reaction_train.csv", usecols=["Reaction", "EC number"])
    te_df = pd.read_csv(CARE_DIR / f"{split}_reaction_test.csv", usecols=["Reaction", "EC number"])

    # Strictly use ONLY this split's training reaction -> EC map
    uid_to_ecs: dict[int, list[str]] = collections.defaultdict(list)
    for smi, ec in zip(tr_df["Reaction"].astype(str), tr_df["EC number"].astype(str)):
        u = smi_to_uid[smi]
        ec_s = ec.strip()
        if ec_s not in uid_to_ecs[u]:
            uid_to_ecs[u].append(ec_s)

    tr_uids = sorted(uid_to_ecs.keys())
    tr_uid_arr = np.array(tr_uids, dtype=np.int32)

    by_sig_coup: dict[tuple, list[int]] = collections.defaultdict(list)
    by_sig: dict[tuple, list[int]] = collections.defaultdict(list)
    sig_to_tokens: dict[tuple, frozenset] = {}
    for u in tr_uids:
        r = all_recs[u]
        if r["status"] == "ok":
            by_sig_coup[(r["canon_sig"], r["energy_coupling"])].append(u)
            by_sig[r["canon_sig"]].append(u)
            if r["canon_sig"] and r["canon_sig"] not in sig_to_tokens:
                sig_to_tokens[r["canon_sig"]] = r["signed_tokens"]

    by_sig_coup_arr = {k: np.array(v, dtype=np.int32) for k, v in by_sig_coup.items()}
    by_sig_arr = {k: np.array(v, dtype=np.int32) for k, v in by_sig.items()}

    te_smis = te_df["Reaction"].astype(str).tolist()
    true_ecs = te_df["EC number"].astype(str).str.strip().tolist()

    top1_preds: list[str] = []
    top5_preds: list[list[str]] = []

    for q_smi in te_smis:
        q_uid = smi_to_uid[q_smi]
        qrec = all_recs[q_uid]

        if qrec["status"] == "ok":
            pool = by_sig_coup_arr.get((qrec["canon_sig"], qrec["energy_coupling"]))
            if pool is None or len(pool) == 0:
                pool = by_sig_arr.get(qrec["canon_sig"])
            if (pool is None or len(pool) == 0) and qrec["signed_tokens"]:
                q_toks = qrec["signed_tokens"]
                neg_q = frozenset((t, -s) for t, s in q_toks)
                scored = []
                for csig, ctoks in sig_to_tokens.items():
                    j = max(
                        len(q_toks & ctoks) / len(q_toks | ctoks),
                        len(neg_q & ctoks) / len(neg_q | ctoks),
                    )
                    if j > 0:
                        scored.append((j, csig))
                scored.sort(key=lambda x: -x[0])
                neigh = []
                for _, csig in scored[:15]:
                    neigh.extend(by_sig[csig])
                    if len(neigh) >= 400:
                        break
                pool = np.array(neigh, dtype=np.int32) if neigh else tr_uid_arr
            if pool is None or len(pool) == 0:
                pool = tr_uid_arr
        else:
            pool = tr_uid_arr

        # Strict leakage guard: exclude identical reaction SMILES (uid == q_uid)
        pool_arr = pool[pool != q_uid]
        if len(pool_arr) == 0:
            pool_arr = tr_uid_arr[tr_uid_arr != q_uid]

        s_strip = drfp_tanimoto_batch(
            drfp_strip[q_uid], int(pop_strip[q_uid]),
            drfp_strip[pool_arr], pop_strip[pool_arr],
        )
        s_full = drfp_tanimoto_batch(
            drfp_full[q_uid], int(pop_full[q_uid]),
            drfp_full[pool_arr], pop_full[pool_arr],
        )
        pre_score = 0.7 * s_strip + 0.3 * s_full
        pre_ord = np.argsort(-pre_score, kind="mergesort")[:rerank_pool]
        cand_uids = pool_arr[pre_ord]

        q_strip = qrec["canon_strip"]
        q_ecof = qrec["exact_cofactors"]
        ec_best_score: dict[str, float] = {}
        for pos, cu in enumerate(cand_uids):
            c_uid = int(cu)
            ws = compute_whole_substrate_similarity(q_strip, all_recs[c_uid]["canon_strip"])
            cof_bonus = 0.05 if (q_ecof and q_ecof == all_recs[c_uid]["exact_cofactors"]) else 0.0
            final_s = (
                0.45 * float(s_strip[pre_ord[pos]])
                + 0.15 * float(s_full[pre_ord[pos]])
                + 0.40 * float(ws["substrate_tanimoto"])
                + cof_bonus
            )
            for ec in uid_to_ecs[c_uid]:
                if final_s > ec_best_score.get(ec, -1.0):
                    ec_best_score[ec] = final_s

        ranked_ecs = [ec for ec, _ in sorted(ec_best_score.items(), key=lambda kv: -kv[1])]
        top1_preds.append(ranked_ecs[0] if ranked_ecs else "")
        top5_preds.append(ranked_ecs[:5])

    n = len(true_ecs)
    res = {"n_test": n, "n_train_unique": len(tr_uids), "elapsed_sec": round(time.time() - t0, 1)}
    for lvl in (4, 3, 2, 1):
        hits = sum(
            1 for t, p in zip(true_ecs, top1_preds)
            if ec_level(t, lvl) and ec_level(t, lvl) == ec_level(p, lvl)
        )
        res[f"ec{lvl}_top1"] = round(hits / max(1, n), 4)
    hits5 = sum(
        1 for t, ps in zip(true_ecs, top5_preds)
        if any(ec_level(t, 4) == ec_level(p, 4) for p in ps)
    )
    res["ec4_top5"] = round(hits5 / max(1, n), 4)
    return res


def make_care_figure(df: pd.DataFrame, out_png: Path) -> None:
    splits = ["easy", "medium", "hard"]
    split_titles = {"easy": "Easy Split", "medium": "Medium Split", "hard": "Hard Split (OOD)"}
    methods = [
        ("random", "Random", "#b0b8c1"),
        ("ChatGPT", "ChatGPT", "#9bb7d4"),
        ("Similarity", "DRFP Sim.", "#7aa6d6"),
        ("CLIPZyme", "CLIPZyme", "#4c78a8"),
        ("CREEP", "CREEP", "#2c4d75"),
        ("enzyme_discovery", "enzyme_discovery\n(Ours)", "#c94c4c"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.3), sharey=True)
    for ax, split in zip(axes, splits):
        sub = df[df["split"] == split].set_index("method")
        x = np.arange(len(methods))
        w = 0.36
        ec4 = [float(sub.loc[m, "ec4_top1"]) if m in sub.index else 0.0 for m, _, _ in methods]
        ec3 = [float(sub.loc[m, "ec3_top1"]) if m in sub.index else 0.0 for m, _, _ in methods]
        cols = [c for _, _, c in methods]
        ax.bar(x - w / 2, ec4, width=w, color=cols, edgecolor="none")
        ax.bar(x + w / 2, ec3, width=w, color=cols, alpha=0.42, edgecolor="none", hatch="//")
        for i, v in enumerate(ec4):
            ax.text(i - w / 2, v + 0.015, f"{v*100:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=8.0, rotation=24, ha="right")
        ax.set_title(split_titles[split], fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Top-1 Accuracy (solid = EC4, hatched = EC3)")
    fig.suptitle(
        "CARE Task 2 Benchmark: Reaction-to-EC Retrieval vs. Multimodal & Fingerprint SOTA",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CARE Task 2 benchmark")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cof_table = F.load_cofactor_table(None)

    # Collect union of unique reaction SMILES across all 3 splits
    union_smis: set[str] = set()
    for split in ("easy", "medium", "hard"):
        for part in ("train", "test"):
            df = pd.read_csv(CARE_DIR / f"{split}_reaction_{part}.csv", usecols=["Reaction"])
            union_smis.update(df["Reaction"].astype(str).tolist())
    all_smis = sorted(union_smis)
    smi_to_uid = {s: i for i, s in enumerate(all_smis)}

    all_recs, drfp_full, pop_full, drfp_strip, pop_strip = featurize_reaction_union(
        all_smis, cof_table, workers=args.workers
    )

    rows = []
    for split in ("easy", "medium", "hard"):
        print(f"\n=== CARE Task 2: {split.upper()} split ===", flush=True)
        for method in ("random", "ChatGPT", "Similarity", "CLIPZyme", "CREEP", "CREEP_text"):
            p = CARE_DIR / "baselines" / method / f"{split}_reaction_test_results_df.csv"
            if p.is_file():
                ev = evaluate_care_baseline_csv(p)
                ev.update({"split": split, "method": method})
                rows.append(ev)

        ev_ours = evaluate_split_from_cache(
            split, smi_to_uid, all_recs, drfp_full, pop_full, drfp_strip, pop_strip
        )
        ev_ours.update({"split": split, "method": "enzyme_discovery"})
        rows.append(ev_ours)
        print(
            f"  enzyme_discovery ({split}): EC4={ev_ours['ec4_top1']:.4f} "
            f"(Top-5={ev_ours['ec4_top5']:.4f}), EC3={ev_ours['ec3_top1']:.4f}, "
            f"EC2={ev_ours['ec2_top1']:.4f}, EC1={ev_ours['ec1_top1']:.4f} "
            f"[{ev_ours['elapsed_sec']}s]",
            flush=True,
        )

    df = pd.DataFrame(rows)[
        ["split", "method", "n_test", "ec4_top1", "ec4_top5", "ec3_top1", "ec2_top1", "ec1_top1"]
    ]
    df.to_csv(OUT_DIR / "care_task2_comparison.tsv", sep="\t", index=False)
    make_care_figure(df, OUT_DIR / "fig_care_task2.png")
    print("\n=== Full CARE Task 2 Comparison ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
