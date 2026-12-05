#!/usr/bin/env python
"""Head-to-Head De-Orphaning Benchmark on EnzymeCAGE's Official `Orphan-335` Dataset.

Evaluates true EC-free temporal reaction-to-enzyme retrieval on the 335 real
orphan reactions newly annotated in Rhea between 2023-07-12 and 2025-02-05
(`benchmarks/external/EnzymeCAGE/dataset/internal-test-set/Orphan-335/Orphan-335.csv`),
using STRICTLY the historical `RHEA/2023-07-12/rhea_rxn2uids.csv` database
(zero future leakage, zero EC numbers used).

Compares:
  1. EnzymeCAGE's official `retrieve.py` (`getRSim` greedy all-species Morgan Tanimoto)
  2. Raw DRFP on RHEA 2023-07-12
  3. Raw Chiral ECFP4-diff on RHEA 2023-07-12
  4. `enzyme_discovery` (Stage-1 FG + Thermodynamic Coupling + Stage-2a/2b Combined)

Evaluates 100% EC-free biological ground truth against the newly annotated
enzymes in `RHEA/2025-02-05/rhea_rxn2uids.csv`:
  - Exact Active UniProt Sequence Hit@1 / Hit@5 / Hit@10 / Hit@20 & MRR (reaction-level rank)
  - Pfam Catalytic Domain Hit@1 / Hit@5 / Hit@10 & MRR (via UniProt Swiss-Prot Pfam map)
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as fpg

from bench_ec_free_pfam import load_rhea_to_sprot_pfam
from enzyme_discovery.chemistry import fg_panel as F
from enzyme_discovery.retrieval.fingerprints import (
    FP_DIM,
    PACKED_BYTES,
    canonicalize_direction,
    compute_drfp_packed,
    compute_ecfp4_diff,
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
)
from enzyme_discovery.retrieval.ranking import rank_gated_candidates

REPO_ROOT = Path(__file__).resolve().parent.parent
ECAGE_DIR = REPO_ROOT / "benchmarks" / "external" / "EnzymeCAGE" / "dataset"
ORPHAN_CSV = ECAGE_DIR / "internal-test-set" / "Orphan-335" / "Orphan-335.csv"
DB23_CSV = ECAGE_DIR / "RHEA" / "2023-07-12" / "rhea_rxn2uids.csv"
DB25_CSV = ECAGE_DIR / "RHEA" / "2025-02-05" / "rhea_rxn2uids.csv"
RHEA_PFAM_GZ = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

_MORGAN = fpg.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def _load_orphan_reference_sets() -> tuple[
    dict[int, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    list[str],
    list[str],
    list[int],
]:
    """Load temporal reference and ground-truth sets without mixing their roles."""
    # 1. Load Orphan-335 queries + 2025 ground-truth UniProt sets + 2023 reference DB
    orphan_df = pd.read_csv(ORPHAN_CSV)
    db23 = pd.read_csv(DB23_CSV, usecols=["RHEA_ID", "CANO_RXN_SMILES", "UniprotID"])
    db25 = pd.read_csv(DB25_CSV, usecols=["RHEA_ID", "CANO_RXN_SMILES", "UniprotID"])

    # Map RHEA_ID -> ground-truth UniProtIDs in 2025-02-05
    gt_uids_by_rhea: dict[int, set[str]] = collections.defaultdict(set)
    for rid, uid in zip(db25["RHEA_ID"], db25["UniprotID"].astype(str)):
        gt_uids_by_rhea[int(rid)].add(uid)
    for rid, uid in zip(orphan_df["RHEA_ID"], orphan_df["UniprotID"].astype(str)):
        gt_uids_by_rhea[int(rid)].add(uid)

    # Build 2023 reference reactions: unique CANO_RXN_SMILES -> (uids, rhea_ids)
    db23_uids: dict[str, set[str]] = collections.defaultdict(set)
    db23_rheas: dict[str, set[str]] = collections.defaultdict(set)
    for rid, smi, uid in zip(
        db23["RHEA_ID"],
        db23["CANO_RXN_SMILES"].astype(str),
        db23["UniprotID"].astype(str),
    ):
        db23_uids[smi].add(uid)
        db23_rheas[smi].add(str(int(rid)))

    ref_smis = sorted(db23_uids.keys())
    q_smis = orphan_df["CANO_RXN_SMILES"].astype(str).tolist()
    q_rheas = [int(r) for r in orphan_df["RHEA_ID"]]
    return gt_uids_by_rhea, db23_uids, db23_rheas, ref_smis, q_smis, q_rheas


def _featurize_species_worker(smis: list[str]) -> dict[str, dict]:
    return {s: F.featurize_species(s, wildcard="balanced_methyl") for s in smis}


def _fp_chunk_worker(chunk: list[tuple[int, str, str]]):
    idxs = [c[0] for c in chunk]
    full_smis = [c[1] for c in chunk]
    strip_smis = [c[2] for c in chunk]
    ff, pf = compute_drfp_packed(full_smis)
    fs, ps = compute_drfp_packed(strip_smis)
    eu = np.zeros((len(chunk), FP_DIM), dtype=np.float32)
    en = np.zeros((len(chunk),), dtype=np.float32)
    seu = np.zeros((len(chunk), FP_DIM), dtype=np.float32)
    sen = np.zeros((len(chunk),), dtype=np.float32)
    for i, (f_s, s_s) in enumerate(zip(full_smis, strip_smis)):
        eu[i], en[i] = compute_ecfp4_diff(f_s)
        seu[i], sen[i] = compute_ecfp4_diff(s_s)
    return idxs, ff, pf, fs, ps, eu, en, seu, sen


def _side_fps(rxn_smi: str) -> tuple[list, list]:
    if ">>" not in rxn_smi:
        return [], []
    lhs, rhs = rxn_smi.split(">>", 1)
    l_fps, r_fps = [], []
    for s in lhs.split("."):
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None and m.GetNumHeavyAtoms() > 0:
            l_fps.append(_MORGAN.GetFingerprint(m))
    for s in rhs.split("."):
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None and m.GetNumHeavyAtoms() > 0:
            r_fps.append(_MORGAN.GetFingerprint(m))
    return l_fps, r_fps


def _greedy_side_sim(fps_a: list, fps_b: list) -> float:
    """Faithful reproduction of EnzymeCAGE/retrieve.py `getRSim` greedy pairing."""
    if not fps_a or not fps_b:
        return 0.0
    pairs = []
    for i, fa in enumerate(fps_a):
        sims = DataStructs.BulkTanimotoSimilarity(fa, fps_b)
        for j, sc in enumerate(sims):
            pairs.append((sc, i, j))
    pairs.sort(key=lambda x: -x[0])
    used_a, used_b = set(), set()
    best = [0.0] * len(fps_a)
    for sc, i, j in pairs:
        if i not in used_a and j not in used_b:
            best[i] = sc
            used_a.add(i)
            used_b.add(j)
    return sum(best) / len(fps_a)


def enzymecage_getrsim(q_l: list, q_r: list, c_l: list, c_r: list) -> float:
    s1 = math.sqrt(
        _greedy_side_sim(q_l, c_l) ** 2 + _greedy_side_sim(q_r, c_r) ** 2
    ) / math.sqrt(2.0)
    s2 = math.sqrt(
        _greedy_side_sim(q_l, c_r) ** 2 + _greedy_side_sim(q_r, c_l) ** 2
    ) / math.sqrt(2.0)
    return max(s1, s2)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Benchmark EnzymeCAGE retrieve.py vs enzyme_discovery on Orphan-335"
    )
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cof_table = F.load_cofactor_table(None)
    rhea_pfams, _ = load_rhea_to_sprot_pfam(RHEA_PFAM_GZ)

    gt_uids_by_rhea, db23_uids, db23_rheas, ref_smis, q_smis, q_rheas = (
        _load_orphan_reference_sets()
    )

    print(
        f"Loaded Orphan-335 ({len(q_smis)} orphan reactions) vs RHEA 2023-07-12 ({len(ref_smis):,} unique reference reactions)",
        flush=True,
    )

    # 2. Featurize all ref + query reactions in parallel
    all_smis = ref_smis + q_smis
    uniq_sp: set[str] = set()
    for smi in all_smis:
        sp = F.split_rxn(smi)
        if sp:
            uniq_sp.update(sp[0])
            uniq_sp.update(sp[1])
    sp_list = sorted(uniq_sp)
    csz = max(1, (len(sp_list) + args.workers * 8 - 1) // (args.workers * 8))
    feats: dict[str, dict] = {}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for part in pool.imap_unordered(
            _featurize_species_worker,
            [sp_list[i : i + csz] for i in range(0, len(sp_list), csz)],
        ):
            feats.update(part)

    recs = []
    fp_jobs = []
    for idx, smi in enumerate(all_smis):
        r = F.assemble(smi, feats, cof_table, wildcard="balanced_methyl")
        if r.status == "ok":
            sig_tup = F.signature(r.delta)
            canon_sig, flipped = F.fold(sig_tup) if sig_tup else ((), False)
            cf = canonicalize_direction(smi, int(flipped))
            cs = canonicalize_direction(r.stripped_smiles or smi, int(flipped))
            recs.append(
                {
                    "status": "ok",
                    "canon_sig": canon_sig,
                    "signed_tokens": frozenset((t, int(s)) for t, s in canon_sig),
                    "energy_coupling": r.energy_coupling,
                    "exact_cofactors": frozenset(r.exact_cofactor.keys()),
                    "canon_full": cf,
                    "canon_strip": cs,
                }
            )
            fp_jobs.append((idx, cf, cs))
        else:
            recs.append(
                {
                    "status": r.status,
                    "canon_sig": (),
                    "signed_tokens": frozenset(),
                    "energy_coupling": "",
                    "exact_cofactors": frozenset(),
                    "canon_full": smi,
                    "canon_strip": smi,
                }
            )
            fp_jobs.append((idx, smi, smi))

    n_all = len(all_smis)
    drfp_full = np.zeros((n_all, PACKED_BYTES), dtype=np.uint8)
    pop_full = np.zeros((n_all,), dtype=np.int32)
    drfp_strip = np.zeros((n_all, PACKED_BYTES), dtype=np.uint8)
    pop_strip = np.zeros((n_all,), dtype=np.int32)
    ecfp_u = np.zeros((n_all, FP_DIM), dtype=np.float32)
    ecfp_n = np.zeros((n_all,), dtype=np.float32)
    secfp_u = np.zeros((n_all, FP_DIM), dtype=np.float32)
    secfp_n = np.zeros((n_all,), dtype=np.float32)
    with mp.get_context("fork").Pool(args.workers) as pool:
        for idxs, ff, pf, fs, ps, eu, en, seu, sen in pool.imap_unordered(
            _fp_chunk_worker, [fp_jobs[i : i + 128] for i in range(0, n_all, 128)]
        ):
            drfp_full[idxs], pop_full[idxs] = ff, pf
            drfp_strip[idxs], pop_strip[idxs] = fs, ps
            ecfp_u[idxs], ecfp_n[idxs] = eu, en
            secfp_u[idxs], secfp_n[idxs] = seu, sen

    n_ref = len(ref_smis)
    ref_recs = recs[:n_ref]
    q_recs = recs[n_ref:]
    ref_pfams = [
        set().union(*(rhea_pfams.get(r, set()) for r in db23_rheas[s]))
        for s in ref_smis
    ]
    ref_uid_sets = [db23_uids[s] for s in ref_smis]
    ref_side_fps = [_side_fps(s) for s in ref_smis]
    ref_strip_fps = [_side_fps(r["canon_strip"]) for r in ref_recs]

    # Pre-index ref reactions by (canon_sig, energy_coupling) and (canon_sig)
    by_sc: dict[tuple, list[int]] = collections.defaultdict(list)
    by_s: dict[tuple, list[int]] = collections.defaultdict(list)
    sig_toks: dict[tuple, frozenset] = {}
    for i, r in enumerate(ref_recs):
        if r["status"] == "ok":
            by_sc[(r["canon_sig"], r["energy_coupling"])].append(i)
            by_s[r["canon_sig"]].append(i)
            if r["canon_sig"] and r["canon_sig"] not in sig_toks:
                sig_toks[r["canon_sig"]] = r["signed_tokens"]
    by_sc_arr = {k: np.array(v, dtype=np.int32) for k, v in by_sc.items()}
    by_s_arr = {k: np.array(v, dtype=np.int32) for k, v in by_s.items()}
    all_ref_arr = np.arange(n_ref, dtype=np.int32)

    methods = [
        "1_enzymecage_getrsim_prefilter",
        "2_raw_drfp",
        "3_raw_ecfp4_diff",
        "4_enzyme_discovery_gated_substrate",
    ]
    ref_strip_list = [r["canon_strip"] for r in ref_recs]
    eval_rows = []
    for qi in range(len(q_smis)):
        q_idx = n_ref + qi
        q_smi = q_smis[qi]
        q_rhea = q_rheas[qi]
        gt_uids = gt_uids_by_rhea[q_rhea]
        gt_pfams = rhea_pfams.get(str(q_rhea), set())
        q_rec = q_recs[qi]

        # Exclude exact same SMILES (raw, canonical, or stripped) if present in 2023 DB
        q_cf = q_rec["canon_full"]
        q_cs = q_rec["canon_strip"]
        valid_mask = np.array(
            [
                s != q_smi
                and ref_recs[i]["canon_full"] != q_cf
                and ref_recs[i]["canon_strip"] != q_cs
                for i, s in enumerate(ref_smis)
            ],
            dtype=bool,
        )
        valid_ref = all_ref_arr[valid_mask]

        # 1. EnzymeCAGE retrieve.py getRSim (Stage-1 retrieval pre-filter, NOT full 3D GNN)
        q_l, q_r = _side_fps(q_smi)
        s_getrsim = np.array(
            [
                enzymecage_getrsim(q_l, q_r, ref_side_fps[i][0], ref_side_fps[i][1])
                for i in valid_ref
            ],
            dtype=np.float32,
        )
        r_getrsim = valid_ref[np.argsort(-s_getrsim, kind="mergesort")[:20]]

        # 2. Raw DRFP
        s_drfp = drfp_tanimoto_batch(
            drfp_full[q_idx],
            int(pop_full[q_idx]),
            drfp_full[valid_ref],
            pop_full[valid_ref],
        )
        r_drfp = valid_ref[np.argsort(-s_drfp, kind="mergesort")[:20]]

        # 3. Raw Chiral ECFP4-diff
        if float(ecfp_n[q_idx]) > 0.0:
            s_ecfp = ecfp_u[valid_ref] @ ecfp_u[q_idx]
            s_ecfp = np.where(ecfp_n[valid_ref] > 0.0, s_ecfp, 0.0)
        else:
            s_ecfp = np.zeros(len(valid_ref), dtype=np.float32)
        r_ecfp = valid_ref[np.argsort(-s_ecfp, kind="mergesort")[:20]]

        # 4. Production enzyme_discovery: Stage-1 mechanistic + coupling gate ->
        #    weight-free hierarchical pure substrate ranking (ZERO composite weights!)
        scope_m: dict[int, str] = {}
        fg_m: dict[int, float] = {}
        valid_set = set(valid_ref.tolist())
        if q_rec["status"] == "ok":
            q_sig = q_rec["canon_sig"]
            q_coup = q_rec["energy_coupling"]
            q_toks = q_rec["signed_tokens"]
            neg_q_toks = frozenset((t, -s) for t, s in q_toks)

            # Tier 2: exact FG + energy coupling
            for i in list(by_sc_arr.get((q_sig, q_coup), ())):
                if i in valid_set:
                    scope_m[int(i)] = "same_type"
                    fg_m[int(i)] = 1.0
            # Fallback within exact FG class if < 20
            if len(scope_m) < 20:
                for i in list(by_s_arr.get(q_sig, ())):
                    if i in valid_set and int(i) not in scope_m:
                        scope_m[int(i)] = "same_type"
                        fg_m[int(i)] = 1.0
            # Tier 1: token_overlap neighbors if < 20
            if len(scope_m) < 20 and q_toks:
                scored = []
                for csig, ctoks in sig_toks.items():
                    if csig == q_sig or not ctoks:
                        continue
                    j = max(
                        len(q_toks & ctoks) / len(q_toks | ctoks),
                        len(neg_q_toks & ctoks) / len(neg_q_toks | ctoks),
                    )
                    if j > 0.0:
                        scored.append((j, csig))
                scored.sort(key=lambda x: -x[0])
                for j, csig in scored[:20]:
                    for i in list(by_s_arr.get(csig, ())):
                        if i in valid_set and int(i) not in scope_m:
                            scope_m[int(i)] = "token_overlap"
                            fg_m[int(i)] = j
                    if len(scope_m) >= 250:
                        break
        # Tier 0: corpus fallback if still < 20
        if len(scope_m) < 20:
            sd_all = drfp_tanimoto_batch(
                drfp_strip[q_idx],
                int(pop_strip[q_idx]),
                drfp_strip[valid_ref],
                pop_strip[valid_ref],
            )
            for i in valid_ref[np.argsort(-sd_all, kind="mergesort")[:200]].tolist():
                if i not in scope_m:
                    scope_m[i] = "corpus_fallback"
                    fg_m[i] = 0.0

        cand_arr = np.array(sorted(scope_m.keys()), dtype=np.int32)
        if len(cand_arr) > 400:
            s_pre = drfp_tanimoto_batch(
                drfp_strip[q_idx],
                int(pop_strip[q_idx]),
                drfp_strip[cand_arr],
                pop_strip[cand_arr],
            )
            cand_arr = cand_arr[np.argsort(-s_pre, kind="mergesort")[:400]]

        r_ed, _, _, _ = rank_gated_candidates(
            cand_idxs=cand_arr,
            scope_map=scope_m,
            fg_jacc_map=fg_m,
            metric="substrate",
            top_k=20,
            query_stripped_smi=q_cs,
            cand_stripped_smiles=ref_strip_list,
            q_drfp_packed=drfp_strip[q_idx],
            q_drfp_pop=int(pop_strip[q_idx]),
            drfp_mat=drfp_strip[:n_ref],
            drfp_pop_arr=pop_strip[:n_ref],
            q_ecfp_unit=secfp_u[q_idx],
            q_ecfp_norm=float(secfp_n[q_idx]),
            ecfp_unit_mat=secfp_u[:n_ref],
            ecfp_norm_arr=secfp_n[:n_ref],
        )

        for mname, ranked in zip(methods, (r_getrsim, r_drfp, r_ecfp, r_ed)):
            uid_hit1 = 1.0 if (gt_uids & ref_uid_sets[int(ranked[0])]) else 0.0
            uid_hit5 = (
                1.0 if any(gt_uids & ref_uid_sets[int(i)] for i in ranked[:5]) else 0.0
            )
            uid_hit10 = (
                1.0 if any(gt_uids & ref_uid_sets[int(i)] for i in ranked[:10]) else 0.0
            )
            uid_hit20 = (
                1.0 if any(gt_uids & ref_uid_sets[int(i)] for i in ranked[:20]) else 0.0
            )
            uid_mrr = 0.0
            for rk, i in enumerate(ranked[:20], start=1):
                if gt_uids & ref_uid_sets[int(i)]:
                    uid_mrr = 1.0 / rk
                    break

            pf_mrr = np.nan
            pf_hit1 = np.nan
            pf_hit5 = np.nan
            if gt_pfams:
                pf_hit1 = 1.0 if (gt_pfams & ref_pfams[int(ranked[0])]) else 0.0
                pf_hit5 = (
                    1.0
                    if any(gt_pfams & ref_pfams[int(i)] for i in ranked[:5])
                    else 0.0
                )
                pf_mrr = 0.0
                for rk, i in enumerate(ranked[:20], start=1):
                    if gt_pfams & ref_pfams[int(i)]:
                        pf_mrr = 1.0 / rk
                        break

            sm1 = compute_whole_substrate_similarity(
                q_cs, ref_strip_list[int(ranked[0])]
            )
            eval_rows.append(
                {
                    "method": mname,
                    "uid_hit1": uid_hit1,
                    "uid_hit5": uid_hit5,
                    "uid_hit10": uid_hit10,
                    "uid_hit20": uid_hit20,
                    "uid_mrr": uid_mrr,
                    "pfam_hit1": pf_hit1,
                    "pfam_hit5": pf_hit5,
                    "pfam_mrr": pf_mrr,
                    "top1_sub_tan": float(sm1["sp_rms_tanimoto"]),
                    "top1_charge_ok": 1.0 if sm1["charge_compatible"] else 0.0,
                }
            )

    res_df = pd.DataFrame(eval_rows)
    rng_boot = np.random.default_rng(12345)

    def _boot_ci(vals: np.ndarray, n_boot: int = 500) -> float:
        if len(vals) < 2:
            return 0.0
        idx = rng_boot.integers(0, len(vals), size=(n_boot, len(vals)))
        return round(float(1.96 * vals[idx].mean(axis=1).std(ddof=1)), 4)

    out_rows = []
    for m in methods:
        sub = res_df[res_df["method"] == m]
        out_rows.append(
            {
                "method": m,
                "n_orphan": len(sub),
                "uid_hit1": round(float(sub["uid_hit1"].mean()), 4),
                "uid_hit1_ci95": _boot_ci(sub["uid_hit1"].values),
                "uid_hit5": round(float(sub["uid_hit5"].mean()), 4),
                "uid_hit10": round(float(sub["uid_hit10"].mean()), 4),
                "uid_hit20": round(float(sub["uid_hit20"].mean()), 4),
                "uid_mrr": round(float(sub["uid_mrr"].mean()), 4),
                "pfam_hit1": round(float(sub["pfam_hit1"].dropna().mean()), 4),
                "pfam_hit5": round(float(sub["pfam_hit5"].dropna().mean()), 4),
                "pfam_mrr": round(float(sub["pfam_mrr"].dropna().mean()), 4),
                "top1_sub_tan": round(float(sub["top1_sub_tan"].mean()), 4),
                "top1_charge_ok": round(float(sub["top1_charge_ok"].mean()), 4),
            }
        )
    sum_df = pd.DataFrame(out_rows)
    sum_df.to_csv(
        OUT_DIR / "orphan335_enzymecage_comparison.tsv", sep="\t", index=False
    )
    print(
        f"\n=== EnzymeCAGE Orphan-335 De-Orphaning Benchmark (Temporal 2023->2025, Zero EC) [{time.time() - t0:.1f}s] ==="
    )
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
