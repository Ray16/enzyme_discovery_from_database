#!/usr/bin/env python
"""Case 5 (EC 2 — Transferases): Boltz-2 3D Catalytic Selection vs. Horizyn-1
on Yang et al. 2018 / Goldman 2022 Plant Glycosyltransferases (54 enzymes x 91 acceptors).

Mechanism (agent-specified declarative NACSpec):
  - Co-folded complex: GT Enzyme (Chain A, batched-msa) + Acceptor Substrate (Chain B, pH 7.5)
    + UDP-glucose donor (Chain C, CCD `UPG`).
  - Unvalidated proximity axis (`cat_dist`): Acceptor O/N/S -> UDP-glucose anomeric C1' distance.
  - Confidence axis: Boltz-2 native `pair_chains_iptm` (protein -> acceptor, zero IPSAE2).
  - Weight-free Pareto pairing in `(pair_iptm ↑, -cat_dist ↑)` vs. Horizyn-1 on exact same 5x20 pools.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
HORIZYN_DIR = ROOT / "benchmarks/external/horizyn"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(HORIZYN_DIR))
sys.path.insert(0, str(HORIZYN_DIR / "scripts"))

from bench_custom_reranker_v1 import encode_prott5
from bench_nonnative_esterase import _score_horizyn
from ec_benchmark_utils import evaluate_vs_horizyn, fetch_batched_msas, run_boltz_remote
from enzyme_discovery.structure import (
    AtomSelector,
    DistanceConstraint,
    NACSpec,
    build_boltz_yaml,
    score_nac_ensemble,
)

GT_CSV = ROOT / "benchmarks/external/goldman2022/gt_acceptors_chiral_binary.csv"
OUT_DIR = ROOT / "benchmarks/outputs"
PILOT_DIR = OUT_DIR / "boltz2_ec2_glycosyltransferase"
EMB_CACHE = PILOT_DIR / "prott5_gt.pt"
MSA_SCRIPT = Path("/homes/rzhu/.agents/skills/batched-msa/scripts/batch_msa.py")
BOLTZ_PY = Path("/nfs/lambda_stor_01/homes/rzhu/miniforge3/envs/boltz-2/bin/python")
KIT_DIR = Path("/nfs/lambda_stor_01/homes/rzhu/Tool/uplifting-biomolecular-modeling/boltz2")
GPU_RESERVE = Path("/nfs/lambda_stor_01/homes/rzhu/bin/gpu_reserve")

from reaction_chemistry import glycosylation_reaction as _to_glycosylation_rxn


def _gt_nac_spec() -> NACSpec:
    # Acceptor nucleophilic O/N/S (includes S-glycosyltransferases like thiols) attacking UDP-glucose (UPG) anomeric C1'
    acc_nuc = AtomSelector(chain="B", elements=("O", "N", "S"))
    upg_c1 = AtomSelector(chain="C", atom_names=("C1'", "C1B", "C1"))
    return NACSpec(
        name="glycosyltransfer_udp_glc",
        cofactors=[{"ccd": "UPG"}],
        distances=[DistanceConstraint("acceptor_to_upg_c1", acc_nuc, upg_c1, max_dist=4.5)],
        angles=[],
        ligand_chain_indices=(1,),
        min_pair_iptm=0.35,
    )


def main() -> None:
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_idx = int(os.environ.get("LAMBDA13_GPU", "1"))
    diff_samples = int(os.environ.get("DIFFUSION_SAMPLES", "5"))

    raw = pd.read_csv(GT_CSV)
    uniq_seqs = sorted(raw["SEQ"].astype(str).str.strip().unique().tolist())
    seq_to_id = {s: f"GT_E{i:03d}" for i, s in enumerate(uniq_seqs, start=1)}
    id_to_seq = {v: k for k, v in seq_to_id.items()}

    uniq_subs = sorted(raw["SUBSTRATES"].astype(str).str.strip().unique().tolist())
    sub_to_qid = {s: f"GT_Q{i:03d}" for i, s in enumerate(uniq_subs, start=1)}
    sub_to_rxn = {s: _to_glycosylation_rxn(s) for s in uniq_subs}

    rows = []
    for r in raw.itertuples(index=False):
        seq = str(r.SEQ).strip()
        sub = str(r.SUBSTRATES).strip()
        rows.append({
            "query_id": sub_to_qid[sub],
            "accession": seq_to_id[seq],
            "activity_state": "active" if float(r.Activity) > 0 else "inactive",
            "substrate_smiles": sub,
            "reaction_smiles": sub_to_rxn[sub],
        })
    labels = pd.DataFrame(rows)

    # 1. ProtT5 + Horizyn-1 baseline on all 54 GTs
    if EMB_CACHE.is_file():
        prot_emb = torch.load(EMB_CACHE, map_location="cpu", weights_only=False)
    else:
        prot_emb = encode_prott5(id_to_seq, device="cpu")
        torch.save(prot_emb, EMB_CACHE)

    h_df = _score_horizyn(labels, prot_emb, torch.device("cpu")).rename(columns={"score": "horizyn_score"})
    merged_all = labels.merge(h_df[["query_id", "accession", "horizyn_score"]], on=["query_id", "accession"])

    # 2. Pick 5 diverse acceptors where Horizyn-1's top-20 pool has 4-10 actives
    pilot_tsv = PILOT_DIR / "pilot_panel.tsv"
    if pilot_tsv.is_file():
        pilot_df = pd.read_csv(pilot_tsv, sep="\t")
    else:
        cand_qs = []
        for qid, g in merged_all.groupby("query_id"):
            top20 = g.sort_values("horizyn_score", ascending=False).head(20)
            n_act = int((top20["activity_state"] == "active").sum())
            if 4 <= n_act <= 10:
                sub_smi = str(top20["substrate_smiles"].iloc[0])
                cand_qs.append((qid, n_act, len(sub_smi)))
        cand_qs.sort(key=lambda x: (x[2], x[0]))
        idxs = np.linspace(0, len(cand_qs) - 1, 5, dtype=int)
        chosen = [cand_qs[i][0] for i in idxs]
        parts = [
            merged_all[merged_all["query_id"] == q].sort_values("horizyn_score", ascending=False).head(20)
            for q in chosen
        ]
        pilot_df = pd.concat(parts, ignore_index=True)
        pilot_df.to_csv(pilot_tsv, sep="\t", index=False)

    expected_rxns = pilot_df["substrate_smiles"].map(_to_glycosylation_rxn)
    if not expected_rxns.eq(pilot_df["reaction_smiles"]).all():
        raise ValueError("Cached GT panel reactions are stale; regenerate reactions and Horizyn scores before using this panel")

    print(
        f"[Case 5: EC 2 Glycosyltransferase] Pilot: {pilot_df['query_id'].nunique()} queries x 20 = {len(pilot_df)} pairs "
        f"({(pilot_df['activity_state'] == 'active').sum()} active, {(pilot_df['activity_state'] == 'inactive').sum()} inactive), "
        f"{pilot_df['accession'].nunique()} unique GTs."
    )

    # 3. Batched MSA
    msa_dir = PILOT_DIR / "msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    uniq_accs = sorted(pilot_df["accession"].unique().tolist())
    fasta_path = PILOT_DIR / "gts.fasta"
    fasta_path.write_text("".join(f">{a}\n{id_to_seq[a]}\n" for a in uniq_accs))
    idx_tsv = msa_dir / "index.tsv"
    if not idx_tsv.is_file():
        subprocess.run([str(BOLTZ_PY), str(MSA_SCRIPT), "--fasta", str(fasta_path), "--out", str(msa_dir)], check=True)
    idx_df = pd.read_csv(idx_tsv, sep="\t")
    msa_map = dict(zip(idx_df["id"].astype(str), idx_df["csv"].astype(str)))

    # 4. Write Boltz-2 YAMLs (GT + pH-7.5 acceptor + UDP-glucose UPG)
    spec = _gt_nac_spec()
    yaml_dir = PILOT_DIR / "yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    job_names = []
    for r in pilot_df.itertuples(index=False):
        jname = f"{r.query_id}_{r.accession}"
        job_names.append(jname)
        ypath = yaml_dir / f"{jname}.yaml"
        if not ypath.is_file():
            doc = build_boltz_yaml(
                id_to_seq[str(r.accession)],
                [str(r.substrate_smiles)],
                msa_path=msa_map[str(r.accession)],
                cofactors=spec.cofactors,
                ph75=True,
            )
            ypath.write_text(yaml.safe_dump(doc, sort_keys=False))

    # 5. Run Boltz-2 (5 parallel samples, NO --write_full_pae!)
    host = os.environ.get("BOLTZ_HOST", "lambda6")
    pred_dir = PILOT_DIR / "preds_exact"
    run_boltz_remote(yaml_dir, pred_dir, host=host, gpu_idx=gpu_idx, diff_samples=diff_samples, n_expected=len(job_names))

    # 6. Score with declarative NACSpec + native pair_chains_iptm + Pareto ranking
    score_rows = []
    for r, jname in zip(pilot_df.itertuples(index=False), job_names):
        cifs = sorted(pred_dir.rglob(f"{jname}_model_*.cif"))
        if not cifs:
            continue
        pdir = cifs[0].parent
        confs = [pdir / f"confidence_{jname}_model_{i}.json" for i in range(len(cifs))]
        ens = score_nac_ensemble(cifs, spec, conf_jsons=confs)
        score_rows.append({
            "query_id": str(r.query_id),
            "accession": str(r.accession),
            "activity_state": str(r.activity_state),
            "horizyn_score": float(r.horizyn_score),
            "n_samples": ens["n_samples"],
            "nac_pass_rate": ens["nac_pass_rate"],
            "min_cat_dist": ens["min_cat_dist"],
            "median_cat_dist": ens["median_cat_dist"],
            "mean_pair_iptm": ens["mean_pair_iptm"],
            "confidence_gate_pass": ens["confidence_gate_pass"],
        })
    sc_df = pd.DataFrame(score_rows)
    sc_df.to_csv(PILOT_DIR / "ec2_gt_scores.tsv", sep="\t", index=False)

    evaluate_vs_horizyn(sc_df, "Case 5 (EC 2: Plant Glycosyltransferases, 5x20) vs Horizyn-1")


if __name__ == "__main__":
    main()
