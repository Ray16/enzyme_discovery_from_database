#!/usr/bin/env python
"""Reproducible JCIM Case Study: Glutarate + Cadaverine Non-Native Amide Synthesis.

Demonstrates Stage-1 FG + thermodynamic coupling (`atp_adp_pi`) + Stage-2a/2b
cofactor-stripped whole-substrate retrieval with asymmetric steric gating
(`max_size_expansion=1.8`, `exclude_self_condensation=True`), cross-referenced
with verified Boltz-2 two-stage geometry results.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from enzyme_discovery import discover_enzymes

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"
GLUT_CAD_RXN = "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O"

BOLTZ_NOV26 = (
    REPO_ROOT.parent
    / "query_amide_synthesis_reaction"
    / "results"
    / "glutarate_cadaverine_20261126"
    / "lambda_fleet"
    / "analysis"
    / "rolling"
    / "candidates.tsv"
)
BOLTZ_DEC02 = (
    REPO_ROOT.parent
    / "query_amide_synthesis_reaction"
    / "results"
    / "glutarate_cadaverine_v3_followup_20261202"
    / "lambda_fleet"
    / "analysis"
    / "rolling"
    / "candidates.tsv"
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = REPO_ROOT / "data" / "transformation_search.db"
    fp_path = REPO_ROOT / "data" / "fingerprints.npz"

    # 1. Unconstrained baseline (full DRFP, no thermodynamic or steric gates)
    base = discover_enzymes(
        rxn_smiles=GLUT_CAD_RXN,
        db_path=db_path,
        fp_path=fp_path,
        metric="drfp",
        strip_cofactors=False,
        exclude_uncoupled_hydrolysis=False,
        max_size_expansion=None,
        exclude_self_condensation=False,
        top_k=20,
    )
    base_hits = base["retrieval"]["hits"]
    n_base_hyd = sum(1 for h in base_hits if h["energy_coupling"] == "hydrolysis_uncoupled")

    # 2. Full mechanistically & sterically gated retrieval
    gated = discover_enzymes(
        rxn_smiles=GLUT_CAD_RXN,
        db_path=db_path,
        fp_path=fp_path,
        metric="combined",
        strip_cofactors=True,
        energy_coupling="atp_adp_pi",
        exclude_uncoupled_hydrolysis=True,
        max_size_expansion=1.8,
        exclude_self_condensation=True,
        top_k=20,
    )
    gated_hits = gated["retrieval"]["hits"]
    df_hits = pd.DataFrame(gated_hits)

    # Cross-reference with verified Boltz-2 two-stage geometry (if present locally)
    boltz_frames = []
    for label, p in [("nov26", BOLTZ_NOV26), ("dec02_v3", BOLTZ_DEC02)]:
        if p.is_file():
            b = pd.read_csv(p, sep="\t")
            b["campaign"] = label
            boltz_frames.append(b)

    boltz_by_rxn = {}
    if boltz_frames:
        bdf = pd.concat(boltz_frames, ignore_index=True)
        rxn_col = "reaction_id" if "reaction_id" in bdf.columns else "rxn_id"
        if rxn_col in bdf.columns:
            for rid, g in bdf.groupby(rxn_col):
                row = {"n_boltz_verified": int(len(g))}
                for col in ("s2_attack_dist_min", "attack_dist_min", "s2_iptm", "iptm", "composite_score"):
                    if col in g.columns:
                        vals = pd.to_numeric(g[col], errors="coerce").dropna()
                        if not vals.empty:
                            row[f"best_{col}"] = round(
                                float(vals.min() if "dist" in col else vals.max()), 3
                            )
                boltz_by_rxn[str(rid)] = row

    df_hits["n_boltz_verified"] = [
        boltz_by_rxn.get(r, {}).get("n_boltz_verified", 0) for r in df_hits["rxn_id"]
    ]
    df_hits.to_csv(OUT_DIR / "case_study_amide_retrieval.tsv", sep="\t", index=False)

    gated_ids = list(df_hits["rxn_id"])
    summary = {
        "target_rxn_smiles": GLUT_CAD_RXN,
        "baseline_top20_hydrolysis_count": n_base_hyd,
        "gated_top20_count": len(gated_ids),
        "gated_top10_rxn_ids": gated_ids[:10],
        "active_hits_retained": {
            rid: (gated_ids.index(rid) + 1 if rid in gated_ids else None)
            for rid in ("rxn05123", "rxn02096", "rxn23366", "rxn47516")
        },
        "known_false_positives_rejected": {
            rid: (rid not in gated_ids)
            for rid in ("rxn00044", "rxn01403", "rxn21314", "rxn22343")
        },
    }
    (OUT_DIR / "case_study_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nTop 10 Gated Hits:")
    cols = [c for c in ("rxn_id", "ec", "name", "score", "substrate_tanimoto", "size_expansion", "n_boltz_verified") if c in df_hits.columns]
    print(df_hits[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
