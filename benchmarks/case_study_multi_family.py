#!/usr/bin/env python
"""Multi-Family Generalizability Case Studies Across EC 1-6 (Zero Amide Bias).

Tests `discover_enzymes()` on 7 genuinely non-native target reactions spanning
all six EC classes (none of which exist verbatim in ModelSEED) to verify that
the pipeline retrieves mechanistically, thermodynamically, and sterically valid
enzyme families across the entire enzyme universe.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from enzyme_discovery import classify_reaction, discover_enzymes

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

# Cofactor SMILES for explicit coupled queries
NADH = "NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1"
NAD = "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1"
SAM = "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"
SAH = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O"
ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
AMP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O"
PPI = "O=P(O)(O)OP(=O)(O)O"
COA = "CC(C)(COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O)[C@@H](O)C(=O)NCCC(=O)NCCS"

CASES = [
    {
        "case_id": "EC1_ketoreductase",
        "title": "4-Phenylbutan-2-one asymmetric reduction (NADH)",
        "expected_ec_prefix": "1.1.1.",
        "rxn_smiles": f"CC(=O)CCc1ccccc1.{NADH}>>C[C@H](O)CCc1ccccc1.{NAD}",
        "energy_coupling": "redox",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EC2_transaminase",
        "title": "4-Phenylbutan-2-one omega-transamination (L-Ala -> pyruvate)",
        "expected_ec_prefix": "2.6.1.",
        "rxn_smiles": "CC(=O)CCc1ccccc1.C[C@H](N)C(=O)O>>C[C@H](N)CCc1ccccc1.CC(=O)C(=O)O",
        "energy_coupling": "",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EC2_o_methyltransferase",
        "title": "4-Propylcatechol SAM-dependent O-methylation",
        "expected_ec_prefix": "2.1.1.",
        "rxn_smiles": f"CCCc1ccc(O)c(O)c1.{SAM}>>CCCc1ccc(O)c(OC)c1.{SAH}",
        "energy_coupling": "group_donor",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EC3_esterase",
        "title": "Butyl 4-phenylbutanoate ester hydrolysis",
        "expected_ec_prefix": "3.1.1.",
        "rxn_smiles": "CCCCOC(=O)CCCc1ccccc1.O>>O=C(O)CCCc1ccccc1.CCCCO",
        "energy_coupling": "hydrolysis_uncoupled",
        "exclude_uncoupled_hydrolysis": False,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EC4_decarboxylase",
        "title": "2-Oxohexanoic acid decarboxylation to pentanal + CO2",
        "expected_ec_prefix": "4.1.1.",
        "rxn_smiles": "CCCCC(=O)C(=O)O>>CCCCC=O.O=C=O",
        "energy_coupling": "uncoupled",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 2.0,
    },
    {
        "case_id": "EC5_racemase",
        "title": "L-Norleucine -> D-norleucine racemization",
        "expected_ec_prefix": "5.1.1.",
        "rxn_smiles": "CCCC[C@H](N)C(=O)O>>CCCC[C@@H](N)C(=O)O",
        "energy_coupling": "uncoupled",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EC6_acyl_coa_ligase",
        "title": "Heptanoate + CoA + ATP -> heptanoyl-CoA + AMP + PPi",
        "expected_ec_prefix": "6.2.1.",
        "rxn_smiles": (
            f"CCCCCCC(=O)O.{COA}.{ATP}>>"
            f"CCCCCCC(=O)SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O"
            f".{AMP}.{PPI}"
        ),
        "energy_coupling": "atp_amp_ppi",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = REPO_ROOT / "data" / "transformation_search.db"
    fp_path = REPO_ROOT / "data" / "fingerprints.npz"

    summary_rows = []
    detailed = {}
    for c in CASES:
        cls = classify_reaction(c["rxn_smiles"])
        out = discover_enzymes(
            rxn_smiles=c["rxn_smiles"],
            db_path=db_path,
            fp_path=fp_path,
            metric="combined",
            strip_cofactors=True,
            energy_coupling=c["energy_coupling"],
            exclude_uncoupled_hydrolysis=c["exclude_uncoupled_hydrolysis"],
            max_size_expansion=c["max_size_expansion"],
            top_k=10,
        )
        hits = out["retrieval"]["hits"]
        pref = c["expected_ec_prefix"]
        ec_annotated = [h for h in hits if (h.get("ec") or "").strip()]
        n_match_top10 = sum(1 for h in hits if pref in (h.get("ec") or ""))
        top1 = hits[0] if hits else {}
        top_ec_hit = next((h for h in hits if pref in (h.get("ec") or "")), None)
        summary_rows.append({
            "case_id": c["case_id"],
            "title": c["title"],
            "expected_ec": pref + "*",
            "stage1_status": cls["status"],
            "energy_coupling": cls["energy_coupling"],
            "n_hits": len(hits),
            "ec_match_in_top10": n_match_top10,
            "n_ec_annotated_top10": len(ec_annotated),
            "top1_rxn_id": top1.get("rxn_id", ""),
            "top1_ec": top1.get("ec", ""),
            "top1_name": (top1.get("name") or "")[:45],
            "top1_score": top1.get("score", 0.0),
            "best_matching_ec_rank": (hits.index(top_ec_hit) + 1) if top_ec_hit else None,
            "best_matching_rxn": top_ec_hit.get("rxn_id", "") if top_ec_hit else "",
        })
        detailed[c["case_id"]] = {"classification": cls, "top5": hits[:5]}

    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT_DIR / "case_study_multi_family.tsv", sep="\t", index=False)
    (OUT_DIR / "case_study_multi_family.json").write_text(json.dumps(detailed, indent=2) + "\n")
    print(df[[
        "case_id", "expected_ec", "energy_coupling", "ec_match_in_top10",
        "best_matching_ec_rank", "top1_rxn_id", "top1_ec", "top1_name"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
