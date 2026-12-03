#!/usr/bin/env python
"""Tier-2 Wet-Lab Non-Native Biocatalysis Benchmark (100% EC-Free).

Evaluates end-to-end reaction -> protein-family (Pfam) retrieval on 12
published, experimentally validated non-native biocatalysis reactions spanning
all 6 catalytic classes (each absent from ModelSEED).

Ground truth is the experimentally active enzyme's Pfam catalytic domain(s)
from the wet-lab literature, mapped strictly via ModelSEED -> Rhea -> UniProt
Swiss-Prot -> Pfam (`rhea_sprot_pfam.tsv.gz`) with ZERO EC numbers used.

Compares `enzyme_discovery` (mechanistically, thermodynamically, and sterically
gated) against unconstrained Raw DRFP.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from bench_ec_free_pfam import load_rhea_to_sprot_pfam
from enzyme_discovery import discover_enzymes
from enzyme_discovery.mapping.enzyme_mapper import parse_aliases
from enzyme_discovery.retrieval.engine import TransformationSearchEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"
CORPUS_TSV = REPO_ROOT / "data" / "modelseed_reactions.tsv"
RHEA_PFAM_GZ = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

NADH = "NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1"
NAD = "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1"
SAM = "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"
SAH = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@@H](O)[C@H]1O"
ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
AMP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@@H](O)[C@H]1O"
PPI = "O=P(O)(O)OP(=O)(O)O"
COA = "CC(C)(COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O)[C@@H](O)C(=O)NCCC(=O)NCCS"

WETLAB_CASES = [
    {
        "case_id": "KRED_phenylbutanone",
        "class": "Ketoreductase (SDR/ADH)",
        "ref_enzyme": "L. kefiri ADH (Q6WVP7)",
        "target_pfams": {"PF00106", "PF08240", "PF00107", "PF01370"},
        "rxn_smiles": f"CC(=O)CCc1ccccc1.{NADH}>>C[C@H](O)CCc1ccccc1.{NAD}",
        "energy_coupling": "redox",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "KRED_chloroketoester",
        "class": "Ketoreductase (beta-keto ester)",
        "ref_enzyme": "S. cerevisiae Gre2 (Q12068)",
        "target_pfams": {"PF01370", "PF00106", "PF08240", "PF00248"},
        "rxn_smiles": f"CCOC(=O)CC(=O)CCl.{NADH}>>CCOC(=O)C[C@H](O)CCl.{NAD}",
        "energy_coupling": "redox",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "TA_acetophenone",
        "class": "omega-Transaminase",
        "ref_enzyme": "V. fluvialis omega-TA (F2XBU9)",
        "target_pfams": {"PF00202", "PF00155", "PF01063"},
        "rxn_smiles": "CC(=O)c1ccccc1.C[C@H](N)C(=O)O>>C[C@H](N)c1ccccc1.CC(=O)C(=O)O",
        "energy_coupling": "",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "TA_phenylbutanone",
        "class": "omega-Transaminase",
        "ref_enzyme": "C. violaceum omega-TA (Q7NWG4)",
        "target_pfams": {"PF00202", "PF00155", "PF01063"},
        "rxn_smiles": "CC(=O)CCc1ccccc1.C[C@H](N)C(=O)O>>C[C@H](N)CCc1ccccc1.CC(=O)C(=O)O",
        "energy_coupling": "",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "OMT_propylcatechol",
        "class": "SAM O-Methyltransferase",
        "ref_enzyme": "R. norvegicus COMT (P22734)",
        "target_pfams": {"PF01596", "PF00891", "PF08100"},
        "rxn_smiles": f"CCCc1ccc(O)c(O)c1.{SAM}>>CCCc1ccc(O)c(OC)c1.{SAH}",
        "energy_coupling": "group_donor",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "NMT_phenethylamine",
        "class": "SAM N-Methyltransferase",
        "ref_enzyme": "H. sapiens PNMT (P11086)",
        "target_pfams": {"PF01234", "PF13649", "PF13847", "PF08241", "PF08242"},
        "rxn_smiles": f"NCCc1ccccc1.{SAM}>>CNCCc1ccccc1.{SAH}",
        "energy_coupling": "group_donor",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "EST_butyl_phenylbutanoate",
        "class": "Carboxylesterase / Lipase",
        "ref_enzyme": "alpha/beta-Hydrolase (P22862/P41365)",
        "target_pfams": {"PF00561", "PF07859", "PF00135", "PF03583", "PF01764"},
        "rxn_smiles": "CCCCOC(=O)CCCc1ccccc1.O>>O=C(O)CCCc1ccccc1.CCCCO",
        "energy_coupling": "hydrolysis_uncoupled",
        "exclude_uncoupled_hydrolysis": False,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "DC_2oxohexanoate",
        "class": "2-Oxo-acid Decarboxylase",
        "ref_enzyme": "S. cerevisiae Aro10 (Q06408)",
        "target_pfams": {"PF02776", "PF00205", "PF02775"},
        "rxn_smiles": "CCCCC(=O)C(=O)O>>CCCCC=O.O=C=O",
        "energy_coupling": "uncoupled",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 2.0,
    },
    {
        "case_id": "ALD_dera_propanal",
        "class": "Deoxyribose-P Aldolase",
        "ref_enzyme": "E. coli DERA (P0A6L0)",
        "target_pfams": {"PF01791", "PF00596", "PF01116", "PF03328"},
        "rxn_smiles": "CCC=O.CC=O>>CCC(O)CC=O",
        "energy_coupling": "uncoupled",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 2.0,
    },
    {
        "case_id": "RAC_norleucine",
        "class": "Amino-Acid Racemase",
        "ref_enzyme": "G. stearothermophilus AlaR (P10724)",
        "target_pfams": {"PF01168", "PF00842", "PF01177"},
        "rxn_smiles": "CCCC[C@H](N)C(=O)O>>CCCC[C@@H](N)C(=O)O",
        "energy_coupling": "uncoupled",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "ACS_heptanoate",
        "class": "Acyl-CoA Synthetase",
        "ref_enzyme": "P. putida FadD (Q88G35)",
        "target_pfams": {"PF00501", "PF13193"},
        "rxn_smiles": (
            f"CCCCCCC(=O)O.{COA}.{ATP}>>"
            f"CCCCCCC(=O)SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O"
            f".{AMP}.{PPI}"
        ),
        "energy_coupling": "atp_amp_ppi",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
    {
        "case_id": "AMIDE_glutarate_cadaverine",
        "class": "ATP-Dependent Amide Ligase",
        "ref_enzyme": "PuuA (P78061) / GlnA3 (Q9X8N1) / PylC",
        "target_pfams": {"PF00120", "PF03951", "PF13535", "PF02222", "PF08442"},
        "rxn_smiles": "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O",
        "energy_coupling": "atp_adp_pi",
        "exclude_uncoupled_hydrolysis": True,
        "max_size_expansion": 1.8,
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rhea_pfams, _ = load_rhea_to_sprot_pfam(RHEA_PFAM_GZ)

    rxn_pfams: dict[str, set[str]] = {}
    with open(CORPUS_TSV, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            al = parse_aliases(row.get("aliases", ""))
            pfs: set[str] = set()
            for rid in al.get("Rhea", ()):
                pfs.update(rhea_pfams.get(rid, ()))
            if pfs:
                rxn_pfams[row["rxn_id"]] = pfs

    rows = []
    for c in WETLAB_CASES:
        target = c["target_pfams"]

        # 1. enzyme_discovery (full gated pipeline + require_mappable=True)
        ed = discover_enzymes(
            rxn_smiles=c["rxn_smiles"],
            db_path=DB_PATH,
            fp_path=FP_PATH,
            metric="combined",
            strip_cofactors=True,
            energy_coupling=c["energy_coupling"],
            exclude_uncoupled_hydrolysis=c["exclude_uncoupled_hydrolysis"],
            max_size_expansion=c["max_size_expansion"],
            require_mappable=True,
            top_k=20,
        )["retrieval"]["hits"]
        ed_ranks = [
            i + 1 for i, h in enumerate(ed)
            if (rxn_pfams.get(h["rxn_id"], set()) & target)
        ]

        # 2. Unconstrained Raw DRFP baseline (no coupling, no steric gate, no cofactor strip)
        raw = discover_enzymes(
            rxn_smiles=c["rxn_smiles"],
            db_path=DB_PATH,
            fp_path=FP_PATH,
            metric="drfp",
            strip_cofactors=False,
            energy_coupling="",
            exclude_uncoupled_hydrolysis=False,
            max_size_expansion=None,
            top_k=20,
        )["retrieval"]["hits"]
        raw_ranks = [
            i + 1 for i, h in enumerate(raw)
            if (rxn_pfams.get(h["rxn_id"], set()) & target)
        ]

        rows.append({
            "case_id": c["case_id"],
            "class": c["class"],
            "ref_enzyme": c["ref_enzyme"],
            "ed_pfam_hits_top20": len(ed_ranks),
            "ed_best_rank": ed_ranks[0] if ed_ranks else None,
            "ed_top_rxn": ed[ed_ranks[0] - 1]["rxn_id"] if ed_ranks else "",
            "raw_drfp_hits_top20": len(raw_ranks),
            "raw_drfp_best_rank": raw_ranks[0] if raw_ranks else None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "wetlab_nonnative_pfam.tsv", sep="\t", index=False)
    print(df.to_string(index=False))
    ed_hit = int(df["ed_best_rank"].notna().sum())
    raw_hit = int(df["raw_drfp_best_rank"].notna().sum())
    ed_mrr = float(df["ed_best_rank"].apply(lambda r: 1.0 / r if pd.notna(r) else 0.0).mean())
    raw_mrr = float(df["raw_drfp_best_rank"].apply(lambda r: 1.0 / r if pd.notna(r) else 0.0).mean())
    print(f"\nSummary (12 wet-lab non-native reactions, 100% EC-free Pfam ground truth):")
    print(f"  enzyme_discovery: {ed_hit}/12 hit@20, MRR={ed_mrr:.4f}")
    print(f"  Raw DRFP:         {raw_hit}/12 hit@20, MRR={raw_mrr:.4f}")


if __name__ == "__main__":
    main()
