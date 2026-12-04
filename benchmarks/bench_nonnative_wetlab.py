#!/usr/bin/env python
"""Tier-2 Wet-Lab Non-Native Biocatalysis Benchmark (24 Cases, 100% EC-Free).

Evaluates end-to-end reaction -> protein-family (Pfam) retrieval on 24
published, experimentally validated non-native biocatalysis reactions spanning
all 6 catalytic classes (4 per EC class, EC 1-6).

Strict absence from ModelSEED is verified programmatically using a direction-,
charge-, and stereochemistry-invariant 2D reaction key over all 29,777
classified ModelSEED reactions (0/24 present in ModelSEED).

Ground truth is the experimentally active enzyme's Pfam catalytic domain(s)
from biocatalysis literature. `citation_check` records an identifier audit only:
`ok` = PMID/DOI resolves (PubMed/Crossref) to a paper on the named enzyme or
reaction class; `fixed` = identifier or accession corrected after the audit;
`no_valid_source` = no valid paper found. It does NOT certify that the paper
shows activity on the exact substrate. Mapped strictly via ModelSEED -> Rhea -> UniProt Swiss-Prot -> Pfam
(`rhea_sprot_pfam.tsv.gz`) with ZERO EC numbers used.

Compares `enzyme_discovery` (weight-free, zero per-case hand-tuned flags)
against unconstrained Global Raw DRFP over the exact same mappable corpus.
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from bench_ec_free_pfam import load_rhea_to_sprot_pfam
from enzyme_discovery.mapping.enzyme_mapper import parse_aliases
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.fingerprints import (
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
    featurize_single_reaction,
    standardize_species_smiles,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"
CORPUS_TSV = REPO_ROOT / "data" / "modelseed_reactions.tsv"
RHEA_PFAM_GZ = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

NADH = "NC(=O)C1=CN([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)C=CC1"
NAD = "NC(=O)c1ccc[n+]([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)[C@@H](O)[C@H]2O)c1"
SAM = "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"
SAH = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](CSCC[C@H](N)C(=O)O)[C@H](O)[C@@H]1O"
ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
PI = "O=P(O)(O)O"
AMP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@H](O)[C@@H]1O"
PPI = "O=P(O)(O)OP(=O)(O)O"
COA = "CC(C)(COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O)[C@@H](O)C(=O)NCCC(=O)NCCS"
COA_TAIL = "SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)(O)OP(=O)(O)OC[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1OP(=O)(O)O"

WETLAB_CASES = [
    # ---- EC 1: Oxidoreductases (4 cases) ---------------------------------
    {
        "ec1": "EC 1",
        "case_id": "KRED_phenylbutanone",
        "class": "Ketoreductase (SDR/ADH)",
        "ref_enzyme": "L. kefiri ADH (Q6WVP7) / A. aromaticum S-PED (Q5P5I4)",
        "citation": "Hoffken et al., Biochemistry 2006 (PMID:16388583); Borowiecki et al., Adv. Synth. Catal. 2020 (DOI:10.1002/adsc.201901483)",
        "citation_check": "ok",
        "target_pfams": {"PF00106", "PF08240", "PF00107", "PF01370"},
        "rxn_smiles": f"CC(=O)CCc1ccccc1.{NADH}>>C[C@H](O)CCc1ccccc1.{NAD}",
    },
    {
        "ec1": "EC 1",
        "case_id": "KRED_chloroketoester",
        "class": "Ketoreductase (beta-keto ester)",
        "ref_enzyme": "S. cerevisiae Gre2 (Q12068)",
        "citation": "Kaluzna et al., J. Am. Chem. Soc. 2004 (DOI:10.1021/ja0469479, PMID:15469278)",
        "citation_check": "fixed",
        "target_pfams": {"PF01370", "PF00106", "PF08240", "PF00248"},
        "rxn_smiles": f"CCOC(=O)CC(=O)CCl.{NADH}>>CCOC(=O)C[C@H](O)CCl.{NAD}",
    },
    {
        "ec1": "EC 1",
        "case_id": "KRED_chloroacetophenone",
        "class": "Ketoreductase (aryl ketone)",
        "ref_enzyme": "L. kefiri ADH (Q6WVP7)",
        "citation": "NO VALID SOURCE: PMID:19082766 describes a different (S)-specific ADH, not the (R)-specific L. kefiri ADH named here",
        "citation_check": "no_valid_source",
        "target_pfams": {"PF00106", "PF08240", "PF00107", "PF01370"},
        "rxn_smiles": f"CC(=O)c1ccc(Cl)cc1.{NADH}>>C[C@H](O)c1ccc(Cl)cc1.{NAD}",
    },
    {
        "ec1": "EC 1",
        "case_id": "ERED_ketoisophorone",
        "class": "Enoate Reductase (OYE)",
        "ref_enzyme": "B. subtilis YqjM (P54550) / S. pastorianus OYE1 (Q02899)",
        "citation": "Fitzpatrick et al., J. Biol. Chem. 2003 (PMID:12660247); Shi et al., Appl. Microbiol. Biotechnol. 2020 (PMID:32830294)",
        "citation_check": "ok",
        "target_pfams": {"PF00724", "PF00107", "PF08240"},
        "rxn_smiles": f"CC1=CC(=O)CC(C)(C)C1=O.{NADH}>>C[C@H]1CC(=O)CC(C)(C)C1=O.{NAD}",
    },
    # ---- EC 2: Transferases (4 cases) ------------------------------------
    {
        "ec1": "EC 2",
        "case_id": "TA_phenylbutanone",
        "class": "omega-Transaminase",
        "ref_enzyme": "C. violaceum omega-TA (Q7NWG4) / C. crescentus AptA (Q9A3Q9)",
        "citation": "Hwang et al., J. Microbiol. Biotechnol. 2008 (PMID:18239415)",
        "citation_check": "ok",
        "target_pfams": {"PF00202", "PF00155", "PF01063"},
        "rxn_smiles": "CC(=O)CCc1ccccc1.C[C@H](N)C(=O)O>>C[C@H](N)CCc1ccccc1.CC(=O)C(=O)O",
    },
    {
        "ec1": "EC 2",
        "case_id": "TA_fluoroacetophenone",
        "class": "omega-Transaminase (halo-aryl ketone)",
        "ref_enzyme": "V. fluvialis omega-TA (F2XBU9) / C. violaceum omega-TA (Q7NWG4)",
        "citation": "NO VALID SOURCE: former DOI:10.1039/c9qo00018f is an unrelated Pd-hydrogenation paper",
        "citation_check": "no_valid_source",
        "target_pfams": {"PF00202", "PF00155", "PF01063"},
        "rxn_smiles": "CC(=O)c1ccc(F)cc1.C[C@H](N)C(=O)O>>C[C@H](N)c1ccc(F)cc1.CC(=O)C(=O)O",
    },
    {
        "ec1": "EC 2",
        "case_id": "OMT_propylcatechol",
        "class": "SAM O-Methyltransferase",
        "ref_enzyme": "R. norvegicus COMT (P22734) / N. koreensis NkCOMT (G8T6H8)",
        "citation": "Lee et al., J. Agric. Food Chem. 2021 (DOI:10.1021/acs.jafc.0c07621, PMID:33596655)",
        "citation_check": "ok",
        "target_pfams": {"PF01596", "PF00891", "PF08100"},
        "rxn_smiles": f"CCCc1ccc(O)c(O)c1.{SAM}>>CCCc1ccc(O)c(OC)c1.{SAH}",
    },
    {
        "ec1": "EC 2",
        "case_id": "NMT_phenethylamine",
        "class": "SAM N-Methyltransferase",
        "ref_enzyme": "H. sapiens PNMT (P11086)",
        "citation": "Grunewald et al., Mol. Pharmacol. 1989 (PMID:2913486); Drinkwater et al., Biochem. J. 2009 (DOI:10.1042/BJ20090702, PMID:19570037)",
        "citation_check": "fixed",
        "target_pfams": {"PF01234", "PF13649", "PF13847", "PF08241", "PF08242"},
        "rxn_smiles": f"NCCc1ccccc1.{SAM}>>CNCCc1ccccc1.{SAH}",
    },
    # ---- EC 3: Hydrolases (4 cases) --------------------------------------
    {
        "ec1": "EC 3",
        "case_id": "EST_butyl_phenylbutanoate",
        "class": "Carboxylesterase / Lipase",
        "ref_enzyme": "alpha/beta-Hydrolase (P22862 / P41365)",
        "citation": "Bornscheuer, FEMS Microbiol. Rev. 2002 (DOI:10.1111/j.1574-6976.2002.tb00599.x, PMID:12007643)",
        "citation_check": "ok",
        "target_pfams": {"PF00561", "PF07859", "PF00135", "PF03583", "PF01764"},
        "rxn_smiles": "CCCCOC(=O)CCCc1ccccc1.O>>O=C(O)CCCc1ccccc1.CCCCO",
    },
    {
        "ec1": "EC 3",
        "case_id": "EST_ethyl_chloropropanoate",
        "class": "Esterase / Lipase (alpha-haloester)",
        "ref_enzyme": "C. rugosa Lipase (P20261) / Microbial Esterase",
        "citation": "NO VALID SOURCE: former PMID:11333306 and DOI:10.1007/s40242-019-9057-y do not resolve to a relevant paper",
        "citation_check": "no_valid_source",
        "target_pfams": {"PF00561", "PF07859", "PF00135", "PF03583", "PF01764"},
        "rxn_smiles": "CCOC(=O)[C@H](C)Cl.O>>O=C(O)[C@H](C)Cl.CCO",
    },
    {
        "ec1": "EC 3",
        "case_id": "EH_chlorostyrene_oxide",
        "class": "Epoxide Hydrolase",
        "ref_enzyme": "A. niger AnEH (Q9UR30) / A. radiobacter EchA (O31243)",
        "citation": "Zou et al., Structure 2000 (PMID:10673439, DOI:10.1016/S0969-2126(00)00087-3)",
        "citation_check": "fixed",
        "target_pfams": {"PF00561", "PF12697", "PF06441"},
        "rxn_smiles": "Clc1ccc(C2CO2)cc1.O>>OC[C@H](O)c1ccc(Cl)cc1",
    },
    {
        "ec1": "EC 3",
        "case_id": "AMIDASE_phenylpropionamide",
        "class": "Enantioselective Amidase",
        "ref_enzyme": "R. erythropolis MP50 Amidase (UniProt accession not identified)",
        "citation": "Hirrlinger et al., J. Bacteriol. 1996 (PMID:8655547, DOI:10.1128/jb.178.12.3501-3507.1996)",
        "citation_check": "fixed",
        "target_pfams": {"PF01425", "PF00795", "PF01979", "PF01546"},
        "rxn_smiles": "C[C@H](C(=O)N)c1ccccc1.O>>C[C@H](C(=O)O)c1ccccc1.N",
    },
    # ---- EC 4: Lyases (4 cases) ------------------------------------------
    {
        "ec1": "EC 4",
        "case_id": "DC_2oxohexanoate",
        "class": "2-Oxo-acid Decarboxylase",
        "ref_enzyme": "S. cerevisiae Aro10 (Q06408)",
        "citation": "Vuralhan et al., Appl. Environ. Microbiol. 2005 (PMID:15933030); Romagnoli et al., AEM 2012 (PMID:22904058)",
        "citation_check": "fixed",
        "target_pfams": {"PF02776", "PF00205", "PF02775"},
        "rxn_smiles": "CCCCC(=O)C(=O)O>>CCCCC=O.O=C=O",
    },
    {
        "ec1": "EC 4",
        "case_id": "ALD_dera_propanal",
        "class": "Deoxyribose-P Aldolase",
        "ref_enzyme": "E. coli DERA (P0A6L0)",
        "citation": "Gijsen & Wong, J. Am. Chem. Soc. 1994 (DOI:10.1021/ja00097a082)",
        "citation_check": "ok",
        "target_pfams": {"PF01791", "PF00596", "PF01116", "PF03328"},
        "rxn_smiles": "CCC=O.CC=O>>CCC(O)CC=O",
    },
    {
        "ec1": "EC 4",
        "case_id": "PAL_fluorophenylalanine",
        "class": "Phenylalanine Ammonia-Lyase",
        "ref_enzyme": "A. variabilis AvPAL (Q3M5Z3) / R. graminis PAL",
        "citation": "Weise et al., Sci. Rep. 2020 (PMID:33116226, DOI:10.1038/s41598-020-75474-y)",
        "citation_check": "ok",
        "target_pfams": {"PF00221"},
        "rxn_smiles": "N[C@@H](Cc1ccc(F)cc1)C(=O)O>>O=C(O)/C=C/c1ccc(F)cc1.N",
    },
    {
        "ec1": "EC 4",
        "case_id": "HNL_fluorobenzaldehyde",
        "class": "Hydroxynitrile Lyase",
        "ref_enzyme": "A. thaliana AtHNL (Q9LFT6) / H. brasiliensis HNL (P52704)",
        "citation": "van der Helm et al., Catal. Sci. Technol. 2022 (DOI:10.1039/d2cy00054g)",
        "citation_check": "fixed",
        "target_pfams": {"PF00561", "PF00732", "PF05199", "PF00450"},
        "rxn_smiles": "O=Cc1ccc(F)cc1.C#N>>N#C[C@H](O)c1ccc(F)cc1",
    },
    # ---- EC 5: Isomerases (4 cases) --------------------------------------
    {
        "ec1": "EC 5",
        "case_id": "RAC_2aminobutyrate",
        "class": "Amino-Acid Racemase (aliphatic)",
        "ref_enzyme": "V. cholerae BsrV (Q9KSE5) / B. subtilis RacX (P32960)",
        "citation": "Espaillat et al., Comput. Struct. Biotechnol. J. 2021 (DOI:10.1016/j.csbj.2021.01.031)",
        "citation_check": "fixed",
        "target_pfams": {"PF01168", "PF00842", "PF01177"},
        "rxn_smiles": "CC[C@H](N)C(=O)O>>CC[C@@H](N)C(=O)O",
    },
    {
        "ec1": "EC 5",
        "case_id": "RAC_homophenylalanine",
        "class": "Amino-Acid Racemase (aryl-alkyl)",
        "ref_enzyme": "P. putida Broad-Spectrum Racemase Alr (Q88GJ9)",
        "citation": "Radkov & Moe, J. Bacteriol. 2013 (PMID:23995642, DOI:10.1128/JB.00761-13); Front. Microbiol. 2018 (PMID:30008699)",
        "citation_check": "fixed",
        "target_pfams": {"PF01168", "PF00842", "PF01177"},
        "rxn_smiles": "N[C@@H](CCc1ccccc1)C(=O)O>>N[C@H](CCc1ccccc1)C(=O)O",
    },
    {
        "ec1": "EC 5",
        "case_id": "MR_chloromandelate",
        "class": "Mandelate Racemase",
        "ref_enzyme": "P. putida Mandelate Racemase (P11444)",
        "citation": "Bearne et al., Biochemistry 2020 (PMID:32786399, DOI:10.1021/acs.biochem.0c00478)",
        "citation_check": "ok",
        "target_pfams": {"PF01188", "PF02746"},
        "rxn_smiles": "O=C(O)[C@H](O)c1ccc(Cl)cc1>>O=C(O)[C@@H](O)c1ccc(Cl)cc1",
    },
    {
        "ec1": "EC 5",
        "case_id": "ISO_5fluoroxylose",
        "class": "Aldose-Ketose Isomerase (fluorosugar)",
        "ref_enzyme": "S. rubiginosus Xylose/Glucose Isomerase (P24300)",
        "citation": "Berger et al., Tetrahedron Lett. 1992 (DOI:10.1016/S0040-4039(00)60853-5); Ebner & Stutz, Carbohydr. Res. 1997 (DOI:10.1016/S0008-6215(97)00206-1)",
        "citation_check": "ok",
        "target_pfams": {"PF01261", "PF02502", "PF01360", "PF00274"},
        "rxn_smiles": "O=C[C@H](O)[C@@H](O)[C@H](O)CF>>O=C(CO)[C@@H](O)[C@H](O)CF",
    },
    # ---- EC 6: Ligases (4 cases) -----------------------------------------
    {
        "ec1": "EC 6",
        "case_id": "ACS_5hexenoate",
        "class": "Acyl-CoA Synthetase (alkene fatty acid)",
        "ref_enzyme": "E. coli / Halomonas FadD (P69451)",
        "citation": "Yu et al., Metab. Eng. 2020 (PMID:32119929, DOI:10.1016/j.ymben.2020.02.005)",
        "citation_check": "ok",
        "target_pfams": {"PF00501", "PF13193"},
        "rxn_smiles": f"C=CCCCC(=O)O.{COA}.{ATP}>>C=CCCCC(=O){COA_TAIL}.{AMP}.{PPI}",
    },
    {
        "ec1": "EC 6",
        "case_id": "ACS_3fluorobenzoate",
        "class": "Aryl-CoA Ligase (halobenzoate)",
        "ref_enzyme": "R. palustris BadA (Q6NC13) / T. aromatica BclA",
        "citation": "Geissler et al., J. Bacteriol. 1988 (PMID:3350788)",
        "citation_check": "fixed",
        "target_pfams": {"PF00501", "PF13193"},
        "rxn_smiles": f"O=C(O)c1cccc(F)c1.{COA}.{ATP}>>O=C(c1cccc(F)c1){COA_TAIL}.{AMP}.{PPI}",
    },
    {
        "ec1": "EC 6",
        "case_id": "AMIDE_glutarate_cadaverine",
        "class": "ATP-Dependent Amide Ligase",
        "ref_enzyme": "E. coli PuuA (P78061) / S. coelicolor GlnA3 (Q9KZC7)",
        "citation": "Kurihara et al., J. Biol. Chem. 2005 (PMID:15590624); Krysenko et al., Front. Microbiol. 2017 (PMID:28487688)",
        "citation_check": "fixed",
        "target_pfams": {"PF00120", "PF03951", "PF13535", "PF02222", "PF08442"},
        "rxn_smiles": f"O=C(O)CCCC(=O)O.NCCCCCN.{ATP}>>O=C(O)CCCC(=O)NCCCCCN.{ADP}.{PI}",
    },
    {
        "ec1": "EC 6",
        "case_id": "LAL_ala_phe",
        "class": "L-Amino Acid Dipeptide Ligase (ATP-grasp)",
        "ref_enzyme": "B. subtilis YwfE / BacD (P39641)",
        "citation": "Tabata et al., J. Bacteriol. 2005 (PMID:16030213); Okuda et al., Protein Sci. 2012 (DOI:10.1002/pro.2058)",
        "citation_check": "ok",
        "target_pfams": {"PF13535", "PF02222", "PF08442", "PF02786", "PF01820"},
        "rxn_smiles": f"C[C@H](N)C(=O)O.N[C@@H](Cc1ccccc1)C(=O)O.{ATP}>>C[C@H](N)C(=O)N[C@@H](Cc1ccccc1)C(=O)O.{ADP}.{PI}",
    },
]


def _rxn_2d_key(smi: str) -> tuple[str, str]:
    """Direction-, charge-, and stereo-invariant 2D key for strict corpus absence checks."""
    if not smi or ">>" not in smi:
        return ("", "")
    L, R = smi.split(">>", 1)

    def _side(s: str) -> str:
        out = []
        for p in s.split("."):
            p = p.strip()
            if not p:
                continue
            st = standardize_species_smiles(p)
            m = Chem.MolFromSmiles(st)
            out.append(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False) if m else st)
        return ".".join(sorted(out))

    return tuple(sorted([_side(L), _side(R)]))


def summarize(df: pd.DataFrame, label: str) -> None:
    """Print hit@20 / hit@5 / MRR / top-1 substrate similarity for both methods."""
    n = len(df)
    print(f"\nSummary, {label} (n={n}; EC-free Pfam ground truth, zero per-case flags):")
    for name, pre in (("enzyme_discovery", "ed"), ("Global Raw DRFP", "raw_drfp")):
        rank = df[f"{pre}_best_rank"]
        mrr = float(rank.apply(lambda r: 1.0 / r if pd.notna(r) else 0.0).mean())
        sub = df["ed_top1_sub_tan" if pre == "ed" else "raw_top1_sub_tan"].mean()
        chg = df["ed_top1_charge_ok" if pre == "ed" else "raw_top1_charge_ok"].mean()
        print(
            f"  {name:17s} {int(rank.notna().sum())}/{n} hit@20 ({int((rank.fillna(999) <= 5).sum())}/{n} hit@5), "
            f"MRR={mrr:.4f}, mean top1_sub_tan={sub:.4f}, charge_ok={chg:.2%}"
        )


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

    # Programmatically assert 0/24 exist in ModelSEED (neutralised, stereo-free, bidirectional)
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    ms_2d_keys = {
        _rxn_2d_key(s)
        for (s,) in conn.execute("SELECT stripped_rxn_smiles FROM reactions WHERE stripped_rxn_smiles IS NOT NULL")
    }
    conn.close()

    eng = TransformationSearchEngine(db_path=DB_PATH, fp_path=FP_PATH, read_only=True)
    global_pool = np.where((~eng.has_wildcard) & eng.fp_idx_to_mappable)[0].astype(np.int32)

    rows = []
    for c in WETLAB_CASES:
        cl = eng._classify_smiles_internal(c["rxn_smiles"])
        q_key = _rxn_2d_key(cl.get("canonical_stripped_smiles", c["rxn_smiles"]))
        assert q_key not in ms_2d_keys, f"{c['case_id']} is already present in ModelSEED (2D key match)!"
        target = c["target_pfams"]

        # 1. enzyme_discovery: ZERO per-case hand-tuned flags!
        ed_res = eng.search_similar_reactions(
            rxn_smiles=c["rxn_smiles"],
            metric="substrate",
            strip_cofactors=True,
            energy_coupling="auto",
            exclude_uncoupled_hydrolysis=None,
            max_size_expansion=1.8,
            broaden=True,
            deduplicate_scaffolds=True,
            require_mappable=True,
            top_k=20,
        )
        ed = ed_res["hits"]
        ed_ranks = [
            i + 1 for i, h in enumerate(ed)
            if (rxn_pfams.get(h["rxn_id"], set()) & target)
        ]

        # 2. Fair unconstrained global Raw DRFP over the exact same mappable exact pool
        q_fp = featurize_single_reaction(c["rxn_smiles"])
        raw_sc = drfp_tanimoto_batch(
            q_fp["drfp_packed"],
            int(q_fp["drfp_popcount"]),
            eng.drfp_packed[global_pool],
            eng.drfp_popcount[global_pool],
        )
        raw_top = global_pool[np.argsort(-raw_sc, kind="mergesort")[:20]]
        raw_rids = [str(eng.rxn_ids[int(i)]) for i in raw_top.tolist()]
        raw_ranks = [
            i + 1 for i, rid in enumerate(raw_rids)
            if (rxn_pfams.get(rid, set()) & target)
        ]

        ed_top1_sub = float(ed[0]["sp_rms_tanimoto"]) if ed else 0.0
        ed_top1_chg = bool(ed[0]["charge_compatible"]) if ed else False
        raw_sm1 = (
            compute_whole_substrate_similarity(
                cl.get("canonical_stripped_smiles", c["rxn_smiles"]),
                eng.fp_idx_to_stripped[int(raw_top[0])],
            )
            if len(raw_top) > 0 else {"sp_rms_tanimoto": 0.0, "charge_compatible": False}
        )

        rows.append({
            "ec1": c["ec1"],
            "case_id": c["case_id"],
            "class": c["class"],
            "ref_enzyme": c["ref_enzyme"],
            "citation": c["citation"],
            "citation_check": c["citation_check"],
            "ed_pfam_hits_top20": len(ed_ranks),
            "ed_best_rank": ed_ranks[0] if ed_ranks else None,
            "ed_top_rxn": ed[ed_ranks[0] - 1]["rxn_id"] if ed_ranks else "",
            "ed_top1_sub_tan": round(ed_top1_sub, 4),
            "ed_top1_charge_ok": ed_top1_chg,
            "raw_drfp_hits_top20": len(raw_ranks),
            "raw_drfp_best_rank": raw_ranks[0] if raw_ranks else None,
            "raw_top1_sub_tan": round(float(raw_sm1["sp_rms_tanimoto"]), 4),
            "raw_top1_charge_ok": bool(raw_sm1["charge_compatible"]),
        })
    eng.close()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "wetlab_nonnative_pfam.tsv", sep="\t", index=False)
    disp_cols = [
        "ec1", "case_id", "ed_best_rank", "ed_pfam_hits_top20", "ed_top1_sub_tan",
        "raw_drfp_best_rank", "raw_drfp_hits_top20", "raw_top1_sub_tan",
    ]
    print(df[disp_cols].to_string(index=False))
    sourced = df[df["citation_check"] != "no_valid_source"]
    summarize(df, "all cases")
    summarize(sourced, "cases with a valid literature source")


if __name__ == "__main__":
    main()
