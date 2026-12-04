#!/usr/bin/env python
"""Stage-3 Pfam-proxy survival in an offline Swiss-Prot-only pool.

Evaluates whether target Pfam annotations survive Stage 1 -> Stage 2 -> Stage 3
into the final screening cohort at actionable wet-lab / Boltz-2 budgets
B in {5, 15, 50}, measuring:
  1. Cross-reaction duplicate removal (0% duplicate waste in final cohort).
  2. Real UniProt sequences (cached; never synthesized). The pool is
     Swiss-Prot only, so TrEMBL outlier suppression is NOT evaluated here.
  3. Actionable budget survival (Hit@5, Hit@15, Hit@50) on real Rhea->Swiss-Prot
     enzyme pools across the 24 strictly-absent wet-lab non-native reactions
     (4 per EC 1-6).

Outputs `benchmarks/outputs/stage3_cohort_survival.tsv`.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bench_nonnative_wetlab import WETLAB_CASES
from uniprot_utils import CACHE, fetch_sequences
from evaluation_utils import write_manifest
from enzyme_discovery.mapping.cohort_sampler import sample_reviewed_first_cohort
from enzyme_discovery.mapping.enzyme_mapper import parse_aliases
from enzyme_discovery.retrieval.engine import TransformationSearchEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"
CORPUS_TSV = REPO_ROOT / "data" / "modelseed_reactions.tsv"
RHEA_PFAM_GZ = REPO_ROOT / "benchmarks" / "external" / "rhea_sprot_pfam.tsv.gz"
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"

RHEA_NUM_RE = re.compile(r"RHEA:(\d+)")
PFAM_RE = re.compile(r"PF\d{5}")


def load_rhea_sprot_entries(gz_path: Path) -> dict[str, list[tuple[str, frozenset[str]]]]:
    """Return `rhea_id -> [(accession, frozenset(pfams)), ...]`."""
    out: dict[str, list[tuple[str, frozenset[str]]]] = collections.defaultdict(list)
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = (row.get("Entry") or "").strip()
            pfs = frozenset(PFAM_RE.findall(row.get("Pfam") or ""))
            rheas = RHEA_NUM_RE.findall(row.get("Rhea ID") or "")
            if not acc or not rheas:
                continue
            for rid in rheas:
                out[rid].append((acc, pfs))
    return out


def main(*, allow_sequence_fetch: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rhea_entries = load_rhea_sprot_entries(RHEA_PFAM_GZ)

    rxn_rhea: dict[str, list[str]] = {}
    with open(CORPUS_TSV, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            al = parse_aliases(row.get("aliases", ""))
            if al.get("Rhea"):
                rxn_rhea[row["rxn_id"]] = al["Rhea"]

    eng = TransformationSearchEngine(db_path=DB_PATH, fp_path=FP_PATH, read_only=True)

    pools = []
    for c in WETLAB_CASES:
        res = eng.search_similar_reactions(
            rxn_smiles=c["rxn_smiles"],
            metric="substrate",
            strip_cofactors=True,
            energy_coupling="auto",
            exclude_uncoupled_hydrolysis=None,
            max_size_expansion=1.8,
            broaden=True,
            deduplicate_scaffolds=True,
            require_mappable=True,
            top_k=10,
        )
        hits = res["hits"]
        # Build Stage-2 Swiss-Prot protein pool across top-10 retrieved reactions
        # (including merged_rxn_ids from scaffold deduplication!)
        prot_rows = []
        rxn_ranks = {}
        rxn_scores = {}
        rxn_scopes = {}
        for h in hits:
            rid = h["rxn_id"]
            rxn_ranks[rid] = int(h["rank"])
            rxn_scores[rid] = float(h["sp_rms_tanimoto"])
            rxn_scopes[rid] = str(h["match_scope"])
            all_rids = h.get("merged_rxn_ids", [rid])
            seen_acc_in_rxn: set[str] = set()
            for mrid in all_rids:
                for rhea_id in rxn_rhea.get(mrid, ()):
                    for acc, pfs in rhea_entries.get(rhea_id, ()):
                        if acc in seen_acc_in_rxn:
                            continue
                        seen_acc_in_rxn.add(acc)
                        prot_rows.append({
                            "rxn_id": rid,
                            "accession": acc,
                            "reviewed": True,
                            "pfam": ";".join(sorted(pfs)),
                        })
        pools.append((c, prot_rows, rxn_ranks, rxn_scores, rxn_scopes))
    eng.close()

    # Real UniProt sequences + protein-existence level (cached); no surrogates.
    seqs = fetch_sequences({r["accession"] for _, pr, *_ in pools for r in pr},
                           offline=not allow_sequence_fetch).set_index("accession")

    rows = []
    for c, prot_rows, rxn_ranks, rxn_scores, rxn_scopes in pools:
        n_missing_sequences = sum(r["accession"] not in seqs.index for r in prot_rows)
        prot_rows = [
            {**r, "sequence": seqs.at[r["accession"], "sequence"],
             "protein_existence": int(seqs.at[r["accession"], "protein_existence"])}
            for r in prot_rows if r["accession"] in seqs.index
        ]
        pool_df = pd.DataFrame(prot_rows)
        n_raw_rows = len(pool_df)
        n_unique_accs = pool_df["accession"].nunique() if not pool_df.empty else 0
        raw_dup_rate = (n_raw_rows - n_unique_accs) / max(1, n_raw_rows)

        target_pf = c["target_pfams"]
        rec = {
            "ec1": c["ec1"],
            "case_id": c["case_id"],
            "pool_rows": n_raw_rows,
            "pool_unique_sprot": n_unique_accs,
            "raw_cross_rxn_dup_rate": round(raw_dup_rate, 4),
            "missing_sequence_rows": n_missing_sequences,
            "label_scope": "target_Pfam_overlap_not_measured_activity",
        }
        for B in (5, 15, 50):
            sel, _, summ = sample_reviewed_first_cohort(
                pool_df,
                total_budget=B,
                max_per_reaction=max(5, B // 2),
                rxn_ranks=rxn_ranks,
                rxn_scores=rxn_scores,
                rxn_scopes=rxn_scopes,
            )
            n_sel = len(sel)
            n_dups_in_sel = n_sel - sel["accession"].nunique() if not sel.empty else 0
            n_pf_hits = 0
            if not sel.empty:
                for pf_str in sel["pfam"]:
                    if set(str(pf_str).split(";")) & target_pf:
                        n_pf_hits += 1
            rec[f"hit_at_{B}"] = int(n_pf_hits > 0)
            rec[f"n_selected_at_{B}"] = n_sel
            rec[f"n_pfam_matches_at_{B}"] = n_pf_hits
            rec[f"prec_at_{B}"] = round(n_pf_hits / max(1, n_sel), 4)
            rec[f"dups_at_{B}"] = int(n_dups_in_sel)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "stage3_cohort_survival.tsv", sep="\t", index=False)
    write_manifest(OUT_DIR / "stage3_cohort_manifest.json", REPO_ROOT,
                   [DB_PATH, FP_PATH, CORPUS_TSV, RHEA_PFAM_GZ, CACHE],
                   list((REPO_ROOT / "src/enzyme_discovery").rglob("*.py")) +
                   list((REPO_ROOT / "src/enzyme_discovery").rglob("*.json")) +
                   [Path(__file__), REPO_ROOT / "benchmarks/uniprot_utils.py",
                    REPO_ROOT / "benchmarks/evaluation_utils.py",
                    REPO_ROOT / "benchmarks/bench_nonnative_wetlab.py"],
                   {"allow_sequence_fetch": allow_sequence_fetch, "budgets": [5, 15, 50],
                    "pool": "offline Rhea to Swiss-Prot mapping, not live production mapper",
                    "label": "target Pfam overlap; TrEMBL and exact activity not evaluated"},
                   [OUT_DIR / "stage3_cohort_survival.tsv"])
    print(df[["ec1", "case_id", "pool_unique_sprot", "raw_cross_rxn_dup_rate", "hit_at_5", "prec_at_5", "hit_at_15", "prec_at_15", "hit_at_50", "dups_at_50"]].to_string(index=False))
    n = len(df)
    print(f"\nStage-3 Cohort Survival Summary ({n} strictly-absent wet-lab targets, EC 1-6):")
    for B in (5, 15, 50):
        print(
            f"  Budget B={B:2d}: Pfam Survival Hit@{B}={int(df[f'hit_at_{B}'].sum())}/{n} "
            f"({df[f'hit_at_{B}'].mean():.1%}), Mean Precision@{B}={df[f'prec_at_{B}'].mean():.3f}, "
            f"Cross-Rxn Duplicates={int(df[f'dups_at_{B}'].sum())}"
        )
    print(f"  Mean pre-dedup cross-reaction duplicate rate eliminated: {df['raw_cross_rxn_dup_rate'].mean():.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-sequence-fetch", action="store_true",
                        help="Explicitly allow updating the sequence snapshot over the network")
    main(allow_sequence_fetch=parser.parse_args().allow_sequence_fetch)
