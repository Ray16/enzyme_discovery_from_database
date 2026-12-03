"""Generalized reaction-to-UniProt enzyme mapper (Rhea + MetaCyc/KEGG + EC)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from enzyme_discovery.mapping.cohort_sampler import sample_reviewed_first_cohort
from enzyme_discovery.mapping.uniprot_client import SnapshotClient, UNIPROT_FIELDS


def parse_aliases(alias_str: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for block in (alias_str or "").split("|"):
        src, sep, vals = block.partition(":")
        if sep:
            out[src.strip()] = [v.strip() for v in vals.split(";") if v.strip()]
    return out


def resolve_rhea_ids(client: SnapshotClient, rxn_id: str, alias_str: str) -> list[str]:
    refs = parse_aliases(alias_str)
    rhea_ids = set(refs.get("Rhea", []))
    for src in ("MetaCyc", "KEGG"):
        for term in refs.get(src, [])[:3]:
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", term)
            body, _ = client.get(
                f"rhea_{src}_{safe}.tsv",
                "https://www.rhea-db.org/rhea",
                {"query": term, "columns": f"rhea-id,reaction-xref({src})", "format": "tsv"},
            )
            for row in csv.DictReader(body.splitlines(), delimiter="\t"):
                vals = [s.strip() for s in row.get(f"Cross-reference ({src})", "").split(";")]
                if f"{src}:{term}" in vals:
                    rhea_ids.add(row["Reaction identifier"].removeprefix("RHEA:"))
    return sorted(rhea_ids)


def _extract_uniprot_rows(data: dict, rxn_id: str, evidence: str) -> list[dict]:
    rows = []
    for entry in data.get("results", []):
        acc = entry.get("primaryAccession", "")
        seq = (entry.get("sequence") or {}).get("value", "")
        if not acc or not seq:
            continue
        reviewed = entry.get("entryType", "") == "UniProtKB reviewed (Swiss-Prot)"
        pname = (
            ((entry.get("proteinDescription") or {}).get("recommendedName") or {})
            .get("fullName", {})
            .get("value", "")
        )
        genes = [
            g.get("geneName", {}).get("value", "")
            for g in (entry.get("genes") or [])
            if g.get("geneName", {}).get("value")
        ]
        org = (entry.get("organism") or {}).get("scientificName", "")
        rows.append({
            "rxn_id": rxn_id,
            "accession": acc,
            "reviewed": reviewed,
            "protein_name": pname,
            "gene_names": ";".join(genes),
            "organism": org,
            "length": len(seq),
            "sequence": seq,
            "sequence_sha256": hashlib.sha256(seq.encode()).hexdigest(),
            "mapping_evidence": evidence,
        })
    return rows


def map_reactions_to_enzymes(
    reactions: Iterable[dict],
    outdir: Path | str,
    *,
    total_budget: int = 100,
    max_per_reaction: int = 20,
    per_query_limit: int = 100,
    rxn_ranks: dict[str, int] | None = None,
    offline: bool = False,
) -> dict:
    """Resolve ModelSEED reactions -> Rhea/EC -> UniProt (Swiss-Prot first),
    deduplicate exact sequences, and build a reviewed-first balanced cohort."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    client = SnapshotClient(out / "raw_snapshots", offline=offline)

    all_rows: list[dict] = []
    per_rxn_stats: list[dict] = []

    for rxn in reactions:
        rid = rxn["rxn_id"]
        aliases = rxn.get("aliases", "") or ""
        ec_raw = rxn.get("ec", "") or ""
        ecs = re.findall(r"\d+\.\d+\.\d+\.\d+", ec_raw)
        rhea_ids = resolve_rhea_ids(client, rid, aliases)

        rxn_hits: list[dict] = []
        seen_acc: set[str] = set()

        def _query_uniprot(q: str, tag: str, evidence: str) -> None:
            body, _ = client.get(
                f"uniprot_{rid}_{tag}.json",
                "https://rest.uniprot.org/uniprotkb/search",
                {"query": q, "fields": UNIPROT_FIELDS, "format": "json", "size": str(per_query_limit)},
            )
            for r in _extract_uniprot_rows(json.loads(body), rid, evidence):
                if r["accession"] not in seen_acc:
                    seen_acc.add(r["accession"])
                    rxn_hits.append(r)

        if rhea_ids:
            rhea_q = "(" + " OR ".join(f"rhea:{x}" for x in rhea_ids[:8]) + ")"
            _query_uniprot(f"{rhea_q} AND reviewed:true AND fragment:false", "rhea_rev", "rhea_reviewed")
            if len(rxn_hits) < max_per_reaction:
                _query_uniprot(f"{rhea_q} AND fragment:false", "rhea_all", "rhea_uniprot")
        elif ecs:
            ec_q = "(" + " OR ".join(f"ec:{e}" for e in ecs[:4]) + ")"
            _query_uniprot(f"{ec_q} AND reviewed:true AND fragment:false", "ec_rev", "ec_reviewed")
            if len(rxn_hits) < max_per_reaction:
                _query_uniprot(f"{ec_q} AND fragment:false", "ec_all", "ec_uniprot")

        all_rows.extend(rxn_hits)
        per_rxn_stats.append({
            "rxn_id": rid,
            "rhea_ids": ";".join(rhea_ids),
            "ec": ";".join(ecs),
            "n_hits": len(rxn_hits),
            "n_reviewed": sum(1 for h in rxn_hits if h["reviewed"]),
        })

    raw_df = pd.DataFrame(all_rows)
    if not raw_df.empty:
        # Deduplicate exact sequences within each reaction, keeping reviewed entries first
        raw_df = (
            raw_df.sort_values(by=["rxn_id", "reviewed", "accession"], ascending=[True, False, True])
            .drop_duplicates(subset=["rxn_id", "sequence_sha256"])
            .reset_index(drop=True)
        )
        raw_df.to_csv(out / "mapped_enzymes.tsv", sep="\t", index=False)

    sel_df, nb_df, cohort_summary = sample_reviewed_first_cohort(
        raw_df,
        total_budget=total_budget,
        max_per_reaction=max_per_reaction,
        rxn_ranks=rxn_ranks,
    )
    sel_df.to_csv(out / "balanced_cohort.tsv", sep="\t", index=False)
    nb_df.to_csv(out / "neighborhood_map.tsv", sep="\t", index=False)
    if not sel_df.empty:
        (out / "balanced_cohort.fasta").write_text(
            "".join(f">{r.accession} {r.rxn_id} [{r.review_tier}]\n{r.sequence}\n" for r in sel_df.itertuples())
        )
    summary = {
        "n_input_reactions": len(per_rxn_stats),
        "n_mapped_reactions": sum(1 for s in per_rxn_stats if s["n_hits"] > 0),
        "per_reaction": per_rxn_stats,
        "cohort": cohort_summary,
    }
    (out / "mapping_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
