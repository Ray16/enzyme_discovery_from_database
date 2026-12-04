"""Shared helper: real UniProt sequences for benchmarks (cached, never synthesized)."""
from __future__ import annotations

import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent / "external" / "uniprot_seq_cache.tsv"

_PE_LEVEL = {"protein level": 1, "transcript level": 2, "homology": 3, "predicted": 4, "uncertain": 5}


def pe_level(text: object) -> int:
    """UniProt 'Protein existence' text (or digit) -> integer level 1 (best) .. 5."""
    t = str(text).lower()
    if t[:1].isdigit():
        return int(t[0])
    return next((v for k, v in _PE_LEVEL.items() if k in t), 5)


def fetch_sequences(accs: set[str], *, offline: bool = False) -> pd.DataFrame:
    have = pd.read_csv(CACHE, sep="\t", dtype=str) if CACHE.is_file() else pd.DataFrame(
        columns=["accession", "sequence", "protein_existence"]
    )
    need = sorted(accs - set(have["accession"]))
    if offline and need:
        raise FileNotFoundError(
            f"Frozen UniProt cache lacks {len(need)} required accessions; "
            "populate the cache explicitly before running the offline benchmark"
        )
    rows = []
    for i in range(0, len(need), 150):
        batch = need[i : i + 150]
        url = "https://rest.uniprot.org/uniprotkb/accessions?" + urllib.parse.urlencode(
            {"accessions": ",".join(batch), "fields": "accession,sequence,protein_existence", "format": "tsv"}
        )
        for attempt in range(3):
            try:
                body = urllib.request.urlopen(url, timeout=60).read().decode()
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            continue
        for ln in body.splitlines()[1:]:
            p = ln.split("\t")
            if len(p) >= 3:
                rows.append({"accession": p[0], "sequence": p[1], "protein_existence": pe_level(p[2])})
    if rows:
        have = pd.concat([have, pd.DataFrame(rows)]).drop_duplicates("accession")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(CACHE, sep="\t", index=False)
    have = have.assign(protein_existence=have["protein_existence"].map(pe_level))
    return have
