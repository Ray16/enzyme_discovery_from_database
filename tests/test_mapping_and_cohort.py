"""Unit tests for Stage-3 enzyme mapping, Swiss-Prot-first cohort sampling, and offline cache."""
from __future__ import annotations

import pandas as pd
import pytest

from enzyme_discovery.mapping.cohort_sampler import (
    kmer3_unit_vector,
    sample_reviewed_first_cohort,
)
from enzyme_discovery.mapping.enzyme_mapper import parse_aliases
from enzyme_discovery.mapping.uniprot_client import SnapshotClient


def test_parse_aliases():
    raw = "KEGG:R00253|MetaCyc:GLUTAMINESYN-RXN|Rhea:16169;16170"
    parsed = parse_aliases(raw)
    assert parsed["KEGG"] == ["R00253"]
    assert parsed["MetaCyc"] == ["GLUTAMINESYN-RXN"]
    assert parsed["Rhea"] == ["16169", "16170"]


def test_kmer3_unit_vector_normalized_and_similarity():
    seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ"
    seq_b = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ"
    seq_c = "GGGGGGGGGGCCCCCCCCCCWWWWWWWWWWYYYYYYYYYYFFFFFFFFFFDDDDDDDDDDEEEEEEEEEEHHHHHHHHHH"
    va = kmer3_unit_vector(seq_a)
    vb = kmer3_unit_vector(seq_b)
    vc = kmer3_unit_vector(seq_c)
    assert abs(float((va @ va)) - 1.0) < 1e-5
    assert abs(float(va @ vb) - 1.0) < 1e-5
    assert float(va @ vc) < 0.05


def test_reviewed_first_cohort_always_prioritizes_swissprot():
    # Build synthetic pool with 2 reactions:
    # rxnA has 3 reviewed + 8 TrEMBL; rxnB has 1 reviewed + 8 TrEMBL
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rows = []
    for i in range(11):
        seq = (aa[(i * 3) % 20 :] + aa[: (i * 3) % 20]) * 6
        rows.append({
            "rxn_id": "rxnA",
            "accession": f"A{i:05d}",
            "reviewed": i < 3,
            "sequence": seq,
        })
    for i in range(9):
        seq = (aa[(i * 5 + 1) % 20 :] + aa[: (i * 5 + 1) % 20]) * 6
        rows.append({
            "rxn_id": "rxnB",
            "accession": f"B{i:05d}",
            "reviewed": i < 1,
            "sequence": seq,
        })
    df = pd.DataFrame(rows)
    sel, nb, summary = sample_reviewed_first_cohort(df, total_budget=8, max_per_reaction=5)
    assert len(sel) == 8
    # All 3 reviewed from rxnA and 1 reviewed from rxnB must be in the selected cohort
    sel_accs = set(sel["accession"])
    assert {"A00000", "A00001", "A00002", "B00000"}.issubset(sel_accs)
    assert summary["reviewed"] == 4
    assert summary["trembl_diversity"] == 4
    assert not nb.empty


def test_snapshot_client_offline_reads_cached_file(tmp_path):
    import hashlib
    import json

    payload = '{"results": []}'
    cache_file = tmp_path / "sample.json"
    cache_file.write_text(payload)
    meta_file = tmp_path / "sample.json.meta.json"
    meta_file.write_text(json.dumps({
        "requested_url": "https://example.invalid/api?q=test",
        "sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }))
    client = SnapshotClient(tmp_path, offline=True)
    body, meta = client.get("sample.json", "https://example.invalid/api", {"q": "test"})
    assert body == payload
    assert meta["requested_url"] == "https://example.invalid/api?q=test"

    with pytest.raises(FileNotFoundError):
        client.get("missing.json", "https://example.invalid/api", {"q": "test"})


def test_rank_weighted_cohort_favors_top_ranked_reactions():
    aa = "ACDEFGHIKLMNPQRSTVWY"
    rows = []
    for rxn_id in ("rxn1", "rxn2", "rxn3"):
        for i in range(10):
            seq = (aa[(i * 3 + len(rxn_id)) % 20 :] + aa[: (i * 3 + len(rxn_id)) % 20]) * 6
            rows.append({
                "rxn_id": rxn_id,
                "accession": f"{rxn_id}_{i:02d}",
                "reviewed": True,
                "sequence": seq,
            })
    df = pd.DataFrame(rows)
    sel, _, _ = sample_reviewed_first_cohort(
        df,
        total_budget=12,
        max_per_reaction=10,
        rxn_ranks={"rxn1": 1, "rxn2": 3, "rxn3": 10},
    )
    counts = sel["rxn_id"].value_counts().to_dict()
    assert counts["rxn1"] > counts["rxn2"] >= counts["rxn3"] >= 1
