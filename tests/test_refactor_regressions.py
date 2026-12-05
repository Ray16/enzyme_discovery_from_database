"""Small end-to-end regressions for refactored build and mapping boundaries."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from enzyme_discovery.chemistry.census import run_census
from enzyme_discovery.corpus.modelseed_builder import build_modelseed_corpus
from enzyme_discovery.mapping.reaction_metadata import merge_variant_metadata
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.index_builder import build_index


def _write_tsv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_corpus_skip_precedence_and_duplicate_reaction_ids(tmp_path):
    _write_tsv(
        tmp_path / "compound_1.tsv",
        ["id", "smiles"],
        [
            {"id": "a", "smiles": "CCO"},
            {"id": "b", "smiles": "CC=O"},
        ],
    )
    _write_tsv(
        tmp_path / "reaction_1.tsv",
        ["id", "stoichiometry", "is_obsolete"],
        [
            {"id": "rxn00001", "stoichiometry": "-1:a;1:b"},
            {"id": "rxn00001", "stoichiometry": "-1:b;1:a"},
            {"id": "rxn00002", "stoichiometry": "-1:missing;1:a"},
            {"id": "rxn00003", "stoichiometry": "-.5:a;1:b"},
            {"id": "rxn00004", "stoichiometry": "-1:missing;1:a", "is_obsolete": "1"},
            {"id": "rxn00005", "stoichiometry": "-1:cpd00067;1:a"},
        ],
    )
    output = tmp_path / "corpus.tsv"
    manifest = build_modelseed_corpus(tmp_path, output)
    assert manifest["counts"] == {
        "total_raw": 5,
        "assembled": 1,
        "skipped_missing_smiles": 1,
        "skipped_nonint_stoich": 1,
        "skipped_obsolete": 1,
        "skipped_empty_side": 1,
    }
    with output.open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    assert [(row["rxn_id"], row["rxn_smiles"]) for row in rows] == [
        ("rxn00001", "CCO>>CC=O")
    ]


@pytest.mark.parametrize("workers", [1, 2])
def test_small_census_and_index_preserve_rows_and_fingerprint_alignment(
    tmp_path, workers
):
    corpus = tmp_path / "corpus.tsv"
    _write_tsv(
        corpus,
        ["rxn_id", "rxn_smiles", "ec", "name"],
        [
            {
                "rxn_id": "rxn00001",
                "rxn_smiles": "CCO>>CC=O.[HH]",
                "ec": "1.1.1.1",
                "name": "forward",
            },
            {
                "rxn_id": "rxn00002",
                "rxn_smiles": "CC=O.[HH]>>CCO",
                "ec": "1.1.1.1",
                "name": "reverse",
            },
            {"rxn_id": "rxn00003", "rxn_smiles": "not a reaction"},
        ],
    )
    summary = run_census(corpus, tmp_path, workers=workers)
    assert summary["n_total"] == 3
    assert summary["n_classified"] == 2
    assert summary["n_classes"] == 1
    database, fingerprints = tmp_path / "search.db", tmp_path / "fingerprints.npz"
    stats = build_index(
        tmp_path / "transformation_signatures.tsv",
        tmp_path / "transformation_assignments.tsv",
        corpus,
        database,
        fingerprints,
        workers=workers,
    )
    assert stats["n_reactions_total"] == 3
    assert stats["n_reactions_ok"] == 2
    assert not database.with_suffix(".tmp.db").exists()
    assert not fingerprints.with_suffix(".tmp.npz").exists()
    with np.load(fingerprints) as arrays:
        assert arrays["rxn_ids"].tolist() == ["rxn00001", "rxn00002"]
        np.testing.assert_array_equal(
            arrays["drfp_packed"][0], arrays["drfp_packed"][1]
        )
        original_drfp = arrays["drfp_packed"].copy()
    with sqlite3.connect(database) as connection:
        assert connection.execute(
            "SELECT status FROM reactions WHERE rxn_id='rxn00003'"
        ).fetchone() == ("no_arrow",)
    engine = TransformationSearchEngine(database, fingerprints)
    try:
        hits = engine.search_similar_reactions(rxn_id="rxn00001")["hits"]
        assert [hit["rxn_id"] for hit in hits] == ["rxn00002"]
        assert hits[0]["score"] == 1.0
    finally:
        engine.close()
    build_index(
        tmp_path / "transformation_signatures.tsv",
        tmp_path / "transformation_assignments.tsv",
        corpus,
        database,
        fingerprints,
        workers=workers,
        db_only=True,
    )
    with np.load(fingerprints) as arrays:
        np.testing.assert_array_equal(arrays["drfp_packed"], original_drfp)


def test_variant_metadata_preserves_order_duplicates_and_empty_fields():
    original = {"aliases": "Rhea:1", "ec": "1.1.1.1", "name": "representative"}
    variants = {
        "v1": {"aliases": "Rhea:1", "ec": "2.2.2.2"},
        "v2": {"aliases": None, "ec": ""},
    }
    merged = merge_variant_metadata(original, ["v1", "v2", "v1"], variants)
    assert merged is original
    assert merged == {
        "aliases": "Rhea:1|Rhea:1|Rhea:1",
        "ec": "1.1.1.1;2.2.2.2;2.2.2.2",
        "name": "representative",
    }
    empty = {}
    assert merge_variant_metadata(empty, [], {}) is empty
    assert empty == {}


def test_web_client_dom_and_response_regressions():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not available for the optional web-client check")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            node,
            str(root / "tests/check_web_client.cjs"),
            str(root / "src/enzyme_discovery/web/static/app.js"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
