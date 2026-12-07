"""Dataset provenance, conservative labels and closed-panel evaluation regressions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
spec = importlib.util.spec_from_file_location(
    "goldman_panels", BENCHMARKS / "prepare_goldman_families.py"
)
panels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panels)


@pytest.fixture
def olea_source(tmp_path):
    folder = tmp_path / "data/processed"
    folder.mkdir(parents=True)
    source = pd.DataFrame(
        {
            "SEQ": ["ACDE", "FGHI", "ACDE", "FGHI"],
            "SUBSTRATES": ["CC(=O)OC", "CC(=O)OC", "CCC(=O)OC", "CCC(=O)OC"],
            "Activity": [1, 0, 0, 1],
        }
    )
    source.to_csv(folder / "binary.csv", index=True)
    support = source.iloc[[0, 1, 3]].drop(columns="Activity").copy()
    support["log_slope"] = [1.0, 0.0, 2.0]
    support.to_csv(folder / "continuous.csv", index=False)
    config = {
        "binary": "binary.csv",
        "support": "continuous.csv",
        "activity": "Activity",
        "continuous": "log_slope",
        "enzymes": 2,
        "substrates": 2,
        "pairs": 4,
        "study": "fixture",
        "assay": "pNP_hydrolysis",
        "doi": "fixture",
    }
    return tmp_path, config, source


def test_zero_fills_stay_unknown_but_explicit_continuous_zero_is_inactive(olea_source):
    root, config, original = olea_source
    labels, sequences, queries = panels.build_panel("olea", config, root)
    assert labels.activity_state.tolist() == [
        "active",
        "inactive",
        "unmeasured",
        "active",
    ]
    assert labels.published_binary_activity.tolist() == original.Activity.tolist()
    assert labels.source_record.tolist() == [1, 2, 3, 4]
    assert labels.source_index.tolist() == [0, 1, 2, 3]
    restored = labels.merge(sequences, on="accession", validate="many_to_one")
    assert restored.sequence.tolist() == original.SEQ.tolist()
    assert labels.substrate_smiles.tolist() == original.SUBSTRATES.tolist()
    assert len(queries) == len(sequences) == 2
    assert "without_continuous_record" in labels.iloc[2].label_origin


def test_duplicate_source_pair_is_rejected(olea_source):
    root, config, original = olea_source
    pd.concat([original, original.iloc[[0]]]).to_csv(
        root / "data/processed/binary.csv", index=False
    )
    with pytest.raises(ValueError, match="Duplicate assay pair"):
        panels.build_panel("olea", config, root)


def test_snapshot_hash_mismatch_cannot_be_silently_replaced(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("changed")
    registry = {
        "source_revision": "frozen",
        "source_files": {"source.csv": {"sha256": "wrong"}},
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        panels.ensure_sources(registry, tmp_path, download=True)
    assert source.read_text() == "changed"


def test_missing_frozen_source_does_not_fetch_without_download_flag(tmp_path):
    registry = {
        "source_revision": "frozen",
        "source_files": {"missing.csv": {"sha256": "unused"}},
    }
    with pytest.raises(FileNotFoundError, match="--download"):
        panels.ensure_sources(registry, tmp_path, download=False)


@pytest.mark.parametrize("substrate", ["CC(=O)OC", "O=C1OCCC1", "CC(=O)OCCOC(C)=O"])
def test_hydrolysis_hypotheses_conserve_atoms_including_cyclic_esters(substrate):
    candidates = panels._hydrolysis_candidates(substrate)
    assert candidates
    for reaction in candidates:
        panels._check_reaction_balance(reaction)
        assert all(
            Chem.MolFromSmiles(side) is not None for side in reaction.split(">>")
        )


def test_reaction_hypothesis_is_never_approved_as_measured_product():
    queries = pd.DataFrame([{"query_id": "q", "substrate_smiles": "CC(=O)OC"}])
    review = panels.reaction_review("olea", queries)
    assert not review.iloc[0].approved_for_reaction_model
    assert review.iloc[0].reaction_smiles == ""
    assert len(json.loads(review.iloc[0].candidate_reactions_json)) == 1
    assert panels.reaction_review("bkace", queries).iloc[0].reaction_smiles == ""


def test_substrate_evaluation_retains_unknowns_and_requires_complete_closed_panel(
    olea_source, monkeypatch
):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    root, config, _ = olea_source
    labels, _, _ = panels.build_panel("olea", config, root)
    panel_dir = root / "panel"
    panel_dir.mkdir()
    labels.to_csv(panel_dir / "prepared_labels.tsv", sep="\t", index=False)
    rankings = labels[["query_id", "accession"]].copy()
    rankings["method"] = "fixture"
    rankings["score"] = [4.0, 3.0, 2.0, 1.0]
    ranking_file = root / "rankings.tsv"
    rankings.to_csv(ranking_file, sep="\t", index=False)
    result = panels.evaluate_rankings(
        panel_dir, ranking_file, root / "result.tsv", protocol="conservative"
    )
    assert result.evaluation_mode.eq("closed_panel_reranking_stages_1_2_bypassed").all()
    assert result.n_unmeasured_selected.max() == 1
    assert result.conditional_measured_precision.min() == 0.5
    output = root / "published.tsv"
    panels.main(
        [
            "evaluate",
            "--panel-dir",
            str(panel_dir),
            "--rankings",
            str(ranking_file),
            "--output",
            str(output),
        ]
    )
    published = pd.read_csv(output, sep="\t")
    assert published.label_protocol.eq("published_binary").all()
    assert published.n_unmeasured_selected.max() == 0
    rankings.iloc[:-1].to_csv(ranking_file, sep="\t", index=False)
    with pytest.raises(ValueError, match="exactly all source pairs"):
        panels.evaluate_rankings(
            panel_dir, ranking_file, root / "bad.tsv", protocol="conservative"
        )


def test_reaction_and_substrate_evaluators_share_metric_behavior(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    from evaluate_activity_panels import evaluate, evaluate_substrate_panel

    labels = pd.DataFrame(
        [
            dict(
                query_id="q",
                accession=a,
                activity_state=s,
                study_id="study",
                assay_id="assay",
                evidence_id="fixture",
                substrate_smiles="CCO",
            )
            for a, s in [("a", "active"), ("b", "inactive"), ("c", "unmeasured")]
        ]
    )
    rankings = pd.DataFrame(
        dict(method="m", query_id="q", accession=list("abc"), score=[3.0, 2.0, 1.0])
    )
    expected = evaluate(
        labels.rename(columns={"substrate_smiles": "reaction_smiles"}), rankings
    )
    pd.testing.assert_frame_equal(evaluate_substrate_panel(labels, rankings), expected)


def test_row_comparison_detects_sequence_or_label_drift(olea_source):
    root, config, source = olea_source
    labels, proteins, _ = panels.build_panel("olea", config, root)
    comparison = panels.compare_prepared_rows(source, labels, proteins, "Activity")
    assert comparison.sequence_matches_exactly.all()
    assert comparison.substrate_matches_exactly.all()
    assert comparison.published_label_matches_exactly.all()
    labels.loc[0, "published_binary_activity"] = 0
    with pytest.raises(ValueError, match="differ from the original"):
        panels.compare_prepared_rows(source, labels, proteins, "Activity")


def test_actual_registry_covers_all_six_families_with_pinned_checksums():
    registry = panels.load_registry()
    assert set(registry["datasets"]) == {
        "olea",
        "bkace",
        "esterase",
        "halogenase",
        "phosphatase",
        "glycosyltransferase",
    }
    assert len(registry["source_revision"]) == 40
    assert registry["datasets"]["olea"]["pairs"] == 1095
    assert registry["datasets"]["bkace"]["pairs"] == 2737
    for metadata in registry["source_files"].values():
        assert len(metadata["sha256"]) == 64
        assert metadata["bytes"] > 0
