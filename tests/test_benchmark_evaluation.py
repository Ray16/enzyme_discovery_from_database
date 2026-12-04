"""Statistical checks using independently calculable examples."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "evaluation_utils", Path(__file__).resolve().parents[1] / "benchmarks/evaluation_utils.py")
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


def test_calibrator_uses_only_development_labels_and_handles_empty_bins():
    rates = evaluation.fit_bin_calibrator([0., 0., 1.], [0, 1, 1], n_bins=2)
    assert np.allclose(rates, [.5, 2 / 3])
    assert np.allclose(evaluation.calibrated_probabilities([0., .25, 1.], rates), [.5, .5, 2 / 3])
    rates = evaluation.fit_bin_calibrator([0.], [1], n_bins=10)
    assert np.allclose(rates, np.full(10, 2 / 3))


def test_probability_metrics_known_values_and_invalid_scores():
    assert evaluation.probability_metrics([0, 1], [0, 1]) == {"ece": 0., "brier": 0.}
    assert evaluation.probability_metrics([0, 1], [.5, .5]) == {"ece": 0., "brier": .25}
    with pytest.raises(ValueError):
        evaluation.probability_metrics([0], [1.5])
    with pytest.raises(ValueError):
        evaluation.fit_bin_calibrator([], [])


def test_selective_metrics_are_invariant_to_label_order_inside_score_ties():
    first = evaluation.selective_metrics([1, 0, 1, 0], [.8, .8, .2, .2])
    second = evaluation.selective_metrics([0, 1, 0, 1], [.8, .8, .2, .2])
    assert first == second
    assert first["aurc"] == .5
    perfect_order = evaluation.selective_metrics([1, 1, 0, 0], [1., .8, .4, .1])
    assert perfect_order["acc_at_50pct_cov"] == 1.


def test_activity_panel_does_not_count_unknown_or_expression_failure_as_inactive():
    spec = importlib.util.spec_from_file_location(
        "activity_panels", Path(__file__).resolve().parents[1] / "benchmarks/evaluate_activity_panels.py")
    panels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panels)
    labels = pd.DataFrame([
        dict(query_id=q, accession=a, activity_state=state, study_id="study",
             assay_id="assay", evidence_id="test-fixture", reaction_smiles="CCO>>CC=O")
        for q in ("q1", "q2")
        for a, state in (("A", "active"), ("B", "inactive"), ("C", "expression_failed"))])
    rankings = pd.DataFrame([
        dict(method="method", query_id="q1", accession=a, score=4-i)
        for i, a in enumerate(("A", "B", "C", "UNKNOWN"))])
    result = panels.evaluate(labels, rankings, budgets=(5,)).set_index("query_id")
    assert result.loc["q1", "conditional_measured_precision"] == .5
    assert result.loc["q1", "measured_fraction_selected"] == .5
    assert result.loc["q1", "n_unmeasured_selected"] == 1
    assert result.loc["q2", "hit_at_budget"] == 0
    assert result.loc["q2", "candidate_positive_coverage"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        panels.evaluate(labels, pd.concat([rankings, rankings]))


def test_frozen_sequence_cache_fails_instead_of_fetching_missing_entries(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "uniprot_utils", Path(__file__).resolve().parents[1] / "benchmarks/uniprot_utils.py")
    cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cache)
    monkeypatch.setattr(cache, "CACHE", tmp_path / "sequences.tsv")
    cache.CACHE.write_text("accession\tsequence\tprotein_existence\nA\tACDE\t1\n")
    assert cache.fetch_sequences({"A"}, offline=True).iloc[0]["sequence"] == "ACDE"
    with pytest.raises(FileNotFoundError, match="Frozen UniProt cache"):
        cache.fetch_sequences({"A", "B"}, offline=True)


def test_proxy_average_precision_does_not_reward_positive_first_score_ties(monkeypatch):
    import sys
    benchmark_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    monkeypatch.syspath_prepend(str(benchmark_dir))
    spec = importlib.util.spec_from_file_location(
        "proxy_probe", benchmark_dir / "bench_hard_negatives_and_calibration.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert probe._auprc(np.array([1, 1, 0, 0]), np.ones(4)) == .5
    assert probe._auprc(np.array([0, 1, 0, 1]), np.ones(4)) == .5
    # ceil(.9 * 3) positives must pass the threshold, not two out of three.
    assert probe._fpr_at_tpr(np.array([1, 1, 1, 0]), np.array([1., .5, 0., .1])) == 1.
