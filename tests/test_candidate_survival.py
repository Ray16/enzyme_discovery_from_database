"""Regression checks for comparisons at a fixed screening budget."""

from pathlib import Path

import pandas as pd
import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    import audit_candidate_survival

    return audit_candidate_survival


def scores(accessions):
    return pd.DataFrame(
        {
            "query_id": "q",
            "accession": accessions,
            "score": range(len(accessions), 0, -1),
        }
    )


def test_union_caps_unique_candidates_and_reports_survival(audit):
    base, alternate = scores(["a", "b", "c"]), scores(["a", "d", "e"])
    union = audit.round_robin_pool([base, alternate], 3)
    assert union.accession.tolist() == ["a", "b", "d"]
    labels = pd.DataFrame(
        {
            "query_id": ["q", "q"],
            "accession": ["a", "d"],
            "activity_state": ["inactive", "active"],
        }
    )
    survival, paired = audit.audit_scores(
        labels,
        {"base": base, "union": union},
        {"union": {"partial": alternate, "full": scores(["d", "a", "b"])}},
        pool_budget=3,
        screening_budget=1,
    )
    assert survival.shortlisted_actives.tolist() == [0, 1]
    assert paired.complete_pool.tolist() == [False, True]
    assert pd.isna(paired.iloc[0].delta_actives)
    assert paired.iloc[1].delta_actives == 1


def test_validated_structure_preserves_slots_and_ties(audit):
    def ensemble(accession, score, eligible=True):
        return {
            "query_id": "q",
            "accession": accession,
            "mean_validated_score": score,
            "validation": {
                "status": "pass" if eligible else "unverified_or_failed",
                "eligible_for_reranking": eligible,
            },
        }

    base = scores(["a", "b", "c", "d", "e"])
    observations = [
        ensemble("a", 0.1),
        ensemble("b", 10, False),
        ensemble("c", 0.8),
        ensemble("d", 0.8),
        ensemble("e", 0.9),
    ]
    ranked = audit.structural_predictions(
        base, observations, budget=5, window=4, weight=1
    )
    assert ranked.accession.tolist() == ["c", "b", "d", "a", "e"]
    unchanged = audit.structural_predictions(base, [], budget=5, window=4, weight=0.5)
    assert unchanged.accession.tolist() == base.accession.tolist()


def test_activity_prior_excludes_held_out_labels(audit):
    labels = pd.DataFrame(
        {
            "query_id": ["q1", "q2", "q3"],
            "accession": ["a", "a", "a"],
            "activity_state": ["active", "inactive", "unmeasured"],
        }
    )
    before = audit.held_out_query_activity_prior(labels)
    assert before.score.tolist() == [1 / 3, 2 / 3, 1 / 2]
    labels.loc[0, "activity_state"] = "inactive"
    after = audit.held_out_query_activity_prior(labels)
    assert after.score.iloc[0] == before.score.iloc[0]
