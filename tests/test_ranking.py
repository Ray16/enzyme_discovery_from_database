"""Behavioral coverage for the shared ranking API, without a database index."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from enzyme_discovery.retrieval import ranking


@pytest.fixture
def ranking_inputs() -> dict[str, Any]:
    return {
        "cand_idxs": np.array([4, 3, 2, 1, 0], dtype=np.int32),
        "scope_map": {0: "same_type", 1: "token_overlap", 2: "token_overlap"},
        "fg_jacc_map": {1: 1.0, 2: 0.0},
        "metric": "substrate",
        "top_k": 5,
        "query_stripped_smi": "CC>>CO",
        "cand_stripped_smiles": ["CC>>CO", "CCC>>CCO", "CC>>CO", "C>>CO", "N>>O"],
        "q_drfp_packed": np.array([15], dtype=np.uint8),
        "q_drfp_pop": 4,
        "drfp_mat": np.array([[15], [15], [15], [3], [15]], dtype=np.uint8),
        "drfp_pop_arr": np.array([4, 4, 4, 2, 4]),
        "q_ecfp_unit": np.array([1.0], dtype=np.float32),
        "q_ecfp_norm": 1.0,
        "ecfp_unit_mat": np.array([[.1], [.2], [.9], [.8], [.8]], dtype=np.float32),
        "ecfp_norm_arr": np.ones(5),
        "sub_metrics_cache": {
            idx: {
                "sp_rms_tanimoto": [.1, .8, .8, .7, .7][idx],
                "min_pair_tanimoto": [.1, .2, .2, .3, .3][idx],
                "size_ratio": 1.0,
                "size_expansion": 2.0,
                "is_self_condensation": False,
                "charge_compatible": True,
            }
            for idx in range(5)
        },
    }


@pytest.mark.parametrize("metric", ["substrate", "combined", "substrate_min", "drfp", "ecfp4_diff"])
def test_scope_precedes_scores_and_score_ties_precede_fg_overlap(ranking_inputs, metric):
    indices, scores, cache, variants = ranking.rank_gated_candidates(**dict(ranking_inputs, metric=metric))
    assert indices.tolist() == [0, 2, 1, 4, 3]
    assert indices.dtype == np.int32
    assert scores.dtype == np.float32
    assert cache is ranking_inputs["sub_metrics_cache"]
    assert variants == {idx: 1 for idx in range(5)}


@pytest.mark.parametrize("metric", ["rxnfp", "unknown"])
def test_drfp_fallback_keeps_fg_overlap_as_final_score_tie_breaker(ranking_inputs, metric):
    indices, _, _, _ = ranking.rank_gated_candidates(**dict(ranking_inputs, metric=metric))
    assert indices.tolist() == [0, 1, 2, 4, 3]


@pytest.mark.parametrize("missing", ["q_ecfp_unit", "ecfp_unit_mat", "ecfp_norm_arr"])
def test_hybrid_falls_back_to_drfp_when_ecfp_input_is_missing(ranking_inputs, missing):
    indices, scores, _, _ = ranking.rank_gated_candidates(
        **dict(ranking_inputs, metric="hybrid", **{missing: None})
    )
    assert indices.tolist() == [0, 1, 2, 4, 3]
    np.testing.assert_array_equal(scores, [1., 1., 1., 1., .5])


def test_rxnfp_uses_supplied_vectors_before_drfp_tie_breakers(ranking_inputs):
    indices, scores, _, _ = ranking.rank_gated_candidates(
        **dict(
            ranking_inputs,
            metric="rxnfp",
            seed_rxnfp_vec=np.array([1.], dtype=np.float32),
            rxnfp_unit_mat=np.array([[.1], [.2], [.9], [.8], [.7]], dtype=np.float32),
        )
    )
    assert indices.tolist() == [0, 2, 1, 3, 4]
    np.testing.assert_array_equal(scores, np.array([.1, .9, .2, .8, .7], dtype=np.float32))


def test_scaffold_merging_counts_variants_beyond_result_limit(ranking_inputs):
    indices, _, cache, variants = ranking.rank_gated_candidates(
        **dict(ranking_inputs, deduplicate_scaffolds=True, top_k=1)
    )
    assert indices.tolist() == [0]
    assert variants == {0: 2}
    assert cache[0]["merged_fp_idxs"] == [0, 2]


@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize("top_k", [0, -1])
def test_nonpositive_result_limits_keep_existing_slice_semantics(ranking_inputs, deduplicate, top_k):
    indices, _, _, _ = ranking.rank_gated_candidates(
        **dict(ranking_inputs, deduplicate_scaffolds=deduplicate, top_k=top_k)
    )
    expected = [0, 2, 1, 4] if top_k == -1 and not deduplicate else []
    assert indices.tolist() == expected


@pytest.mark.parametrize("empty_input", [False, True])
def test_empty_results_preserve_cache_and_array_types(ranking_inputs, empty_input):
    options = dict(ranking_inputs, min_size_ratio=2.0)
    if empty_input:
        options["cand_idxs"] = np.array([], dtype=np.int32)
    indices, scores, cache, variants = ranking.rank_gated_candidates(**options)
    assert indices.shape == scores.shape == (0,)
    assert indices.dtype == np.int32
    assert scores.dtype == np.float32
    assert cache is ranking_inputs["sub_metrics_cache"]
    assert variants == {}


def test_non_substrate_metric_does_not_populate_empty_cache(ranking_inputs, monkeypatch):
    def unexpected_similarity(*args):
        pytest.fail("Substrate similarity must remain lazy when no gate needs it")

    monkeypatch.setattr(ranking, "compute_whole_substrate_similarity", unexpected_similarity)
    cache = {}
    _, _, returned_cache, _ = ranking.rank_gated_candidates(
        **dict(ranking_inputs, metric="drfp", sub_metrics_cache=cache)
    )
    assert returned_cache is cache
    assert cache == {}


@pytest.mark.parametrize("gate", ["min_size_ratio", "max_size_expansion", "exclude_self_condensation", "match_charge"])
def test_gate_boundaries_and_rejections(ranking_inputs, gate):
    options = dict(ranking_inputs)
    rejected = ranking_inputs["sub_metrics_cache"][0]
    if gate == "min_size_ratio":
        options[gate] = 1.0
        rejected["size_ratio"] = .99
    elif gate == "max_size_expansion":
        options[gate] = 2.0
        rejected["size_expansion"] = 2.01
    elif gate == "exclude_self_condensation":
        options[gate] = True
        rejected["is_self_condensation"] = True
    else:
        options[gate] = True
        rejected["charge_compatible"] = False
    indices, _, cache, _ = ranking.rank_gated_candidates(**options)
    assert indices.tolist() == [2, 1, 4, 3]
    assert 0 in cache  # Filtering does not discard cached metrics.
