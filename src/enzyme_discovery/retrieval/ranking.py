"""Weight-free hierarchical mechanistic gating and pure substrate ranking.

Single authoritative ranking implementation shared by `TransformationSearchEngine`
and all benchmark scripts — eliminating composite weighted scores and ensuring
every benchmark evaluates the exact production algorithm.

Hierarchy (strictly lexicographic, zero tuned weights):
  1. Mechanistic tier (Stage 1):
       - Tier 2 (`same_type`): exact Stage-1 FG transformation class (+ H2O-bridged
         ligase class when requested).
       - Tier 1 (`token_overlap`): neighbor classes sharing signed FG tokens
         (only entered when `broaden=True` and Tier 2 has fewer than `top_k`
         surviving candidates).
       - Tier 0 (`corpus_fallback`): remaining corpus (only when `broaden=True`
         and Tiers 2+1 still have fewer than `top_k` surviving candidates).
  2. Hard physicochemical / thermodynamic / steric gates (Stage 1 & 2b):
       - `energy_coupling`, `exclude_uncoupled_hydrolysis`, `min_size_ratio`,
         `max_size_expansion`, `exclude_self_condensation`, `match_charge`,
         `require_mappable`.
  3. Pure single-metric ranking within each mechanistic tier (Stage 2):
       - `substrate` (default): pure whole-substrate/product bipartite Morgan
         Tanimoto (`sp_rms_tanimoto`), with lexicographic tie-breakers
         `(min_pair_tanimoto, ecfp4_diff_cosine, drfp_tanimoto)`.
       - `substrate_min`: bottleneck worst-matched substrate/product Tanimoto
         (`min_pair_tanimoto`), with tie-breakers
         `(sp_rms_tanimoto, ecfp4_diff_cosine, drfp_tanimoto)`.
       - `drfp`: pure DRFP Tanimoto (on stripped or full SMILES).
       - `ecfp4_diff`: pure chiral ECFP4-diff cosine (on stripped or full SMILES).
       - `hybrid`: L2-normalised `[ECFP4-diff || DRFP]` cosine.
       - `rxnfp`: pure RXNFP cosine (database seeds only).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from enzyme_discovery.retrieval.fingerprints import (
    canonical_scaffold_key,
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
    hybrid_cosine_batch,
)

SCOPE_PRIORITY = {
    "same_type": 2,
    "token_overlap": 1,
    "corpus_fallback": 0,
}


def _empty_ranking(
    cache: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, Any]], dict[int, int]]:
    """Return empty typed arrays without replacing the caller's cache."""
    return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32), cache, {}


def _filter_candidates(
    candidate_indices: np.ndarray,
    get_substrate_metrics: Callable[[int], dict[str, Any]],
    min_size_ratio: float,
    max_size_expansion: float | None,
    exclude_self_condensation: bool,
    match_charge: bool,
) -> np.ndarray:
    """Apply hard gates in order, computing substrate metrics only as needed."""
    kept: list[int] = []
    for candidate_idx in candidate_indices.tolist():
        metrics = get_substrate_metrics(candidate_idx)
        if min_size_ratio > 0.0 and float(metrics["size_ratio"]) < min_size_ratio:
            continue
        if max_size_expansion is not None and float(metrics["size_expansion"]) > max_size_expansion:
            continue
        if exclude_self_condensation and bool(metrics["is_self_condensation"]):
            continue
        if match_charge and not bool(metrics["charge_compatible"]):
            continue
        kept.append(candidate_idx)
    return np.array(kept, dtype=np.int32)


def _sorted_candidate_positions(
    candidate_indices: np.ndarray,
    scope_map: dict[int, str],
    fg_jacc_map: dict[int, float],
    primary: np.ndarray,
    tie1: np.ndarray,
    tie2: np.ndarray,
    tie3: np.ndarray,
) -> list[int]:
    """Sort by scope, metric scores, FG overlap, then ascending candidate index."""
    order_keys: list[tuple[int, float, float, float, float, float, int]] = []
    for position, candidate_idx in enumerate(candidate_indices.tolist()):
        scope = scope_map.get(candidate_idx, "corpus_fallback")
        order_keys.append((
            -SCOPE_PRIORITY.get(scope, 0),
            -float(primary[position]),
            -float(tie1[position]),
            -float(tie2[position]),
            -float(tie3[position]),
            -float(fg_jacc_map.get(candidate_idx, 0.0)),
            candidate_idx,
        ))
    return sorted(range(len(candidate_indices)), key=lambda position: order_keys[position])


def _select_scaffold_representatives(
    candidate_indices: np.ndarray,
    sorted_positions: list[int],
    candidate_smiles: list[str] | np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, dict[int, int], dict[int, list[int]]]:
    """Select representatives while counting variants across all ranked candidates."""
    selected_positions: list[int] = []
    scaffold_representatives: dict[str, int] = {}
    variant_counts: dict[int, int] = {}
    merged_indices: dict[int, list[int]] = {}
    for position in sorted_positions:
        candidate_idx = int(candidate_indices[position])
        scaffold = canonical_scaffold_key(str(candidate_smiles[candidate_idx]))
        if scaffold in scaffold_representatives:
            representative_idx = scaffold_representatives[scaffold]
            variant_counts[representative_idx] += 1
            merged_indices[representative_idx].append(candidate_idx)
            continue
        scaffold_representatives[scaffold] = candidate_idx
        variant_counts[candidate_idx] = 1
        merged_indices[candidate_idx] = [candidate_idx]
        if len(selected_positions) < top_k:
            selected_positions.append(position)
    return np.array(selected_positions, dtype=np.int32), variant_counts, merged_indices


def _metric_scores(
    *,
    cand_idxs: np.ndarray,
    metric: str,
    get_substrate_metrics: Callable[[int], dict[str, Any]],
    drfp_scores: np.ndarray,
    ecfp_scores: np.ndarray,
    q_ecfp_unit: np.ndarray | None,
    q_ecfp_norm: float,
    ecfp_unit_mat: np.ndarray | None,
    ecfp_norm_arr: np.ndarray | None,
    q_drfp_packed: np.ndarray,
    q_drfp_pop: int,
    drfp_mat: np.ndarray,
    drfp_pop_arr: np.ndarray,
    seed_rxnfp_vec: np.ndarray | None,
    rxnfp_unit_mat: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the primary metric and its ordered tie-breakers."""
    n = len(cand_idxs)
    primary = np.zeros((n,), dtype=np.float32)
    tie1 = np.zeros((n,), dtype=np.float32)
    tie2 = np.zeros((n,), dtype=np.float32)
    tie3 = np.zeros((n,), dtype=np.float32)

    if metric in ("substrate", "substrate_min"):
        for pos, candidate_idx in enumerate(cand_idxs.tolist()):
            substrate_metrics = get_substrate_metrics(candidate_idx)
            substrate_rms = float(substrate_metrics["sp_rms_tanimoto"])
            minimum_pair = float(substrate_metrics["min_pair_tanimoto"])
            if metric == "substrate":
                primary[pos] = substrate_rms
                tie1[pos] = minimum_pair
            else:
                primary[pos] = minimum_pair
                tie1[pos] = substrate_rms
            # Chiral ECFP4-diff cosine breaks 2D enantiomer/diastereomer ties cleanly
            tie2[pos] = float(ecfp_scores[pos])
            tie3[pos] = float(drfp_scores[pos])
    elif metric == "drfp":
        primary = drfp_scores
        tie1 = ecfp_scores
    elif metric == "ecfp4_diff":
        primary = ecfp_scores
        tie1 = drfp_scores
    elif metric == "hybrid":
        if q_ecfp_unit is None or ecfp_unit_mat is None or ecfp_norm_arr is None:
            primary = drfp_scores
        else:
            primary = hybrid_cosine_batch(
                q_ecfp_unit,
                q_ecfp_norm,
                q_drfp_packed,
                q_drfp_pop,
                ecfp_unit_mat[cand_idxs],
                ecfp_norm_arr[cand_idxs],
                drfp_mat[cand_idxs],
                drfp_pop_arr[cand_idxs],
            )
        tie1 = drfp_scores
    elif metric == "rxnfp":
        if seed_rxnfp_vec is None or rxnfp_unit_mat is None:
            primary = drfp_scores
        else:
            primary = (rxnfp_unit_mat[cand_idxs] @ seed_rxnfp_vec).astype(np.float32)
        tie1 = drfp_scores
    else:
        primary = drfp_scores

    return primary, tie1, tie2, tie3


def rank_gated_candidates(
    *,
    cand_idxs: np.ndarray,
    scope_map: dict[int, str],
    fg_jacc_map: dict[int, float],
    metric: str,
    top_k: int,
    query_stripped_smi: str,
    cand_stripped_smiles: list[str] | np.ndarray,
    q_drfp_packed: np.ndarray,
    q_drfp_pop: int,
    drfp_mat: np.ndarray,
    drfp_pop_arr: np.ndarray,
    q_ecfp_unit: np.ndarray | None = None,
    q_ecfp_norm: float = 0.0,
    ecfp_unit_mat: np.ndarray | None = None,
    ecfp_norm_arr: np.ndarray | None = None,
    seed_rxnfp_vec: np.ndarray | None = None,
    rxnfp_unit_mat: np.ndarray | None = None,
    min_size_ratio: float = 0.0,
    max_size_expansion: float | None = None,
    exclude_self_condensation: bool = False,
    match_charge: bool = False,
    deduplicate_scaffolds: bool = False,
    sub_metrics_cache: dict[int, dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict[str, Any]], dict[int, int]]:
    """Filter and rank candidates without any composite weighted scores.

    Returns
    -------
    top_fp_idxs : np.ndarray (int32)
        Selected candidate indices in ranked order (length <= top_k).
    top_scores : np.ndarray (float32)
        Primary single-metric score for each selected candidate.
    sub_metrics_cache : dict[int, dict]
        Cached `compute_whole_substrate_similarity` results for evaluated candidates.
    variant_counts : dict[int, int]
        Number of collapsed scaffold variants represented by each returned candidate
        (all 1 when `deduplicate_scaffolds=False`).
    """
    cache: dict[int, dict[str, Any]] = {} if sub_metrics_cache is None else sub_metrics_cache
    if len(cand_idxs) == 0:
        return _empty_ranking(cache)

    resolved_metric = "substrate" if metric == "combined" else metric

    def get_substrate_metrics(candidate_idx: int) -> dict[str, Any]:
        metrics = cache.get(candidate_idx)
        if metrics is None:
            metrics = compute_whole_substrate_similarity(
                query_stripped_smi, str(cand_stripped_smiles[candidate_idx])
            )
            cache[candidate_idx] = metrics
        return metrics

    # 1. Apply hard steric / self-condensation / pH-7 charge gates
    if (
        min_size_ratio > 0.0
        or max_size_expansion is not None
        or exclude_self_condensation
        or match_charge
    ):
        cand_idxs = _filter_candidates(
            cand_idxs, get_substrate_metrics, min_size_ratio, max_size_expansion,
            exclude_self_condensation, match_charge,
        )

    if len(cand_idxs) == 0:
        return _empty_ranking(cache)

    # 2. Compute pure single-metric primary score + lexicographic tie-breakers
    drfp_scores = drfp_tanimoto_batch(
        q_drfp_packed,
        q_drfp_pop,
        drfp_mat[cand_idxs],
        drfp_pop_arr[cand_idxs],
    )

    if (
        q_ecfp_unit is not None
        and ecfp_unit_mat is not None
        and ecfp_norm_arr is not None
        and q_ecfp_norm > 0.0
    ):
        raw_cosine = (ecfp_unit_mat[cand_idxs] @ q_ecfp_unit).astype(np.float32)
        ecfp_scores = np.where(
            ecfp_norm_arr[cand_idxs] > 0.0, np.maximum(0.0, raw_cosine), 0.0
        ).astype(np.float32)
    else:
        ecfp_scores = np.zeros((len(cand_idxs),), dtype=np.float32)

    primary, tie1, tie2, tie3 = _metric_scores(
        cand_idxs=cand_idxs,
        metric=resolved_metric,
        get_substrate_metrics=get_substrate_metrics,
        drfp_scores=drfp_scores,
        ecfp_scores=ecfp_scores,
        q_ecfp_unit=q_ecfp_unit,
        q_ecfp_norm=q_ecfp_norm,
        ecfp_unit_mat=ecfp_unit_mat,
        ecfp_norm_arr=ecfp_norm_arr,
        q_drfp_packed=q_drfp_packed,
        q_drfp_pop=q_drfp_pop,
        drfp_mat=drfp_mat,
        drfp_pop_arr=drfp_pop_arr,
        seed_rxnfp_vec=seed_rxnfp_vec,
        rxnfp_unit_mat=rxnfp_unit_mat,
    )

    sorted_pos = _sorted_candidate_positions(
        cand_idxs, scope_map, fg_jacc_map, primary, tie1, tie2, tie3
    )

    if deduplicate_scaffolds:
        top_pos, variant_counts, merged_indices = _select_scaffold_representatives(
            cand_idxs, sorted_pos, cand_stripped_smiles, top_k
        )
    else:
        top_pos = np.array(sorted_pos[:top_k], dtype=np.int32)
        variant_counts = {}
        merged_indices = {}

    top_fp_idxs = cand_idxs[top_pos]
    top_scores = primary[top_pos]
    out_variants = {int(idx): variant_counts.get(int(idx), 1) for idx in top_fp_idxs.tolist()}
    for candidate_idx in top_fp_idxs.tolist():
        candidate_idx = int(candidate_idx)
        if deduplicate_scaffolds:
            metrics = get_substrate_metrics(candidate_idx)
            metrics["merged_fp_idxs"] = merged_indices.get(candidate_idx, [candidate_idx])
        elif candidate_idx in cache:
            cache[candidate_idx]["merged_fp_idxs"] = [candidate_idx]

    return top_fp_idxs, top_scores, cache, out_variants
