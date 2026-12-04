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
         `(min_pair_tanimoto, drfp_tanimoto, ecfp4_diff_cosine)`.
       - `substrate_min`: bottleneck worst-matched substrate/product Tanimoto
         (`min_pair_tanimoto`), with tie-breakers `(sp_rms_tanimoto, drfp_tanimoto)`.
       - `drfp`: pure DRFP Tanimoto (on stripped or full SMILES).
       - `ecfp4_diff`: pure chiral ECFP4-diff cosine (on stripped or full SMILES).
       - `hybrid`: L2-normalised `[ECFP4-diff || DRFP]` cosine.
       - `rxnfp`: pure RXNFP cosine (database seeds only).
"""
from __future__ import annotations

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
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            cache,
            {},
        )

    resolved_metric = "substrate" if metric == "combined" else metric

    def _get_sub(fp_i: int) -> dict[str, Any]:
        sm = cache.get(fp_i)
        if sm is None:
            sm = compute_whole_substrate_similarity(
                query_stripped_smi, str(cand_stripped_smiles[fp_i])
            )
            cache[fp_i] = sm
        return sm

    # 1. Apply hard steric / self-condensation / pH-7 charge gates
    if (
        min_size_ratio > 0.0
        or max_size_expansion is not None
        or exclude_self_condensation
        or match_charge
    ):
        kept = []
        for fp_i in cand_idxs.tolist():
            sm = _get_sub(fp_i)
            if min_size_ratio > 0.0 and float(sm["size_ratio"]) < min_size_ratio:
                continue
            if max_size_expansion is not None and float(sm["size_expansion"]) > max_size_expansion:
                continue
            if exclude_self_condensation and bool(sm["is_self_condensation"]):
                continue
            if match_charge and not bool(sm["charge_compatible"]):
                continue
            kept.append(fp_i)
        cand_idxs = np.array(kept, dtype=np.int32)

    if len(cand_idxs) == 0:
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            cache,
            {},
        )

    # 2. Compute pure single-metric primary score + lexicographic tie-breakers
    drfp_sc = drfp_tanimoto_batch(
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
        raw_cos = (ecfp_unit_mat[cand_idxs] @ q_ecfp_unit).astype(np.float32)
        ecfp_sc = np.where(
            ecfp_norm_arr[cand_idxs] > 0.0, np.maximum(0.0, raw_cos), 0.0
        ).astype(np.float32)
    else:
        ecfp_sc = np.zeros((len(cand_idxs),), dtype=np.float32)

    n = len(cand_idxs)
    primary = np.zeros((n,), dtype=np.float32)
    tie1 = np.zeros((n,), dtype=np.float32)
    tie2 = np.zeros((n,), dtype=np.float32)
    tie3 = np.zeros((n,), dtype=np.float32)

    if resolved_metric in ("substrate", "substrate_min"):
        for pos, fp_i in enumerate(cand_idxs.tolist()):
            sm = _get_sub(fp_i)
            sp_rms = float(sm["sp_rms_tanimoto"])
            min_pair = float(sm["min_pair_tanimoto"])
            if resolved_metric == "substrate":
                primary[pos] = sp_rms
                tie1[pos] = min_pair
            else:
                primary[pos] = min_pair
                tie1[pos] = sp_rms
            # Chiral ECFP4-diff cosine breaks 2D enantiomer/diastereomer ties cleanly
            tie2[pos] = float(ecfp_sc[pos])
            tie3[pos] = float(drfp_sc[pos])
    elif resolved_metric == "drfp":
        primary = drfp_sc
        tie1 = ecfp_sc
    elif resolved_metric == "ecfp4_diff":
        primary = ecfp_sc
        tie1 = drfp_sc
    elif resolved_metric == "hybrid":
        if q_ecfp_unit is None or ecfp_unit_mat is None or ecfp_norm_arr is None:
            primary = drfp_sc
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
        tie1 = drfp_sc
    elif resolved_metric == "rxnfp":
        if seed_rxnfp_vec is None or rxnfp_unit_mat is None:
            primary = drfp_sc
        else:
            primary = (rxnfp_unit_mat[cand_idxs] @ seed_rxnfp_vec).astype(np.float32)
        tie1 = drfp_sc
    else:
        primary = drfp_sc

    # 3. Strictly lexicographic sort:
    #    (scope_priority, fg_jaccard_within_overlap, primary_score, tie1, tie2, -fp_idx)
    order_keys = []
    for pos, fp_i in enumerate(cand_idxs.tolist()):
        sc_name = scope_map.get(fp_i, "corpus_fallback")
        sprio = SCOPE_PRIORITY.get(sc_name, 0)
        # Inside same_type, fg_jacc is 1.0 for everyone; inside token_overlap,
        # rank by substrate similarity first? No: preserve FG Jaccard tier only
        # as a coarse bucket? Actually, keep pure (sprio, primary, tie1, tie2)
        # so within token_overlap, strong substrate matches win over weak ones,
        # while exact same_type ALWAYS outranks token_overlap!
        fg_tie = float(fg_jacc_map.get(fp_i, 0.0))
        order_keys.append(
            (
                -sprio,
                -float(primary[pos]),
                -float(tie1[pos]),
                -float(tie2[pos]),
                -float(tie3[pos]),
                -fg_tie,
                fp_i,
            )
        )

    sorted_pos = sorted(range(n), key=lambda p: order_keys[p])

    # 4. Optional scaffold deduplication (collapse NAD+/NADP+/stereoisomer duplicates
    #    while preserving merged_fp_idxs so Stage 2 can still harvest their UniProt links)
    if deduplicate_scaffolds:
        selected_pos: list[int] = []
        key_to_rep_idx: dict[str, int] = {}
        variant_counts: dict[int, int] = {}
        merged_map: dict[int, list[int]] = {}
        for p in sorted_pos:
            fp_i = int(cand_idxs[p])
            skey = canonical_scaffold_key(str(cand_stripped_smiles[fp_i]))
            if skey in key_to_rep_idx:
                rep_i = key_to_rep_idx[skey]
                variant_counts[rep_i] += 1
                merged_map[rep_i].append(fp_i)
                continue
            key_to_rep_idx[skey] = fp_i
            variant_counts[fp_i] = 1
            merged_map[fp_i] = [fp_i]
            if len(selected_pos) < top_k:
                selected_pos.append(p)
        top_pos = np.array(selected_pos, dtype=np.int32)
        top_fp_idxs = cand_idxs[top_pos]
        top_scores = primary[top_pos]
        out_variants = {int(i): variant_counts.get(int(i), 1) for i in top_fp_idxs.tolist()}
        for rep_i in top_fp_idxs.tolist():
            rep_i_int = int(rep_i)
            sm_rec = _get_sub(rep_i_int)
            sm_rec["merged_fp_idxs"] = merged_map.get(rep_i_int, [rep_i_int])
    else:
        top_pos = np.array(sorted_pos[:top_k], dtype=np.int32)
        top_fp_idxs = cand_idxs[top_pos]
        top_scores = primary[top_pos]
        out_variants = {int(i): 1 for i in top_fp_idxs.tolist()}
        for rep_i in top_fp_idxs.tolist():
            rep_i_int = int(rep_i)
            if rep_i_int in cache:
                cache[rep_i_int]["merged_fp_idxs"] = [rep_i_int]

    return top_fp_idxs, top_scores, cache, out_variants
