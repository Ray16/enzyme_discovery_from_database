"""Swiss-Prot-first, reaction-balanced, 3-mer farthest-point cohort sampling."""
from __future__ import annotations

import numpy as np
import pandas as pd

_AA_LUT = np.full(128, -1, dtype=np.int32)
for _i, _aa in enumerate("ACDEFGHIKLMNPQRSTVWY"):
    _AA_LUT[ord(_aa)] = _i


def kmer3_unit_vector(seq: str) -> np.ndarray:
    """L2-normalized 8,000-dim amino-acid 3-mer frequency vector."""
    vec = np.zeros(8000, dtype=np.float32)
    if not seq or len(seq) < 3:
        return vec
    arr = np.frombuffer(seq.upper().encode("ascii", errors="ignore"), dtype=np.uint8)
    idx = _AA_LUT[np.minimum(arr, 127)]
    valid = (idx[:-2] >= 0) & (idx[1:-1] >= 0) & (idx[2:] >= 0)
    if np.any(valid):
        codes = idx[:-2][valid] * 400 + idx[1:-1][valid] * 20 + idx[2:][valid]
        np.add.at(vec, codes, 1.0)
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
    return vec


def _farthest_point_select(
    vecs: np.ndarray,
    seed_idxs: list[int],
    target_k: int,
    candidate_idxs: list[int],
) -> list[int]:
    """Deterministic max-min cosine-distance selection starting from `seed_idxs`."""
    selected = list(seed_idxs)
    if len(selected) >= target_k or not candidate_idxs:
        return selected[:target_k]
    rem = [i for i in candidate_idxs if i not in set(selected)]
    if not rem:
        return selected

    if not selected:
        # Start from the medoid (highest mean similarity) for deterministic anchoring
        sub = vecs[rem]
        sim_sum = (sub @ sub.T).sum(axis=1)
        first = rem[int(np.argmax(sim_sum))]
        selected.append(first)
        rem.remove(first)

    if len(selected) >= target_k or not rem:
        return selected[:target_k]

    rem_arr = np.array(rem, dtype=np.int32)
    max_sim = (vecs[rem_arr] @ vecs[selected].T).max(axis=1)
    chosen_mask = np.zeros(len(rem_arr), dtype=bool)

    while len(selected) < target_k and not np.all(chosen_mask):
        masked_sim = np.where(chosen_mask, np.inf, max_sim)
        pick_pos = int(np.argmin(masked_sim))
        chosen_mask[pick_pos] = True
        picked_idx = int(rem_arr[pick_pos])
        selected.append(picked_idx)
        new_sim = vecs[rem_arr] @ vecs[picked_idx]
        max_sim = np.maximum(max_sim, new_sim)

    return selected[:target_k]


def sample_reviewed_first_cohort(
    df: pd.DataFrame,
    *,
    total_budget: int = 100,
    max_per_reaction: int = 20,
    min_length: int = 80,
    max_length: int = 1200,
    rxn_ranks: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select a reaction-balanced cohort prioritizing Swiss-Prot reviewed enzymes
    first (`review_tier='reviewed'`), then filling diversity slots via 3-mer
    farthest-point sampling (`review_tier='trembl_diversity'`).

    Returns `(selected_df, neighborhood_df, summary_dict)`.
    """
    if df.empty:
        return df.copy(), pd.DataFrame(), {"selected": 0, "reviewed": 0, "trembl": 0}

    work = df.copy()
    work["length"] = work["sequence"].astype(str).str.len()
    work = work[(work["length"] >= min_length) & (work["length"] <= max_length)].copy()
    if work.empty:
        return work, pd.DataFrame(), {"selected": 0, "reviewed": 0, "trembl": 0}

    # Normalize reviewed flag to bool
    work["_rev"] = work["reviewed"].astype(str).str.lower().isin({"true", "1", "yes", "reviewed"})
    work = work.sort_values(
        by=["rxn_id", "_rev", "accession"], ascending=[True, False, True]
    ).reset_index(drop=True)

    vecs = np.vstack([kmer3_unit_vector(s) for s in work["sequence"].astype(str)])

    # Compute per-reaction quota (rank-weighted when rxn_ranks provided, else balanced)
    rxn_groups = list(work.groupby("rxn_id", sort=True).indices.items())
    n_rxns = len(rxn_groups)
    quotas: dict[str, int] = {}
    remaining_budget = total_budget

    if rxn_ranks:
        # Harmonic rank weighting (1 / rank): higher-ranked substrate matches
        # receive proportionally larger enzyme quotas, with a floor of 1 where budget allows.
        ranked_groups = sorted(
            rxn_groups, key=lambda kv: (int(rxn_ranks.get(kv[0], 10**6)), kv[0])
        )
        weights = {rid: 1.0 / max(1, int(rxn_ranks.get(rid, n_rxns + 1))) for rid, _ in ranked_groups}
        w_sum = sum(weights.values()) or 1.0
        for rxn_id, idxs in ranked_groups:
            if remaining_budget <= 0:
                quotas[rxn_id] = 0
                continue
            target = max(1, int(round(total_budget * (weights[rxn_id] / w_sum))))
            take = min(len(idxs), max_per_reaction, target, remaining_budget)
            quotas[rxn_id] = take
            remaining_budget -= take
        # Distribute any remaining budget to top-ranked reactions first
        if remaining_budget > 0:
            for rxn_id, idxs in ranked_groups:
                room = min(len(idxs), max_per_reaction) - quotas[rxn_id]
                if room > 0 and remaining_budget > 0:
                    add = min(room, remaining_budget)
                    quotas[rxn_id] += add
                    remaining_budget -= add
    else:
        base_cap = min(max_per_reaction, max(1, total_budget // max(1, n_rxns)))
        # First pass: satisfy small reactions completely
        for rxn_id, idxs in sorted(rxn_groups, key=lambda kv: len(kv[1])):
            take = min(len(idxs), base_cap, remaining_budget)
            quotas[rxn_id] = take
            remaining_budget -= take
        # Second pass: distribute leftover budget up to max_per_reaction
        if remaining_budget > 0:
            for rxn_id, idxs in sorted(rxn_groups, key=lambda kv: -len(kv[1])):
                room = min(len(idxs), max_per_reaction) - quotas[rxn_id]
                if room > 0 and remaining_budget > 0:
                    add = min(room, remaining_budget)
                    quotas[rxn_id] += add
                    remaining_budget -= add

    selected_rows = []
    nb_rows = []
    for rxn_id, idxs in rxn_groups:
        idxs_list = list(idxs)
        k = quotas.get(rxn_id, 0)
        if k <= 0:
            continue
        rev_idxs = [i for i in idxs_list if bool(work.at[i, "_rev"])]
        trembl_idxs = [i for i in idxs_list if not bool(work.at[i, "_rev"])]

        # Tier 1: reviewed Swiss-Prot first (farthest-point if reviewed exceeds quota)
        if len(rev_idxs) <= k:
            tier1 = list(rev_idxs)
        else:
            tier1 = _farthest_point_select(vecs, [], k, rev_idxs)

        # Tier 2: fill remaining slots from TrEMBL via farthest-point from Tier 1
        final_idxs = _farthest_point_select(vecs, tier1, k, trembl_idxs)
        tier1_set = set(tier1)
        final_set = set(final_idxs)

        for rank, idx in enumerate(final_idxs, 1):
            row = work.loc[idx].drop(labels=["_rev"]).to_dict()
            row["review_tier"] = "reviewed" if idx in tier1_set else "trembl_diversity"
            row["cohort_rank_in_rxn"] = rank
            selected_rows.append(row)

        # Neighborhood map: link non-selected sequences to their nearest selected representative
        sel_vecs = vecs[final_idxs]
        for idx in idxs_list:
            if idx in final_set:
                continue
            sims = sel_vecs @ vecs[idx]
            best_pos = int(np.argmax(sims))
            rep_idx = final_idxs[best_pos]
            nb_rows.append({
                "rxn_id": rxn_id,
                "accession": work.at[idx, "accession"],
                "reviewed": bool(work.at[idx, "_rev"]),
                "nearest_rep_accession": work.at[rep_idx, "accession"],
                "kmer3_cosine": round(float(sims[best_pos]), 4),
            })

    sel_df = pd.DataFrame(selected_rows)
    nb_df = pd.DataFrame(nb_rows)
    n_rev = int((sel_df["review_tier"] == "reviewed").sum()) if not sel_df.empty else 0
    summary = {
        "input_sequences": int(len(work)),
        "n_reactions": int(n_rxns),
        "selected": int(len(sel_df)),
        "reviewed": n_rev,
        "trembl_diversity": int(len(sel_df)) - n_rev,
    }
    return sel_df, nb_df, summary
