"""Swiss-Prot-first, cross-reaction-deduplicated, outlier-bounded cohort sampling."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

_AA_LUT = np.full(128, -1, dtype=np.int32)
for _i, _aa in enumerate("ACDEFGHIKLMNPQRSTVWY"):
    _AA_LUT[ord(_aa)] = _i

_SCOPE_WEIGHT = {
    "same_type": 1.0,
    "token_overlap": 0.5,
    "corpus_fallback": 0.25,
}


def _fill_remaining_quotas(
    quotas: dict[str, int],
    groups: list[tuple[str, np.ndarray]],
    max_per_reaction: int,
    remaining_budget: int,
) -> None:
    """Fill available quota room in the caller's policy-specific group order."""
    if remaining_budget > 0:
        for reaction_id, indices in groups:
            room = min(len(indices), max_per_reaction) - quotas[reaction_id]
            if room > 0 and remaining_budget > 0:
                additional = min(room, remaining_budget)
                quotas[reaction_id] += additional
                remaining_budget -= additional


def _allocate_reaction_quotas(
    work: pd.DataFrame,
    total_budget: int,
    max_per_reaction: int,
    rxn_ranks: dict[str, int] | None,
    rxn_scores: dict[str, float] | None,
    rxn_scopes: dict[str, str] | None,
) -> tuple[list[tuple[str, np.ndarray]], int, dict[str, int]]:
    """Allocate the budget using the existing rank-weighted or balanced policy."""
    # Compute per-reaction quota (rank- & score-weighted when rxn_ranks provided, else balanced)
    rxn_groups = list(work.groupby("rxn_id", sort=True).indices.items())
    n_rxns = len(rxn_groups)
    quotas: dict[str, int] = {}
    remaining_budget = total_budget

    if rxn_ranks:
        ranked_groups = sorted(
            rxn_groups, key=lambda kv: (int(rxn_ranks.get(kv[0], 10**6)), kv[0])
        )
        weights: dict[str, float] = {}
        for rid, _ in ranked_groups:
            rk = max(1, int(rxn_ranks.get(rid, n_rxns + 1)))
            sc_mult = max(0.1, float(rxn_scores.get(rid, 1.0))) if rxn_scores else 1.0
            tier_mult = (
                _SCOPE_WEIGHT.get(str(rxn_scopes.get(rid, "same_type")), 1.0)
                if rxn_scopes
                else 1.0
            )
            weights[rid] = (tier_mult * sc_mult) / rk
        w_sum = sum(weights.values()) or 1.0
        for rxn_id, idxs in ranked_groups:
            if remaining_budget <= 0:
                quotas[rxn_id] = 0
                continue
            target = max(1, int(round(total_budget * (weights[rxn_id] / w_sum))))
            take = min(len(idxs), max_per_reaction, target, remaining_budget)
            quotas[rxn_id] = take
            remaining_budget -= take
        _fill_remaining_quotas(
            quotas=quotas,
            groups=ranked_groups,
            max_per_reaction=max_per_reaction,
            remaining_budget=remaining_budget,
        )
    else:
        base_cap = min(max_per_reaction, max(1, total_budget // max(1, n_rxns)))
        for rxn_id, idxs in sorted(rxn_groups, key=lambda kv: len(kv[1])):
            take = min(len(idxs), base_cap, remaining_budget)
            quotas[rxn_id] = take
            remaining_budget -= take
        _fill_remaining_quotas(
            quotas,
            sorted(rxn_groups, key=lambda kv: -len(kv[1])),
            max_per_reaction,
            remaining_budget,
        )
    return rxn_groups, n_rxns, quotas


def _prepare_cohort_pool(
    work: pd.DataFrame, rxn_ranks: dict[str, int] | None
) -> tuple[pd.DataFrame, int]:
    """Annotate priorities and remove exact cross-reaction sequence duplicates."""
    # Normalize reviewed flag to bool and ensure sequence_sha256 exists
    work["_rev"] = (
        work["reviewed"].astype(str).str.lower().isin({"true", "1", "yes", "reviewed"})
    )
    if "sequence_sha256" not in work.columns:
        work["sequence_sha256"] = [
            hashlib.sha256(str(s).encode()).hexdigest() for s in work["sequence"]
        ]

    # Global cross-reaction deduplication: keep highest-ranked reaction (then reviewed=True)
    if rxn_ranks:
        work["_rk"] = [int(rxn_ranks.get(str(r), 10**6)) for r in work["rxn_id"]]
    else:
        work["_rk"] = 0
    n_before_dedup = len(work)
    work = (
        work.sort_values(
            by=["_rk", "_rev", "rxn_id", "accession"],
            ascending=[True, False, True, True],
        )
        .drop_duplicates(subset=["sequence_sha256"], keep="first")
        .sort_values(by=["rxn_id", "_rev", "accession"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    n_cross_rxn_dups = n_before_dedup - len(work)
    return work, n_cross_rxn_dups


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
    *,
    min_seed_sim: float = 0.0,
) -> list[int]:
    """Deterministic max-min cosine-distance selection starting from `seed_idxs`.

    When `min_seed_sim > 0` and `seed_idxs` is non-empty, candidates whose
    similarity to the seed medoid is below `min_seed_sim` are deferred so
    chimeric/misannotated TrEMBL outliers are not picked ahead of true family
    homologs.
    """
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

    # Partition into in-family candidates (sim to seed centroid >= min_seed_sim) vs outliers
    if min_seed_sim > 0.0 and seed_idxs:
        seed_centroid = vecs[seed_idxs].mean(axis=0)
        c_norm = float(np.linalg.norm(seed_centroid))
        if c_norm > 0.0:
            seed_centroid = seed_centroid / c_norm
            rem_sims = vecs[rem] @ seed_centroid
            in_fam = [i for i, s in zip(rem, rem_sims) if float(s) >= min_seed_sim]
            outliers = [i for i, s in zip(rem, rem_sims) if float(s) < min_seed_sim]
            if in_fam:
                selected = _farthest_point_select(
                    vecs, selected, target_k, in_fam, min_seed_sim=0.0
                )
                if len(selected) >= target_k or not outliers:
                    return selected[:target_k]
                rem = outliers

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


def _parse_pfam_set(val: object) -> set[str]:
    if not val or (isinstance(val, float) and np.isnan(val)):
        return set()
    return {p.strip() for p in str(val).split(";") if p.strip()}


def _compute_readiness_flags(row: dict) -> tuple[bool, str]:
    flags: list[str] = []
    if int(row.get("n_transmem", 0) or 0) > 0:
        flags.append("transmembrane")
    if bool(row.get("has_signal_peptide", False)):
        flags.append("signal_peptide")
    if bool(row.get("is_heteromeric", False)):
        flags.append("heteromeric_subunit")
    pe = row.get("protein_existence", None)
    if pe is not None and not (isinstance(pe, float) and np.isnan(pe)):
        try:
            if int(pe) >= 4:
                flags.append("low_pe")
        except (ValueError, TypeError):
            pass
    return (len(flags) == 0), ";".join(flags)


def sample_reviewed_first_cohort(
    df: pd.DataFrame,
    *,
    total_budget: int = 100,
    max_per_reaction: int = 20,
    min_length: int = 80,
    max_length: int = 1200,
    rxn_ranks: dict[str, int] | None = None,
    rxn_scores: dict[str, float] | None = None,
    rxn_scopes: dict[str, str] | None = None,
    min_trembl_seed_sim: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select a cross-reaction-deduplicated, reaction-balanced cohort prioritizing
    Swiss-Prot reviewed enzymes first (`review_tier='reviewed'`), then filling
    diversity slots from Pfam-consistent, outlier-bounded TrEMBL homologs
    (`review_tier='trembl_diversity'`).

    Returns `(selected_df, neighborhood_df, summary_dict)`.
    """
    if df.empty:
        return (
            df.copy(),
            pd.DataFrame(),
            {"selected": 0, "reviewed": 0, "trembl_diversity": 0},
        )

    work = df.copy()
    work["length"] = work["sequence"].astype(str).str.len()
    work = work[(work["length"] >= min_length) & (work["length"] <= max_length)].copy()
    if work.empty:
        return (
            work,
            pd.DataFrame(),
            {"selected": 0, "reviewed": 0, "trembl_diversity": 0},
        )

    work, n_cross_rxn_dups = _prepare_cohort_pool(work, rxn_ranks)

    vecs = np.vstack([kmer3_unit_vector(s) for s in work["sequence"].astype(str)])

    rxn_groups, n_rxns, quotas = _allocate_reaction_quotas(
        work=work,
        total_budget=total_budget,
        max_per_reaction=max_per_reaction,
        rxn_ranks=rxn_ranks,
        rxn_scores=rxn_scores,
        rxn_scopes=rxn_scopes,
    )

    has_pfam_col = "pfam" in work.columns
    has_pe_col = "protein_existence" in work.columns

    selected_rows = []
    nb_rows = []
    for rxn_id, idxs in rxn_groups:
        idxs_list = list(idxs)
        k = quotas.get(rxn_id, 0)
        if k <= 0:
            continue
        rev_idxs = [i for i in idxs_list if bool(work.at[i, "_rev"])]
        trembl_idxs = [i for i in idxs_list if not bool(work.at[i, "_rev"])]

        # Tier 1: reviewed Swiss-Prot first
        if len(rev_idxs) <= k:
            tier1 = list(rev_idxs)
        else:
            tier1 = _farthest_point_select(vecs, [], k, rev_idxs)

        # Tier 2: Pfam-consistent + PE<=3 prioritized, outlier-bounded TrEMBL diversity
        final_idxs = list(tier1)
        if len(final_idxs) < k and trembl_idxs:
            seed_pfams: set[str] = set()
            if has_pfam_col and rev_idxs:
                for i in rev_idxs:
                    seed_pfams.update(_parse_pfam_set(work.at[i, "pfam"]))

            def _is_pfam_ok(i: int) -> bool:
                if not seed_pfams or not has_pfam_col:
                    return True
                return bool(_parse_pfam_set(work.at[i, "pfam"]) & seed_pfams)

            def _is_pe_ok(i: int) -> bool:
                if not has_pe_col:
                    return True
                val = work.at[i, "protein_existence"]
                try:
                    return int(val) <= 3
                except (ValueError, TypeError):
                    return True

            # Tiered TrEMBL pools: (Pfam-matched & PE<=3) -> (Pfam-matched) -> (remaining)
            pool_a = [i for i in trembl_idxs if _is_pfam_ok(i) and _is_pe_ok(i)]
            pool_b = [i for i in trembl_idxs if _is_pfam_ok(i) and i not in set(pool_a)]
            pool_c = [
                i for i in trembl_idxs if i not in set(pool_a) and i not in set(pool_b)
            ]
            for pool in (pool_a, pool_b, pool_c):
                if len(final_idxs) >= k:
                    break
                if pool:
                    final_idxs = _farthest_point_select(
                        vecs, final_idxs, k, pool, min_seed_sim=min_trembl_seed_sim
                    )

        tier1_set = set(tier1)
        final_set = set(final_idxs)

        for rank, idx in enumerate(final_idxs, 1):
            row = work.loc[idx].drop(labels=["_rev", "_rk"]).to_dict()
            row["review_tier"] = "reviewed" if idx in tier1_set else "trembl_diversity"
            row["cohort_rank_in_rxn"] = rank
            ready, flags = _compute_readiness_flags(row)
            row["downstream_ready"] = ready
            row["readiness_flags"] = flags
            selected_rows.append(row)

        # Neighborhood map: link non-selected sequences to their nearest selected representative
        sel_vecs = vecs[final_idxs]
        for idx in idxs_list:
            if idx in final_set:
                continue
            sims = sel_vecs @ vecs[idx]
            best_pos = int(np.argmax(sims))
            rep_idx = final_idxs[best_pos]
            nb_rows.append(
                {
                    "rxn_id": rxn_id,
                    "accession": work.at[idx, "accession"],
                    "reviewed": bool(work.at[idx, "_rev"]),
                    "nearest_rep_accession": work.at[rep_idx, "accession"],
                    "kmer3_cosine": round(float(sims[best_pos]), 4),
                }
            )

    sel_df = pd.DataFrame(selected_rows)
    nb_df = pd.DataFrame(nb_rows)
    n_rev = int((sel_df["review_tier"] == "reviewed").sum()) if not sel_df.empty else 0
    n_ready = int(sel_df["downstream_ready"].sum()) if not sel_df.empty else 0
    summary = {
        "input_sequences": int(len(work)),
        "cross_reaction_duplicates_removed": int(n_cross_rxn_dups),
        "n_reactions": int(n_rxns),
        "selected": int(len(sel_df)),
        "reviewed": n_rev,
        "trembl_diversity": int(len(sel_df)) - n_rev,
        "downstream_ready": n_ready,
    }
    return sel_df, nb_df, summary
