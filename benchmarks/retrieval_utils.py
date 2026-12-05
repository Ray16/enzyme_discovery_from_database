"""Shared candidate exclusions for retrieval benchmark evaluation."""

from __future__ import annotations

import numpy as np


def non_leaky_reaction_mask(
    pool: np.ndarray,
    query_idx: int,
    query_canonical: str,
    query_stripped: str,
    canonical_smiles: np.ndarray,
    stripped_smiles: np.ndarray,
) -> np.ndarray:
    """Exclude self and exact canonical/stripped duplicates, retaining empty-query rules."""
    mask = pool != query_idx
    if query_canonical:
        mask &= canonical_smiles[pool] != query_canonical
    if query_stripped:
        mask &= stripped_smiles[pool] != query_stripped
    return mask
