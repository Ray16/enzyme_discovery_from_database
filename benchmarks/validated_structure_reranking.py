"""Fixed-pool structural reranking using reviewed ensemble results."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any


def is_validated_ensemble(ensemble: Mapping[str, Any]) -> bool:
    validation = ensemble.get("validation", {})
    return (
        validation.get("eligible_for_reranking") is True
        and validation.get("status") == "pass"
    )


def rerank_validated_slots(
    baseline: list[str],
    ensembles: Mapping[str, Mapping[str, Any]],
    *,
    window: int,
    structure_weight: float,
    score_key: str = "mean_validated_score",
) -> list[str]:
    """Fuse ranks among validated candidates within the baseline window.

    Missing or rejected ensembles keep their original slots. The input is
    ordered from best to worst. The structural score must increase with quality.
    """
    if window < 1 or not 0 <= structure_weight <= 1:
        raise ValueError("Require a positive window and structure weight in [0, 1]")
    if len(set(baseline)) != len(baseline):
        raise ValueError("Baseline contains duplicate candidates")
    eligible: list[tuple[int, str, float]] = []
    for index, accession in enumerate(baseline[:window]):
        ensemble = ensembles.get(accession, {})
        if not is_validated_ensemble(ensemble):
            continue
        score = float(ensemble[score_key])
        if not isfinite(score):
            raise ValueError(f"Invalid validated score for {accession}")
        eligible.append((index, accession, score))

    # Average ranks give tied structural scores identical weight.
    structural_ranks: dict[str, float] = {}
    ordered = sorted(eligible, key=lambda item: -item[2])
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][2] == ordered[start][2]:
            end += 1
        for _, accession, _ in ordered[start:end]:
            structural_ranks[accession] = (start + end - 1) / 2
        start = end
    candidates = [item[1] for item in eligible]
    fused = sorted(
        enumerate(candidates),
        key=lambda item: (
            (1 - structure_weight) * item[0]
            + structure_weight * structural_ranks[item[1]]
        ),
    )
    result = baseline.copy()
    for (slot, _, _), (_, accession) in zip(eligible, fused):
        result[slot] = accession
    return result
