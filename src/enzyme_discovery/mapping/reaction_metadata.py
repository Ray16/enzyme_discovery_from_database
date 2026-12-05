"""Metadata combination shared by CLI and pipeline scaffold-variant mapping."""

from __future__ import annotations

from typing import Any


def merge_variant_metadata(
    base: dict[str, Any],
    variant_ids: list[str],
    metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Merge aliases and ECs in order, preserving duplicates and empty-value handling."""
    if variant_ids:
        alias_parts = [base.get("aliases", "") or ""] + [
            metadata[reaction_id].get("aliases", "") or ""
            for reaction_id in variant_ids
        ]
        ec_parts = [base.get("ec", "") or ""] + [
            metadata[reaction_id].get("ec", "") or "" for reaction_id in variant_ids
        ]
        base["aliases"] = "|".join(part for part in alias_parts if part)
        base["ec"] = ";".join(part for part in ec_parts if part)
    return base
