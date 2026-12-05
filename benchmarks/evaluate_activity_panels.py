#!/usr/bin/env python
"""Evaluate externally curated exact enzyme/substrate assay panels.

Labels TSV: query_id, accession, activity_state, study_id, assay_id, evidence_id,
reaction_smiles. query_id must identify one reaction AND assay condition.
activity_state: active | inactive | unmeasured | expression_failed.
Rankings TSV: method, query_id, accession, score (higher is better).
No labels are inferred from Pfam, EC, missing annotation or expression failure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STATES = {"active", "inactive", "unmeasured", "expression_failed"}


def evaluate(labels, rankings, budgets=(5, 15, 50)):
    return _evaluate(labels, rankings, budgets, query_context="reaction_smiles")


def evaluate_substrate_panel(labels, rankings, budgets=(5, 15, 50)):
    """Evaluate substrate assay panels without inventing full reaction products."""
    return _evaluate(labels, rankings, budgets, query_context="substrate_smiles")


def _evaluate(labels, rankings, budgets, *, query_context):
    required = {
        "query_id",
        "accession",
        "activity_state",
        "study_id",
        "assay_id",
        "evidence_id",
        query_context,
    }
    if not required <= set(labels.columns) or not {
        "method",
        "query_id",
        "accession",
        "score",
    } <= set(rankings.columns):
        raise ValueError("Missing required panel or ranking columns; see module schema")
    if (
        labels[list(required)].isna().any().any()
        or (labels[list(required)].astype(str).apply(lambda c: c.str.strip()) == "")
        .any()
        .any()
    ):
        raise ValueError("Every label requires assay context and evidence provenance")
    if not set(labels.activity_state) <= STATES:
        raise ValueError("Unknown activity_state")
    if labels.duplicated(["query_id", "accession"]).any():
        raise ValueError(
            "Duplicate assay labels; use separate query IDs for distinct conditions"
        )
    if (
        rankings.empty
        or rankings[["method", "query_id", "accession", "score"]].isna().any().any()
    ):
        raise ValueError(
            "Nonempty rankings with complete identifiers and scores required"
        )
    if rankings.duplicated(["method", "query_id", "accession"]).any():
        raise ValueError("Duplicate enzyme consumes multiple screening slots")
    if not np.isfinite(pd.to_numeric(rankings.score, errors="raise")).all():
        raise ValueError("Ranking scores must be finite")
    if set(rankings.query_id) - set(labels.query_id):
        raise ValueError("Rankings contain queries without panel labels")
    if any(b <= 0 for b in budgets):
        raise ValueError("Budgets must be positive")
    records = []
    for query, panel in labels.groupby("query_id"):
        for context in ("study_id", "assay_id", query_context):
            if panel[context].nunique() != 1:
                raise ValueError(f"query_id must identify one {context}")
        states = panel.set_index("accession").activity_state.to_dict()
        positive_ids = {a for a, state in states.items() if state == "active"}
        for method in sorted(rankings.method.unique()):
            ranked = rankings[
                (rankings.query_id == query) & (rankings.method == method)
            ]
            ranked = ranked.assign(score=pd.to_numeric(ranked.score)).sort_values(
                ["score", "accession"], ascending=[False, True]
            )
            # Missing methods/queries remain in the denominator with zero hits.
            accessions = ranked.accession.tolist()
            for budget in budgets:
                selected = accessions[:budget]
                active = sum(states.get(a) == "active" for a in selected)
                inactive = sum(states.get(a) == "inactive" for a in selected)
                measured = active + inactive
                records.append(
                    {
                        "study_id": panel.study_id.iloc[0],
                        "query_id": query,
                        "method": method,
                        "budget": budget,
                        "n_selected": len(selected),
                        "n_known_active": len(positive_ids),
                        "n_active_selected": active,
                        "hit_at_budget": int(active > 0) if positive_ids else np.nan,
                        "known_positive_recall": active / len(positive_ids)
                        if positive_ids
                        else np.nan,
                        "conditional_measured_precision": active / measured
                        if measured
                        else np.nan,
                        "measured_fraction_selected": measured / len(selected)
                        if selected
                        else 0.0,
                        "known_active_fraction_selected": active / len(selected)
                        if selected
                        else np.nan,
                        "n_expression_failed_selected": sum(
                            states.get(a) == "expression_failed" for a in selected
                        ),
                        "n_unmeasured_selected": len(selected)
                        - measured
                        - sum(states.get(a) == "expression_failed" for a in selected),
                        "candidate_positive_coverage": len(
                            positive_ids & set(accessions)
                        )
                        / len(positive_ids)
                        if positive_ids
                        else np.nan,
                    }
                )
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--rankings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        pd.read_csv(args.labels, sep="\t", dtype=str),
        pd.read_csv(args.rankings, sep="\t", dtype=str),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, sep="\t", index=False)
    print(
        result.groupby(["method", "budget"])[
            ["hit_at_budget", "known_positive_recall", "measured_fraction_selected"]
        ]
        .mean()
        .to_string()
    )
