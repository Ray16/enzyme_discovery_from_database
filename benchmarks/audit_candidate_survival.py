"""Audit known-active survival and same-pool reranking at fixed budgets.

Inputs are frozen predictions and assay labels. Names in --stage identify the
actual observed snapshots; this script does not infer where earlier losses occurred.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_activity_panels import evaluate, evaluate_substrate_panel
from evaluation_utils import file_sha256
from validated_structure_reranking import is_validated_ensemble, rerank_validated_slots

KEYS = ["query_id", "accession"]


def ordered_scores(scores: pd.DataFrame) -> pd.DataFrame:
    if not set(KEYS + ["score"]) <= set(scores):
        raise ValueError("Expected query_id, accession, score")
    if scores[KEYS].isna().any().any() or scores.duplicated(KEYS).any():
        raise ValueError("Each query and accession must identify one score")
    score = pd.to_numeric(scores.score, errors="raise")
    if not np.isfinite(score).all():
        raise ValueError("Scores must be finite")
    return scores.assign(score=score).sort_values(
        ["query_id", "score", "accession"], ascending=[True, False, True]
    )


def round_robin_pool(channels: list[pd.DataFrame], budget: int) -> pd.DataFrame:
    """Merge ranked channels fairly with one shared cap on unique candidates."""
    from itertools import zip_longest

    if not channels or budget < 1:
        raise ValueError("Require at least one channel and a positive budget")
    grouped = [
        {
            query: group.accession.tolist()
            for query, group in ordered_scores(scores).groupby("query_id")
        }
        for scores in channels
    ]
    rows = []
    for query in sorted(set().union(*(groups.keys() for groups in grouped))):
        seen = set()
        for level in zip_longest(*(groups.get(query, []) for groups in grouped)):
            for accession in level:
                if (
                    accession is not None
                    and accession not in seen
                    and len(seen) < budget
                ):
                    seen.add(accession)
                    rows.append((query, accession, -len(seen)))
            if len(seen) >= budget:
                break
    return pd.DataFrame(rows, columns=KEYS + ["score"])


def count_state(accessions, states, state):
    return sum(states.get(accession) == state for accession in accessions)


def audit_scores(labels, stages, rerankers, *, pool_budget: int, screening_budget: int):
    """Return per-query coverage and paired screening outcomes on common pools."""
    if min(pool_budget, screening_budget) < 1 or screening_budget > pool_budget:
        raise ValueError("Require 1 <= screening budget <= pool budget")
    if (
        labels[KEYS + ["activity_state"]].isna().any().any()
        or labels.duplicated(KEYS).any()
    ):
        raise ValueError("Labels must identify unique assay pairs")
    if not set(labels.activity_state) <= {
        "active",
        "inactive",
        "unmeasured",
        "expression_failed",
    }:
        raise ValueError("Unsupported activity state")
    by_query = {
        query: dict(zip(group.accession, group.activity_state))
        for query, group in labels.groupby("query_id")
    }
    rows = []
    for stage, scores in stages.items():
        scores = ordered_scores(scores)
        unknown = set(scores.query_id) - by_query.keys()
        if unknown:
            raise ValueError(f"{stage}: unknown query IDs")
        pools = {query: group for query, group in scores.groupby("query_id")}
        for query, states in by_query.items():
            pool = pools.get(query, scores.iloc[:0])
            shortlist = pool.head(pool_budget)
            positives = {acc for acc, state in states.items() if state == "active"}
            rows.append(
                {
                    "stage": stage,
                    "query_id": query,
                    "known_active": len(positives),
                    "available": len(pool),
                    "available_actives": len(positives & set(pool.accession)),
                    "shortlisted": len(shortlist),
                    "shortlisted_actives": len(positives & set(shortlist.accession)),
                }
            )
    survival = pd.DataFrame(rows)
    paired = []
    for name, predictions in rerankers.items():
        if name not in stages:
            raise ValueError(f"No baseline pool named {name}")
        baseline = ordered_scores(stages[name]).groupby("query_id").head(pool_budget)
        methods = {
            method: ordered_scores(scores) for method, scores in predictions.items()
        }
        for method, scores in methods.items():
            if set(scores.query_id) - by_query.keys():
                raise ValueError(f"{method}: unknown query IDs")
            for query, group in baseline.groupby("query_id"):
                states = by_query[query]
                query_scores = scores[scores.query_id.eq(query)].set_index("accession")
                provided = query_scores.score
                matched = group.accession.map(provided)
                # An incomplete score set cannot be compared as a full-pool
                # reranker. Report its coverage and leave the effect undefined.
                complete = matched.notna().all()
                before = group.head(screening_budget).accession
                after = (
                    ordered_scores(group.assign(score=matched))
                    .head(screening_budget)
                    .accession
                    if complete
                    else None
                )

                a = count_state(before, states, "active")
                b = count_state(after, states, "active") if complete else None
                paired.append(
                    {
                        "stage": name,
                        "method": method,
                        "query_id": query,
                        "n_candidates": len(group),
                        "n_scored": int(matched.notna().sum()),
                        "complete_pool": bool(complete),
                        "n_validated_structures": (
                            int(
                                group.accession.map(query_scores["structure_validated"])
                                .fillna(False)
                                .sum()
                            )
                            if "structure_validated" in query_scores
                            else None
                        ),
                        "baseline_actives": a,
                        "reranked_actives": b,
                        "delta_actives": b - a if complete else None,
                        "baseline_hit": int(a > 0),
                        "reranked_hit": int(b > 0) if complete else None,
                        "baseline_measured": a
                        + count_state(before, states, "inactive"),
                        "reranked_measured": b + count_state(after, states, "inactive")
                        if complete
                        else None,
                    }
                )
    return survival, pd.DataFrame(paired)


def held_out_query_activity_prior(labels: pd.DataFrame) -> pd.DataFrame:
    """Smoothed enzyme activity frequency on other queries in the same panel.

    This diagnostic control uses other labeled substrates from the same study.
    It is not an unseen-family baseline or a scaffold-held-out evaluation.
    """
    measured = labels.activity_state.isin(["active", "inactive"]).astype(int)
    active = labels.activity_state.eq("active").astype(int)
    protein = labels.accession
    training_measured = measured.groupby(protein).transform("sum") - measured
    training_active = active.groupby(protein).transform("sum") - active
    return labels[KEYS].assign(score=(training_active + 1) / (training_measured + 2))


def structural_predictions(
    baseline: pd.DataFrame,
    records: list[dict],
    *,
    budget: int,
    window: int,
    weight: float,
) -> pd.DataFrame:
    """Convert per-query validator outputs to a complete ranking with baseline fallback."""
    by_query: dict[str, dict] = {}
    for record in records:
        candidates = by_query.setdefault(record["query_id"], {})
        accession = record["accession"]
        if accession in candidates:
            raise ValueError("Duplicate structural ensemble")
        candidates[accession] = record
    pools = ordered_scores(baseline).groupby("query_id").head(budget)
    if set(by_query) - set(pools.query_id):
        raise ValueError("Structural ensembles contain unknown queries")
    rows = []
    for query, group in pools.groupby("query_id"):
        order = rerank_validated_slots(
            group.accession.tolist(),
            by_query.get(query, {}),
            window=window,
            structure_weight=weight,
        )
        validated = {
            acc
            for acc in group.accession.head(window)
            if is_validated_ensemble(by_query.get(query, {}).get(acc, {}))
        }
        rows.extend(
            (query, acc, -rank, acc in validated) for rank, acc in enumerate(order)
        )
    return pd.DataFrame(rows, columns=KEYS + ["score", "structure_validated"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--rankings", type=Path, required=True, help="TSV with method and score columns"
    )
    parser.add_argument(
        "--reranker",
        action="append",
        nargs=3,
        default=[],
        metavar=("POOL", "METHOD", "TSV"),
    )
    parser.add_argument(
        "--union",
        nargs="+",
        help="Report a round-robin pool built from these methods, in order",
    )
    parser.add_argument(
        "--validated-structure",
        nargs=3,
        action="append",
        default=[],
        metavar=("POOL", "METHOD", "JSONL"),
        help="Validator output records with query_id and accession, each as one JSON line",
    )
    parser.add_argument("--structure-window", type=int, default=15)
    parser.add_argument("--structure-weight", type=float, default=0.5)
    parser.add_argument(
        "--closed-panel-scores",
        type=Path,
        help="Complete method/query_id/accession/score TSV for comparison with an activity prior",
    )
    parser.add_argument("--pool-budget", type=int, default=50)
    parser.add_argument("--screening-budget", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    labels = pd.read_csv(args.labels, sep="\t")
    rankings = pd.read_csv(args.rankings, sep="\t")
    stages = dict(tuple(rankings.groupby("method")))
    if args.union:
        if set(args.union) - stages.keys() or "round_robin_union" in stages:
            parser.error("Unknown union channel or reserved round_robin_union method")
        stages["round_robin_union"] = round_robin_pool(
            [stages[name] for name in args.union], args.pool_budget
        )
    rerankers = {}
    for pool, method, path in args.reranker:
        methods = rerankers.setdefault(pool, {})
        if method in methods:
            parser.error(f"Duplicate reranker for {pool}: {method}")
        methods[method] = pd.read_csv(path, sep="\t")
    for pool, method, path in args.validated_structure:
        methods = rerankers.setdefault(pool, {})
        if pool not in stages or method in methods:
            parser.error(f"Unknown pool or duplicate reranker: {pool}, {method}")
        records = [
            json.loads(line)
            for line in Path(path).read_text().splitlines()
            if line.strip()
        ]
        methods[method] = structural_predictions(
            stages[pool],
            records,
            budget=args.pool_budget,
            window=args.structure_window,
            weight=args.structure_weight,
        )
    survival, paired = audit_scores(
        labels,
        stages,
        rerankers,
        pool_budget=args.pool_budget,
        screening_budget=args.screening_budget,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    survival.to_csv(args.out_dir / "survival.tsv", sep="\t", index=False)
    paired.to_csv(args.out_dir / "paired.tsv", sep="\t", index=False)
    inputs = [args.labels, args.rankings, *(Path(path) for _, _, path in args.reranker)]
    inputs.extend(Path(path) for _, _, path in args.validated_structure)
    if args.closed_panel_scores:
        observed = pd.read_csv(args.closed_panel_scores, sep="\t")
        expected = set(labels[KEYS].itertuples(index=False, name=None))
        prior_name = "activity_prior_held_out_query"
        if (
            observed.empty
            or observed.method.isna().any()
            or prior_name in set(observed.method)
        ):
            parser.error(
                "Closed-panel scores require named methods distinct from the activity prior"
            )
        for name, group in observed.groupby("method"):
            scores = ordered_scores(group)
            if set(scores[KEYS].itertuples(index=False, name=None)) != expected:
                parser.error(f"{name}: closed-panel scores must cover all assay pairs")
        prior = held_out_query_activity_prior(labels).assign(method=prior_name)
        evaluate_panel = (
            evaluate if "reaction_smiles" in labels else evaluate_substrate_panel
        )
        result = evaluate_panel(
            labels, pd.concat([observed, prior]), budgets=(args.screening_budget,)
        )
        result.to_csv(args.out_dir / "closed_panel_prior.tsv", sep="\t", index=False)
        inputs.append(args.closed_panel_scores)
    manifest = {
        "input_sha256": {str(path): file_sha256(path) for path in inputs},
        "pool_budget": args.pool_budget,
        "screening_budget": args.screening_budget,
        "tie_break": "ascending accession",
        "stage_scope": "observed snapshots only",
        "rerankers": args.reranker,
        "union_channels": args.union,
        "closed_panel_prior": "other queries from same study"
        if args.closed_panel_scores
        else None,
        "validated_structure": args.validated_structure,
        "structure_window": args.structure_window,
        "structure_weight": args.structure_weight,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
