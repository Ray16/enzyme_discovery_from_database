"""Measure Huang Hit@5 over frozen candidate depths with cached Horizyn inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from audit_candidate_survival import ordered_scores, round_robin_pool
from evaluation_utils import file_sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "benchmarks/outputs"
HORIZYN = ROOT / "benchmarks/external/horizyn"
DEPTHS = (20, 50, 100, 200)
CHANNELS = ("production_gated", "chiral_ecfp4_diff", "raw_drfp")


def rerank_cached(order: list[str], scores: dict[str, float]) -> list[str]:
    """Rerank scored accessions among their original slots."""
    slots = [index for index, acc in enumerate(order) if acc in scores]
    ranked = sorted(
        (order[index] for index in slots), key=lambda acc: (-scores[acc], acc)
    )
    result = order.copy()
    for index, accession in zip(slots, ranked, strict=True):
        result[index] = accession
    return result


def score_horizyn(queries, requested, cache_path, checkpoint, config_path):
    import numpy as np
    import torch

    sys.path[:0] = [str(HORIZYN), str(HORIZYN / "scripts")]
    from horizyn.config import load_config
    from horizyn.lightning_module import HorizynLitModule
    from predict import build_reaction_fingerprint

    torch.set_num_threads(2)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    available = sorted(requested & cache.keys())
    if not available:
        raise ValueError("No requested proteins in the frozen embedding cache")
    model = HorizynLitModule.load_from_checkpoint(
        str(checkpoint), map_location="cpu"
    ).eval()
    config = load_config(str(config_path))
    with torch.inference_mode():
        batch = torch.from_numpy(
            np.stack([np.asarray(cache[acc], dtype=np.float32) for acc in available])
        )
        targets = torch.cat(
            [model.model.target_encoder(chunk) for chunk in batch.split(512)]
        )
        score_rows = {}
        for query_id, reaction in queries.items():
            fps, _ = build_reaction_fingerprint(reaction, config, bidirectional=True)
            vector = model.model.query_encoder(fps).mean(dim=0)
            values = (targets @ vector).tolist()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite scores for {query_id}")
            score_rows[query_id] = dict(zip(available, values, strict=True))
    return score_rows


def summarize_pools(labels, rankings, scores):
    positives = (
        labels[labels.activity_state.eq("active")]
        .groupby("query_id")
        .accession.apply(set)
    )
    stages = {name: ordered_scores(rows) for name, rows in rankings.groupby("method")}
    rows = []
    for depth in DEPTHS:
        pools = {
            name: stages[name].groupby("query_id").head(depth) for name in CHANNELS
        }
        pools["round_robin_union"] = round_robin_pool(
            [stages[name] for name in CHANNELS], depth
        )
        for pool_name, pool in pools.items():
            grouped = {
                query: group.accession.tolist()
                for query, group in pool.groupby("query_id")
            }
            for query, active in positives.items():
                order = grouped.get(query, [])
                cached = scores[query]
                before = set(order[:5]) & active
                after = set(rerank_cached(order, cached)[:5]) & active
                rows.append(
                    {
                        "pool": pool_name,
                        "depth": depth,
                        "query_id": query,
                        "n_candidates": len(order),
                        "n_scored": sum(acc in cached for acc in order),
                        "oracle_hit5": bool(set(order) & active),
                        "retrieval_hit5": bool(before),
                        "horizyn_cached_hit5": bool(after),
                        "retrieval_actives5": len(before),
                        "horizyn_cached_actives5": len(after),
                    }
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=OUTPUTS / "huang2015_horizyn_hit5_depth"
    )
    args = parser.parse_args()
    labels_path = OUTPUTS / "huang2015_phosphatase_activity_labels.tsv"
    rankings_path = OUTPUTS / "huang2015_phosphatase_rankings.tsv"
    cache_path = OUTPUTS / "prott5_sprot_and_huang_cache.pt"
    config_path = HORIZYN / "configs/sota.yaml"
    checkpoint = HORIZYN / "checkpoints/horizyn_v1_0_dev.ckpt"
    labels = pd.read_csv(labels_path, sep="\t")
    if (
        labels.duplicated(["query_id", "accession"]).any()
        or labels.groupby("query_id").reaction_smiles.nunique().ne(1).any()
    ):
        raise ValueError(
            "Assay labels must identify unique pairs and one reaction per query"
        )
    ranks = pd.read_csv(rankings_path, sep="\t")
    requested = set(labels.accession)
    for _, group in ranks.groupby("method"):
        requested.update(
            ordered_scores(group).groupby("query_id").head(max(DEPTHS)).accession
        )
    queries = labels.drop_duplicates("query_id").set_index("query_id").reaction_smiles
    scores = score_horizyn(queries, requested, cache_path, checkpoint, config_path)
    per_query = summarize_pools(labels, ranks, scores)
    summary = per_query.groupby(["pool", "depth"]).agg(
        queries=("query_id", "size"),
        mean_candidates=("n_candidates", "mean"),
        candidate_positions=("n_candidates", "sum"),
        scored_positions=("n_scored", "sum"),
        pool_has_active=("oracle_hit5", "mean"),
        retrieval_hit5=("retrieval_hit5", "mean"),
        horizyn_cached_hit5=("horizyn_cached_hit5", "mean"),
    )
    summary["score_coverage"] = summary.scored_positions / summary.candidate_positions
    closed = []
    for query, group in labels.groupby("query_id"):
        active = set(group[group.activity_state.eq("active")].accession)
        if not active:
            continue
        if set(group.accession) - scores[query].keys():
            raise ValueError(f"Incomplete closed-panel scores for {query}")
        order = sorted(group.accession, key=lambda acc: (-scores[query][acc], acc))
        closed.append((query, len(order), bool(set(order[:5]) & active)))
    closed = pd.DataFrame(closed, columns=["query_id", "n_candidates", "horizyn_hit5"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_query.to_csv(args.out_dir / "per_query.tsv", sep="\t", index=False)
    summary.to_csv(args.out_dir / "summary.tsv", sep="\t")
    closed.to_csv(args.out_dir / "closed_panel.tsv", sep="\t", index=False)
    manifest = {
        "input_sha256": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in [
                labels_path,
                rankings_path,
                cache_path,
                config_path,
                checkpoint,
            ]
        },
        "depths": DEPTHS,
        "screening_budget": 5,
        "channels": CHANNELS,
        "endpoint": "at least one labeled active among first five, over queries with known positives",
        "missing_embedding_policy": "keep original slots for candidates without scores",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(summary.round(4).to_string())
    print(f"Closed-panel Horizyn Hit@5: {closed.horizyn_hit5.sum()}/{len(closed)}")


if __name__ == "__main__":
    main()
