"""Evaluation primitives. Similarity is never implicitly an activity probability."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np


def _validate_unit_scores(scores: np.ndarray) -> None:
    """Enforce the same finite unit-interval scores for fitting and prediction."""
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores must be finite and in [0,1]")


def fit_bin_calibrator(scores, labels, n_bins=10):
    """Fixed-width bins with a Beta(1,1) prior; fit on development labels only.

    Empty bins use the smoothed development prevalence. Scores must be in [0,1].
    The output estimates the supplied label (e.g. Pfam overlap), not activity.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, float)
    if not len(scores) or len(scores) != len(labels):
        raise ValueError("Nonempty matched development scores and labels required")
    _validate_unit_scores(scores)
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("Labels must be binary")
    idx = np.minimum((scores * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins)
    successes = np.bincount(idx, weights=labels, minlength=n_bins)
    rates = (successes + 1) / (counts + 2)
    rates[counts == 0] = (labels.sum() + 1) / (len(labels) + 2)
    return rates


def calibrated_probabilities(scores, rates):
    scores = np.asarray(scores, float)
    _validate_unit_scores(scores)
    return np.asarray(rates)[
        np.minimum((scores * len(rates)).astype(int), len(rates) - 1)
    ]


def probability_metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels, float), np.asarray(probabilities, float)
    if not len(labels) or len(labels) != len(probabilities):
        raise ValueError("Nonempty matched labels and probabilities required")
    if not np.all(np.isin(labels, [0, 1])) or not np.all(np.isfinite(probabilities)):
        raise ValueError("Binary labels and finite probabilities required")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be in [0,1]")
    bins = np.minimum((probabilities * 10).astype(int), 9)
    ece = sum(
        float((bins == b).mean())
        * abs(labels[bins == b].mean() - probabilities[bins == b].mean())
        for b in range(10)
        if np.any(bins == b)
    )
    return {"ece": float(ece), "brier": float(np.mean((labels - probabilities) ** 2))}


def selective_metrics(labels, scores):
    """Expected risk under random ordering within exact score ties."""
    labels, scores = np.asarray(labels, float), np.asarray(scores, float)
    if not len(labels) or len(labels) != len(scores):
        raise ValueError("Nonempty matched labels and scores required")
    order = np.argsort(-scores, kind="stable")
    ys, ss = labels[order], scores[order]
    expected = np.empty(len(ys))
    start = 0
    while start < len(ys):
        end = start + 1
        while end < len(ys) and ss[end] == ss[start]:
            end += 1
        expected[start:end] = ys[start:end].mean()
        start = end
    accuracy = expected.cumsum() / np.arange(1, len(ys) + 1)
    return {
        "aurc": float((1 - accuracy).mean()),
        "acc_at_50pct_cov": float(accuracy[max(0, int(len(ys) * 0.5) - 1)]),
        "acc_at_80pct_cov": float(accuracy[max(0, int(len(ys) * 0.8) - 1)]),
        "acc_at_100pct_cov": float(accuracy[-1]),
    }


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(path, root, inputs, sources, parameters, outputs):
    """Content hashes capture dirty source files as well as the base Git revision."""
    root = Path(root)

    def hashes(paths):
        return {str(Path(p).relative_to(root)): file_sha256(p) for p in paths}

    manifest = {
        "schema_version": 1,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "inputs": hashes(inputs),
        "sources": hashes(sources),
        "parameters": parameters,
        "outputs": hashes(outputs),
        "limitations": [
            "Development evaluation, not a newly collected untouched test set",
            "Pfam overlap is a family proxy, not measured catalysis",
            "Reaction-group split is not sequence/family/template holdout",
            "Content hashes do not establish historical database release dates",
        ],
    }
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
