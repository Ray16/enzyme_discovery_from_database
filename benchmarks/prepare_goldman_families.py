#!/usr/bin/env python
"""Prepare auditable full-screen Goldman family panels without model inference.

Original rows and published labels are preserved. Conservative evaluation labels
separate unsupported OleA zero-fills and untested GT entries from explicit negatives.
Reaction hypotheses are exported separately and never silently treated as measured
product identities. No training, GPU work or cofolding is performed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = Path(__file__).with_name("goldman_family_registry.json")
DEFAULT_REVIEW = ROOT / "benchmarks/outputs/goldman2022_review"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry(path: Path = REGISTRY_PATH) -> dict:
    return json.loads(path.read_text())


def ensure_sources(registry: dict, source_dir: Path, *, download: bool) -> None:
    """Fetch only pinned small source files; reject changed cache contents."""
    revision = registry["source_revision"]
    for relative, expected in registry["source_files"].items():
        target = source_dir / relative
        if not target.is_file():
            if not download:
                raise FileNotFoundError(
                    f"Missing frozen source: {target}; use --download"
                )
            url = f"https://raw.githubusercontent.com/samgoldman97/enzyme-datasets/{revision}/{relative}"
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected["sha256"]:
                raise ValueError(f"Downloaded source hash mismatch: {relative}")
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(target)
        if sha256_file(target) != expected["sha256"]:
            raise ValueError(f"Frozen source hash mismatch: {target}")


def _read_screen(path: Path, activity_column: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"SEQ": str, "SUBSTRATES": str})
    required = ["SEQ", "SUBSTRATES", activity_column]
    if not set(required) <= set(frame):
        raise ValueError(f"Missing screen columns in {path}")
    if frame[required].isna().any().any():
        raise ValueError(f"Missing sequence, substrate or activity in {path}")
    if (
        frame["SEQ"].str.strip().ne(frame["SEQ"]).any()
        or frame["SUBSTRATES"].str.strip().ne(frame["SUBSTRATES"]).any()
    ):
        raise ValueError(
            f"Unexpected whitespace requires explicit source review: {path}"
        )
    if frame["SEQ"].str.fullmatch(r"[A-Z]+").eq(False).any():
        raise ValueError(f"Invalid sequence in {path}")
    if frame.duplicated(["SEQ", "SUBSTRATES"]).any():
        raise ValueError(f"Duplicate assay pair in {path}; do not silently aggregate")
    frame = frame.copy()
    frame[activity_column] = pd.to_numeric(frame[activity_column], errors="raise")
    if not np.isfinite(frame[activity_column]).all():
        raise ValueError(f"Nonfinite source activity: {path}")
    return frame


def build_panel(
    dataset: str, spec: dict, source_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep one prepared row per upstream assay pair and retain its original ordinal."""
    relative = "data/processed/" + spec["binary"]
    frame = _read_screen(source_dir / relative, spec["activity"])
    values = frame[spec["activity"]]
    if not values.isin([0, 1]).all():
        raise ValueError("Published binary file contains nonbinary activities")
    actual = (frame["SEQ"].nunique(), frame["SUBSTRATES"].nunique(), len(frame))
    expected = (spec["enzymes"], spec["substrates"], spec["pairs"])
    if actual != expected:
        raise ValueError(f"{dataset} dimensions changed: {actual} != {expected}")
    sequences = sorted(frame["SEQ"].unique())
    substrates = sorted(frame["SUBSTRATES"].unique())
    sequence_ids = {
        value: f"{dataset.upper()}_E_{hashlib.sha256(value.encode()).hexdigest()[:16]}"
        for value in sequences
    }
    substrate_ids = {
        value: f"{dataset.upper()}_Q_{hashlib.sha256(value.encode()).hexdigest()[:16]}"
        for value in substrates
    }
    if len(set(sequence_ids.values())) != len(sequences) or len(
        set(substrate_ids.values())
    ) != len(substrates):
        raise ValueError("Local identifier hash collision")
    support = None
    if spec.get("support"):
        support = _read_screen(
            source_dir / "data/processed" / spec["support"], spec["continuous"]
        )
        support = support.set_index(["SEQ", "SUBSTRATES"])[spec["continuous"]]
        if not set(support.index) <= set(zip(frame["SEQ"], frame["SUBSTRATES"])):
            raise ValueError("Support table contains pairs outside the binary panel")
    rows = []
    for ordinal, record in enumerate(frame.to_dict("records"), 1):
        sequence, substrate = record["SEQ"], record["SUBSTRATES"]
        if Chem.MolFromSmiles(substrate) is None:
            raise ValueError(f"Invalid substrate SMILES in source row {ordinal}")
        binary = int(record[spec["activity"]])
        raw_value = (
            support.get((sequence, substrate), np.nan)
            if support is not None
            else np.nan
        )
        state = "active" if binary else "inactive"
        origin = "upstream_curated_binary"
        if dataset == "olea":
            if pd.isna(raw_value):
                if binary:
                    raise ValueError("OleA positive lacks supporting continuous record")
                state, origin = (
                    "unmeasured",
                    "upstream_zero_fill_without_continuous_record",
                )
            else:
                if int(float(raw_value) > 1e-8) != binary:
                    raise ValueError("OleA continuous/binary label mismatch")
                origin = "upstream_continuous_record"
        elif dataset == "glycosyltransferase":
            if raw_value not in (0, 1, 2, 3) or int(raw_value >= 2) != binary:
                raise ValueError("GT categorical/binary label mismatch")
            if pd.isna(raw_value):
                raise ValueError("GT binary pair lacks categorical evidence")
            if raw_value == 0:
                state, origin = "unmeasured", "upstream_category_zero_untested"
        elif support is not None and pd.isna(raw_value):
            raise ValueError(f"{dataset} binary pair lacks supporting readout")
        if dataset == "bkace":
            origin = "upstream_maximum_across_binary_replicates"
        rows.append(
            {
                "query_id": substrate_ids[substrate],
                "accession": sequence_ids[sequence],
                "activity_state": state,
                "published_activity_state": "active" if binary else "inactive",
                "published_binary_activity": binary,
                "source_readout": raw_value,
                "label_origin": origin,
                "source_file": relative,
                "source_record": ordinal,
                "source_index": record.get("Unnamed: 0", ordinal - 1),
                "study_id": spec["study"],
                "assay_id": spec["assay"],
                "evidence_id": "DOI:" + spec["doi"],
                "substrate_smiles": substrate,
                "protein_identifier_kind": "local_sequence_sha256_prefix_not_UniProt",
            }
        )
    labels = pd.DataFrame(rows)
    proteins = pd.DataFrame(
        [
            {
                "accession": sequence_ids[sequence],
                "sequence": sequence,
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            }
            for sequence in sequences
        ]
    )
    queries = pd.DataFrame(
        [
            {"query_id": substrate_ids[substrate], "substrate_smiles": substrate}
            for substrate in substrates
        ]
    )
    return labels, proteins, queries


def _hydrolysis_candidates(substrate: str) -> list[str]:
    """Enumerate distinct single ester hydrolyses instead of selecting the first site."""
    pattern = Chem.MolFromSmarts("[CX3](=[OX1])[OX2][#6]")
    molecule = Chem.MolFromSmiles(substrate)
    candidates = set()
    for carbonyl, _, ester_oxygen, _ in molecule.GetSubstructMatches(pattern):
        # Editing the graph also handles cyclic esters without duplicating a ring
        # into two overlapping product fragments.
        product = Chem.RWMol(molecule)
        product.RemoveBond(carbonyl, ester_oxygen)
        new_oxygen = product.AddAtom(Chem.Atom("O"))
        product.AddBond(carbonyl, new_oxygen, Chem.BondType.SINGLE)
        product = product.GetMol()
        Chem.SanitizeMol(product)
        candidate = f"{substrate}.O>>{Chem.MolToSmiles(product, isomericSmiles=True)}"
        _check_reaction_balance(candidate)
        candidates.add(candidate)
    return sorted(candidates)


def _check_reaction_balance(reaction: str) -> None:
    from rdkit.Chem import rdMolDescriptors

    left, right = (Chem.MolFromSmiles(side) for side in reaction.split(">>"))
    if left is None or right is None:
        raise ValueError("Invalid generated reaction")
    if rdMolDescriptors.CalcMolFormula(left) != rdMolDescriptors.CalcMolFormula(right):
        raise ValueError("Generated reaction violates atom/formal-charge balance")


def reaction_review(dataset: str, queries: pd.DataFrame) -> pd.DataFrame:
    """Separate specificity assay queries from unverified reaction-product hypotheses."""
    rows = []
    for query in queries.to_dict("records"):
        candidates = (
            _hydrolysis_candidates(query["substrate_smiles"])
            if dataset in {"olea", "esterase"}
            else []
        )
        status = "requires_product_and_reaction_center_review"
        if len(candidates) == 1:
            status = "balanced_hydrolysis_hypothesis_requires_assay_product_review"
        elif len(candidates) > 1:
            status = "ambiguous_hydrolysis_site_requires_review"
        rows.append(
            {
                **query,
                "reaction_smiles": "",
                "reaction_review_status": status,
                "candidate_reactions_json": json.dumps(candidates),
                "approved_for_reaction_model": False,
            }
        )
    return pd.DataFrame(rows)


def compare_prepared_rows(
    source: pd.DataFrame,
    labels: pd.DataFrame,
    proteins: pd.DataFrame,
    activity_column: str,
) -> pd.DataFrame:
    """Compare exported identities to source rows without reordering either side."""
    restored = labels["accession"].map(proteins.set_index("accession")["sequence"])
    digest = lambda value: hashlib.sha256(value.encode()).hexdigest()
    comparison = pd.DataFrame(
        {
            "source_record": np.arange(1, len(source) + 1),
            "source_index": source.get("Unnamed: 0", pd.Series(np.arange(len(source)))),
            "query_id": labels["query_id"],
            "accession": labels["accession"],
            "source_sequence_sha256": source["SEQ"].map(digest),
            "prepared_sequence_sha256": restored.map(digest),
            "source_substrate_smiles": source["SUBSTRATES"],
            "prepared_substrate_smiles": labels["substrate_smiles"],
            "source_binary_activity": source[activity_column],
            "prepared_published_binary_activity": labels["published_binary_activity"],
            "prepared_activity_state": labels["activity_state"],
            "label_origin": labels["label_origin"],
            "sequence_matches_exactly": source["SEQ"].eq(restored),
            "substrate_matches_exactly": source["SUBSTRATES"].eq(
                labels["substrate_smiles"]
            ),
            "published_label_matches_exactly": source[activity_column].eq(
                labels["published_binary_activity"]
            ),
        }
    )
    checks = [
        "sequence_matches_exactly",
        "substrate_matches_exactly",
        "published_label_matches_exactly",
    ]
    if len(source) != len(labels) or not comparison[checks].all().all():
        raise ValueError("Prepared rows differ from the original source")
    return comparison


def prepare(
    registry: dict, source_dir: Path, output_dir: Path, *, download: bool = False
) -> dict:
    ensure_sources(registry, source_dir, download=download)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source_registry.json").write_text(
        json.dumps(registry, indent=2) + "\n"
    )
    inventory = {"source_revision": registry["source_revision"], "datasets": {}}
    for dataset, spec in registry["datasets"].items():
        folder = output_dir / dataset
        original = folder / "original"
        original.mkdir(parents=True, exist_ok=True)
        paths = ["data/processed/" + spec["binary"], "bin/" + spec["parser"]]
        if spec.get("support"):
            paths.append("data/processed/" + spec["support"])
        for relative in paths:
            shutil.copy2(source_dir / relative, original / Path(relative).name)
        labels, proteins, queries = build_panel(dataset, spec, source_dir)
        labels.to_csv(folder / "prepared_labels.tsv", sep="\t", index=False)
        proteins.to_csv(folder / "prepared_sequences.tsv", sep="\t", index=False)
        comparison = compare_prepared_rows(
            pd.read_csv(source_dir / "data/processed" / spec["binary"]),
            pd.read_csv(folder / "prepared_labels.tsv", sep="\t"),
            pd.read_csv(folder / "prepared_sequences.tsv", sep="\t"),
            spec["activity"],
        )
        comparison.to_csv(folder / "row_comparison.tsv", sep="\t", index=False)
        query_review = reaction_review(dataset, queries)
        query_review.to_csv(folder / "reaction_review.tsv", sep="\t", index=False)
        # Export label-free pair inputs for substrate-based scorers. Reaction models
        # require a separately reviewed mapping; blank reactions are never scored.
        model_input = labels[["query_id", "accession", "substrate_smiles"]].merge(
            proteins, on="accession", validate="many_to_one"
        )
        model_input.to_csv(folder / "substrate_model_input.tsv", sep="\t", index=False)
        source_files = {
            relative: registry["source_files"][relative] for relative in paths
        }
        report = {
            "title": spec["title"],
            "study_doi": spec["doi"],
            "label_rule": spec["label_rule"],
            "source_revision": registry["source_revision"],
            "original_files": source_files,
            "n_enzymes": len(proteins),
            "n_substrates": len(queries),
            "n_pairs": len(labels),
            "published_activity_counts": labels["published_activity_state"]
            .value_counts()
            .to_dict(),
            "conservative_activity_counts": labels["activity_state"]
            .value_counts()
            .to_dict(),
            "label_origin_counts": labels["label_origin"].value_counts().to_dict(),
            "reaction_review_counts": query_review["reaction_review_status"]
            .value_counts()
            .to_dict(),
            "all_original_rows_retained_in_source_order": len(labels) == spec["pairs"],
            "missing_matrix_pairs_not_added": len(proteins) * len(queries)
            - len(labels),
            "approved_reaction_inputs": 0,
            "exact_source_row_comparison_passed": True,
            "limitations": [
                "Published curated labels are not independent revalidation of all raw assays.",
                "Family screens may contain upstream sequence/activity filtering.",
                "Dataset membership does not establish model-training independence.",
                "No model inference, fitted baseline or cofolding has been run.",
            ],
            "output_hashes": {
                name: sha256_file(folder / name)
                for name in [
                    "prepared_labels.tsv",
                    "prepared_sequences.tsv",
                    "reaction_review.tsv",
                    "substrate_model_input.tsv",
                    "row_comparison.tsv",
                ]
            },
        }
        (folder / "validation_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        inventory["datasets"][dataset] = report
    # Keep raw audit material and original parser descriptions available for review.
    audit = output_dir / "original_audit_material"
    audit.mkdir(exist_ok=True)
    for relative in registry["source_files"]:
        if relative.startswith("data/raw/") or relative == "README.md":
            destination = audit / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_dir / relative, destination)
    overview = []
    for dataset, report in inventory["datasets"].items():
        counts = report["conservative_activity_counts"]
        overview.append(
            {
                "dataset": dataset,
                "enzymes": report["n_enzymes"],
                "substrates": report["n_substrates"],
                "source_pairs": report["n_pairs"],
                "active": counts.get("active", 0),
                "inactive": counts.get("inactive", 0),
                "unmeasured": counts.get("unmeasured", 0),
                "exact_row_check": report["exact_source_row_comparison_passed"],
                "source_revision": registry["source_revision"],
            }
        )
    pd.DataFrame(overview).to_csv(output_dir / "overview.tsv", sep="\t", index=False)
    (output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    (output_dir / "README.md").write_text(
        """# Goldman family dataset review\n\nEach family folder contains original source files and the prepared full screen.\n\n- `original/`: byte-identical upstream CSVs and the original parser.\n- `row_comparison.tsv`: side-by-side original/prepared values and sequence hashes, with exact-match checks for every source record.\n- `prepared_labels.tsv`: one row per source record, same order, original binary label, readout, conservative activity state, label origin, source record and local sequence ID.\n- `prepared_sequences.tsv`: original untrimmed sequences and SHA-256 IDs. IDs are local, not UniProt accessions.\n- `substrate_model_input.tsv`: all existing pairs, without activity labels.\n- `reaction_review.tsv`: substrates and explicitly unapproved reaction hypotheses; blank reaction inputs must not be sent to reaction models.\n- `validation_report.json`: dimensions, label changes, missing matrix pairs, hashes and limitations.\n\nStart with `overview.tsv` and `inventory.json`, then compare `prepared_labels.tsv` to each family's original binary CSV using `source_record` (1-based data record, excluding header). No source pair was dropped, added or reordered.\n\nOleA is a p-nitrophenyl ester hydrolysis assay, not native acyl-CoA condensation. The benchmark defaults to the published binary labels. Use the conservative protocol to treat unsupported OleA zero-fills as unmeasured. The custom thresholds and ambiguous labels from earlier structural pilots are retained for historical reproduction. BKACE labels retain the upstream maximum-over-replicates rule.\n\nAll six are full Goldman screens; the phosphatase set differs from the prior EnzymeCAGE-derived subset. The GT chiral variant has 91 acceptors; the paper's 90-acceptor table describes the achiral variant.\n\nReaction-product/site approval and independent raw-label review remain explicit scientific review tasks. This bundle does not claim completed model or end-to-end discovery benchmarks.\n"""
    )
    return inventory


def evaluate_rankings(
    panel_dir: Path, rankings_path: Path, output: Path, *, protocol: str
) -> pd.DataFrame:
    from evaluate_activity_panels import evaluate_substrate_panel

    if protocol not in {"conservative", "published_binary"}:
        raise ValueError("Unknown label protocol")
    labels = pd.read_csv(panel_dir / "prepared_labels.tsv", sep="\t")
    rankings = pd.read_csv(
        rankings_path, sep="\t", dtype={"query_id": str, "accession": str}
    )
    required = {"method", "query_id", "accession", "score"}
    if not required <= set(rankings):
        raise ValueError("Rankings require method, query_id, accession, score")
    expected_pairs = set(zip(labels["query_id"], labels["accession"]))
    for method, group in rankings.groupby("method", dropna=False):
        if set(zip(group["query_id"], group["accession"])) != expected_pairs:
            raise ValueError(
                f"{method}: closed-panel predictions must cover exactly all source pairs"
            )
    if protocol == "published_binary":
        labels["activity_state"] = labels["published_activity_state"]
    result = evaluate_substrate_panel(labels, rankings)
    result["label_protocol"] = protocol
    result["evaluation_mode"] = "closed_panel_reranking_stages_1_2_bypassed"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, sep="\t", index=False)
    metadata = {
        "label_protocol": protocol,
        "evaluation_mode": "closed_panel_reranking",
        "training_overlap_status": "not_established_by_prediction_import",
        "inputs": {
            str(path): sha256_file(path)
            for path in [panel_dir / "prepared_labels.tsv", rankings_path]
        },
        "warning": "Published binary protocol inherits upstream label assumptions; conservative protocol preserves unknowns.",
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--download", action="store_true")
    preparation.add_argument("--source-dir", type=Path)
    preparation.add_argument("--out-dir", type=Path, default=DEFAULT_REVIEW)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--panel-dir", type=Path, required=True)
    evaluation.add_argument("--rankings", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument(
        "--protocol",
        choices=["conservative", "published_binary"],
        default="published_binary",
    )
    args = parser.parse_args(argv)
    if args.command == "prepare":
        registry = load_registry()
        source = (
            args.source_dir
            or ROOT
            / "benchmarks/external/goldman2022_pinned"
            / registry["source_revision"]
        )
        inventory = prepare(registry, source, args.out_dir, download=args.download)
        print(
            json.dumps(
                {
                    key: {
                        name: value[name]
                        for name in [
                            "n_enzymes",
                            "n_substrates",
                            "n_pairs",
                            "conservative_activity_counts",
                        ]
                    }
                    for key, value in inventory["datasets"].items()
                },
                indent=2,
            )
        )
        print(f"Review bundle: {args.out_dir.resolve()}")
    else:
        result = evaluate_rankings(
            args.panel_dir, args.rankings, args.output, protocol=args.protocol
        )
        print(
            result.groupby(["method", "budget"])[
                ["hit_at_budget", "known_positive_recall", "measured_fraction_selected"]
            ]
            .mean()
            .to_string()
        )


if __name__ == "__main__":
    main()
