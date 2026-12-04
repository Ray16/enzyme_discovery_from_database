# enzyme_discovery

[![CI](https://github.com/Ray16/enzyme_discovery_from_database/actions/workflows/ci.yml/badge.svg)](https://github.com/Ray16/enzyme_discovery_from_database/actions/workflows/ci.yml)
[![Python 3.11 / 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Find related biochemical reactions and assemble candidate enzyme cohorts for a target transformation.**

`enzyme_discovery` searches ModelSEED using functional-group changes, cofactor
coupling and substrate/product similarity. It then maps retrieved reactions to
UniProt and selects a sequence-diverse cohort, prioritizing reviewed enzymes.
Use it to generate traceable candidates for screening, including for non-native
transformations.

**Scope:** the pipeline recommends reactions and enzyme cohorts. It does not yet
predict which ortholog has the best active-site fit or demonstrate activity on a
new substrate.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [Documentation](#documentation)

## Installation

CI runs on Python 3.11 and 3.12; package metadata requires Python 3.10 or newer.

```bash
git clone https://github.com/Ray16/enzyme_discovery_from_database.git
cd enzyme_discovery_from_database
python -m pip install -e ".[dev]"
```

Reaction classification works without a database. Reaction retrieval requires a
locally built ModelSEED index. Enzyme mapping uses cached Rhea/UniProt requests
and needs network access when those requests are not already cached. Large
indexes and external benchmark datasets are not included in the repository.

## Quickstart

### 1. Classify a reaction

```bash
enzdisc classify-rxn "CCO>>CC=O.[HH]"
```

Or use Python:

```python
from enzyme_discovery import classify_reaction

result = classify_reaction("CCO>>CC=O.[HH]")
print(result["signature"], result["energy_coupling"])
```

### 2. Build the reaction index

Point the corpus builder at a ModelSEED Biochemistry directory containing
`compound_*.tsv` and `reaction_*.tsv`, then run classification and indexing:

```bash
enzdisc build-corpus --modelseed-dir /path/to/ModelSEEDDatabase/Biochemistry
enzdisc classify --workers 8
enzdisc build-index --workers 8
```

These commands write to `data/`. Keep the corpus and generated index together.
RXNFP is an optional retrieval baseline; supply its precomputed features through
`enzdisc build-index --rxnfp-parquet` or `--rxnfp-npy` if needed.

### 3. Retrieve related reactions

This example searches for reactions related to an amine-transfer target:

```python
from enzyme_discovery import discover_enzymes

result = discover_enzymes(
    substrates=["CC(=O)CCc1ccccc1", "C[C@H](N)C(=O)O"],
    products=["C[C@H](N)CCc1ccccc1", "CC(=O)C(=O)O"],
    top_k=10,
    out_dir="results/amine_transfer",
)

for hit in result["retrieval"]["hits"][:5]:
    print(hit["rxn_id"], hit["score"], hit["name"])
```

The default metric is `substrate`. Inputs can also be a reaction SMILES,
ModelSEED reaction ID, or EC number/prefix.

### 4. Map reactions to enzymes

Add `map_enzymes=True` to the Python call, or run:

```bash
enzdisc discover \
  --smiles "CC(=O)CCc1ccccc1.C[C@H](N)C(=O)O>>C[C@H](N)CCc1ccccc1.CC(=O)C(=O)O" \
  --map-enzymes \
  --top-k 10 \
  --budget 15 \
  --outdir results/amine_transfer
```

The output directory contains the discovery summary and retrieved-reaction
TSV. When enzymes are found, `enzymes/` includes mapped enzymes, the selected
cohort TSV/FASTA, and a mapping summary. The budget caps the cohort size; it does
not guarantee that many candidates. Treat readiness flags as annotation-based
prompts for review, not proof of expression or assay compatibility.

To browse the local reaction index:

```bash
enzdisc serve --host 127.0.0.1 --port 8765
```

Use `enzdisc discover --help` for retrieval, coupling and cohort options.

## How it works

| Step | Operation | Result |
|---|---|---|
| Represent the target | Classify functional-group changes and cofactor coupling | A transformation class and coupling label |
| Retrieve reactions | Prioritize matching classes, then rank by substrate/product similarity; optionally broaden retrieval | Ranked ModelSEED reactions with scores and provenance |
| Map enzymes | Resolve reaction cross-references through Rhea, MetaCyc, KEGG and EC to UniProt | Candidate sequences and biological annotations |
| Select a cohort | Remove duplicate sequences, allocate reaction quotas, prioritize reviewed entries and sample sequence diversity | A screening cohort with readiness flags |

Reaction ranking uses ordered tiers and similarity tie-breakers rather than a
weighted composite score. Optional charge, size and coupling filters constrain
retrieval. These descriptors are chemical heuristics; the pipeline does not
calculate reaction free energies, pocket accommodation or catalytic barriers.

Mapping and cohort selection preserve useful alternatives, but annotation gaps,
cofactor differences and strict retrieval gates can still hide relevant enzymes.
A high similarity score is not a probability of catalytic activity.

## Evaluation

The current production-engine development benchmark uses a shared candidate
universe for all methods and excludes direction-, charge- and stereo-equivalent
query reactions before retrieval. It samples 1,000 reaction groups: **300 for
probability calibration and 700 for evaluation**.

| Method | Pfam P@1 ↑ | Pfam MRR@20 ↑ | Shared Swiss-Prot Hit@20 ↑ | AURC ↓ |
|---|---:|---:|---:|---:|
| Raw DRFP | 0.6329 | 0.6931 | **0.6071** | 0.2151 |
| Chiral ECFP4-diff | 0.6200 | 0.6872 | 0.5857 | 0.2448 |
| RXNFP | 0.6043 | 0.6701 | 0.5443 | 0.2056 |
| Gated substrate retrieval | **0.6714** | **0.7365** | 0.6000 | **0.1663** |

Gated retrieval improves family recovery and selective accuracy in this
evaluation. Raw DRFP has slightly higher shared-accession Hit@20. After fitting
separate calibrators, RXNFP has the lowest ECE; gated retrieval has the lowest
Brier score. Full calibration metrics, paired intervals, query rankings and input
hashes are available in the [result files](benchmarks/outputs/).

**What this establishes:** Pfam matches measure family-level relevance; shared
Swiss-Prot accessions measure annotation recovery. These are not measurements of
activity on a non-native substrate. The calibration partition is separate, but
the evaluation uses existing development data and is not a sequence-, family-
or reaction-template holdout.

A separate Swiss-Prot-only cohort test retains a target Pfam in **23/24 cases at
budget 5** and **24/24 at budgets 15 and 50**. It tests family retention rather
than exact catalyst activity or TrEMBL selection.

See the [evaluation protocol](benchmarks/README.md) for reproduction commands,
label definitions, calibration and remaining validation work. Earlier ModelSEED,
TECRDB, CARE, Orphan-335 and literature-case results are collected in
[benchmark results and examples](benchmarks/historical_results.md). Their
protocols differ from the production evaluation above.

## Documentation

- [Evaluation protocol and activity-panel format](benchmarks/README.md)
- [Earlier benchmark tables, figures and literature examples](benchmarks/historical_results.md)
- [Reaction encoding examples](docs/encoding_examples.html)
- [Pipeline overview and candidate walkthrough](docs/pipeline_and_enzymes_summary.html)

Active-site reranking remains future work. The next validation priority is
independently curated enzyme–substrate activity panels with measured negatives,
followed by stronger generalization splits and protein-level baselines.

## Development

```bash
python -m pytest tests/ -v
```

Tests cover reaction chemistry, retrieval, mapping, cohort selection and benchmark
calculations. Index-dependent tests require local data and may be skipped on a
fresh checkout. Source checks for target-specific identifiers are useful guards,
but do not establish that benchmark datasets are free of biological leakage.

## License

[MIT](LICENSE).
