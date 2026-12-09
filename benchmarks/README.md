# Evaluation protocol and evidence limits

The current implementation retrieves reactions and selects enzyme cohorts. It
does not predict per-ortholog catalytic activity or active-site fit. Existing
datasets have informed development; they are development/regression evaluations,
even when an evaluation partition is held out from a probability calibrator.

## Production retrieval and calibration

Run from the repository root:

```bash
python benchmarks/bench_production_validation.py --n-queries 1000 --seed 20261203
```

This benchmark calls `TransformationSearchEngine.search_similar_reactions` rather
than reconstructing its gates. Candidate restrictions take effect before
broadening, fingerprint preselection, ranking and scaffold merging. DRFP,
chiral ECFP4-diff, RXNFP and production retrieval share a candidate universe of
nonwildcard, Pfam-annotated reactions with RXNFP available. This conditional
universe facilitates a fair comparison but is not an open-world coverage test.
Baseline fingerprints retain their original definitions; no per-method tuning
is performed. Production retrieval uses cached indexed queries, not custom
reaction parsing, and is evaluated through retrieval rather than the live mapper.

Queries are sampled once per direction-, charge- and stereo-invariant stripped
reaction group. Every member of the query's group is excluded from candidates
before retrieval. Sampling does not require another recoverable family member.
The first 30% of shuffled groups provide calibration labels; the remaining 70%
provide evaluation labels. These partitions do not overlap in reaction group.
The reference index remains fixed, and is not a sequence-, template- or
family-held-out index. The split does not make existing data newly independent.

For each method, a fixed ten-bin calibrator estimates Pfam-top1 correctness from
development scores, using a Beta(1,1) prior and smoothed development prevalence
for empty bins. ECE and Brier score use those fitted probabilities on evaluation
queries only. AURC and selective accuracy use raw score ordering, averaging over
possible orderings within exact score ties. Neither output is an activity
probability. Pfam overlap counts any shared domain, so accessory domains can
produce false relevance labels. Shared Swiss-Prot accessions measure annotation
recovery, not a new experimental validation.

Outputs include query IDs, split membership, complete top-20 reaction rankings,
empty results, scores, evaluation probabilities and summary metrics. The JSON
manifest records input, source and output SHA-256 hashes, seed and fitted bin
rates. Hashes identify content; they do not prove a historical database release.
Raw snapshots must be retained separately to reproduce a run.

## Legacy proxy-decoy probe

```bash
python benchmarks/bench_hard_negatives_and_calibration.py
```

The historic output filename `hard_negative_discrimination.tsv` is retained for
compatibility. Its labels mean **shared Pfam versus disjoint-Pfam proxy decoy**.
They do not establish experimental inactivity or shifted bond changes. Candidates
are selected from top-30 DRFP neighbors, so results are conditioned on DRFP
retrieval and queries with both label classes. Its synthetic tier score is not
production ranking. Average precision groups tied scores instead of favoring
the positive-first input order. The historic `calibration_aurc.tsv` now contains
selective retrieval metrics only; raw similarity ECE has been removed.

## Stage-3 family retention

```bash
python benchmarks/bench_stage3_cohort_survival.py
```

The default run is offline and fails if required sequences are absent from the
snapshot. Use `--allow-sequence-fetch` explicitly to populate/update the sequence
cache, then retain that snapshot. The mapping pool is built from local
Rhea-to-Swiss-Prot annotations, bypassing the production HTTP mapper. Thus this
tests production retrieval plus the cohort sampler in an offline Swiss-Prot
pool, not the complete mapping service or TrEMBL outlier suppression. Success
and precision mean target-Pfam overlap. Outputs include actual cohort sizes and
Pfam-match counts, since a budget is a cap, not a guaranteed cohort size.

## Exact activity panels

`evaluate_activity_panels.py` is an evaluator for independently curated data; no
experimental panel is supplied or claimed by this change.

Labels TSV requires `query_id`, `accession`, `activity_state`, `study_id`,
`assay_id`, `evidence_id`, and `reaction_smiles`. Each query identifies one target
reaction under one assay condition. States are `active`, `inactive`, `unmeasured`
and `expression_failed`. Curators must document the activity threshold, units,
detection limit, enzyme construct, substrate concentration, cofactors, host and
assay conditions in the cited evidence or accompanying curation record. Different
conditions need separate query IDs; repeated measurements must be adjudicated
before import. A citation alone is not verification of the full experimental
record. Expression failure is not biochemical inactivity.

Rankings TSV requires `method`, `query_id`, `accession` and finite `score` (higher
is better). Duplicate enzyme slots are rejected; ties use accession order and
must be reported when interpreting small budgets. Every labeled query is
evaluated for every submitted method, including missing shortlists.

```bash
python benchmarks/evaluate_activity_panels.py \
  --labels /path/to/curated_assays.tsv \
  --rankings /path/to/frozen_rankings.tsv \
  --output /path/to/activity_panel_results.tsv
```

At budgets 5, 15 and 50, the evaluator reports known-positive recovery, any-active
hit, candidate-positive coverage, measured fraction of selected candidates,
conditional precision among measured candidates, and unknown/expression-failure
counts. Unmeasured candidates never become negative labels. Conditional
precision must be presented alongside coverage. Queries with no known active
enzyme remain in the output but have undefined positive recall/hit, rather than
being fabricated failures or successes. The CLI's simple macro means are
descriptive; study-level uncertainty and held-out study evaluation remain required.

## Required next validation milestones

1. Curate assay panels before fitting any active-site ranker. Freeze a new test
   collection by study, with explicit thresholds and independent label review.
2. Audit Rhea/UniProt evidence for exact query catalysts, catalytic domains and
   complexes. Treat annotation absence as unknown. Measure mapper losses and
   exact-enzyme survival separately from Pfam retention.
3. Construct reaction-template/scaffold and sequence-relatedness strata. Obtain
   historical releases before claiming temporal de-orphaning; content hashes of
   current files cannot reconstruct a past database.
4. Run SelenzymeRF and applicable pretrained enzyme-reaction models with pinned
   checkpoints. Compare common candidate pools and full systems separately;
   document unavailable structures and model-training overlap.
5. Predeclare primary screening-budget metrics. Use paired study/related-query
   cluster uncertainty, multiple-comparison correction and mapping/runtime
   coverage. Do not treat 10,000 correlated query-candidate pairs as 10,000
   independent assays.
6. Only then test one-family active-site reranking against measured activity.
   Include catalytic geometry, cofactors and multiple poses. Structure confidence
   and binding affinity remain separate from catalytic activity; adopt a reranker
   only if it improves held-out screening yield.

## Goldman family screens: full-source preparation and review

`prepare_goldman_families.py` integrates all six Goldman et al. screens, including
OleA (thiolase superfamily) and DUF849/BKACE. `goldman_family_registry.json` pins
an upstream commit and byte hashes for every downloaded input and parser.

```bash
python benchmarks/prepare_goldman_families.py prepare --download
```

The default review destination is `benchmarks/outputs/goldman2022_review/`.
Each family has byte-identical `original/` files, `prepared_labels.tsv`,
`prepared_sequences.tsv`, label-free `substrate_model_input.tsv`,
`reaction_review.tsv`, and `validation_report.json`. `inventory.json` summarizes
all six. `source_record` links each prepared pair to its original CSV record;
sequence identifiers are local hashes, not claimed UniProt accessions. All source
pairs, their order, original substrate strings and untrimmed sequences are retained.
Original raw audit files are copied under `original_audit_material/`.

OleA measures p-nitrophenyl ester hydrolysis, not native acyl-CoA condensation.
Its upstream parser zero-fills absent matrix entries. The optional conservative
protocol marks zeros without a continuous supporting record as unmeasured,
while retaining the upstream binary value in a separate column. BKACE retains
the upstream maximum-over-replicates binary rule. Other curated binary labels
are preserved with their provenance; this is not independent revalidation of
all raw measurements. GT categorical zero, if present, remains unmeasured.

Substrate specificity measurements do not always establish exact products or
regioselectivity. Reaction hypotheses are kept separate and unapproved. No
reaction-based model may silently receive an invented first SMARTS product.
The existing reaction evaluator is unchanged; `evaluate_substrate_panel` adds
support for assay panels without requiring fabricated reaction products.

After importing frozen model scores in TSV columns `method`, `query_id`,
`accession`, `score`, evaluate each family separately:

```bash
python benchmarks/prepare_goldman_families.py evaluate \
  --panel-dir benchmarks/outputs/goldman2022_review/bkace \
  --rankings /path/to/bkace_scores.tsv \
  --output /path/to/bkace_results.tsv
```

Every method must score exactly the same source pairs. The default protocol
is `published_binary`, which uses the source labels and inherits upstream
assumptions such as OleA zero-filling. Use `--protocol conservative` for a
sensitivity analysis that preserves unsupported entries as unmeasured. The
custom thresholds and ambiguous labels from the earlier structural pilots are
retained to reproduce those results.
Results retain queries without positives, report unknown-label coverage, and
record input hashes and protocol. Training overlap is not assumed absent.
Preparation performs no model inference, fitting, cofolding or fleet submission.

These are **closed-panel Stage-3 evaluations**: experimental enzymes replace
Stages 1–2 and mapping. Production discovery instead retrieves reactions,
maps sequences, optionally scores them with the workspace EnzRanker adapter,
and selects a budgeted cohort subject to reviewed-first tiers and reaction quotas.
The workspace's 3D cofolding scripts remain separate pilots; closed-panel results
do not establish end-to-end retrieval coverage.

## Candidate survival and fixed-pool reranking

Use `audit_candidate_survival.py` with assay labels and frozen rankings. Pass the
published binary labels for a Goldman comparison. Each ranking method can
represent a retrieval channel or an observed pipeline snapshot. Report only
stages for which candidate IDs actually exist. Complete frozen scores are
required for a paired reranking effect. Partial score coverage is reported
separately from screening yield.

```bash
python benchmarks/audit_candidate_survival.py \
  --labels benchmarks/outputs/huang2015_phosphatase_activity_labels.tsv \
  --rankings benchmarks/outputs/huang2015_phosphatase_rankings.tsv \
  --union production_gated chiral_ecfp4_diff raw_drfp \
  --pool-budget 50 --screening-budget 5 \
  --out-dir benchmarks/outputs/huang2015_candidate_survival
```

Supply `--reranker POOL METHOD SCORES.tsv` to compare a frozen model against the
existing ordering of the same pool. With `--closed-panel-scores SCORES.tsv`, add
an enzyme activity prior estimated from the other substrates in the same study.
This control tests how much broad enzyme activity can explain rankings. Related
substrates can occur in its training data, so its results are diagnostic.

For a structural arm, use `--validated-structure POOL METHOD ENSEMBLES.jsonl`
with one `score_validated_ensemble` output per line, augmented with `query_id`
and `accession`. Set the window and weight in advance. The experimental fusion
combines the baseline and structure ranks of validated candidates within the
window. Candidates without validated evidence keep their baseline positions.
The paired report includes how many eligible structural scores informed each
ranking. A frozen Horizyn ranking can serve as the baseline pool.

### Huang Hit@5 by candidate depth

Run `python benchmarks/bench_huang_hit5_depth.py` in an environment with
Horizyn's dependencies. The benchmark uses the local development checkpoint
and existing ProtT5 cache on CPU. It evaluates candidate depths of 20, 50, 100,
and 200 with five final screening slots. The summary reports actual candidate
counts, whether each pool had any known active, and Hit@5 before and after
cache-only reranking. Candidates without cached scores keep their retrieval
positions. The fully scored closed panel is reported separately. Outputs and
input hashes are saved under `benchmarks/outputs/huang2015_horizyn_hit5_depth/`.
