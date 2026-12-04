# EC benchmark modeling audit

**Status: exploratory, not ready for final comparative claims.** Checked 2026-12-04.
The score snapshots here preserve the inputs to the audited figures. They have not
been recomputed using the stricter atom selection implemented during this audit.
The regenerated figures explicitly carry the unresolved audit status.

Run the artifact audit with `python benchmarks/audit_ec_modeling.py` in an environment
with RDKit, pandas, PyYAML and NumPy. It requires the ignored prediction directories.
Run `python benchmarks/plot_ec_cases.py` to reproduce the six PNGs and descriptive
summary from the small checked-in snapshots; this requires no predictions or GPU.

## Verified against saved artifacts

- All 460 quantitative complexes have exactly samples 0–4: 2,300 coordinate files.
- All have five matching confidence files and PAE files.
- Every YAML protein matches the first/query sequence in its supplied MSA.
- All saved candidate identities, activity labels and Horizyn scores match their panels.
  This verifies copying/alignment, not the scientific validity of the baseline inputs.
- Mean `pair_chains_iptm[0][1]` reproduces the saved score for all 460 complexes.
- For model 0 of every complex, the PAE dimensions match protein CA count plus
  nonprotein heavy-atom count. This is a dimensional check, not full token-order validation.
- Cofactor declarations match the intended setup: FAD, UPG, Mg, none, and 3 Mg
  respectively for EC1, EC2, EC3a, EC3b and EC4. Presence does not validate chemistry.
- All 60 EC4 entries are Plants / class 1 in MARTS-DB; positive and explicit-negative
  labels match MARTS records. All trimmed sequences are suffixes of their full sequences.
  Twenty-four pairs were untrimmed; 36 lost 13–63 residues. This does not establish
  experimentally measured transit-peptide cleavage positions. Ten pairs have more than
  one DDxx[DE] match, so motif presence alone does not identify a catalytic Asp.

The qualitative EC6 demo additionally has 15 six-chain inputs with matching MSA
queries and five samples per input (75 models), recorded in `ec6_artifact_audit.tsv`.

Machine-readable evidence: `modeling_audit.tsv`, `reaction_audit.tsv`,
`ec4_panel_audit.tsv`. The latter records an additional local MARTS/YAML cross-check.

## Confirmed errors and unresolved modeling assumptions

| Case | Finding | Consequence / required correction |
| --- | --- | --- |
| EC1 | NAC selector uses any Lys NZ and any substrate C, not an assigned catalytic Lys and reaction-center aromatic C. Chlorination products are the first SMARTS product, without experimental regioselectivity validation. | Distance is a proximity heuristic, not validated catalytic geometry. Map catalytic sites and measured reaction centers before interpreting NAC. |
| EC2 | GT_Q088 reaction leaves the thiol unchanged while removing glucose from UDP-glucose: 21 reactant C versus 15 product C. | Cached Horizyn input is invalid. Sulfur support and rejection of stale cached panels are fixed in the generator; saved baseline scores remain invalid pending recomputation. |
| EC2 | The structural O/N/S selector includes non-nucleophilic heteroatoms. UPG identity and its glucose C1'–O3B bond are verified from the CCD, but charge and donor state are not pH-calibrated. | Adding sulfur alone did not validate the reaction-center geometry or donor microstate. |
| EC3a | Corrected YAMLs contain charged phosphate substrates and Mg, but the HAD motif is not guaranteed to resolve to one nucleophile. | Resolve catalytic annotations and rescore using strict selection; do not fall back to arbitrary Asp. |
| EC3b | Ser/Cys motifs, nearby-His constraints and carbonyl identity can be ambiguous; old code silently relaxed failed site constraints. Assay metadata says pH 8.0 while input preparation assumes 7.5. | Validate catalytic residues/ester reaction centers; define assay-consistent microstates and rescore. |
| EC4 | FPP reaction: 15 C → 14 C. GGPP reaction: 20 C → 15 C. Products were hand-written rather than validated assay products. | Current Horizyn comparison is invalid for these reactions. Resolve substrate-specificity versus product-specificity task and use chemically valid, evidence-backed products before recomputing. |
| EC4 | Asp→P is not a validation of three-metal coordination, PP leaving-group geometry or hydrocarbon cavity selectivity. | Check metal–oxygen coordination and pocket fit; do not call the distance a universal catalytic criterion. |
| EC6 demo | Uses unactivated acid + amine + ATP with an any-phosphorus selector; candidate enzyme families may activate acid through different intermediates. No measured labels. | Qualitative hypotheses only. Resolve ATP→ADP versus ATP→AMP mechanism and reactive intermediate before a catalytic/NAC claim. |

The protonation utility is a set of SMARTS charge rules, not a pKa/microstate model.
The old utility silently returned the original SMILES on parsing/sanitization failure;
this audit changed it to raise an error. It still does not transform CCD cofactors. Thus “all complexes modeled correctly at physiological pH 7.5” is not
established. Adding a cofactor or metal also does not establish its correct state,
occupancy or coordination. Ligand stereochemistry and oligomeric requirements need
case-by-case validation against assay/reference structures.

## Safe corrections implemented in this audit

`nac_spec.py` now fails a requested but unresolved residue/motif/triad selector
instead of substituting unrelated atoms. Angle scoring no longer substitutes an
unbonded remote atom when the required bond is missing. New regression tests cover
missing motifs, missing annotations, and missing angle bonds. Existing score
snapshots are explicitly pre-correction audit evidence, not newly validated scores.

The custom pocket PAE transform is now labeled a **PAE proxy**, not published
ipSAE or IPSAE2. It averages `1/(1+(PAE/2 Å)^2)` over a coordinate-defined pocket.
The arithmetic confidence composite is not a thermodynamic binding measurement,
and its disorder invariance has not been established.

`pair_chains_iptm[0][1]` scores chain 0 while aligning chain 1; the earlier
protein-alignment explanation was reversed. Neither direction should be selected
post hoc because it improves AUROC. Predefine and report both directions in the
next evaluation. Source: [Boltz contributor clarification](https://github.com/jwohlwend/boltz/issues/635).
UPG identity/charge and atom topology: [RCSB CCD](https://www.rcsb.org/ligand/UPG),
[component CIF](https://files.rcsb.org/ligands/download/UPG.cif).

## Evaluation limitations

The EC1–3 query selection explicitly used activity counts inside Horizyn top-20
pools. These are conditional, label-selected pilot panels, not an unbiased
end-to-end discovery benchmark. The EC4 replacement is a different candidate
population and sequence preparation, so its improvement cannot isolate a causal
transit-peptide effect. Five panels span four EC classes (EC3 appears twice);
EC5 is absent and EC6 has no quantitative ground truth.

No single structural score or fusion has been prospectively validated across
classes. Selecting each panel's winning score after observing labels is not a
unified zero-shot method. Check training overlap with the Horizyn development
checkpoint, use held-out reaction/family splits, predefine query selection and
fusion, and quantify uncertainty before generality or superiority claims.

Five samples are verified in the saved runs. The current `boltz2-fast` skill's
house standard is 50 samples with MSA and exact mode. No new predictions were
launched in this audit. Any future rerun should follow the authorized workload,
record software/checkpoint/seed/sampling settings and use fleet reservations.

## Figure conventions and cleanup

Six unversioned 300-DPI PNGs are generated in `figures/`; EC6 is explicitly
qualitative. Solid fills, no hatching, no dashed/dotted reference lines.
The cross-EC summary and per-reaction table are descriptive, marked unresolved.
Top-five ties use expected random-order precision/hit probability. Pareto uses
confidence composite and negative distance, no confidence gate for quantitative
panels, average percentile ranks for ties. This fixes order-dependent tie handling
and can slightly change numbers relative to the old script.

Removed obsolete `fig_v2_*`, old case1/case2 PNG aliases, and superseded plotting
scripts. Raw predictions remain outside the published report inputs as provenance;
they were not erased or relabeled as validated results. Other unrelated benchmark
outputs and ongoing workspace edits were left untouched.

## Generic physical validator

The generic implementation is `src/enzyme_discovery/structure/physical_validation.py`,
with its contract format and limitations documented in `docs/physical_validation.md`.
It uses named molecular graphs, mapped reaction centers and evidence-bound residue
assignments rather than EC-specific atom-selection fallbacks. The validated ensemble
path excludes unresolved/failed samples; the ranking entry points reject unverified
candidates. Legacy NAC scores remain explicitly exploratory.

`validate_cofold_physics.py` checks every saved diffusion sample, including the EC6
demo, using compatible RDKit 2026.03.5. The report records the validator source hash.
No reviewed contracts existed in the saved runs, so zero samples are certified for
validated ranking. This is a lack of required scientific evidence, not a claim
that every coordinate model is wrong. Per-sample hard failures and missing evidence
are listed separately in the machine-readable reports. Stereo/geometry screens
require inspection and reference-structure comparison before biological conclusions.

The loaded Boltz CCD graphs for FAD, UPG and ATP have formal charge zero. This is
verified from the actual local cache, not inferred solely from CCD documentation.
They bypass the SMILES charge-preparation routine. Their biologically intended
microstates therefore need review before refolding or catalytic interpretation.
EC1 reaction inputs also omit oxygen balance (O2 on the left, one water on the right);
these are schematic reactions, not complete stoichiometric reactions under the
validator's full-reaction contract. Define a consistent cofactor-normalization
policy for the baseline instead of automatically inventing missing chemistry.
