# `enzyme_discovery`

[![CI](https://github.com/Ray16/enzyme_discovery_from_database/actions/workflows/ci.yml/badge.svg)](https://github.com/Ray16/enzyme_discovery_from_database/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Mechanistically, thermodynamically, and sterically gated biochemical reaction retrieval and enzyme discovery from any target reaction SMILES across all six EC classes.**

`enzyme_discovery` is a self-contained Python package and CLI (`enzdisc`) designed to retrieve mechanistically homologous reactions and reviewed-first candidate enzyme cohorts from biochemical reaction databases (ModelSEED, Rhea, UniProt) for arbitrary target reactions—native or non-native—without target-specific rules or hardcoding.

---

## Architecture

1. **Stage 0 — Authoritative Corpus Builder (`enzyme_discovery.corpus`)**
   Assembles canonical, proton-stripped reaction SMILES directly from raw ModelSEED Biochemistry TSVs (`33,664` reactions) with SHA-256 provenance manifests.
2. **Stage 1 — Functional-Group Transformation & Thermodynamic Coupling Gate (`enzyme_discovery.chemistry`)**
   - 85 mutually exclusive biochemistry SMARTS + 40 inorganic tokens (`InChIKey-14` matching) + bundled self-contained cofactor table (`109` entries in `cofactors_default.json`).
   - Exact conjugate cofactor-pair stripping (`ATP>AMP+PPi`, `ATP>ADP+Pi`, `NADH`, `NADPH`, `SAM>SAH`, `PAPS>PAP`, `THF`, quinones, etc.).
   - Explicit thermodynamic `energy_coupling` classification (`atp_adp_pi`, `atp_amp_ppi`, `atp_phospho`, `ntp_other`, `thioester`, `redox`, `group_donor`, `hydrolysis_uncoupled`, `uncoupled`).
   - Deterministic zero-delta subtyping (`stereo_only`, `isomerisation`, `group_transfer`, `cofactor_group_transfer`) and `balanced_methyl` wildcard support (`29,777` classified ModelSEED reactions across `3,126` transformation types; EC3 homogeneity = `0.8936`, EC3 purity = `0.8654`).
3. **Stage 2a/2b — Standardized Fingerprints & Weight-Free Pure Substrate Ranking (`enzyme_discovery.retrieval`)**
   - Protonation-invariant species standardization (`Uncharger` + imidic-acid tautomer fix) applied identically before all Stage-2 DRFP, chiral ECFP4-diff, and Morgan substrate fingerprints.
   - Strictly lexicographic, **zero-composite-weight** ranking (`ranking.py`): exact Stage-1 FG + coupling tier (`same_type`) > `token_overlap` > `corpus_fallback`, ranked purely by whole-substrate/product bipartite Morgan Tanimoto (`sp_rms_tanimoto`, or bottleneck `min_pair_tanimoto`), with pH-7 charge compatibility (`match_charge`), asymmetric `size_expansion`, self-condensation gating, and 2D scaffold deduplication.
   - Automatic `H2O`-absorbed dehydration-to-ligase class bridging when querying bare condensations (`A + B >> C + H2O`) with an energy-coupling filter.
4. **Stage 3 — Audited Enzyme Mapping & Rank-Weighted Reviewed-First Cohort Sampling (`enzyme_discovery.mapping`)**
   - SHA-256-verified cached Rhea / MetaCyc / KEGG / EC → UniProtKB mapping.
   - Harmonic rank-weighted (`1 / rank`) per-reaction quotas, Swiss-Prot-first (`reviewed:true`) tiering, and 3-mer L2 farthest-point diversity sampling (`TrEMBL`).
5. **Local Loopback Web Demo (`enzyme_discovery.web`)**
   - Hardened `127.0.0.1`-only HTTP API and interactive UI with strict CSP, read-only SQLite URI mode, method allow-listing, and per-IP rate limiting.

---

## Installation

```bash
git clone https://github.com/Ray16/enzyme_discovery_from_database.git
cd enzyme_discovery_from_database
pip install -e ".[dev]"
```

## Quickstart

### 1. Zero-setup reaction classification (no external database required)

```python
from enzyme_discovery import classify_reaction

res = classify_reaction("CCO>>CC=O.[HH]")
print(res["signature"], res["energy_coupling"])
# +aldehyde, +sp:H2, -alcohol  uncoupled
```

```bash
enzdisc classify-rxn "CCO>>CC=O.[HH]"
```

### 2. Build the ModelSEED index (one-time)

```bash
enzdisc build-corpus --modelseed-dir /path/to/ModelSEEDDatabase/Biochemistry
enzdisc classify --workers 8
enzdisc build-index --workers 8
```

### 3. Discover enzymes for any target reaction, substrate/product pair, or EC

```python
from enzyme_discovery import discover_enzymes

out = discover_enzymes(
    substrates=["CC(=O)CCc1ccccc1", "C[C@H](N)C(=O)O"],
    products=["C[C@H](N)CCc1ccccc1", "CC(=O)C(=O)O"],
    metric="substrate",
    max_size_expansion=1.8,
    top_k=10,
)
for hit in out["retrieval"]["hits"][:5]:
    print(hit["rxn_id"], hit["ec"], hit["score"], hit["name"])
```

```bash
# CLI one-command discovery (with optional --map-enzymes for Stage-3 UniProt cohorts)
enzdisc discover \
  --smiles "CCCc1ccc(O)c(O)c1>>..." \
  --metric substrate \
  --max-size-expansion 1.8 \
  --top-k 15 \
  --outdir results/my_target

# Launch local loopback web UI
enzdisc serve --host 127.0.0.1 --port 8765
```

---

## Benchmarks vs. SOTA Methods (Unified Weight-Free Ranker, Zero Leakage)

All benchmarks below evaluate the **exact same frozen, weight-free ranking implementation** (`enzyme_discovery.retrieval.ranking.rank_gated_candidates`, `metric="substrate"` — zero composite weighted scores, zero per-benchmark tuning), with canonical + stripped SMILES deduplication, bootstrap 95% CIs, and paired McNemar / Wilcoxon significance tests (`benchmarks/outputs/significance_tests.tsv`).

### 1. Tier-2 EC-Free Validation: Direct Protein-Family (Pfam) & Swiss-Prot Enzyme Retrieval

Because EC numbers are absent for non-native reactions and missing for >50% of ModelSEED reactions, our primary evaluation uses **zero EC numbers** in either retrieval or evaluation. Ground truth is built directly from `ModelSEED → Rhea → UniProt Swiss-Prot → Pfam` (`236,489` reviewed Swiss-Prot entries mapped to `6,922` exact ModelSEED reactions, including `3,291` reactions with **no EC annotation in ModelSEED**), plus a 12-reaction **wet-lab non-native biocatalysis panel** (`benchmarks/bench_ec_free_pfam.py`, `benchmarks/bench_nonnative_wetlab.py`).

![EC-Free Protein Retrieval](figures/fig1_ec_free_pfam_retrieval.png)

| EC-Free Benchmark | Method | Pfam P@1 (±95% CI) | Pfam MRR | Swiss-Prot Hit@5 | Top-1 Sub. Tan. | Top-1 pH-7 Charge |
|---|---|---:|---:|---:|---:|---:|
| **Rhea → Swiss-Prot Pfam** *(n=800, zero dup SMILES)* | Raw DRFP | 0.6575 (±0.033) | 0.7262 | 0.5775 | 0.6755 | 71.4% |
| | Raw Chiral ECFP4-diff | 0.6925 (±0.032) | 0.7593 | 0.5825 | 0.6579 | 69.3% |
| | RXNFP (Transformer, *n=787*) | 0.6455 (±0.032) | 0.7234 | 0.5362 | 0.6501 | 74.5% |
| | + Stage-1 FG + Coupling + Stripped DRFP | 0.7025 (±0.030) | 0.7641 | 0.5750 | 0.6727 | 70.3% |
| | **Gated Substrate (Ours, zero weights)** | **0.7425 (±0.030)** | **0.7967** | **0.6200** | **0.7741** | **79.6%** |
| **EC-Unannotated Only** *(n=300, no EC in ModelSEED)* | Raw DRFP | 0.7033 (±0.054) | 0.7545 | 0.6700 | 0.7108 | 82.7% |
| | Raw Chiral ECFP4-diff | 0.6867 (±0.051) | 0.7516 | 0.6433 | 0.6787 | 75.3% |
| | RXNFP (Transformer, *n=294*) | 0.7211 (±0.053) | 0.7764 | 0.6735 | 0.6991 | 79.9% |
| | **Gated Substrate (Ours, zero weights)** | **0.7600 (±0.050)** | **0.8182** | **0.7300** | **0.8146** | **86.3%** |

Paired significance on Rhea → Pfam (*n=800* / *787*): `enzyme_discovery` outperforms Raw DRFP (Pfam P@1 McNemar $p=1.5\times10^{-6}$, Sub. Tan. Wilcoxon $p=4.5\times10^{-44}$), Chiral ECFP4-diff ($p=2.5\times10^{-3}$, $p=5.0\times10^{-62}$), and RXNFP ($p=5.0\times10^{-8}$, $p=2.6\times10^{-72}$).

On the **12 published wet-lab non-native biocatalysis reactions** (zero per-case flags, fair mappable pool for Global Raw DRFP), `enzyme_discovery` achieves **12/12 Hit@20** (vs. 11/12 Global Raw DRFP) and raises mean top-1 substrate Tanimoto from **0.5749 → 0.6960**.

![Wet-Lab Non-Native Pfam Rank](figures/fig2_wetlab_nonnative_pfam.png)

### 2. Tier-1 Standardized SOTA Comparison: Official CARE Task 2 (Reaction → EC)

Evaluated strictly on the official CARE Task 2 splits (Yang et al., NeurIPS 2024; `jsunn-y/CARE`) using **only** each split's `*_reaction_train.csv` (zero external data, canonical + stripped SMILES leakage removal, SMILES-only with zero neural training or text descriptions):

![CARE Task 2 Benchmark](figures/fig3_care_task2_sota.png)

| Split | Method | Level 4 (`X.X.X.X`) | Level 4 Top-5 | Level 3 (`X.X.X.-`) | Level 2 (`X.X.-.-`) | Level 1 (`X.-.-.-`) |
|---|---|---:|---:|---:|---:|---:|
| **Easy** *(n=393, seen 4-digit EC)* | Random | 0.0000 | 0.0025 | 0.0102 | 0.0458 | 0.2290 |
| | ChatGPT | 0.0483 | 0.0483 | 0.2265 | 0.4351 | 0.7099 |
| | CLIPZyme (3D protein + 2D rxn) | 0.1221 | 0.3588 | 0.3995 | 0.6183 | 0.7990 |
| | CREEP (ProtT5 + RXNFP) | 0.3944 | 0.7786 | 0.6641 | 0.7990 | 0.9288 |
| | DRFP Similarity (CARE baseline) | 0.5929 | 0.8193 | 0.7710 | 0.8524 | 0.9059 |
| | CREEP + Text *(uses text descriptions)* | 0.6031 | **0.9211** | **0.8931** | **0.9389** | **0.9669** |
| | **`enzyme_discovery` (Ours, SMILES-only)** | **0.6260** | 0.8168 | 0.8066 | 0.8855 | 0.9389 |
| **Medium** *(n=393, unseen EC4)* | CLIPZyme | 0.0204 | 0.0916 | 0.2595 | 0.4656 | 0.6896 |
| | DRFP Similarity | 0.0000 | 0.0000 | 0.4020 | 0.5573 | 0.7328 |
| | CREEP (no text) | 0.0407 | 0.2137 | 0.4427 | 0.6310 | 0.8651 |
| | CREEP + Text | **0.0738** | **0.2901** | **0.5954** | **0.7557** | **0.9211** |
| | **`enzyme_discovery` (Ours, SMILES-only)** | 0.0000 | 0.0000 | 0.4962 | 0.7048 | 0.8575 |
| **Hard** *(n=460, unseen EC3)* | DRFP Similarity | 0.0000 | 0.0000 | 0.0000 | 0.1348 | 0.4196 |
| | CLIPZyme | 0.0109 | 0.0261 | 0.0413 | 0.1348 | 0.4674 |
| | CREEP (no text) | 0.0130 | 0.0565 | 0.0478 | 0.1870 | **0.5761** |
| | CREEP + Text | 0.0130 | 0.0696 | 0.0978 | 0.2217 | 0.5717 |
| | **`enzyme_discovery` (Ours, SMILES-only)** | 0.0000 | 0.0000 | 0.0000 | **0.2370** | **0.5761** |

> *Note*: In CARE Medium (unseen EC4) and Hard (unseen EC3), exact database-retrieval methods (`DRFP Similarity`, `enzyme_discovery`) cannot predict a held-out EC4/EC3 label directly (0.0000 by construction) and are evaluated on their ability to generalize to the closest catalytic sub-subclass/subclass (`EC3`, `EC2`, `EC1`).

### 3. ModelSEED Multi-EC Ablation & TECRDB (Zero Duplicate-SMILES Leakage)

All benchmarks in `benchmarks/bench_ablation.py` exclude not only the query `rxn_id` but also **any distinct ModelSEED reaction sharing an identical canonical or cofactor-stripped reaction SMILES** with the query.

![ModelSEED Ablation and TECRDB](figures/fig4_modelseed_tecrdb_ablation.png)

![EC 1-6 Generalizability](figures/fig5_ec1_to_ec6_generalizability.png)

| Benchmark | Method | EC4 P@1 (±95% CI) | EC4 MRR | Coupling Acc@1 | Top-1 Sub. Tan. | Top-1 pH-7 Charge |
|---|---|---:|---:|---:|---:|---:|
| **ModelSEED LORO** *(n=720, EC 1–6)* | Raw DRFP | 0.4250 (±0.035) | 0.5383 | 0.8444 | 0.7295 | 72.8% |
| | Raw Chiral ECFP4-diff | 0.5014 (±0.036) | 0.6087 | 0.9431 | 0.7658 | 79.6% |
| | RXNFP (Transformer, *n=709*) | 0.5275 (±0.036) | 0.6027 | 0.9210 | 0.7610 | 81.0% |
| | + Stage-1 FG + Coupling + Stripped DRFP | 0.4903 (±0.039) | 0.5881 | **0.9694** | 0.7450 | 79.9% |
| | **Gated Substrate (Ours, zero weights)** | **0.5819 (±0.038)** | **0.6658** | 0.9681 | **0.8525** | **86.5%** |
| **TECRDB Curated** *(n=202)* | Raw DRFP | 0.2475 (±0.062) | 0.3657 | 0.8020 | 0.6925 | 67.3% |
| | Raw Chiral ECFP4-diff | 0.2822 (±0.066) | 0.4232 | **0.9406** | 0.7267 | 73.8% |
| | RXNFP (Transformer) | 0.2822 (±0.060) | 0.4069 | **0.9406** | 0.7432 | 82.7% |
| | **Gated Substrate (Ours, zero weights)** | **0.4752 (±0.071)** | **0.5671** | **0.9406** | **0.8421** | **88.1%** |

Paired significance: on ModelSEED LORO, `Gated Substrate` beats Raw DRFP ($p=2.5\times10^{-13}$), Chiral ECFP4-diff ($p=2.1\times10^{-5}$), and RXNFP ($p=3.9\times10^{-3}$ on EC4 P@1; $p=2.2\times10^{-5}$ on MRR; $p=1.2\times10^{-38}$ on Sub. Tan.). On TECRDB, $p \le 2.6\times10^{-6}$ against all three baselines on EC4 P@1 and $p \le 2.0\times10^{-12}$ on Sub. Tan.

### 4. Live Head-to-Head vs. Selenzyme on 8 Non-Native Multi-Family Targets (EC 1–6)

Tested on 8 novel, non-native reactions absent from ModelSEED (`benchmarks/bench_selenzyme.py`) using **identical explicit cofactor SMILES** (including explicit ATP→ADP+Pi for amide ligation) and **zero per-case flags** for `enzyme_discovery`:

![Selenzyme Rank Comparison](figures/fig6_selenzyme_rank.png)

| Target Reaction | Expected EC | `enzyme_discovery` Best Rank (Hits/10) | Selenzyme Best Rank (Hits/10) |
|---|---|---:|---:|
| 4-Phenylbutan-2-one reduction (NADH) | `1.1.1.*` | **#1** (4/10) | **#1** (10/10) |
| 4-Phenylbutan-2-one ω-transamination | `2.6.1.*` | **#3** (4/10) | #4 (6/10) |
| 4-Propylcatechol O-methylation (SAM) | `2.1.1.*` | **#1** (9/10) | **#1** (10/10) |
| Butyl 4-phenylbutanoate hydrolysis | `3.1.1.*` | #7 (2/10) | **#5** (5/10) |
| 2-Oxohexanoate decarboxylation | `4.1.1.*` | #5 (6/10) | **#1** (10/10) |
| L-Norleucine racemization | `5.1.1.*` | **#2** (8/10) | **Miss (0/10)** |
| Heptanoate + CoA + ATP ligation | `6.2.1.*` | **#1** (4/10) | **#1** (10/10) |
| Glutarate + cadaverine + ATP amide ligation | `6.3.*` | **#1** (4/10) | **Miss (0/10)** |

### 5. Temporal Orphan-Reaction De-Orphaning: EnzymeCAGE `Orphan-335` (2023 → 2025, Zero EC)

Evaluated on EnzymeCAGE's official `Orphan-335` dataset (`335` real orphan reactions newly annotated in Rhea between `2023-07-12` and `2025-02-05`) using **strictly** the historical `RHEA 2023-07-12` database (`10,783` unique reference reactions; zero future leakage, zero EC numbers used; `benchmarks/bench_orphan335_enzymecage.py`):

![EnzymeCAGE Orphan-335 Benchmark](figures/fig8_orphan335_enzymecage.png)

| Method | UniProt Hit@1 (±95% CI) | UniProt Hit@5 | UniProt MRR | Pfam Hit@1 | Pfam Hit@5 | Top-1 Sub. Tan. | Top-1 pH-7 Charge |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw DRFP | 0.2955 (±0.050) | 0.5284 | 0.3965 | 0.5120 | 0.7139 | 0.5436 | 65.1% |
| Raw Chiral ECFP4-diff | 0.2985 (±0.052) | 0.4896 | 0.3864 | 0.4910 | 0.6747 | 0.5492 | 67.2% |
| EnzymeCAGE `getRSim` *(Stage-1 retrieval pre-filter)* | **0.3701 (±0.052)** | **0.5881** | **0.4662** | 0.5392 | **0.7982** | **0.6802** | 74.6% |
| **`enzyme_discovery` (Gated Substrate, zero weights)** | 0.3164 (±0.050) | 0.5493 | 0.4178 | **0.5452** | 0.7560 | 0.6597 | **75.5%** |

> *Mechanism-precision vs. promiscuity trade-off*: On `Orphan-335`, our hard exact-FG tier achieves the highest `Pfam Hit@1` (`0.5452`) and pH-7 charge compatibility (`75.5%`), whereas EnzymeCAGE's unconstrained global `getRSim` pre-filter edges out on exact `UniProt Hit@1` (`0.3701` vs `0.3164`) when promiscuous orphan enzymes differ by one secondary FG token.

### 6. Literature-Validated Multi-EC End-to-End Enzyme Retrieval Showcase (Stages 1 → 3)

Running `discover_enzymes(..., map_enzymes=True, metric="substrate", energy_coupling="auto", top_k=5, total_budget=15)` with zero per-case tuning on 6 **genuinely absent** non-native target reactions across EC 1, 2, 4, 5, and 6 surfaces **6 to 172 reviewed Swiss-Prot enzymes per target**, including peer-reviewed catalysts with experimental evidence on the exact target or close substrate analogs (`benchmarks/outputs/literature_validated_showcase.tsv`):

| EC Class | Non-Native Target Reaction *(absent from ModelSEED)* | Retrieved Rxn (`sp_rms`) | Swiss-Prot Mapped (Cohort) | Highlighted Swiss-Prot Representative | Evidence Level & Literature Citation |
|---|---|---|---:|---|---|
| **EC 1** | 4-Phenylbutan-2-one + NADH → 4-phenylbutan-2-ol | `rxn39498` (`0.423`) | 11 (9) | `Q5P5I4` (*A. aromaticum* `ped`, S-PED) | *Close analog*: aryl-alkyl / γ-keto ketone NADH reduction (Höffken et al. *Biochemistry* 2006, PMID `16388583`; Borowiecki et al. *Adv. Synth. Catal.* 2020) |
| **EC 2** | 4-Phenylbutan-2-one + L-Ala → 4-phenylbutan-2-amine | `rxn55647` (`0.712`) | 6 (6) | `Q9A3Q9` (*C. crescentus* `aptA`, ω-TA) | *Close analog*: ω-aminotransferase on aryl-alkyl ketones/amines (Hwang et al. *J. Microbiol. Biotechnol.* 2008, PMID `18239415`) |
| **EC 2** | 4-Propylcatechol + SAM → 2-methoxy-4-propylphenol | `rxn02367` (`0.538`) | 27 (13) | `G8T6H8` (*N. koreensis* NkCOMT) | *Close analog*: regioselective SAM O-methylation of substituted catechols (Lee et al. *J. Agric. Food Chem.* 2021, PMID `33596655`) |
| **EC 4** | 2-Oxohexanoate → pentanal + CO₂ | `rxn44504` / `rxn11345` (`0.751`) | 16 (7) | `Q06408` (*S. cerevisiae* `ARO10`) | **Exact target**: 2-oxo-acid decarboxylation of 2-oxohexanoate (Vuralhan et al. *AEM* 2005, PMID `15933030`; Romagnoli et al. *AEM* 2012, PMID `22923359`) |
| **EC 5** | L-2-Aminobutyrate → D-2-aminobutyrate | `rxn54660` / `rxn00425` (`0.565`) | 28 (15) | `Q9KSE5` (*V. cholerae* `bsrV`) / `P32960` (*B. subtilis* `racX`) | *Close analog*: broad-spectrum racemization of non-canonical aliphatic L-amino acids (Espaillat et al. *Acta Cryst. F* 2014, PMID `24419381`; *CSBJ* 2021, PMID `33680355`) |
| **EC 6** | Heptanoate + CoA + ATP → heptanoyl-CoA | `rxn05736` / `rxn09444` (`1.000`*) | 172 (15) | `Q08AH1` (*H. sapiens* `ACSM1`) | **Exact target**: C4–C10 medium-chain acyl-CoA synthetase activating heptanoate (Fujino et al. *JBC* 2001, PMID `11470804`; Vessey et al. *BBA* 1999, PMID `10434065`) |

> *\*`rxn09444` (octanoate, C8) and `rxn05736` (myristate, C14) score `sp_rms = 1.000` against heptanoate (C7) because binary 2D Morgan r=2 fingerprints saturate on linear `-(CH2)n-` chains for `n ≥ 5`; heptanoate itself is absent from ModelSEED.*

> External SOTA models and datasets (**CARE Task 2**, **EnzymeCAGE**, **ReactZyme**, and **UniProt Rhea→Pfam**) are configured locally in gitignored `benchmarks/external/` via `bash benchmarks/setup_external_benchmarks.sh` and are never pushed to GitHub.

---

## Testing & Leakage Enforcement

```bash
pytest -v tests/
```

Includes automated data-leakage enforcement (`tests/test_no_leakage.py`) verifying zero target-specific reaction IDs, enzyme accessions, or local paths in `src/enzyme_discovery/`.

## License

MIT License.
