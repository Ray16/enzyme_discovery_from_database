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
3. **Stage 2a/2b — Cofactor-Stripped Fingerprints & Whole-Substrate Steric Reranking (`enzyme_discovery.retrieval`)**
   - Direction-canonicalized full and cofactor-stripped DRFP + chiral ECFP4-diff (`includeChirality=True`) + optional RXNFP alignment.
   - Bipartite whole-substrate Morgan Tanimoto matching (`substrate_tanimoto`, `product_tanimoto`, `size_ratio`, asymmetric `size_expansion = max(cand_heavy / query_heavy)`, and `is_self_condensation`).
   - Automatic `H2O`-absorbed dehydration-to-ligase class bridging when querying bare condensations (`A + B >> C + H2O`) with an energy-coupling filter.
4. **Stage 3 — Audited Enzyme Mapping & Reviewed-First Cohort Sampling (`enzyme_discovery.mapping`)**
   - SHA-256-verified cached Rhea / MetaCyc / KEGG / EC → UniProtKB mapping.
   - Swiss-Prot-first (`reviewed:true`) tiering followed by reaction-balanced 3-mer L2 farthest-point diversity sampling (`TrEMBL`).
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
    metric="combined",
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
  --metric combined \
  --max-size-expansion 1.8 \
  --top-k 15 \
  --outdir results/my_target

# Launch local loopback web UI
enzdisc serve --host 127.0.0.1 --port 8765
```

---

## Benchmarks vs. SOTA Methods (3-Tier Validation, Zero Leakage)

### 1. Tier-2 EC-Free Validation: Direct Protein-Family (Pfam) & Swiss-Prot Enzyme Retrieval

Because EC numbers are absent for non-native reactions and missing for >50% of ModelSEED reactions, our primary evaluation uses **zero EC numbers** in either retrieval or evaluation. Ground truth is built directly from `ModelSEED → Rhea → UniProt Swiss-Prot → Pfam` (`236,489` reviewed Swiss-Prot entries mapped to `6,922` exact ModelSEED reactions, including `3,291` reactions with **no EC annotation in ModelSEED**), plus a 12-reaction **wet-lab non-native biocatalysis panel** (`benchmarks/bench_ec_free_pfam.py`, `benchmarks/bench_nonnative_wetlab.py`).

![EC-Free Protein Retrieval](figures/fig1_ec_free_pfam_retrieval.png)

| EC-Free Benchmark | Method | Pfam P@1 | Pfam P@5 | Pfam MRR | Swiss-Prot Hit@5 | Coupling Acc@1 |
|---|---|---:|---:|---:|---:|---:|
| **Rhea → Swiss-Prot Pfam** *(n=800, zero dup SMILES)* | Raw DRFP | 0.6675 | 0.5500 | 0.7349 | 0.5875 | 0.8912 |
| | Raw Chiral ECFP4-diff | 0.6900 | 0.5747 | 0.7589 | 0.5787 | 0.9363 |
| | RXNFP (Transformer) | 0.6455 | 0.5128 | 0.7234 | 0.5362 | 0.9365 |
| | + Stage-1 FG Gate + DRFP | 0.7087 | 0.6083 | 0.7658 | 0.5700 | **0.9775** |
| | **Full Pipeline (parameter-free mean)** | **0.7525** | **0.6511** | **0.8065** | **0.6250** | 0.9550 |
| **EC-Unannotated Only** *(n=300, no EC in ModelSEED)* | Raw DRFP | 0.6933 | 0.5800 | 0.7506 | 0.6567 | 0.9133 |
| | Raw Chiral ECFP4-diff | 0.6767 | 0.5733 | 0.7479 | 0.6400 | 0.9433 |
| | RXNFP (Transformer) | 0.7211 | 0.5639 | 0.7764 | 0.6735 | 0.9558 |
| | **Full Pipeline (parameter-free mean)** | **0.7700** | **0.6822** | **0.8206** | **0.7267** | **0.9633** |

On the **12 published wet-lab non-native biocatalysis reactions** (ketoreductases, ω-transaminases, SAM O/N-methyltransferases, carboxylesterases, decarboxylases, aldolases, racemases, acyl-CoA and amide ligases), `enzyme_discovery` improves EC-free Pfam **Rank #1 rate from 25% → 50%** (6/12 at Rank #1) and **Pfam MRR from 0.4115 → 0.5941** over Raw DRFP, with **zero hand-tuned weights**.

![Wet-Lab Non-Native Pfam Rank](figures/fig2_wetlab_nonnative_pfam.png)

### 2. Tier-1 Standardized SOTA Comparison: Official CARE Task 2 (Reaction → EC)

Evaluated strictly on the official CARE Task 2 splits (Yang et al., NeurIPS 2024; `jsunn-y/CARE`) using **only** each split's `*_reaction_train.csv` (zero external data, zero test leakage, SMILES-only with no neural training or text descriptions):

![CARE Task 2 Benchmark](figures/fig3_care_task2_sota.png)

| Split | Method | Level 4 (`X.X.X.X`) | Level 4 Top-5 | Level 3 (`X.X.X.-`) | Level 2 (`X.X.-.-`) | Level 1 (`X.-.-.-`) |
|---|---|---:|---:|---:|---:|---:|
| **Easy** *(n=393, seen 4-digit EC)* | Random | 0.0000 | 0.0025 | 0.0102 | 0.0458 | 0.2290 |
| | ChatGPT | 0.0483 | 0.0483 | 0.2265 | 0.4351 | 0.7099 |
| | CLIPZyme (3D protein + 2D rxn) | 0.1221 | 0.3588 | 0.3995 | 0.6183 | 0.7990 |
| | CREEP (ProtT5 + RXNFP) | 0.3944 | 0.7786 | 0.6641 | 0.7990 | 0.9288 |
| | DRFP Similarity (CARE baseline) | 0.5929 | 0.8193 | 0.7710 | 0.8524 | 0.9059 |
| | CREEP + Text *(uses text descriptions)* | 0.6031 | **0.9211** | **0.8931** | **0.9389** | **0.9669** |
| | **`enzyme_discovery` (Ours, SMILES-only)** | **0.6972** | 0.8575 | 0.8244 | 0.9084 | 0.9618 |
| **Medium** *(n=393, unseen EC4)* | CLIPZyme | 0.0204 | 0.0916 | 0.2595 | 0.4656 | 0.6896 |
| | DRFP Similarity | 0.0000 | 0.0000 | 0.4020 | 0.5573 | 0.7328 |
| | CREEP (no text) | 0.0407 | 0.2137 | 0.4427 | 0.6310 | 0.8651 |
| | CREEP + Text | **0.0738** | **0.2901** | **0.5954** | **0.7557** | **0.9211** |
| | **`enzyme_discovery` (Ours, SMILES-only)** | 0.0000 | 0.0000 | 0.4860 | 0.7074 | 0.8499 |
| **Hard** *(n=460, unseen EC3)* | DRFP Similarity | 0.0000 | 0.0000 | 0.0000 | 0.1348 | 0.4196 |
| | CLIPZyme | 0.0109 | 0.0261 | 0.0413 | 0.1348 | 0.4674 |
| | CREEP (no text) | 0.0130 | 0.0565 | 0.0478 | 0.1870 | 0.5761 |
| | CREEP + Text | 0.0130 | 0.0696 | 0.0978 | 0.2217 | 0.5717 |
| | **`enzyme_discovery` (Ours, SMILES-only)** | 0.0000 | 0.0000 | 0.0000 | **0.2435** | **0.5804** |

> *Note*: In CARE Medium (unseen EC4) and Hard (unseen EC3), exact database-retrieval methods (`DRFP Similarity`, `enzyme_discovery`) cannot predict a held-out EC4/EC3 label directly (0.0000 by construction) and are evaluated on their ability to generalize to the closest catalytic sub-subclass/subclass (`EC3`, `EC2`, `EC1`).

### 3. ModelSEED Multi-EC Ablation & External TECRDB (Zero Duplicate-SMILES Leakage)

All benchmarks in `benchmarks/bench_ablation.py` exclude not only the query `rxn_id` but also **any distinct ModelSEED reaction sharing an identical canonical or cofactor-stripped reaction SMILES** with the query.

![ModelSEED Ablation and TECRDB](figures/fig4_modelseed_tecrdb_ablation.png)

![EC 1-6 Generalizability](figures/fig5_ec1_to_ec6_generalizability.png)

| Benchmark | Method | EC4 P@1 | EC4 P@5 | EC4 MRR | EC3 P@1 | Coupling Acc@1 |
|---|---|---:|---:|---:|---:|---:|
| **ModelSEED LORO** *(n=720, EC 1–6)* | Raw DRFP | 0.4333 | 0.2939 | 0.5478 | 0.6125 | 0.8542 |
| | Raw Chiral ECFP4-diff | 0.5083 | 0.3250 | 0.6140 | **0.7458** | 0.9472 |
| | RXNFP (Transformer) | 0.5275 | 0.2982 | 0.6027 | 0.6756 | 0.9210 |
| | + Stage-1 FG Gate + DRFP | 0.4861 | 0.3381 | 0.5843 | 0.6819 | 0.9556 |
| | + FG + Energy Coupling + Stripped DRFP | 0.4972 | 0.3452 | 0.5915 | 0.6861 | **0.9639** |
| | **Full Pipeline (`combined`)** | **0.5736** | **0.3791** | **0.6540** | 0.7111 | **0.9653** |
| **External TECRDB** *(n=202)* | Raw DRFP | 0.2426 | 0.1446 | 0.3649 | 0.5545 | 0.8119 |
| | Raw Chiral ECFP4-diff | 0.2772 | 0.1723 | 0.4155 | **0.7178** | 0.9356 |
| | RXNFP (Transformer) | 0.2822 | 0.1871 | 0.4069 | 0.6337 | **0.9406** |
| | **Full Pipeline (`combined`)** | **0.4109** | **0.2257** | **0.5188** | 0.6634 | 0.9356 |

### 4. Live Head-to-Head vs. Selenzyme on 8 Non-Native Multi-Family Targets (EC 1–6)

Tested on 8 novel, non-native reactions absent from ModelSEED (`benchmarks/bench_selenzyme.py`):

![Selenzyme Rank Comparison](figures/fig6_selenzyme_rank.png)

![Selenzyme Runtime Comparison](figures/fig7_selenzyme_runtime.png)

| Target Reaction | Expected EC | `enzyme_discovery` Rank (Latency) | Selenzyme Rank (Latency) |
|---|---|---:|---:|
| 4-Phenylbutan-2-one reduction (NADH) | `1.1.1.*` | #3 (1.4s) | **#1** (24.8s) |
| 4-Phenylbutan-2-one ω-transamination | `2.6.1.*` | **#2** (0.9s) | #4 (13.7s) |
| 4-Propylcatechol O-methylation (SAM) | `2.1.1.*` | **#1** (1.1s) | **#1** (17.0s) |
| Butyl 4-phenylbutanoate hydrolysis | `3.1.1.*` | **#1** (1.1s) | #5 (13.2s) |
| 2-Oxohexanoate decarboxylation | `4.1.1.*` | #3 (0.8s) | **#1** (10.3s) |
| L-Norleucine racemization | `5.1.1.*` | **#2** (1.0s) | **Miss 0/10** (1.7s) |
| Heptanoate + CoA + ATP ligation | `6.2.1.*` | #2 (1.2s) | **#1** (20.4s) |
| Glutarate + cadaverine amide synthesis | `6.3.*` | **#1** (0.9s) | #9 (14.6s) |

### 5. Temporal Orphan-Reaction De-Orphaning: EnzymeCAGE `Orphan-335` (2023 → 2025, Zero EC)

Evaluated on EnzymeCAGE's official `Orphan-335` dataset (`335` real orphan reactions newly annotated in Rhea between `2023-07-12` and `2025-02-05`) using **strictly** the historical `RHEA 2023-07-12` database (`10,783` unique reference reactions; zero future leakage, zero EC numbers used; `benchmarks/bench_orphan335_enzymecage.py`):

![EnzymeCAGE Orphan-335 Benchmark](figures/fig8_orphan335_enzymecage.png)

| Method | UniProt Hit@1 | UniProt Hit@5 | UniProt Hit@10 | UniProt MRR | Pfam Hit@1 | Pfam Hit@5 | Pfam MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw DRFP | 0.2985 | 0.5313 | 0.6179 | 0.3991 | 0.5151 | 0.7199 | 0.6072 |
| Raw Chiral ECFP4-diff | 0.3015 | 0.4925 | 0.5910 | 0.3894 | 0.4940 | 0.6777 | 0.5807 |
| EnzymeCAGE `getRSim` | **0.3761** | **0.6000** | 0.6836 | **0.4746** | 0.5572 | **0.8223** | **0.6712** |
| **`enzyme_discovery` (Ours, parameter-free)** | 0.3552 | 0.5881 | **0.6925** | 0.4634 | **0.5663** | 0.7620 | 0.6581 |

> External SOTA models and datasets (**CARE Task 2**, **EnzymeCAGE**, **ReactZyme**, and **UniProt Rhea→Pfam**) are configured locally in gitignored `benchmarks/external/` via `bash benchmarks/setup_external_benchmarks.sh` and are never pushed to GitHub.

---

## Testing & Leakage Enforcement

```bash
pytest -v tests/
```

Includes automated data-leakage enforcement (`tests/test_no_leakage.py`) verifying zero target-specific reaction IDs, enzyme accessions, or local paths in `src/enzyme_discovery/`.

## License

MIT License.
