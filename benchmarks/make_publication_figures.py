#!/usr/bin/env python
"""Generate JCIM-ready single-panel publication figures (18 pt font, 300 DPI).

Uses compact annotated blue-to-red heatmaps (`coolwarm`, blue = low, red = high,
bold = best per column) and clean single-panel paired dumbbell plots.

Produces seven standalone single-panel figures in `figures/`:
  1. `fig1_ec_free_pfam_retrieval.png`    - EC-free Rhea -> Pfam / Swiss-Prot (All & No-EC)
  2. `fig2_wetlab_nonnative_pfam.png`     - Wet-lab 12 non-native reactions Pfam rank
  3. `fig3_care_task2_sota.png`           - CARE Task 2 (Easy/Medium/Hard) SOTA heatmap
  4. `fig4_modelseed_tecrdb_ablation.png` - ModelSEED LORO & External TECRDB ablation
  5. `fig5_ec1_to_ec6_generalizability.png`- Per-EC1 (EC 1-6) generalizability heatmap
  6. `fig6_selenzyme_rank.png`            - Paired dumbbell: retrieval rank vs. Selenzyme
  7. `fig7_selenzyme_runtime.png`         - Paired dumbbell: query latency vs. Selenzyme
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

FONT_PT = 18
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": FONT_PT,
    "axes.titlesize": FONT_PT,
    "axes.labelsize": FONT_PT,
    "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT,
    "legend.fontsize": FONT_PT,
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
})


def _draw_heatmap(
    ax: plt.Axes,
    mat: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    fmt: str = ".1%",
    cell_texts: list[list[str]] | None = None,
    bold_col_max: bool = True,
    highlight_last_row: bool = True,
    group_splits: list[int] | None = None,
) -> matplotlib.image.AxesImage:
    im = ax.imshow(mat, cmap="coolwarm", aspect="auto", vmin=vmin, vmax=vmax)
    n_rows, n_cols = mat.shape
    col_max = np.nanmax(mat, axis=0) if bold_col_max else None

    for i in range(n_rows):
        for j in range(n_cols):
            val = mat[i, j]
            if cell_texts is not None:
                txt = cell_texts[i][j]
            elif np.isnan(val):
                txt = "—"
            elif fmt == ".1%":
                txt = f"{val * 100:.1f}"
            else:
                txt = format(val, fmt)
            norm_v = (val - vmin) / max(1e-9, vmax - vmin) if not np.isnan(val) else 0.5
            color = "white" if (norm_v < 0.22 or norm_v > 0.78) else "#111111"
            is_best = (
                bold_col_max
                and col_max is not None
                and not np.isnan(val)
                and val >= col_max[j] - 1e-6
                and val > 0
            )
            ax.text(
                j, i, txt,
                ha="center", va="center",
                fontsize=FONT_PT,
                color=color,
                fontweight="bold" if is_best else "normal",
            )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=24, ha="right", fontsize=FONT_PT)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=FONT_PT)
    if highlight_last_row and n_rows > 0:
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.axhline(n_rows - 1.5, color="#111111", linewidth=2.0)

    if group_splits:
        for s in group_splits:
            ax.axvline(s - 0.5, color="white", linewidth=3.2)

    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontweight="bold", pad=16, fontsize=FONT_PT)
    return im


def make_fig1_ec_free_pfam(pfam_tsv: Path, noec_tsv: Path, out_png: Path) -> None:
    if not (pfam_tsv.is_file() and noec_tsv.is_file()):
        return
    df_all = pd.read_csv(pfam_tsv, sep="\t").set_index("method")
    df_noec = pd.read_csv(noec_tsv, sep="\t").set_index("method")
    methods = [
        ("1_raw_drfp", "Raw DRFP"),
        ("2_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("3_raw_rxnfp", "RXNFP"),
        ("4_stage1_fg_drfp", "+Stage-1 FG"),
        ("5_stage1_fg_ec_stripped_drfp", "+FG +Coupling +Strip"),
        ("6_gated_substrate_tanimoto", "Gated Substrate (Ours)"),
    ]
    cols = [
        "All\nPfam P@1", "All\nPfam MRR", "All\nSProt@5", "All\nSub. Tan.",
        "No-EC\nPfam P@1", "No-EC\nPfam MRR", "No-EC\nSProt@5", "No-EC\nSub. Tan.",
    ]
    mat = np.zeros((len(methods), len(cols)), dtype=float)
    for i, (m, _) in enumerate(methods):
        mat[i, :4] = [df_all.loc[m, c] for c in ("pfam_p1", "pfam_mrr", "sprot_hit5", "top1_sub_tan")]
        mat[i, 4:] = [df_noec.loc[m, c] for c in ("pfam_p1", "pfam_mrr", "sprot_hit5", "top1_sub_tan")]

    n_all = int(df_all.loc["6_gated_substrate_tanimoto", "n_queries"])
    n_noec = int(df_noec.loc["6_gated_substrate_tanimoto", "n_queries"])
    fig, ax = plt.subplots(figsize=(15.5, 6.8))
    im = _draw_heatmap(
        ax, mat, [lbl for _, lbl in methods], cols,
        f"EC-Free Rhea -> Pfam & Swiss-Prot Retrieval (n={n_all:,} All | n={n_noec:,} No-EC) (%)",
        vmin=0.50, vmax=0.86, fmt=".1%", group_splits=[4],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.025)
    cb.set_label("Score", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig2_wetlab_nonnative(wetlab_tsv: Path, out_png: Path) -> None:
    if not wetlab_tsv.is_file():
        return
    df = pd.read_csv(wetlab_tsv, sep="\t")
    pretty_map = {
        "KRED_phenylbutanone": "EC 1 KRED (Ph-butanone)",
        "KRED_chloroketoester": "EC 1 KRED (Cl-ketoester)",
        "KRED_chloroacetophenone": "EC 1 KRED (Cl-acetophen.)",
        "ERED_ketoisophorone": "EC 1 ERED (Ketoisophorone)",
        "TA_phenylbutanone": "EC 2 ω-TA (Ph-butanone)",
        "TA_fluoroacetophenone": "EC 2 ω-TA (F-acetophen.)",
        "OMT_propylcatechol": "EC 2 O-MT (Pr-catechol)",
        "NMT_phenethylamine": "EC 2 N-MT (Phenethylamine)",
        "EST_butyl_phenylbutanoate": "EC 3 Esterase (Bu-PhBut)",
        "EST_ethyl_chloropropanoate": "EC 3 Lipase (Et-ClProp)",
        "EH_chlorostyrene_oxide": "EC 3 Epox. Hydr. (Cl-SO)",
        "AMIDASE_phenylpropionamide": "EC 3 Amidase (Ph-prop.)",
        "DC_2oxohexanoate": "EC 4 Decarb. (2-Oxohex.)",
        "ALD_dera_propanal": "EC 4 Aldolase (DERA)",
        "PAL_fluorophenylalanine": "EC 4 PAL (4-F-Phe)",
        "HNL_fluorobenzaldehyde": "EC 4 HNL (4-F-Benzald.)",
        "RAC_2aminobutyrate": "EC 5 Racemase (2-ABA)",
        "RAC_homophenylalanine": "EC 5 Racemase (HomoPhe)",
        "MR_chloromandelate": "EC 5 Mand. Rac. (4-Cl)",
        "ISO_5fluoroxylose": "EC 5 Isom. (5-F-Xylose)",
        "ACS_5hexenoate": "EC 6 Acyl-CoA (5-Hexen.)",
        "ACS_3fluorobenzoate": "EC 6 Aryl-CoA (3-F-Benz.)",
        "AMIDE_glutarate_cadaverine": "EC 6 Amide (Glut.+Cadav.)",
        "LAL_ala_phe": "EC 6 Dipept. (Ala-Phe)",
    }
    row_labels = [pretty_map.get(cid, cid) for cid in df["case_id"]]
    n = len(df)
    mat = np.zeros((n, 2), dtype=float)
    txts = []
    for i, row in df.iterrows():
        r_raw = row["raw_drfp_best_rank"]
        r_ed = row["ed_best_rank"]
        mat[i, 0] = 1.0 / r_raw if pd.notna(r_raw) else 0.0
        mat[i, 1] = 1.0 / r_ed if pd.notna(r_ed) else 0.0
        txts.append([
            f"#{int(r_raw)}" if pd.notna(r_raw) else "Miss",
            f"#{int(r_ed)}" if pd.notna(r_ed) else "Miss",
        ])

    mrr_raw = float(mat[:, 0].mean())
    mrr_ed = float(mat[:, 1].mean())
    hit_raw = int(df["raw_drfp_best_rank"].notna().sum())
    hit_ed = int(df["ed_best_rank"].notna().sum())
    fig, ax = plt.subplots(figsize=(10.4, max(9.2, 0.58 * n + 1.8)))
    im = _draw_heatmap(
        ax, mat, row_labels,
        [f"Raw DRFP\n({hit_raw}/{n}, MRR {mrr_raw:.2f})", f"Ours\n({hit_ed}/{n}, MRR {mrr_ed:.2f})"],
        f"Wet-Lab Non-Native Biocatalysis ({n} Strictly Absent Cases, EC 1–6)",
        vmin=0.0, vmax=1.0, cell_texts=txts, bold_col_max=False, highlight_last_row=False,
    )
    if "ec1" in df.columns:
        prev = None
        for idx, ec_val in enumerate(df["ec1"]):
            if prev is not None and ec_val != prev:
                ax.axhline(idx - 0.5, color="#111111", linewidth=2.0)
            prev = ec_val
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cb.set_label("Reciprocal Rank (1/Rank)", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig3_care(care_tsv: Path, out_png: Path) -> None:
    if not care_tsv.is_file():
        return
    df = pd.read_csv(care_tsv, sep="\t")
    methods = [
        ("random", "Random"),
        ("ChatGPT", "ChatGPT"),
        ("CLIPZyme", "CLIPZyme"),
        ("CREEP", "CREEP"),
        ("Similarity", "DRFP Sim."),
        ("CREEP_text", "CREEP + Text"),
        ("enzyme_discovery", "enzyme_discovery (Ours)"),
    ]
    cols_spec = [
        ("easy", "ec4_top1", "Easy\nLvl 4"),
        ("easy", "ec3_top1", "Easy\nLvl 3"),
        ("easy", "ec2_top1", "Easy\nLvl 2"),
        ("easy", "ec1_top1", "Easy\nLvl 1"),
        ("medium", "ec3_top1", "Med.\nLvl 3"),
        ("medium", "ec2_top1", "Med.\nLvl 2"),
        ("medium", "ec1_top1", "Med.\nLvl 1"),
        ("hard", "ec2_top1", "Hard\nLvl 2"),
        ("hard", "ec1_top1", "Hard\nLvl 1"),
    ]
    mat = np.zeros((len(methods), len(cols_spec)), dtype=float)
    for i, (m, _) in enumerate(methods):
        for j, (sp, col, _) in enumerate(cols_spec):
            sub = df[(df["split"] == sp) & (df["method"] == m)]
            mat[i, j] = float(sub[col].iloc[0]) if not sub.empty else np.nan

    fig, ax = plt.subplots(figsize=(16.5, 7.2))
    im = _draw_heatmap(
        ax, mat, [lbl for _, lbl in methods], [c[2] for c in cols_spec],
        "CARE Task 2 (Reaction -> EC): Top-1 Accuracy (%) Across Easy, Medium & Hard",
        vmin=0.0, vmax=1.0, fmt=".1%", group_splits=[4, 7],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.025)
    cb.set_label("Top-1 Accuracy", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig4_ablation(ms_tsv: Path, tecr_tsv: Path, out_png: Path) -> None:
    if not ms_tsv.is_file():
        return
    ms = pd.read_csv(ms_tsv, sep="\t").set_index("method")
    tecr = pd.read_csv(tecr_tsv, sep="\t").set_index("method") if tecr_tsv.is_file() else None
    methods = [
        ("1_raw_drfp", "Raw DRFP"),
        ("2_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("3_raw_rxnfp", "RXNFP"),
        ("4_stage1_fg_drfp", "+Stage-1 FG"),
        ("5_stage1_fg_ec_stripped_drfp", "+FG +Coupling +Strip"),
        ("6_gated_substrate_tanimoto", "Gated Substrate (Ours)"),
    ]
    cols = ["MS\nEC4 P@1", "MS\nEC4 MRR", "MS\nSub. Tan.", "MS\nCoupling", "TECR\nEC4 P@1", "TECR\nSub. Tan."]
    mat = np.zeros((len(methods), len(cols)), dtype=float)
    for i, (m, _) in enumerate(methods):
        mat[i, :4] = [ms.loc[m, c] for c in ("ec4_p1", "ec4_mrr", "top1_sub_tan", "coupling_acc1")]
        if tecr is not None and m in tecr.index:
            mat[i, 4:] = [tecr.loc[m, c] for c in ("ec4_p1", "top1_sub_tan")]

    n_ms = int(ms.loc["6_gated_substrate_tanimoto", "n_queries"])
    n_tecr = int(tecr.loc["6_gated_substrate_tanimoto", "n_queries"]) if tecr is not None else 0
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    im = _draw_heatmap(
        ax, mat, [lbl for _, lbl in methods], cols,
        f"ModelSEED LORO (n={n_ms:,}) & External TECRDB (n={n_tecr:,}) Ablation (%)",
        vmin=0.15, vmax=0.98, fmt=".1%", group_splits=[4],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cb.set_label("Score", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig5_ec1_generalizability(ec1_tsv: Path, out_png: Path) -> None:
    if not ec1_tsv.is_file():
        return
    ec1 = pd.read_csv(ec1_tsv, sep="\t")
    methods = [
        ("1_raw_drfp", "Raw DRFP"),
        ("2_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("3_raw_rxnfp", "RXNFP"),
        ("4_stage1_fg_drfp", "+Stage-1 FG"),
        ("5_stage1_fg_ec_stripped_drfp", "+FG +Coupling +Strip"),
        ("6_gated_substrate_tanimoto", "Gated Substrate (Ours)"),
    ]
    cols = ["EC 1\nOxido.", "EC 2\nTransf.", "EC 3\nHydrol.", "EC 4\nLyase", "EC 5\nIsom.", "EC 6\nLigase"]
    mat = np.zeros((len(methods), 6), dtype=float)
    for i, (m, _) in enumerate(methods):
        for j, e in enumerate(["1", "2", "3", "4", "5", "6"]):
            sub = ec1[(ec1["ec1"].astype(str) == e) & (ec1["method"] == m)]
            mat[i, j] = float(sub["ec4_p1"].iloc[0]) if not sub.empty else np.nan

    fig, ax = plt.subplots(figsize=(13.2, 6.8))
    im = _draw_heatmap(
        ax, mat, [lbl for _, lbl in methods], cols,
        "Generalizability Across All 6 Enzyme Classes: Level-4 EC P@1 (%)",
        vmin=0.25, vmax=0.72, fmt=".1%",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cb.set_label("Level-4 EC P@1", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig6_selenzyme_rank(sel_tsv: Path, rank_png: Path) -> None:
    if not sel_tsv.is_file():
        return
    df = pd.read_csv(sel_tsv, sep="\t")
    pretty = {
        "EC1_ketoreductase": "EC 1.1.1 Ketoreductase",
        "EC2_transaminase": "EC 2.6.1 Transaminase",
        "EC2_o_methyltransferase": "EC 2.1.1 O-Methyltransf.",
        "EC3_esterase": "EC 3.1.1 Esterase",
        "EC4_decarboxylase": "EC 4.1.1 Decarboxylase",
        "EC5_racemase": "EC 5.1.1 Racemase",
        "EC6_acyl_coa_ligase": "EC 6.2.1 Acyl-CoA Lig.",
        "EC6_amide_ligase": "EC 6.3.* Amide Ligase",
    }
    labels = [pretty.get(c, c) for c in df["case_id"]]
    y = np.arange(len(df))
    ed_rk = [float(r) if pd.notna(r) else 11.0 for r in df["ed_best_rank"]]
    sel_rk = [float(r) if pd.notna(r) else 11.0 for r in df["selenzyme_best_rank"]]

    # Fig 6: Rank dumbbell (runtime chart intentionally omitted to avoid local-vs-remote HTTP bias)
    fig, ax = plt.subplots(figsize=(12.0, 7.2))
    for i, (er, sr) in enumerate(zip(ed_rk, sel_rk)):
        ax.plot([er, sr], [i, i], color="#bbbbbb", linewidth=3.0, zorder=1)
    ax.scatter(sel_rk, y, s=180, color="#3b6fb6", marker="o", label="Selenzyme", zorder=3)
    ax.scatter(ed_rk, y, s=190, color="#c94c4c", marker="D", label="enzyme_discovery (Ours)", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=FONT_PT)
    ax.invert_yaxis()
    ax.set_xticks([1, 2, 3, 5, 7, 9, 11])
    ax.set_xticklabels(["#1", "#2", "#3", "#5", "#7", "#9", "Miss"], fontsize=FONT_PT)
    ax.set_xlim(0.4, 11.8)
    ax.set_xlabel("Rank of First Correct EC Sub-Subclass (Left = Better)", fontsize=FONT_PT)
    ax.set_title("Non-Native Multi-Family Retrieval Rank vs. Selenzyme", fontweight="bold", pad=44, fontsize=FONT_PT)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=FONT_PT)
    ax.grid(axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(rank_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def make_fig8_orphan335(orphan_tsv: Path, out_png: Path) -> None:
    if not orphan_tsv.is_file():
        return
    df = pd.read_csv(orphan_tsv, sep="\t").set_index("method")
    methods = [
        ("2_raw_drfp", "Raw DRFP"),
        ("3_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("1_enzymecage_getrsim_prefilter", "EnzymeCAGE getRSim\n(pre-filter)"),
        ("4_enzyme_discovery_gated_substrate", "Gated Substrate (Ours)"),
    ]
    cols = ["UniProt\nHit@1", "UniProt\nHit@5", "UniProt\nMRR", "Pfam\nHit@1", "Pfam\nHit@5", "Sub.\nTan.", "pH-7\nCharge"]
    src_cols = ["uid_hit1", "uid_hit5", "uid_mrr", "pfam_hit1", "pfam_hit5", "top1_sub_tan", "top1_charge_ok"]
    mat = np.zeros((len(methods), len(cols)), dtype=float)
    for i, (m, _) in enumerate(methods):
        mat[i, :] = [df.loc[m, c] for c in src_cols]

    fig, ax = plt.subplots(figsize=(14.5, 5.4))
    im = _draw_heatmap(
        ax, mat, [lbl for _, lbl in methods], cols,
        "EnzymeCAGE Orphan-335 De-Orphaning (Temporal 2023 -> 2025, Zero EC) (%)",
        vmin=0.25, vmax=0.85, fmt=".1%", group_splits=[4],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.025)
    cb.set_label("Score", fontsize=FONT_PT)
    cb.ax.tick_params(labelsize=FONT_PT)
    fig.tight_layout()
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_ec_free_pfam(
        OUT_DIR / "ec_free_pfam_benchmark.tsv",
        OUT_DIR / "ec_free_pfam_no_ec_subset.tsv",
        FIG_DIR / "fig1_ec_free_pfam_retrieval.png",
    )
    make_fig2_wetlab_nonnative(
        OUT_DIR / "wetlab_nonnative_pfam.tsv",
        FIG_DIR / "fig2_wetlab_nonnative_pfam.png",
    )
    make_fig3_care(
        OUT_DIR / "care_task2_comparison.tsv",
        FIG_DIR / "fig3_care_task2_sota.png",
    )
    make_fig4_ablation(
        OUT_DIR / "ablation_modelseed_summary.tsv",
        OUT_DIR / "ablation_tecrdb_summary.tsv",
        FIG_DIR / "fig4_modelseed_tecrdb_ablation.png",
    )
    make_fig5_ec1_generalizability(
        OUT_DIR / "ablation_modelseed_by_ec1.tsv",
        FIG_DIR / "fig5_ec1_to_ec6_generalizability.png",
    )
    make_fig6_selenzyme_rank(
        OUT_DIR / "selenzyme_head_to_head.tsv",
        FIG_DIR / "fig6_selenzyme_rank.png",
    )
    make_fig8_orphan335(
        OUT_DIR / "orphan335_enzymecage_comparison.tsv",
        FIG_DIR / "fig8_orphan335_enzymecage.png",
    )
    old_fig7 = FIG_DIR / "fig7_selenzyme_runtime.png"
    if old_fig7.is_file():
        old_fig7.unlink()
    print("Generated 7 single-panel figures (18 pt, 300 DPI) in", FIG_DIR)


if __name__ == "__main__":
    main()
