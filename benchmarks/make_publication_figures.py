#!/usr/bin/env python
"""Generate JCIM-ready compact, immediately comparable publication figures.

Uses annotated blue-to-red heatmaps (blue = low, red = high, bold = best per
column) for multi-method x multi-metric comparisons and a paired dumbbell plot
for head-to-head rank & runtime comparisons.

Produces four figures in `figures/`:
  1. `fig1_care_sota_benchmark.png`      - CARE Task 2 (Easy/Medium/Hard) SOTA heatmap
  2. `fig2_multi_ec_ablation.png`        - ModelSEED + TECRDB ablation & EC 1-6 heatmap
  3. `fig3_selenzyme_multifamily.png`    - Paired dumbbell plot vs. Selenzyme (rank & latency)
  4. `fig4_ec_free_protein_retrieval.png`- Tier-2 EC-free Pfam/Swiss-Prot & wet-lab heatmaps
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.8,
    "figure.dpi": 240,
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
                fontsize=8.2,
                color=color,
                fontweight="bold" if is_best else "normal",
            )

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=24, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels)
    if highlight_last_row and n_rows > 0:
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.axhline(n_rows - 1.5, color="#111111", linewidth=1.3)

    if group_splits:
        for s in group_splits:
            ax.axvline(s - 0.5, color="white", linewidth=2.2)

    # Subtle white cell grid
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontweight="bold", pad=8)
    return im


def make_fig1_care(care_tsv: Path, out_png: Path) -> None:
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

    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    im = _draw_heatmap(
        ax, mat,
        [lbl for _, lbl in methods],
        [c[2] for c in cols_spec],
        "CARE Task 2 (Reaction -> EC): Top-1 Accuracy (%) Across Easy, Medium & Hard Splits",
        vmin=0.0, vmax=1.0, fmt=".1%",
        group_splits=[4, 7],
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Top-1 Accuracy", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablation(ms_tsv: Path, ec1_tsv: Path, tecr_tsv: Path, out_png: Path) -> None:
    if not (ms_tsv.is_file() and ec1_tsv.is_file()):
        return
    ms = pd.read_csv(ms_tsv, sep="\t").set_index("method")
    ec1 = pd.read_csv(ec1_tsv, sep="\t")
    tecr = pd.read_csv(tecr_tsv, sep="\t").set_index("method") if tecr_tsv.is_file() else None

    methods = [
        ("1_raw_drfp", "Raw DRFP"),
        ("2_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("3_raw_rxnfp", "RXNFP"),
        ("4_stage1_fg_drfp", "+Stage-1 FG"),
        ("5_stage1_fg_ec_stripped_drfp", "+FG +Coupling +Strip"),
        ("6_full_pipeline_combined", "Full Pipeline (Ours)"),
    ]
    r_labels = [lbl for _, lbl in methods]

    # Panel A: ModelSEED LORO (n=720) + TECRDB (n=202)
    a_cols = ["MS\nEC4 P@1", "MS\nEC4 P@5", "MS\nEC4 MRR", "MS\nCoupling", "TECR\nEC4 P@1", "TECR\nEC4 MRR"]
    mat_a = np.zeros((len(methods), len(a_cols)), dtype=float)
    for i, (m, _) in enumerate(methods):
        mat_a[i, 0] = ms.loc[m, "ec4_p1"]
        mat_a[i, 1] = ms.loc[m, "ec4_p5"]
        mat_a[i, 2] = ms.loc[m, "ec4_mrr"]
        mat_a[i, 3] = ms.loc[m, "coupling_acc1"]
        if tecr is not None and m in tecr.index:
            mat_a[i, 4] = tecr.loc[m, "ec4_p1"]
            mat_a[i, 5] = tecr.loc[m, "ec4_mrr"]

    # Panel B: Per-EC1 breakdown (EC 1..6)
    ec1_cols = ["EC 1\nOxido.", "EC 2\nTransf.", "EC 3\nHydrol.", "EC 4\nLyase", "EC 5\nIsom.", "EC 6\nLigase"]
    mat_b = np.zeros((len(methods), 6), dtype=float)
    for i, (m, _) in enumerate(methods):
        for j, e in enumerate(["1", "2", "3", "4", "5", "6"]):
            sub = ec1[(ec1["ec1"].astype(str) == e) & (ec1["method"] == m)]
            mat_b[i, j] = float(sub["ec4_p1"].iloc[0]) if not sub.empty else np.nan

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 3.9), gridspec_kw={"width_ratios": [1.05, 1.0]})
    _draw_heatmap(
        ax1, mat_a, r_labels, a_cols,
        "A. ModelSEED LORO (n=720) & External TECRDB (n=202)",
        vmin=0.15, vmax=0.98, fmt=".1%", group_splits=[4],
    )
    im2 = _draw_heatmap(
        ax2, mat_b, [""] * len(r_labels), ec1_cols,
        "B. Level-4 EC P@1 (%) Across All 6 Enzyme Classes",
        vmin=0.25, vmax=0.72, fmt=".1%",
    )
    cb = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cb.set_label("Score", fontsize=8.5)
    fig.subplots_adjust(wspace=0.10)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig3_selenzyme(sel_tsv: Path, out_png: Path) -> None:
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

    # Plot rank directly (1 = best on the left, 11 = Miss on the right)
    ed_rk = [float(r) if pd.notna(r) else 11.0 for r in df["ed_best_rank"]]
    sel_rk = [float(r) if pd.notna(r) else 11.0 for r in df["selenzyme_best_rank"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Paired dumbbell for Rank (lower = better)
    for i, (er, sr) in enumerate(zip(ed_rk, sel_rk)):
        ax1.plot([er, sr], [i, i], color="#bbbbbb", linewidth=2.0, zorder=1)
    ax1.scatter(sel_rk, y, s=75, color="#3b6fb6", marker="o", label="Selenzyme", zorder=3)
    ax1.scatter(ed_rk, y, s=80, color="#c94c4c", marker="D", label="enzyme_discovery (Ours)", zorder=4)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xticks([1, 2, 3, 5, 7, 9, 11])
    ax1.set_xticklabels(["#1", "#2", "#3", "#5", "#7", "#9", "Miss"])
    ax1.set_xlim(0.4, 11.7)
    ax1.set_xlabel("Rank of First Correct EC Sub-Subclass (Left = Better)")
    ax1.set_title("A. Non-Native Retrieval Rank (EC 1–6)", fontweight="bold", pad=28)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax1.grid(axis="x", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Paired dumbbell for Latency (seconds)
    for i, (et, st) in enumerate(zip(df["ed_sec"], df["selenzyme_sec"])):
        ax2.plot([et, st], [i, i], color="#bbbbbb", linewidth=2.0, zorder=1)
    ax2.scatter(df["selenzyme_sec"], y, s=75, color="#3b6fb6", marker="o", label="Selenzyme (mean 14.5s)", zorder=3)
    ax2.scatter(df["ed_sec"], y, s=80, color="#c94c4c", marker="D", label="enzyme_discovery (mean 1.0s)", zorder=4)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlabel("Query Latency (seconds, Left = Faster)")
    ax2.set_title("B. Runtime (~14x Speedup)", fontweight="bold", pad=28)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig4_ec_free(pfam_tsv: Path, noec_tsv: Path, wetlab_tsv: Path, out_png: Path) -> None:
    if not (pfam_tsv.is_file() and noec_tsv.is_file()):
        return
    df_all = pd.read_csv(pfam_tsv, sep="\t").set_index("method")
    df_noec = pd.read_csv(noec_tsv, sep="\t").set_index("method")
    df_wet = pd.read_csv(wetlab_tsv, sep="\t") if wetlab_tsv.is_file() else None

    methods = [
        ("1_raw_drfp", "Raw DRFP"),
        ("2_raw_ecfp4_diff", "Chiral ECFP4-diff"),
        ("3_raw_rxnfp", "RXNFP"),
        ("4_stage1_fg_drfp", "+Stage-1 FG"),
        ("5_stage1_fg_ec_stripped_drfp", "+FG +Coupling +Strip"),
        ("6_full_pipeline_combined", "Full Pipeline (Ours)"),
    ]
    r_labels = [lbl for _, lbl in methods]
    cols_a = [
        "All\nPfam P@1", "All\nPfam P@5", "All\nPfam MRR", "All\nSProt@5",
        "No-EC\nPfam P@1", "No-EC\nPfam P@5", "No-EC\nPfam MRR", "No-EC\nSProt@5",
    ]
    mat_a = np.zeros((len(methods), len(cols_a)), dtype=float)
    for i, (m, _) in enumerate(methods):
        mat_a[i, 0] = df_all.loc[m, "pfam_p1"]
        mat_a[i, 1] = df_all.loc[m, "pfam_p5"]
        mat_a[i, 2] = df_all.loc[m, "pfam_mrr"]
        mat_a[i, 3] = df_all.loc[m, "sprot_hit5"]
        mat_a[i, 4] = df_noec.loc[m, "pfam_p1"]
        mat_a[i, 5] = df_noec.loc[m, "pfam_p5"]
        mat_a[i, 6] = df_noec.loc[m, "pfam_mrr"]
        mat_a[i, 7] = df_noec.loc[m, "sprot_hit5"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})
    im1 = _draw_heatmap(
        ax1, mat_a, r_labels, cols_a,
        "A. EC-Free Rhea -> Pfam / Swiss-Prot (n=800 All | n=300 No-EC) (%)",
        vmin=0.50, vmax=0.84, fmt=".1%", group_splits=[4],
    )
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.02)
    cb1.set_label("Score", fontsize=8.5)

    # Panel B: Wet-lab 12 non-native reactions (Reciprocal Rank heatmap with #rank labels)
    if df_wet is not None:
        short_names = [
            "KRED (Ph-butanone)", "KRED (Cl-ketoester)", "ω-TA (Acetophenone)",
            "ω-TA (Ph-butanone)", "O-MT (Pr-catechol)", "N-MT (Phenethylamine)",
            "Esterase (Bu-PhBut)", "Decarb. (2-Oxohex.)", "Aldolase (DERA)",
            "Racemase (Norleucine)", "Acyl-CoA (Heptanoate)", "Amide (Glut.+Cadav.)",
        ]
        n_w = len(df_wet)
        mat_w = np.zeros((n_w, 2), dtype=float)
        txts = []
        for i, row in df_wet.iterrows():
            r_raw = row["raw_drfp_best_rank"]
            r_ed = row["ed_best_rank"]
            mat_w[i, 0] = 1.0 / r_raw if pd.notna(r_raw) else 0.0
            mat_w[i, 1] = 1.0 / r_ed if pd.notna(r_ed) else 0.0
            txts.append([
                f"#{int(r_raw)}" if pd.notna(r_raw) else "Miss",
                f"#{int(r_ed)}" if pd.notna(r_ed) else "Miss",
            ])
        _draw_heatmap(
            ax2, mat_w, short_names[:n_w], ["Raw DRFP\n(MRR 0.41)", "Ours\n(MRR 0.55)"],
            "B. Wet-Lab Non-Native Pfam Rank",
            vmin=0.0, vmax=1.0, cell_texts=txts, bold_col_max=False, highlight_last_row=False,
        )

    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_care(OUT_DIR / "care_task2_comparison.tsv", FIG_DIR / "fig1_care_sota_benchmark.png")
    make_fig2_ablation(
        OUT_DIR / "ablation_modelseed_summary.tsv",
        OUT_DIR / "ablation_modelseed_by_ec1.tsv",
        OUT_DIR / "ablation_tecrdb_summary.tsv",
        FIG_DIR / "fig2_multi_ec_ablation.png",
    )
    make_fig3_selenzyme(OUT_DIR / "selenzyme_head_to_head.tsv", FIG_DIR / "fig3_selenzyme_multifamily.png")
    make_fig4_ec_free(
        OUT_DIR / "ec_free_pfam_benchmark.tsv",
        OUT_DIR / "ec_free_pfam_no_ec_subset.tsv",
        OUT_DIR / "wetlab_nonnative_pfam.tsv",
        FIG_DIR / "fig4_ec_free_protein_retrieval.png",
    )
    print("Generated compact heatmap & dumbbell figures in", FIG_DIR)


if __name__ == "__main__":
    main()
