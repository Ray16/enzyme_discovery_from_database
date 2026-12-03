#!/usr/bin/env python
"""Generate JCIM-ready publication figures from benchmark outputs.

Produces three compact, colorblind-safe, high-DPI figures in `benchmarks/outputs/`:
  1. `fig1_care_sota_benchmark.png`  - CARE Task 2 (Easy/Medium/Hard) vs. CLIPZyme, CREEP, DRFP, ChatGPT
  2. `fig2_multi_ec_ablation.png`    - ModelSEED 720-query zero-SMILES-leakage ablation & TECRDB
  3. `fig3_selenzyme_multifamily.png`- Head-to-head vs. Selenzyme across 8 non-native targets (EC 1-6)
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
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 240,
})


def make_fig1_care(care_tsv: Path, out_png: Path) -> None:
    if not care_tsv.is_file():
        return
    df = pd.read_csv(care_tsv, sep="\t")
    splits = [
        ("easy", "A. CARE Easy (Seen 4-digit EC)", "ec4_top1", "ec3_top1", "Level 4 (X.X.X.X)", "Level 3 (X.X.X.-)"),
        ("medium", "B. CARE Medium (Unseen 4-digit EC)", "ec3_top1", "ec2_top1", "Level 3 (X.X.X.-)", "Level 2 (X.X.-.-)"),
        ("hard", "C. CARE Hard (Unseen 3-digit EC)", "ec2_top1", "ec1_top1", "Level 2 (X.X.-.-)", "Level 1 (X.-.-.-)"),
    ]
    methods = [
        ("random", "Random", "#b0b8c1"),
        ("ChatGPT", "ChatGPT", "#9bb7d4"),
        ("Similarity", "DRFP Sim.", "#7aa6d6"),
        ("CLIPZyme", "CLIPZyme", "#4c78a8"),
        ("CREEP", "CREEP", "#2c4d75"),
        ("CREEP_text", "CREEP+Text", "#6a5acd"),
        ("enzyme_discovery", "enzyme_discovery", "#c94c4c"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), sharey=True)
    for ax, (sp, title, m1, m2, l1, l2) in zip(axes, splits):
        sub = df[df["split"] == sp].set_index("method")
        x = np.arange(len(methods))
        w = 0.36
        v1 = [float(sub.loc[m, m1]) if m in sub.index else 0.0 for m, _, _ in methods]
        v2 = [float(sub.loc[m, m2]) if m in sub.index else 0.0 for m, _, _ in methods]
        cols = [c for _, _, c in methods]
        ax.bar(x - w / 2, v1, width=w, color=cols)
        ax.bar(x + w / 2, v2, width=w, color=cols, alpha=0.38, hatch="//", edgecolor=cols, linewidth=0.5)
        for i, val in enumerate(v1):
            ax.text(
                i - w / 2, val + 0.015, f"{val*100:.1f}",
                ha="center", va="bottom", fontsize=6.8,
                fontweight="bold" if methods[i][0] == "enzyme_discovery" else "normal",
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in methods], rotation=26, ha="right")
        ax.set_title(f"{title}\n(solid={l1}, hatched={l2})", fontweight="bold", fontsize=9.8)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Top-1 Retrieval Accuracy")
    fig.suptitle(
        "CARE Task 2 Benchmark (Reaction -> EC): Comparison Against Multimodal & Fingerprint SOTA",
        fontsize=11.5, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablation(ms_tsv: Path, ec1_tsv: Path, tecr_tsv: Path, out_png: Path) -> None:
    if not (ms_tsv.is_file() and ec1_tsv.is_file()):
        return
    ms = pd.read_csv(ms_tsv, sep="\t")
    ec1 = pd.read_csv(ec1_tsv, sep="\t")
    tecr = pd.read_csv(tecr_tsv, sep="\t") if tecr_tsv.is_file() else None

    labels = {
        "1_raw_drfp": "Raw DRFP",
        "2_raw_ecfp4_diff": "ECFP4-diff",
        "3_raw_rxnfp": "RXNFP",
        "4_stage1_fg_drfp": "+Stage-1 FG",
        "5_stage1_fg_ec_stripped_drfp": "+FG+Coupling\n+Strip DRFP",
        "6_full_pipeline_combined": "Full Pipeline",
    }
    ec1_names = {
        "1": "EC 1\nOxido.", "2": "EC 2\nTransf.", "3": "EC 3\nHydrol.",
        "4": "EC 4\nLyase", "5": "EC 5\nIsom.", "6": "EC 6\nLigase",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), gridspec_kw={"width_ratios": [1.15, 0.95, 1.05]})

    # Panel A: ModelSEED LORO Ablation
    x = np.arange(len(ms))
    w = 0.26
    axes[0].bar(x - w, ms["ec4_p1"], width=w, label="EC4 P@1", color="#3b6fb6")
    axes[0].bar(x, ms["ec4_mrr"], width=w, label="EC4 MRR", color="#7aa6d6")
    axes[0].bar(x + w, ms["coupling_acc1"], width=w, label="Coupling Acc@1", color="#c94c4c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[m] for m in ms["method"]], rotation=22, ha="right")
    axes[0].set_ylim(0, 1.16)
    axes[0].set_ylabel("Score")
    axes[0].set_title("A. ModelSEED LORO Ablation (n=720)", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper center", ncol=3)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: External TECRDB
    if tecr is not None:
        xt = np.arange(len(tecr))
        axes[1].bar(xt - 0.18, tecr["ec4_p1"], width=0.36, label="EC4 P@1", color="#3b6fb6")
        axes[1].bar(xt + 0.18, tecr["ec4_mrr"], width=0.36, label="EC4 MRR", color="#c94c4c")
        axes[1].set_xticks(xt)
        axes[1].set_xticklabels([labels[m] for m in tecr["method"]], rotation=22, ha="right")
        axes[1].set_ylim(0, 0.72)
        axes[1].set_title("B. External TECRDB (n=202)", fontweight="bold")
        axes[1].legend(frameon=False, loc="upper left", ncol=2)
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].spines["top"].set_visible(False)
        axes[1].spines["right"].set_visible(False)

    # Panel C: Per-EC1 breakdown
    ec1s = sorted(ec1["ec1"].astype(str).unique())
    x2 = np.arange(len(ec1s))
    w2 = 0.26
    for off, m, col, lbl in [
        (-w2, "1_raw_drfp", "#9bb7d4", "Raw DRFP"),
        (0.0, "3_raw_rxnfp", "#4c78a8", "RXNFP"),
        (w2, "6_full_pipeline_combined", "#c94c4c", "Full Pipeline"),
    ]:
        vals = [
            float(ec1[(ec1["ec1"].astype(str) == e) & (ec1["method"] == m)]["ec4_p1"].iloc[0])
            for e in ec1s
        ]
        axes[2].bar(x2 + off, vals, width=w2, label=lbl, color=col)
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels([ec1_names.get(e, f"EC {e}") for e in ec1s])
    axes[2].set_ylim(0, 0.88)
    axes[2].set_ylabel("EC4 Precision@1")
    axes[2].set_title("C. Generalizability Across EC 1–6", fontweight="bold")
    axes[2].legend(frameon=False, loc="upper center", ncol=3)
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig3_selenzyme(sel_tsv: Path, out_png: Path) -> None:
    if not sel_tsv.is_file():
        return
    df = pd.read_csv(sel_tsv, sep="\t")
    pretty = {
        "EC1_ketoreductase": "EC 1.1.1\nKetoreductase",
        "EC2_transaminase": "EC 2.6.1\nTransaminase",
        "EC2_o_methyltransferase": "EC 2.1.1\nO-Methyltransf.",
        "EC3_esterase": "EC 3.1.1\nEsterase",
        "EC4_decarboxylase": "EC 4.1.1\nDecarboxylase",
        "EC5_racemase": "EC 5.1.1\nRacemase",
        "EC6_acyl_coa_ligase": "EC 6.2.1\nAcyl-CoA Lig.",
        "EC6_amide_ligase": "EC 6.3.*\nAmide Ligase",
    }
    labels = [pretty.get(c, c) for c in df["case_id"]]
    y = np.arange(len(df))

    # Reciprocal Rank (1/rank, 0 if missed) — higher is better
    ed_rr = [1.0 / r if pd.notna(r) and r > 0 else 0.0 for r in df["ed_best_rank"]]
    sel_rr = [1.0 / r if pd.notna(r) and r > 0 else 0.0 for r in df["selenzyme_best_rank"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    h = 0.36
    ax1.barh(y - h / 2, ed_rr, height=h, color="#c94c4c", label="enzyme_discovery (Ours)")
    ax1.barh(y + h / 2, sel_rr, height=h, color="#4c78a8", label="Selenzyme")
    for i, (er, sr, erank, srank) in enumerate(zip(ed_rr, sel_rr, df["ed_best_rank"], df["selenzyme_best_rank"])):
        elbl = f"#{int(erank)}" if pd.notna(erank) else "Miss"
        slbl = f"#{int(srank)}" if pd.notna(srank) else "Miss (0/10)"
        ax1.text(er + 0.02, i - h / 2, elbl, va="center", fontsize=8.0, color="#8f2424", fontweight="bold")
        ax1.text(sr + 0.02, i + h / 2, slbl, va="center", fontsize=8.0, color="#2c4d75")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.28)
    ax1.set_xlabel("Reciprocal Rank of First Correct EC Sub-Subclass (1 / Rank)")
    ax1.set_title("A. Non-Native Multi-Family Retrieval (EC 1–6)", fontweight="bold", pad=22)
    ax1.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax1.grid(axis="x", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Query latency comparison
    ax2.barh(y - h / 2, df["ed_sec"], height=h, color="#c94c4c", label="enzyme_discovery (mean 1.0s)")
    ax2.barh(y + h / 2, df["selenzyme_sec"], height=h, color="#4c78a8", label="Selenzyme (mean 14.5s)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in labels])
    ax2.invert_yaxis()
    ax2.set_xlabel("Query Latency (seconds)")
    ax2.set_title("B. Runtime Comparison (~14x Faster)", fontweight="bold", pad=22)
    ax2.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)


def make_fig4_ec_free(pfam_tsv: Path, noec_tsv: Path, wetlab_tsv: Path, out_png: Path) -> None:
    if not (pfam_tsv.is_file() and noec_tsv.is_file()):
        return
    df_all = pd.read_csv(pfam_tsv, sep="\t")
    df_noec = pd.read_csv(noec_tsv, sep="\t")
    df_wet = pd.read_csv(wetlab_tsv, sep="\t") if wetlab_tsv.is_file() else None

    labels = {
        "1_raw_drfp": "Raw DRFP",
        "2_raw_ecfp4_diff": "ECFP4-diff",
        "3_raw_rxnfp": "RXNFP",
        "4_stage1_fg_drfp": "+Stage-1 FG",
        "5_stage1_fg_ec_stripped_drfp": "+FG+Coupling\n+Strip DRFP",
        "6_full_pipeline_combined": "Full Pipeline",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), gridspec_kw={"width_ratios": [1.1, 1.1, 0.95]})

    # Panel A: All Rhea -> Swiss-Prot Pfam (n=800)
    x = np.arange(len(df_all))
    w = 0.26
    axes[0].bar(x - w, df_all["pfam_p1"], width=w, label="Pfam P@1", color="#3b6fb6")
    axes[0].bar(x, df_all["pfam_mrr"], width=w, label="Pfam MRR", color="#7aa6d6")
    axes[0].bar(x + w, df_all["sprot_hit5"], width=w, label="Swiss-Prot Hit@5", color="#c94c4c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels[m] for m in df_all["method"]], rotation=22, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("EC-Free Protein Retrieval Score")
    axes[0].set_title("A. EC-Free Rhea -> Pfam / Swiss-Prot (n=800)", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper center", ncol=3)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel B: EC-Unannotated ModelSEED Subset (n=300, NO EC in ModelSEED)
    x2 = np.arange(len(df_noec))
    axes[1].bar(x2 - w, df_noec["pfam_p1"], width=w, label="Pfam P@1", color="#3b6fb6")
    axes[1].bar(x2, df_noec["pfam_p5"], width=w, label="Pfam P@5", color="#7aa6d6")
    axes[1].bar(x2 + w, df_noec["sprot_hit5"], width=w, label="Swiss-Prot Hit@5", color="#c94c4c")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([labels[m] for m in df_noec["method"]], rotation=22, ha="right")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("B. EC-Unannotated Reactions Only (n=300)", fontweight="bold")
    axes[1].legend(frameon=False, loc="upper center", ncol=3)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel C: Wet-Lab Non-Native Biocatalysis Panel (n=12, Pfam MRR & Rank #1 count)
    if df_wet is not None:
        ed_rr = df_wet["ed_best_rank"].apply(lambda r: 1.0 / r if pd.notna(r) else 0.0)
        raw_rr = df_wet["raw_drfp_best_rank"].apply(lambda r: 1.0 / r if pd.notna(r) else 0.0)
        ed_top1 = float((df_wet["ed_best_rank"] == 1).mean())
        raw_top1 = float((df_wet["raw_drfp_best_rank"] == 1).mean())
        ed_top5 = float((df_wet["ed_best_rank"] <= 5).mean())
        raw_top5 = float((df_wet["raw_drfp_best_rank"] <= 5).mean())

        metrics = ["Pfam\nRank #1", "Pfam\nHit@5", "Pfam\nMRR"]
        xm = np.arange(len(metrics))
        wm = 0.34
        v_raw = [raw_top1, raw_top5, float(raw_rr.mean())]
        v_ed = [ed_top1, ed_top5, float(ed_rr.mean())]
        axes[2].bar(xm - wm / 2, v_raw, width=wm, label="Raw DRFP", color="#7aa6d6")
        axes[2].bar(xm + wm / 2, v_ed, width=wm, label="enzyme_discovery", color="#c94c4c")
        for i, (vr, ve) in enumerate(zip(v_raw, v_ed)):
            axes[2].text(i - wm / 2, vr + 0.02, f"{vr:.2f}", ha="center", va="bottom", fontsize=7.5)
            axes[2].text(i + wm / 2, ve + 0.02, f"{ve:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        axes[2].set_xticks(xm)
        axes[2].set_xticklabels(metrics)
        axes[2].set_ylim(0, 0.85)
        axes[2].set_title("C. Wet-Lab Non-Native Panel (n=12)", fontweight="bold")
        axes[2].legend(frameon=False, loc="upper left")
        axes[2].grid(axis="y", alpha=0.25)
        axes[2].spines["top"].set_visible(False)
        axes[2].spines["right"].set_visible(False)

    fig.suptitle(
        "Tier-2 EC-Free Validation: Direct Protein-Family (Pfam) & Swiss-Prot Enzyme Retrieval",
        fontsize=11.5, fontweight="bold", y=1.02,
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
    print("Generated publication figures in", FIG_DIR)


if __name__ == "__main__":
    main()
