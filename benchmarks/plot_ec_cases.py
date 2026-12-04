#!/usr/bin/env python
"""Per-case report figures: Horizyn-1 vs. unified Boltz-2 structural reranking.

Each EC benchmark figure has
  A. 2D landscape: catalytic distance (x) vs. Boltz-2 pair ipTM (y), actives vs. inactives
  B. Head-to-head bars: mean per-reaction AUROC, Precision@5, Hit@5
Inputs are the current, checked-in score snapshots in benchmarks/report_data.
Pocket PAE proxy is a custom mean TM-like PAE transform, not published ipSAE.
Confidence metrics are not calibrated thermodynamic binding measurements.
The EC 6 case (adipic acid + cadaverine) is a qualitative shortlist (no activity labels).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benchmarks/report_data"


def pareto_rank_candidates(records, *, iptm_key="mean_pair_iptm",
                           dist_key="median_cat_dist", gate_key="confidence_gate_pass"):
    """Non-dominated fronts; average percentile ranks break ties without using labels."""
    df = pd.DataFrame(records)
    strength = df[iptm_key].astype(float)
    proximity = -df[dist_key].astype(float)
    tie = strength.rank(method="average", pct=True) + proximity.rank(method="average", pct=True)
    layers = np.zeros(len(df), dtype=int)
    layer = 0
    for flag in (True, False):
        remaining = set(np.flatnonzero(df[gate_key].astype(bool).to_numpy() == flag))
        while remaining:
            front = [i for i in remaining if not any(
                strength.iloc[j] >= strength.iloc[i] and proximity.iloc[j] >= proximity.iloc[i]
                and (strength.iloc[j] > strength.iloc[i] or proximity.iloc[j] > proximity.iloc[i])
                for j in remaining if j != i)]
            layers[front] = layer
            remaining.difference_update(front)
            layer += 1
    df["pareto_score"] = -10.0 * layers + tie.to_numpy()
    return df.sort_values(["pareto_score", "accession"], ascending=[False, True]).to_dict("records")


OUT_DIR = ROOT / "benchmarks/outputs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
})

METHODS = [  # label, column, negate
    ("Horizyn-1", "horizyn_score", False),
    ("Boltz-2\npair ipTM", "mean_pair_iptm", False),
    ("Pocket PAE\nproxy", "mean_pocket_ipsae", False),
    ("Confidence\ncomposite", "mean_binding_score", False),
    ("−Catalytic\ndistance", "median_cat_dist", True),
    ("Pareto\nfusion", "pareto_score", False),
]


def _eval_methods(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby("query_id"):
        recs = g.to_dict("records")
        for r in recs:
            r["_gate"] = True
        parts.append(pd.DataFrame(pareto_rank_candidates(
            recs, iptm_key="mean_binding_score", dist_key="median_cat_dist", gate_key="_gate")))
    dfp = pd.concat(parts, ignore_index=True)

    rows = []
    for label, col, negate in METHODS:
        aurocs, prec5s, hit5s = [], [], []
        for _, g in dfp.groupby("query_id"):
            y = (g["activity_state"] == "active").astype(int)
            sc = -g[col].astype(float) if negate else g[col].astype(float)
            if y.nunique() == 2:
                aurocs.append(float(roc_auc_score(y, sc)))
            # Expected metrics under random ordering within a score tie at rank 5.
            cutoff = sc.nlargest(5).iloc[-1]
            above, tied = y[sc > cutoff], y[sc == cutoff]
            slots = 5 - len(above)
            p5 = (above.sum() + slots * tied.mean()) / 5
            h5 = 1.0 if above.sum() else 1.0 - (
                math.comb(int((tied == 0).sum()), slots) / math.comb(len(tied), slots)
                if (tied == 0).sum() >= slots else 0.0)
            prec5s.append(float(p5))
            hit5s.append(float(h5))
        rows.append({"method": label, "auroc": float(np.mean(aurocs)),
                     "prec5": float(np.mean(prec5s)), "hit5": float(np.mean(hit5s))})
    return pd.DataFrame(rows)


def _plot_bar_panel(ax, res_df: pd.DataFrame, title: str) -> None:
    x = np.arange(len(res_df))
    w = 0.26
    b1 = ax.bar(x - w, res_df["auroc"], width=w, color="#2B6CB0", label="Mean per-reaction AUROC", edgecolor="white")
    b2 = ax.bar(x, res_df["prec5"], width=w, color="#DD6B20", label="Prec@5", edgecolor="white")
    b3 = ax.bar(x + w, res_df["hit5"], width=w, color="#009E73", label="Hit@5", edgecolor="white")
    for bars, col in ((b1, "#1A365D"), (b2, "#9C4221"), (b3, "#22543D")):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.0, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(res_df["method"], fontsize=9)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=10.8, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", fontsize=8.4, ncol=3)


def plot_case3() -> Path:
    c3 = pd.read_csv(DATA_DIR / "adipic_cadaverine_ranked.tsv", sep="\t")
    ranked = pd.DataFrame(pareto_rank_candidates(c3.to_dict("records")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})
    plt.subplots_adjust(wspace=0.58)

    # Panel A: 2D landscape
    ax1.axvspan(2.5, 4.8, ymin=(0.35 - 0.15) / (0.78 - 0.15), ymax=1.0, color="#C6F6D5", alpha=0.45, zorder=0)
    x = c3["median_cat_dist"].clip(upper=10.0).values
    y = c3["mean_pair_iptm"].values
    gate = c3["confidence_gate_pass"].astype(bool).values
    sc = ax1.scatter(x[gate], y[gate], c=c3.loc[gate, "nac_pass_rate"] * 100, cmap="viridis", vmin=0, vmax=100,
                     s=105, edgecolors="#1A202C", linewidths=0.9, zorder=4, label="Gate pass (≥0.35)")
    ax1.scatter(x[~gate], y[~gate], c="#A0AEC0", marker="X", s=105, edgecolors="#4A5568", linewidths=0.8,
                zorder=3, label="Low-confidence pose (<0.35)")
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02, fraction=0.045)
    cbar.set_label("Five-sample NAC pass rate (%)", fontsize=8.5)
    for acc, (txt, (tx, ty)) in {
        "Q8TUC0": ("PylC (Q8TUC0)\n100% NAC", (5.1, 0.67)),
        "Q8PWY3": ("PylC (Q8PWY3)\n106.9° BD", (5.5, 0.58)),
        "A0A2U3Z618": ("Carnosine syn.", (5.2, 0.48)),
        "A2SAF0": ("PanC (separated\ncadaverine 10.4 Å)", (6.1, 0.39)),
        "A0A6P3H286": ("Low-confidence pose\n(rejected by gate)", (5.3, 0.22)),
    }.items():
        sub = c3[c3["accession"] == acc]
        if sub.empty:
            continue
        r = sub.iloc[0]
        ax1.annotate(
            txt, xy=(min(float(r["median_cat_dist"]), 10.0), float(r["mean_pair_iptm"])), xytext=(tx, ty),
            fontsize=7.8, fontweight="bold" if acc in ("Q8TUC0", "Q8PWY3") else "normal",
            arrowprops={"arrowstyle": "->", "color": "#4A5568", "lw": 0.75},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#CBD5E0", "alpha": 0.92}, zorder=6,
        )
    ax1.set_xlim(2.5, 10.4)
    ax1.set_ylim(0.15, 0.78)
    ax1.set_xlabel("Ternary Catalytic Bottleneck Dist (Å, 5-sample median, cap 10)")
    ax1.set_ylabel("Boltz-2 pair ipTM [protein, substrate]")
    ax1.set_title("A. Unvalidated ternary landscape (Adipate²⁻ + Cadaverine²⁺ + ATP + 2Mg²⁺)", fontsize=10.3, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right", fontsize=8.0)

    # Panel B: Top-10 ranked shortlist bar chart
    top = ranked.head(10).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top))
    _SHORT_FAMILY = {
        "3-methyl-D-ornithine--L-lysine ligase": "PylC",
        "Carnosine synthase 1": "Carnosine syn.",
        "Pantothenate synthetase": "PanC",
        "Indoleacetate--lysine synthetase": "IaaL",
        "Spermidine-citrate ligase": "Spd-citrate lig.",
        "Gamma-glutamylpolyamine synthetase GlnA2": "GlnA2",
        "Gamma-glutamylpolyamine synthetase GlnA3": "GlnA3",
        "Gamma-glutamylputrescine synthetase PuuA": "PuuA",
    }
    short_names = [f"{r.accession} ({_SHORT_FAMILY.get(str(r.protein_name), str(r.protein_name)[:16])})" for r in top.itertuples(index=False)]
    colors = ["#0072B2" if g else "#CBD5E0" for g in top["confidence_gate_pass"]]
    ax2.barh(y_pos, top["mean_pair_iptm"], height=0.62, color=colors, edgecolor="#1A202C", linewidth=0.6)
    for i, r in enumerate(top.itertuples(index=False)):
        ax2.text(
            r.mean_pair_iptm + 0.015, i,
            f"NAC {int(round(r.nac_pass_rate * 100))}% | {r.median_cat_dist:.1f} Å",
            va="center", ha="left", fontsize=8.0, fontweight="bold" if r.accession in ("Q8TUC0", "Q8PWY3") else "normal",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_names, fontsize=8.0)
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("Boltz-2 pair ipTM [protein, substrate]")
    ax2.set_title("B. Top-10 Prospective Shortlist (Exploratory Pareto Ranking)", fontsize=10.3, fontweight="bold")

    fig.suptitle("Case 3: Adipic Acid + Cadaverine (Prospective Amide Ligation; Modeling Audit Unresolved)", fontsize=12.5, fontweight="bold", y=1.00)
    out = FIG_DIR / "fig_case3_adipic_cadaverine.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _plot_ec_case(tsv_path: Path, out_path: Path, *, suptitle: str, left_title: str,
                  xlabel: str, dist_cutoff: float, x_cap: float = 10.0) -> Path:
    df = pd.read_csv(tsv_path, sep="\t")
    res = _eval_methods(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.1), gridspec_kw={"width_ratios": [1, 1.55]}, dpi=300)
    plt.subplots_adjust(wspace=0.24, bottom=0.20, top=0.85)

    y_min = max(0.0, float(df["mean_pair_iptm"].min()) - 0.05)
    y_max = min(1.02, float(df["mean_pair_iptm"].max()) + 0.06)
    x_min = max(0.0, float(df["median_cat_dist"].min()) - 0.3)

    is_act = df["activity_state"] == "active"
    x = df["median_cat_dist"].clip(upper=x_cap).values
    y = df["mean_pair_iptm"].values
    ax1.scatter(x[~is_act], y[~is_act], c="#D55E00", alpha=0.55, s=42, edgecolors="white", linewidths=0.5,
                label=f"Inactive (n={(~is_act).sum()})", zorder=3)
    ax1.scatter(x[is_act], y[is_act], c="#0072B2", alpha=0.90, s=58, edgecolors="#1A202C", linewidths=0.7,
                label=f"Active (n={is_act.sum()})", zorder=4)
    ax1.set_xlim(x_min, x_cap + 0.35)
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Boltz-2 pair ipTM [protein, substrate]")
    ax1.set_title(left_title, fontsize=10.5, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", fontsize=8.2)

    n_q = df["query_id"].nunique()
    _plot_bar_panel(ax2, res, f"B. Comparison ({n_q} reactions, {len(df)} complexes)")
    fig.suptitle(suptitle + "\nExploratory — modeling audit unresolved", fontsize=12.5, fontweight="bold", y=1.04)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


EC_CASES = [
    (DATA_DIR / "ec1_halogenase_scores.tsv", "fig_ec1_halogenase.png",
     "EC 1 (Oxidoreductases): Fisher et al. 2019 Flavin-Dependent Halogenases",
     "A. Structural landscape (FAD; any Lys NZ / substrate C)",
     "Minimum Lys NZ → substrate C distance (Å, 5-sample median, cap 10)", 5.5),
    (DATA_DIR / "ec2_glycosyltransferase_scores.tsv", "fig_ec2_glycosyltransferase.png",
     "EC 2 (Transferases): Yang et al. 2018 Plant Glycosyltransferases",
     "A. Structural landscape (UPG; acceptor O/N/S)",
     "Acceptor O/N/S → UDP-Glc C1' Distance (Å, 5-sample median, cap 10)", 4.5),
    (DATA_DIR / "ec3a_phosphatase_scores.tsv", "fig_ec3a_phosphatase.png",
     "EC 3a (Hydrolases): Huang et al. 2015 HAD Phosphatases",
     "A. Structural landscape (Mg²⁺; Asp / substrate P)",
     "Asp OD1/OD2 → Substrate P Distance (Å, 5-sample median, cap 10)", 4.2),
    (DATA_DIR / "ec3b_esterase_scores.tsv", "fig_ec3b_esterase.png",
     "EC 3b (Hydrolases): Martínez-Martínez et al. 2018 Metagenomic Esterases",
     "A. Structural landscape (Ser/Cys / carbonyl C)",
     "Ser OG / Cys SG → Carbonyl C Distance (Å, 5-sample median, cap 10)", 4.0),
    (DATA_DIR / "ec4_terpene_synthase_scores.tsv", "fig_ec4_terpene_synthase.png",
     "EC 4 (Lyases): MARTS-DB Plant Class I Terpene Synthases (GPP / FPP / GGPP)",
     "A. Structural landscape (motif Asp / pyrophosphate P)",
     "DDXXD Asp → Pyrophosphate P Distance (Å, 5-sample median, cap 10)", 5.5),
]


def validate_case(df: pd.DataFrame, expected: int) -> None:
    if len(df) != expected or df.duplicated(["query_id", "accession"]).any():
        raise ValueError("Unexpected candidate count or duplicated enzyme/reaction pairs")
    if not df["activity_state"].isin(["active", "inactive"]).all():
        raise ValueError("Unknown activity label")
    columns = ["horizyn_score", "mean_pair_iptm", "mean_pocket_ipsae",
               "mean_binding_score", "median_cat_dist"]
    if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite score")
    if not df["n_samples"].eq(5).all() or df["median_cat_dist"].ge(99).any():
        raise ValueError("Incomplete ensemble or missing-geometry sentinel")
    for _, group in df.groupby("query_id"):
        if len(group) != 20 or group["activity_state"].nunique() != 2:
            raise ValueError("Expected 20 labeled candidates with both classes per reaction")


def main() -> None:
    summary, details, inputs = [], [], []
    for tsv, name, sup, lt, xl, dc in EC_CASES:
        df = pd.read_csv(tsv, sep="\t")
        validate_case(df, 60 if "ec4_" in name else 100)
        case = tsv.stem.removesuffix("_scores")
        inputs.append({"case": case, "path": str(tsv.relative_to(ROOT)),
                       "sha256": hashlib.sha256(tsv.read_bytes()).hexdigest(),
                       "complexes": len(df), "reactions": df.query_id.nunique(), "samples_per_complex": 5})
        result = _eval_methods(df)
        for (_, row), (_, col, _) in zip(result.iterrows(), METHODS):
            summary.append({"ec_case": case, "n_complexes": len(df), "method": col,
                            "validation_status": "unresolved_modeling_audit",
                            **{key: row[key] for key in ("auroc", "prec5", "hit5")}})
        for query, group in df.groupby("query_id"):
            for (_, row), (_, col, _) in zip(_eval_methods(group).iterrows(), METHODS):
                details.append({"ec_case": case, "query_id": query, "method": col,
                                "validation_status": "unresolved_modeling_audit",
                                **{key: row[key] for key in ("auroc", "prec5", "hit5")}})
        print(_plot_ec_case(tsv, FIG_DIR / name, suptitle=sup, left_title=lt,
                            xlabel=xl, dist_cutoff=dc))
    pd.DataFrame(summary).to_csv(OUT_DIR / "all_ec_vs_horizyn_summary.tsv", sep="\t", index=False, float_format="%.6f")
    pd.DataFrame(details).to_csv(DATA_DIR / "per_reaction_metrics.tsv", sep="\t", index=False, float_format="%.6f")
    (DATA_DIR / "figure_manifest.json").write_text(json.dumps({
        "inputs": inputs, "plot_script": "benchmarks/plot_ec_cases.py",
        "aggregation": "Unweighted mean of within-reaction metrics; expected Precision/Hit@5 for score ties",
        "pareto": "Confidence composite + negative distance; no confidence gate; average percentile tie ranks",
        "pocket_metric": "Custom PAE proxy, not published ipSAE; historical column name mean_pocket_ipsae retained",
        "status": "Not report-ready: reaction errors in EC2/EC4; legacy geometry requires strict-selector rescoring"
    }, indent=2) + "\n")
    print(plot_case3())


if __name__ == "__main__":
    main()
