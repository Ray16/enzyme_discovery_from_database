"""Run the v3 transformation-signature census across a reaction corpus and export SI tables."""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import collections
import csv
import math
import multiprocessing as mp
import re
import time
from pathlib import Path

from enzyme_discovery.chemistry import fg_panel as F

_FEAT_OPTS: dict = {}


def _write_census_signatures(
    out_path: Path, order: list, cls: dict, cid: dict, lab: dict
) -> Path:
    """Write per-class support, EC summaries and example reactions."""
    sig_p = out_path / "transformation_signatures.tsv"
    with sig_p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "class_id",
                "n_reactions",
                "n_tokens",
                "signature",
                "n_with_ec",
                "ec1_counts",
                "top_ec3",
                "top_ec3_frac",
                "cofactor_tags",
                "example_rxn_ids",
            ]
        )
        for k in order:
            members = cls[k]
            ecs = [r["ec"] for r in members if r["ec"]]
            ec1 = collections.Counter(ec_prefix(e, 1) or "?" for e in ecs)
            ec3 = collections.Counter(ec_prefix(e, 3) for e in ecs if ec_prefix(e, 3))
            top3 = ec3.most_common(1)[0] if ec3 else ("", 0)
            tags = collections.Counter(t for r in members for t in r["cofactor"])
            ntok = 0 if k[0][0] == "(empty)" else len(k)
            w.writerow(
                [
                    cid[k],
                    len(members),
                    ntok,
                    lab[k],
                    len(ecs),
                    ";".join(f"{a}:{b}" for a, b in sorted(ec1.items())),
                    top3[0],
                    f"{top3[1] / sum(ec3.values()):.2f}" if ec3 else "",
                    ";".join(f"{a}:{b}" for a, b in tags.most_common(3)),
                    ";".join(sorted(r["rxn_id"] for r in members)[:3]),
                ]
            )
    return sig_p


def _write_census_assignments(
    out_path: Path, out: list[dict], cid: dict, supp: dict, lab: dict, rev: dict
) -> Path:
    """Write assignment records, including the original failure-status rows."""
    assign_p = out_path / "transformation_assignments.tsv"
    with assign_p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "rxn_id",
                "ec",
                "status",
                "class_id",
                "class_support",
                "class_signature",
                "written_opposite_to_label",
                "residual",
                "cofactor_tags",
                "net_delta_db_direction",
                "name",
                "has_wildcard",
                "stripped_rxn_smiles",
                "exact_cofactor_tags",
                "energy_coupling",
            ]
        )
        for r in out:
            if r["status"] != "ok":
                w.writerow(
                    [
                        r["rxn_id"],
                        r["ec"],
                        r["status"],
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        r["name"],
                        r["has_wildcard"],
                        "",
                        "",
                        "",
                    ]
                )
                continue
            w.writerow(
                [
                    r["rxn_id"],
                    r["ec"],
                    "ok",
                    cid[r["key"]],
                    supp[r["key"]],
                    lab[r["key"]],
                    int(r["flipped"] != rev[r["key"]]),
                    r["residual"],
                    _format_signed_counts(r["cofactor"]),
                    _format_signed_counts(r["delta"]),
                    r["name"],
                    r["has_wildcard"],
                    r["stripped_smiles"],
                    _format_signed_counts(r["exact_cofactor"]),
                    r["energy_coupling"],
                ]
            )
    return assign_p


def _classify_census_rows(
    rows: list[tuple[str, str, str, str]],
    feats: dict,
    cof_table: dict,
    wildcard: str,
    keep_stoichiometry: bool,
) -> list[dict]:
    """Classify each reaction and assign its folded-signature key."""
    out = []
    status_n = collections.Counter()
    cof_tag_n = collections.Counter()
    for rid, smi, ec, name in rows:
        res = (
            F.assemble(smi, feats, cof_table, wildcard=wildcard)
            if ">>" in smi
            else F.RxnResult("no_arrow")
        )
        status_n[res.status] += 1
        rec = {
            "rxn_id": rid,
            "ec": ec,
            "name": name,
            "status": res.status,
            "residual": res.residual,
            "delta": res.delta,
            "cofactor": res.cofactor,
            "exact_cofactor": res.exact_cofactor,
            "energy_coupling": res.energy_coupling,
            "has_wildcard": int(res.has_wildcard),
            "stripped_smiles": res.stripped_smiles,
        }
        if res.status == "ok":
            raw = F.signature(res.delta, keep_stoichiometry=keep_stoichiometry)
            fsig, flipped = F.fold(raw)
            rec.update(
                raw=raw, fsig=fsig, flipped=flipped, key=class_key(fsig, res.residual)
            )
            for k in res.cofactor:
                cof_tag_n[k] += 1
        out.append(rec)
    return out


def _format_signed_counts(counts: dict[str, int]) -> str:
    """Format nonzero signed counts in their stable token order."""
    return ";".join(f"{token}:{count:+d}" for token, count in sorted(counts.items()))


def _read_census_reactions(corpus_tsv: Path | str) -> list[tuple[str, str, str, str]]:
    """Read corpus entries with the existing EC-number fallback."""
    rows = []
    with open(corpus_tsv, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(
                (
                    r.get("rxn_id", ""),
                    r.get("rxn_smiles", "") or "",
                    first_ec(r.get("ec", "")) or first_ec(r.get("ec_all", "")),
                    r.get("name", ""),
                )
            )
    return rows


def _feat_worker(smi: str):
    return smi, F.featurize_species(smi, **_FEAT_OPTS)


def first_ec(ec_field: str) -> str:
    for tok in re.split(r"[|;,\s{}\[\]'\"]+", ec_field or ""):
        if re.match(r"^\d+(\.[\d\-n]+){0,3}$", tok):
            return tok
    return ""


def ec_prefix(ec: str, depth: int) -> str:
    parts = ec.split(".")
    if len(parts) < depth or any(p in ("-", "") for p in parts[:depth]):
        return ""
    return ".".join(parts[:depth])


def _entropy(counter: collections.Counter) -> float:
    n = sum(counter.values())
    return -sum(v / n * math.log(v / n) for v in counter.values() if v)


def _cond_entropy(pairs) -> float:
    by_b = collections.defaultdict(collections.Counter)
    for a, b in pairs:
        by_b[b][a] += 1
    n = len(pairs)
    return sum(sum(c.values()) / n * _entropy(c) for c in by_b.values())


def agreement(pairs) -> tuple[float, float, float, float]:
    if not pairs:
        return (float("nan"),) * 4
    ha = _entropy(collections.Counter(a for a, _ in pairs))
    hb = _entropy(collections.Counter(b for _, b in pairs))
    h = 1 - _cond_entropy(pairs) / ha if ha else 1.0
    c = 1 - _cond_entropy([(b, a) for a, b in pairs]) / hb if hb else 1.0
    v = 2 * h * c / (h + c) if h + c else 0.0
    by_b = collections.defaultdict(collections.Counter)
    for a, b in pairs:
        by_b[b][a] += 1
    pur = sum(cc.most_common(1)[0][1] for cc in by_b.values()) / len(pairs)
    return h, c, v, pur


def class_key(fsig, residual: str):
    return fsig if fsig else (("(empty)", residual or "?"),)


def class_label(key, reverse: bool = False) -> str:
    if key and key[0][0] == "(empty)":
        return f"(no FG change: {key[0][1]})"
    if reverse:
        key = tuple(sorted((n, -v) for n, v in key))
    return F.label(key)


def export_si_tables(outdir: Path | str) -> dict[str, str]:
    """Export publication-ready Supporting Information TSV tables from fg_panel."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    smarts_p = out / "si_smarts_panel.tsv"
    with smarts_p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["group_name", "smarts", "anchor_indices", "description"])
        for n, s, a, d in F.PANEL:
            w.writerow([n, s, ",".join(map(str, a)), d])
        for n, d in F.SKELETON:
            w.writerow([n, "(computed)", "", d])

    inorg_p = out / "si_inorganic_tokens.tsv"
    with inorg_p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["token", "canonical_smiles", "inchikey14"])
        for name, smi in sorted(F._INORGANIC_SMILES.items()):
            w.writerow([f"sp:{name}", F._canon_neutral(smi), F._inorg_key14(smi)])

    cof_p = out / "si_cofactor_table.tsv"
    with cof_p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["compound_id", "role", "family", "level"])
        for cid, (role, fam, lvl) in sorted(F.COFACTOR_IDS.items()):
            w.writerow([cid, role, fam, lvl])

    return {
        "smarts_panel": str(smarts_p),
        "inorganic_tokens": str(inorg_p),
        "cofactor_table": str(cof_p),
    }


def run_census(
    corpus_tsv: Path | str,
    outdir: Path | str,
    compound_db: Path | str | None = None,
    workers: int = 8,
    tautomer: bool = False,
    wildcard: str = "balanced_methyl",
    keep_stoichiometry: bool = False,
    min_support: int = 5,
) -> dict:
    """Classify all reactions in `corpus_tsv` and write assignments, signatures, and summary."""
    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(workers), os.cpu_count() or 1))
    t0 = time.time()

    rows = _read_census_reactions(corpus_tsv)

    species = sorted(
        {
            s
            for _, smi, _, _ in rows
            if ">>" in smi
            for s in smi.replace(">>", ".").split(".")
            if s
        }
    )
    cof_table = F.load_cofactor_table(str(compound_db) if compound_db else None)

    _FEAT_OPTS.clear()
    _FEAT_OPTS.update(tautomer=tautomer, wildcard=wildcard)
    feats: dict = {}
    if workers == 1:
        for s in species:
            feats[s] = F.featurize_species(s, **_FEAT_OPTS)
    else:
        with mp.get_context("fork").Pool(workers) as pool:
            for s, rec in pool.imap(_feat_worker, species, chunksize=32):
                feats[s] = rec

    out = _classify_census_rows(
        rows=rows,
        feats=feats,
        cof_table=cof_table,
        wildcard=wildcard,
        keep_stoichiometry=keep_stoichiometry,
    )

    ok = [r for r in out if r["status"] == "ok"]
    cls = collections.defaultdict(list)
    for r in ok:
        cls[r["key"]].append(r)
    order = sorted(cls, key=lambda k: (-len(cls[k]), class_label(k)))
    cid = {k: f"T{i:05d}" for i, k in enumerate(order, 1)}
    supp = {k: len(v) for k, v in cls.items()}
    rev = {k: sum(r["flipped"] for r in v) * 2 > len(v) for k, v in cls.items()}
    lab = {k: class_label(k, rev[k]) for k in cls}

    assign_p = _write_census_assignments(
        out_path=out_path, out=out, cid=cid, supp=supp, lab=lab, rev=rev
    )

    sig_p = _write_census_signatures(
        out_path=out_path, order=order, cls=cls, cid=cid, lab=lab
    )

    ec3_pairs = [(ec_prefix(r["ec"], 3), r["key"]) for r in ok if ec_prefix(r["ec"], 3)]
    h3, c3, v3, p3 = agreement(ec3_pairs)
    si_paths = export_si_tables(out_path / "si_tables")
    return {
        "n_total": len(rows),
        "n_classified": len(ok),
        "n_exact": sum(1 for r in ok if not r["has_wildcard"]),
        "n_wildcard": sum(1 for r in ok if r["has_wildcard"]),
        "n_classes": len(order),
        "n_classes_ge_min_support": sum(1 for v in supp.values() if v >= min_support),
        "ec3_n": len(ec3_pairs),
        "ec3_homogeneity": round(h3, 4),
        "ec3_completeness": round(c3, 4),
        "ec3_purity": round(p3, 4),
        "energy_coupling": dict(collections.Counter(r["energy_coupling"] for r in ok)),
        "elapsed_sec": round(time.time() - t0, 2),
        "assignments_tsv": str(assign_p),
        "signatures_tsv": str(sig_p),
        "si_tables": si_paths,
    }
