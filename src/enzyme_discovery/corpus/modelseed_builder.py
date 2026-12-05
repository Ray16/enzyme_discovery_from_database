"""Build a canonical reaction SMILES corpus directly from ModelSEEDDatabase/Biochemistry."""

from __future__ import annotations

import collections
import csv
import glob
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

# ModelSEED omits a SMILES for FAD (cpd00015); supply canonical oxidised isoalloxazine.
_EXTRA_COMPOUND_SMILES = {
    "cpd00015": (
        "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)"
        "OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)c2cc1C"
    ),
}
PROTON_IDS = frozenset({"cpd00067"})


def _expand_stoichiometry(
    terms: list[tuple[float, str]],
    cpd_smiles: dict[str, str],
    max_stoich_repeat: int,
    stats: collections.Counter,
) -> tuple[list[str], list[str], bool]:
    """Expand integer coefficients while retaining the first skipped-reason count."""
    lhs: list[str] = []
    rhs: list[str] = []
    bad = False
    for coeff, cid in terms:
        if cid in PROTON_IDS:
            continue
        smi = cpd_smiles.get(cid)
        if not smi:
            stats["skipped_missing_smiles"] += 1
            bad = True
            break
        mag = abs(coeff)
        if (
            abs(mag - round(mag)) > 1e-6
            or round(mag) < 1
            or round(mag) > max_stoich_repeat
        ):
            stats["skipped_nonint_stoich"] += 1
            bad = True
            break
        count = int(round(mag))
        if coeff < 0:
            lhs.extend([smi] * count)
        else:
            rhs.extend([smi] * count)
    if bad or not lhs or not rhs:
        if not bad:
            stats["skipped_empty_side"] += 1
        return lhs, rhs, True
    return lhs, rhs, False


def _load_compound_smiles(cpd_files: list[str]) -> dict[str, str]:
    """Load compounds in file order while retaining explicit overrides and first matches."""
    cpd_smiles: dict[str, str] = dict(_EXTRA_COMPOUND_SMILES)
    for f in cpd_files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                cid = (r.get("id") or "").strip()
                smi = (r.get("smiles") or "").strip()
                if cid and smi and smi.lower() != "null" and cid not in cpd_smiles:
                    cpd_smiles[cid] = smi
    return cpd_smiles


def default_modelseed_dir() -> Path:
    env = os.environ.get("MODELSEED_BIOCHEM_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "ModelSEEDDatabase" / "Biochemistry"
        if cand.is_dir():
            return cand
    return Path("ModelSEEDDatabase/Biochemistry")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_stoichiometry(stoich: str) -> list[tuple[float, str]] | None:
    if not stoich or stoich == "null":
        return None
    terms: list[tuple[float, str]] = []
    for raw in stoich.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split(":")
        if len(parts) < 2:
            return None
        try:
            coeff = float(parts[0])
        except ValueError:
            return None
        cid = parts[1].strip()
        if not cid or coeff == 0.0:
            continue
        terms.append((coeff, cid))
    return terms or None


def build_modelseed_corpus(
    modelseed_dir: Path | str | None = None,
    out_tsv: Path | str = Path("data/modelseed_reactions.tsv"),
    include_obsolete: bool = False,
    include_transport: bool = False,
    max_stoich_repeat: int = 20,
) -> dict:
    """Assemble `modelseed_reactions.tsv` + `corpus_manifest.json` from raw ModelSEED TSVs."""
    db_dir = Path(modelseed_dir) if modelseed_dir else default_modelseed_dir()
    out_path = Path(out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cpd_files = sorted(glob.glob(str(db_dir / "compound_*.tsv")))
    rxn_files = sorted(glob.glob(str(db_dir / "reaction_*.tsv")))
    if not cpd_files or not rxn_files:
        raise FileNotFoundError(
            f"Expected compound_*.tsv and reaction_*.tsv in {db_dir}"
        )

    cpd_smiles = _load_compound_smiles(cpd_files)

    stats = collections.Counter()
    rows = []
    seen_ids: set[str] = set()

    for f in rxn_files:
        fname = os.path.basename(f)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                rid = (r.get("id") or "").strip()
                if not rid or rid in seen_ids:
                    continue
                seen_ids.add(rid)
                stats["total_raw"] += 1

                if not include_obsolete and (r.get("is_obsolete") or "").strip() == "1":
                    stats["skipped_obsolete"] += 1
                    continue
                is_tr = (r.get("is_transport") or "").strip() == "1"
                if not include_transport and is_tr:
                    stats["skipped_transport"] += 1
                    continue

                terms = _parse_stoichiometry(r.get("stoichiometry") or "")
                if not terms:
                    stats["skipped_no_stoich"] += 1
                    continue

                lhs, rhs, bad = _expand_stoichiometry(
                    terms=terms,
                    cpd_smiles=cpd_smiles,
                    max_stoich_repeat=max_stoich_repeat,
                    stats=stats,
                )
                if bad:
                    continue

                rxn_smiles = ".".join(lhs) + ">>" + ".".join(rhs)
                ec_raw = (r.get("ec_numbers") or "").strip()
                if ec_raw.lower() == "null":
                    ec_raw = ""
                rows.append(
                    {
                        "rxn_id": rid,
                        "rxn_smiles": rxn_smiles,
                        "ec": ec_raw,
                        "name": (r.get("name") or "").strip(),
                        "definition": (r.get("definition") or "").strip(),
                        "aliases": (r.get("aliases") or "").strip(),
                        "status": (r.get("status") or "").strip(),
                        "is_transport": int(is_tr),
                        "source_file": fname,
                    }
                )
                stats["assembled"] += 1

    rows.sort(key=lambda x: x["rxn_id"])
    fieldnames = [
        "rxn_id",
        "rxn_smiles",
        "ec",
        "name",
        "definition",
        "aliases",
        "status",
        "is_transport",
        "source_file",
    ]
    tmp_path = out_path.with_suffix(".tmp.tsv")
    with tmp_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_path, out_path)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "modelseed_dir": str(db_dir.resolve()),
        "n_compound_files": len(cpd_files),
        "n_reaction_files": len(rxn_files),
        "n_compounds_with_smiles": len(cpd_smiles),
        "counts": dict(stats),
        "output_tsv": str(out_path.resolve()),
        "output_sha256": _sha256_file(out_path),
    }
    manifest_path = out_path.with_name("corpus_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
