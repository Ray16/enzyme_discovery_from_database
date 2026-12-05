#!/usr/bin/env python
"""Build the indexed SQLite database and direction-canonicalised fingerprint store.

Reads the existing ModelSEED transformation census outputs (leaving all census
files untouched) and produces:
  - transformation_search.db   (SQLite with indexed transformation/reaction/token/cofactor tables)
  - fingerprints.npz           (direction-canonicalised DRFP packed bits, L2-normalised
                                ECFP4-diff + raw norms, and aligned RXNFP embeddings when available)
"""

from __future__ import annotations

import os

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import re
import multiprocessing as mp
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

from enzyme_discovery.chemistry.curated_labels import get_human_label
from enzyme_discovery.retrieval.fingerprints import (
    FP_DIM,
    PACKED_BYTES,
    canonicalize_direction,
    compute_drfp_packed,
    compute_ecfp4_diff,
)


_SEARCH_SCHEMA_SQL = """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;

            CREATE TABLE transformation_types (
                transformation_id TEXT PRIMARY KEY,
                signature TEXT NOT NULL,
                human_label TEXT NOT NULL,
                n_reactions INTEGER NOT NULL,
                n_tokens INTEGER NOT NULL,
                top_ec3 TEXT,
                top_ec3_frac REAL,
                cofactor_summary TEXT,
                example_rxn_ids TEXT
            );

            CREATE TABLE reactions (
                rxn_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                transformation_id TEXT,
                written_opposite_to_label INTEGER NOT NULL DEFAULT 0,
                residual TEXT,
                cofactor_tags TEXT,
                exact_cofactor_tags TEXT NOT NULL DEFAULT '',
                energy_coupling TEXT NOT NULL DEFAULT '',
                net_delta_db_direction TEXT,
                ec TEXT,
                name TEXT,
                definition TEXT,
                rxn_smiles TEXT,
                canonical_rxn_smiles TEXT,
                stripped_rxn_smiles TEXT NOT NULL DEFAULT '',
                has_wildcard INTEGER NOT NULL DEFAULT 0,
                has_enzyme_xref INTEGER NOT NULL DEFAULT 0,
                fp_idx INTEGER,
                FOREIGN KEY (transformation_id) REFERENCES transformation_types(transformation_id)
            );

            CREATE TABLE transformation_tokens (
                transformation_id TEXT NOT NULL,
                token TEXT NOT NULL,
                sign INTEGER NOT NULL,
                FOREIGN KEY (transformation_id) REFERENCES transformation_types(transformation_id)
            );

            CREATE TABLE reaction_cofactors (
                rxn_id TEXT NOT NULL,
                cofactor_tag TEXT NOT NULL,
                sign INTEGER NOT NULL,
                FOREIGN KEY (rxn_id) REFERENCES reactions(rxn_id)
            );
            """


_SEARCH_INDEX_SQL = """
            CREATE INDEX idx_ttypes_n_reactions ON transformation_types (n_reactions DESC);
            CREATE INDEX idx_ttypes_top_ec3 ON transformation_types (top_ec3);
            CREATE INDEX idx_ttypes_signature ON transformation_types (signature);

            CREATE INDEX idx_rxn_tid ON reactions (transformation_id);
            CREATE INDEX idx_rxn_status ON reactions (status);
            CREATE INDEX idx_rxn_ec ON reactions (ec);
            CREATE INDEX idx_rxn_fp_idx ON reactions (fp_idx);
            CREATE INDEX idx_rxn_wildcard ON reactions (has_wildcard);
            CREATE INDEX idx_rxn_coupling ON reactions (energy_coupling);

            CREATE INDEX idx_tokens_token_sign ON transformation_tokens (token, sign);
            CREATE INDEX idx_tokens_tid ON transformation_tokens (transformation_id);

            CREATE INDEX idx_cofactors_tag ON reaction_cofactors (cofactor_tag);
            CREATE INDEX idx_cofactors_rxn ON reaction_cofactors (rxn_id);
            ANALYZE;
            """


def _write_search_database(
    db_path: Path,
    ttype_rows: list[tuple],
    rxn_rows: list[tuple],
    token_rows: list[tuple],
    cof_rows: list[tuple],
) -> None:
    """Write and atomically replace the indexed search database."""
    # 7. Build SQLite database atomically
    db_tmp = db_path.with_suffix(".tmp.db")
    if db_tmp.exists():
        db_tmp.unlink()
    conn = sqlite3.connect(str(db_tmp))
    try:
        cur = conn.cursor()
        cur.executescript(_SEARCH_SCHEMA_SQL)

        cur.executemany(
            """
            INSERT INTO transformation_types (
                transformation_id, signature, human_label, n_reactions, n_tokens,
                top_ec3, top_ec3_frac, cofactor_summary, example_rxn_ids
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ttype_rows,
        )
        cur.executemany(
            """
            INSERT INTO reactions (
                rxn_id, status, transformation_id, written_opposite_to_label, residual,
                cofactor_tags, exact_cofactor_tags, energy_coupling, net_delta_db_direction,
                ec, name, definition, rxn_smiles, canonical_rxn_smiles,
                stripped_rxn_smiles, has_wildcard, has_enzyme_xref, fp_idx
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rxn_rows,
        )
        cur.executemany(
            "INSERT INTO transformation_tokens (transformation_id, token, sign) VALUES (?, ?, ?)",
            token_rows,
        )
        cur.executemany(
            "INSERT INTO reaction_cofactors (rxn_id, cofactor_tag, sign) VALUES (?, ?, ?)",
            cof_rows,
        )

        cur.executescript(_SEARCH_INDEX_SQL)
        conn.commit()
    finally:
        conn.close()
    os.replace(db_tmp, db_path)


def _load_reaction_assignments(
    assignments_tsv: Path, meta_by_id: dict[str, dict[str, str]]
) -> tuple[list[tuple], list[tuple], list[tuple[int, str, str]], list[str], list[bool]]:
    """Assemble database rows and canonical fingerprint jobs in input order."""
    # 3. Load per-reaction assignments and assign fp_idx to status == 'ok'
    rxn_rows = []
    cof_rows = []
    fp_jobs: list[tuple[int, str, str]] = []
    ok_rxn_ids: list[str] = []
    ok_has_wildcard: list[bool] = []

    with open(assignments_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rid = row["rxn_id"].strip()
            status = row["status"].strip()
            tid = (row.get("class_id") or "").strip() or None
            opp_raw = (row.get("written_opposite_to_label") or "").strip()
            opp = int(opp_raw) if opp_raw else 0
            residual = (row.get("residual") or "").strip()
            cof_tags = (row.get("cofactor_tags") or "").strip()
            exact_cof_tags = (row.get("exact_cofactor_tags") or "").strip()
            energy_coupling = (row.get("energy_coupling") or "").strip()
            net_delta = (row.get("net_delta_db_direction") or "").strip()
            has_wc_raw = (row.get("has_wildcard") or "").strip()
            has_wc = int(has_wc_raw) if has_wc_raw else 0
            stripped_raw = (row.get("stripped_rxn_smiles") or "").strip()
            meta = meta_by_id.get(rid, {})
            ec = (row.get("ec") or "").strip() or meta.get("ec", "")
            name = (row.get("name") or "").strip() or meta.get("name", "")
            definition = meta.get("definition", "")
            rxn_smiles = meta.get("rxn_smiles", "")
            aliases = meta.get("aliases", "")
            has_xref = int(
                bool(re.search(r"\d+\.\d+\.\d+\.\d+", ec))
                or any(tok in aliases for tok in ("Rhea:", "MetaCyc:", "KEGG:"))
            )

            if status == "ok" and rxn_smiles:
                canon_smi = canonicalize_direction(rxn_smiles, opp)
                canon_stripped = (
                    canonicalize_direction(stripped_raw, opp)
                    if stripped_raw
                    else canon_smi
                )
                fp_idx = len(ok_rxn_ids)
                ok_rxn_ids.append(rid)
                ok_has_wildcard.append(bool(has_wc))
                fp_jobs.append((fp_idx, canon_smi, canon_stripped))
            else:
                canon_smi = ""
                canon_stripped = ""
                fp_idx = None

            rxn_rows.append(
                (
                    rid,
                    status,
                    tid,
                    opp,
                    residual,
                    cof_tags,
                    exact_cof_tags,
                    energy_coupling,
                    net_delta,
                    ec,
                    name,
                    definition,
                    rxn_smiles,
                    canon_smi,
                    canon_stripped,
                    has_wc,
                    has_xref,
                    fp_idx,
                )
            )
            for tag, sign in parse_cofactor_tags(cof_tags):
                cof_rows.append((rid, tag, sign))
    return rxn_rows, cof_rows, fp_jobs, ok_rxn_ids, ok_has_wildcard


def _load_transformation_types(signatures_tsv: Path) -> tuple[list[tuple], list[tuple]]:
    """Read transformation rows and their signed functional-group tokens."""
    # 2. Load transformation types
    ttype_rows = []
    token_rows = []
    with open(signatures_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            tid = row["class_id"].strip()
            sig = row["signature"].strip()
            n_rxn = int(row["n_reactions"])
            n_tok = int(row["n_tokens"])
            top_ec3 = (row.get("top_ec3") or "").strip()
            top_ec3_frac = (
                float(row["top_ec3_frac"])
                if (row.get("top_ec3_frac") or "").strip()
                else None
            )
            cof_summary = (row.get("cofactor_tags") or "").strip()
            examples = (row.get("example_rxn_ids") or "").strip()
            human = get_human_label(tid, sig)
            ttype_rows.append(
                (
                    tid,
                    sig,
                    human,
                    n_rxn,
                    n_tok,
                    top_ec3,
                    top_ec3_frac,
                    cof_summary,
                    examples,
                )
            )
            for tok, sign in parse_signature_tokens(sig):
                token_rows.append((tid, tok, sign))
    return ttype_rows, token_rows


def _load_reaction_metadata(scores_tsv: Path) -> dict[str, dict[str, str]]:
    """Read reaction metadata while retaining first-party TSV normalization rules."""
    # 1. Load reaction metadata (rxn_smiles, ec, name, definition) from scores TSV
    meta_by_id: dict[str, dict[str, str]] = {}
    with open(scores_tsv, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rid = row.get("rxn_id", "").strip()
            if rid:
                meta_by_id[rid] = {
                    "rxn_smiles": row.get("rxn_smiles", "") or "",
                    "ec": row.get("ec", "") or "",
                    "name": row.get("name", "") or "",
                    "definition": row.get("definition", "") or "",
                    "aliases": row.get("aliases", "") or "",
                }
    return meta_by_id


def _assign_fingerprint_chunk(
    indices: list[int],
    values: tuple[np.ndarray, ...],
    targets: tuple[np.ndarray, ...],
) -> None:
    """Store a full/stripped fingerprint result in its aligned destination arrays."""
    for target, value in zip(targets, values):
        target[indices] = value


def _fp_chunk_worker(chunk: list[tuple[int, str, str]]):
    """Compute full and cofactor-stripped DRFP + ECFP4-diff for a chunk."""
    idxs = [c[0] for c in chunk]
    full_smis = [c[1] for c in chunk]
    strip_smis = [c[2] for c in chunk]
    drfp_packed, drfp_pop = compute_drfp_packed(full_smis)
    s_drfp_packed, s_drfp_pop = compute_drfp_packed(strip_smis)
    ecfp_units = np.zeros((len(chunk), FP_DIM), dtype=np.float32)
    ecfp_norms = np.zeros((len(chunk),), dtype=np.float32)
    s_ecfp_units = np.zeros((len(chunk), FP_DIM), dtype=np.float32)
    s_ecfp_norms = np.zeros((len(chunk),), dtype=np.float32)
    for i, (smi, ssmi) in enumerate(zip(full_smis, strip_smis)):
        u, n = compute_ecfp4_diff(smi)
        ecfp_units[i] = u
        ecfp_norms[i] = n
        su, sn = compute_ecfp4_diff(ssmi)
        s_ecfp_units[i] = su
        s_ecfp_norms[i] = sn
    return (
        idxs,
        drfp_packed,
        drfp_pop,
        ecfp_units,
        ecfp_norms,
        s_drfp_packed,
        s_drfp_pop,
        s_ecfp_units,
        s_ecfp_norms,
    )


def parse_signature_tokens(signature: str) -> list[tuple[str, int]]:
    """Parse `+amide, -amine_primary, -carboxylic_acid` -> `[('amide', 1), ...]`."""
    sig = (signature or "").strip()
    if not sig or sig.startswith("("):
        return []
    tokens: list[tuple[str, int]] = []
    for part in sig.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok[0] == "+":
            tokens.append((tok[1:], 1))
        elif tok[0] == "-":
            tokens.append((tok[1:], -1))
    return tokens


def parse_cofactor_tags(raw: str) -> list[tuple[str, int]]:
    """Parse `NTP>NMP+PPi:+1;NAD(P)H:-1` -> `[('NTP>NMP+PPi', 1), ('NAD(P)H', -1)]`."""
    raw = (raw or "").strip()
    if not raw:
        return []
    out: list[tuple[str, int]] = []
    for item in raw.split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        tag, val = item.rsplit(":", 1)
        try:
            cnt = int(val)
        except ValueError:
            continue
        if cnt != 0:
            out.append((tag.strip(), 1 if cnt > 0 else -1))
    return out


def load_rxnfp_alignment(
    ok_rxn_ids: list[str],
    parquet_path: Path | None,
    npy_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Align precomputed RXNFP embeddings to `ok_rxn_ids` when files exist."""
    n = len(ok_rxn_ids)
    rxnfp_unit = np.zeros((n, 256), dtype=np.float32)
    rxnfp_mask = np.zeros((n,), dtype=bool)
    if parquet_path is None or npy_path is None:
        return rxnfp_unit, rxnfp_mask
    if not parquet_path.is_file() or not npy_path.is_file():
        return rxnfp_unit, rxnfp_mask
    try:
        import pandas as pd

        df = pd.read_parquet(parquet_path, columns=["rxn_id"])
        emb = np.load(npy_path, mmap_mode="r")
        if len(df) != len(emb):
            print(
                f"WARNING: RXNFP parquet ({len(df)}) != npy ({len(emb)}); skipping RXNFP",
                flush=True,
            )
            return rxnfp_unit, rxnfp_mask
        id_to_row = {rid: i for i, rid in enumerate(df["rxn_id"].tolist())}
        matched_fp_idxs = []
        matched_emb_rows = []
        for fp_idx, rid in enumerate(ok_rxn_ids):
            row = id_to_row.get(rid)
            if row is not None:
                matched_fp_idxs.append(fp_idx)
                matched_emb_rows.append(row)
        if matched_fp_idxs:
            vecs = np.asarray(emb[matched_emb_rows], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            valid = norms[:, 0] > 0.0
            vecs[valid] = vecs[valid] / norms[valid]
            for pos, fp_idx in enumerate(matched_fp_idxs):
                if valid[pos]:
                    rxnfp_unit[fp_idx] = vecs[pos]
                    rxnfp_mask[fp_idx] = True
    except Exception as exc:
        print(
            f"WARNING: Failed to align RXNFP embeddings ({exc}); continuing without.",
            flush=True,
        )
    return rxnfp_unit, rxnfp_mask


def build_index(
    signatures_tsv: Path,
    assignments_tsv: Path,
    scores_tsv: Path,
    db_path: Path,
    fp_path: Path,
    rxnfp_parquet: Path | None = None,
    rxnfp_npy: Path | None = None,
    workers: int = 8,
    db_only: bool = False,
) -> dict:
    t0 = time.time()
    workers = max(1, min(workers, os.cpu_count() or 1))

    meta_by_id = _load_reaction_metadata(scores_tsv)

    ttype_rows, token_rows = _load_transformation_types(signatures_tsv)

    rxn_rows, cof_rows, fp_jobs, ok_rxn_ids, ok_has_wildcard = (
        _load_reaction_assignments(assignments_tsv, meta_by_id)
    )

    n_ok = len(ok_rxn_ids)
    if db_only and fp_path.is_file():
        print(
            f"Loaded {len(ttype_rows):,} transformation types, {len(rxn_rows):,} reactions "
            f"({n_ok:,} classified 'ok'). Reusing existing {fp_path.name} (--db-only).",
            flush=True,
        )
        with np.load(fp_path) as z:
            n_rxnfp = int(z["rxnfp_mask"].sum()) if "rxnfp_mask" in z else 0
    else:
        print(
            f"Loaded {len(ttype_rows):,} transformation types, {len(rxn_rows):,} reactions "
            f"({n_ok:,} classified 'ok', {sum(ok_has_wildcard):,} balanced wildcards). "
            f"Computing full + cofactor-stripped fingerprints with {workers} workers...",
            flush=True,
        )

        # 4. Compute direction-canonicalised full + stripped DRFP & ECFP4-diff in parallel
        drfp_packed = np.zeros((n_ok, PACKED_BYTES), dtype=np.uint8)
        drfp_popcount = np.zeros((n_ok,), dtype=np.int32)
        ecfp4_diff_unit = np.zeros((n_ok, FP_DIM), dtype=np.float32)
        ecfp4_diff_norm = np.zeros((n_ok,), dtype=np.float32)
        stripped_drfp_packed = np.zeros((n_ok, PACKED_BYTES), dtype=np.uint8)
        stripped_drfp_popcount = np.zeros((n_ok,), dtype=np.int32)
        stripped_ecfp4_diff_unit = np.zeros((n_ok, FP_DIM), dtype=np.float32)
        stripped_ecfp4_diff_norm = np.zeros((n_ok,), dtype=np.float32)

        chunk_size = 128
        chunks = [fp_jobs[i : i + chunk_size] for i in range(0, n_ok, chunk_size)]
        t_fp = time.time()
        if workers == 1:
            for chunk in chunks:
                idxs, dp, dpop, eu, en, sdp, sdpop, seu, sen = _fp_chunk_worker(chunk)
                _assign_fingerprint_chunk(
                    idxs,
                    (dp, dpop, eu, en, sdp, sdpop, seu, sen),
                    (
                        drfp_packed,
                        drfp_popcount,
                        ecfp4_diff_unit,
                        ecfp4_diff_norm,
                        stripped_drfp_packed,
                        stripped_drfp_popcount,
                        stripped_ecfp4_diff_unit,
                        stripped_ecfp4_diff_norm,
                    ),
                )
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                done = 0
                for idxs, dp, dpop, eu, en, sdp, sdpop, seu, sen in pool.imap_unordered(
                    _fp_chunk_worker, chunks
                ):
                    _assign_fingerprint_chunk(
                        idxs,
                        (dp, dpop, eu, en, sdp, sdpop, seu, sen),
                        (
                            drfp_packed,
                            drfp_popcount,
                            ecfp4_diff_unit,
                            ecfp4_diff_norm,
                            stripped_drfp_packed,
                            stripped_drfp_popcount,
                            stripped_ecfp4_diff_unit,
                            stripped_ecfp4_diff_norm,
                        ),
                    )
                    done += len(idxs)
                    if done % 5120 < chunk_size or done == n_ok:
                        print(
                            f"  fingerprinted {done:,}/{n_ok:,} ({time.time() - t_fp:.1f}s)",
                            flush=True,
                        )

        # 5. Align RXNFP embeddings (preserving existing aligned RXNFP if present)
        rxnfp_unit, rxnfp_mask = load_rxnfp_alignment(
            ok_rxn_ids, rxnfp_parquet, rxnfp_npy
        )
        if int(rxnfp_mask.sum()) == 0 and fp_path.is_file():
            try:
                with np.load(fp_path) as old_z:
                    if (
                        "rxn_ids" in old_z
                        and "rxnfp_unit" in old_z
                        and "rxnfp_mask" in old_z
                        and len(old_z["rxn_ids"]) == n_ok
                        and np.array_equal(
                            old_z["rxn_ids"], np.array(ok_rxn_ids, dtype="U16")
                        )
                    ):
                        rxnfp_unit = np.array(old_z["rxnfp_unit"], dtype=np.float32)
                        rxnfp_mask = np.array(old_z["rxnfp_mask"], dtype=bool)
            except Exception:
                pass
        n_rxnfp = int(rxnfp_mask.sum())
        print(
            f"Aligned RXNFP embeddings: {n_rxnfp:,}/{n_ok:,} ({100.0 * n_rxnfp / max(1, n_ok):.1f}%)",
            flush=True,
        )

        # 6. Save fingerprint store atomically
        fp_tmp = fp_path.with_suffix(".tmp.npz")
        np.savez(
            fp_tmp,
            rxn_ids=np.array(ok_rxn_ids, dtype="U16"),
            has_wildcard=np.array(ok_has_wildcard, dtype=bool),
            drfp_packed=drfp_packed,
            drfp_popcount=drfp_popcount,
            ecfp4_diff_unit=ecfp4_diff_unit,
            ecfp4_diff_norm=ecfp4_diff_norm,
            stripped_drfp_packed=stripped_drfp_packed,
            stripped_drfp_popcount=stripped_drfp_popcount,
            stripped_ecfp4_diff_unit=stripped_ecfp4_diff_unit,
            stripped_ecfp4_diff_norm=stripped_ecfp4_diff_norm,
            rxnfp_unit=rxnfp_unit,
            rxnfp_mask=rxnfp_mask,
        )
        os.replace(fp_tmp, fp_path)

    _write_search_database(
        db_path=db_path,
        ttype_rows=ttype_rows,
        rxn_rows=rxn_rows,
        token_rows=token_rows,
        cof_rows=cof_rows,
    )

    elapsed = time.time() - t0
    stats = {
        "n_transformation_types": len(ttype_rows),
        "n_reactions_total": len(rxn_rows),
        "n_reactions_ok": n_ok,
        "n_tokens_indexed": len(token_rows),
        "n_cofactor_links": len(cof_rows),
        "n_rxnfp_aligned": n_rxnfp,
        "db_size_mb": round(db_path.stat().st_size / (1024 * 1024), 2),
        "fp_size_mb": round(fp_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(elapsed, 2),
    }
    print(f"Build complete in {elapsed:.1f}s: {stats}", flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser(
        description="Build FGT SQLite DB and fingerprint store"
    )
    ap.add_argument(
        "--signatures-tsv",
        type=Path,
        default=Path("data/transformation_signatures.tsv"),
    )
    ap.add_argument(
        "--assignments-tsv",
        type=Path,
        default=Path("data/transformation_assignments.tsv"),
    )
    ap.add_argument(
        "--scores-tsv",
        type=Path,
        default=Path("data/modelseed_reactions.tsv"),
    )
    ap.add_argument(
        "--rxnfp-parquet",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--rxnfp-npy",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--db-out",
        type=Path,
        default=Path("data/transformation_search.db"),
    )
    ap.add_argument(
        "--fp-out",
        type=Path,
        default=Path("data/fingerprints.npz"),
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("FGT_WORKERS", "8")),
    )
    ap.add_argument(
        "--db-only",
        action="store_true",
        help="Rebuild SQLite DB only, reusing existing fingerprints.npz",
    )
    args = ap.parse_args()
    build_index(
        signatures_tsv=args.signatures_tsv,
        assignments_tsv=args.assignments_tsv,
        scores_tsv=args.scores_tsv,
        db_path=args.db_out,
        fp_path=args.fp_out,
        rxnfp_parquet=args.rxnfp_parquet,
        rxnfp_npy=args.rxnfp_npy,
        workers=args.workers,
        db_only=args.db_only,
    )


if __name__ == "__main__":
    main()
