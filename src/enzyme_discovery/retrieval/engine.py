"""Core search API for ModelSEED Functional-Group Transformation (FGT) search.

Provides:
  - Function 1: Search & browse by Transformation Type (keyword, EC3, token
    filters with direction-agnostic matching, cofactor filters, and on-the-fly
    reaction SMILES classification).
  - Function 2: Within-Type Seed-Reaction Similarity Search (DB rxn_id or custom
    reaction SMILES, direction-aligned DRFP Tanimoto, Hybrid cosine, or RXNFP
    cosine, with optional same-cofactor filtering and broaden fallback).

Security notes:
  - SQLite is opened in read-only URI mode (`?mode=ro`) by default.
  - All SQL queries are strictly parameterized (zero string concatenation of
    user-supplied values).
"""

from __future__ import annotations

import collections
import re
import sqlite3
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

from enzyme_discovery.chemistry import fg_panel as F
from enzyme_discovery.retrieval.fingerprints import (
    canonicalize_direction,
    compute_whole_substrate_similarity,
    drfp_tanimoto_batch,
    featurize_single_reaction,
    hybrid_cosine_batch,
)
from enzyme_discovery.retrieval.ranking import rank_gated_candidates

MAX_SMILES_LEN = 4000
MAX_QUERY_LEN = 200
MAX_LIMIT = 200
MAX_TOP_K = 100
VALID_METRICS = frozenset(
    {"substrate", "substrate_min", "drfp", "ecfp4_diff", "hybrid", "rxnfp", "combined"}
)
TID_RE = re.compile(r"^T\d{5}$")
RXN_ID_RE = re.compile(r"^rxn\d{5,6}$")
EC_PREFIX_RE = re.compile(r"^\d{1,2}(\.\d{1,3}){0,3}$")
TOKEN_RE = re.compile(r"^[A-Za-z0-9_:\-]{1,40}$")
COFACTOR_RE = re.compile(r"^[A-Za-z0-9_>+\(\)]{1,32}$")


class ValidationError(ValueError):
    """Raised when user-supplied parameters fail allow-list validation."""


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass
class _SearchSeed:
    """Validated query information shared by candidate gathering and hit rendering."""

    exclude_fp_idx: int | None
    seed_rxnfp_vec: np.ndarray | None
    seed_has_wildcard: bool
    query_stripped_smi: str
    seed_coupling: str
    q_drfp_packed: np.ndarray
    q_drfp_pop: int
    q_ecfp_unit: np.ndarray
    q_ecfp_norm: float
    seed_tid: str | None
    seed_cofactors: set[str]
    seed_signed_tokens: frozenset[tuple[str, int]]
    seed_info: dict[str, Any]


class TransformationSearchEngine:
    """Thread-safe search engine backed by read-only SQLite + NumPy fingerprints."""

    def _database_seed_row(self, conn: sqlite3.Connection, rxn_id: str) -> sqlite3.Row:
        """Load and validate an indexed database seed."""
        if not RXN_ID_RE.match(rxn_id):
            raise ValidationError("Invalid rxn_id format (expected rxn00001)")
        row = conn.execute(
            """
            SELECT r.rxn_id, r.status, r.transformation_id, r.written_opposite_to_label,
                   r.residual, r.cofactor_tags, r.energy_coupling, r.ec, r.name, r.definition,
                   r.rxn_smiles, r.canonical_rxn_smiles, r.has_wildcard, r.fp_idx,
                   t.signature, t.human_label
            FROM reactions r
            LEFT JOIN transformation_types t ON t.transformation_id = r.transformation_id
            WHERE r.rxn_id = ?
            """,
            (rxn_id,),
        ).fetchone()
        if row is None:
            raise ValidationError(f"Reaction not found: {rxn_id}")
        if row["status"] != "ok" or row["fp_idx"] is None:
            raise ValidationError(
                f"Reaction {rxn_id} is not classified (status={row['status']})"
            )
        return row

    def _overlapping_types(
        self, query: frozenset[tuple[str, int]], excluded: list[str]
    ) -> list[tuple[float, str]]:
        """Score only types sharing a signed token in either orientation."""
        reverse = frozenset((token, -sign) for token, sign in query)
        candidate_ids: set[str] = set()
        for token in query | reverse:
            candidate_ids.update(self._signed_token_to_types.get(token, ()))
        candidate_ids.difference_update(excluded)
        scores = []
        for candidate_id in candidate_ids:
            tokens = self.tid_to_signed_tokens[candidate_id]
            similarity = max(
                len(query & tokens) / len(query | tokens),
                len(reverse & tokens) / len(reverse | tokens),
            )
            scores.append((similarity, candidate_id))
        return sorted(scores, key=lambda item: (-item[0], item[1]))[:20]

    def _collect_candidate_pool(
        self,
        seed: _SearchSeed,
        metric: str,
        top_k: int,
        include_wildcards: bool,
        require_mappable: bool,
        allowed_rxn_ids: set[str] | None,
        exclude_rxn_ids: set[str] | None,
        resolved_coupling: str,
        resolved_excl_hyd: bool,
        same_cofactor: bool,
        broaden: bool,
        min_size_ratio: float,
        max_exp: float | None,
        exclude_self_condensation: bool,
        match_charge: bool,
        deduplicate_scaffolds: bool,
        drfp_mat: np.ndarray,
        drfp_pop_arr: np.ndarray,
    ) -> tuple[dict[int, str], dict[int, float], dict[int, dict[str, Any]], bool, bool]:
        """Gather candidates in exact, overlap and fallback tiers before final ranking."""
        allow_wc = bool(include_wildcards or seed.seed_has_wildcard)
        # Apply benchmark/collection restrictions before broadening, pre-trimming,
        # ranking and scaffold merging. Filtering final hits can leak variants or
        # leave an artificially depleted shortlist.
        allowed_ids = None if allowed_rxn_ids is None else frozenset(allowed_rxn_ids)
        excluded_ids = frozenset(exclude_rxn_ids or ())

        def _cand_ok(idx: int) -> bool:
            rid = str(self.rxn_ids[idx])
            if rid in excluded_ids or (
                allowed_ids is not None and rid not in allowed_ids
            ):
                return False
            if not allow_wc and bool(self.has_wildcard[idx]):
                return False
            if require_mappable and not bool(self.fp_idx_to_mappable[idx]):
                return False
            ec_c = self.fp_idx_to_coupling[idx]
            if resolved_excl_hyd and ec_c == "hydrolysis_uncoupled":
                return False
            if resolved_coupling:
                if resolved_coupling == "atp":
                    if ec_c not in ("atp_amp_ppi", "atp_adp_pi", "atp_phospho"):
                        return False
                elif ec_c != resolved_coupling:
                    return False
            return True

        # Stage-1 mechanistic candidate pool (exact class first; broaden only if needed)
        scope_map: dict[int, str] = {}
        fg_jacc_map: dict[int, float] = {}
        primary_tids: list[str] = [seed.seed_tid] if seed.seed_tid else []
        # If the user wrote a bare dehydration query (A+B>>C+H2O) while requesting
        # an energy-coupled ligase/synthase or excluding hydrolysis, also include
        # the exact H2O-absorbed FG class (where H2O is consumed by ATP->ADP+Pi etc.).
        if (
            resolved_coupling
            in ("atp", "atp_adp_pi", "atp_amp_ppi", "ntp_other", "thioester")
            or resolved_excl_hyd
        ) and any(t == "sp:H2O" for t, _ in seed.seed_signed_tokens):
            no_h2o = frozenset(
                (t, s) for t, s in seed.seed_signed_tokens if t != "sp:H2O"
            )
            neg_no_h2o = frozenset((t, -s) for t, s in no_h2o)
            if no_h2o:
                for cand_tid, cand_toks in self.tid_to_signed_tokens.items():
                    if cand_tid != seed.seed_tid and (
                        cand_toks == no_h2o or cand_toks == neg_no_h2o
                    ):
                        primary_tids.append(cand_tid)

        for ptid in primary_tids:
            if same_cofactor and seed.seed_cofactors:
                primary_idxs = self._cofactor_fp_idxs(ptid, seed.seed_cofactors)
            else:
                primary_idxs = self.tid_to_fp_idxs.get(
                    ptid, np.zeros((0,), dtype=np.int32)
                )
            for idx in primary_idxs.tolist():
                if idx != seed.exclude_fp_idx and _cand_ok(idx):
                    scope_map[idx] = "same_type"
                    fg_jacc_map[idx] = 1.0

        sub_metrics_cache: dict[int, dict[str, Any]] = {}
        broadened = False
        if broaden and len(scope_map) < top_k:
            broadened = True
            # Expand to transformation types sharing signed FG tokens
            # (direction-folded signed Jaccard: max of forward and reversed sign match)
            if seed.seed_signed_tokens:
                top_neighbors = self._overlapping_types(seed.seed_signed_tokens, primary_tids)

                # Prefer cofactor-matched neighbors when same_cofactor=True
                if same_cofactor and seed.seed_cofactors:
                    for jacc, cand_tid in top_neighbors:
                        for idx in self._cofactor_fp_idxs(
                            cand_tid, seed.seed_cofactors
                        ).tolist():
                            if (
                                idx != seed.exclude_fp_idx
                                and idx not in scope_map
                                and _cand_ok(idx)
                            ):
                                scope_map[idx] = "token_overlap"
                                fg_jacc_map[idx] = jacc
                        if len(scope_map) >= max(top_k * 5, 250):
                            break

                if len(scope_map) < max(top_k, 250):
                    for jacc, cand_tid in top_neighbors:
                        for idx in self.tid_to_fp_idxs.get(cand_tid, ()).tolist():
                            if (
                                idx != seed.exclude_fp_idx
                                and idx not in scope_map
                                and _cand_ok(idx)
                            ):
                                scope_map[idx] = "token_overlap"
                                fg_jacc_map[idx] = jacc
                        if len(scope_map) >= max(top_k * 5, 250):
                            break

            # Final fallback: top-400 by DRFP over valid corpus if still fewer than top_k
            if len(scope_map) < top_k:
                valid_fb = np.array(
                    [
                        idx
                        for idx in range(len(self.rxn_ids))
                        if idx != seed.exclude_fp_idx
                        and idx not in scope_map
                        and _cand_ok(idx)
                    ],
                    dtype=np.int32,
                )
                if len(valid_fb) > 400:
                    fb_sc = drfp_tanimoto_batch(
                        seed.q_drfp_packed,
                        seed.q_drfp_pop,
                        drfp_mat[valid_fb],
                        drfp_pop_arr[valid_fb],
                    )
                    valid_fb = valid_fb[np.argsort(-fb_sc, kind="mergesort")[:400]]
                for idx in valid_fb.tolist():
                    scope_map[int(idx)] = "corpus_fallback"
        return scope_map, fg_jacc_map, sub_metrics_cache, broadened, allow_wc

    def _render_ranked_hits(
        self,
        seed: _SearchSeed,
        top_fp_idxs: np.ndarray,
        top_scores: np.ndarray,
        top_drfp: np.ndarray,
        top_hybrid: np.ndarray,
        sub_metrics_cache: dict[int, dict[str, Any]],
        variant_counts: dict[int, int],
        scope_map: dict[int, str],
    ) -> list[dict[str, Any]]:
        """Build the public hit records without altering rounding or metadata defaults."""
        top_rxn_ids = [str(self.rxn_ids[i]) for i in top_fp_idxs.tolist()]
        meta_map = self._fetch_reactions_by_ids(top_rxn_ids)

        hits = []
        for rank, (fp_i, rid, sc, d_sc, h_sc) in enumerate(
            zip(top_fp_idxs.tolist(), top_rxn_ids, top_scores, top_drfp, top_hybrid),
            start=1,
        ):
            rec = meta_map.get(rid, {})
            sm = sub_metrics_cache.get(fp_i)
            if sm is None:
                sm = compute_whole_substrate_similarity(
                    seed.query_stripped_smi, self.fp_idx_to_stripped[fp_i]
                )
            hits.append(
                {
                    "rank": rank,
                    "rxn_id": rid,
                    "score": round(float(sc), 4),
                    "sp_rms_tanimoto": sm["sp_rms_tanimoto"],
                    "min_pair_tanimoto": sm["min_pair_tanimoto"],
                    "drfp_tanimoto": round(float(d_sc), 4),
                    "hybrid_cosine": round(float(h_sc), 4),
                    "substrate_tanimoto": sm["substrate_tanimoto"],
                    "substrate_min_tanimoto": sm["substrate_min_tanimoto"],
                    "product_tanimoto": sm["product_tanimoto"],
                    "size_ratio": sm["size_ratio"],
                    "size_expansion": sm["size_expansion"],
                    "max_charge_diff": sm["max_charge_diff"],
                    "charge_compatible": sm["charge_compatible"],
                    "is_self_condensation": sm["is_self_condensation"],
                    "n_collapsed_variants": int(variant_counts.get(fp_i, 1)),
                    "merged_rxn_ids": [
                        str(self.rxn_ids[m]) for m in sm.get("merged_fp_idxs", [fp_i])
                    ],
                    "match_scope": scope_map[fp_i],
                    "transformation_id": rec.get("transformation_id", ""),
                    "signature": rec.get("signature", ""),
                    "human_label": rec.get("human_label", ""),
                    "ec": rec.get("ec", "") or "",
                    "name": rec.get("name", "") or "",
                    "definition": rec.get("definition", "") or "",
                    "cofactor_tags": rec.get("cofactor_tags", "") or "",
                    "exact_cofactor_tags": rec.get("exact_cofactor_tags", "") or "",
                    "energy_coupling": rec.get("energy_coupling", "") or "",
                    "written_opposite_to_label": bool(
                        rec.get("written_opposite_to_label", 0)
                    ),
                    "has_wildcard": bool(self.has_wildcard[fp_i]),
                    "canonical_rxn_smiles": rec.get("canonical_rxn_smiles", "") or "",
                }
            )
        return hits

    def __init__(
        self,
        db_path: Path | str | None = None,
        fp_path: Path | str | None = None,
        compound_db: str | None = None,
        read_only: bool = True,
    ):
        self.db_path = (
            Path(db_path) if db_path else Path("data/transformation_search.db")
        )
        self.fp_path = Path(fp_path) if fp_path else Path("data/fingerprints.npz")
        self.compound_db = compound_db
        self.read_only = read_only
        self._local = threading.local()
        self._cof_lock = threading.Lock()
        self._cof_table: dict | None = None

        if not self.db_path.is_file():
            raise FileNotFoundError(f"Database not found: {self.db_path}")
        if not self.fp_path.is_file():
            raise FileNotFoundError(f"Fingerprint store not found: {self.fp_path}")

        # Load fingerprints into memory for sub-millisecond within-class search
        with np.load(self.fp_path) as z:
            self.rxn_ids: np.ndarray = z["rxn_ids"]
            self.has_wildcard: np.ndarray = (
                z["has_wildcard"].astype(bool)
                if "has_wildcard" in z
                else np.zeros((len(self.rxn_ids),), dtype=bool)
            )
            self.drfp_packed: np.ndarray = z["drfp_packed"]
            self.drfp_popcount: np.ndarray = z["drfp_popcount"]
            self.ecfp4_diff_unit: np.ndarray = z["ecfp4_diff_unit"]
            self.ecfp4_diff_norm: np.ndarray = z["ecfp4_diff_norm"]
            self.stripped_drfp_packed: np.ndarray = (
                z["stripped_drfp_packed"]
                if "stripped_drfp_packed" in z
                else self.drfp_packed
            )
            self.stripped_drfp_popcount: np.ndarray = (
                z["stripped_drfp_popcount"]
                if "stripped_drfp_popcount" in z
                else self.drfp_popcount
            )
            self.stripped_ecfp4_diff_unit: np.ndarray = (
                z["stripped_ecfp4_diff_unit"]
                if "stripped_ecfp4_diff_unit" in z
                else self.ecfp4_diff_unit
            )
            self.stripped_ecfp4_diff_norm: np.ndarray = (
                z["stripped_ecfp4_diff_norm"]
                if "stripped_ecfp4_diff_norm" in z
                else self.ecfp4_diff_norm
            )
            self.rxnfp_unit: np.ndarray = z["rxnfp_unit"]
            self.rxnfp_mask: np.ndarray = z["rxnfp_mask"]

        self.rxn_id_to_fp_idx: dict[str, int] = {
            str(rid): i for i, rid in enumerate(self.rxn_ids.tolist())
        }

        # Preload lightweight in-memory maps for fast candidate selection & token overlap
        self.tid_to_fp_idxs: dict[str, np.ndarray] = {}
        self.tid_to_tokens: dict[str, frozenset[str]] = {}
        self.tid_to_signed_tokens: dict[str, frozenset[tuple[str, int]]] = {}
        self.fp_idx_to_coupling: list[str] = [""] * len(self.rxn_ids)
        self.fp_idx_to_stripped: list[str] = [""] * len(self.rxn_ids)
        self.fp_idx_to_mappable: np.ndarray = np.ones((len(self.rxn_ids),), dtype=bool)
        self.sig_to_tid: dict[str, str] = {}
        self._build_memory_indexes()

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.read_only:
                uri = f"file:{quote(str(self.db_path.resolve()), safe='/')}?mode=ro"
                conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            else:
                conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def _get_cofactor_table(self) -> dict:
        if self._cof_table is None:
            with self._cof_lock:
                if self._cof_table is None:
                    self._cof_table = F.load_cofactor_table(self.compound_db)
        return self._cof_table

    def _build_memory_indexes(self) -> None:
        conn = self._get_conn()
        for row in conn.execute(
            "SELECT transformation_id, signature FROM transformation_types"
        ):
            self.sig_to_tid[row["signature"]] = row["transformation_id"]

        cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(reactions)").fetchall()
        }
        has_xref_col = "has_enzyme_xref" in cols
        sel_sql = (
            "SELECT transformation_id, fp_idx, energy_coupling, stripped_rxn_smiles, "
            + ("has_enzyme_xref" if has_xref_col else "ec")
            + " FROM reactions WHERE status = 'ok' AND fp_idx IS NOT NULL"
        )
        by_tid: dict[str, list[int]] = collections.defaultdict(list)
        for row in conn.execute(sel_sql):
            idx = int(row["fp_idx"])
            by_tid[row["transformation_id"]].append(idx)
            if 0 <= idx < len(self.fp_idx_to_coupling):
                self.fp_idx_to_coupling[idx] = row["energy_coupling"] or ""
                self.fp_idx_to_stripped[idx] = row["stripped_rxn_smiles"] or ""
                if has_xref_col:
                    self.fp_idx_to_mappable[idx] = bool(row["has_enzyme_xref"])
                else:
                    self.fp_idx_to_mappable[idx] = bool((row["ec"] or "").strip())
        self.tid_to_fp_idxs = {
            tid: np.array(idxs, dtype=np.int32) for tid, idxs in by_tid.items()
        }

        toks: dict[str, set[str]] = collections.defaultdict(set)
        signed_toks: dict[str, set[tuple[str, int]]] = collections.defaultdict(set)
        for row in conn.execute(
            "SELECT transformation_id, token, sign FROM transformation_tokens"
        ):
            tid_r = row["transformation_id"]
            toks[tid_r].add(row["token"])
            signed_toks[tid_r].add((row["token"], int(row["sign"])))
        self.tid_to_tokens = {tid: frozenset(t) for tid, t in toks.items()}
        self.tid_to_signed_tokens = {
            tid: frozenset(t) for tid, t in signed_toks.items()
        }
        postings: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
        for transformation_id, tokens in self.tid_to_signed_tokens.items():
            for token in tokens:
                postings[token].add(transformation_id)
        self._signed_token_to_types = postings

    # ------------------------------------------------------------------
    # Metadata & stats
    # ------------------------------------------------------------------
    def get_stats(self) -> dict[str, Any]:
        conn = self._get_conn()
        n_types = conn.execute("SELECT COUNT(*) FROM transformation_types").fetchone()[
            0
        ]
        n_rxn_total = conn.execute("SELECT COUNT(*) FROM reactions").fetchone()[0]
        n_rxn_ok = conn.execute(
            "SELECT COUNT(*) FROM reactions WHERE status = 'ok'"
        ).fetchone()[0]
        tokens = [
            row["token"]
            for row in conn.execute(
                "SELECT token, COUNT(*) AS c FROM transformation_tokens "
                "GROUP BY token ORDER BY c DESC, token ASC"
            )
        ]
        cofactors = [
            {"tag": row["cofactor_tag"], "count": int(row["c"])}
            for row in conn.execute(
                "SELECT cofactor_tag, COUNT(*) AS c FROM reaction_cofactors "
                "GROUP BY cofactor_tag ORDER BY c DESC, cofactor_tag ASC"
            )
        ]
        n_wc = int(self.has_wildcard.sum())
        return {
            "n_transformation_types": int(n_types),
            "n_reactions_total": int(n_rxn_total),
            "n_reactions_classified": int(n_rxn_ok),
            "n_reactions_exact": int(n_rxn_ok) - n_wc,
            "n_reactions_wildcard": n_wc,
            "n_rxnfp_available": int(self.rxnfp_mask.sum()),
            "tokens": tokens,
            "cofactors": cofactors,
        }

    # ------------------------------------------------------------------
    # Function 1: Search by Transformation Type
    # ------------------------------------------------------------------
    def search_transformation_types(
        self,
        query: str = "",
        transformation_id: str = "",
        ec3: str = "",
        include_plus: list[str] | None = None,
        include_minus: list[str] | None = None,
        cofactor_tag: str = "",
        direction_agnostic: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        limit = max(1, min(int(limit), MAX_LIMIT))
        offset = max(0, int(offset))
        query = (query or "").strip()
        transformation_id = (transformation_id or "").strip().upper()
        ec3 = (ec3 or "").strip()
        cofactor_tag = (cofactor_tag or "").strip()

        if len(query) > MAX_QUERY_LEN:
            raise ValidationError("Query string too long")
        if transformation_id and not TID_RE.match(transformation_id):
            raise ValidationError("Invalid transformation_id format (expected T00001)")
        if ec3 and not EC_PREFIX_RE.match(ec3):
            raise ValidationError("Invalid EC prefix format")
        if cofactor_tag and not COFACTOR_RE.match(cofactor_tag):
            raise ValidationError("Invalid cofactor_tag format")

        plus_list = [t.strip() for t in (include_plus or []) if t and t.strip()]
        minus_list = [t.strip() for t in (include_minus or []) if t and t.strip()]
        if len(plus_list) > 10 or len(minus_list) > 10:
            raise ValidationError("Too many token filters (max 10 per sign)")
        for tok in plus_list + minus_list:
            if not TOKEN_RE.match(tok):
                raise ValidationError(f"Invalid token name: {tok}")

        where_clauses: list[str] = []
        params: list[Any] = []

        if transformation_id:
            where_clauses.append("t.transformation_id = ?")
            params.append(transformation_id)

        if query:
            like = f"%{_escape_like(query)}%"
            where_clauses.append(
                "(t.transformation_id LIKE ? ESCAPE '\\' "
                "OR t.signature LIKE ? ESCAPE '\\' "
                "OR t.human_label LIKE ? ESCAPE '\\' "
                "OR t.top_ec3 LIKE ? ESCAPE '\\' "
                "OR t.cofactor_summary LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like, like, like])

        if ec3:
            where_clauses.append("(t.top_ec3 = ? OR t.top_ec3 LIKE ? ESCAPE '\\')")
            params.extend([ec3, f"{_escape_like(ec3)}.%"])

        if cofactor_tag:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM reactions r "
                "JOIN reaction_cofactors rc ON rc.rxn_id = r.rxn_id "
                "WHERE r.transformation_id = t.transformation_id AND rc.cofactor_tag = ?)"
            )
            params.append(cofactor_tag)

        if plus_list or minus_list:

            def _orient_clause(
                p_toks: list[str], m_toks: list[str]
            ) -> tuple[str, list[Any]]:
                parts = []
                p_vals: list[Any] = []
                for tok in p_toks:
                    parts.append(
                        "EXISTS (SELECT 1 FROM transformation_tokens tt "
                        "WHERE tt.transformation_id = t.transformation_id "
                        "AND tt.token = ? AND tt.sign = 1)"
                    )
                    p_vals.append(tok)
                for tok in m_toks:
                    parts.append(
                        "EXISTS (SELECT 1 FROM transformation_tokens tt "
                        "WHERE tt.transformation_id = t.transformation_id "
                        "AND tt.token = ? AND tt.sign = -1)"
                    )
                    p_vals.append(tok)
                return "(" + " AND ".join(parts) + ")", p_vals

            fwd_sql, fwd_params = _orient_clause(plus_list, minus_list)
            if direction_agnostic:
                rev_sql, rev_params = _orient_clause(minus_list, plus_list)
                where_clauses.append(f"({fwd_sql} OR {rev_sql})")
                params.extend(fwd_params)
                params.extend(rev_params)
            else:
                where_clauses.append(fwd_sql)
                params.extend(fwd_params)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        conn = self._get_conn()

        total = conn.execute(
            f"SELECT COUNT(*) FROM transformation_types t {where_sql}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"""
            SELECT t.transformation_id, t.signature, t.human_label, t.n_reactions,
                   t.n_tokens, t.top_ec3, t.top_ec3_frac, t.cofactor_summary,
                   t.example_rxn_ids
            FROM transformation_types t
            {where_sql}
            ORDER BY t.n_reactions DESC, t.transformation_id ASC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": [dict(r) for r in rows],
        }

    def get_transformation_reactions(
        self,
        transformation_id: str,
        cofactor_tag: str = "",
        ec: str = "",
        text: str = "",
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        tid = (transformation_id or "").strip().upper()
        if not TID_RE.match(tid):
            raise ValidationError("Invalid transformation_id format (expected T00001)")
        limit = max(1, min(int(limit), MAX_LIMIT))
        offset = max(0, int(offset))
        cofactor_tag = (cofactor_tag or "").strip()
        ec = (ec or "").strip()
        text = (text or "").strip()

        if cofactor_tag and not COFACTOR_RE.match(cofactor_tag):
            raise ValidationError("Invalid cofactor_tag format")
        if ec and not EC_PREFIX_RE.match(ec):
            raise ValidationError("Invalid EC filter format")
        if len(text) > MAX_QUERY_LEN:
            raise ValidationError("Text filter too long")

        conn = self._get_conn()
        ttype = conn.execute(
            """
            SELECT transformation_id, signature, human_label, n_reactions,
                   n_tokens, top_ec3, top_ec3_frac, cofactor_summary, example_rxn_ids
            FROM transformation_types
            WHERE transformation_id = ?
            """,
            (tid,),
        ).fetchone()
        if ttype is None:
            raise ValidationError(f"Transformation type not found: {tid}")

        where_clauses = ["r.transformation_id = ?", "r.status = 'ok'"]
        params: list[Any] = [tid]

        if cofactor_tag:
            where_clauses.append(
                "EXISTS (SELECT 1 FROM reaction_cofactors rc "
                "WHERE rc.rxn_id = r.rxn_id AND rc.cofactor_tag = ?)"
            )
            params.append(cofactor_tag)

        if ec:
            where_clauses.append("(r.ec = ? OR r.ec LIKE ? ESCAPE '\\')")
            params.extend([ec, f"{_escape_like(ec)}.%"])

        if text:
            like = f"%{_escape_like(text)}%"
            where_clauses.append(
                "(r.rxn_id LIKE ? ESCAPE '\\' OR r.name LIKE ? ESCAPE '\\' "
                "OR r.definition LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])

        where_sql = "WHERE " + " AND ".join(where_clauses)
        total = conn.execute(
            f"SELECT COUNT(*) FROM reactions r {where_sql}", params
        ).fetchone()[0]

        rows = conn.execute(
            f"""
            SELECT r.rxn_id, r.transformation_id, r.written_opposite_to_label,
                   r.residual, r.cofactor_tags, r.net_delta_db_direction,
                   r.ec, r.name, r.definition, r.rxn_smiles, r.canonical_rxn_smiles
            FROM reactions r
            {where_sql}
            ORDER BY (r.ec = '') ASC, r.ec ASC, r.rxn_id ASC
            LIMIT ? OFFSET ?
            """,
            params + [limit, offset],
        ).fetchall()

        return {
            "transformation": dict(ttype),
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "reactions": [dict(r) for r in rows],
        }

    def _classify_smiles_internal(self, rxn_smiles: str) -> dict[str, Any]:
        """Classify a reaction SMILES using fg_panel and match against DB classes."""
        smi = (rxn_smiles or "").strip()
        if not smi or len(smi) > MAX_SMILES_LEN:
            raise ValidationError(
                f"Reaction SMILES must be 1..{MAX_SMILES_LEN} characters"
            )
        if ">>" not in smi:
            raise ValidationError(
                "Reaction SMILES must contain '>>' separating reactants and products"
            )
        if any(ch in smi for ch in ("\r", "\n", "\x00")):
            raise ValidationError("Reaction SMILES must not contain control characters")

        sp = F.split_rxn(smi)
        if sp is None:
            raise ValidationError("Invalid reaction SMILES format")
        lhs, rhs = sp
        if not lhs or not rhs:
            raise ValidationError("Both reactant and product sides must be non-empty")

        species = sorted(set(lhs + rhs))
        feats = {
            s: F.featurize_species(s, tautomer=False, wildcard="balanced_methyl")
            for s in species
        }
        cof_table = self._get_cofactor_table()
        res = F.assemble(smi, feats, cof_table, wildcard="balanced_methyl")

        if res.status != "ok":
            return {
                "status": res.status,
                "transformation_id": None,
                "signature": "",
                "human_label": "",
                "written_opposite_to_label": False,
                "has_wildcard": bool(res.has_wildcard),
                "canonical_rxn_smiles": smi,
                "canonical_stripped_smiles": "",
                "cofactor_tags": {},
                "delta": {},
                "residual": res.residual,
                "tokens": [],
            }

        raw_sig = F.signature(res.delta)
        if not raw_sig:
            sig_str = f"(no FG change: {res.residual or '?'})"
            tid = self.sig_to_tid.get(sig_str)
            written_opposite = False
            canon_smi = smi
            canon_stripped = res.stripped_smiles or smi
            tokens: list[dict[str, Any]] = []
        else:
            fwd_str = F.label(raw_sig)
            rev_sig = tuple(sorted((n, -s) for n, s in raw_sig))
            rev_str = F.label(rev_sig)
            if fwd_str in self.sig_to_tid:
                tid = self.sig_to_tid[fwd_str]
                sig_str = fwd_str
                written_opposite = False
                canon_smi = smi
                canon_stripped = res.stripped_smiles or smi
                tokens = [{"token": n, "sign": s} for n, s in raw_sig]
            elif rev_str in self.sig_to_tid:
                tid = self.sig_to_tid[rev_str]
                sig_str = rev_str
                written_opposite = True
                canon_smi = canonicalize_direction(smi, True)
                canon_stripped = canonicalize_direction(
                    res.stripped_smiles or smi, True
                )
                tokens = [{"token": n, "sign": s} for n, s in rev_sig]
            else:
                tid = None
                sig_str = fwd_str
                written_opposite = False
                canon_smi = smi
                canon_stripped = res.stripped_smiles or smi
                tokens = [{"token": n, "sign": s} for n, s in raw_sig]

        human_label = sig_str
        n_reactions = 0
        top_ec3 = ""
        if tid:
            row = (
                self._get_conn()
                .execute(
                    "SELECT human_label, n_reactions, top_ec3 FROM transformation_types "
                    "WHERE transformation_id = ?",
                    (tid,),
                )
                .fetchone()
            )
            if row is not None:
                human_label = row["human_label"]
                n_reactions = int(row["n_reactions"])
                top_ec3 = row["top_ec3"] or ""

        return {
            "status": "ok",
            "transformation_id": tid,
            "signature": sig_str,
            "human_label": human_label,
            "n_reactions_in_db": n_reactions,
            "top_ec3": top_ec3,
            "written_opposite_to_label": written_opposite,
            "has_wildcard": bool(res.has_wildcard),
            "canonical_rxn_smiles": canon_smi,
            "canonical_stripped_smiles": canon_stripped,
            "cofactor_tags": dict(res.cofactor),
            "exact_cofactor_tags": dict(res.exact_cofactor),
            "energy_coupling": res.energy_coupling,
            "delta": dict(res.delta),
            "residual": res.residual,
            "tokens": tokens,
        }

    def classify_reaction_smiles(
        self, rxn_smiles: str, limit: int = 25, offset: int = 0
    ) -> dict[str, Any]:
        limit = max(1, min(int(limit), MAX_LIMIT))
        offset = max(0, int(offset))
        info = self._classify_smiles_internal(rxn_smiles)
        matches: list[dict[str, Any]] = []
        total = 0
        if info["status"] == "ok" and info["transformation_id"]:
            res = self.get_transformation_reactions(
                info["transformation_id"], limit=limit, offset=offset
            )
            matches = res["reactions"]
            total = res["total"]
        return {
            "classification": info,
            "total_matches": total,
            "limit": limit,
            "offset": offset,
            "reactions": matches,
        }

    # ------------------------------------------------------------------
    # Function 2: Within-Type Seed-Reaction Similarity Search
    # ------------------------------------------------------------------
    def _fetch_reactions_by_ids(self, rxn_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not rxn_ids:
            return {}
        conn = self._get_conn()
        placeholders = ",".join("?" for _ in rxn_ids)
        rows = conn.execute(
            f"""
            SELECT r.rxn_id, r.transformation_id, r.written_opposite_to_label,
                   r.residual, r.cofactor_tags, r.exact_cofactor_tags, r.energy_coupling,
                   r.ec, r.name, r.definition, r.rxn_smiles, r.canonical_rxn_smiles,
                   t.signature, t.human_label
            FROM reactions r
            LEFT JOIN transformation_types t ON t.transformation_id = r.transformation_id
            WHERE r.rxn_id IN ({placeholders})
            """,
            rxn_ids,
        ).fetchall()
        return {row["rxn_id"]: dict(row) for row in rows}

    def _cofactor_fp_idxs(self, tid: str, cofactor_names: set[str]) -> np.ndarray:
        if not cofactor_names:
            return self.tid_to_fp_idxs.get(tid, np.zeros((0,), dtype=np.int32))
        conn = self._get_conn()
        placeholders = ",".join("?" for _ in cofactor_names)
        rows = conn.execute(
            f"""
            SELECT DISTINCT r.fp_idx
            FROM reactions r
            JOIN reaction_cofactors rc ON rc.rxn_id = r.rxn_id
            WHERE r.transformation_id = ?
              AND r.status = 'ok'
              AND r.fp_idx IS NOT NULL
              AND rc.cofactor_tag IN ({placeholders})
            """,
            [tid] + sorted(cofactor_names),
        ).fetchall()
        return np.array([int(r["fp_idx"]) for r in rows], dtype=np.int32)

    def _database_search_seed(
        self,
        rxn_id: str,
        metric: str,
        conn: sqlite3.Connection,
        drfp_mat: np.ndarray,
        drfp_pop_arr: np.ndarray,
        ecfp_unit_mat: np.ndarray,
        ecfp_norm_arr: np.ndarray,
    ) -> _SearchSeed:
        """Prepare a validated query seed and its direction-aligned fingerprints."""
        exclude_fp_idx = None
        seed_rxnfp_vec = None
        seed_has_wildcard = False
        query_stripped_smi = ""
        seed_coupling = ""
        row = self._database_seed_row(conn, rxn_id)

        fp_idx = int(row["fp_idx"])
        exclude_fp_idx = fp_idx
        seed_has_wildcard = bool(row["has_wildcard"])
        seed_coupling = row["energy_coupling"] or ""
        query_stripped_smi = self.fp_idx_to_stripped[fp_idx] or (
            row["canonical_rxn_smiles"] or ""
        )
        q_drfp_packed = drfp_mat[fp_idx]
        q_drfp_pop = int(drfp_pop_arr[fp_idx])
        q_ecfp_unit = ecfp_unit_mat[fp_idx]
        q_ecfp_norm = float(ecfp_norm_arr[fp_idx])

        if metric == "rxnfp":
            if not bool(self.rxnfp_mask[fp_idx]):
                raise ValidationError(
                    f"RXNFP embedding is not available for {rxn_id}; use substrate, drfp, or hybrid"
                )
            seed_rxnfp_vec = self.rxnfp_unit[fp_idx]

        seed_tid = row["transformation_id"]
        seed_cofactors = {
            item.rsplit(":", 1)[0].strip()
            for item in (row["cofactor_tags"] or "").split(";")
            if ":" in item
        }
        seed_signed_tokens = self.tid_to_signed_tokens.get(seed_tid, frozenset())
        seed_info = {
            "source": "database",
            "rxn_id": row["rxn_id"],
            "name": row["name"] or "",
            "ec": row["ec"] or "",
            "transformation_id": seed_tid,
            "signature": row["signature"] or "",
            "human_label": row["human_label"] or "",
            "energy_coupling": seed_coupling,
            "cofactor_tags": sorted(seed_cofactors),
            "direction_aligned": bool(row["written_opposite_to_label"]),
            "has_wildcard": seed_has_wildcard,
            "canonical_rxn_smiles": row["canonical_rxn_smiles"] or "",
            "rxnfp_available": bool(self.rxnfp_mask[fp_idx]),
        }
        return _SearchSeed(
            exclude_fp_idx=exclude_fp_idx,
            seed_rxnfp_vec=seed_rxnfp_vec,
            seed_has_wildcard=seed_has_wildcard,
            query_stripped_smi=query_stripped_smi,
            seed_coupling=seed_coupling,
            q_drfp_packed=q_drfp_packed,
            q_drfp_pop=q_drfp_pop,
            q_ecfp_unit=q_ecfp_unit,
            q_ecfp_norm=q_ecfp_norm,
            seed_tid=seed_tid,
            seed_cofactors=seed_cofactors,
            seed_signed_tokens=seed_signed_tokens,
            seed_info=seed_info,
        )

    def _custom_search_seed(
        self, rxn_smiles: str, metric: str, broaden: bool, use_stripped_fp: bool
    ) -> _SearchSeed:
        """Prepare a validated query seed and its direction-aligned fingerprints."""
        exclude_fp_idx = None
        seed_rxnfp_vec = None
        seed_has_wildcard = False
        query_stripped_smi = ""
        seed_coupling = ""
        if metric == "rxnfp":
            raise ValidationError(
                "RXNFP cosine is only available for database rxn_id seeds; "
                "use substrate, drfp, or hybrid for custom SMILES queries"
            )
        cls_info = self._classify_smiles_internal(rxn_smiles)
        query_unbalanced = False
        if cls_info["status"] != "ok":
            if cls_info["status"] == "unbalanced" and broaden and ">>" in rxn_smiles:
                # Graceful degradation for slightly unbalanced custom queries:
                # fall back to corpus-level substrate/DRFP ranking with an explicit flag.
                query_unbalanced = True
                seed_tid = None
                seed_has_wildcard = "*" in rxn_smiles
                seed_coupling = ""
                canon_smi = rxn_smiles.strip()
                query_stripped_smi = canon_smi
                fp_smi = canon_smi
                fp = featurize_single_reaction(fp_smi)
                q_drfp_packed = fp["drfp_packed"]
                q_drfp_pop = int(fp["drfp_popcount"])
                q_ecfp_unit = fp["ecfp4_diff_unit"]
                q_ecfp_norm = float(fp["ecfp4_diff_norm"])
                seed_cofactors = set()
                seed_signed_tokens = frozenset()
                seed_info = {
                    "source": "custom_smiles",
                    "rxn_id": None,
                    "name": "Custom query reaction (unbalanced fallback)",
                    "ec": "",
                    "transformation_id": None,
                    "signature": "",
                    "human_label": "unbalanced_fallback",
                    "energy_coupling": "",
                    "cofactor_tags": [],
                    "direction_aligned": False,
                    "has_wildcard": seed_has_wildcard,
                    "query_unbalanced": True,
                    "canonical_rxn_smiles": canon_smi,
                    "rxnfp_available": False,
                }
            else:
                raise ValidationError(
                    f"Seed reaction could not be classified (status={cls_info['status']})"
                )
        else:
            seed_tid = cls_info["transformation_id"]
            seed_has_wildcard = bool(cls_info.get("has_wildcard", False))
            seed_coupling = cls_info.get("energy_coupling", "") or ""
            canon_smi = cls_info["canonical_rxn_smiles"]
            query_stripped_smi = cls_info.get("canonical_stripped_smiles") or canon_smi
            fp_smi = query_stripped_smi if use_stripped_fp else canon_smi
            fp = featurize_single_reaction(fp_smi)
            q_drfp_packed = fp["drfp_packed"]
            q_drfp_pop = int(fp["drfp_popcount"])
            q_ecfp_unit = fp["ecfp4_diff_unit"]
            q_ecfp_norm = float(fp["ecfp4_diff_norm"])
            seed_cofactors = set(cls_info["cofactor_tags"].keys())
            seed_signed_tokens = frozenset(
                (t["token"], int(t["sign"])) for t in cls_info["tokens"]
            )
            seed_info = {
                "source": "custom_smiles",
                "rxn_id": None,
                "name": "Custom query reaction",
                "ec": "",
                "transformation_id": seed_tid,
                "signature": cls_info["signature"],
                "human_label": cls_info["human_label"],
                "energy_coupling": seed_coupling,
                "cofactor_tags": sorted(seed_cofactors),
                "direction_aligned": bool(cls_info["written_opposite_to_label"]),
                "has_wildcard": seed_has_wildcard,
                "query_unbalanced": False,
                "canonical_rxn_smiles": canon_smi,
                "rxnfp_available": False,
            }
        return _SearchSeed(
            exclude_fp_idx=exclude_fp_idx,
            seed_rxnfp_vec=seed_rxnfp_vec,
            seed_has_wildcard=seed_has_wildcard,
            query_stripped_smi=query_stripped_smi,
            seed_coupling=seed_coupling,
            q_drfp_packed=q_drfp_packed,
            q_drfp_pop=q_drfp_pop,
            q_ecfp_unit=q_ecfp_unit,
            q_ecfp_norm=q_ecfp_norm,
            seed_tid=seed_tid,
            seed_cofactors=seed_cofactors,
            seed_signed_tokens=seed_signed_tokens,
            seed_info=seed_info,
        )

    def search_similar_reactions(
        self,
        rxn_id: str = "",
        rxn_smiles: str = "",
        metric: str = "substrate",
        top_k: int = 20,
        same_cofactor: bool = False,
        broaden: bool = False,
        strip_cofactors: bool = True,
        include_wildcards: bool = False,
        energy_coupling: str = "",
        exclude_uncoupled_hydrolysis: bool | None = None,
        min_size_ratio: float = 0.0,
        max_size_expansion: float | None = None,
        exclude_self_condensation: bool = False,
        match_charge: bool = False,
        deduplicate_scaffolds: bool = False,
        require_mappable: bool = False,
        allowed_rxn_ids: set[str] | None = None,
        exclude_rxn_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        rxn_id = (rxn_id or "").strip()
        rxn_smiles = (rxn_smiles or "").strip()
        metric = (metric or "substrate").strip().lower()
        energy_coupling = (energy_coupling or "").strip().lower()
        min_size_ratio = max(0.0, min(float(min_size_ratio or 0.0), 1.0))
        max_exp = (
            float(max_size_expansion) if max_size_expansion not in (None, "") else None
        )
        if max_exp is not None and max_exp <= 0.0:
            raise ValidationError("max_size_expansion must be > 0")
        top_k = max(1, min(int(top_k), MAX_TOP_K))

        if metric not in VALID_METRICS:
            raise ValidationError(
                f"Invalid metric: {metric} (choose substrate, substrate_min, drfp, ecfp4_diff, hybrid, or rxnfp)"
            )
        if bool(rxn_id) == bool(rxn_smiles):
            raise ValidationError("Provide exactly one of rxn_id or rxn_smiles")
        valid_couplings = {
            "",
            "auto",
            "atp",
            "atp_amp_ppi",
            "atp_adp_pi",
            "atp_phospho",
            "ntp_other",
            "thioester",
            "redox",
            "group_donor",
            "hydrolysis_uncoupled",
            "uncoupled",
        }
        if energy_coupling not in valid_couplings:
            raise ValidationError(f"Invalid energy_coupling: {energy_coupling}")

        use_stripped_fp = bool(
            strip_cofactors or metric in ("substrate", "substrate_min", "combined")
        )
        drfp_mat = self.stripped_drfp_packed if use_stripped_fp else self.drfp_packed
        drfp_pop_arr = (
            self.stripped_drfp_popcount if use_stripped_fp else self.drfp_popcount
        )
        ecfp_unit_mat = (
            self.stripped_ecfp4_diff_unit if use_stripped_fp else self.ecfp4_diff_unit
        )
        ecfp_norm_arr = (
            self.stripped_ecfp4_diff_norm if use_stripped_fp else self.ecfp4_diff_norm
        )

        conn = self._get_conn()
        if rxn_id:
            seed = self._database_search_seed(
                rxn_id=rxn_id,
                metric=metric,
                conn=conn,
                drfp_mat=drfp_mat,
                drfp_pop_arr=drfp_pop_arr,
                ecfp_unit_mat=ecfp_unit_mat,
                ecfp_norm_arr=ecfp_norm_arr,
            )
        else:
            seed = self._custom_search_seed(
                rxn_smiles=rxn_smiles,
                metric=metric,
                broaden=broaden,
                use_stripped_fp=use_stripped_fp,
            )

        # Resolve auto energy_coupling & smart hydrolysis exclusion
        resolved_coupling = energy_coupling
        if resolved_coupling == "auto":
            resolved_coupling = (
                seed.seed_coupling
                if seed.seed_coupling not in ("", "uncoupled")
                else ""
            )
        if exclude_uncoupled_hydrolysis is None:
            resolved_excl_hyd = bool(
                resolved_coupling
                and resolved_coupling != "hydrolysis_uncoupled"
                and seed.seed_coupling != "hydrolysis_uncoupled"
            )
        else:
            resolved_excl_hyd = bool(exclude_uncoupled_hydrolysis)

        scope_map, fg_jacc_map, sub_metrics_cache, broadened, allow_wc = (
            self._collect_candidate_pool(
                seed=seed,
                metric=metric,
                top_k=top_k,
                include_wildcards=include_wildcards,
                require_mappable=require_mappable,
                allowed_rxn_ids=allowed_rxn_ids,
                exclude_rxn_ids=exclude_rxn_ids,
                resolved_coupling=resolved_coupling,
                resolved_excl_hyd=resolved_excl_hyd,
                same_cofactor=same_cofactor,
                broaden=broaden,
                min_size_ratio=min_size_ratio,
                max_exp=max_exp,
                exclude_self_condensation=exclude_self_condensation,
                match_charge=match_charge,
                deduplicate_scaffolds=deduplicate_scaffolds,
                drfp_mat=drfp_mat,
                drfp_pop_arr=drfp_pop_arr,
            )
        )

        cand_idxs = np.array(sorted(scope_map.keys()), dtype=np.int32)
        if metric == "rxnfp" and len(cand_idxs) > 0:
            cand_idxs = cand_idxs[self.rxnfp_mask[cand_idxs]]

        top_fp_idxs, top_scores, sub_metrics_cache, variant_counts = (
            rank_gated_candidates(
                cand_idxs=cand_idxs,
                scope_map=scope_map,
                fg_jacc_map=fg_jacc_map,
                metric=metric,
                top_k=top_k,
                query_stripped_smi=seed.query_stripped_smi,
                cand_stripped_smiles=self.fp_idx_to_stripped,
                q_drfp_packed=seed.q_drfp_packed,
                q_drfp_pop=seed.q_drfp_pop,
                drfp_mat=drfp_mat,
                drfp_pop_arr=drfp_pop_arr,
                q_ecfp_unit=seed.q_ecfp_unit,
                q_ecfp_norm=seed.q_ecfp_norm,
                ecfp_unit_mat=ecfp_unit_mat,
                ecfp_norm_arr=ecfp_norm_arr,
                seed_rxnfp_vec=seed.seed_rxnfp_vec,
                rxnfp_unit_mat=self.rxnfp_unit,
                min_size_ratio=min_size_ratio,
                max_size_expansion=max_exp,
                exclude_self_condensation=exclude_self_condensation,
                match_charge=match_charge,
                deduplicate_scaffolds=deduplicate_scaffolds,
            )
        )

        if len(top_fp_idxs) == 0:
            return {
                "seed": seed.seed_info,
                "metric": metric,
                "same_cofactor": same_cofactor,
                "strip_cofactors": use_stripped_fp,
                "include_wildcards": allow_wc,
                "broadened": broadened,
                "candidate_pool_size": int(len(cand_idxs)),
                "hits": [],
            }

        top_drfp = drfp_tanimoto_batch(
            seed.q_drfp_packed,
            seed.q_drfp_pop,
            drfp_mat[top_fp_idxs],
            drfp_pop_arr[top_fp_idxs],
        )
        top_hybrid = hybrid_cosine_batch(
            seed.q_ecfp_unit,
            seed.q_ecfp_norm,
            seed.q_drfp_packed,
            seed.q_drfp_pop,
            ecfp_unit_mat[top_fp_idxs],
            ecfp_norm_arr[top_fp_idxs],
            drfp_mat[top_fp_idxs],
            drfp_pop_arr[top_fp_idxs],
        )

        hits = self._render_ranked_hits(
            seed=seed,
            top_fp_idxs=top_fp_idxs,
            top_scores=top_scores,
            top_drfp=top_drfp,
            top_hybrid=top_hybrid,
            sub_metrics_cache=sub_metrics_cache,
            variant_counts=variant_counts,
            scope_map=scope_map,
        )

        return {
            "seed": seed.seed_info,
            "metric": metric,
            "same_cofactor": same_cofactor,
            "strip_cofactors": use_stripped_fp,
            "include_wildcards": allow_wc,
            "broadened": broadened,
            "candidate_pool_size": int(len(cand_idxs)),
            "hits": hits,
        }
