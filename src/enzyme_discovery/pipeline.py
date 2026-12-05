"""High-level, self-contained enzyme discovery pipeline for any target reaction or enzyme.

Provides a single unified entry point (`EnzymeDiscoveryPipeline` and the
convenience functions `classify_reaction` and `discover_enzymes`) that works
out-of-the-box for any biochemical transformation across all EC classes:

    from enzyme_discovery import discover_enzymes

    res = discover_enzymes(
        rxn_smiles="O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O",
        energy_coupling="atp_adp_pi",
        max_size_expansion=1.8,
        exclude_self_condensation=True,
        top_k=15,
    )
"""

from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path
from typing import Any

from enzyme_discovery.chemistry import fg_panel as F
from enzyme_discovery.mapping.reaction_metadata import merge_variant_metadata
from enzyme_discovery.mapping.enzyme_mapper import map_reactions_to_enzymes
from enzyme_discovery.retrieval.engine import TransformationSearchEngine


def _write_discovery_outputs(
    out_dir: Path | str, out: dict[str, Any], hits: list[dict[str, Any]]
) -> None:
    """Write the summary and retrieved-reaction table in their existing formats."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "discovery_summary.json").write_text(
        json.dumps(out, indent=2, default=str) + "\n"
    )
    if hits:
        cols = list(hits[0].keys())
        with open(od / "retrieved_reactions.tsv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
            w.writeheader()
            w.writerows(hits)


def classify_reaction(
    rxn_smiles: str,
    *,
    wildcard: str = "balanced_methyl",
    compound_db: str | None = None,
) -> dict[str, Any]:
    """Classify any reaction SMILES using the self-contained v3 FG panel.

    Works out-of-the-box without requiring a local ModelSEED checkout (uses the
    bundled ``cofactors_default.json`` table unless ``compound_db`` is provided).
    """
    cof_table = F.load_cofactor_table(compound_db)
    sides = F.split_rxn(rxn_smiles)
    if sides is None:
        return {"status": "no_arrow", "rxn_smiles": rxn_smiles}
    lhs, rhs = sides
    feats = {s: F.featurize_species(s, wildcard=wildcard) for s in set(lhs) | set(rhs)}
    res = F.assemble(rxn_smiles, feats, cof_table, wildcard=wildcard)
    sig_tuple = F.signature(res.delta) if res.status == "ok" else ()
    sig_str = F.label(sig_tuple) if (res.status == "ok" and sig_tuple) else ""
    canon_sig, flipped = (
        F.fold(sig_tuple) if (res.status == "ok" and sig_tuple) else ((), False)
    )
    return {
        "status": res.status,
        "signature": sig_str,
        "canonical_signature": F.label(canon_sig) if canon_sig else "",
        "written_opposite_to_canonical": bool(flipped),
        "energy_coupling": res.energy_coupling,
        "cofactor_tags": dict(res.cofactor),
        "exact_cofactor_tags": dict(res.exact_cofactor),
        "residual": res.residual,
        "has_wildcard": bool(res.has_wildcard),
        "stripped_rxn_smiles": res.stripped_smiles,
    }


def build_reaction_smiles(
    *,
    rxn_smiles: str = "",
    substrates: list[str] | None = None,
    products: list[str] | None = None,
) -> str:
    """Normalise either a reaction SMILES or (substrates, products) lists."""
    if rxn_smiles and rxn_smiles.strip():
        return rxn_smiles.strip()
    if substrates and products:
        lhs = ".".join(s.strip() for s in substrates if s and s.strip())
        rhs = ".".join(p.strip() for p in products if p and p.strip())
        if lhs and rhs:
            return f"{lhs}>>{rhs}"
    return ""


class EnzymeDiscoveryPipeline:
    """End-to-end Stages 1 -> 2 -> 3 enzyme discovery engine."""

    def _mapping_reactions(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Load mapping metadata and merge scaffold-variant aliases."""
        wanted: set[str] = set()
        for h in hits:
            wanted.add(h["rxn_id"])
            for mrid in h.get("merged_rxn_ids", ()):
                wanted.add(mrid)
        meta: dict[str, dict] = {}
        if self.reactions_tsv.is_file():
            with open(self.reactions_tsv, newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    if row["rxn_id"] in wanted:
                        meta[row["rxn_id"]] = row
        else:
            warnings.warn(
                f"reactions_tsv not found at {self.reactions_tsv}; "
                "Rhea/MetaCyc/KEGG alias resolution will be skipped (EC-only fallback).",
                RuntimeWarning,
                stacklevel=3,
            )
        rxns: list[dict] = []
        for h in hits:
            rid = h["rxn_id"]
            base = dict(meta.get(rid, h))
            # Harvest aliases/ECs from scaffold-collapsed variants (e.g. NADP+/enantiomers)
            merged = [
                m for m in h.get("merged_rxn_ids", (rid,)) if m != rid and m in meta
            ]
            merge_variant_metadata(base, merged, meta)
            rxns.append(base)
        return rxns

    def _lookup_ec_reactions(self, ec: str, top_k: int) -> dict[str, Any]:
        """Retrieve reactions for an EC prefix in database order."""
        conn = self.engine._get_conn()
        like = ec.strip() + "%"
        rows = conn.execute(
            """
            SELECT rxn_id, transformation_id, energy_coupling, ec, name,
                   definition, canonical_rxn_smiles
            FROM reactions
            WHERE status = 'ok' AND ec LIKE ?
            ORDER BY rxn_id
            LIMIT ?
            """,
            (like, top_k),
        ).fetchall()
        hits = [
            {
                "rxn_id": r["rxn_id"],
                "transformation_id": r["transformation_id"],
                "energy_coupling": r["energy_coupling"],
                "ec": r["ec"],
                "name": r["name"],
                "definition": r["definition"],
                "rxn_smiles": r["canonical_rxn_smiles"],
                "score": 1.0,
            }
            for r in rows
        ]
        retrieval: dict[str, Any] = {
            "query": {"ec": ec.strip()},
            "mode": "ec_lookup",
            "hits": hits,
            "n_hits": len(hits),
        }
        return retrieval

    def __init__(
        self,
        db_path: Path | str = "data/transformation_search.db",
        fp_path: Path | str = "data/fingerprints.npz",
        reactions_tsv: Path | str = "data/modelseed_reactions.tsv",
        compound_db: str | None = None,
    ):
        self.db_path = Path(db_path)
        self.fp_path = Path(fp_path)
        self.reactions_tsv = Path(reactions_tsv)
        self.engine = TransformationSearchEngine(
            db_path=self.db_path,
            fp_path=self.fp_path,
            compound_db=compound_db,
            read_only=True,
        )

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> "EnzymeDiscoveryPipeline":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def discover(
        self,
        *,
        rxn_smiles: str = "",
        rxn_id: str = "",
        substrates: list[str] | None = None,
        products: list[str] | None = None,
        ec: str = "",
        metric: str = "substrate",
        top_k: int = 20,
        energy_coupling: str = "",
        same_cofactor: bool = False,
        strip_cofactors: bool = True,
        broaden: bool = True,
        include_wildcards: bool = False,
        exclude_uncoupled_hydrolysis: bool | None = None,
        min_size_ratio: float = 0.0,
        max_size_expansion: float | None = 1.8,
        exclude_self_condensation: bool = False,
        match_charge: bool = False,
        deduplicate_scaffolds: bool = True,
        require_mappable: bool = False,
        map_enzymes: bool = False,
        total_budget: int = 60,
        max_per_reaction: int = 15,
        out_dir: Path | str | None = None,
        offline: bool = False,
    ) -> dict[str, Any]:
        """Run Stages 1-2 (and optionally Stage 3) for any target reaction or EC."""
        resolved_smi = build_reaction_smiles(
            rxn_smiles=rxn_smiles, substrates=substrates, products=products
        )

        if not resolved_smi and not rxn_id and not ec:
            raise ValueError(
                "Provide one of: rxn_smiles, (substrates + products), rxn_id, or ec"
            )

        if ec and not resolved_smi and not rxn_id:
            retrieval = self._lookup_ec_reactions(ec, top_k)

        else:
            retrieval = self.engine.search_similar_reactions(
                rxn_id=rxn_id,
                rxn_smiles=resolved_smi,
                metric=metric,
                top_k=top_k,
                same_cofactor=same_cofactor,
                broaden=broaden,
                strip_cofactors=strip_cofactors,
                include_wildcards=include_wildcards,
                energy_coupling=energy_coupling,
                exclude_uncoupled_hydrolysis=exclude_uncoupled_hydrolysis,
                min_size_ratio=min_size_ratio,
                max_size_expansion=max_size_expansion,
                exclude_self_condensation=exclude_self_condensation,
                match_charge=match_charge,
                deduplicate_scaffolds=deduplicate_scaffolds,
                require_mappable=require_mappable,
            )

        out: dict[str, Any] = {"retrieval": retrieval, "enzyme_mapping": None}
        hits = retrieval.get("hits", [])

        if map_enzymes and hits:
            if out_dir is None:
                raise ValueError("out_dir must be provided when map_enzymes=True")
            rxns = self._mapping_reactions(hits)

            rxn_ranks = {
                h["rxn_id"]: int(h.get("rank", i + 1)) for i, h in enumerate(hits)
            }
            rxn_scores = {
                h["rxn_id"]: float(h.get("sp_rms_tanimoto", h.get("score", 1.0)))
                for h in hits
            }
            rxn_scopes = {
                h["rxn_id"]: str(h.get("match_scope", "same_type")) for h in hits
            }
            out["enzyme_mapping"] = map_reactions_to_enzymes(
                rxns,
                Path(out_dir) / "enzymes",
                total_budget=total_budget,
                max_per_reaction=max_per_reaction,
                rxn_ranks=rxn_ranks,
                rxn_scores=rxn_scores,
                rxn_scopes=rxn_scopes,
                offline=offline,
            )

        if out_dir is not None:
            _write_discovery_outputs(out_dir, out, hits)

        return out


def discover_enzymes(**kwargs: Any) -> dict[str, Any]:
    """One-call convenience wrapper around :class:`EnzymeDiscoveryPipeline`."""
    db_path = kwargs.pop("db_path", "data/transformation_search.db")
    fp_path = kwargs.pop("fp_path", "data/fingerprints.npz")
    reactions_tsv = kwargs.pop("reactions_tsv", "data/modelseed_reactions.tsv")
    compound_db = kwargs.pop("compound_db", None)
    with EnzymeDiscoveryPipeline(
        db_path=db_path,
        fp_path=fp_path,
        reactions_tsv=reactions_tsv,
        compound_db=compound_db,
    ) as pipe:
        return pipe.discover(**kwargs)
