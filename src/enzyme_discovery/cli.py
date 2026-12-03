"""Unified CLI (`enzdisc`) for database-driven enzyme discovery."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from enzyme_discovery.chemistry.census import run_census
from enzyme_discovery.corpus.modelseed_builder import build_modelseed_corpus
from enzyme_discovery.mapping.enzyme_mapper import map_reactions_to_enzymes
from enzyme_discovery.pipeline import classify_reaction, discover_enzymes
from enzyme_discovery.retrieval.engine import TransformationSearchEngine
from enzyme_discovery.retrieval.index_builder import build_index
from enzyme_discovery.web.server import create_server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="enzdisc", description="Database-driven enzyme discovery CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_corp = sub.add_parser("build-corpus", help="Build ModelSEED reaction corpus from raw TSVs")
    p_corp.add_argument("--modelseed-dir", default=None)
    p_corp.add_argument("--out", default="data/modelseed_reactions.tsv")

    p_cls = sub.add_parser("classify", help="Run Stage-1 v3 transformation & energy-coupling census")
    p_cls.add_argument("--corpus", default="data/modelseed_reactions.tsv")
    p_cls.add_argument("--outdir", default="data")
    p_cls.add_argument("--compound-db", default=None)
    p_cls.add_argument("--workers", type=int, default=8)
    p_cls.add_argument("--wildcard", choices=("balanced_methyl", "exclude", "methyl"), default="balanced_methyl")

    p_idx = sub.add_parser("build-index", help="Build SQLite + full/cofactor-stripped fingerprint store")
    p_idx.add_argument("--data-dir", default="data")
    p_idx.add_argument("--workers", type=int, default=8)
    p_idx.add_argument("--db-only", action="store_true")
    p_idx.add_argument("--rxnfp-parquet", default=None)
    p_idx.add_argument("--rxnfp-npy", default=None)

    p_sch = sub.add_parser("search", help="Retrieve similar reactions via Stage 1 + Stage 2a/2b")
    p_sch.add_argument("--smiles", default="")
    p_sch.add_argument("--rxn-id", default="")
    p_sch.add_argument("--data-dir", default="data")
    p_sch.add_argument(
        "--metric",
        default="substrate",
        choices=("substrate", "substrate_min", "drfp", "ecfp4_diff", "hybrid", "rxnfp", "combined"),
    )
    p_sch.add_argument("--top-k", type=int, default=20)
    p_sch.add_argument("--energy-coupling", default="")
    p_sch.add_argument("--same-cofactor", action="store_true")
    p_sch.add_argument("--strip-cofactors", action="store_true")
    p_sch.add_argument("--exclude-uncoupled-hydrolysis", action="store_true")
    p_sch.add_argument("--exclude-self-condensation", action="store_true")
    p_sch.add_argument("--min-size-ratio", type=float, default=0.0)
    p_sch.add_argument("--max-size-expansion", type=float, default=None)
    p_sch.add_argument("--include-wildcards", action="store_true")
    p_sch.add_argument("--broaden", action="store_true")
    p_sch.add_argument("--out-tsv", default="")

    p_map = sub.add_parser("map-enzymes", help="Map retrieved reactions to reviewed-first UniProt enzymes")
    p_map.add_argument("--hits-tsv", required=True)
    p_map.add_argument("--corpus", default="data/modelseed_reactions.tsv")
    p_map.add_argument("--outdir", required=True)
    p_map.add_argument("--budget", type=int, default=60)
    p_map.add_argument("--max-per-reaction", type=int, default=15)

    p_crxn = sub.add_parser("classify-rxn", help="Classify a single reaction SMILES (zero-setup)")
    p_crxn.add_argument("smiles", help="Reaction SMILES (e.g. 'A.B>>C.D')")
    p_crxn.add_argument("--wildcard", choices=("balanced_methyl", "exclude", "methyl"), default="balanced_methyl")

    p_disc = sub.add_parser("discover", help="One-command enzyme discovery for any target reaction or EC")
    p_disc.add_argument("--smiles", default="", help="Target reaction SMILES ('A.B>>C.D')")
    p_disc.add_argument("--substrates", default="", help="Comma-separated substrate SMILES")
    p_disc.add_argument("--products", default="", help="Comma-separated product SMILES")
    p_disc.add_argument("--rxn-id", default="", help="ModelSEED reaction ID seed")
    p_disc.add_argument("--ec", default="", help="EC number/prefix seed (e.g. 6.3.1.2)")
    p_disc.add_argument("--data-dir", default="data")
    p_disc.add_argument(
        "--metric",
        default="substrate",
        choices=("substrate", "substrate_min", "drfp", "ecfp4_diff", "hybrid", "rxnfp", "combined"),
    )
    p_disc.add_argument("--top-k", type=int, default=20)
    p_disc.add_argument("--energy-coupling", default="")
    p_disc.add_argument("--same-cofactor", action="store_true")
    p_disc.add_argument("--no-strip-cofactors", action="store_true")
    p_disc.add_argument("--allow-uncoupled-hydrolysis", action="store_true")
    p_disc.add_argument("--exclude-self-condensation", action="store_true")
    p_disc.add_argument("--min-size-ratio", type=float, default=0.0)
    p_disc.add_argument("--max-size-expansion", type=float, default=1.8)
    p_disc.add_argument("--include-wildcards", action="store_true")
    p_disc.add_argument("--require-mappable", action="store_true", help="Restrict hits to reactions with Rhea/MetaCyc/KEGG/EC xrefs")
    p_disc.add_argument("--no-broaden", action="store_true")
    p_disc.add_argument("--map-enzymes", action="store_true", help="Also run Stage-3 UniProt mapping & cohort sampling")
    p_disc.add_argument("--budget", type=int, default=60)
    p_disc.add_argument("--max-per-reaction", type=int, default=15)
    p_disc.add_argument("--outdir", default="")

    p_srv = sub.add_parser("serve", help="Launch local loopback HTTP API and web demo")
    p_srv.add_argument("--data-dir", default="data")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    args = ap.parse_args(argv)

    if args.cmd == "build-corpus":
        res = build_modelseed_corpus(modelseed_dir=args.modelseed_dir, out_tsv=args.out)
        print(json.dumps(res, indent=2))
    elif args.cmd == "classify":
        res = run_census(
            corpus_tsv=args.corpus,
            outdir=args.outdir,
            compound_db=args.compound_db,
            workers=args.workers,
            wildcard=args.wildcard,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "build-index":
        d = Path(args.data_dir)
        res = build_index(
            signatures_tsv=d / "transformation_signatures.tsv",
            assignments_tsv=d / "transformation_assignments.tsv",
            scores_tsv=d / "modelseed_reactions.tsv",
            db_path=d / "transformation_search.db",
            fp_path=d / "fingerprints.npz",
            rxnfp_parquet=Path(args.rxnfp_parquet) if args.rxnfp_parquet else Path("/nonexistent"),
            rxnfp_npy=Path(args.rxnfp_npy) if args.rxnfp_npy else Path("/nonexistent"),
            workers=args.workers,
            db_only=args.db_only,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "search":
        d = Path(args.data_dir)
        eng = TransformationSearchEngine(
            db_path=d / "transformation_search.db",
            fp_path=d / "fingerprints.npz",
        )
        try:
            res = eng.search_similar_reactions(
                rxn_id=args.rxn_id,
                rxn_smiles=args.smiles,
                metric=args.metric,
                top_k=args.top_k,
                same_cofactor=args.same_cofactor,
                broaden=args.broaden,
                strip_cofactors=args.strip_cofactors,
                include_wildcards=args.include_wildcards,
                energy_coupling=args.energy_coupling,
                exclude_uncoupled_hydrolysis=args.exclude_uncoupled_hydrolysis,
                min_size_ratio=args.min_size_ratio,
                max_size_expansion=args.max_size_expansion,
                exclude_self_condensation=args.exclude_self_condensation,
            )
        finally:
            eng.close()
        if args.out_tsv and res["hits"]:
            out_p = Path(args.out_tsv)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(res["hits"][0].keys()), delimiter="\t")
                w.writeheader()
                w.writerows(res["hits"])
        print(json.dumps(res, indent=2))
    elif args.cmd == "map-enzymes":
        with open(args.hits_tsv, newline="") as fh:
            hit_ids = [r["rxn_id"] for r in csv.DictReader(fh, delimiter="\t")]
        wanted = set(hit_ids)
        meta = {}
        with open(args.corpus, newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if r["rxn_id"] in wanted:
                    meta[r["rxn_id"]] = r
        rxns = [meta[rid] for rid in hit_ids if rid in meta]
        res = map_reactions_to_enzymes(
            rxns, args.outdir, total_budget=args.budget, max_per_reaction=args.max_per_reaction
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "classify-rxn":
        res = classify_reaction(args.smiles, wildcard=args.wildcard)
        print(json.dumps(res, indent=2))
    elif args.cmd == "discover":
        d = Path(args.data_dir)
        subs = [s.strip() for s in args.substrates.split(",") if s.strip()] if args.substrates else None
        prods = [s.strip() for s in args.products.split(",") if s.strip()] if args.products else None
        res = discover_enzymes(
            rxn_smiles=args.smiles,
            substrates=subs,
            products=prods,
            rxn_id=args.rxn_id,
            ec=args.ec,
            db_path=d / "transformation_search.db",
            fp_path=d / "fingerprints.npz",
            reactions_tsv=d / "modelseed_reactions.tsv",
            metric=args.metric,
            top_k=args.top_k,
            energy_coupling=args.energy_coupling,
            same_cofactor=args.same_cofactor,
            strip_cofactors=not args.no_strip_cofactors,
            broaden=not args.no_broaden,
            include_wildcards=args.include_wildcards,
            exclude_uncoupled_hydrolysis=not args.allow_uncoupled_hydrolysis,
            min_size_ratio=args.min_size_ratio,
            max_size_expansion=args.max_size_expansion if args.max_size_expansion > 0 else None,
            exclude_self_condensation=args.exclude_self_condensation,
            require_mappable=args.require_mappable,
            map_enzymes=args.map_enzymes,
            total_budget=args.budget,
            max_per_reaction=args.max_per_reaction,
            out_dir=args.outdir or None,
        )
        print(json.dumps(res, indent=2, default=str))
    elif args.cmd == "serve":
        d = Path(args.data_dir)
        srv = create_server(
            host=args.host,
            port=args.port,
            db_path=d / "transformation_search.db",
            fp_path=d / "fingerprints.npz",
        )
        print(f"Serving enzyme_discovery on http://{args.host}:{args.port}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()


if __name__ == "__main__":
    main()
