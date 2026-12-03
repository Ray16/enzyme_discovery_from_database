#!/usr/bin/env python
"""Head-to-Head Comparison vs. Selenzyme REST API on Non-Native Multi-Family Targets.

Queries the public Selenzyme REST API (`http://selenzyme.synbiochem.co.uk/REST/Query`)
and `enzyme_discovery` on the same 8 non-native reactions spanning EC 1-6 (the
7 multi-family targets + glutarate-cadaverine amide synthesis), comparing:
  - Expected EC sub-subclass retrieval in Top-10
  - Best matching rank
  - Top-1 retrieved EC and reaction/enzyme description
  - Latency
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from enzyme_discovery import discover_enzymes
from case_study_multi_family import CASES

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "benchmarks" / "outputs"
SELENZYME_URL = "http://selenzyme.synbiochem.co.uk/REST/Query"
EC_RE = re.compile(r"\b([1-6]\.\d+\.\d+\.\d+)\b")


def query_selenzyme(smarts: str, targets: int = 20, timeout: float = 30.0) -> dict:
    t0 = time.time()
    try:
        r = requests.post(
            SELENZYME_URL,
            json={"smarts": smarts, "targets": targets, "host": "83333"},
            timeout=timeout,
        )
        elapsed = round(time.time() - t0, 2)
        if r.status_code != 200:
            return {"ok": False, "error": f"HTTP {r.status_code}", "elapsed_sec": elapsed, "hits": []}
        payload = r.json()
        raw_data = payload.get("data")
        if isinstance(raw_data, str):
            raw_data = json.loads(raw_data)
        if not isinstance(raw_data, dict):
            return {"ok": False, "error": "unexpected payload", "elapsed_sec": elapsed, "hits": []}

        # Selenzyme returns column-oriented dicts keyed by row index string ("0", "1", ...)
        scores = raw_data.get("Score", {})
        ecs = raw_data.get("EC Number", {})
        rxns = raw_data.get("Rxn. ID", {})
        descs = raw_data.get("Description", {})
        seqs = raw_data.get("Seq. ID", {})

        rows = []
        for idx_str in sorted(scores.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999):
            ec_val = str(ecs.get(idx_str, "") or "")
            rows.append({
                "rank": len(rows) + 1,
                "score": scores.get(idx_str),
                "ec": ec_val,
                "rxn_id": str(rxns.get(idx_str, "") or ""),
                "seq_id": str(seqs.get(idx_str, "") or ""),
                "description": str(descs.get(idx_str, "") or "")[:60],
            })
        return {"ok": True, "elapsed_sec": elapsed, "hits": rows[:10]}
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:120], "elapsed_sec": round(time.time() - t0, 2), "hits": []}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_path = REPO_ROOT / "data" / "transformation_search.db"
    fp_path = REPO_ROOT / "data" / "fingerprints.npz"

    ATP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    ADP = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    PI = "O=P(O)(O)O"
    all_cases = list(CASES) + [
        {
            "case_id": "EC6_amide_ligase",
            "title": "Glutarate + cadaverine non-native amide synthesis (ATP->ADP+Pi)",
            "expected_ec_prefix": "6.3.",
            "rxn_smiles": f"O=C(O)CCCC(=O)O.NCCCCCN.{ATP}>>O=C(O)CCCC(=O)NCCCCCN.{ADP}.{PI}",
        }
    ]

    rows = []
    details = {}
    for c in all_cases:
        pref = c["expected_ec_prefix"]
        # 1. enzyme_discovery: zero per-case hand-tuned flags, weight-free substrate ranking
        t0 = time.time()
        ed_out = discover_enzymes(
            rxn_smiles=c["rxn_smiles"],
            db_path=db_path,
            fp_path=fp_path,
            metric="substrate",
            strip_cofactors=True,
            energy_coupling="auto",
            exclude_uncoupled_hydrolysis=None,
            max_size_expansion=1.8,
            deduplicate_scaffolds=True,
            require_mappable=True,
            top_k=10,
        )
        ed_sec = round(time.time() - t0, 2)
        ed_hits = ed_out["retrieval"]["hits"]
        ed_matches = [i + 1 for i, h in enumerate(ed_hits) if pref in (h.get("ec") or "")]

        # 2. Selenzyme REST API
        sel = query_selenzyme(c["rxn_smiles"], targets=20)
        sel_hits = sel["hits"]
        sel_matches = [h["rank"] for h in sel_hits if pref in (h.get("ec") or "")]

        rows.append({
            "case_id": c["case_id"],
            "expected_ec": pref + "*",
            "ed_matches_top10": len(ed_matches),
            "ed_best_rank": ed_matches[0] if ed_matches else None,
            "ed_top1_ec": ed_hits[0].get("ec", "") if ed_hits else "",
            "ed_sec": ed_sec,
            "selenzyme_ok": sel["ok"],
            "selenzyme_matches_top10": len(sel_matches),
            "selenzyme_best_rank": sel_matches[0] if sel_matches else None,
            "selenzyme_top1_ec": sel_hits[0].get("ec", "") if sel_hits else "",
            "selenzyme_sec": sel["elapsed_sec"],
        })
        details[c["case_id"]] = {"enzyme_discovery_top5": ed_hits[:5], "selenzyme_top5": sel_hits[:5]}
        print(
            f"{c['case_id']:24s} | ED: {len(ed_matches):2d}/10 (rank {str(ed_matches[0] if ed_matches else '-'):>2s}, {ed_sec:.2f}s) "
            f"| Selenzyme: {len(sel_matches):2d}/10 (rank {str(sel_matches[0] if sel_matches else '-'):>2s}, {sel['elapsed_sec']:.2f}s, ok={sel['ok']})",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "selenzyme_head_to_head.tsv", sep="\t", index=False)
    (OUT_DIR / "selenzyme_head_to_head.json").write_text(json.dumps(details, indent=2) + "\n")
    print("\nSaved Selenzyme head-to-head to", OUT_DIR / "selenzyme_head_to_head.tsv")


if __name__ == "__main__":
    main()
