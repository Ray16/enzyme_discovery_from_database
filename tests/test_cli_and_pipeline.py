"""Smoke tests for the high-level pipeline API and `enzdisc` CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from enzyme_discovery import build_reaction_smiles, classify_reaction, discover_enzymes

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"


def test_build_reaction_smiles():
    smi = build_reaction_smiles(
        substrates=["O=C(O)CCCC(=O)O", "NCCCCCN"],
        products=["O=C(O)CCCC(=O)NCCCCCN", "O"],
    )
    assert smi == "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O"


def test_classify_reaction_top_level():
    res = classify_reaction("CCO>>CC=O.[HH]")
    assert res["status"] == "ok"
    assert "+aldehyde" in res["signature"]
    assert "-alcohol" in res["signature"]


def test_discover_enzymes_smiles_and_ec(tmp_path):
    if not DB_PATH.is_file() or not FP_PATH.is_file():
        pytest.skip("ModelSEED index not built yet")
    # By substrate/product pair
    out = discover_enzymes(
        substrates=["O=C(O)CCCC(=O)O", "NCCCCCN"],
        products=["O=C(O)CCCC(=O)NCCCCCN", "O"],
        db_path=DB_PATH,
        fp_path=FP_PATH,
        energy_coupling="atp_adp_pi",
        max_size_expansion=1.8,
        exclude_self_condensation=True,
        top_k=10,
        out_dir=tmp_path / "run_amide",
    )
    assert len(out["retrieval"]["hits"]) > 0
    assert (tmp_path / "run_amide" / "retrieved_reactions.tsv").is_file()
    assert (tmp_path / "run_amide" / "discovery_summary.json").is_file()

    # By EC number
    out_ec = discover_enzymes(
        ec="6.3.1.2",
        db_path=DB_PATH,
        fp_path=FP_PATH,
        top_k=5,
    )
    assert out_ec["retrieval"]["mode"] == "ec_lookup"
    assert len(out_ec["retrieval"]["hits"]) > 0


def test_cli_classify_rxn():
    proc = subprocess.run(
        [sys.executable, "-m", "enzyme_discovery.cli", "classify-rxn", "CCO>>CC=O.[HH]"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["status"] == "ok"
    assert "+aldehyde" in data["signature"]
