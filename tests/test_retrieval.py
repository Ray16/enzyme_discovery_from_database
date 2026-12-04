"""Integration tests for Stage-2a/2b retrieval engine and loopback HTTP server."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from enzyme_discovery.retrieval.engine import TransformationSearchEngine, ValidationError
from enzyme_discovery.web.server import create_server

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "transformation_search.db"
FP_PATH = REPO_ROOT / "data" / "fingerprints.npz"

GLUT_CAD_RXN = "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O"


@pytest.fixture(scope="module")
def engine():
    if not DB_PATH.is_file() or not FP_PATH.is_file():
        pytest.skip("ModelSEED index not built yet")
    eng = TransformationSearchEngine(db_path=DB_PATH, fp_path=FP_PATH, read_only=True)
    yield eng
    eng.close()


def test_index_stats_and_coverage(engine):
    stats = engine.get_stats()
    assert stats["n_reactions_classified"] >= 29000
    assert stats["n_transformation_types"] >= 3000


def test_energy_coupling_and_size_expansion_filters(engine):
    # Uncoupled hydrolysis exclusion
    res_no_hyd = engine.search_similar_reactions(
        rxn_smiles=GLUT_CAD_RXN,
        metric="combined",
        top_k=20,
        strip_cofactors=True,
        exclude_uncoupled_hydrolysis=True,
    )
    assert res_no_hyd["hits"]
    for h in res_no_hyd["hits"]:
        assert h["energy_coupling"] != "hydrolysis_uncoupled"

    # ATP->ADP+Pi + asymmetric size expansion <= 1.8 + no self-condensation
    res_atp = engine.search_similar_reactions(
        rxn_smiles=GLUT_CAD_RXN,
        metric="combined",
        top_k=20,
        strip_cofactors=True,
        energy_coupling="atp_adp_pi",
        max_size_expansion=1.8,
        exclude_self_condensation=True,
    )
    hit_ids = [h["rxn_id"] for h in res_atp["hits"]]
    assert len(hit_ids) >= 5
    for h in res_atp["hits"]:
        assert h["energy_coupling"] == "atp_adp_pi"
        assert h["size_expansion"] <= 1.8 + 1e-6
        assert h["is_self_condensation"] is False
    # Known active amide ligases should be retained
    assert "rxn05123" in hit_ids or "rxn02096" in hit_ids or "rxn23366" in hit_ids
    # Oversized peptidoglycan ligases should be rejected
    assert "rxn01403" not in hit_ids


def test_require_mappable_filters_unannotated_reactions(engine):
    res = engine.search_similar_reactions(
        rxn_smiles=GLUT_CAD_RXN,
        metric="combined",
        top_k=10,
        strip_cofactors=True,
        energy_coupling="atp_adp_pi",
        max_size_expansion=1.8,
        require_mappable=True,
    )
    assert len(res["hits"]) >= 5
    # Every returned hit must be marked mappable in the engine
    for h in res["hits"]:
        fp_i = engine.rxn_id_to_fp_idx[h["rxn_id"]]
        assert bool(engine.fp_idx_to_mappable[fp_i]) is True


def test_validation_rejects_bad_inputs(engine):
    with pytest.raises(ValidationError):
        engine.search_similar_reactions(rxn_smiles="not_a_reaction")
    with pytest.raises(ValidationError):
        engine.search_similar_reactions(rxn_smiles=GLUT_CAD_RXN, metric="bogus")
    with pytest.raises(ValidationError):
        engine.search_similar_reactions(rxn_smiles=GLUT_CAD_RXN, max_size_expansion=-1.0)


def test_candidate_restrictions_precede_ranking_and_variant_merging(engine):
    options = dict(rxn_smiles=GLUT_CAD_RXN, metric="substrate", top_k=5,
                   broaden=True, deduplicate_scaffolds=True)
    initial = engine.search_similar_reactions(**options)["hits"]
    assert len(initial) >= 2
    allowed = {hit["rxn_id"] for hit in initial}
    excluded = {initial[0]["rxn_id"]}
    restricted = engine.search_similar_reactions(
        **options, allowed_rxn_ids=allowed, exclude_rxn_ids=excluded)["hits"]
    assert restricted
    for hit in restricted:
        assert set(hit["merged_rxn_ids"]) <= allowed - excluded
    empty = engine.search_similar_reactions(**options, allowed_rxn_ids=set())
    assert empty["hits"] == []
    assert empty["candidate_pool_size"] == 0


def test_protonation_invariance_and_charge_and_dedup(engine):
    from enzyme_discovery.retrieval.fingerprints import compute_whole_substrate_similarity

    neutral = "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O"
    ph7 = "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+]>>O=C([O-])CCCC(=O)CCCCC[NH3+].O"
    # Neutral vs pH-7 forms of the same reactant/product must match identically
    sm_same = compute_whole_substrate_similarity(
        "O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN",
        "O=C([O-])CCCC(=O)[O-].[NH3+]CCCCC[NH3+]>>O=C([O-])CCCC(=O)NCCCCC[NH3+]",
    )
    assert sm_same["sp_rms_tanimoto"] == 1.0
    assert sm_same["charge_compatible"] is True

    # Neutral ketone vs anionic alpha-keto acid must be flagged as charge-incompatible
    sm_chg = compute_whole_substrate_similarity(
        "CC(=O)CCc1ccccc1>>C[C@H](O)CCc1ccccc1",
        "O=C([O-])C(=O)Cc1ccccc1>>O=C([O-])[C@H](O)Cc1ccccc1",
    )
    assert sm_chg["charge_compatible"] is False
    assert sm_chg["max_charge_diff"] >= 1

    # match_charge=True and deduplicate_scaffolds=True
    res = engine.search_similar_reactions(
        rxn_smiles="CCCCOC(=O)CCCc1ccccc1.O>>O=C(O)CCCc1ccccc1.CCCCO",
        metric="substrate",
        top_k=10,
        match_charge=True,
        deduplicate_scaffolds=True,
    )
    assert len(res["hits"]) > 0
    assert all(h["charge_compatible"] is True for h in res["hits"])
    assert all(h["n_collapsed_variants"] >= 1 for h in res["hits"])


def test_http_server_security_headers_and_endpoints():
    if not DB_PATH.is_file() or not FP_PATH.is_file():
        pytest.skip("ModelSEED index not built yet")
    srv = create_server(host="127.0.0.1", port=0, db_path=DB_PATH, fp_path=FP_PATH)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert "default-src 'self'" in (resp.headers.get("Content-Security-Policy") or "")
            assert json.loads(resp.read().decode())["status"] == "ok"

        # Disallowed method -> 405
        req = urllib.request.Request(f"{base}/api/health", method="DELETE")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 405

        # POST /api/similar with max_size_expansion
        payload = json.dumps({
            "rxn_smiles": GLUT_CAD_RXN,
            "metric": "combined",
            "top_k": 5,
            "strip_cofactors": True,
            "energy_coupling": "atp_adp_pi",
            "max_size_expansion": 1.8,
        }).encode()
        req_sim = urllib.request.Request(
            f"{base}/api/similar",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sim, timeout=10) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode())
            assert len(data["hits"]) > 0
            assert all(h["size_expansion"] <= 1.8 + 1e-6 for h in data["hits"])
    finally:
        srv.shutdown()
        srv.server_close()
        srv.engine.close()


def test_ph7_charge_guanidine_and_ionizable_groups():
    from rdkit import Chem
    from enzyme_discovery.retrieval.fingerprints import _estimate_ph7_charge, standardize_species_smiles

    cases = [
        ("N[C@@H](CCCNC(=N)N)C(=O)O", 1),          # L-arginine (guanidine +1, amine +1, COOH -1 -> +1)
        ("NC(=N)c1ccccc1", 1),                      # benzamidine (+1)
        ("NCCCC[C@H](N)C(=O)O", 1),                 # L-lysine (+1)
        ("N[C@@H](CCC(=O)O)C(=O)O", -1),            # L-glutamate (-1)
        ("Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)O)[C@H](O)[C@@H]1O", -2),  # AMP (-2)
    ]
    for smi, expected in cases:
        mol = Chem.MolFromSmiles(standardize_species_smiles(smi))
        assert _estimate_ph7_charge(mol) == expected, f"{smi}: expected {expected}"


def test_unbalanced_query_fallback_and_merged_rxn_ids(engine):
    # Slightly unbalanced query (missing H2O) degrades gracefully when broaden=True
    res = engine.search_similar_reactions(
        rxn_smiles="CCCCOC(=O)CCCc1ccccc1>>O=C(O)CCCc1ccccc1.CCCCO",
        metric="substrate",
        top_k=5,
        broaden=True,
        deduplicate_scaffolds=True,
    )
    assert res["seed"]["query_unbalanced"] is True
    assert len(res["hits"]) == 5
    for h in res["hits"]:
        assert "merged_rxn_ids" in h
        assert len(h["merged_rxn_ids"]) == h["n_collapsed_variants"]
        assert h["rxn_id"] in h["merged_rxn_ids"]

    # With broaden=False, unbalanced query still raises ValidationError
    with pytest.raises(ValidationError):
        engine.search_similar_reactions(
            rxn_smiles="CCCCOC(=O)CCCc1ccccc1>>O=C(O)CCCc1ccccc1.CCCCO",
            broaden=False,
        )
