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
