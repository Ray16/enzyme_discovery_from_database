"""Unit tests for the self-contained Stage-1 v3 functional-group panel."""
from __future__ import annotations

import pytest
from rdkit import Chem

from enzyme_discovery.chemistry import fg_panel as F
from enzyme_discovery.pipeline import classify_reaction


def test_bundled_cofactor_table_loads_without_modelseed_checkout():
    tbl = F.load_cofactor_table(None)
    assert len(tbl) >= 90
    roles = {v[0] for v in tbl.values()}
    assert {"P", "R", "M", "S", "C1"}.issubset(roles)


def test_smarts_mutual_exclusivity_probes():
    probes = [
        ("CC(=O)O", {"carboxylic_acid": 1}, {"ester", "ketone", "alcohol"}),
        ("CC(=O)NC", {"amide": 1}, {"amine_primary", "amine_secondary", "ketone"}),
        ("NC(=O)N", {"urea": 1}, {"amide", "amine_primary"}),
        ("CCOC(=O)C", {"ester": 1}, {"ether", "carboxylic_acid", "ketone"}),
        ("O=C1CCCCO1", {"lactone": 1, "ring": 1}, {"ester", "ether"}),
        ("CC(=O)SCC", {"thioester": 1}, {"thioether", "ketone"}),
        ("CCO", {"alcohol": 1}, {"ether", "phenol"}),
        ("CC(O)C", {"alcohol": 1}, {"ether", "ketone"}),
        ("Oc1ccccc1", {"phenol": 1, "ring": 1, "arom_ring": 1}, {"alcohol"}),
    ]
    for smi, expected_pos, expected_absent in probes:
        mol = F.fix_imidic_acids(F._UNCHARGER.uncharge(Chem.MolFromSmiles(smi)))
        cnts = F.count_groups(mol)
        for k, v in expected_pos.items():
            assert cnts.get(k) == v, f"{smi}: expected {k}={v}, got {cnts}"
        for k in expected_absent:
            assert k not in cnts, f"{smi}: unexpected {k} in {cnts}"


def test_inorganic_tokens_and_bare_proton():
    f_hplus = F.featurize_species("[H+]")
    assert f_hplus["ok"] and f_hplus["counts"] == {}

    f_h2 = F.featurize_species("[HH]")
    assert f_h2["ok"] and f_h2["counts"] == {"sp:H2": 1}

    f_n2o = F.featurize_species("[N-]=[N+]=O")
    assert f_n2o["ok"] and f_n2o["counts"] == {"sp:N2O": 1}

    f_cl = F.featurize_species("[Cl-]")
    assert f_cl["ok"] and f_cl["counts"] == {"sp:Cl": 1}


def test_amide_condensation_energy_coupling_classification():
    # Uncoupled amide condensation (hydrolysis direction)
    res_unc = classify_reaction("O=C(O)CCCC(=O)O.NCCCCCN>>O=C(O)CCCC(=O)NCCCCCN.O")
    assert res_unc["status"] == "ok"
    assert "+amide" in res_unc["signature"]
    assert "-amine_primary" in res_unc["signature"]
    assert "-carboxylic_acid" in res_unc["signature"]
    assert res_unc["energy_coupling"] == "hydrolysis_uncoupled"

    # ATP -> ADP + Pi coupled amide condensation
    atp = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    adp = "Nc1ncnc2c1ncn2[C@@H]1O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]1O"
    pi = "O=P(O)(O)O"
    res_atp = classify_reaction(
        f"O=C(O)CCCC(=O)O.NCCCCCN.{atp}>>O=C(O)CCCC(=O)NCCCCCN.{adp}.{pi}"
    )
    assert res_atp["status"] == "ok"
    assert res_atp["energy_coupling"] == "atp_adp_pi"
    assert res_atp["exact_cofactor_tags"].get("ATP>ADP+Pi") == 1
    assert res_atp["stripped_rxn_smiles"]
    assert "P(=O)" not in res_atp["stripped_rxn_smiles"]


def test_redox_and_stereo_only_classification():
    # L-alanine <-> D-alanine racemase (stereo_only)
    res_rac = classify_reaction("C[C@H](N)C(=O)O>>C[C@@H](N)C(=O)O")
    assert res_rac["status"] == "ok"
    assert res_rac["signature"] == ""
    assert res_rac["residual"] == "stereo_only"


def test_balanced_wildcard_classification():
    res_wc = classify_reaction("*C(=O)O.NCC>>*C(=O)NCC.O", wildcard="balanced_methyl")
    assert res_wc["status"] == "ok"
    assert res_wc["has_wildcard"] is True
    assert "+amide" in res_wc["signature"]


def test_nonnative_biocatalysis_smarts_and_extended_cofactors():
    probes = [
        ("CCN=[N+]=[N-]", {"azide": 1}, {"amine_primary", "imine", "azo"}),
        ("CCOC(=O)C=[N+]=[N-]", {"diazo": 1, "ester": 1}, {"azide", "imine"}),
        ("OB(O)c1ccccc1", {"boronic_acid": 1, "ring": 1, "arom_ring": 1}, {"boronate_ester", "phenol"}),
        ("COB(OC)c1ccccc1", {"boronate_ester": 1}, {"boronic_acid"}),
        ("CCOP(=S)(O)OCC", {"phosphorothioate": 1}, set()),
    ]
    for smi, expected_pos, expected_absent in probes:
        mol = F.fix_imidic_acids(F._UNCHARGER.uncharge(Chem.MolFromSmiles(smi)))
        cnts = F.count_groups(mol)
        for k, v in expected_pos.items():
            assert cnts.get(k) == v, f"{smi}: expected {k}={v}, got {cnts}"
        for k in expected_absent:
            assert k not in cnts, f"{smi}: unexpected {k} in {cnts}"

    tbl = F.load_cofactor_table(None)
    fams = {v[1] for v in tbl.values()}
    assert {"PQQ", "BH4", "LIPO"}.issubset(fams)

    # Verify refined pH-7 charge estimation (monoester -2, diester -1, tetrazole -1)
    from enzyme_discovery.retrieval.fingerprints import _estimate_ph7_charge, standardize_species_smiles
    assert _estimate_ph7_charge(Chem.MolFromSmiles(standardize_species_smiles("CCOP(=O)(O)O"))) == -2
    assert _estimate_ph7_charge(Chem.MolFromSmiles(standardize_species_smiles("CCOP(=O)(O)OCC"))) == -1
    assert _estimate_ph7_charge(Chem.MolFromSmiles(standardize_species_smiles("c1ccc(c2nnn[nH]2)cc1"))) == -1
