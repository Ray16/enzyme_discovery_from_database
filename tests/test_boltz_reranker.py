"""Unit tests for Stage-3b mechanism-aware 3D NAC reranker."""
from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from enzyme_discovery.structure import (
    NACSpec,
    build_boltz_yaml,
    default_cofactors_for_coupling,
    find_catalytic_residues,
    nac_preset,
    pareto_rank_candidates,
    protonate_for_ph75,
    score_amide_ligation_atp_nac,
    score_carbonyl_nac,
    score_complex_ensemble,
    score_nac_ensemble,
    score_nac_spec,
    score_phosphoryl_nac,
)


def _net_charge(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    return int(Chem.GetFormalCharge(mol))


def _write_mini_cif(path: Path, atom_rows: list[tuple[str, str, int, str, str, float, float, float]]) -> Path:
    """Write a minimal mmCIF with (chain, resname, resseq, atom_name, element, x, y, z)."""
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for idx, (chain, resname, resseq, aname, elem, x, y, z) in enumerate(atom_rows, start=1):
        rec = "ATOM" if chain == "A" else "HETATM"
        lines.append(
            f"{rec} {idx} {elem} {aname} . {resname} {chain} 1 {resseq} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {resseq} {resname} {chain} {aname} 1"
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def test_protonate_for_ph75_charges():
    assert _net_charge(protonate_for_ph75("O=C(O)CCCCC(=O)O")) == -2          # adipate
    assert _net_charge(protonate_for_ph75("NCCCCCN")) == +2                   # cadaverine
    assert _net_charge(protonate_for_ph75("C=C(OP(=O)(O)O)C(=O)O")) == -3     # PEP
    assert _net_charge(protonate_for_ph75("CC(=O)Oc1ccccc1")) == 0            # neutral ester


def test_default_cofactors_and_yaml_builder():
    cofs = default_cofactors_for_coupling("atp")
    assert [c["ccd"] for c in cofs] == ["ATP", "MG", "MG"]
    doc = build_boltz_yaml(
        "MAAAA",
        ["O=C(O)CCCCC(=O)O", "NCCCCCN"],
        msa_path="/tmp/a.csv",
        cofactors=cofs,
        ph75=True,
    )
    seqs = doc["sequences"]
    assert len(seqs) == 6  # A=prot, B=adipate, C=cadaverine, D=ATP, E=MG, F=MG
    assert seqs[0]["protein"]["id"] == "A"
    assert _net_charge(seqs[1]["ligand"]["smiles"]) == -2
    assert _net_charge(seqs[2]["ligand"]["smiles"]) == +2
    assert seqs[3]["ligand"]["ccd"] == "ATP"


def test_find_catalytic_residues_motifs():
    assert find_catalytic_residues("AAVGDSAGAA", "carbonyl_nucleophilic") == [6]
    assert find_catalytic_residues("MMFDLDGTLL", "phosphoryl_transfer") == [4]
    assert find_catalytic_residues("AAVGDSAGAA", "carbonyl_nucleophilic", act_site_res=[42]) == [42]


def test_score_carbonyl_nac_burgi_dunitz(tmp_path: Path):
    # Ser OG attacks carbonyl C at 3.1 A with ~107 deg Burgi-Dunitz angle, His NE2 at 2.9 A from OG
    cif = _write_mini_cif(
        tmp_path / "ester.cif",
        [
            ("A", "SER", 10, "OG", "O", -0.90, 2.96, 0.0),
            ("A", "HIS", 50, "NE2", "N", -0.90, 5.86, 0.0),
            ("B", "LIG", 1, "C1", "C", 0.0, 0.0, 0.0),
            ("B", "LIG", 1, "O1", "O", 1.22, 0.0, 0.0),
            ("B", "LIG", 1, "O2", "O", -0.65, -1.20, 0.0),
        ],
    )
    res = score_carbonyl_nac(cif, act_site_res=[10])
    assert 3.0 <= res["cat_dist"] <= 3.2
    assert 104.0 <= res["attack_angle"] <= 110.0
    assert res["nac_pass"] is True


def test_score_phosphoryl_nac_inline(tmp_path: Path):
    # Asp OD1 at (-3.0, 0, 0), P at (0, 0, 0), bridging O_ester at (1.6, 0, 0) bonded to C at (3.0, 0, 0) -> 180 deg
    cif = _write_mini_cif(
        tmp_path / "phos.cif",
        [
            ("A", "ASP", 12, "OD1", "O", -3.0, 0.0, 0.0),
            ("B", "LIG", 1, "P1", "P", 0.0, 0.0, 0.0),
            ("B", "LIG", 1, "O1", "O", 1.6, 0.0, 0.0),
            ("B", "LIG", 1, "C1", "C", 3.0, 0.0, 0.0),
        ],
    )
    res = score_phosphoryl_nac(cif, act_site_res=[12])
    assert res["cat_dist"] == 3.0
    assert res["inline_angle"] == 180.0
    assert res["nac_pass"] is True


def test_score_amide_ligation_atp_nac_and_ensemble(tmp_path: Path):
    cif = _write_mini_cif(
        tmp_path / "ligase.cif",
        [
            ("A", "ALA", 1, "CA", "C", 10.0, 10.0, 10.0),
            # Adipate carboxylate C at (0,0,0), O1 at (1.25,0,0), O2 at (-0.6, -1.1, 0)
            ("B", "ADI", 1, "C1", "C", 0.0, 0.0, 0.0),
            ("B", "ADI", 1, "O1", "O", 1.25, 0.0, 0.0),
            ("B", "ADI", 1, "O2", "O", -0.60, -1.10, 0.0),
            # Cadaverine N at (-1.0, 3.2, 0) -> ~3.35 A from C1, ~107 deg N-C1-O1
            ("C", "CAD", 1, "N1", "N", -1.00, 3.20, 0.0),
            # ATP P_gamma at (4.5, 0, 0) -> 3.25 A from O1
            ("D", "ATP", 1, "PG", "P", 4.50, 0.0, 0.0),
        ],
    )
    res = score_amide_ligation_atp_nac(cif)
    assert res["atp_act_dist"] <= 3.5
    assert res["amide_dist"] <= 3.5
    assert 100.0 <= res["attack_angle"] <= 115.0
    assert res["nac_pass"] is True

    ens = score_complex_ensemble([cif, cif], mechanism="amide_ligation_atp", pair_iptms=[0.72, 0.74])
    assert ens["n_samples"] == 2
    assert ens["nac_pass_rate"] == 1.0
    assert ens["mean_pair_iptm"] == 0.73


def test_declarative_nac_spec_json_and_presets(tmp_path: Path):
    spec = nac_preset("carbonyl_nucleophilic")
    roundtrip = NACSpec.from_json(spec.to_json())
    assert roundtrip.name == "carbonyl_nucleophilic"
    assert len(roundtrip.distances) == 1
    assert len(roundtrip.angles) == 1

    cif = _write_mini_cif(
        tmp_path / "ester_spec.cif",
        [
            ("A", "SER", 10, "OG", "O", -0.90, 2.96, 0.0),
            ("A", "HIS", 50, "NE2", "N", -0.90, 5.86, 0.0),
            ("B", "LIG", 1, "C1", "C", 0.0, 0.0, 0.0),
            ("B", "LIG", 1, "O1", "O", 1.22, 0.0, 0.0),
            ("B", "LIG", 1, "O2", "O", -0.65, -1.20, 0.0),
        ],
    )
    res = score_nac_spec(cif, roundtrip, act_site_res=[10])
    assert res["nac_pass"] is True
    assert 3.0 <= res["cat_dist"] <= 3.2
    assert 104.0 <= res["attack_angle"] <= 110.0

    ens = score_nac_ensemble([cif], roundtrip, act_site_res=[10], pair_iptms=[0.75])
    assert ens["nac_pass_rate"] == 1.0
    assert ens["confidence_gate_pass"] is True
    assert ens["mean_pair_iptm"] == 0.75

    # Floating low-confidence pose should fail the native pair_chains_iptm gate
    ens_low = score_nac_ensemble([cif], roundtrip, act_site_res=[10], pair_iptms=[0.20])
    assert ens_low["confidence_gate_pass"] is False
    assert ens_low["nac_rank_score"] < ens["nac_rank_score"] - 4.0

    # Verify agent-ready presets exist for additional mechanisms
    assert nac_preset("p450_hydroxylation").cofactors == [{"ccd": "HEM"}]
    assert nac_preset("nad_hydride_transfer").cofactors == [{"ccd": "NAD"}]


def test_pareto_rank_candidates():
    recs = [
        {"id": "dominant", "mean_pair_iptm": 0.75, "median_cat_dist": 2.9, "confidence_gate_pass": True},
        {"id": "dominated", "mean_pair_iptm": 0.60, "median_cat_dist": 3.5, "confidence_gate_pass": True},
        {"id": "tight_geom", "mean_pair_iptm": 0.55, "median_cat_dist": 2.6, "confidence_gate_pass": True},
        {"id": "floating", "mean_pair_iptm": 0.25, "median_cat_dist": 2.4, "confidence_gate_pass": False},
    ]
    ranked = pareto_rank_candidates(recs, allow_unvalidated=True)
    # Front 0 = {dominant, tight_geom}; dominated is Front 1; floating is behind all gate-pass candidates
    front0 = {r["id"] for r in ranked if r["pareto_layer"] == 0}
    assert front0 == {"dominant", "tight_geom"}
    assert ranked[-1]["id"] == "floating"



def test_requested_catalytic_site_never_relaxes(tmp_path):
    from enzyme_discovery.structure import AtomSelector, DistanceConstraint
    cif = _write_mini_cif(tmp_path / 'wrong_site.cif', [
        ('A', 'ASP', 12, 'OD1', 'O', -3., 0., 0.),
        ('B', 'LIG', 1, 'P1', 'P', 0., 0., 0.),
    ])
    for selector, seq in [
        (AtomSelector(chain='A', resnames=('ASP',), res_indices=(99,)), None),
        (AtomSelector(chain='A', resnames=('ASP',), motifs=('D.D.[TV]@0',)), 'AAAA'),
        (AtomSelector(chain='A', resnames=('ASP',), motifs=('D.D.[TV]@0',)), None),
    ]:
        spec = NACSpec(name='strict', distances=[DistanceConstraint(
            'attack', selector, AtomSelector(chain='B', elements=('P',)))])
        result = score_nac_spec(cif, spec, sequence=seq)
        assert result['cat_dist'] == 99.0
        assert result['nac_pass'] is False


def test_missing_angle_bond_does_not_use_remote_oxygen(tmp_path):
    from enzyme_discovery.structure import AtomSelector, AngleConstraint, DistanceConstraint
    cif = _write_mini_cif(tmp_path / 'remote_oxygen.cif', [
        ('A', 'ASP', 12, 'OD1', 'O', -3., 0., 0.),
        ('B', 'LIG', 1, 'P1', 'P', 0., 0., 0.),
        ('B', 'LIG', 1, 'O1', 'O', 10., 0., 0.),
    ])
    a=AtomSelector(chain='A',atom_names=('OD1',))
    b=AtomSelector(chain='B',elements=('P',))
    c=AtomSelector(chain='B',elements=('O',))
    spec=NACSpec(name='strict_bond',distances=[DistanceConstraint('attack',a,b)],
        angles=[AngleConstraint('inline',a,b,c,min_deg=135,max_deg=180)])
    assert score_nac_spec(cif,spec)['nac_pass'] is False


def test_invalid_ligand_does_not_silently_bypass_charge_preparation():
    import pytest
    with pytest.raises(ValueError, match='Invalid ligand SMILES'):
        protonate_for_ph75('not_a_smiles')


def test_pareto_requires_explicit_physical_validation():
    import pytest
    with pytest.raises(ValueError, match="Physical validation required"):
        pareto_rank_candidates([{"mean_pair_iptm": .9, "median_cat_dist": 2.8}])
