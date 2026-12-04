"""Stage-3b Boltz-2 Chemistry Preparation & Preset NAC Wrappers.

Handles heuristic pH-7.5 ligand charge preparation (`protonate_for_ph75`), automatic
cofactor/metal selection (`default_cofactors_for_coupling`), Boltz-2 v1 YAML
construction (`build_boltz_yaml`), and conserved catalytic-motif lookup
(`find_catalytic_residues`).

All 3D catalytic geometry scoring delegates to the universal declarative
`NACSpec` engine in `enzyme_discovery.structure.nac_spec`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rdkit import Chem

from .nac_spec import nac_preset, score_nac_ensemble, score_nac_spec

_PH75_DEPROTONATE_SMARTS = (
    ("[PX4](=O)([OX2H1])", 2),         # Phosphate / phosphonate / Pi
    ("[CX3](=O)[OX2H1]", 2),           # Carboxylic acid
    ("[SX4](=O)(=O)[OX2H1]", 3),       # Sulfonic / sulfate acid
)

_PH75_PROTONATE_SMARTS = (
    "[NX3;H2,H1,H0;!$(N[#6]=[O,S,N]);!$(N[#7,#8,#15,#16]);!$(Nc);!a][CX4]",  # Aliphatic amine
    "[NX2H1]=[CX3]([NX3])[NX3]",                                             # Guanidine
)

_CATALYTIC_MOTIFS: dict[str, list[tuple[str, int]]] = {
    "carbonyl_nucleophilic": [
        (r"G.S.G", 2),
        (r"G.[SC].G", 2),
        (r"GDS[LIVMF]", 2),
        (r"S..K", 0),
    ],
    "phosphoryl_transfer": [
        (r"D.D.[TV]", 0),
    ],
    "terpene_synthase_lyase": [
        (r"DD..[DE]", 0),
    ],
}


def protonate_for_ph75(smiles: str) -> str:
    """Apply legacy pH-7.5 charge heuristics; this is not a pKa/microstate model."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid ligand SMILES: {smiles}")
    rw = Chem.RWMol(mol)

    for smarts, o_idx in _PH75_DEPROTONATE_SMARTS:
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            continue
        for match in rw.GetSubstructMatches(pat):
            atom = rw.GetAtomWithIdx(match[o_idx])
            if atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() >= 1:
                atom.SetFormalCharge(-1)
                atom.SetNumExplicitHs(max(0, atom.GetTotalNumHs() - 1))
                atom.SetNoImplicit(True)

    for smarts in _PH75_PROTONATE_SMARTS:
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            continue
        for match in rw.GetSubstructMatches(pat):
            atom = rw.GetAtomWithIdx(match[0])
            if atom.GetFormalCharge() == 0:
                atom.SetFormalCharge(+1)
                atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
                atom.SetNoImplicit(True)

    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, isomericSmiles=True)
    except Exception as exc:
        raise ValueError(f"Charge preparation failed for ligand: {smiles}") from exc


def default_cofactors_for_coupling(energy_coupling: str) -> list[dict[str, str]]:
    """Return CCD cofactor/metal entries required in Boltz-2 YAMLs for a coupling class."""
    ec = (energy_coupling or "").strip().lower()
    if ec in ("atp", "atp_adp_pi", "atp_amp_ppi", "atp_phospho"):
        return [{"ccd": "ATP"}, {"ccd": "MG"}, {"ccd": "MG"}]
    if ec == "redox":
        return [{"ccd": "NAD"}]
    if ec == "group_donor":
        return [{"ccd": "SAM"}]
    return []


def build_boltz_yaml(
    sequence: str,
    substrate_smiles: list[str],
    *,
    msa_path: str | Path | None = None,
    cofactors: list[dict[str, str]] | None = None,
    ph75: bool = True,
) -> dict[str, Any]:
    """Construct a Boltz-2 v1 YAML dict with protein (A), substrates (B..), and cofactors."""
    prot: dict[str, Any] = {"id": "A", "sequence": sequence}
    if msa_path is not None:
        prot["msa"] = str(msa_path)
    entries: list[dict[str, Any]] = [{"protein": prot}]

    chain_ord = ord("B")
    for smi in substrate_smiles:
        s = protonate_for_ph75(smi) if ph75 else smi
        entries.append({"ligand": {"id": chr(chain_ord), "smiles": s}})
        chain_ord += 1

    for cof in (cofactors or []):
        lig: dict[str, Any] = {"id": chr(chain_ord)}
        lig.update(cof)
        entries.append({"ligand": lig})
        chain_ord += 1

    return {"version": 1, "sequences": entries}


def find_catalytic_residues(
    sequence: str,
    mechanism: str,
    act_site_res: list[int] | None = None,
) -> list[int]:
    """Return 1-indexed catalytic nucleophile residue positions (explicit or motif fallback)."""
    if act_site_res:
        return [int(r) for r in act_site_res]
    seq = (sequence or "").upper()
    hits: list[int] = []
    for pattern, offset in _CATALYTIC_MOTIFS.get(mechanism, []):
        for m in re.finditer(pattern, seq):
            hits.append(m.start() + offset + 1)
    return sorted(set(hits))


def score_phosphoryl_nac(
    cif_path: Path,
    act_site_res: list[int] | None = None,
    *,
    sequence: str | None = None,
) -> dict[str, Any]:
    """Convenience wrapper delegating to `nac_preset('phosphoryl_transfer')`."""
    res = score_nac_spec(cif_path, nac_preset("phosphoryl_transfer"), sequence=sequence, act_site_res=act_site_res)
    res["inline_angle"] = res["attack_angle"]
    return res


def score_carbonyl_nac(
    cif_path: Path,
    act_site_res: list[int] | None = None,
    *,
    sequence: str | None = None,
) -> dict[str, Any]:
    """Convenience wrapper delegating to `nac_preset('carbonyl_nucleophilic')`."""
    return score_nac_spec(cif_path, nac_preset("carbonyl_nucleophilic"), sequence=sequence, act_site_res=act_site_res)


def score_amide_ligation_atp_nac(cif_path: Path) -> dict[str, Any]:
    """Convenience wrapper delegating to `nac_preset('amide_ligation_atp')`."""
    res = score_nac_spec(cif_path, nac_preset("amide_ligation_atp"))
    res["atp_act_dist"] = res["distances"].get("atp_activation", 99.0)
    res["amide_dist"] = res["distances"].get("amide_attack", 99.0)
    return res


def score_complex_ensemble(
    cif_paths: list[Path],
    mechanism: str,
    *,
    act_site_res: list[int] | None = None,
    sequence: str | None = None,
    conf_jsons: list[Path] | None = None,
    pair_iptms: list[float] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper delegating to `score_nac_ensemble` with a named preset."""
    return score_nac_ensemble(
        cif_paths,
        nac_preset(mechanism),
        sequence=sequence,
        act_site_res=act_site_res,
        conf_jsons=conf_jsons,
        pair_iptms=pair_iptms,
    )
