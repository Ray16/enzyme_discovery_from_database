"""Universal declarative Near-Attack Conformation (NAC) geometry engine.

Instead of hardcoding a separate Python scorer for every enzyme mechanism,
an agent (or built-in preset) emits a JSON-serializable `NACSpec` describing:
  - Required cofactors / catalytic metals (`cofactors`)
  - Atom-level distance constraints (`distances`: src -> dst <= max_dist)
  - Atom-level attack-angle constraints (`angles`: A - B - C in [min_deg, max_deg])
  - Native Boltz-2 `pair_chains_iptm` confidence gate (`ligand_chain_indices`,
    `min_pair_iptm`) to reject floating/unanchored poses with zero external tools.

`score_nac_spec()` and `score_nac_ensemble()` evaluate ANY `NACSpec` on
Boltz-2 `.cif` complexes deterministically.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _pocket_pae_summary(
    pae_path: Path | None,
    lig_token_indices: list[int],
    prot_ca: list[tuple[float, float, float]],
    lig_coords_list: list[tuple[float, float, float]],
    pocket_cutoff: float,
    d0: float,
) -> tuple[float, float, bool]:
    """Compute the symmetric legacy pocket PAE summary with its nearest-residue fallback."""
    pocket_ipsae = 0.0
    pocket_pae = 30.0
    has_pae = False

    if pae_path is not None and pae_path.is_file():
        pae = np.load(pae_path)["pae"]
        if pae.shape[0] > max(lig_token_indices):
            prot_arr = np.asarray(prot_ca, dtype=np.float32)
            lig_arr = np.asarray(lig_coords_list, dtype=np.float32)
            dists = np.linalg.norm(prot_arr[:, None, :] - lig_arr[None, :, :], axis=-1)
            min_d = dists.min(axis=1)
            pocket_idx = np.where(min_d <= pocket_cutoff)[0]
            if len(pocket_idx) == 0:
                pocket_idx = np.argsort(min_d)[: min(15, len(prot_arr))]
            lig_idx = np.asarray(lig_token_indices, dtype=np.int64)
            pae_p2l = pae[np.ix_(pocket_idx, lig_idx)]
            pae_l2p = pae[np.ix_(lig_idx, pocket_idx)]
            pocket_pae = 0.5 * (float(pae_p2l.mean()) + float(pae_l2p.mean()))
            pocket_ipsae = 0.5 * (
                float((1.0 / (1.0 + (pae_p2l / d0) ** 2)).mean())
                + float((1.0 / (1.0 + (pae_l2p / d0) ** 2)).mean())
            )
            has_pae = True
    return pocket_ipsae, pocket_pae, has_pae


def _ligand_interface_tokens(
    ligand_chain_indices: tuple[int, ...],
    prot_ca: list[tuple[float, float, float]],
    chain_atoms: dict[str, list[tuple[float, float, float, float]]],
    chain_order: list[str],
) -> tuple[list[tuple[float, float, float]], list[float], list[int]]:
    """Collect substrate coordinates and offsets in the original chain order."""
    target_chains = {chr(ord("A") + idx) for idx in ligand_chain_indices}
    lig_coords_list: list[tuple[float, float, float]] = []
    lig_plddts_list: list[float] = []
    lig_token_indices: list[int] = []
    offset = len(prot_ca)
    for ch in chain_order:
        if ch == "A":
            continue
        atoms = chain_atoms.get(ch, [])
        if ch in target_chains:
            for j, (x, y, z, b) in enumerate(atoms):
                lig_coords_list.append((x, y, z))
                lig_plddts_list.append(b)
                lig_token_indices.append(offset + j)
        offset += len(atoms)
    return lig_coords_list, lig_plddts_list, lig_token_indices


def _empty_pocket_interface(pair_iptm: float) -> dict[str, float]:
    """Return the shared missing-coordinate interface scores."""
    return {
        "pair_iptm": round(pair_iptm, 4),
        "pocket_ipsae": 0.0,
        "lig_plddt": 0.0,
        "pocket_pae": 30.0,
        "binding_score": round(pair_iptm, 4),
    }


def _read_interface_atoms(
    cif_path: Path,
) -> tuple[
    list[tuple[float, float, float]],
    dict[str, list[tuple[float, float, float, float]]],
    list[str],
]:
    """Read CA and nonprotein heavy-atom coordinates with the legacy line parser."""
    # Fast line-based mmCIF parse: chain A CA atoms + heavy atoms per non-protein chain
    prot_ca: list[tuple[float, float, float]] = []
    chain_atoms: dict[str, list[tuple[float, float, float, float]]] = {}
    chain_order: list[str] = []
    col_map: dict[str, int] = {}
    in_atom = False
    with open(cif_path, "r") as fh:
        for line in fh:
            if line.startswith("_atom_site."):
                col_map[line.strip()] = len(col_map)
                in_atom = True
                continue
            if in_atom and (line.startswith("ATOM ") or line.startswith("HETATM ")):
                parts = line.split()
                if len(parts) < len(col_map):
                    continue
                ch = parts[col_map["_atom_site.auth_asym_id"]]
                aname = parts[col_map["_atom_site.label_atom_id"]].strip('"')
                el = parts[col_map["_atom_site.type_symbol"]].upper()
                x = float(parts[col_map["_atom_site.Cartn_x"]])
                y = float(parts[col_map["_atom_site.Cartn_y"]])
                z = float(parts[col_map["_atom_site.Cartn_z"]])
                b = float(parts[col_map["_atom_site.B_iso_or_equiv"]])
                if ch not in chain_order:
                    chain_order.append(ch)
                if ch == "A":
                    if aname == "CA":
                        prot_ca.append((x, y, z))
                elif el != "H":
                    chain_atoms.setdefault(ch, []).append((x, y, z, b))
    return prot_ca, chain_atoms, chain_order


@dataclass
class AtomSelector:
    """Declarative atom selector for a protein, substrate, or cofactor chain."""

    chain: str = "A"
    elements: tuple[str, ...] = ()
    atom_names: tuple[str, ...] = ()
    resnames: tuple[str, ...] = ()
    res_indices: tuple[int, ...] = ()
    motifs: tuple[str, ...] = ()  # e.g. ("G.S.G@2", "GDS[LIVMF]@2")
    bonded_to_elements: tuple[str, ...] = ()
    bond_cutoff: float = 1.65
    triad_near_resname: str = ""
    triad_atom_names: tuple[str, ...] = ()
    triad_cutoff: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AtomSelector":
        d = dict(data)
        for k in (
            "elements",
            "atom_names",
            "resnames",
            "res_indices",
            "motifs",
            "bonded_to_elements",
            "triad_atom_names",
        ):
            if k in d and isinstance(d[k], list):
                d[k] = tuple(d[k])
        return cls(**d)


@dataclass
class DistanceConstraint:
    name: str
    src: AtomSelector
    dst: AtomSelector
    max_dist: float = 4.2
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "src": self.src.to_dict(),
            "dst": self.dst.to_dict(),
            "max_dist": self.max_dist,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DistanceConstraint":
        return cls(
            name=str(data["name"]),
            src=AtomSelector.from_dict(data["src"]),
            dst=AtomSelector.from_dict(data["dst"]),
            max_dist=float(data.get("max_dist", 4.2)),
            weight=float(data.get("weight", 1.0)),
        )


@dataclass
class AngleConstraint:
    name: str
    a: AtomSelector
    b: AtomSelector
    c: AtomSelector
    min_deg: float = 85.0
    max_deg: float = 180.0
    ideal_deg: float = 107.0
    max_bc_bond: float = 1.95

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "a": self.a.to_dict(),
            "b": self.b.to_dict(),
            "c": self.c.to_dict(),
            "min_deg": self.min_deg,
            "max_deg": self.max_deg,
            "ideal_deg": self.ideal_deg,
            "max_bc_bond": self.max_bc_bond,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AngleConstraint":
        return cls(
            name=str(data["name"]),
            a=AtomSelector.from_dict(data["a"]),
            b=AtomSelector.from_dict(data["b"]),
            c=AtomSelector.from_dict(data["c"]),
            min_deg=float(data.get("min_deg", 85.0)),
            max_deg=float(data.get("max_deg", 180.0)),
            ideal_deg=float(data.get("ideal_deg", 107.0)),
            max_bc_bond=float(data.get("max_bc_bond", 1.95)),
        )


@dataclass
class NACSpec:
    """Agent-editable specification of a reaction's 3D Near-Attack Conformation."""

    name: str
    cofactors: list[dict[str, str]] = field(default_factory=list)
    distances: list[DistanceConstraint] = field(default_factory=list)
    angles: list[AngleConstraint] = field(default_factory=list)
    ligand_chain_indices: tuple[int, ...] = (1,)
    min_pair_iptm: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cofactors": list(self.cofactors),
            "distances": [d.to_dict() for d in self.distances],
            "angles": [a.to_dict() for a in self.angles],
            "ligand_chain_indices": list(self.ligand_chain_indices),
            "min_pair_iptm": self.min_pair_iptm,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NACSpec":
        return cls(
            name=str(data["name"]),
            cofactors=list(data.get("cofactors", [])),
            distances=[
                DistanceConstraint.from_dict(x) for x in data.get("distances", [])
            ],
            angles=[AngleConstraint.from_dict(x) for x in data.get("angles", [])],
            ligand_chain_indices=tuple(
                int(i) for i in data.get("ligand_chain_indices", (1,))
            ),
            min_pair_iptm=float(data.get("min_pair_iptm", 0.35)),
        )

    @classmethod
    def from_json(cls, raw: str) -> "NACSpec":
        return cls.from_dict(json.loads(raw))


def read_boltz_pair_iptm(
    conf_json: Path,
    ligand_indices: tuple[int, ...] = (1,),
    protein_idx: int = 0,
) -> float:
    """Read `pair_chains_iptm[protein][ligand]`: score protein, align ligand."""
    if not conf_json.is_file():
        return 0.0
    data = json.loads(conf_json.read_text())
    pci = data.get("pair_chains_iptm", {})
    row = pci.get(str(protein_idx), {})
    vals = [float(row[str(i)]) for i in ligand_indices if str(i) in row]
    if vals:
        return float(np.mean(vals))
    return float(data.get("ligand_iptm", data.get("iptm", 0.0)))


def score_pocket_interface(
    cif_path: Path,
    pae_path: Path | None = None,
    conf_json: Path | None = None,
    *,
    ligand_chain_indices: tuple[int, ...] = (1,),
    pocket_cutoff: float = 10.0,
    d0: float = 2.0,
) -> dict[str, float]:
    """Compute substrate-localized confidence summaries from Boltz-2 outputs.

    `pocket_ipsae` is a historical field name for a custom mean TM-like PAE
    transform. It is NOT published ipSAE/IPSAE2. Restricting PAE to a predicted
    pocket does not prove disorder invariance of the composite.

    Combines three [0, 1]-scaled, cofactor-isolated signals:
      - `pair_iptm`: Boltz-2 `pair_chains_iptm` from protein (0) -> substrate chain(s)
      - `pocket_ipsae`: Custom symmetric mean 1/(1+(PAE/d0)^2), d0=2.0 A,
        restricted to protein CA atoms within `pocket_cutoff` A of the substrate
      - `lig_plddt`: Mean substrate heavy-atom pLDDT / 100
    """
    pair_iptm = (
        read_boltz_pair_iptm(conf_json, ligand_chain_indices)
        if conf_json is not None
        else 0.0
    )
    if not cif_path.is_file():
        return _empty_pocket_interface(pair_iptm)

    prot_ca, chain_atoms, chain_order = _read_interface_atoms(cif_path)

    lig_coords_list, lig_plddts_list, lig_token_indices = _ligand_interface_tokens(
        ligand_chain_indices=ligand_chain_indices,
        prot_ca=prot_ca,
        chain_atoms=chain_atoms,
        chain_order=chain_order,
    )

    if not prot_ca or not lig_coords_list:
        return _empty_pocket_interface(pair_iptm)

    lig_plddt_raw = float(np.mean(lig_plddts_list))
    lig_plddt = lig_plddt_raw / 100.0 if lig_plddt_raw > 1.0 else lig_plddt_raw
    pocket_ipsae, pocket_pae, has_pae = _pocket_pae_summary(
        pae_path=pae_path,
        lig_token_indices=lig_token_indices,
        prot_ca=prot_ca,
        lig_coords_list=lig_coords_list,
        pocket_cutoff=pocket_cutoff,
        d0=d0,
    )

    parts = [
        v
        for v in (
            pair_iptm if conf_json is not None else None,
            pocket_ipsae if has_pae else None,
            lig_plddt,
        )
        if v is not None
    ]
    binding_score = float(np.mean(parts)) if parts else pair_iptm
    return {
        "pair_iptm": round(pair_iptm, 4),
        "pocket_ipsae": round(pocket_ipsae, 4),
        "lig_plddt": round(lig_plddt, 4),
        "pocket_pae": round(pocket_pae, 3),
        "binding_score": round(binding_score, 4),
    }


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_t)))


def _motif_positions(sequence: str, motifs: tuple[str, ...]) -> list[int]:
    seq = (sequence or "").upper()
    hits: list[int] = []
    for m_spec in motifs:
        if "@" in m_spec:
            pat, off_s = m_spec.rsplit("@", 1)
            offset = int(off_s)
        else:
            pat, offset = m_spec, 0
        for m in re.finditer(pat, seq):
            hits.append(m.start() + offset + 1)
    return sorted(set(hits))


def _select_atoms(
    model: Any,
    sel: AtomSelector,
    *,
    sequence: str | None = None,
    act_site_res: list[int] | None = None,
) -> list[np.ndarray]:
    if sel.chain not in model:
        return []
    chain = model[sel.chain]
    all_atoms = [a for res in chain for a in res]

    # Resolve target residue indices if this is the protein chain and annotations/motifs are provided
    target_res: set[int] = set()
    if sel.res_indices:
        target_res.update(int(i) for i in sel.res_indices)
    elif sel.chain == "A" and act_site_res:
        target_res.update(int(i) for i in act_site_res)
    elif sel.chain == "A" and sel.motifs and sequence:
        target_res.update(_motif_positions(sequence, sel.motifs))

    # A requested catalytic site must resolve; never substitute unrelated residues.
    site_requested = bool(
        sel.res_indices or (sel.chain == "A" and (act_site_res or sel.motifs))
    )
    if site_requested and not target_res:
        return []

    # Optional catalytic-triad neighbor coordinates (e.g. His NE2/ND1)
    triad_coords: list[np.ndarray] = []
    if sel.triad_near_resname:
        for res in chain:
            if res.get_resname().upper() == sel.triad_near_resname.upper():
                for a in res:
                    if not sel.triad_atom_names or a.get_name() in sel.triad_atom_names:
                        triad_coords.append(a.coord.astype(np.float32))

    def _filter(use_res_filter: bool, use_triad_filter: bool) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for res in chain:
            rnum = int(res.id[1])
            if use_res_filter and target_res and rnum not in target_res:
                continue
            if sel.resnames and res.get_resname().upper() not in {
                r.upper() for r in sel.resnames
            }:
                continue
            for a in res:
                if sel.elements and a.element.upper() not in {
                    e.upper() for e in sel.elements
                }:
                    continue
                if sel.atom_names and a.get_name() not in sel.atom_names:
                    continue
                coord = a.coord.astype(np.float32)
                if sel.bonded_to_elements:
                    ok = True
                    for req_el in sel.bonded_to_elements:
                        found = any(
                            oa is not a
                            and oa.element.upper() == req_el.upper()
                            and float(np.linalg.norm(oa.coord - coord))
                            <= sel.bond_cutoff
                            for oa in all_atoms
                        )
                        if not found:
                            ok = False
                            break
                    if not ok:
                        continue
                if use_triad_filter and triad_coords:
                    if (
                        min(float(np.linalg.norm(coord - tc)) for tc in triad_coords)
                        > sel.triad_cutoff
                    ):
                        continue
                out.append(coord)
        return out

    if sel.triad_near_resname and not triad_coords:
        return []
    return _filter(use_res_filter=True, use_triad_filter=True)


def score_nac_spec(
    cif_path: Path,
    spec: NACSpec,
    *,
    sequence: str | None = None,
    act_site_res: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate a declarative `NACSpec` on a single mmCIF structure."""
    from Bio.PDB import MMCIFParser

    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure("m", str(cif_path))
    model = next(struct.get_models())

    dist_vals: dict[str, float] = {}
    dist_passes: list[bool] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for dc in spec.distances:
        src_c = _select_atoms(
            model, dc.src, sequence=sequence, act_site_res=act_site_res
        )
        dst_c = _select_atoms(
            model, dc.dst, sequence=sequence, act_site_res=act_site_res
        )
        if not src_c or not dst_c:
            d = 99.0
        else:
            d = min(float(np.linalg.norm(s - t)) for s in src_c for t in dst_c)
        dist_vals[dc.name] = round(d, 3)
        dist_passes.append(d <= dc.max_dist)
        weighted_sum += dc.weight * d
        weight_total += dc.weight

    angle_vals: dict[str, float] = {}
    angle_passes: list[bool] = []
    for ac in spec.angles:
        a_c = _select_atoms(model, ac.a, sequence=sequence, act_site_res=act_site_res)
        b_c = _select_atoms(model, ac.b, sequence=sequence, act_site_res=act_site_res)
        c_c = _select_atoms(model, ac.c, sequence=sequence, act_site_res=act_site_res)
        if not a_c or not b_c or not c_c:
            ang = 0.0
        else:
            # Evaluate angle at the closest (a, b) attacking pair, using c bonded to b
            best_pair = min(
                ((a, b) for a in a_c for b in b_c),
                key=lambda p: float(np.linalg.norm(p[0] - p[1])),
            )
            a_pt, b_pt = best_pair
            bonded_c = [
                c
                for c in c_c
                if 0.5 < float(np.linalg.norm(c - b_pt)) <= ac.max_bc_bond
            ]
            ang = (
                min(
                    (_angle_deg(a_pt, b_pt, c) for c in bonded_c),
                    key=lambda deg: abs(deg - ac.ideal_deg),
                )
                if bonded_c
                else 0.0
            )
        angle_vals[ac.name] = round(ang, 1)
        angle_passes.append(ac.min_deg <= ang <= ac.max_deg)

    cat_dist = round(weighted_sum / weight_total, 3) if weight_total > 0 else 99.0
    nac_pass = bool(dist_passes and all(dist_passes) and all(angle_passes))
    return {
        "validation_status": "unverified_legacy_selectors",
        "eligible_for_reranking": False,
        "cat_dist": cat_dist,
        "distances": dist_vals,
        "angles": angle_vals,
        "attack_angle": next(iter(angle_vals.values()), 0.0),
        "nac_pass": nac_pass,
    }


def score_nac_ensemble(
    cif_paths: list[Path],
    spec: NACSpec,
    *,
    sequence: str | None = None,
    act_site_res: list[int] | None = None,
    conf_jsons: list[Path] | None = None,
    pae_paths: list[Path] | None = None,
    pair_iptms: list[float] | None = None,
) -> dict[str, Any]:
    """Aggregate `score_nac_spec` and `score_pocket_interface` across Boltz-2 diffusion samples.

    Returns both catalytic geometry (`nac_pass_rate`, `median_cat_dist`) and
    substrate-localized interface confidence (`mean_pair_iptm`,
    `mean_pocket_ipsae`, `mean_lig_plddt`, `mean_binding_score`).
    """
    if not cif_paths:
        return {
            "n_samples": 0,
            "nac_pass_rate": 0.0,
            "min_cat_dist": 99.0,
            "median_cat_dist": 99.0,
            "best_attack_angle": 0.0,
            "mean_pair_iptm": 0.0,
            "mean_pocket_ipsae": 0.0,
            "mean_lig_plddt": 0.0,
            "mean_pocket_pae": 30.0,
            "mean_binding_score": 0.0,
            "confidence_gate_pass": False,
            "nac_rank_score": -99.0,
        }
    per_sample = [
        score_nac_spec(p, spec, sequence=sequence, act_site_res=act_site_res)
        for p in cif_paths
    ]
    dists = [float(x["cat_dist"]) for x in per_sample]
    passes = [1.0 if x["nac_pass"] else 0.0 for x in per_sample]
    best_idx = int(np.argmin(dists))
    nac_pass_rate = float(np.mean(passes))
    min_dist = float(np.min(dists))
    med_dist = float(np.median(dists))

    # Auto-discover sibling pae_*.npz files if not explicitly passed
    if pae_paths is None:
        auto_paes: list[Path | None] = []
        for cp in cif_paths:
            cand = cp.parent / f"pae_{cp.stem}.npz"
            auto_paes.append(cand if cand.is_file() else None)
    else:
        auto_paes = list(pae_paths)

    cjson_list: list[Path | None] = (
        list(conf_jsons) if conf_jsons else [None] * len(cif_paths)
    )
    iface_samples = [
        score_pocket_interface(
            cp,
            pae_path=pp,
            conf_json=cj,
            ligand_chain_indices=spec.ligand_chain_indices,
        )
        for cp, pp, cj in zip(cif_paths, auto_paes, cjson_list)
    ]

    if pair_iptms is None and conf_jsons:
        pair_iptms = [x["pair_iptm"] for x in iface_samples]
    mean_pair_iptm = float(np.mean(pair_iptms)) if pair_iptms else 1.0
    mean_pocket_ipsae = float(np.mean([x["pocket_ipsae"] for x in iface_samples]))
    mean_lig_plddt = float(np.mean([x["lig_plddt"] for x in iface_samples]))
    mean_pocket_pae = float(np.mean([x["pocket_pae"] for x in iface_samples]))
    mean_binding_score = float(np.mean([x["binding_score"] for x in iface_samples]))
    gate_pass = bool(mean_pair_iptm >= spec.min_pair_iptm)

    # Pure NAC geometry ranking, penalized only if confidence gate fails (floating pose)
    nac_rank_score = (
        1.0 * nac_pass_rate - 0.15 * min(med_dist, 15.0) - (0.0 if gate_pass else 5.0)
    )
    return {
        "validation_status": "unverified_legacy_selectors",
        "eligible_for_reranking": False,
        "n_samples": len(per_sample),
        "nac_pass_rate": round(nac_pass_rate, 4),
        "min_cat_dist": round(min_dist, 3),
        "median_cat_dist": round(med_dist, 3),
        "best_attack_angle": float(per_sample[best_idx]["attack_angle"]),
        "best_distances": per_sample[best_idx]["distances"],
        "best_angles": per_sample[best_idx]["angles"],
        "mean_pair_iptm": round(mean_pair_iptm, 4),
        "mean_pocket_ipsae": round(mean_pocket_ipsae, 4),
        "mean_lig_plddt": round(mean_lig_plddt, 4),
        "mean_pocket_pae": round(mean_pocket_pae, 3),
        "mean_binding_score": round(mean_binding_score, 4),
        "confidence_gate_pass": gate_pass,
        "nac_rank_score": round(float(nac_rank_score), 4),
    }


def pareto_rank_candidates(
    records: list[dict[str, Any]],
    *,
    iptm_key: str = "mean_pair_iptm",
    dist_key: str = "median_cat_dist",
    gate_key: str = "confidence_gate_pass",
    allow_unvalidated: bool = False,
) -> list[dict[str, Any]]:
    """Rank candidates via weight-free non-dominated Pareto layers in `(pair_iptm ↑, -cat_dist ↑)`.

    Candidates failing `gate_key` (floating/unanchored poses) are placed behind all
    gate-passing candidates. Within each Pareto layer, ties are broken by the sum
    of within-pool percentile ranks (scale-free, zero magic weights).
    """
    if not records:
        return []
    if not allow_unvalidated and any(
        r.get("validation", {}).get("eligible_for_reranking") is not True
        for r in records
    ):
        raise ValueError(
            "Physical validation required before Pareto ranking; legacy exploratory analysis must explicitly set allow_unvalidated=True"
        )
    out = [dict(r) for r in records]
    n = len(out)
    iptms = np.array([float(r.get(iptm_key, 0.0)) for r in out], dtype=np.float64)
    neg_dists = np.array([-float(r.get(dist_key, 99.0)) for r in out], dtype=np.float64)
    gate = np.array([bool(r.get(gate_key, True)) for r in out], dtype=bool)

    # Compute non-dominated Pareto front layers separately for gate-pass and gate-fail pools
    layers = np.zeros(n, dtype=int)
    cur_layer = 0
    for pool_flag in (True, False):
        rem = {i for i in range(n) if gate[i] == pool_flag}
        while rem:
            front = []
            for i in rem:
                dominated = any(
                    iptms[j] >= iptms[i]
                    and neg_dists[j] >= neg_dists[i]
                    and (iptms[j] > iptms[i] or neg_dists[j] > neg_dists[i])
                    for j in rem
                    if j != i
                )
                if not dominated:
                    front.append(i)
            for i in front:
                layers[i] = cur_layer
                rem.remove(i)
            cur_layer += 1

    # Scale-free percentile rank tie-breaker within each Pareto layer
    def _pct_rank(arr: np.ndarray) -> np.ndarray:
        order = np.argsort(arr)
        ranks = np.empty(len(arr), dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, len(arr))
        return ranks

    tie_score = _pct_rank(iptms) + _pct_rank(neg_dists)
    for i, r in enumerate(out):
        r["pareto_layer"] = int(layers[i])
        r["pareto_score"] = round(float(-10.0 * layers[i] + tie_score[i]), 4)

    out.sort(key=lambda r: (r["pareto_layer"], -r["pareto_score"]))
    return out


def nac_preset(name: str) -> NACSpec:
    """Return a built-in `NACSpec` preset that an agent can use directly or customize."""
    key = (name or "").strip().lower()
    if key == "phosphoryl_transfer":
        asp_nuc = AtomSelector(
            chain="A",
            resnames=("ASP",),
            atom_names=("OD1", "OD2"),
            motifs=("D.D.[TV]@0",),
        )
        sub_p = AtomSelector(chain="B", elements=("P",))
        ester_o = AtomSelector(
            chain="B", elements=("O",), bonded_to_elements=("P", "C"), bond_cutoff=1.9
        )
        return NACSpec(
            name="phosphoryl_transfer",
            cofactors=[{"ccd": "MG"}],
            distances=[DistanceConstraint("asp_to_p", asp_nuc, sub_p, max_dist=4.2)],
            angles=[
                AngleConstraint(
                    "inline_o_p_o",
                    asp_nuc,
                    sub_p,
                    ester_o,
                    min_deg=135.0,
                    max_deg=180.0,
                    ideal_deg=180.0,
                )
            ],
            ligand_chain_indices=(1,),
        )
    if key == "carbonyl_nucleophilic":
        ser_nuc = AtomSelector(
            chain="A",
            resnames=("SER", "CYS"),
            atom_names=("OG", "SG"),
            motifs=("G.S.G@2", "G.[SC].G@2", "GDS[LIVMF]@2", "S..K@0"),
            triad_near_resname="HIS",
            triad_atom_names=("NE2", "ND1"),
            triad_cutoff=5.0,
        )
        carb_c = AtomSelector(
            chain="B", elements=("C",), bonded_to_elements=("O",), bond_cutoff=1.35
        )
        carb_o = AtomSelector(
            chain="B", elements=("O",), bonded_to_elements=("C",), bond_cutoff=1.35
        )
        return NACSpec(
            name="carbonyl_nucleophilic",
            cofactors=[],
            distances=[
                DistanceConstraint("nuc_to_carbonyl_c", ser_nuc, carb_c, max_dist=4.0)
            ],
            angles=[
                AngleConstraint(
                    "burgi_dunitz",
                    ser_nuc,
                    carb_c,
                    carb_o,
                    min_deg=85.0,
                    max_deg=130.0,
                    ideal_deg=107.0,
                    max_bc_bond=1.35,
                )
            ],
            ligand_chain_indices=(1,),
        )
    if key == "amide_ligation_atp":
        acid_o = AtomSelector(
            chain="B", elements=("O",), bonded_to_elements=("C",), bond_cutoff=1.45
        )
        acid_c = AtomSelector(
            chain="B", elements=("C",), bonded_to_elements=("O",), bond_cutoff=1.45
        )
        amine_n = AtomSelector(chain="C", elements=("N",))
        atp_p = AtomSelector(chain="D", elements=("P",))
        return NACSpec(
            name="amide_ligation_atp",
            cofactors=[{"ccd": "ATP"}, {"ccd": "MG"}, {"ccd": "MG"}],
            distances=[
                DistanceConstraint(
                    "atp_activation", acid_o, atp_p, max_dist=4.8, weight=0.5
                ),
                DistanceConstraint(
                    "amide_attack", amine_n, acid_c, max_dist=4.8, weight=0.5
                ),
            ],
            angles=[
                AngleConstraint(
                    "burgi_dunitz",
                    amine_n,
                    acid_c,
                    acid_o,
                    min_deg=75.0,
                    max_deg=135.0,
                    ideal_deg=107.0,
                    max_bc_bond=1.45,
                )
            ],
            ligand_chain_indices=(1, 2),
        )
    if key == "nad_hydride_transfer":
        nad_c4 = AtomSelector(chain="C", atom_names=("C4N",))
        sub_c = AtomSelector(
            chain="B", elements=("C",), bonded_to_elements=("O",), bond_cutoff=1.35
        )
        sub_o = AtomSelector(
            chain="B", elements=("O",), bonded_to_elements=("C",), bond_cutoff=1.35
        )
        return NACSpec(
            name="nad_hydride_transfer",
            cofactors=[{"ccd": "NAD"}],
            distances=[
                DistanceConstraint("hydride_c4_to_c", nad_c4, sub_c, max_dist=4.2)
            ],
            angles=[
                AngleConstraint(
                    "burgi_dunitz",
                    nad_c4,
                    sub_c,
                    sub_o,
                    min_deg=85.0,
                    max_deg=130.0,
                    ideal_deg=107.0,
                    max_bc_bond=1.35,
                )
            ],
            ligand_chain_indices=(1, 2),
        )
    if key == "p450_hydroxylation":
        hem_fe = AtomSelector(chain="C", elements=("FE",))
        sub_c = AtomSelector(chain="B", elements=("C",))
        return NACSpec(
            name="p450_hydroxylation",
            cofactors=[{"ccd": "HEM"}],
            distances=[DistanceConstraint("fe_to_c", hem_fe, sub_c, max_dist=5.0)],
            angles=[],
            ligand_chain_indices=(1, 2),
        )
    raise ValueError(f"Unknown NACSpec preset: {name!r}")
