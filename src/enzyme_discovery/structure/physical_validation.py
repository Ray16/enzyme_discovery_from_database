"""Generic, fail-closed validation of cofold inputs, atom roles and pose geometry.

Contracts are JSON-serializable scientific assertions with evidence, not EC presets.
Molecular graphs must carry explicit atom-name properties from the folding parser or
an authoritative ligand dictionary. Bonds are never inferred from pose proximity.
A pass means the declared checks passed; it is not proof of catalysis or affinity.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem

METALS = {
    3,
    4,
    11,
    12,
    13,
    19,
    20,
    *range(21, 31),
    37,
    38,
    *range(39, 49),
    55,
    56,
    *range(57, 81),
}


def _validate_metal_coordination(
    contract: dict,
    heavy: list[dict],
    ptable: Chem.PeriodicTable,
    measurements: dict,
    issue: Callable[[str, str], None],
    missing: Callable[[str, str], None],
) -> None:
    """Check metal overlaps, coordination bounds and required donor chains."""
    metal_rules = contract.get("metals", {})
    for atom in heavy:
        if ptable.GetAtomicNumber(atom["element"].title()) not in METALS:
            continue
        key = f"{atom['chain']}:{atom['residue']}:{atom['name']}"
        table = Chem.GetPeriodicTable()
        for other in heavy:
            if other is atom:
                continue
            distance = float(np.linalg.norm(other["xyz"] - atom["xyz"]))
            radius = table.GetRcovalent(atom["element"].title()) + table.GetRcovalent(
                other["element"].title()
            )
            if distance < 0.60 * radius:
                issue(
                    "metal_atomic_overlap",
                    f"{key} with {other['chain']}:{other['name']}: {distance:.3f} A",
                )
        rule = metal_rules.get(key)
        if not rule:
            missing("metal_coordination_contract_missing", key)
            continue
        if not rule.get("evidence"):
            missing("metal_coordination_evidence_missing", key)
            continue
        required = [
            "min_distance",
            "max_distance",
            "min_donors",
            "max_donors",
            "donor_elements",
        ]
        if any(k not in rule for k in required):
            missing("metal_coordination_bounds_missing", key)
            continue
        donors = []
        compressed = []
        for a in heavy:
            if a is atom or a["element"] not in rule["donor_elements"]:
                continue
            dist = float(np.linalg.norm(a["xyz"] - atom["xyz"]))
            if dist < rule["min_distance"]:
                compressed.append(dist)
            if rule["min_distance"] <= dist <= rule["max_distance"]:
                donors.append(
                    dict(
                        chain=a["chain"],
                        residue=a["residue"],
                        atom=a["name"],
                        distance=round(dist, 3),
                    )
                )
        measurements.setdefault("metal_donors", {})[key] = donors
        if compressed or not rule["min_donors"] <= len(donors) <= rule["max_donors"]:
            issue(
                "metal_coordination_invalid",
                f"{key}: donors={len(donors)}, too_short={len(compressed)}",
            )
        if not set(rule.get("required_donor_chains", [])) <= {
            a["chain"] for a in donors
        }:
            issue("metal_anchor_missing", key)


def _screen_cross_chain_clashes(
    atoms: list[dict],
    ligands: dict,
    proteins: dict,
    contract: dict,
    measurements: dict,
    issue: Callable[[str, str], None],
) -> tuple[list[dict], Chem.PeriodicTable]:
    """Screen nonmetal clashes while retaining declared covalent-link exemptions."""
    # Gross clash screen. Metal contacts require their own coordination checks below.
    heavy = [a for a in atoms if a["element"] != "H"]
    ptable = Chem.GetPeriodicTable()
    severe = 0
    closest = None
    exemptions = {
        frozenset((tuple(p[0]), tuple(p[1])))
        for p in contract.get("covalent_links", [])
    }
    for ch in ligands:
        la = [
            a
            for a in heavy
            if a["chain"] == ch
            and ptable.GetAtomicNumber(a["element"].title()) not in METALS
        ]
        other = [
            a
            for a in heavy
            if a["chain"] != ch
            and (a["chain"] in proteins or a["chain"] > ch)
            and ptable.GetAtomicNumber(a["element"].title()) not in METALS
        ]
        if not la or not other:
            continue
        coords = np.array([a["xyz"] for a in other])
        radii = np.array([ptable.GetRvdw(a["element"].title()) for a in other])
        for atom in la:
            ds = np.linalg.norm(coords - atom["xyz"], axis=1)
            closest = (
                min(float(ds.min()), closest)
                if closest is not None
                else float(ds.min())
            )
            cutoff = contract.get("clash_fraction", 0.65) * (
                radii + ptable.GetRvdw(atom["element"].title())
            )
            for i in np.flatnonzero(ds < cutoff):
                pair = frozenset(
                    (
                        (atom["chain"], atom["residue"], atom["name"]),
                        (other[i]["chain"], other[i]["residue"], other[i]["name"]),
                    )
                )
                if pair not in exemptions:
                    severe += 1
    measurements.update(
        severe_cross_chain_clashes=severe, closest_nonmetal_cross_chain_distance=closest
    )
    if severe:
        issue("severe_cross_chain_clash", str(severe))
    return heavy, ptable


def _measure_role_distances(
    contract: dict,
    resolved: dict,
    measurements: dict,
    missing: Callable[[str, str], None],
) -> None:
    """Measure only the explicitly contracted pairs of resolved roles."""
    distances = {}
    for name, pair in contract.get("distances", {}).items():
        if len(pair) != 2 or any(r not in resolved for r in pair):
            missing("distance_roles_unresolved", name)
            continue
        distances[name] = round(
            float(np.linalg.norm(resolved[pair[0]]["xyz"] - resolved[pair[1]]["xyz"])),
            4,
        )
    if not contract.get("distances"):
        missing("distance_contract_missing", "No justified distance definitions")
    measurements["role_distances"] = distances


def _resolve_declared_roles(
    contract: dict,
    proteins: dict,
    graphs: dict[str, Chem.Mol],
    atom_names: dict,
    atoms: list[dict],
    index: dict,
    expected_lig: dict,
    rxn: dict | None,
    reaction: str | None,
    resolved: dict,
    issue: Callable[[str, str], None],
    missing: Callable[[str, str], None],
) -> None:
    """Resolve catalytic roles using declared evidence and graph topology."""
    # Resolve roles from declared evidence + graph topology, not nearest-atom distances.
    roles = contract.get("roles", {})
    if not roles:
        missing("reactive_roles_missing", "No chemically justified atom roles")
    for role, rule in roles.items():
        ch = rule["chain"]
        candidates = []
        if ch in proteins:
            if not all(
                rule.get(k)
                for k in [
                    "residue",
                    "resname",
                    "atom_name",
                    "element",
                    "evidence",
                    "sequence_sha256",
                ]
            ):
                missing("catalytic_site_evidence_missing", role)
                continue
            digest = hashlib.sha256(proteins[ch]["sequence"].encode()).hexdigest()
            if digest != rule["sequence_sha256"]:
                issue("catalytic_annotation_sequence_mismatch", role)
                continue
            a = index.get((ch, int(rule["residue"]), rule["atom_name"]))
            if (
                a is None
                or a["resname"] != rule["resname"]
                or a["element"] != rule["element"].upper()
            ):
                issue("catalytic_atom_identity_mismatch", role)
                continue
            candidates = [a]
        elif ch in graphs and ch in atom_names:
            ref = graphs[ch]
            query = Chem.MolFromSmarts(rule.get("smarts", ""))
            if query is None or not rule.get("smarts") or not rule.get("evidence"):
                missing("reactive_atom_chemistry_missing", role)
                continue
            try:
                indices = {
                    m[int(rule.get("query_atom", 0))]
                    for m in ref.GetSubstructMatches(query, uniquify=False)
                }
            except IndexError:
                issue("invalid_smarts_atom_index", role)
                continue
            if rule.get("reaction_map") is not None:
                mapped = Chem.MolFromSmiles(expected_lig[ch].get("mapped_smiles", ""))
                mapnum = rule["reaction_map"]
                if mapped is None or not rxn or mapnum not in rxn["reactive_maps"]:
                    issue("atom_not_mapped_reaction_center", role)
                    continue
                # Verify the supplied atom-map assignment against the actual reactant,
                # since substructure matching itself ignores atom-map labels.
                left = Chem.MolFromSmiles(reaction.split(">>")[0])
                left_atoms = {a.GetAtomMapNum(): a for a in left.GetAtoms()}
                consistent = True
                for atom in mapped.GetAtoms():
                    source = left_atoms.get(atom.GetAtomMapNum())
                    if (
                        source is None
                        or atom.GetAtomicNum() != source.GetAtomicNum()
                        or atom.GetFormalCharge() != source.GetFormalCharge()
                    ):
                        consistent = False
                        break
                    src_bonds = sorted(
                        (
                            n.GetAtomMapNum(),
                            str(
                                left.GetBondBetweenAtoms(
                                    source.GetIdx(), n.GetIdx()
                                ).GetBondType()
                            ),
                        )
                        for n in source.GetNeighbors()
                    )
                    mapped_bonds = sorted(
                        (
                            n.GetAtomMapNum(),
                            str(
                                mapped.GetBondBetweenAtoms(
                                    atom.GetIdx(), n.GetIdx()
                                ).GetBondType()
                            ),
                        )
                        for n in atom.GetNeighbors()
                    )
                    if src_bonds != mapped_bonds:
                        consistent = False
                        break
                if not consistent:
                    issue("reaction_fragment_mapping_mismatch", role)
                    continue
                qids = [
                    a.GetIdx() for a in mapped.GetAtoms() if a.GetAtomMapNum() == mapnum
                ]
                matches = ref.GetSubstructMatches(
                    mapped, useChirality=True, uniquify=False, maxMatches=1001
                )
                if (
                    len(qids) != 1
                    or mapped.GetNumAtoms() != ref.GetNumAtoms()
                    or not matches
                    or len(matches) >= 1001
                ):
                    missing("reaction_atom_mapping_ambiguous", role)
                    continue
                indices &= {match[qids[0]] for match in matches}
            else:
                missing("reactive_atom_map_unverified", role)
            if "atom_name" in rule:
                if not rule.get("assignment_evidence"):
                    missing("atom_assignment_evidence_missing", role)
                    continue
                indices &= {atom_names[ch].get(rule["atom_name"], -1)}
            if len(indices) != 1:
                (issue if not indices else missing)(
                    "reactive_atom_not_unique", f"{role}: {len(indices)} matches"
                )
                continue
            idx = next(iter(indices))
            name = ref.GetAtomWithIdx(idx).GetProp("name")
            candidates = [a for a in atoms if a["chain"] == ch and a["name"] == name]
        else:
            missing("role_chain_unavailable", role)
            continue
        if len(candidates) != 1:
            issue("role_atom_ambiguous", role)
        else:
            resolved[role] = candidates[0]


def _validate_ligand_geometry(
    graphs: dict[str, Chem.Mol],
    atoms: list[dict],
    contract: dict,
    expected_lig: dict,
    issue: Callable[[str, str], None],
    missing: Callable[[str, str], None],
) -> dict[str, dict[str, int]]:
    """Check ligand atom names, covalent geometry, rings and stereochemistry."""
    atom_names = {}
    for ch, ref in graphs.items():
        named = {}
        for atom in ref.GetAtoms():
            if not atom.HasProp("name"):
                missing("graph_atom_names_missing", ch)
                break
            name = atom.GetProp("name")
            if name in named:
                issue("duplicate_graph_atom_name", f"{ch}:{name}")
            named[name] = atom.GetIdx()
        else:
            atom_names[ch] = named
            observed = [a for a in atoms if a["chain"] == ch and a["element"] != "H"]
            if len({a["residue"] for a in observed}) != 1:
                issue("ligand_residue_ambiguous", ch)
                continue
            by_name = {a["name"]: a for a in observed}
            if set(by_name) != set(named):
                issue("ligand_atom_set_mismatch", ch)
                continue
            coords = np.zeros((ref.GetNumAtoms(), 3))
            for name, idx in named.items():
                a = by_name[name]
                coords[idx] = a["xyz"]
                if a["element"] != ref.GetAtomWithIdx(idx).GetSymbol().upper():
                    issue("atom_element_mismatch", f"{ch}:{name}")
            table = Chem.GetPeriodicTable()
            bad = []
            for bond in ref.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                length = float(np.linalg.norm(coords[i] - coords[j]))
                radius = sum(
                    table.GetRcovalent(ref.GetAtomWithIdx(x).GetAtomicNum())
                    for x in (i, j)
                )
                if not 0.65 * radius <= length <= 1.35 * radius:
                    bad.append(
                        {
                            "atoms": [
                                ref.GetAtomWithIdx(x).GetProp("name") for x in (i, j)
                            ],
                            "distance": round(length, 3),
                        }
                    )
            if bad:
                issue("implausible_covalent_bond", f"{ch}: {bad}")
            for ring in ref.GetRingInfo().AtomRings():
                if all(ref.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    ring_xyz = coords[list(ring)]
                    rms = float(
                        np.linalg.svd(
                            ring_xyz - ring_xyz.mean(axis=0), compute_uv=False
                        )[-1]
                        / np.sqrt(len(ring))
                    )
                    if rms > contract.get("max_aromatic_plane_rms", 0.25):
                        issue("nonplanar_aromatic_ring", f"{ch}: RMS={rms:.3f} A")
            # Preserve graph connectivity; assign stereo from the actual pose, never redetect bonds.
            posemol = Chem.Mol(ref)
            conf = Chem.Conformer(len(coords))
            for i, xyz in enumerate(coords):
                conf.SetAtomPosition(i, xyz.tolist())
            posemol.RemoveAllConformers()
            posemol.AddConformer(conf)
            Chem.AssignStereochemistry(ref, force=True, cleanIt=True)
            Chem.AssignStereochemistryFrom3D(posemol, replaceExistingTags=True)
            Chem.AssignStereochemistry(posemol, force=True, cleanIt=True)
            for a, b in zip(ref.GetAtoms(), posemol.GetAtoms()):
                if a.HasProp("_CIPCode") and (
                    not b.HasProp("_CIPCode")
                    or a.GetProp("_CIPCode") != b.GetProp("_CIPCode")
                ):
                    stable_center = a.GetAtomicNum() in (6, 14)
                    reviewed = expected_lig.get(ch, {}).get(
                        "heteroatom_stereo_evidence"
                    )
                    (issue if stable_center or reviewed else missing)(
                        "pose_stereochemistry_mismatch"
                        if stable_center or reviewed
                        else "heteroatom_stereo_requires_review",
                        f"{ch}:{a.GetProp('name')}",
                    )
            for a, b in zip(ref.GetBonds(), posemol.GetBonds()):
                if (
                    a.GetStereo()
                    not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
                    and a.GetStereo() != b.GetStereo()
                ):
                    issue(
                        "pose_bond_stereochemistry_mismatch", f"{ch}: bond {a.GetIdx()}"
                    )
    return atom_names


def _validate_pose_sequences(
    proteins: dict, atoms: list[dict], issue: Callable[[str, str], None]
) -> None:
    """Check every coordinate residue against its declared protein sequence."""
    # Check protein sequence against every resolved residue, not just atom counts.
    from Bio.Data.PDBData import protein_letters_3to1

    for ch, protein in proteins.items():
        residues = {a["residue"]: a["resname"] for a in atoms if a["chain"] == ch}
        sequence = protein.get("sequence", "")
        if set(residues) != set(range(1, len(sequence) + 1)) or any(
            protein_letters_3to1.get(residues.get(i, ""), "X") != aa
            for i, aa in enumerate(sequence, 1)
        ):
            issue("pose_protein_sequence_mismatch", ch)


def _validate_ligand_inputs(
    ligands: dict,
    expected_lig: dict,
    graphs: dict[str, Chem.Mol],
    measurements: dict,
    issue: Callable[[str, str], None],
    missing: Callable[[str, str], None],
) -> None:
    """Validate supplied ligand graphs, identities, charge and reviewed states."""
    for ch, lig in ligands.items():
        expected = expected_lig.get(ch, {})
        if not expected.get("identity_evidence"):
            missing("ligand_identity_evidence_missing", ch)
        if not expected.get("state_evidence"):
            missing("ligand_state_unreviewed", ch)
        ref = graphs.get(ch)
        if ref is None:
            missing("ligand_graph_missing", ch)
            continue
        ref = Chem.RemoveHs(Chem.Mol(ref))
        graphs[ch] = ref
        try:
            Chem.SanitizeMol(ref)
        except Exception as exc:
            issue("invalid_ligand_valence", f"{ch}: {exc}")
            continue
        if len(Chem.GetMolFrags(ref)) != 1:
            issue("disconnected_ligand_graph", ch)
        for info in Chem.FindPotentialStereo(ref):
            if info.specified != Chem.StereoSpecified.Unspecified:
                continue
            hetero = (
                info.type == Chem.StereoType.Atom_Tetrahedral
                and ref.GetAtomWithIdx(info.centeredOn).GetAtomicNum() not in (6, 14)
            )
            missing(
                "heteroatom_stereo_requires_review"
                if hetero
                else "ligand_stereochemistry_unassigned",
                ch,
            )
        expected_mol = Chem.MolFromSmiles(expected.get("expected_smiles", ""))
        if expected_mol is None or not expected.get("expected_smiles"):
            missing("expected_ligand_structure_missing", ch)
        elif _canonical(ref) != _canonical(expected_mol):
            issue("ligand_identity_mismatch", ch)
        if "smiles" in lig:
            inp = Chem.MolFromSmiles(lig["smiles"])
            if inp is None or _canonical(inp) != _canonical(ref):
                issue("input_graph_mismatch", ch)
        elif lig.get("ccd") != expected.get("ccd"):
            issue("ccd_identity_mismatch", ch)
        charge = Chem.GetFormalCharge(ref)
        measurements.setdefault("ligand_charges", {})[ch] = charge
        if expected.get("charge") is None:
            missing("expected_charge_missing", ch)
        elif charge != expected["charge"]:
            issue("ligand_charge_mismatch", f"{ch}: {charge} vs {expected['charge']}")


def _validate_protein_inputs(
    proteins: dict,
    expected_prot: dict,
    issue: Callable[[str, str], None],
    missing: Callable[[str, str], None],
) -> None:
    """Validate expected protein identities and their MSA query sequences."""
    for ch, p in proteins.items():
        expected = expected_prot.get(ch, {})
        if p.get("sequence") != expected.get("sequence"):
            issue("protein_sequence_mismatch", ch)
        if not expected.get("evidence"):
            missing("protein_identity_evidence_missing", ch)
        msa = p.get("msa")
        if not msa or str(msa).lower() == "empty":
            issue("msa_missing", ch)
        else:
            import csv

            try:
                with Path(msa).open() as handle:
                    query = next(csv.DictReader(handle))["sequence"]
                if query != p.get("sequence"):
                    issue("msa_sequence_mismatch", ch)
            except (OSError, KeyError, StopIteration):
                issue("msa_unreadable", ch)


def _input_entities(
    document: dict, issue: Callable[[str, str], None]
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Collect declared chains and report duplicate or unsupported entities."""
    proteins, ligands = {}, {}
    for entry in document.get("sequences", []):
        kind = (
            "protein" if "protein" in entry else "ligand" if "ligand" in entry else None
        )
        if kind is None:
            issue(
                "unsupported_entity",
                "Only explicit protein/ligand declarations supported",
            )
            continue
        data = entry[kind]
        ids = data.get("id", [])
        for ch in [ids] if isinstance(ids, str) else ids:
            if ch in proteins or ch in ligands:
                issue("duplicate_chain", ch)
            (proteins if kind == "protein" else ligands)[ch] = data
    return proteins, ligands


def _canonical(mol):
    mol = Chem.RemoveHs(Chem.Mol(mol))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def reaction_checks(reaction: str) -> dict[str, Any]:
    """Check all explicit non-H element counts, plus mapped reaction centers if supplied.

    Stoichiometric coefficients must be expanded as repeated SMILES fragments.
    Missing atoms/co-reactants are reported, not silently balanced by this routine.
    """
    left, right = reaction.split(">>")
    reactant, product = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if reactant is None or product is None:
        raise ValueError("Invalid reaction molecule")
    counts = lambda m: Counter(
        a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() != 1
    )
    lcount, rcount = counts(reactant), counts(product)
    out = {
        "heavy_elements_balanced": lcount == rcount,
        "reactant_elements": dict(lcount),
        "product_elements": dict(rcount),
        "mapping_complete": False,
        "reactive_maps": [],
    }

    def mapped(m):
        atoms = [a for a in m.GetAtoms() if a.GetAtomicNum() != 1]
        ids = [a.GetAtomMapNum() for a in atoms]
        if any(i <= 0 for i in ids) or len(ids) != len(set(ids)):
            return None
        return {a.GetAtomMapNum(): a for a in atoms}

    la, ra = mapped(reactant), mapped(product)
    if la is None or ra is None or la.keys() != ra.keys():
        return out
    if any(la[i].GetAtomicNum() != ra[i].GetAtomicNum() for i in la):
        return out

    def bonds(m):
        return {
            tuple(
                sorted(
                    (b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum())
                )
            ): (b.GetBondTypeAsDouble(), b.GetIsAromatic())
            for b in m.GetBonds()
            if b.GetBeginAtom().GetAtomicNum() != 1
            and b.GetEndAtom().GetAtomicNum() != 1
        }

    lb, rb = bonds(reactant), bonds(product)
    centers = {
        i
        for bond in lb.keys() | rb.keys()
        if lb.get(bond) != rb.get(bond)
        for i in bond
    }
    centers.update(
        i
        for i in la
        if (la[i].GetFormalCharge(), la[i].GetTotalNumHs())
        != (ra[i].GetFormalCharge(), ra[i].GetTotalNumHs())
    )
    out.update(mapping_complete=True, reactive_maps=sorted(centers))
    return out


def read_pose_atoms(cif_path: Path) -> list[dict[str, Any]]:
    """Read explicit atom identity and coordinates; reject altlocs/duplicate identities below."""
    fields = [
        "auth_asym_id",
        "auth_seq_id",
        "label_comp_id",
        "label_atom_id",
        "type_symbol",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "pdbx_PDB_model_num",
        "label_alt_id",
    ]
    try:
        import gemmi

        block = gemmi.cif.read_file(str(cif_path)).sole_block()
        columns = [list(block.find_values("_atom_site." + f)) for f in fields]
        columns = [[gemmi.cif.as_string(x) for x in col] for col in columns]
    except ImportError:
        from Bio.PDB.MMCIF2Dict import MMCIF2Dict

        data = MMCIF2Dict(str(cif_path))
        columns = [data.get("_atom_site." + f, []) for f in fields]
    n = len(columns[0])
    if any(len(col) not in (0, n) for col in columns):
        raise ValueError("Inconsistent mmCIF atom columns")
    columns = [col if col else ["."] * n for col in columns]
    out = []
    for row in zip(*columns):
        ch, res, comp, name, element, x, y, z, model, alt = row
        out.append(
            dict(
                chain=ch,
                residue=int(res),
                resname=comp,
                name=name,
                element=element.upper(),
                xyz=np.array([float(x), float(y), float(z)]),
                model=model,
                alt=alt,
            )
        )
    return out


def validate_complex(
    document: dict,
    cif_path: Path | None,
    contract: dict,
    ligand_graphs: dict[str, Chem.Mol] | None = None,
) -> dict[str, Any]:
    """Validate a cofold against an independently reviewed contract.

    Contract keys: proteins, ligands, reaction_smiles, roles, distances, metals,
    clash_fraction (default .65 of summed vdW radii). See tests/docs for examples.
    Ligand contracts require expected_smiles, charge, state_evidence, identity_evidence.
    Protein role contracts require residue, resname, atom_name, element, evidence,
    and sequence_sha256. Ligand roles require SMARTS and a chosen query-atom index;
    multiple matching atoms require an explicit atom_name and assignment_evidence.
    A reaction_map additionally requires a graph-isomorphic mapped_smiles fragment.
    """
    issues, measurements, resolved = [], {}, {}
    graphs = ligand_graphs or {}

    def issue(code, detail, severity="error"):
        issues.append(dict(code=code, detail=detail, severity=severity))

    def missing(code, detail):
        issue(code, detail, "unverified")

    def result():
        status = (
            "fail"
            if any(i["severity"] == "error" for i in issues)
            else ("unverified" if issues else "pass")
        )
        return dict(
            status=status,
            eligible_for_reranking=status == "pass",
            issues=issues,
            measurements=measurements,
            resolved_atoms={
                k: {x: v for x, v in a.items() if x != "xyz"}
                for k, a in resolved.items()
            },
            accepted_distances=measurements.get("role_distances", {})
            if status == "pass"
            else {},
        )

    proteins, ligands = _input_entities(document, issue)

    expected_prot, expected_lig = (
        contract.get("proteins", {}),
        contract.get("ligands", {}),
    )
    if not expected_prot or not expected_lig:
        missing(
            "input_contract_missing",
            "Independent expected protein/ligand identities required",
        )
    if set(proteins) != set(expected_prot) or set(ligands) != set(expected_lig):
        issue("chain_set_mismatch", "Input chain identities differ from contract")
    _validate_protein_inputs(
        proteins=proteins, expected_prot=expected_prot, issue=issue, missing=missing
    )

    _validate_ligand_inputs(
        ligands=ligands,
        expected_lig=expected_lig,
        graphs=graphs,
        measurements=measurements,
        issue=issue,
        missing=missing,
    )

    reaction = contract.get("reaction_smiles")
    rxn = None
    if not reaction:
        missing("reaction_missing", "No target reaction supplied")
    else:
        try:
            rxn = reaction_checks(reaction)
            measurements["reaction"] = rxn
            if not rxn["heavy_elements_balanced"]:
                issue(
                    "reaction_element_imbalance", "Explicit non-H atoms not conserved"
                )
            if not rxn["mapping_complete"]:
                missing(
                    "reaction_mapping_missing",
                    "Unique complete heavy-atom maps required",
                )
        except (ValueError, AttributeError):
            issue("invalid_reaction", "Reaction parsing failed")
    if cif_path is None:
        missing("pose_missing", "No coordinates supplied")
        return result()
    try:
        atoms = read_pose_atoms(cif_path)
    except (ValueError, KeyError, OSError) as exc:
        issue("pose_unreadable", str(exc))
        return result()
    index = {}
    for a in atoms:
        key = (a["chain"], a["residue"], a["name"])
        if key in index or a["alt"] not in (".", "?", ""):
            issue("ambiguous_atom_identity", str(key))
        index[key] = a
        if not np.isfinite(a["xyz"]).all():
            issue("nonfinite_coordinate", str(key))
    if len({a["model"] for a in atoms}) != 1:
        issue("multiple_models", "Supply one diffusion sample per call")
    if {a["chain"] for a in atoms} != set(proteins) | set(ligands):
        issue("pose_chain_mismatch", "Unexpected or missing chain")
    _validate_pose_sequences(proteins, atoms, issue)

    atom_names = _validate_ligand_geometry(
        graphs=graphs,
        atoms=atoms,
        contract=contract,
        expected_lig=expected_lig,
        issue=issue,
        missing=missing,
    )

    _resolve_declared_roles(
        contract=contract,
        proteins=proteins,
        graphs=graphs,
        atom_names=atom_names,
        atoms=atoms,
        index=index,
        expected_lig=expected_lig,
        rxn=rxn,
        reaction=reaction,
        resolved=resolved,
        issue=issue,
        missing=missing,
    )

    _measure_role_distances(
        contract=contract, resolved=resolved, measurements=measurements, missing=missing
    )

    heavy, ptable = _screen_cross_chain_clashes(
        atoms=atoms,
        ligands=ligands,
        proteins=proteins,
        contract=contract,
        measurements=measurements,
        issue=issue,
    )

    _validate_metal_coordination(
        contract=contract,
        heavy=heavy,
        ptable=ptable,
        measurements=measurements,
        issue=issue,
        missing=missing,
    )

    return result()


def rank_validated_candidates(records: list[dict], score_key: str) -> list[dict]:
    """Only candidates that passed every declared check can enter a validated ranking."""
    accepted = [
        r
        for r in records
        if r.get("validation", {}).get("eligible_for_reranking") is True
    ]
    if any(not np.isfinite(float(r[score_key])) for r in accepted):
        raise ValueError("Nonfinite ranking score")
    return sorted(
        accepted, key=lambda r: (-float(r[score_key]), str(r.get("accession", "")))
    )


def score_validated_ensemble(
    document: dict,
    cif_paths: list[Path],
    contract: dict,
    ligand_graphs: dict[str, Chem.Mol],
    *,
    sample_scores: list[float],
    expected_samples: int,
    min_valid_samples: int,
) -> dict[str, Any]:
    """Score only poses passing the same preregistered contract, preserving failure rates.

    Sample scores must correspond one-to-one to the supplied CIFs (e.g. a declared
    confidence-JSON metric). Never reuse legacy nearest-atom geometry. The caller
    explicitly sets the sample budget and acceptance count before examining labels.
    """
    if expected_samples < 1 or not 1 <= min_valid_samples <= expected_samples:
        raise ValueError("Invalid ensemble acceptance policy")
    if len(cif_paths) != len(sample_scores):
        raise ValueError("Scores and coordinate samples must match one-to-one")
    if len({Path(p).resolve() for p in cif_paths}) != len(cif_paths):
        raise ValueError("Repeated coordinate file in ensemble")
    if not np.isfinite(np.asarray(sample_scores, dtype=float)).all():
        raise ValueError("Nonfinite sample score")
    reports = [
        validate_complex(document, Path(p), contract, ligand_graphs) for p in cif_paths
    ]
    accepted = [i for i, r in enumerate(reports) if r["eligible_for_reranking"]]
    eligible = len(cif_paths) == expected_samples and len(accepted) >= min_valid_samples
    distances = (
        {
            name: float(
                np.median([reports[i]["accepted_distances"][name] for i in accepted])
            )
            for name in contract.get("distances", {})
        }
        if eligible
        else {}
    )
    return dict(
        validation={
            "eligible_for_reranking": eligible,
            "status": "pass" if eligible else "unverified_or_failed",
            "expected_samples": expected_samples,
            "min_valid_samples": min_valid_samples,
        },
        samples=reports,
        n_samples=len(cif_paths),
        n_valid_samples=len(accepted),
        valid_fraction=len(accepted) / len(reports) if reports else 0.0,
        mean_validated_score=float(np.mean([sample_scores[i] for i in accepted]))
        if eligible
        else None,
        median_validated_distances=distances,
    )
