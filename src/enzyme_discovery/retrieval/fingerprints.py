"""Direction-canonicalised reaction fingerprints and exact similarity kernels.

Matches the repository's benchmark-winning conventions in
`amide_synthesis/reaction_search/encode_and_search.py`:
  - DRFP: 2048-bit binary reaction fingerprint (`DrfpEncoder`, `n_folded_length=2048`),
    packed with `np.packbits` (256 bytes/reaction) for compact storage and exact
    vectorized popcount Tanimoto.
  - ECFP4-diff: Morgan radius=2, fpSize=2048, count fingerprint `sum(rhs) - sum(lhs)`
    as float32, stored L2-normalised alongside its raw L2 norm so both pure
    ECFP4-diff cosine and exact Hybrid `[ECFP4-diff || DRFP]` L2-normalised cosine
    can be evaluated without duplicating a 4096-dim float32 matrix.
"""
from __future__ import annotations

import functools
import itertools

import numpy as np
from drfp import DrfpEncoder
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator as fpg

RDLogger.DisableLog("rdApp.*")

FP_DIM = 2048
PACKED_BYTES = FP_DIM // 8

_MORGAN = fpg.GetMorganGenerator(radius=2, fpSize=FP_DIM, includeChirality=True)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _wildcards_to_methyl_smiles(smi: str) -> str:
    if "*" not in smi:
        return smi
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(6)
            a.SetIsotope(0)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolToSmiles(out)


def sanitize_rxn_smiles_for_fp(rxn_smiles: str) -> str:
    """Replace wildcard atoms (*) with methyl for RDKit/DRFP fingerprinting."""
    if not rxn_smiles or ">>" not in rxn_smiles or "*" not in rxn_smiles:
        return rxn_smiles
    lhs, rhs = rxn_smiles.split(">>", 1)
    l_clean = ".".join(_wildcards_to_methyl_smiles(s) for s in lhs.split(".") if s)
    r_clean = ".".join(_wildcards_to_methyl_smiles(s) for s in rhs.split(".") if s)
    return f"{l_clean}>>{r_clean}"


def flip_rxn_smiles(rxn_smiles: str) -> str:
    """Swap `lhs>>rhs` to `rhs>>lhs`."""
    if ">>" not in rxn_smiles:
        return rxn_smiles
    lhs, rhs = rxn_smiles.split(">>", 1)
    return f"{rhs}>>{lhs}"


def canonicalize_direction(rxn_smiles: str, written_opposite: int | bool) -> str:
    """Flip reaction SMILES when `written_opposite` is truthy."""
    return flip_rxn_smiles(rxn_smiles) if written_opposite else rxn_smiles


def _side_ecfp4_count(smiles_list: list[str]) -> np.ndarray:
    vec = np.zeros(FP_DIM, dtype=np.float32)
    for smi in smiles_list:
        if not smi:
            continue
        smi_clean = _wildcards_to_methyl_smiles(smi)
        mol = Chem.MolFromSmiles(smi_clean)
        if mol is None:
            raise ValueError(f"Unparseable species SMILES: {smi!r}")
        vec += _MORGAN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    return vec


def compute_ecfp4_diff(rxn_smiles: str) -> tuple[np.ndarray, float]:
    """Return `(unit_vec, raw_l2_norm)` for chiral Morgan r=2 2048-dim count difference."""
    if not rxn_smiles or ">>" not in rxn_smiles:
        return np.zeros(FP_DIM, dtype=np.float32), 0.0
    lhs, rhs = rxn_smiles.split(">>", 1)
    l_parts = [s for s in lhs.split(".") if s]
    r_parts = [s for s in rhs.split(".") if s]
    if not l_parts and not r_parts:
        return np.zeros(FP_DIM, dtype=np.float32), 0.0
    diff = _side_ecfp4_count(r_parts) - _side_ecfp4_count(l_parts)
    norm = float(np.linalg.norm(diff))
    if norm > 0.0:
        unit = (diff / norm).astype(np.float32)
    else:
        unit = np.zeros(FP_DIM, dtype=np.float32)
    return unit, norm


def compute_drfp_packed(rxn_smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute packed 2048-bit DRFP `(N, 256) uint8` and `(N,) int32` popcounts."""
    n = len(rxn_smiles_list)
    if n == 0:
        return (
            np.zeros((0, PACKED_BYTES), dtype=np.uint8),
            np.zeros((0,), dtype=np.int32),
        )
    packed = np.zeros((n, PACKED_BYTES), dtype=np.uint8)
    pop = np.zeros((n,), dtype=np.int32)
    valid_idxs: list[int] = []
    valid_smis: list[str] = []
    for i, smi in enumerate(rxn_smiles_list):
        if smi and ">>" in smi:
            lhs, rhs = smi.split(">>", 1)
            if lhs.strip() or rhs.strip():
                valid_idxs.append(i)
                valid_smis.append(sanitize_rxn_smiles_for_fp(smi))
    if not valid_smis:
        return packed, pop
    raw = DrfpEncoder.encode(valid_smis, n_folded_length=FP_DIM)
    bits = np.asarray(raw, dtype=np.uint8)
    if bits.ndim == 1:
        bits = bits[None, :]
    bits = (bits > 0).astype(np.uint8)
    valid_packed = np.packbits(bits, axis=1)
    valid_pop = bits.sum(axis=1, dtype=np.int32)
    packed[valid_idxs] = valid_packed
    pop[valid_idxs] = valid_pop
    return packed, pop


def featurize_single_reaction(rxn_smiles: str) -> dict[str, np.ndarray | float | int]:
    """Compute DRFP (packed + popcount) and ECFP4-diff (unit + norm) for one reaction."""
    ecfp_unit, ecfp_norm = compute_ecfp4_diff(rxn_smiles)
    drfp_packed, drfp_pop = compute_drfp_packed([rxn_smiles])
    return {
        "drfp_packed": drfp_packed[0],
        "drfp_popcount": int(drfp_pop[0]),
        "ecfp4_diff_unit": ecfp_unit,
        "ecfp4_diff_norm": float(ecfp_norm),
    }


def drfp_tanimoto_batch(
    query_packed: np.ndarray,
    query_pop: int,
    cand_packed: np.ndarray,
    cand_pop: np.ndarray,
) -> np.ndarray:
    """Exact vectorized Tanimoto similarity between one packed DRFP and M candidates."""
    if len(cand_packed) == 0:
        return np.zeros((0,), dtype=np.float32)
    inter = _POPCOUNT_LUT[np.bitwise_and(cand_packed, query_packed)].sum(
        axis=1, dtype=np.int32
    )
    union = query_pop + cand_pop - inter
    out = np.zeros(len(cand_packed), dtype=np.float32)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def hybrid_cosine_batch(
    query_ecfp_unit: np.ndarray,
    query_ecfp_norm: float,
    query_drfp_packed: np.ndarray,
    query_drfp_pop: int,
    cand_ecfp_unit: np.ndarray,
    cand_ecfp_norm: np.ndarray,
    cand_drfp_packed: np.ndarray,
    cand_drfp_pop: np.ndarray,
) -> np.ndarray:
    """Exact L2-normalised cosine of `[ECFP4-diff || DRFP]` matching encode_and_search.py."""
    if len(cand_ecfp_unit) == 0:
        return np.zeros((0,), dtype=np.float32)
    drfp_dot = _POPCOUNT_LUT[np.bitwise_and(cand_drfp_packed, query_drfp_packed)].sum(
        axis=1, dtype=np.float32
    )
    ecfp_dot = (cand_ecfp_unit @ query_ecfp_unit) * (query_ecfp_norm * cand_ecfp_norm)
    q_hybrid_norm = float(np.sqrt(query_ecfp_norm * query_ecfp_norm + float(query_drfp_pop)))
    c_hybrid_norm = np.sqrt(cand_ecfp_norm * cand_ecfp_norm + cand_drfp_pop.astype(np.float32))
    denom = q_hybrid_norm * c_hybrid_norm
    out = np.zeros(len(cand_ecfp_unit), dtype=np.float32)
    nz = denom > 0.0
    out[nz] = (ecfp_dot[nz] + drfp_dot[nz]) / denom[nz]
    return out


# --------------------------------------------------------------------------
# Stage 2b: Whole-substrate bipartite Morgan Tanimoto + heavy-atom size ratio
# --------------------------------------------------------------------------
_MORGAN_2D = fpg.GetMorganGenerator(radius=2, fpSize=FP_DIM, includeChirality=False)


@functools.lru_cache(maxsize=32768)
def _organic_species_fp_and_size(smi: str):
    """Return `(MorganBitVect, n_heavy, noniso_smiles)` for an organic species (has C), else None."""
    if not smi:
        return None
    clean = _wildcards_to_methyl_smiles(smi)
    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return None
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        return None
    n_heavy = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    if n_heavy == 0:
        return None
    noniso = Chem.MolToSmiles(mol, isomericSmiles=False)
    return _MORGAN_2D.GetFingerprint(mol), n_heavy, noniso


def _extract_organic_sides(stripped_rxn_smiles: str) -> tuple[list, list]:
    if not stripped_rxn_smiles or ">>" not in stripped_rxn_smiles:
        return [], []
    lhs, rhs = stripped_rxn_smiles.split(">>", 1)
    l_list = [
        item
        for s in lhs.split(".")
        if s and (item := _organic_species_fp_and_size(s)) is not None
    ]
    r_list = [
        item
        for s in rhs.split(".")
        if s and (item := _organic_species_fp_and_size(s)) is not None
    ]
    return l_list, r_list


def is_self_condensation(stripped_rxn_smiles: str) -> bool:
    """True when >=2 organic reactants on the LHS are identical (e.g. 2 A -> A-A)."""
    l_list, _ = _extract_organic_sides(stripped_rxn_smiles)
    if len(l_list) < 2:
        return False
    return len({item[2] for item in l_list}) == 1


def _bipartite_match_side(
    q_side: list[tuple], c_side: list[tuple]
) -> tuple[float, float, float, float]:
    """Return `(mean_tanimoto, min_tanimoto, min_size_ratio, max_size_expansion)`
    for optimal 1-to-1 organic matching."""
    nq, nc = len(q_side), len(c_side)
    if nq == 0 or nc == 0:
        return 0.0, 0.0, 0.0, 0.0
    sim = [
        [DataStructs.TanimotoSimilarity(q_side[i][0], c_side[j][0]) for j in range(nc)]
        for i in range(nq)
    ]
    srat = [
        [
            min(q_side[i][1], c_side[j][1]) / max(q_side[i][1], c_side[j][1])
            for j in range(nc)
        ]
        for i in range(nq)
    ]
    sexp = [
        [c_side[j][1] / max(1, q_side[i][1]) for j in range(nc)]
        for i in range(nq)
    ]
    k = min(nq, nc)
    if max(nq, nc) <= 4:
        best_pairs = None
        best_sum = -1.0
        if nq <= nc:
            for perm in itertools.permutations(range(nc), nq):
                tot = sum(sim[i][perm[i]] for i in range(nq))
                if tot > best_sum:
                    best_sum = tot
                    best_pairs = [(i, perm[i]) for i in range(nq)]
        else:
            for perm in itertools.permutations(range(nq), nc):
                tot = sum(sim[perm[j]][j] for j in range(nc))
                if tot > best_sum:
                    best_sum = tot
                    best_pairs = [(perm[j], j) for j in range(nc)]
    else:
        used_c: set[int] = set()
        best_pairs = []
        for i in range(nq):
            best_j = max(
                (j for j in range(nc) if j not in used_c),
                key=lambda j: sim[i][j],
                default=None,
            )
            if best_j is not None:
                used_c.add(best_j)
                best_pairs.append((i, best_j))

    denom = max(nq, nc)
    pair_sims = [sim[i][j] for i, j in best_pairs]
    mean_tan = sum(pair_sims) / denom
    min_tan = min(pair_sims) if (pair_sims and k == denom) else 0.0
    min_srat = min(srat[i][j] for i, j in best_pairs) if best_pairs else 0.0
    max_sexp = max(sexp[i][j] for i, j in best_pairs) if best_pairs else 0.0
    if k < denom:
        min_srat *= k / denom
    return float(mean_tan), float(min_tan), float(min_srat), float(max_sexp)


def compute_whole_substrate_similarity(
    query_stripped_smiles: str, cand_stripped_smiles: str
) -> dict[str, float | bool]:
    """Compute direction-symmetric Stage-2b whole-substrate + whole-product
    bipartite Tanimoto, RMS reaction-side similarity (`sp_rms_tanimoto`),
    worst-pair heavy-atom size ratio, asymmetric size expansion
    (max cand_heavy / query_heavy), self-condensation flag, and composite
    `substrate_score`."""
    ql, qr = _extract_organic_sides(query_stripped_smiles)
    cl, cr = _extract_organic_sides(cand_stripped_smiles)

    f_sub, f_min, f_srat, f_sexp = _bipartite_match_side(ql, cl)
    f_prod, _, _, _ = _bipartite_match_side(qr, cr)
    f_rms = float(np.sqrt(0.5 * (f_sub * f_sub + f_prod * f_prod)))

    r_sub, r_min, r_srat, r_sexp = _bipartite_match_side(qr, cl)
    r_prod, _, _, _ = _bipartite_match_side(ql, cr)
    r_rms = float(np.sqrt(0.5 * (r_sub * r_sub + r_prod * r_prod)))

    # Pick the better-aligned direction (handling undirected Rhea/ModelSEED & bridged queries)
    use_rev = (r_rms > f_rms + 1e-6) or (
        len(ql) != len(cl) and len(ql) == len(cr) and len(qr) == len(cl) and r_rms >= f_rms - 1e-6
    )
    if use_rev:
        sub_mean, sub_min, size_rat, size_exp, prod_tan, sp_rms = (
            r_sub, r_min, r_srat, r_sexp, r_prod, r_rms
        )
    else:
        sub_mean, sub_min, size_rat, size_exp, prod_tan, sp_rms = (
            f_sub, f_min, f_srat, f_sexp, f_prod, f_rms
        )

    sub_score = 0.45 * sp_rms + 0.20 * sub_min + 0.15 * prod_tan + 0.20 * size_rat
    cand_self = (len(cl) >= 2 and len({item[2] for item in cl}) == 1) or (
        len(cr) >= 2 and len({item[2] for item in cr}) == 1
    )
    return {
        "substrate_tanimoto": round(sub_mean, 4),
        "substrate_min_tanimoto": round(sub_min, 4),
        "product_tanimoto": round(prod_tan, 4),
        "sp_rms_tanimoto": round(sp_rms, 4),
        "size_ratio": round(size_rat, 4),
        "size_expansion": round(size_exp, 4),
        "substrate_score": round(sub_score, 4),
        "is_self_condensation": cand_self,
    }
