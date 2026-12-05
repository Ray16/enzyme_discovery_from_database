"""Functional-group panel, molecule standardisation, cofactor recognition and
reaction-signature assembly for TRANSFORMATION classification of ModelSEED.

(Called "transformation", not "mechanism": a signature records which groups
appear / disappear across the arrow, not the electron-pushing pathway.)

Design (v2) -- each point fixes a measured defect of v1, which used RDKit's
85 `Chem.Fragments` + 14 supplement SMARTS and masked groups by SMARTS:

1. CURATED, BIOCHEMISTRY PANEL instead of RDKit `fr_*`.  The fr_* set is a
   drug-likeness/metabolism-site set: it has aliases (fr_COO/fr_COO2,
   fr_Al_OH/_noTert, fr_C=O/_noCOO, fr_ketone/_Topliss, fr_phenol/_noOrthoHbond),
   non-FG site descriptors (fr_allylic_oxid, fr_bicyclic, fr_aryl_methyl,
   fr_para_hydroxylation, fr_Ndealkylation*), and N-by-H-count counters
   (fr_NH0/1/2 count amide N too).  Aliases split one chemistry into several
   classes whenever the alias definitions disagree (e.g. tertiary alcohols).
   The v2 groups are written to be MUTUALLY EXCLUSIVE where chemistry allows
   (an acetal O is not also an "ether", a lactone is not also an "ester", a
   urea is not also an "amide"); the documented, intentional nestings are
   enol/alkene (enol C=C is also counted as alkene).
2. CHARGE NORMALISATION before counting (RDKit Uncharger).  ModelSEED stores
   pH-7 microspecies, so a free amine is [NH3+], which fr_* counted as
   "quaternary N" (2,127 v1 signatures carried fr_quatN).  Patterns that touch
   acids stay charge-tolerant because the Uncharger keeps a counter-anion next
   to a permanent cation (e.g. NAD+ phosphates).
3. COFACTORS REMOVED BY MOLECULE IDENTITY, IN CONJUGATE PAIRS, not by masking
   SMARTS groups.  v1's "redox mask" (fr_pyridine/fr_dihydropyridine) never
   fired -- NADH was seen as "-fr_Ar_N, +fr_allylic_oxid, +x_alkene_CC" in 5,528
   reactions -- and its phosphate mask deleted the substrate's own
   phosphorylation (kinases collapsed to a bare "-OH" class).  v2 recognises
   cofactors by InChIKey connectivity block (protonation/tautomer-insensitive;
   structures from the ModelSEED compound DB) and removes them only when the
   conjugate partner is on the other side (NAD+ <-> NADH, ATP <-> ADP (+Pi),
   ATP <-> AMP + PPi, SAM <-> SAH, PAPS <-> PAP, quinone <-> quinol, ...).
   The removed pair is kept as a separate signed COFACTOR token.
4. PHOSPHORUS IS DESCRIBED AT THE BOND LEVEL (C-O-P ester link, P-O-P
   anhydride link, acyl-O-P, enol-O-P, N-P, C-P, P-O-S), so phosphoryl,
   nucleotidyl and glycosyl transfers are all visible after cofactor removal.
5. SMALL INORGANIC SPECIES are TOKENS (H2O, CO2, NH3, O2, H2O2, Pi, PPi,
   sulfate, ...) instead of being run through organic SMARTS, so
   decarboxylation, hydrolysis, ammonia-lyase and oxygenase chemistry are
   explicit.
6. SKELETON TOKENS (ring count, aromatic-ring count) so cyclisation, ring
   opening and (de)aromatisation are not invisible.
7. EMPTY SIGNATURES ARE SUB-TYPED (identical sides, stereo-only,
   cofactor-only, isomerisation, group transfer) instead of one opaque
   "no change" bucket.
8. IMIDIC-ACID TAUTOMERS -> AMIDES.  ModelSEED stores some amides/ureas as
   C(OH)=N (urea itself is 'NC(=[NH2+])[O-]'; 274 species, 494 reactions), which
   hides the amide/urea group.  A targeted O-H/C=N -> C=O/N-H fix is applied;
   full RDKit tautomer canonicalisation was tested and scored slightly WORSE
   against EC (it is molecule-global and rewrites unrelated parts), so it is
   only an option.
9. HEAVY-ATOM BALANCE CHECK.  Reactions whose heavy-atom element counts differ
   between sides (e.g. a hydroxylation written without O2) get status
   'unbalanced' and are not classified -- their "signature" is an artefact.

Counting rule: each pattern names its ANCHOR atom(s); the count is the number of
distinct anchor sets, so symmetric or multiply-embeddable groups count once.
"""

from __future__ import annotations

from typing import Any

import collections
import csv
import glob
import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------
# 1. Functional-group panel: (name, SMARTS, anchor atom indices, description)
# --------------------------------------------------------------------------
# Re-usable atom environments.
_ACYL_C = "[CX3;$(C[#6]),$([CH1])]"  # carbonyl C bonded to C or H (acyl)
_NOT_HETERO_CARBONYL = "!$([#6]=[O,S,N])"  # carbon not doubly bonded to O/S/N
# carbon not bearing a second O, N, or S (aliphatic 'N' alone would miss the
# aromatic n of nucleosides and count their ring O as an ether; S covers S-glycosides)
_NOT_ACETAL_C = "!$([CX4]([OX2])[OX2,#7,#16])"
_AMINE_N = "!$(N[#6]=[#7,#8,#16]);!$(N[#7,#8,#15,#16])"  # not amide/amidine/N-X

PANEL = [
    # ---- oxygen ---------------------------------------------------------
    (
        "alcohol",
        "[OX2H1][CX4;!$(C([OX2H1])[OX2,NX3,SX2])]",
        (0,),
        "aliphatic OH (excludes hemiacetal/gem-diol/hemiaminal/hemithioacetal carbons)",
    ),
    (
        "hemiacetal",
        "[OX2H1][CX4]([OX2][#6])",
        (0,),
        "hemiacetal/hemiketal OH (cyclic sugars)",
    ),
    ("gem_diol", "[OX2H1][CX4][OX2H1]", (1,), "carbonyl hydrate C(OH)2"),
    (
        "hemiaminal",
        "[OX2H1][CX4;!$(C([OX2H1])[OX2])]([NX3])",
        (0,),
        "carbinolamine / hemiaminal C(OH)(N)",
    ),
    (
        "hemithioacetal",
        "[OX2H1][CX4;!$(C([OX2H1])[OX2,NX3])]([SX2][#6])",
        (0,),
        "hemithioacetal C(OH)(SR)",
    ),
    ("phenol", "[OX2H1]c", (0,), "aromatic OH"),
    ("enol", "[OX2H1][CX3]=[CX3]", (0,), "enol OH"),
    (
        "ether",
        f"[OX2;!a;!r3]([#6;{_NOT_HETERO_CARBONYL};{_NOT_ACETAL_C}])"
        f"[#6;{_NOT_HETERO_CARBONYL};{_NOT_ACETAL_C}]",
        (0,),
        "C-O-C ether (excludes acetal/hemiacetal/ester/epoxide/glycoside O)",
    ),
    ("epoxide", "[OX2r3]([#6])[#6]", (0,), "epoxide O"),
    (
        "acetal",
        "[CX4;!$(C([OX2;R])[OX2;!R])]([OX2][#6])[OX2][#6]",
        (0,),
        "acetal/ketal C that is not a glycosidic centre",
    ),
    (
        "O_glycoside",
        "[CX4;R]([OX2;R][#6])[OX2;!R][#6]",
        (0,),
        "glycosidic C: ring-O + exocyclic O-C",
    ),
    (
        "N_glycoside",
        "[CX4;R]([OX2;R][#6])[#7]",
        (0,),
        "N-glycosidic C (nucleosides, glycosylamines)",
    ),
    (
        "S_glycoside",
        "[CX4;R]([OX2;R][#6])[SX2;!R][#6]",
        (0,),
        "S-glycosidic C (thioglycosides, glucosinolates)",
    ),
    (
        "glycosyl_phosphate",
        "[CX4;R]([OX2;R][#6])[OX2;!R][PX4]",
        (0,),
        "anomeric glycosyl phosphate C (sugar-1-phosphates, NDP-sugars)",
    ),
    ("aldehyde", "[CX3;$([CH1][#6]),$([CH2])]=[OX1]", (0,), "aldehyde C"),
    ("ketone", "[#6][CX3](=[OX1])[#6]", (1,), "ketone C"),
    (
        "arom_carbonyl",
        "[cX3](=[OX1])",
        (0,),
        "aromatic ring carbonyl C (nucleobases, pyrones, coumarins, flavins)",
    ),
    (
        "carboxylic_acid",
        f"{_ACYL_C}(=[OX1])[OX2H1,OX1-]",
        (0,),
        "carboxylic acid / carboxylate",
    ),
    (
        "ester",
        f"{_ACYL_C}(=[OX1])!@[OX2][#6;!$([#6]=[OX1])]",
        (0,),
        "acyclic carboxylic ester (excludes anhydrides)",
    ),
    (
        "lactone",
        f"{_ACYL_C}(=[OX1])@[OX2;R][#6;!$([#6]=[OX1])]",
        (0,),
        "cyclic ester (excludes cyclic anhydrides/carbonates/carbamates)",
    ),
    (
        "anhydride",
        "[CX3](=[OX1])[OX2][CX3]=[OX1]",
        (2,),
        "carboxylic anhydride (bridging O)",
    ),
    (
        "carbonate",
        "[CX3;!$(C[#6]);!$(C[#7])](=[OX1])([OX2][#6])[OX2,OX1-]",
        (0,),
        "carbonate (mono/di)ester",
    ),
    (
        "hydroperoxide",
        "[OX2H1][OX2][#6;!$([#6]=[OX1])]",
        (0,),
        "C-O-OH (excludes peroxyacids)",
    ),
    (
        "peroxyacid",
        f"{_ACYL_C}(=[OX1])[OX2][OX2H1]",
        (0,),
        "peroxycarboxylic acid C(=O)OOH",
    ),
    ("peroxide", "[#6][OX2][OX2][#6]", (1, 2), "C-O-O-C"),
    # ---- carbonyl-nitrogen / -sulfur / -phosphorus ----------------------
    (
        "amide",
        f"{_ACYL_C}(=[OX1])!@[NX3;!$(N([CX3]=[OX1])[CX3]=[OX1]);!$(N[OX2H1])]",
        (0,),
        "acyclic carboxamide incl. peptide (excludes imide/urea/carbamate/hydroxamic acid)",
    ),
    (
        "lactam",
        f"{_ACYL_C}(=[OX1])@[NX3;R;!$(N([CX3]=[OX1])[CX3]=[OX1]);!$(N[OX2H1])]",
        (0,),
        "cyclic amide",
    ),
    (
        "hydroxamic_acid",
        f"{_ACYL_C}(=[OX1])[NX3][OX2H1]",
        (0,),
        "hydroxamic acid C(=O)-N-OH",
    ),
    ("imide", "[CX3](=[OX1])[NX3][CX3]=[OX1]", (2,), "imide N"),
    ("urea", "[NX3][CX3](=[OX1])[NX3]", (1,), "urea C"),
    ("carbamate", "[NX3][CX3](=[OX1])[OX2][#6]", (1,), "carbamate ester C"),
    (
        "carbamic_acid",
        "[NX3][CX3](=[OX1])[OX2H1,OX1-]",
        (1,),
        "carbamic acid (e.g. carboxy-lysine, carboxybiotin)",
    ),
    ("thioester", f"{_ACYL_C}(=[OX1])[SX2][#6]", (0,), "thioester C"),
    (
        "acyl_phosphate",
        "[CX3](=[OX1])[OX2][PX4]",
        (2,),
        "acyl phosphate / acyl adenylate (C(=O)-O-P)",
    ),
    # ---- nitrogen (on neutralised molecules) ----------------------------
    ("amine_primary", f"[NX3;H2;{_AMINE_N}][CX4]", (0,), "aliphatic R-NH2"),
    (
        "amine_secondary",
        f"[NX3;H1;!a;{_AMINE_N};!$(Na)]([CX4])[CX4]",
        (0,),
        "aliphatic R2NH",
    ),
    (
        "amine_tertiary",
        f"[NX3;H0;!a;{_AMINE_N};!$(Na)]([CX4])([CX4])[CX4]",
        (0,),
        "aliphatic R3N",
    ),
    ("ammonium_quaternary", "[NX4+;H0]", (0,), "permanent R4N+"),
    ("aryl_amine", f"[NX3;!a;{_AMINE_N}]c", (0,), "aromatic C-NH2/NHR/NR2"),
    ("enamine", f"[NX3;!a;{_AMINE_N};!$(Na)][CX3]=[CX3]", (0,), "enamine C=C-NR2"),
    (
        "imine",
        "[CX3;!$(C(~[#7])~[#7]);!$(C[OX2,SX2])]=[NX2;!a;!$(N~[#7,#8])]",
        (1,),
        "C=N imine / Schiff base (excludes amidine/oxime/hydrazone/diazo)",
    ),
    (
        "iminium",
        "[CX3;!$(C(~[#7])~[#7])]=[NX3+;!a;!$(N~[OX1-])]",
        (1,),
        "C=N+R2 iminium that cannot be neutralised (tertiary)",
    ),
    ("amidine", f"{_ACYL_C}(=[NX2;!$(N[#7,#8])])[NX3]", (0,), "amidine C"),
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]", (1,), "guanidine C"),
    ("nitrile", "[NX1]#[CX2]", (1,), "nitrile C"),
    ("oxime", "[CX3]=[NX2][OX2H1]", (1,), "oxime N"),
    ("hydrazone", "[CX3]=[NX2][NX3]", (1,), "hydrazone C=N-N"),
    ("hydroxylamine", f"[NX3;!$(N=*);!$(N[#6]=[O,S,N])][OX2H1]", (0,), "N-OH"),
    ("nitro", "[$([NX3+](=[OX1])[OX1-]),$([NX3](=[OX1])=[OX1])][#6]", (0,), "nitro N"),
    ("nitroso", "[#6][NX2]=[OX1]", (1,), "C-N=O"),
    ("azo", "[#6][NX2]=[NX2][#6]", (1, 2), "azo N=N"),
    ("hydrazine", "[NX3][NX3]", (0, 1), "N-N single bond"),
    ("N_oxide", "[#7+;!$([#7]=[OX1])][OX1-]", (0,), "N-oxide (nitro excluded)"),
    # ---- sulfur ---------------------------------------------------------
    ("thiol", "[SX2H1][#6]", (0,), "R-SH"),
    (
        "thioether",
        f"[SX2;!a]([#6;{_NOT_HETERO_CARBONYL}])[#6;{_NOT_HETERO_CARBONYL}]",
        (0,),
        "C-S-C (excludes thioester S)",
    ),
    ("disulfide", "[SX2;!H1][SX2;!H1]", (0, 1), "R-S-S-R (excludes persulfide)"),
    ("persulfide", "[SX2H1][SX2][#6]", (0, 1), "R-S-SH persulfide"),
    ("thiosulfinate", "[SX2][SX3](=[OX1])[#6]", (0, 1), "R-S-S(=O)-R"),
    (
        "sulfonium",
        "[SX3+;!$([SX3+][OX1-])][#6]",
        (0,),
        "R3S+ (excludes dipolar sulfoxide)",
    ),
    (
        "sulfoxide",
        "[$([SX3](=[OX1])([#6])[#6]),$([SX3+]([OX1-])([#6])[#6])]",
        (0,),
        "R2S=O (hypervalent or dipolar)",
    ),
    ("sulfone", "[SX4](=[OX1])(=[OX1])([#6])[#6]", (0,), "R2SO2"),
    ("sulfenic_acid", "[SX2]([#6])[OX2H1,OX1-]", (0,), "R-S-OH"),
    ("sulfinic_acid", "[SX3](=[OX1])([#6])[OX2H1,OX1-]", (0,), "R-S(=O)-OH"),
    ("sulfonic_acid", "[SX4](=[OX1])(=[OX1])([#6])[OX2H1,OX1-]", (0,), "C-SO3H"),
    ("sulfonate_ester", "[SX4](=[OX1])(=[OX1])([#6])[OX2][#6]", (0,), "C-SO2-O-C"),
    ("sulfonamide", "[SX4](=[OX1])(=[OX1])([#6])[NX3]", (0,), "C-SO2-NR2"),
    (
        "sulfate_ester",
        "[#6][OX2][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]",
        (2,),
        "O-sulfate monoester (sulfotransferase product)",
    ),
    ("sulfamate", "[NX3][SX4](=[OX1])(=[OX1])[OX2H1,OX1-]", (1,), "N-sulfate"),
    ("thiourea", "[NX3][CX3](=[SX1])[NX3]", (1,), "thiourea C"),
    ("isothiocyanate", "[NX2]=[CX2]=[SX1]", (1,), "isothiocyanate N=C=S"),
    (
        "thiocarbonyl",
        "[#6;!$([#6]([NX3])[NX3]);!$([CX2]=[NX2])]=[SX1]",
        (1,),
        "C=S (excludes thiourea/isothiocyanate)",
    ),
    # ---- phosphorus, bond level -----------------------------------------
    (
        "C-O-P_ester",
        "[CX4,c][OX2][PX4]",
        (1,),
        "phosphate ester link from sp3/aryl C (each C-O-P counts)",
    ),
    ("enol-O-P", "[CX3]=[CX3][OX2][PX4]", (2,), "enol phosphate link (PEP)"),
    ("P-O-P_anhydride", "[PX4][OX2][PX4]", (1,), "phosphoanhydride bridge"),
    (
        "P-O-S_anhydride",
        "[PX4][OX2][SX4]",
        (1,),
        "phospho-sulfate anhydride (APS/PAPS)",
    ),
    ("N-P", "[#7][PX4]", (0, 1), "phosphoramidate N-P"),
    ("C-P", "[#6][PX4]", (0, 1), "phosphonate C-P"),
    # ---- heteroaromatics, halogen, metalloids, carbon skeleton ----------
    (
        "heteroarom_N",
        "[n]",
        (0,),
        "aromatic ring N (pyridine, pyrrole, purine, pyrimidine)",
    ),
    ("heteroarom_O", "[o]", (0,), "aromatic ring O (furan, oxazole)"),
    ("heteroarom_S", "[s]", (0,), "aromatic ring S (thiophene, thiazole)"),
    ("organohalide", "[#6][F,Cl,Br,I]", (1,), "C-halogen"),
    ("organoselenium", "[#6][Se]", (1,), "C-Se (selenocysteine, selenomethionine)"),
    ("organoarsenic", "[#6][As]", (1,), "C-As organoarsenic"),
    ("alkene", "[CX3]=[CX3]", (0, 1), "non-aromatic C=C (enol C=C included)"),
    ("alkyne", "[CX2]#[CX2]", (0, 1), "C#C"),
    # ---- non-native / synthetic biocatalysis groups ---------------------
    (
        "azide",
        "[$([NX2]=[NX2+]=[NX1-]),$([NX2-]=[NX2+]=[NX1]),$([NX2]#[NX2+]-[NX1-])]",
        (0,),
        "organic azide R-N3 (nitrene-transfer / click chemistry)",
    ),
    (
        "diazo",
        "[CX3;!$(C=O)]=[NX2+]=[NX1-]",
        (0, 1, 2),
        "diazo C=N+=N- (carbene-transfer / cyclopropanation)",
    ),
    ("isocyanide", "[NX2+]#[CX1-]", (0, 1), "isocyanide R-N+#C-"),
    (
        "boronic_acid",
        "[BX3]([OX2H1,OX1-])[OX2H1,OX1-]",
        (0,),
        "boronic acid / boronate B(OH)2",
    ),
    ("boronate_ester", "[BX3]([OX2][#6])[OX2][#6]", (0,), "boronate ester B(OR)2"),
    ("phosphorothioate", "[PX4]=[SX1]", (0, 1), "phosphorothioate P=S"),
    ("sulfinamide", "[SX3](=[OX1])([#6])[NX3]", (0,), "sulfinamide R-S(=O)-NR2"),
]
SKELETON = [("ring", "SSSR ring count"), ("arom_ring", "aromatic ring count")]

_COMPILED = []
for _n, _s, _a, _d in PANEL:
    _p = Chem.MolFromSmarts(_s)
    if _p is None:
        raise ValueError(f"SMARTS failed to compile: {_n}: {_s}")
    if max(_a) >= _p.GetNumAtoms():
        raise ValueError(f"anchor index out of range for {_n}")
    _COMPILED.append((_n, _p, _a))

PANEL_NAMES = [n for n, *_ in PANEL] + [n for n, _ in SKELETON]

# --------------------------------------------------------------------------
# 2. Small inorganic species -> tokens (matched on neutral SMILES + InChIKey-14)
# --------------------------------------------------------------------------
_INORGANIC_SMILES = {
    "H2O": "O",
    "O2": "O=O",
    "H2O2": "OO",
    "CO2": "O=C=O",
    "HCO3": "O=C(O)O",
    "CO": "[C-]#[O+]",
    "NH3": "N",
    "H2S": "S",
    "H2": "[HH]",
    "Pi": "O=P(O)(O)O",
    "PPi": "O=P(O)(O)OP(=O)(O)O",
    "PPPi": "O=P(O)(O)OP(=O)(O)OP(=O)(O)O",
    "sulfate": "O=S(=O)(O)O",
    "sulfite": "O=S(O)O",
    "thiosulfate": "O=S(O)(O)=S",
    "SO2": "O=S=O",
    "S0": "[S]",
    "nitrite": "O=NO",
    "nitrate": "O=[N+]([O-])O",
    "NO": "[N]=O",
    "N2O": "N#[N+][O-]",
    "N2": "N#N",
    "HCN": "C#N",
    "cyanate": "N=C=O",
    "thiocyanate": "N=C=S",
    "hydroxylamine_free": "NO",
    "hydrazine_free": "NN",
    "selenide": "[SeH2]",
    "selenite": "O=[Se](O)O",
    "selenate": "O=[Se](=O)(O)O",
    "Cl": "Cl",
    "Br": "Br",
    "F": "F",
    "I": "I",
    "superoxide": "[O]O",
    "OH_radical": "[OH]",
    "arsenite": "O[As](O)O",
    "arsenate": "O=[As](O)(O)O",
    "phosphoramidate": "NP(=O)(O)O",
    "phosphite": "O=[PH](O)O",
}
_METAL_ATOMIC_NUMS = frozenset(
    {
        3,
        4,
        11,
        12,
        13,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        37,
        38,
        42,
        47,
        48,
        50,
        55,
        56,
        74,
        78,
        79,
        80,
        82,
    }
)


def _assign_empty_signature_residual(
    res: RxnResult,
    delta: dict[str, int],
    identical: bool,
    L2: list[dict[str, Any]],
    R2: list[dict[str, Any]],
) -> None:
    """Assign the existing empty-signature subtype in its original precedence order."""
    if not delta:
        if identical:
            res.residual = "identical_sides"  # transport / duplicate / no-op
        elif not L2 and not R2 or _multiset(L2, "iso") == _multiset(R2, "iso"):
            res.residual = "cofactor_only"
        elif _multiset(L2, "noniso") == _multiset(R2, "noniso"):
            res.residual = "stereo_only"  # epimerase / racemase / anomer
        elif len(L2) == 1 and len(R2) == 1:
            hl2 = _heavy_element_counts(L2)
            hr2 = _heavy_element_counts(R2)
            if hl2 == hr2:
                res.residual = "isomerisation"  # mutase / skeletal rearrangement
            else:
                res.residual = _subtype_cofactor_transfer(L2[0], R2[0])
        else:
            res.residual = _subtype_group_transfer(L2, R2)


def _canon_neutral(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(_UNCHARGER.uncharge(m), isomericSmiles=False)


def _inorg_key14(smi):
    m = Chem.MolFromSmiles(smi)
    try:
        k = Chem.MolToInchiKey(_UNCHARGER.uncharge(m))
    except Exception:
        return ""
    return k[:14] if k else ""


_UNCHARGER = rdMolStandardize.Uncharger(canonicalOrder=True)
INORGANIC = {_canon_neutral(s): name for name, s in _INORGANIC_SMILES.items()}
INORGANIC_KEYS = {
    k: name for name, s in _INORGANIC_SMILES.items() if (k := _inorg_key14(s))
}

# --------------------------------------------------------------------------
# 3. Cofactors: (cpd id -> (role, family, level)); pairing rules below
# --------------------------------------------------------------------------
# role "P": phosphoryl/nucleotidyl donor.  family = nucleotide, level = # phosphates.
# role "R": redox carrier.  level 1 = oxidised, 0 = reduced.
# role "M"/"S": methyl / sulfuryl donor; level 1 = donor, 0 = spent.
# role "C1": THF one-carbon carriers; level > 0 = loaded donor, 0 = THF.
_NUC = {  # family: (NTP, NDP, NMP)
    "A": ("cpd00002", "cpd00008", "cpd00018"),
    "G": ("cpd00038", "cpd00031", "cpd00126"),
    "C": ("cpd00052", "cpd00096", "cpd00046"),
    "U": ("cpd00062", "cpd00014", "cpd00091"),
    "I": ("cpd00068", "cpd00090", "cpd00114"),
    "dA": ("cpd00115", "cpd00177", "cpd00294"),
    "dG": ("cpd00241", "cpd00295", "cpd00296"),
    "dC": ("cpd00356", "cpd00533", "cpd00206"),
    "dT": ("cpd00357", "cpd00297", "cpd00298"),
}
COFACTOR_IDS = {}
for _fam, _ids in _NUC.items():
    for _lvl, _cid in zip((3, 2, 1), _ids):
        COFACTOR_IDS[_cid] = ("P", _fam, _lvl)
COFACTOR_IDS.update(
    {
        "cpd00003": ("R", "NAD", 1),
        "cpd00004": ("R", "NAD", 0),
        "cpd00006": ("R", "NADP", 1),
        "cpd00005": ("R", "NADP", 0),
        "cpd00015": ("R", "FAD", 1),
        "cpd00982": ("R", "FAD", 0),
        "cpd00050": ("R", "FMN", 1),
        "cpd01270": ("R", "FMN", 0),
        "cpd00335": ("R", "ASC", 1),
        "cpd00059": ("R", "ASC", 0),
        "cpd00649": ("R", "F420", 1),
        "cpd00792": ("R", "F420", 0),
        "cpd00097": ("R", "PQQ", 1),
        "cpd00986": ("R", "PQQ", 0),
        "cpd00231": ("R", "BH4", 1),
        "cpd01895": ("R", "BH4", 1),
        "cpd00233": ("R", "BH4", 0),
        "cpd00213": ("R", "LIPO", 1),
        "cpd00449": ("R", "LIPO", 0),
        "cpd00017": ("M", "SAM", 1),
        "cpd00019": ("M", "SAM", 0),
        "cpd00044": ("S", "PAPS", 1),
        "cpd00045": ("S", "PAPS", 0),
        "cpd00087": ("C1", "THF", 0),
        "cpd00345": ("C1", "THF", 1),  # 5-Methyl-THF
        "cpd00125": ("C1", "THF", 2),  # 5,10-Methylene-THF
        "cpd00201": ("C1", "THF", 3),  # 10-Formyl-THF
        "cpd02197": ("C1", "THF", 4),  # 5-Formyl-THF
        "cpd00347": ("C1", "THF", 5),  # 5,10-Methenyl-THF
        "cpd00009": ("X", "Pi", 0),
        "cpd00012": ("X", "PPi", 0),
    }
)
# FAD has no structure in the ModelSEED DB; oxidised isoalloxazine written here
# (stereo is irrelevant: matching uses the InChIKey connectivity block only).
_EXTRA_SMILES = {
    "cpd00015": "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)"
    "OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c(N)ncnc54)[C@H](O)[C@@H]3O)c2cc1C",
}
_QUINONE_RE = re.compile(
    r"^(2-)?(demethyl)?(ubi|mena|plasto|rhodo)quin(one|ol)", re.IGNORECASE
)

TAG_NAMES = {
    "NAD": "NAD(P)H",
    "NADP": "NAD(P)H",
    "FAD": "FADH2",
    "FMN": "FMNH2",
    "ASC": "ascorbate",
    "F420": "F420H2",
    "PQQ": "PQQH2",
    "BH4": "BH4",
    "LIPO": "dihydrolipoamide",
    "Q": "quinol",
    "SAM": "SAM>SAH",
    "PAPS": "PAPS>PAP",
}
_THF_LEVEL_TAGS = {
    1: "5mTHF>THF",
    2: "510meTHF>THF",
    3: "10fTHF>THF",
    4: "5fTHF>THF",
    5: "510methenylTHF>THF",
}


def default_compound_db():
    from enzyme_discovery.corpus.modelseed_builder import default_modelseed_dir

    return str(default_modelseed_dir())


def inchikey14(mol):
    try:
        k = Chem.MolToInchiKey(mol)
    except Exception:
        return ""
    return k[:14] if k else ""


def identity_keys(mol):
    """(standardised key, raw key).  The raw InChIKey connectivity block is NOT
    fully protonation-invariant for ModelSEED's zwitterionic forms (DB GTP
    '[NH2+]=c...[n-]' gets a different formula layer than keto-guanine GTP), so
    the primary key is taken on the uncharged, tautomer-canonical molecule."""
    raw = inchikey14(mol)
    try:
        std = inchikey14(_tautomer_canon(_UNCHARGER.uncharge(mol)))
    except Exception:
        std = ""
    return std or raw, raw


def load_cofactor_table(db_dir=None):
    """InChIKey-block-1 -> (role, family, level, cpd_id, name).

    When ``db_dir`` is omitted, loads the self-contained bundled cofactor table
    (``cofactors_default.json``) if present, falling back to scanning
    ModelSEED ``compound_*.tsv`` files.
    """
    bundled = Path(__file__).resolve().parent / "cofactors_default.json"
    if db_dir is None and bundled.is_file():
        import json

        raw = json.loads(bundled.read_text())
        return {k: tuple(v) for k, v in raw.items()}

    resolved_dir = db_dir or default_compound_db()
    files = sorted(glob.glob(os.path.join(resolved_dir, "compound_*.tsv")))
    if not files:
        if bundled.is_file() and db_dir is None:
            import json

            raw = json.loads(bundled.read_text())
            return {k: tuple(v) for k, v in raw.items()}
        raise FileNotFoundError(f"no compound_*.tsv in {resolved_dir}")
    table, seen = {}, set()
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                cid, name = r.get("id"), r.get("name") or ""
                smi = r.get("smiles") or _EXTRA_SMILES.get(cid, "")
                if cid in COFACTOR_IDS:
                    entry = COFACTOR_IDS[cid]
                elif _QUINONE_RE.match(name) and "*" not in smi:
                    ox = _QUINONE_RE.match(name).group(4).lower() == "one"
                    entry = ("R", "Q", 1 if ox else 0)
                else:
                    continue
                if not smi or cid in seen:
                    continue
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                for k in set(identity_keys(m)):
                    if k:
                        table[k] = entry + (cid, name)
                        seen.add(cid)
    missing = sorted(set(COFACTOR_IDS) - seen)
    if missing:
        raise RuntimeError(f"cofactor structures not found in DB: {missing}")
    return table


# --------------------------------------------------------------------------
# 4. Per-species featurisation (run once per unique SMILES, in parallel)
# --------------------------------------------------------------------------
_TAUT = None


def _tautomer_canon(mol):
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
        _TAUT.SetMaxTautomers(200)
        _TAUT.SetMaxTransforms(200)
    try:
        return _TAUT.Canonicalize(mol)
    except Exception:
        return mol


def _wildcards_to_methyl(mol):
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomicNum() == 0:
            a.SetAtomicNum(6)
            a.SetIsotope(0)
            a.SetFormalCharge(0)
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return m


# HO-C=N, or -O(-)-C=N left behind by the Uncharger as counter-ion to a permanent
# cation (DB NAD+: 'N=C([O-])c1ccc[n+]...'); both are perceived as the amide.
_IMIDIC = Chem.MolFromSmarts("[OX2H1,OX1-][CX3;!a]=[NX2;!a]")


def fix_imidic_acids(mol):
    """Rewrite every non-aromatic imidic acid HO-C=N (or iminolate -O(-)-C=N)
    into the amide O=C-NH.  Group perception only: for the iminolate this adds
    one proton, which is irrelevant here (molecules are already uncharged)."""
    if not mol.HasSubstructMatch(_IMIDIC):
        return mol
    rw = Chem.RWMol(mol)
    for _ in range(50):
        match = rw.GetSubstructMatch(_IMIDIC)
        if not match:
            break
        o, c, n = match
        rw.GetBondBetweenAtoms(o, c).SetBondType(Chem.BondType.DOUBLE)
        rw.GetBondBetweenAtoms(c, n).SetBondType(Chem.BondType.SINGLE)
        ao, an = rw.GetAtomWithIdx(o), rw.GetAtomWithIdx(n)
        n_h = an.GetTotalNumHs()
        ao.SetFormalCharge(0)
        ao.SetNumExplicitHs(0)
        ao.SetNoImplicit(True)
        an.SetNumExplicitHs(n_h + 1)
        an.SetNoImplicit(True)
        Chem.SanitizeMol(rw)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return m


def heavy_formula(mol):
    """Element counts of non-hydrogen atoms ('*' for R-group atoms)."""
    c = collections.Counter()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1:
            c[a.GetSymbol()] += 1
    return dict(c)


def count_groups(mol):
    """Panel counts on an (already standardised) molecule."""
    c = {}
    for name, pat, anchor in _COMPILED:
        hits = {
            frozenset(m[i] for i in anchor)
            for m in mol.GetSubstructMatches(pat, uniquify=False, maxMatches=100000)
        }
        if hits:
            c[name] = len(hits)
    ri = mol.GetRingInfo()
    nring = ri.NumRings()
    if nring:
        c["ring"] = nring
        narom = sum(
            1
            for ring in ri.AtomRings()
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
        )
        if narom:
            c["arom_ring"] = narom
    return c


def heavy_degree_profile(mol):
    """Counts of (element_symbol, heavy_neighbor_count) for non-H atoms."""
    c = collections.Counter()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 1:
            hdeg = sum(1 for nb in a.GetNeighbors() if nb.GetAtomicNum() != 1)
            c[(a.GetSymbol(), hdeg)] += 1
    return dict(c)


def featurize_species(smi, tautomer=False, wildcard="exclude"):
    """-> dict(ok, key14, iso, noniso, counts, heavy, deg, wildcard, fp_smiles) for one SMILES."""
    out = {
        "smiles": smi,
        "fp_smiles": smi,
        "ok": False,
        "key14": "",
        "iso": smi,
        "noniso": smi,
        "counts": {},
        "heavy": {},
        "deg": {},
        "wildcard": "*" in smi,
    }
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return out
    try:
        out["iso"] = Chem.MolToSmiles(m)
        out["noniso"] = Chem.MolToSmiles(m, isomericSmiles=False)
        out["heavy"] = heavy_formula(m)
        if out["wildcard"]:
            if wildcard not in ("methyl", "balanced_methyl"):
                out["ok"] = True  # identity only; counts unused (rxn excluded)
                return out
            m = _wildcards_to_methyl(m)
            out["fp_smiles"] = Chem.MolToSmiles(m)
        else:
            out["key14"], out["key14_raw"] = identity_keys(m)
        # Bare proton/hydride ([H+], [H-]): 0 heavy atoms, 1 H atom with 0 attached Hs -> ignore
        if (
            not out["heavy"]
            and m.GetNumAtoms() == 1
            and m.GetAtomWithIdx(0).GetAtomicNum() == 1
            and m.GetAtomWithIdx(0).GetTotalNumHs() == 0
        ):
            out["counts"] = {}
            out["ok"] = True
            return out
        neu = fix_imidic_acids(_UNCHARGER.uncharge(m))
        out["deg"] = heavy_degree_profile(neu)
        can = Chem.MolToSmiles(neu, isomericSmiles=False)
        if can in INORGANIC:
            out["counts"] = {"sp:" + INORGANIC[can]: 1}
        elif not any(a.GetAtomicNum() == 6 for a in neu.GetAtoms()):
            ik = inchikey14(neu)
            if ik and ik in INORGANIC_KEYS:
                out["counts"] = {"sp:" + INORGANIC_KEYS[ik]: 1}
            elif (
                neu.GetNumAtoms() == 1
                and neu.GetAtomWithIdx(0).GetAtomicNum() in _METAL_ATOMIC_NUMS
            ):
                out["counts"] = {"sp:metal_ion": 1}
            else:
                out["counts"] = {"sp:inorganic_other": 1}
        else:
            if tautomer:
                neu = _tautomer_canon(neu)
            out["counts"] = count_groups(neu)
        out["ok"] = True
    except Exception:
        out["ok"] = False
    return out


# --------------------------------------------------------------------------
# 5. Reaction assembly
# --------------------------------------------------------------------------
@dataclass
class RxnResult:
    status: str  # ok | wildcard | unbalanced | parse_fail | no_arrow | empty_side
    delta: dict = field(
        default_factory=dict
    )  # token -> net count (R - L), DB direction
    cofactor: dict = field(
        default_factory=dict
    )  # generic tag -> signed count, DB direction
    exact_cofactor: dict = field(
        default_factory=dict
    )  # exact tag (e.g. ATP>AMP+PPi, NADH) -> signed count
    energy_coupling: str = ""  # Stage-1 thermodynamic/energy coupling class
    residual: str = ""  # sub-type when the FG signature is empty
    has_wildcard: bool = (
        False  # True when classified via balanced_methyl / methyl wildcard approx
    )
    stripped_smiles: str = ""  # cofactor-stripped reaction SMILES (DB direction)


def split_rxn(rxn_smiles):
    if ">>" not in rxn_smiles:
        return None
    lhs, rhs = rxn_smiles.split(">>", 1)
    return ([s for s in lhs.split(".") if s], [s for s in rhs.split(".") if s])


def _cof_of(rec, table):
    for k in (rec.get("key14"), rec.get("key14_raw")):
        if k and k in table:
            return table[k]
    return None


_PHOSPHO_RULES = (  # (donor level, spent level, co-released species, tag); longest first
    (3, 2, "Pi", "NTP>NDP+Pi"),
    (3, 1, "PPi", "NTP>NMP+PPi"),
    (2, 1, "Pi", "NDP>NMP+Pi"),
    (3, 2, None, "NTP>NDP"),
    (2, 1, None, "NDP>NMP"),
)


def _try_pair(a_side, b_side, a_pred, b_pred, extra, table):
    """Find indices (i in a_side, j[, k] in b_side) for the first donor i that
    has a partner j (b_pred(donor_cof, cof)) and, if `extra`, a co-released
    species k.  Tries EVERY donor candidate, not just the first."""
    for i, ra in enumerate(a_side):
        ca = _cof_of(ra, table)
        if not (ca and a_pred(ca)):
            continue
        for j, rb in enumerate(b_side):
            cb = _cof_of(rb, table)
            if not (cb and b_pred(ca, cb)):
                continue
            if extra is None:
                return i, [j]
            for k, rk in enumerate(b_side):
                ck = _cof_of(rk, table)
                if k != j and ck and ck[1] == extra:
                    return i, [j, k]
    return None


_EXACT_REDOX_TAGS = {
    "NAD": "NADH",
    "NADP": "NADPH",
    "FAD": "FADH2",
    "FMN": "FMNH2",
    "ASC": "ascorbate",
    "F420": "F420H2",
    "PQQ": "PQQH2",
    "BH4": "BH4",
    "LIPO": "dihydrolipoamide",
    "Q": "quinol",
    "SAM": "SAM>SAH",
    "PAPS": "PAPS>PAP",
}


def _exact_tag(role, fam, generic_tag):
    if role == "P":
        return (
            generic_tag.replace("NTP", f"{fam}TP")
            .replace("NDP", f"{fam}DP")
            .replace("NMP", f"{fam}MP")
        )
    if generic_tag:
        return generic_tag
    return _EXACT_REDOX_TAGS.get(fam, TAG_NAMES.get(fam, fam))


def remove_cofactor_pairs_detailed(L, R, table):
    """Remove conjugate cofactor pairs and return (L_kept, R_kept, generic_tags, exact_tags)."""
    L, R = list(L), list(R)
    tags = collections.Counter()
    exact_tags = collections.Counter()
    rules = [
        (
            lambda c, h=hi: c[0] == "P" and c[2] == h,
            lambda ca, cb, l=lo: cb[0] == "P" and cb[1] == ca[1] and cb[2] == l,
            extra,
            tag,
        )
        for hi, lo, extra, tag in _PHOSPHO_RULES
    ]
    for role in ("R", "M", "S"):
        rules.append(
            (
                lambda c, r=role: c[0] == r and c[2] == 1,
                lambda ca, cb, r=role: cb[0] == r and cb[1] == ca[1] and cb[2] == 0,
                None,
                None,
            )
        )
    for lvl, thf_tag in _THF_LEVEL_TAGS.items():
        rules.append(
            (
                lambda c, l=lvl: c[0] == "C1" and c[2] == l,
                lambda ca, cb: cb[0] == "C1" and cb[1] == ca[1] and cb[2] == 0,
                None,
                thf_tag,
            )
        )
    progress = True
    while progress:
        progress = False
        for a_pred, b_pred, extra, tag in rules:
            for a_side, b_side, sign in ((L, R, +1), (R, L, -1)):
                hit = _try_pair(a_side, b_side, a_pred, b_pred, extra, table)
                if hit is None:
                    continue
                i, js = hit
                cof_a = _cof_of(a_side[i], table)
                role, fam = cof_a[0], cof_a[1]
                a_side.pop(i)
                for j in sorted(js, reverse=True):
                    b_side.pop(j)
                g_tag = tag or TAG_NAMES[fam]
                e_tag = _exact_tag(role, fam, tag)
                tags[g_tag] += sign
                exact_tags[e_tag] += sign
                progress = True
                break
            if progress:
                break  # restart from the longest rule
    return L, R, tags, exact_tags


def remove_cofactor_pairs(L, R, table):
    """Remove conjugate cofactor pairs (only when the partner is on the OTHER
    side, so e.g. Pi consumed by a phosphorylase is kept as chemistry).
    Returns (L_kept, R_kept, tags: Counter tag -> signed count, + = forward:
    donor/oxidised form consumed on the left)."""
    L2, R2, tags, _ = remove_cofactor_pairs_detailed(L, R, table)
    return L2, R2, tags


_REDOX_GENERIC = frozenset(
    {
        "NAD(P)H",
        "FADH2",
        "FMNH2",
        "quinol",
        "ascorbate",
        "F420H2",
        "PQQH2",
        "BH4",
        "dihydrolipoamide",
    }
)


def classify_energy_coupling(delta, cofactor, exact_cofactor):
    """Assign a Stage-1 thermodynamic / energy-coupling class."""
    if "ATP>AMP+PPi" in exact_cofactor:
        return "atp_amp_ppi"
    if "ATP>ADP+Pi" in exact_cofactor:
        return "atp_adp_pi"
    if any(k in exact_cofactor for k in ("ATP>ADP", "ADP>AMP", "ADP>AMP+Pi")):
        return "atp_phospho"
    if any(k.startswith(("NTP>", "NDP>")) for k in cofactor):
        return "ntp_other"
    if delta.get("thioester", 0) * delta.get("thiol", 0) < 0:
        return "thioester"
    if any(k in _REDOX_GENERIC for k in cofactor):
        return "redox"
    if cofactor:
        return "group_donor"
    if "sp:H2O" in delta:
        return "hydrolysis_uncoupled"
    return "uncoupled"


def _multiset(recs, key):
    return sorted(r[key] for r in recs)


def _subtype_cofactor_transfer(rec_l, rec_r):
    """Deterministically detect which atom type (N/O/S/P/C) was modified
    in a 1-to-1 cofactor-mediated transfer (e.g. SAM C-/N-methylation)."""
    dl, dr = rec_l.get("deg", {}), rec_r.get("deg", {})
    hl, hr = rec_l.get("heavy", {}), rec_r.get("heavy", {})
    if dl and dr:
        for el in ("N", "O", "S", "P"):
            if hl.get(el, 0) == hr.get(el, 0):
                deg_sum_l = sum(d * cnt for (s, d), cnt in dl.items() if s == el)
                deg_sum_r = sum(d * cnt for (s, d), cnt in dr.items() if s == el)
                if deg_sum_l != deg_sum_r:
                    return f"cofactor_group_transfer:{el}_mod"
        if hl.get("C", 0) != hr.get("C", 0):
            return "cofactor_group_transfer:C_mod"
    return "cofactor_group_transfer"


def _subtype_group_transfer(L2, R2):
    """Deterministically identify the swapped/transferred FG motif in a
    zero-net-delta multi-molecule transfer (e.g. transaminase, CoA-transferase)."""
    n = len(L2)
    if n != len(R2) or n < 2 or n > 4:
        return "group_transfer"

    def _fg(rec):
        return {
            k: v for k, v in rec["counts"].items() if k not in ("ring", "arom_ring")
        }

    l_fgs = [_fg(r) for r in L2]
    r_fgs = [_fg(r) for r in R2]

    l_heavy = [r.get("heavy", {}) for r in L2]
    r_heavy = [r.get("heavy", {}) for r in R2]

    def _l1(a, b):
        return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))

    best_perm = None
    best_cost = None
    for perm in itertools.permutations(range(n)):
        # Match molecules by heavy-atom formula distance first (preserves carbon
        # scaffolds like Ala(C3)->Pyr(C3) vs aKG(C5)->Glu(C5)), then FG L1.
        h_cost = sum(_l1(l_heavy[i], r_heavy[perm[i]]) for i in range(n))
        f_cost = sum(_l1(l_fgs[i], r_fgs[perm[i]]) for i in range(n))
        cost = (h_cost, f_cost)
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_perm = perm

    if not best_perm or best_cost[1] == 0:
        return "group_transfer"

    motifs = set()
    for i, j in enumerate(best_perm):
        a, b = l_fgs[i], r_fgs[j]
        diff = {
            k: b.get(k, 0) - a.get(k, 0)
            for k in set(a) | set(b)
            if b.get(k, 0) != a.get(k, 0)
        }
        if diff:
            fsig, _ = fold(signature(diff))
            motifs.add(fsig)

    if len(motifs) == 1:
        m = next(iter(motifs))
        pos = sorted(k for k, s in m if s > 0)
        neg = sorted(k for k, s in m if s < 0)
        if pos and neg and len(pos) + len(neg) <= 3:
            left = "+".join(neg)
            right = "+".join(pos)
            if left > right:
                left, right = right, left
            return f"group_transfer:{left}<->{right}"
        if (pos or neg) and len(pos) + len(neg) <= 2:
            return f"group_transfer:{'+'.join(pos or neg)}"
    return "group_transfer"


def _heavy_element_counts(species: list[dict[str, Any]]) -> collections.Counter:
    """Sum heavy-element counts without changing species order or stoichiometry."""
    counts = collections.Counter()
    for record in species:
        counts.update(record["heavy"])
    return counts


def _species_reaction_smiles(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> str:
    """Join the exact fingerprint-SMILES fallback used by cofactor stripping."""
    return (
        ".".join(record.get("fp_smiles", record["smiles"]) for record in left)
        + ">>"
        + ".".join(record.get("fp_smiles", record["smiles"]) for record in right)
    )


def assemble(rxn_smiles, feats, cof_table, wildcard="exclude"):
    """Build the RxnResult for one reaction from per-species records `feats`."""
    sp = split_rxn(rxn_smiles)
    if sp is None:
        return RxnResult("no_arrow")
    lhs, rhs = sp
    if not lhs or not rhs:
        return RxnResult("empty_side")
    L = [feats[s] for s in lhs]
    R = [feats[s] for s in rhs]
    if not all(r["ok"] for r in L + R):
        return RxnResult("parse_fail")
    has_wc = any(r["wildcard"] for r in L + R)
    if wildcard == "exclude" and has_wc:
        return RxnResult("wildcard")
    hl = _heavy_element_counts(L)
    hr = _heavy_element_counts(R)
    if hl != hr:
        return RxnResult("unbalanced")
    identical = _multiset(L, "iso") == _multiset(R, "iso")
    L2, R2, tags, exact_tags = remove_cofactor_pairs_detailed(L, R, cof_table)
    stripped_smi = _species_reaction_smiles(L2, R2)
    tot = collections.Counter()
    for r in R2:
        tot.update(r["counts"])
    for r in L2:
        tot.subtract(r["counts"])
    delta = {k: v for k, v in tot.items() if v != 0}
    cof = {k: v for k, v in tags.items() if v != 0}
    exact_cof = {k: v for k, v in exact_tags.items() if v != 0}
    coupling = classify_energy_coupling(delta, cof, exact_cof)
    res = RxnResult(
        "ok",
        delta=delta,
        cofactor=cof,
        exact_cofactor=exact_cof,
        energy_coupling=coupling,
        has_wildcard=has_wc,
        stripped_smiles=stripped_smi,
    )
    _assign_empty_signature_residual(
        res=res, delta=delta, identical=identical, L2=L2, R2=R2
    )

    return res


def strip_cofactors_smiles(rxn_smiles, cof_table, feats=None, wildcard="exclude"):
    """Return cofactor-stripped reaction SMILES (or '' if unparseable/excluded)."""
    sp = split_rxn(rxn_smiles)
    if sp is None:
        return ""
    lhs, rhs = sp
    if feats is None:
        feats = {s: featurize_species(s, wildcard=wildcard) for s in set(lhs + rhs)}
    res = assemble(rxn_smiles, feats, cof_table, wildcard=wildcard)
    return res.stripped_smiles if res.status == "ok" else ""


# --------------------------------------------------------------------------
# 6. Signatures
# --------------------------------------------------------------------------
def signature(delta, cofactor=None, keep_stoichiometry=False):
    """Signed-token tuple (sorted). Cofactor tokens are prefixed 'cof:'."""
    if keep_stoichiometry:
        sig = [(k, int(v)) for k, v in delta.items() if v]
        if cofactor:
            sig += [("cof:" + k, int(v)) for k, v in cofactor.items() if v]
    else:
        sig = [(k, 1 if v > 0 else -1) for k, v in delta.items() if v]
        if cofactor:
            sig += [("cof:" + k, 1 if v > 0 else -1) for k, v in cofactor.items() if v]
    return tuple(sorted(sig))


def fold(sig):
    """Direction-fold: a reaction and its reverse get the same class.
    Returns (folded_signature, flipped?)."""
    neg = tuple(sorted((n, -s) for n, s in sig))
    return (neg, True) if neg < sig else (sig, False)


def label(sig):
    if not sig:
        return "(no FG change)"
    parts = []
    for n, s in sig:
        if abs(s) == 1:
            parts.append(f"{'+' if s > 0 else '-'}{n}")
        else:
            parts.append(f"{s:+d}{n}")
    return ", ".join(parts)
