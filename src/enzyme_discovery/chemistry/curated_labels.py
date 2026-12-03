"""Curated human-readable labels for the top ModelSEED transformation types.

Keyed by canonical signature so labels stay accurate even when class rank IDs
shift across census versions. Falls back to the canonical functional-group
signature string for types outside the curated set.
"""
from __future__ import annotations

CURATED_LABELS_BY_SIG: dict[str, str] = {
    "-alcohol, +ketone": "Secondary alcohol oxidation to ketone",
    "-C-O-P_ester, +O_glycoside, -alcohol, -glycosyl_phosphate": "O-Glycosylation of aliphatic alcohol",
    "-C-O-P_ester, +O_glycoside, -alcohol": "O-Glycosylation of aliphatic alcohol",
    "-alcohol, +ester, -thioester, +thiol": "Acyl-CoA / thioester O-acyltransferase (esterification)",
    "(no FG change: group_transfer)": "Group transfer (no net FG change, e.g. transaminase)",
    "-alcohol, +aldehyde": "Primary alcohol oxidation to aldehyde",
    "+alkene": "Alkene formation / C-C desaturation (or reduction)",
    "(no FG change: isomerisation)": "Isomerisation / mutase (no net FG change)",
    "(no FG change: cofactor_group_transfer)": "Cofactor-mediated group transfer (e.g. SAM C-/N-methylation)",
    "(no FG change: stereo_only)": "Stereoisomerisation (epimerase / racemase)",
    "(no FG change: cofactor_only)": "Cofactor-only exchange (e.g. NDP kinase)",
    "-amide, +amine_primary, +carboxylic_acid, -sp:H2O": "Amide hydrolysis (amidohydrolase / peptidase)",
    "+C-O-P_ester, -alcohol": "Alcohol phosphorylation (kinase)",
    "+alcohol, +carboxylic_acid, -ester, -sp:H2O": "Carboxylic ester hydrolysis (esterase / lipase)",
    "+alcohol, +sp:H2O, -sp:O2": "Aliphatic hydroxylation (monooxygenase)",
    "-O_glycoside, +alcohol, +hemiacetal, -sp:H2O": "O-Glycoside hydrolysis to alcohol + hemiacetal (glycosidase)",
    "-alcohol, +alkene, +sp:H2O": "Alcohol dehydration to alkene (hydro-lyase)",
    "-aldehyde, +carboxylic_acid, -sp:H2O": "Aldehyde oxidation to carboxylic acid (aldehyde dehydrogenase)",
    "-C-O-P_ester, +O_glycoside, -glycosyl_phosphate, -phenol": "O-Glycosylation of phenol",
    "-C-O-P_ester, +O_glycoside, -phenol": "O-Glycosylation of phenol",
    "+ether, -phenol": "Phenol O-methylation / etherification (O-methyltransferase)",
    "-C-O-P_ester, +alcohol, -sp:H2O, +sp:Pi": "Phosphate ester hydrolysis (phosphatase)",
    "-carboxylic_acid, +sp:CO2": "Decarboxylation (carboxy-lyase)",
    "+amide, -amine_primary, -thioester, +thiol": "Acyl-CoA / thioester N-acyltransferase (amide formation)",
    "+phenol, +sp:H2O, -sp:O2": "Aromatic hydroxylation to phenol (monooxygenase)",
    "-carboxylic_acid, +thioester, -thiol": "Acyl-CoA / thioester ligation (acid-thiol ligase)",
    "+amide, -amine_primary, -carboxylic_acid": "ATP-dependent amide ligation (acid-amine ligase)",
    "-C-O-P_ester, -P-O-P_anhydride, -alkene, +ring, +sp:PPi": "Terpene cyclisation / diphosphate lyase",
    "+carboxylic_acid, -sp:H2O, -thioester, +thiol": "Thioester hydrolysis (acyl-CoA hydrolase)",
    "+alcohol, +carboxylic_acid, -lactone, -ring, -sp:H2O": "Lactone ring-opening hydrolysis (lactonase)",
    "+alcohol, -epoxide, -ring, -sp:H2O": "Epoxide ring-opening hydrolysis (epoxide hydrolase)",
    "-alkene, +epoxide, +ring, +sp:H2O, -sp:O2": "Alkene epoxidation (monooxygenase)",
}


def get_human_label(transformation_id: str, signature: str) -> str:
    """Return curated human-readable label if available, else the signature."""
    return CURATED_LABELS_BY_SIG.get(signature, signature)
