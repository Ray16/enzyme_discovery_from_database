"""Glycosyl-transfer reaction hypotheses; experimental regioselectivity still needs validation."""
from rdkit import Chem
from rdkit.Chem import AllChem

_UDP_GLC = "O=c1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O[C@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)[C@@H](O)[C@H]2O)c(=O)[nH]1"
_UDP = "O=c1ccn([C@@H]2O[C@H](COP(=O)(O)OP(=O)(O)O)[C@@H](O)[C@H]2O)c(=O)[nH]1"
_GLC_RXN = AllChem.ReactionFromSmarts("[O,N,S;H1,H2:1]>>[*:1][C@@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O")


def glycosylation_reaction(sub_smi: str) -> str:
    mol = Chem.MolFromSmiles(sub_smi)
    if mol is None:
        raise ValueError(f"Invalid glycosyl acceptor: {sub_smi}")
    prods = _GLC_RXN.RunReactants((mol,))
    if prods:
        p = prods[0][0]
        try:
            Chem.SanitizeMol(p)
            return f"{Chem.MolToSmiles(mol)}.{_UDP_GLC}>>{Chem.MolToSmiles(p)}.{_UDP}"
        except Exception:
            pass
    raise ValueError(f"Cannot construct a glycosyl transfer product for {sub_smi}")
