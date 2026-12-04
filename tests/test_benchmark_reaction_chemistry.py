"""Regression checks for broken thiol reaction inputs without loading GPU models."""
import importlib.util
from pathlib import Path

import pytest
from rdkit import Chem

spec = importlib.util.spec_from_file_location('reaction_chemistry',
    Path(__file__).resolve().parents[1] / 'benchmarks/reaction_chemistry.py')
chemistry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chemistry)


def test_thiol_glycosylation_transfers_glucose_and_conserves_carbon():
    reaction = chemistry.glycosylation_reaction('Sc1ccc(Cl)cc1')
    left, right = reaction.split('>>')
    def carbons(smi):
        return sum(a.GetAtomicNum() == 6 for a in Chem.MolFromSmiles(smi).GetAtoms())
    assert carbons(left) == carbons(right) == 21
    product = Chem.MolFromSmiles(right.split('.')[0])
    sulfur = next(a for a in product.GetAtoms() if a.GetSymbol() == 'S')
    assert sulfur.GetDegree() == 2
    assert sulfur.GetTotalNumHs() == 0


def test_no_glycosyl_acceptor_cannot_be_silently_unchanged():
    with pytest.raises(ValueError):
        chemistry.glycosylation_reaction('CC')
