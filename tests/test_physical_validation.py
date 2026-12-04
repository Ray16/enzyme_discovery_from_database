"""Behavioral tests for generic molecular-graph and pose validation."""
import copy
import hashlib

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from enzyme_discovery.structure.physical_validation import (
    reaction_checks, validate_complex, rank_validated_candidates,
)

RXN='[CH3:1][C:2](=[O:3])[O:4][CH3:5].[OH2:6]>>[CH3:1][C:2](=[O:3])[OH:6].[OH:4][CH3:5]'


def write_pose(path, rows):
    fields=['auth_asym_id','auth_seq_id','label_comp_id','label_atom_id','type_symbol',
            'Cartn_x','Cartn_y','Cartn_z','pdbx_PDB_model_num','label_alt_id']
    path.write_text('data_test\nloop_\n'+'\n'.join('_atom_site.'+x for x in fields)+'\n'+
        '\n'.join(' '.join(map(str,(*row,1,'.'))) for row in rows)+'\n')
    return path


@pytest.fixture
def system(tmp_path):
    mol=Chem.AddHs(Chem.MolFromSmiles('CC(=O)OC'))
    assert AllChem.EmbedMolecule(mol,randomSeed=42)==0
    mol=Chem.RemoveHs(mol)
    coords=mol.GetConformer().GetPositions()+np.array([10.,0.,0.])
    rows=[('A',1,'SER','CA','C',-1.,0.,0.),('A',1,'SER','OG','O',0.,0.,0.)]
    for atom,xyz in zip(mol.GetAtoms(),coords):
        name=atom.GetSymbol()+str(atom.GetIdx()+1);atom.SetProp('name',name)
        rows.append(('B',1,'LIG',name,atom.GetSymbol(),*xyz))
    msa=tmp_path/'query.csv';msa.write_text('key,sequence\n-1,S\n')
    doc={'sequences':[{'protein':{'id':'A','sequence':'S','msa':str(msa)}},
                      {'ligand':{'id':'B','smiles':'CC(=O)OC'}}]}
    contract={'proteins':{'A':{'sequence':'S','evidence':'synthetic fixture'}},
      'ligands':{'B':{'expected_smiles':'CC(=O)OC','charge':0,
        'state_evidence':'synthetic neutral ester','identity_evidence':'synthetic fixture',
        'mapped_smiles':RXN.split('>>')[0].split('.')[0]}},
      'reaction_smiles':RXN,
      'roles':{'nucleophile':{'chain':'A','residue':1,'resname':'SER','atom_name':'OG',
                 'element':'O','evidence':'synthetic annotation',
                 'sequence_sha256':hashlib.sha256(b'S').hexdigest()},
               'electrophile':{'chain':'B','smarts':'[C](=[O])[O][C]','query_atom':0,
                  'evidence':'mapped ester hydrolysis','reaction_map':2}},
      'distances':{'attack':['nucleophile','electrophile']}}
    pose=write_pose(tmp_path/'sample.cif',rows)
    return doc,contract,{'B':mol},pose,rows


def codes(report):return {i['code'] for i in report['issues']}


def test_graph_and_evidence_resolve_exact_atoms(system):
    doc,contract,graphs,pose,_=system
    r=validate_complex(doc,pose,contract,graphs)
    assert r['status']=='pass',r
    assert r['resolved_atoms']['electrophile']['name']=='C2'
    assert r['accepted_distances']['attack']>5


def test_ambiguous_chemistry_is_not_resolved_by_nearest_distance(system):
    doc,c,g,p,_=system
    c['roles']['electrophile'].update(smarts='[C]',reaction_map=None)
    r=validate_complex(doc,p,c,g)
    assert not r['eligible_for_reranking']
    assert 'reactive_atom_not_unique' in codes(r)
    assert r['accepted_distances']=={}


def test_wrong_catalytic_residue_never_falls_back(system):
    doc,c,g,p,_=system;c['roles']['nucleophile']['residue']=99
    r=validate_complex(doc,p,c,g)
    assert 'catalytic_atom_identity_mismatch' in codes(r)
    assert 'attack' not in r['accepted_distances']


def test_annotation_requires_matching_sequence(system):
    doc,c,g,p,_=system;c['roles']['nucleophile']['sequence_sha256']='wrong'
    assert 'catalytic_annotation_sequence_mismatch' in codes(validate_complex(doc,p,c,g))


def test_charge_and_unreviewed_state_are_not_silently_accepted(system):
    doc,c,g,p,_=system;c['ligands']['B']['charge']=-2
    del c['ligands']['B']['state_evidence']
    r=validate_complex(doc,p,c,g)
    assert {'ligand_charge_mismatch','ligand_state_unreviewed'}<=codes(r)


def test_graph_identity_not_just_atom_count(system):
    doc,c,g,p,_=system;c['ligands']['B']['expected_smiles']='CCC(=O)O'
    assert 'ligand_identity_mismatch' in codes(validate_complex(doc,p,c,g))


def test_clash_and_distorted_bond_block_acceptance(system):
    doc,c,g,p,rows=system
    rows[2]=('B',1,'LIG','C1','C',0.,0.,0.)
    write_pose(p,rows)
    r=validate_complex(doc,p,c,g)
    assert {'severe_cross_chain_clash','implausible_covalent_bond'}<=codes(r)
    assert r['accepted_distances']=={}


def test_missing_graph_cannot_guess_atom_order(system):
    doc,c,g,p,_=system
    r=validate_complex(doc,p,c,{})
    assert 'ligand_graph_missing' in codes(r)
    assert not r['eligible_for_reranking']


def test_mismatched_msa_is_rejected(system):
    doc,c,g,p,_=system
    from pathlib import Path
    Path(doc['sequences'][0]['protein']['msa']).write_text('key,sequence\n-1,A\n')
    assert 'msa_sequence_mismatch' in codes(validate_complex(doc,p,c,g))


def test_reaction_conservation_and_mapped_center():
    valid=reaction_checks(RXN)
    assert valid['heavy_elements_balanced']
    assert {2,4,6}<=set(valid['reactive_maps'])
    assert not reaction_checks('CC>>C')['heavy_elements_balanced']


def test_nonreactive_atom_map_is_rejected(system):
    doc,c,g,p,_=system;c['roles']['electrophile']['reaction_map']=1
    assert 'atom_not_mapped_reaction_center' in codes(validate_complex(doc,p,c,g))


def test_unknown_metal_site_is_unverified(system):
    doc,c,g,p,rows=system
    mg=Chem.MolFromSmiles('[Mg+2]');mg.GetAtomWithIdx(0).SetProp('name','MG')
    g['C']=mg;doc['sequences'].append({'ligand':{'id':'C','ccd':'MG'}})
    c['ligands']['C']={'expected_smiles':'[Mg+2]','ccd':'MG','charge':2,
        'state_evidence':'synthetic divalent Mg','identity_evidence':'synthetic'}
    rows.append(('C',1,'MG','MG','MG',30.,0.,0.));write_pose(p,rows)
    r=validate_complex(doc,p,c,g)
    assert 'metal_coordination_contract_missing' in codes(r)
    c['metals']={'C:1:MG':{'evidence':'synthetic oxygen coordination contract',
        'donor_elements':['O'],'min_distance':1.8,'max_distance':2.6,
        'min_donors':2,'max_donors':6,'required_donor_chains':['A','B']}}
    r=validate_complex(doc,p,c,g)
    assert {'metal_anchor_missing','metal_coordination_invalid'}<=codes(r)


def test_ranking_does_not_admit_unvalidated_high_score():
    records=[{'accession':'invalid','score':1.,'validation':{'eligible_for_reranking':False}},
             {'accession':'unknown','score':.9},
             {'accession':'valid','score':.2,'validation':{'eligible_for_reranking':True}}]
    assert [r['accession'] for r in rank_validated_candidates(records,'score')]==['valid']


def test_ensemble_uses_only_validated_geometry_and_checks_budget(system,tmp_path):
    from enzyme_discovery.structure.physical_validation import score_validated_ensemble
    doc,c,g,p,rows=system
    p2=write_pose(tmp_path/'sample2.cif',rows)
    good=score_validated_ensemble(doc,[p,p2],c,g,sample_scores=[.5,.7],
                                 expected_samples=2,min_valid_samples=2)
    assert good['validation']['eligible_for_reranking']
    assert good['mean_validated_score']==pytest.approx(.6)
    incomplete=score_validated_ensemble(doc,[p],c,g,sample_scores=[.5],
                                       expected_samples=2,min_valid_samples=1)
    assert not incomplete['validation']['eligible_for_reranking']
    assert incomplete['median_validated_distances']=={}
    c['roles']['nucleophile']['residue']=999
    bad=score_validated_ensemble(doc,[p,p2],c,g,sample_scores=[.5,.7],
                                expected_samples=2,min_valid_samples=1)
    assert bad['n_valid_samples']==0
    assert bad['mean_validated_score'] is None
    with pytest.raises(ValueError,match='Repeated'):
        score_validated_ensemble(doc,[p,p],c,g,sample_scores=[.5,.7],
                                 expected_samples=2,min_valid_samples=1)


def test_reference_graph_atom_order_does_not_change_atom_assignment(system):
    doc,c,g,p,_=system
    g['B']=Chem.RenumberAtoms(g['B'],list(reversed(range(g['B'].GetNumAtoms()))))
    report=validate_complex(doc,p,c,g)
    assert report['status']=='pass',report
    assert report['resolved_atoms']['electrophile']['name']=='C2'


def test_mirrored_chiral_pose_is_rejected(system):
    doc,c,g,p,rows=system
    mol=Chem.AddHs(Chem.MolFromSmiles('C[C@H](O)C(=O)O'))
    assert AllChem.EmbedMolecule(mol,randomSeed=4)==0
    mol=Chem.RemoveHs(mol)
    coord=mol.GetConformer().GetPositions();coord[:,0]*=-1;coord+=np.array([10.,0.,0.])
    rows=rows[:2]
    for atom,xyz in zip(mol.GetAtoms(),coord):
        atom.SetProp('name',atom.GetSymbol()+str(atom.GetIdx()+1))
        rows.append(('B',1,'LIG',atom.GetProp('name'),atom.GetSymbol(),*xyz))
    write_pose(p,rows);g['B']=mol;doc['sequences'][1]['ligand']['smiles']='C[C@H](O)C(=O)O'
    c['ligands']['B']['expected_smiles']='C[C@H](O)C(=O)O'
    report=validate_complex(doc,p,c,g)
    assert 'pose_stereochemistry_mismatch' in codes(report)
    assert not report['eligible_for_reranking']


def test_declared_partial_metal_shell_is_checked_without_universal_six_donor_rule(system):
    doc,c,g,p,rows=system
    mg=Chem.MolFromSmiles('[Mg+2]');mg.GetAtomWithIdx(0).SetProp('name','MG')
    g['C']=mg;doc['sequences'].append({'ligand':{'id':'C','ccd':'MG'}})
    c['ligands']['C']={'expected_smiles':'[Mg+2]','ccd':'MG','charge':2,
        'state_evidence':'synthetic','identity_evidence':'synthetic'}
    oxygen=next(r for r in rows if r[3]=='O3')
    rows.append(('C',1,'MG','MG','MG',oxygen[5],oxygen[6],oxygen[7]+2.1));write_pose(p,rows)
    c['metals']={'C:1:MG':{'evidence':'synthetic explicitly partial donor shell',
        'donor_elements':['O'],'min_distance':1.8,'max_distance':2.6,
        'min_donors':1,'max_donors':6,'required_donor_chains':['B']}}
    report=validate_complex(doc,p,c,g)
    assert report['status']=='pass',report
    assert report['measurements']['metal_donors']['C:1:MG']
