#!/usr/bin/env python
"""Read-only audit of saved EC benchmark inputs and prediction artifacts. No GPU work."""
from pathlib import Path
import csv
import hashlib
import json
import re
import shlex
from collections import Counter

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'benchmarks/outputs'
CASES = [
 ('ec1_halogenase','boltz2_ec1_halogenase','pilot_panel.tsv','yamls','preds_exact', ['FAD']),
 ('ec2_glycosyltransferase','boltz2_ec2_glycosyltransferase','pilot_panel.tsv','yamls','preds_exact', ['UPG']),
 ('ec3a_phosphatase','boltz2_pilot_huang2015','pilot_pairs.tsv','yamls_ph75','preds_ph75_5s_gpu*', ['MG']),
 ('ec3b_esterase','boltz2_pilot_esterase_mm2018','pilot_panel.tsv','yamls','preds_h100_exact', []),
 ('ec4_terpene_synthase','boltz2_ec4_terpene_synthase_v2','pilot_panel.tsv','yamls','preds_*', ['MG','MG','MG']),
]


def read_atoms(path):
    cols = []
    chains = {}
    for line in path.read_text().splitlines():
        if line.startswith('_atom_site.'):
            cols.append(line.strip().split('.')[1])
        elif line.startswith(('ATOM ', 'HETATM ')):
            row = dict(zip(cols, shlex.split(line)))
            chains.setdefault(row['auth_asym_id'], []).append(row)
    return chains


def carbon_count(smi):
    mol = Chem.MolFromSmiles(smi)
    return sum(a.GetAtomicNum() == 6 for a in mol.GetAtoms()) if mol else None


def main():
    rows, query_rows = [], []
    for case, folder, panel, ydir, predglob, cofactors in CASES:
        base = OUT / folder
        labels = pd.read_csv(base / panel, sep='\t')
        scores = pd.read_csv(ROOT / f'benchmarks/report_data/{case}_scores.tsv', sep='\t')
        merged = labels.merge(scores, on=['query_id','accession'], suffixes=('_panel','_score'), validate='one_to_one')
        by_job = {}
        for pred in base.glob(predglob):
            for cif in pred.rglob('*_model_*.cif'):
                by_job.setdefault(cif.name.split('_model_')[0], []).append(cif)
        for row in merged.to_dict('records'):
            job = row['query_id'] + '_' + row['accession']
            ypath = base / ydir / (job + '.yaml')
            doc = yaml.safe_load(ypath.read_text())
            prot = doc['sequences'][0]['protein']
            ligands = [x['ligand'] for x in doc['sequences'] if 'ligand' in x]
            sub = Chem.MolFromSmiles(ligands[0]['smiles'])
            msa = Path(prot['msa'])
            with msa.open() as handle:
                msa_query = next(csv.DictReader(handle))['sequence']
            paths = by_job.get(job, [])
            samples = [int(p.stem.rsplit('_',1)[1]) for p in paths]
            confs = [p.with_name('confidence_' + p.stem + '.json') for p in paths]
            paes = [p.with_name('pae_' + p.stem + '.npz') for p in paths]
            conf = [json.loads(p.read_text()) for p in confs if p.exists()]
            pair = [c['pair_chains_iptm']['0']['1'] for c in conf]
            rec = dict(case=case, query_id=row['query_id'], accession=row['accession'],
                yaml_sha256=hashlib.sha256(ypath.read_bytes()).hexdigest(),
                sequence_sha256=hashlib.sha256(prot['sequence'].encode()).hexdigest(),
                seq_length=len(prot['sequence']), msa_query_matches=msa_query==prot['sequence'],
                ligand_charge=Chem.GetFormalCharge(sub),
                cofactors_match=sorted(x.get('ccd','') for x in ligands[1:])==sorted(cofactors),
                model_count=len(paths), unique_sample_ids=len(set(samples)),
                five_samples_complete=sorted(samples)==list(range(5)),
                confidence_files=sum(p.exists() for p in confs), pae_files=sum(p.exists() for p in paes),
                labels_match=row['activity_state_panel']==row['activity_state_score'],
                horizyn_matches=abs(row['horizyn_score_panel']-row['horizyn_score_score'])<1e-7,
                pair_mean_matches=bool(pair) and abs(np.mean(pair)-row['mean_pair_iptm'])<0.00011,
                ddxxd_matches=len(re.findall('DD..[DE]',prot['sequence'])),
                had_motif_matches=len(re.findall('D.D.[TV]',prot['sequence'])))
            if paths:
                cif = next((p for p in paths if p.stem.endswith('_0')),paths[0])
                chains = read_atoms(cif)
                pcoords=np.array([[float(a[k]) for k in ['Cartn_x','Cartn_y','Cartn_z']] for a in chains['A']])
                ca_count=sum(a['label_atom_id']=='CA' for a in chains['A'])
                heavy_count=sum(a['type_symbol']!='H' for ch,atoms in chains.items() if ch!='A' for a in atoms)
                pae=cif.with_name('pae_'+cif.stem+'.npz')
                rec['pae_tokens_match_ca_plus_ligand_atoms']=None
                if pae.exists():
                    rec['pae_tokens_match_ca_plus_ligand_atoms']=np.load(pae)['pae'].shape==(ca_count+heavy_count,)*2
                mg=[a for atoms in chains.values() for a in atoms if a['type_symbol']=='MG']
                rec['mg_count']=len(mg)
                rec['mg_nearest_protein_max']=max((float(np.linalg.norm(pcoords-np.array([float(a[k]) for k in ['Cartn_x','Cartn_y','Cartn_z']]),axis=1).min()) for a in mg),default=None)
            rows.append(rec)
        for q,g in labels.groupby('query_id'):
            reaction=g.reaction_smiles.iloc[0]
            left,right=reaction.split('>>')
            query_rows.append(dict(case=case,query_id=q,reaction_smiles=reaction,
                reactant_carbon=carbon_count(left),product_carbon=carbon_count(right),
                unchanged_acceptor=(case=='ec2_glycosyltransferase' and Chem.MolToSmiles(Chem.MolFromSmiles(left.split('.')[0])) in [Chem.MolToSmiles(Chem.MolFromSmiles(x)) for x in right.split('.')]),
                actives=int(g.activity_state.eq('active').sum()),inactives=int(g.activity_state.eq('inactive').sum())))
    dest=ROOT/'benchmarks/report_data'
    d=pd.DataFrame(rows);d.to_csv(dest/'modeling_audit.tsv',sep='\t',index=False)
    pd.DataFrame(query_rows).to_csv(dest/'reaction_audit.tsv',sep='\t',index=False)
    for case,g in d.groupby('case'):
        print(case,len(g),'models',g.model_count.sum())
        for col in ['msa_query_matches','cofactors_match','five_samples_complete','labels_match','horizyn_matches','pair_mean_matches','pae_tokens_match_ca_plus_ligand_atoms']:
            print(' ',col,g[col].value_counts(dropna=False).to_dict())
        print(' charges',g.ligand_charge.value_counts().to_dict(),'Mg distance max',g.mg_nearest_protein_max.max())
    print(pd.DataFrame(query_rows).drop(columns='reaction_smiles').to_string(index=False))


if __name__=='__main__': main()
