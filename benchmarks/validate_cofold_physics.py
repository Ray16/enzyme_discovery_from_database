#!/usr/bin/env python
"""Apply generic physical validation to all saved benchmark diffusion samples.

Reads only trusted local Boltz-generated pickle graphs. Missing scientific contracts
remain unverified; matching the generated YAML is only a parser-consistency check.
No GPU work, no automatic assignment of catalytic residues, no EC-specific atom rules.
"""
import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import pandas as pd
import yaml
from rdkit import Chem, rdBase

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('physical_validation',ROOT/'src/enzyme_discovery/structure/physical_validation.py')
physical=importlib.util.module_from_spec(spec);spec.loader.exec_module(physical)
from audit_ec_modeling import CASES


def check_sample(task):
    case,job,ypath,cif,pkl,contract_path,reaction=task
    try:
        doc=yaml.safe_load(Path(ypath).read_text())
        stored=pickle.loads(Path(pkl).read_bytes()) if pkl else {}
        atoms=physical.read_pose_atoms(Path(cif))
        graphs={}
        ligands={}
        for entry in doc['sequences']:
            if 'ligand' not in entry:continue
            lig=entry['ligand'];ch=lig['id'];names={a['resname'] for a in atoms if a['chain']==ch}
            if lig.get('ccd'):
                path=Path.home()/'.boltz/mols'/f'{lig["ccd"]}.pkl'
                if path.exists():graphs[ch]=pickle.loads(path.read_bytes())
            elif len(names)==1 and next(iter(names)) in stored:
                graphs[ch]=stored[next(iter(names))]
            expected=lig.get('smiles')
            if not expected and ch in graphs:expected=Chem.MolToSmiles(graphs[ch])
            ligands[ch]={'expected_smiles':expected,'ccd':lig.get('ccd'),
                         'identity_evidence':None,'charge':None,'state_evidence':None}
        if contract_path:
            contract=json.loads(Path(contract_path).read_text())
        else:
            contract={'proteins':{e['protein']['id']:{'sequence':e['protein']['sequence'],
                      'evidence':None} for e in doc['sequences'] if 'protein' in e},
                      'ligands':ligands,'reaction_smiles':reaction,'roles':{},'distances':{}}
        report=physical.validate_complex(doc,Path(cif),contract,graphs)
        report.update(case=case,job=job,cif=str(Path(cif).relative_to(ROOT)),
                      contract_source=contract_path or 'No reviewed contract; YAML consistency only')
        return report
    except Exception as exc:
        return dict(case=case,job=job,cif=str(cif),status='fail',eligible_for_reranking=False,
                    issues=[{'code':'validation_execution_error','severity':'error','detail':str(exc)}])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--contracts',type=Path,help='Reviewed <job>.json contracts; missing files stay unverified')
    args=parser.parse_args()
    if args.workers<1 or args.workers>4:parser.error('Use 1–4 workers on the shared node')
    tasks=[]
    configurations=CASES+[('ec6_demo','demo_adipic_cadaverine_3d_nac',None,'yamls','preds_h100_exact',['ATP','MG','MG'])]
    for case,folder,panel,ydir,predglob,_ in configurations:
        base=ROOT/'benchmarks/outputs'/folder
        labels=pd.read_csv(base/panel,sep='\t') if panel else None
        reactions={} if labels is None else {r.query_id+'_'+r.accession:r.reaction_smiles for r in labels.itertuples()}
        pkls={p.stem:p for pred in base.glob(predglob) for p in pred.rglob('*.pkl') if p.parent.name=='mols'}
        cifs={}
        for pred in base.glob(predglob):
            for p in pred.rglob('*_model_*.cif'):
                job=p.stem.split('_model_')[0]
                # Exact duplicated copies should never double-count a diffusion sample.
                key=p.name
                if key in cifs:raise RuntimeError(f'Ambiguous duplicated sample {key}')
                cifs[key]=p
        for cif in cifs.values():
            job=cif.stem.split('_model_')[0];ypath=base/ydir/(job+'.yaml')
            if not ypath.exists():raise RuntimeError(f'No source input for {cif}')
            contract=args.contracts/(job+'.json') if args.contracts else None
            tasks.append((case,job,str(ypath),str(cif),str(pkls[job]) if job in pkls else None,
                          str(contract) if contract and contract.exists() else None,reactions.get(job)))
    dest=ROOT/'benchmarks/report_data'
    counts={};issuecounts={};rows=[]
    with (dest/'physical_validation.jsonl').open('w') as out, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,report in enumerate(pool.map(check_sample,tasks,chunksize=5),1):
            out.write(json.dumps(report)+'\n')
            case=report['case'];counts.setdefault(case,Counter())[report['status']]+=1
            unique_codes={item['code'] for item in report['issues']}
            for code in unique_codes:issuecounts.setdefault(case,Counter())[code]+=1
            rows.append(dict(case=case,job=report['job'],cif=report['cif'],status=report['status'],
                             eligible_for_reranking=report['eligible_for_reranking'],issue_codes=';'.join(sorted(unique_codes))))
            if i%100==0:print(f'Checked {i}/{len(tasks)} samples',flush=True)
    pd.DataFrame(rows).to_csv(dest/'physical_validation_samples.tsv',sep='\t',index=False)
    summary={'rdkit_version':rdBase.rdkitVersion, 'validator_sha256':hashlib.sha256((ROOT/'src/enzyme_discovery/structure/physical_validation.py').read_bytes()).hexdigest(),
             'samples':len(tasks),'status_counts':counts,'issue_counts':issuecounts,
             'scope':'All saved diffusion samples; absent reviewed contracts remain unverified',
             'thresholds':'Covalent bond screen: 0.65–1.35 summed covalent radii; gross nonmetal clash: <0.65 summed vdW radii. Screening heuristics, not energy minimization.',
             'gpu_work':False}
    (dest/'physical_validation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
