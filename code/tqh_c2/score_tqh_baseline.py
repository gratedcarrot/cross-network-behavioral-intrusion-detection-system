#!/usr/bin/env python3
"""Run the OLD frozen IoT-23-only, stateless LightGBM baseline on prepared TQH-C2.
Uses the original iot23_single_source_baseline.features, model artifact and cutoff.
Does not train, calibrate, alter features or use labels in inference.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

EXPECTED_SHA256='4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def load_zeek(path,pd):
 with Path(path).open(encoding='utf-8') as f:
  fields=next((line.strip().split('\t')[1:] for line in f if line.startswith('#fields\t')),None)
 if not fields or 'label' not in fields or 'uid' not in fields or 'detailed_label' not in fields:
  raise ValueError('Not a prepared, labeled Zeek flow log: '+str(path))
 return pd.read_csv(path,sep='\t',comment='#',names=fields,dtype=str,keep_default_na=False)

def accum(c,y,p):
 if y not in (0,1):return
 c[('TP' if p else 'FN') if y else ('FP' if p else 'TN')]+=1

def summary(c):
 d={k:int(c.get(k,0)) for k in ['TP','FN','FP','TN']}
 p,n=d['TP']+d['FN'],d['FP']+d['TN']
 d['recall']=d['TP']/p if p else None
 d['fpr']=d['FP']/n if n else None
 d['balanced_accuracy']=(d['recall']+1-d['fpr'])/2 if p and n else None
 d['precision']=d['TP']/(d['TP']+d['FP']) if d['TP']+d['FP'] else None
 return d

def run(args):
 import joblib
 import numpy as np
 import pandas as pd
 data=Path(args.data).expanduser().resolve()
 model=Path(args.model).expanduser().resolve()
 code=Path(args.baseline_code).expanduser().resolve()
 out=Path(args.out).expanduser().resolve()
 if not (code/'iot23_single_source_baseline.py').exists():
  raise FileNotFoundError(f'Missing original baseline features module in {code}')
 if sha(model)!=EXPECTED_SHA256:
  raise ValueError('Refusing non-frozen baseline artifact: model SHA-256 mismatch!')
 sys.path.insert(0,str(code))
 features=importlib.import_module('iot23_single_source_baseline').features
 B=joblib.load(model)
 if not isinstance(B,dict) or 'estimator' not in B or 'feature_columns' not in B:
  raise ValueError('Unrecognized baseline bundle')
 if float(B['threshold'])!=0.5:
  raise ValueError('Baseline threshold unexpectedly differs from original frozen 0.5')
 out.mkdir(parents=True,exist_ok=True)
 count_all=Counter(); profiles=defaultdict(Counter); protocol=defaultdict(Counter)
 family=defaultdict(Counter); cell_reports={}
 for path in sorted(data.glob('*/*/conn.log.labeled')):
  cell=path.parent.relative_to(data).as_posix()
  profile=cell[0]
  df=load_zeek(path,pd)
  X=features(df)
  if list(X.columns)!=list(B['feature_columns']):
   raise ValueError(f'Wrong feature schema at {cell}; stop before mis-scoring')
  proba=B['estimator'].predict_proba(X,num_threads=1)[:,1]
  pred=np.asarray(proba>0.5,dtype=bool)
  if len(pred)!=len(df):raise ValueError('Prediction count mismatch')
  truths=[]
  with (path.parent/'ground_truth.csv').open(encoding='utf-8',newline='') as f:
   truths=list(csv.DictReader(f))
  if len(truths)!=len(pred) or list(df['uid'])!=[x['uid'] for x in truths]:
   raise ValueError(f'Ground truth UID/order mismatch {cell}')
  cellcounts=Counter()
  predictions_path=out/'predictions'/cell/'baseline.csv'
  predictions_path.parent.mkdir(parents=True,exist_ok=True)
  with predictions_path.open('w',encoding='utf-8',newline='') as f:
   w=csv.writer(f);w.writerow(['uid','raw_label','binary_label','baseline_pred','proto'])
   for rec,p in zip(truths,pred):
    y=int(rec['binary_label']); pp=bool(p)
    accum(cellcounts,y,pp);accum(count_all,y,pp)
    accum(profiles[profile],y,pp)
    accum(protocol[(profile,rec['proto'])],y,pp)
    accum(family[(profile,rec['raw_label'])],y,pp)
    w.writerow([rec['uid'],rec['raw_label'],y,int(pp),rec['proto']])
  cell_reports[cell]={'metrics':summary(cellcounts),'rows':len(df)}
  print(cell, 'recall',summary(cellcounts)['recall'],'fpr',summary(cellcounts)['fpr'],flush=True)
 if len(cell_reports)!=48:
  raise ValueError(f'Expected 48 cell models, got {len(cell_reports)}')
 result={
  'model':'frozen IoT-23-only conventional stateless LightGBM',
  'baseline_sha256':EXPECTED_SHA256,
  'threshold':0.5,'input_preparation_audit_sha256':sha(data/'PREPARATION_AUDIT.json'),
  'trained_on_target':False,'recalibrated_on_target':False,
  'overall':summary(count_all),
  'by_profile':{k:summary(v) for k,v in sorted(profiles.items())},
  'by_protocol':{f'{k[0]}/{k[1]}':summary(v) for k,v in sorted(protocol.items())},
  'by_family':{f'{k[0]}/{k[1]}':summary(v) for k,v in sorted(family.items())},
  'by_cell':cell_reports,
  'notes':['Ground truth never supplied to model features or probability predictions.',
    'Classified both malicious_c2 and malicious_recon as positive; benign_external as benign.',
    'Additional C2-only recall is TP/(TP+FN) for by_family malicious_c2; recon independently reported.',
    'Outputs remain flow-level and offline/retrospective.']
 }
 (out/'TQHC2_BASELINE_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print('\nDone:',out/'TQHC2_BASELINE_RESULTS.json')
 print(json.dumps({'overall':result['overall'],'by_profile':result['by_profile']},indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',required=True,help='Output directory from prepare_tqh_c2.py')
 p.add_argument('--model',required=True,help='Frozen IoT-23-only joblib model')
 p.add_argument('--baseline-code',required=True,help='Directory containing original iot23_single_source_baseline.py')
 p.add_argument('--out',required=True,help='Report directory')
 run(p.parse_args())
