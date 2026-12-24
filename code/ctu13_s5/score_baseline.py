#!/usr/bin/env python3
"""Evaluate frozen IoT-23-only LightGBM on the verified CTU13 S5 labeled Zeek log.

Rows with Unknown/background labels are excluded from confusion matrices.
No fitting, threshold adaptation or labeling based on target-network labels.
"""
import argparse, collections, hashlib, importlib.util, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

EXPECTED='4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b'
KEYS=('TP','FN','FP','TN')

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def classify(label):
 s=label.strip().lower()
 if s=='malicious':return 1
 if s=='benign':return 0
 if s in ('unknown','background'):return -1
 raise ValueError('Unexpected class '+repr(label))

def explicitly_encrypted(family):
 s=family.lower()
 if 'not-encrypted' in s:return False
 return any(x in s for x in ('ssl','tls','encrypted-data','custom-encryption'))

def record(c,p,y):
 for a,b in (('TP',(y==1)&p),('FN',(y==1)&~p),('FP',(y==0)&p),('TN',(y==0)&~p)):
  c[a]+=int(np.sum(b))

def metrics(c):
 d={k:int(c[k]) for k in KEYS}
 tp,fn,fp,tn=(d[k] for k in KEYS)
 rec=tp/(tp+fn) if tp+fn else None
 fpr=fp/(fp+tn) if fp+tn else None
 d.update(recall=rec,fpr=fpr,
          balanced_accuracy=((rec+(1-fpr))/2 if rec is not None and fpr is not None else None),
          precision=tp/(tp+fp) if tp+fp else None,
          positive_prediction_rate=(tp+fp)/(tp+fp+tn+fn) if tp+fp+tn+fn else None)
 return d

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--model',required=True);p.add_argument('--baseline-code',required=True);p.add_argument('--audit',required=True);p.add_argument('--out',required=True);p.add_argument('--batch',type=int,default=10000)
 a=p.parse_args()
 P=Path(a.input).expanduser();M=Path(a.model).expanduser();C=Path(a.baseline_code).expanduser();A=Path(a.audit).expanduser()
 for q in (P,M,C,A):
  if not q.is_file():raise FileNotFoundError(q)
 if a.batch<1:raise ValueError('batch must be positive')
 checksum=sha(M)
 if checksum!=EXPECTED:raise RuntimeError(f'Wrong baseline model hash {checksum}; expected {EXPECTED}')
 audit=json.loads(A.read_text())
 if sha(P)!=audit['output']['sha256']:raise RuntimeError('Input log SHA256 differs from strict audited join')
 sys.path.insert(0,str(C.parent))
 from iot23_single_source_baseline import features
 bundle=joblib.load(M)
 if bundle['threshold']!=0.5:raise RuntimeError('Unexpected baseline cutoff')
 if bundle['manifest']['baseline']!='stateless Zeek-flow LightGBM; IoT-23-only source fit':raise RuntimeError('Unexpected model manifest')
 names=None;rows=[];n=0;counts=collections.Counter()
 conf=collections.Counter();by_proto=collections.defaultdict(collections.Counter)
 by_family=collections.defaultdict(collections.Counter); by_enc=collections.defaultdict(collections.Counter)
 unknown_pred=collections.Counter();uid_set=set()
 def flush():
  nonlocal rows
  if not rows:return
  d=pd.DataFrame(rows,columns=names,dtype=str)
  X=features(d)
  if list(X.columns)!=list(bundle['feature_columns']):
   raise RuntimeError('Feature schema mismatch; refusing to evaluate')
  prob=bundle['estimator'].predict_proba(X,num_threads=1)[:,1]
  pred=np.asarray(prob>0.5,dtype=bool)
  y=np.array([classify(t) for t in d['label']],dtype=np.int8)
  pr=np.array(d['proto'].str.lower(),dtype=object)
  fam=np.array(d['detailedlabel'],dtype=object)
  valid=y>=0
  record(conf,pred[valid],y[valid])
  unknown_pred['predicted_positive']+=int(np.count_nonzero(pred[~valid]));unknown_pred['unknown_total']+=int(np.count_nonzero(~valid))
  for key in sorted(set(pr[valid])):
   mask=valid & (pr==key)
   record(by_proto[str(key)],pred[mask],y[mask])
  attack=y==1
  for key in sorted(set(fam[attack])):
   mask=attack & (fam==key)
   record(by_family[str(key)],pred[mask],y[mask])
  enc=np.array([explicitly_encrypted(f) for f in fam],dtype=bool)
  for key,mask in [('no_explicit_encryption_tag',attack&~enc),('explicit_encryption_tag',attack&enc)]:
   record(by_enc[key],pred[mask],y[mask])
  rows=[]
 with P.open('r',encoding='utf-8',errors='replace') as f:
  for raw in f:
   if raw.startswith('#fields\t'):
    names=raw.rstrip('\r\n').split('\t')[1:]
    if not {'label','uid','detailedlabel','proto'}.issubset(names):raise RuntimeError('Missing expected schema')
    continue
   if raw.startswith('#') or not raw.strip():continue
   if names is None:raise RuntimeError('No Zeek #fields header')
   values=raw.rstrip('\r\n').split('\t')
   if len(values)!=len(names):raise RuntimeError('Zeek row width mismatch')
   d=dict(zip(names,values))
   if d['uid'] in uid_set:raise RuntimeError('Duplicate UID')
   uid_set.add(d['uid'])
   counts[d['label']]+=1;n+=1;rows.append(values)
   if len(rows)>=a.batch:flush()
  flush()
 if n!=audit['original_zeek_rows'] or counts['Malicious']!=audit['class_counts_zeek']['Malicious'] or counts['Benign']!=audit['class_counts_zeek']['Benign']:
  raise RuntimeError('Population mismatch to join audit')
 if sum(conf.values())!=counts['Malicious']+counts['Benign']:raise RuntimeError('Scored population mismatch')
 out={'dataset':audit['dataset'],'model':'frozen IoT-23-only stateless LightGBM','model_sha256':checksum,
      'input_sha256':audit['output']['sha256'],'counts':dict(counts),'overall':metrics(conf),
      'by_protocol':{k:metrics(v) for k,v in sorted(by_proto.items())},
      'by_attack_family':{k:metrics(v) for k,v in sorted(by_family.items())},
      'by_encryption_label_attack_only':{k:metrics(v) for k,v in sorted(by_enc.items())},
      'unscored_unknown_predictions':dict(unknown_pred),
      'note':'Unknown/background rows were processed but excluded from TP/FN/FP/TN; encryption tags are label-only post-hoc subgroups, not proof of plaintext.'}
 target=Path(a.out).expanduser();target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(out,indent=2)+'\n')
 print('Baseline',json.dumps(out['overall'],indent=2));print('Saved',target)

if __name__=='__main__':main()
