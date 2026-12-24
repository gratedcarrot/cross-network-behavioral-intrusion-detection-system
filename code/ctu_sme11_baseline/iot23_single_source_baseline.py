#!/usr/bin/env python3
"""Reproducible conventional, flow-only LightGBM IDS baseline.

Only IoT-23 Hakai and Muhstik are used for fitting and source calibration.
Test labels are never supplied to inference. Uses raw Zeek flow fields, no
IPs, UIDs, attack labels, causal episodes, or dataset-specific thresholds.
This baseline is separate from the frozen V9 model.
"""
from __future__ import annotations
import argparse, hashlib, json, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMClassifier

SEED=20261219
NUMERIC=['duration','orig_bytes','resp_bytes','orig_pkts','resp_pkts',
         'orig_ip_bytes','resp_ip_bytes','missed_bytes']
PROTOS=['tcp','udp','icmp','other']
STATES=['S0','S1','SF','REJ','RSTO','RSTR','RSTOS0','RSTRH','SH','SHR','OTH','-']
SERVICES=['http','dns','ssl','tls','ssh','ftp','smtp','dhcp','ntp','mqtt','-','other']
HISTORY=['S','h','A','a','D','d','F','f','R','r','T','t','C','c','I','i']
ZENODO_FILES=['Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_1.csv',
              'Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_10.csv']
ZENODO_RENAMES={'src_ip':'id.orig_h','src_port':'id.orig_p','dst_ip':'id.resp_h',
 'dst_port':'id.resp_p','src_bytes':'orig_bytes','dst_bytes':'resp_bytes',
 'src_pkts':'orig_pkts','dst_pkts':'resp_pkts','src_ip_bytes':'orig_ip_bytes',
 'dst_ip_bytes':'resp_ip_bytes'}


def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()


def features(df):
 """Stateless features only. No model state or network identities."""
 d=df
 out={}
 for k in NUMERIC:
  x=pd.to_numeric(d[k] if k in d else pd.Series(['-']*len(d),index=d.index),errors='coerce').fillna(0)
  out['log_'+k]=np.log1p(np.clip(x.to_numpy(float),0,1e12)).astype('float32')
 for k in ['id.orig_p','id.resp_p']:
  p=pd.to_numeric(d[k] if k in d else pd.Series(['-']*len(d),index=d.index),errors='coerce').fillna(-1).to_numpy(float)
  pk='src' if k=='id.orig_p' else 'dst'
  out[pk+'_port_log']=np.log1p(np.clip(p,0,65535)).astype('float32')
  out[pk+'_is_well_known']=((p>=0)&(p<1024)).astype('float32')
  out[pk+'_is_dynamic']=((p>=49152)&(p<=65535)).astype('float32')
  out[pk+'_missing']=(p<0).astype('float32')
 proto=d.get('proto',pd.Series(['-']*len(d),index=d.index)).astype(str).str.lower()
 proto=proto.where(proto.isin(PROTOS[:-1]),'other')
 for k in PROTOS:out['proto_'+k]=(proto==k).to_numpy(dtype='float32')
 state=d.get('conn_state',pd.Series(['-']*len(d),index=d.index)).astype(str).str.upper()
 state=state.where(state.isin(STATES),'OTH')
 for k in STATES:out['state_'+k]=(state==k).to_numpy(dtype='float32')
 service=d.get('service',pd.Series(['-']*len(d),index=d.index)).astype(str).str.lower()
 service=service.where(service.isin(SERVICES[:-1]),'other')
 for k in SERVICES:out['service_'+k]=(service==k).to_numpy(dtype='float32')
 h=d.get('history',pd.Series(['-']*len(d),index=d.index)).fillna('-').astype(str)
 out['history_len']=np.minimum(h.str.len().to_numpy(float),200).astype('float32')
 for k in HISTORY:out['history_has_'+k]=h.str.contains(k,regex=False).to_numpy(dtype='float32')
 return pd.DataFrame(out,index=np.arange(len(d)),dtype='float32')


def read_iot(p):
 fields=None
 with open(p,encoding='utf8',errors='replace') as f:
  for line in f:
   if line.startswith('#fields\t'):
    fields=line.rstrip('\n').split('\t')[1:21]+['_zeek_tail'];break
 if fields is None or len(fields)!=21:
  raise ValueError(f'{p}: unexpected IoT-23 source Zeek layout')
 d=pd.read_csv(p,sep='\t',comment='#',header=None,names=fields,
               dtype=str,na_filter=False,engine='c')
 tail=d['_zeek_tail'].str.split(r'\s{3,}',regex=True)
 label=tail.str[1]
 if not label.isin(['Benign','Malicious']).all():
  raise ValueError(f'Unrecognizable IoT-23 labels in {p}: {label.value_counts().head().to_dict()}')
 d['ground_truth']=(label=='Malicious').astype('int8')
 d['attack_family']=tail.str[2].fillna('-')
 return d.drop(columns='_zeek_tail')


def split_source(df):
 ts=pd.to_numeric(df.ts,errors='raise').to_numpy(float)
 ix=np.argsort(ts,kind='stable');n=len(ix)
 split=np.full(n,-1,dtype=np.int8)
 split[ix[:int(.6*n)]]=0;split[ix[int(.6*n):int(.8*n)]]=1
 split[ix[int(.8*n):]]=2
 return split


def cm(y,yp):
 y=np.asarray(y,np.int8);p=np.asarray(yp,bool)
 ix=y>=0;y=y[ix]==1;p=p[ix]
 return {'TP':int((y&p).sum()),'FN':int((y&~p).sum()),
         'FP':int((~y&p).sum()),'TN':int((~y&~p).sum())}


def metrics(c):
 tp,fn,fp,tn=[c[k] for k in ('TP','FN','FP','TN')]
 recall=tp/(tp+fn) if tp+fn else None
 fpr=fp/(fp+tn) if fp+tn else None
 precision=tp/(tp+fp) if tp+fp else None
 return dict(c,recall=recall,fpr=fpr,precision=precision,
             f1=2*recall*precision/(recall+precision) if recall is not None and precision is not None and recall+precision else None)


def add(c,d):
 for k in ('TP','FN','FP','TN'): c[k]+=int(d[k])


def train(a):
 parts=[];provenance={}
 for name,path in [('Hakai',a.hakai),('Muhstik',a.muhstik)]:
  d=read_iot(path);sp=split_source(d)
  provenance[name]={'path':str(path),'sha256':filehash(path),
   'rows':len(d),'train':int((sp==0).sum()),'calibration':int((sp==1).sum()),'holdout':int((sp==2).sum())}
  parts.append((name,d,sp));print(name,len(d),flush=True)
 xs=[];ys=[];ws=[];rng=np.random.default_rng(SEED)
 for name,d,sp in parts:
  train_ix=np.flatnonzero(sp==0);y=d.ground_truth.to_numpy(np.int8)
  # Cap per-class per-capture training size; balance all domains/classes by sample weight.
  for cls in [0,1]:
   loc=train_ix[y[train_ix]==cls]
   if len(loc)<10:raise ValueError(f'{name}: too few training examples for class {cls}')
   sel=rng.choice(loc,size=min(len(loc),60000),replace=False)
   xs.append(features(d.iloc[sel]));ys.append(y[sel])
   ws.append(np.full(len(sel),1./len(sel)))
 X=pd.concat(xs,ignore_index=True);Y=np.concatenate(ys)
 W=np.concatenate(ws);W=W/W.mean()
 model=LGBMClassifier(n_estimators=160,learning_rate=.04,num_leaves=15,max_depth=5,
       min_child_samples=100,reg_alpha=1.,reg_lambda=15.,random_state=SEED,n_jobs=4,verbosity=-1)
 model.fit(X,Y,sample_weight=W)
 calibrations={};thrs=[]
 for name,d,sp in parts:
  y=d.ground_truth.to_numpy(np.int8)
  b=np.flatnonzero((sp==1)&(y==0))
  if len(b)<20:raise ValueError(f'{name}: insufficient benign source calibration')
  prob=model.predict_proba(features(d.iloc[b]))[:,1]
  thr=float(np.quantile(prob,.95,method='higher'))
  calibrations[name]={'source_benign_rows':len(b),'q95':thr}
  thrs.append(thr)
 threshold=max([.5]+thrs)
 holdouts={}
 for name,d,sp in parts:
  h=np.flatnonzero(sp==2);y=d.ground_truth.to_numpy(np.int8)[h]
  prob=model.predict_proba(features(d.iloc[h]))[:,1]
  holdouts[name]=metrics(cm(y,prob>threshold))
 manifest={'baseline':'stateless Zeek-flow LightGBM; IoT-23-only source fit',
   'source_training_captures':['Hakai','Muhstik'],
   'source_lineage':provenance,
   'split':'per capture: earliest 60% fit, next 20% calibration, last 20% diagnostic',
   'training_method':'class/capture balanced sample weights; all negative rows benign; no IP, UID, absolute timestamp, labels, or target-specific tuning',
   'source_calibration':calibrations,'threshold':threshold,
   'threshold_policy':'max(0.5, per-capture benign 95th percentile score); predict score > threshold',
   'source_holdouts':holdouts,'feature_columns':list(X.columns),
   'limitations':['Source data are controlled IoT-23 captures, not office traffic',
   'IoT-23 holdouts share capture lineage and are not external validation',
   'Target labels may not be used for calibration or selection']}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 joblib.dump({'estimator':model,'threshold':threshold,'feature_columns':list(X.columns),
   'manifest':manifest},out,compress=3)
 (out.with_suffix(out.suffix+'.training.json')).write_text(json.dumps(manifest,indent=2))
 print(json.dumps({'saved':str(out),'threshold':threshold,'source_holdouts':holdouts},indent=2),flush=True)


def zeek_bytes_reader(payload):
 import io
 with io.BytesIO(payload) as stream:
  fields=None
  for line in stream:
   if line.startswith(b'#fields\t'):
    fields=line.decode(errors='replace').strip().split('\t')[1:];break
 if fields is None:raise ValueError('Zeek #fields header not present')
 return pd.read_csv(io.BytesIO(payload),sep='\t',comment='#',header=None,names=fields,
                    dtype=str,na_filter=False,low_memory=False)


def score_chunk(bundle,d,y,proto,family,agg):
 yy=np.asarray(y,np.int8)
 x=features(d)
 expected=bundle['feature_columns']
 if list(x.columns)!=expected:raise RuntimeError('Feature schema changed between fitting and inference')
 pred=bundle['estimator'].predict_proba(x)[:,1]>bundle['threshold']
 add(agg['overall'],cm(yy,pred))
 agg['raw_rows']+=len(yy)
 pr=np.asarray(proto,dtype=str)
 for typ in np.unique(pr):
  ix=(pr==typ);add(agg['protocol'][typ],cm(yy[ix],pred[ix]))
 families=np.asarray(family,dtype=str)
 for typ in np.unique(families[yy==1]):
  ix=(families==typ)&(yy==1)
  agg['family'][typ]['TP']+=int(pred[ix].sum());agg['family'][typ]['FN']+=int((~pred[ix]).sum())


def evaluate(a):
 b=joblib.load(a.model)
 if b['manifest']['baseline']!='stateless Zeek-flow LightGBM; IoT-23-only source fit':
  raise ValueError('Invalid model type')
 agg={'overall':Counter(),'protocol':defaultdict(Counter),'family':defaultdict(Counter),'raw_rows':0}
 captures={}
 if a.mode=='ctu-idseval6':
  with zipfile.ZipFile(a.archive) as z:
   fs=sorted(n for n in z.namelist() if n.startswith('zeek/') and n.endswith('.conn-labeled.log'))
   if len(fs)!=6:raise ValueError(f'CTU-IDSEVAL-6: expected six original capture logs, got {len(fs)}')
   for name in fs:
    d=zeek_bytes_reader(z.read(name));labels=d.label.astype(str).str.strip().str.lower()
    y=np.where(labels=='malicious',1,np.where(labels=='benign',0,-1)).astype('int8')
    local={'overall':Counter(),'protocol':defaultdict(Counter),'family':defaultdict(Counter),'raw_rows':0}
    for lo in range(0,len(d),a.chunk_size):
     part=d.iloc[lo:lo+a.chunk_size];score_chunk(b,part,y[lo:lo+len(part)],
            part.proto.astype(str).str.lower(),part.detailedlabel.astype(str),local)
    captures[name]={'rows':local['raw_rows'],'metrics':metrics(local['overall'])}
    add(agg['overall'],local['overall']);agg['raw_rows']+=local['raw_rows']
    for k,v in local['protocol'].items():add(agg['protocol'][k],v)
    for k,v in local['family'].items():agg['family'][k].update(v)
    print('scored',name,local['raw_rows'],flush=True)
 elif a.mode=='ton-zenodo':
  cols=['ts','src_ip','src_port','dst_ip','dst_port','proto','service','duration',
  'src_bytes','dst_bytes','conn_state','missed_bytes','src_pkts','src_ip_bytes',
  'dst_pkts','dst_ip_bytes','label','type']
  with zipfile.ZipFile(a.archive) as z:
   for name in ZENODO_FILES:
    file_count=0
    with z.open(name) as f:
     for d in pd.read_csv(f,usecols=cols,chunksize=a.chunk_size,low_memory=False):
      if not d.label.isin([0,1]).all():raise ValueError('Unrecognized ToN-IoT labels')
      y=d.label.to_numpy('int8');d=d.rename(columns=ZENODO_RENAMES)
      score_chunk(b,d,y,d.proto.astype(str).str.lower(),d.type.astype(str),agg)
      file_count+=len(d)
    captures[name]={'rows':file_count}
    print('scored',name,file_count,flush=True)
 else:raise ValueError('Unknown mode')
 metrics_out={'baseline':'IoT-23-only conventional LightGBM, stateless per-flow',
  'model_sha256':filehash(a.model),'training_provenance':b['manifest'],
  'test_dataset':a.mode,'source_sha256':filehash(a.archive),
  'no_target_training_or_calibration':True,
  'score_threshold_source_derived':b['threshold'],
  'overall':metrics(agg['overall']),
  'by_protocol':{k:metrics(v) for k,v in sorted(agg['protocol'].items())},
  'by_attack_family':{k:metrics(v) for k,v in sorted(agg['family'].items())},
  'captures':captures,'total_input_rows':agg['raw_rows'],
  'scope':'Measured comparison with frozen V9 is legitimate only when the input archive exactly matches V9 run; verify SHA256.',
  'limitations':['Both source and test data follow their original label policies',
    'These are flow-level, not attack-session results',
    'V9 uses two-source training and behavioral features, so any gain combines data diversity and architecture']}
 Path(a.output).parent.mkdir(parents=True,exist_ok=True)
 Path(a.output).write_text(json.dumps(metrics_out,indent=2),encoding='utf8')
 print(json.dumps({'dataset':a.mode,'overall':metrics_out['overall'],'saved':str(a.output)},indent=2),flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 sub=p.add_subparsers(dest='command',required=True)
 tr=sub.add_parser('train');tr.add_argument('--hakai',required=True);tr.add_argument('--muhstik',required=True);tr.add_argument('--output',required=True)
 ev=sub.add_parser('score');ev.add_argument('--mode',choices=['ctu-idseval6','ton-zenodo'],required=True)
 ev.add_argument('--archive',required=True);ev.add_argument('--model',required=True);ev.add_argument('--output',required=True)
 ev.add_argument('--chunk-size',type=int,default=25000)
 a=p.parse_args()
 if a.command=='train':train(a)
 else:evaluate(a)

if __name__=='__main__':main()
