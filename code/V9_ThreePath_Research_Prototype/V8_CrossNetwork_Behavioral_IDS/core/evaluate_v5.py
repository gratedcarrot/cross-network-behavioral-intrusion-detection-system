#!/usr/bin/env python3
"""Evaluation-only (read-only) CTU/UWF/IoT-SFC scorer for V5.

Labels and attack families never enter feature generation, learned encoder,
classifier, warmup, threshold choice, or candidate update. Unknowns contribute
to traffic history but are excluded from TP/FP denominators.
"""
from __future__ import annotations
import argparse,collections,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from adaptive_repr import SIGNALS,score_full,predict_source,AdaptiveNormality
from online_features import Causal300,build_features

CSV_HEADER=['ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p',
 'proto','service','duration','orig_bytes','resp_bytes','orig_pkts','resp_pkts',
 'orig_ip_bytes','resp_ip_bytes','conn_state','history','missed_bytes',
 'label','type_of_attack']

def sha256(file):
 h=hashlib.sha256()
 with open(file,'rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()

def read_zeek(buf):
 f=io.BytesIO(buf);names=None
 for line in f:
  if line.startswith(b'#fields\t'):
   names=line.decode(errors='replace').rstrip('\n').split('\t')[1:];break
 if names is None:raise ValueError('CTU #fields header absent')
 f.seek(0)
 return pd.read_csv(f,sep='\t',names=names,comment='#',dtype=str,
                    keep_default_na=False,low_memory=False)

def load_ctu(path):
 with zipfile.ZipFile(path) as z:
  files=sorted(x for x in z.namelist() if x.endswith('/zeek/conn.log.labeled'))
  if not files:raise ValueError('No CTU Zeek conn.log.labeled in archive')
  d=pd.concat([read_zeek(z.read(n)) for n in files],ignore_index=True)
 if d.uid.duplicated().any():raise ValueError('CTU duplicate UID, cannot assume identity')
 labels=d.label.astype(str).str.lower()
 y=np.where(labels.eq('malicious'),1,np.where(labels.eq('benign'),0,-1)).astype(np.int8)
 return d,y,d.detailedlabel.astype(str).to_numpy(),{'daily_files':files}

def load_uwf(path):
 cols=['ts','uid','src_ip_zeek','src_port_zeek','dest_ip_zeek',
 'dest_port_zeek','proto','service','duration','orig_bytes','resp_bytes',
 'conn_state','history','missed_bytes','orig_pkts','orig_ip_bytes',
 'resp_pkts','resp_ip_bytes','label_binary','label_technique']
 try:
  d=pd.read_parquet(path,columns=cols)
 except ImportError:
  from uwf_parquet_reader import load_columns
  d=load_columns(path,cols)
 original=len(d)
 # Multiple annotations of the same native Zeek UID are one connection.
 order=d.label_binary.astype(str).map({'True':0,'False':1,'Duplicate':2}).fillna(3)
 d=d.assign(_priority=order).sort_values('_priority',kind='stable')
 d=d.drop_duplicates('uid',keep='first').copy()
 d=d.rename(columns={'src_ip_zeek':'id.orig_h','src_port_zeek':'id.orig_p',
      'dest_ip_zeek':'id.resp_h','dest_port_zeek':'id.resp_p'})
 labels=d.label_binary.astype(str)
 y=np.where(labels.eq('True'),1,np.where(labels.eq('False'),0,-1)).astype(np.int8)
 return (d,y,d.label_technique.fillna('Unknown').astype(str).to_numpy(),
         {'raw_annotations':original,'deduplicated_connections':len(d)})

def update_cm(c,y,p):
 y=np.asarray(y,bool);p=np.asarray(p,bool)
 c['TP']+=int((y&p).sum());c['FN']+=int((y&~p).sum())
 c['FP']+=int((~y&p).sum());c['TN']+=int((~y&~p).sum())

def metric(c):
 a,b,f,t=[int(c.get(k,0)) for k in ('TP','FN','FP','TN')]
 return {'TP':a,'FN':b,'FP':f,'TN':t,
   'recall':a/(a+b) if a+b else None,
   'fpr':f/(f+t) if f+t else None,
   'precision':a/(a+f) if a+f else None}

def score_dataset(raw,y,families,model,dataset,input_info):
 # EXPLICIT label insulation: only Zeek network fields passed to detector.
 result=score_full(raw[list(SIGNALS)],model)
 methods={'source_classifier':result['ai'],
          'source_encoder_or_classifier':result['source_combined'],
          'adaptive_local_isolation':result['adaptive']}
 valid=y>=0; post=valid&result['eligible']
 stats={}
 for k,flag in methods.items():
  a=collections.Counter();b=collections.Counter()
  update_cm(a,y[valid],flag[valid]);update_cm(b,y[post],flag[post])
  stats[k]={'end_to_end':metric(a),'post_warmup':metric(b)}
 byfamily=[]
 for name in sorted(set(families[y==1])):
  j=(y==1)&(families==name)
  byfamily.append({'category':str(name),'attack_flows':int(j.sum()),
   'recall':{m:float(flags[j].mean()) for m,flags in methods.items()}})
 return {'dataset':dataset,'unique_connections':len(raw),
 'labeled':{'malicious':int((y==1).sum()),'benign':int((y==0).sum()),
            'unknown_excluded':int((y<0).sum())},
 'methods':stats,'attack_families':byfamily,'adaptation_audit':result['audit'],
 'input_provenance':input_info}

def score_iot_sfc(root,model,chunk_size=25000):
 root=Path(root).expanduser()
 manifest=json.loads((root/'preparation_manifest.json').read_text())
 if manifest.get('status')!='audit_pass':
  raise ValueError('Only run on pre-audited deduplicated prepared input')
 files=sorted((root/'hours').glob('*.csv.gz'))
 if not files:raise ValueError('No prepared .csv.gz partitions')
 timeline=Causal300();adapter=AdaptiveNormality(model)
 tally=collections.defaultdict(collections.Counter)
 post=collections.defaultdict(collections.Counter)
 family=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
 day=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
 total=collections.Counter();last_bin=None
 for j,file in enumerate(files):
  # One bin must be sorted globally; feature construction then streams in
  # 25k chunks with O(N) total causal history, NOT rescanning 5-minute history.
  d=pd.read_csv(file,compression='gzip',dtype=str,
                keep_default_na=False,low_memory=False)
  if list(d.columns)!=CSV_HEADER:raise ValueError(f'Schema changed: {file.name}')
  ts=pd.to_numeric(d.ts,errors='raise').to_numpy(np.float64)
  if not np.isfinite(ts).all():raise ValueError('Nonfinite Zeek ts')
  nbin=(ts//600).astype(np.int64)
  if np.any(nbin!=nbin[0]):raise ValueError('Mixed bins in '+file.name)
  if last_bin is not None and nbin[0]<last_bin:raise ValueError('Nonchronological partition')
  last_bin=nbin[0]
  d=d.iloc[np.argsort(ts,kind='stable')].reset_index(drop=True)
  if d.uid.duplicated().any():raise ValueError('Repeated UID within partition')
  probs=[];contexts=[];embs=[];p0=[];ps=[]
  for lo in range(0,len(d),chunk_size):
   frame=d.iloc[lo:lo+chunk_size]
   events=frame[list(SIGNALS)]
   X=build_features(events,timeline.update(events))
   scores=predict_source(X,model)
   probs.append(scores['prob']);contexts.append(scores['context'])
   embs.append(scores['emb']);p0.append(scores['ai'])
   ps.append(scores['source_combined'])
  prob=np.concatenate(probs);ctx=np.concatenate(contexts)
  latent=np.concatenate(embs)
  out=adapter.predict_bin(latent,prob,ctx)
  flags={'source_classifier':np.concatenate(p0),
         'source_encoder_or_classifier':np.concatenate(ps),
         'adaptive_local_isolation':out['alert']}
  label=d.label.str.strip().to_numpy()
  yy=np.where(np.isin(label,['1','1.0']),1,
       np.where(np.isin(label,['0','0.0']),0,-1)).astype(np.int8)
  categories=d.type_of_attack.astype(str).to_numpy()
  v=yy>=0;covered=v&out['eligible']
  for name,flag in flags.items():
   update_cm(tally[name],yy[v],flag[v])
   update_cm(post[name],yy[covered],flag[covered])
   update_cm(day[file.name[:10]][name],yy[v],flag[v])
   for cls in np.unique(categories[yy==1]):
    ii=(yy==1)&(categories==cls)
    update_cm(family[cls][name],yy[ii],flag[ii])
  total['rows']+=len(d);total['malicious']+=int((yy==1).sum())
  total['benign']+=int((yy==0).sum());total['unknown']+=int((yy<0).sum())
  total['blind_warmup_rows']+=int((~out['eligible']).sum())
  if (j+1)%20==0 or j+1==len(files):
   print(f'{j+1}/{len(files)} bins; {total["rows"]:,} connections',flush=True)
 if total['rows']!=manifest['conn_records_valid']:
  raise ValueError('Prepared manifest count does not reconcile')
 return {'dataset':'IoT-SFC v2','counts':dict(total),
 'methods':{k:{'end_to_end':metric(v),'post_warmup':metric(post[k])}
            for k,v in tally.items()},
 'by_day':{d:{m:metric(c) for m,c in v.items()} for d,v in day.items()},
 'by_family':{d:{m:metric(c) for m,c in v.items()} for d,v in family.items()},
 'adaptation_audit':adapter.audit(),
 'temporal_feature_engine':{'streaming_O_N':True,'events_scanned':timeline.total,
                            'maximum_active_events_at_chunk_boundary':timeline.peak},
 'prepared_manifest':manifest}

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',required=True,choices=('ctu','uwf','iot-sfc'))
 p.add_argument('--input',required=True)
 p.add_argument('--model',default=str(Path(__file__).parent/'models/v5_source_encoder.joblib'))
 p.add_argument('--output',required=True)
 p.add_argument('--chunk-size',type=int,default=25000)
 a=p.parse_args()
 model=joblib.load(a.model)
 if model.get('version')!='5.0.0-adaptive-representation':raise ValueError('Wrong model')
 if a.mode=='iot-sfc':res=score_iot_sfc(a.input,model,a.chunk_size)
 else:
  if a.mode=='ctu':raw,y,fam,info=load_ctu(a.input)
  else:raw,y,fam,info=load_uwf(a.input)
  res=score_dataset(raw,y,fam,model,a.mode,info)
 res['fixed_source_model_sha256']=sha256(a.model)
 res['target_attack_labels_used_during_training_or_adaptation']=False
 res['untouched_evaluation']=False
 res['criteria']={'recall_min':.85,'fpr_max':.01}
 output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(res,indent=2,default=str))
 print('Wrote',output)
 if a.mode!='iot-sfc':
  print(json.dumps(res['methods'],indent=2))
if __name__=='__main__':main()
