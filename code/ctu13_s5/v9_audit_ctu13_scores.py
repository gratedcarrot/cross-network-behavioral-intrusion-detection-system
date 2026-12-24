#!/usr/bin/env python3
"""Independent inference-stage audit using frozen V8/V9 prototype, with original CTU-13 labeled Zeek data."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
ROOT=Path('/mnt/data/v9_audit/V9_ThreePath_Research_Prototype')
sys.path.insert(0,str(ROOT/'V8_CrossNetwork_Behavioral_IDS/core'))
sys.path.insert(0,str(ROOT))
from adaptive_repr import SIGNALS
from v8_representation import HostBehavior,EpisodeDecisions
from v9.evidence_guard import CausalS0Verifier
file=Path('/mnt/data/ctu13_s5_kit/CTU13_S5_conn.log.labeled')
modelpath=ROOT/'V8_CrossNetwork_Behavioral_IDS/models/v8_multiscale_specialists.joblib'
with file.open('rt') as f: fields=next(x.rstrip('\n').split('\t')[1:] for x in f if x.startswith('#fields\t'))
d=pd.read_csv(file,sep='\t',comment='#',header=None,names=fields,dtype=str,na_filter=False)
assert len(d)==148385
print('Loaded',len(d),'columns',len(fields),flush=True)
t=pd.to_numeric(d.ts).to_numpy(float)
order=np.argsort(t,kind='stable');d=d.iloc[order].reset_index(drop=True);t=t[order]
label=d['label'].str.lower();y=np.select([label=='malicious',label=='benign'],[1,0],default=-1)
assert (y==1).sum()==882 and (y==0).sum()==4667
bundle=joblib.load(modelpath)
assert bundle['version']=='8.0.0-multiscale-episodes'
print('Model thresholds',bundle['thresholds'],flush=True)
engine=HostBehavior();episodes=EpisodeDecisions();guard=CausalS0Verifier()
features=[];score_parts={h:[] for h in bundle['model_heads']};names=['scan_eligible','cred_eligible','scan','credential','other','direct','v8_episode','v9_final','s0_guard'];flag_parts={h:[] for h in names}
nb=(t//600).astype('int64');edges=np.r_[0,np.flatnonzero(nb[1:]!=nb[:-1])+1,len(d)]
for bi,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
 for start in range(lo,hi,2000):
  end=min(start+2000,hi);frame=d.iloc[start:end][list(SIGNALS)]
  X=engine.update(frame)
  scores={h:m.predict_proba(X,num_threads=1)[:,1] for h,m in bundle['model_heads'].items()}
  n=np.expm1(X.bh_ln_events_300.to_numpy(float));fails=np.expm1(X.bh_ln_failed_300.to_numpy(float));dests=np.expm1(X.bh_ln_distinct_dst_300.to_numpy(float));ports=np.expm1(X.bh_ln_distinct_ports_300.to_numpy(float))
  frac=X.bh_failure_fraction_300.to_numpy(float);tcp=X.bh_is_tcp.to_numpy(float)>.5;auth=X.em_role_auth.to_numpy(float)>.5
  se=tcp&(n>=6-1e-4)&(fails>=2-1e-4)&((dests>=2-1e-4)|(ports>=3-1e-4))&(frac>=.30)
  ce=tcp&(n>=4-1e-4)&(auth|((fails>=2-1e-4)&(frac>=.20)))
  scan=(scores['scan']>bundle['thresholds']['scan'])&se
  cred=(scores['credential']>bundle['thresholds']['credential'])&ce
  other=scores['other']>bundle['thresholds']['other'];direct=scan|cred|other
  v8=episodes.decide(frame,X,direct)['episode'];keep=guard.allow(frame);v9=v8&keep
  for h,s in scores.items():score_parts[h].append(s)
  for h,v in [('scan_eligible',se),('cred_eligible',ce),('scan',scan),('credential',cred),('other',other),('direct',direct),('v8_episode',v8),('v9_final',v9),('s0_guard',keep)]:flag_parts[h].append(v)
  features.append(X)
 if (bi+1)%20==0:print('Processed bins',bi+1,'/',len(edges)-1,flush=True)
X=pd.concat(features,ignore_index=True);S={h:np.concatenate(v) for h,v in score_parts.items()};F={h:np.concatenate(v) for h,v in flag_parts.items()}
assert len(X)==len(d) and all(len(v)==len(d) for v in S.values())
print('Scores complete, rows',len(X),flush=True)

def stats(a):
 arr=np.asarray(a,dtype=float)
 return {'min':float(np.min(arr)),'median':float(np.median(arr)),'q90':float(np.quantile(arr,.9)),'q99':float(np.quantile(arr,.99)),'max':float(np.max(arr))} if len(arr) else None
out={'model_sha256':hashlib.sha256(modelpath.read_bytes()).hexdigest(),'input_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'total':int(len(d)),'positive':int((y==1).sum()),'negative':int((y==0).sum()),'unknown':int((y<0).sum()),'thresholds':bundle['thresholds'],'confusion':{},'specialist_scores':{},'groups':{},'episode_promotions':int(episodes.active_connections),'guard_suppressed_all':int((F['v8_episode']&~F['s0_guard']).sum()),'exemplars':[]}
for name,f in F.items():out['confusion'][name]={key:int(mask.sum()) for key,mask in [('TP',(y==1)&f),('FN',(y==1)&~f),('FP',(y==0)&f),('TN',(y==0)&~f),('unscored_positive',(y<0)&f)]}
for h,s in S.items():out['specialist_scores'][h]={'threshold':bundle['thresholds'][h],**{key:{'scores':stats(s[mask]),'above_threshold':int(((s>bundle['thresholds'][h])&mask).sum()),'above_0_1':int(((s>.1)&mask).sum())} for key,mask in [('malicious',y==1),('benign',y==0),('unknown',y<0)]}}
lower=d.detailedlabel.str.lower();explicit=(~lower.str.contains('not-encrypted',regex=False)) & lower.str.contains('ssl|tls|encrypted-data|custom-encryption',regex=True,na=False);noenc=(~explicit).to_numpy()&(y==1)
for name,mask in [('malicious_no_explicit_encryption_tag',noenc),('malicious_S0',(y==1)&d.conn_state.eq('S0').to_numpy()),('malicious_REJ',(y==1)&d.conn_state.eq('REJ').to_numpy()),('malicious_tcp',(y==1)&d.proto.eq('tcp').to_numpy()),('infected_S0_port3128',(d['id.orig_h']=='147.32.84.165').to_numpy()&d.conn_state.eq('S0').to_numpy()&(d['id.resp_p']=='3128').to_numpy())]:
 ids=np.flatnonzero(mask)
 out['groups'][name]={'rows':int(len(ids)),'scores':{h:{'stats':stats(s[ids]),'above_threshold':int((s[ids]>bundle['thresholds'][h]).sum())} for h,s in S.items()},'flags':{k:int(v[ids].sum()) for k,v in F.items()}}
 for c in ['bh_ln_events_300','bh_ln_failed_300','bh_ln_distinct_dst_300','bh_ln_distinct_ports_300','bh_failure_fraction_300','em_src_burst_ratio']:
  vals=X[c].to_numpy(float)[ids]
  out['groups'][name][c]=stats(np.expm1(vals) if 'bh_ln_' in c else vals)
mask=(y==1)&(d['id.resp_p']=='3128').to_numpy();ids=np.flatnonzero(mask)
if len(ids):
 sel=ids[np.argsort(-np.expm1(X['bh_ln_distinct_dst_300'].to_numpy(float)[ids]))[:12]]
 for idx in sel:
  out['exemplars'].append({'ts':float(t[idx]),'uid':str(d.uid.iloc[idx]),'state':str(d.conn_state.iloc[idx]),'src':str(d['id.orig_h'].iloc[idx]),'dst':str(d['id.resp_h'].iloc[idx]),'port':str(d['id.resp_p'].iloc[idx]),'label':str(d.detailedlabel.iloc[idx]),'events_300':round(float(np.expm1(X['bh_ln_events_300'].iloc[idx])),2),'failed_300':round(float(np.expm1(X['bh_ln_failed_300'].iloc[idx])),2),'targets_300':round(float(np.expm1(X['bh_ln_distinct_dst_300'].iloc[idx])),2),'ports_300':round(float(np.expm1(X['bh_ln_distinct_ports_300'].iloc[idx])),2),'failure_frac':float(X['bh_failure_fraction_300'].iloc[idx]),'scan_eligible':bool(F['scan_eligible'][idx]),'scores':{h:float(s[idx]) for h,s in S.items()},'direct':bool(F['direct'][idx]),'guard_pass':bool(F['s0_guard'][idx])})
output=Path('/mnt/data/V9_CTU13_SCORE_STAGE_AUDIT.json');output.write_text(json.dumps(out,indent=2))
print('SAVED',output,flush=True);print('CONFUSIONS',json.dumps(out['confusion'],indent=2),flush=True)
for h in ['scan','credential','other']:print(h,'threshold',bundle['thresholds'][h],'malicious score stats',out['specialist_scores'][h]['malicious'],flush=True)
print('NO ENCRYPT',out['groups']['malicious_no_explicit_encryption_tag']['flags'],flush=True)
