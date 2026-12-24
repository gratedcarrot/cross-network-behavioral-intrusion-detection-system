#!/usr/bin/env python3
"""V8 episode-centric and multiscale protocol-specialist retrospective evaluator.

The detector sees Zeek sensor columns ONLY. Target labels and attack categories
are kept outside inference and only used after alerts are emitted. This code
does not fit, calibrate or tune on any target dataset.
"""
from __future__ import annotations
import argparse, collections, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from adaptive_repr import SIGNALS
from evaluate_v5 import load_ctu,load_uwf,CSV_HEADER
from v8_representation import HostBehavior,EpisodeDecisions,port_role,FEATURES

METHODS=('v8_scan','v8_credential','v8_other','v8_direct','v8_episodes')
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def cm(y, flags):
    val=np.asarray(y,dtype=np.int8)
    f=np.asarray(flags,dtype=bool)
    ix=val>=0
    y2=val[ix]==1;pred=f[ix]
    return collections.Counter({'TP':int((y2&pred).sum()),
         'FN':int((y2&~pred).sum()),'FP':int((~y2&pred).sum()),
         'TN':int((~y2&~pred).sum())})

def metric(c):
    tp,fn,fp,tn=(int(c.get(k,0)) for k in ('TP','FN','FP','TN'))
    r=tp/(tp+fn) if tp+fn else None
    f=fp/(fp+tn) if fp+tn else None
    p=tp/(tp+fp) if tp+fp else None
    return {'TP':tp,'FN':fn,'FP':fp,'TN':tn,
        'recall':r,'fpr':f,'precision':p,
        'f1':2*r*p/(r+p) if r is not None and p is not None and r+p else None}

class Evaluator:
    def __init__(self,bundle,chunk_size):
        if bundle['version']!='8.0.0-multiscale-episodes':raise ValueError('Incompatible model')
        if bundle['features']!=list(FEATURES):raise ValueError('Feature order mismatch')
        self.bundle=bundle;self.chunk_size=int(chunk_size)
        self.engine=HostBehavior();self.episodes=EpisodeDecisions()
        self.total=collections.Counter()
        self.all=collections.defaultdict(collections.Counter)
        self.protocol=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.family=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.day=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.bins=0;self.lastbin=None

    def process(self,df,y,attacks):
        if len(df)==0:return
        ts=pd.to_numeric(df.ts,errors='raise').to_numpy(float)
        order=np.argsort(ts,kind='stable')
        d=df.iloc[order][list(SIGNALS)].reset_index(drop=True)
        y=np.asarray(y,np.int8)[order]
        attacks=np.asarray(attacks,str)[order]
        ts=ts[order]
        b=(ts//600).astype(np.int64)
        if len(set(b))!=1:raise ValueError('Mixed 10-min partitions')
        if self.lastbin is not None and b[0]<self.lastbin:raise ValueError('Time inversion')
        self.lastbin=int(b[0]);self.bins+=1
        flags=collections.defaultdict(list)
        for start in range(0,len(d),self.chunk_size):
            frame=d.iloc[start:start+self.chunk_size]
            features=self.engine.update(frame)
            if list(features.columns)!=self.bundle['features']:
                raise RuntimeError('V8 schema mismatch')
            models=self.bundle['model_heads'];th=self.bundle['thresholds']
            scores={h:mdl.predict_proba(features,num_threads=1)[:,1]
                    for h,mdl in models.items()}
            n=np.expm1(features.bh_ln_events_300.to_numpy(float))
            fails=np.expm1(features.bh_ln_failed_300.to_numpy(float))
            dests=np.expm1(features.bh_ln_distinct_dst_300.to_numpy(float))
            ports=np.expm1(features.bh_ln_distinct_ports_300.to_numpy(float))
            frac=features.bh_failure_fraction_300.to_numpy(float)
            tcp=features.bh_is_tcp.to_numpy(float)>.5
            auth=features.em_role_auth.to_numpy(float)>.5
            # Structural filters are fixed a priori and independent of any
            # target labels, identities or dataset-specific tuning.
            scan_eligible=tcp&(n>=6-1e-4)&(fails>=2-1e-4)&(
                (dests>=2-1e-4)|(ports>=3-1e-4))&(frac>=.30)
            cred_eligible=tcp&(n>=4-1e-4)&(
                auth|((fails>=2-1e-4)&(frac>=.20)))
            scan=(scores['scan']>th['scan'])&scan_eligible
            cred=(scores['credential']>th['credential'])&cred_eligible
            other=scores['other']>th['other']
            direct=scan|cred|other
            episode=self.episodes.decide(frame,features,direct)['episode']
            for name,f in {'v8_scan':scan,'v8_credential':cred,
                           'v8_other':other,'v8_direct':direct,
                           'v8_episodes':episode}.items():
                flags[name].append(f)
        final={name:np.concatenate(parts) for name,parts in flags.items()}
        day=pd.to_datetime(ts[0],unit='s',utc=True).strftime('%Y-%m-%d')
        proto=d.proto.astype(str).str.lower().to_numpy(str)
        self.total['rows']+=len(y)
        self.total['malicious']+=int((y==1).sum())
        self.total['benign']+=int((y==0).sum())
        self.total['unknown']+=int((y<0).sum())
        for name,flag in final.items():
            self.all[name].update(cm(y,flag))
            self.day[day][name].update(cm(y,flag))
            for p in np.unique(proto[y>=0]):
                idx=(proto==p)&(y>=0)
                self.protocol[p][name].update(cm(y[idx],flag[idx]))
            for attack in np.unique(attacks[y==1]):
                idx=(attacks==attack)&(y==1)
                self.family[attack][name].update(
                    {'TP':int(flag[idx].sum()),
                     'FN':int((~flag[idx]).sum())})

    def finish(self):
        return {
          'counts':dict(self.total),
          'methods':{k:metric(self.all[k]) for k in METHODS},
          'by_protocol':{k:{m:metric(v[m]) for m in METHODS}
                         for k,v in sorted(self.protocol.items())},
          'by_attack_family':{k:{m:metric(v[m]) for m in METHODS}
                             for k,v in sorted(self.family.items())},
          'by_day':{k:{m:metric(v[m]) for m in METHODS}
                    for k,v in sorted(self.day.items())},
          'audit':{'chronological_bins':self.bins,
                   'input_events':self.engine.events,
                   'guarded_long_memory_events':self.engine.guard_events,
                   'episodes_extra_alerts':self.episodes.active_connections,
                   'v7_exact_peer_history_peak':self.engine.behavior.peak}
        }

def run(mode,path,ev):
    if mode in ('ctu','uwf'):
        if mode=='ctu':d,y,a,info=load_ctu(path)
        else:d,y,a,info=load_uwf(path)
        t=pd.to_numeric(d.ts).to_numpy(float)
        order=np.argsort(t,kind='stable')
        bins=(t[order]//600).astype('int64')
        edges=np.r_[0,np.flatnonzero(bins[1:]!=bins[:-1])+1,len(order)]
        for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            idx=order[lo:hi]
            ev.process(d.iloc[idx],y[idx],a[idx])
            if (j+1)%100==0:print('Scored bins',j+1,'/',len(edges)-1,flush=True)
        return info
    root=Path(path).expanduser()
    manifest=json.loads((root/'preparation_manifest.json').read_text())
    if manifest.get('status')!='audit_pass' or manifest.get('duplicate_uid_64bit_digests')!=0:
        raise ValueError('Use audited deduplicated IoT-SFC partitions')
    files=sorted((root/'hours').glob('*.csv.gz'))
    if not files:raise FileNotFoundError('No 10-minute CSV.GZ partitions')
    for j,file in enumerate(files):
        d=pd.read_csv(file,compression='gzip',dtype=str,keep_default_na=False)
        if list(d.columns)!=CSV_HEADER:raise ValueError('Unexpected IoT-SFC schema')
        a=d.label.astype(str).to_numpy()
        y=np.where(np.isin(a,['1','1.0']),1,
            np.where(np.isin(a,['0','0.0']),0,-1)).astype(np.int8)
        ev.process(d,y,d.type_of_attack.astype(str).to_numpy())
        if (j+1)%20==0 or j+1==len(files):
            print('IoT-SFC',j+1,'/',len(files),'bins; events',ev.total['rows'],flush=True)
    if ev.total['rows']!=manifest['conn_records_valid']:
        raise ValueError('Manifest row count mismatch')
    return {'source_md5':manifest.get('source_archive_md5',manifest.get('zip_md5')),
            'unique_UIDs':manifest['conn_records_valid']}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('ctu','uwf','iot-sfc'),required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--model',default=str(Path(__file__).resolve().parent.parent/'models/v8_multiscale_specialists.joblib'))
    p.add_argument('--output',required=True)
    p.add_argument('--chunk-size',type=int,default=10000)
    args=p.parse_args()
    model=joblib.load(args.model)
    evaluator=Evaluator(model,args.chunk_size)
    provenance=run(args.mode,args.input,evaluator)
    result=evaluator.finish()
    result.update({'dataset':args.mode,'source_info':provenance,
                   'model_sha256':sha256(args.model),
                   'source_models_frozen':True,
                   'target_attack_labels_used_before_prediction':False,
                   'benchmark_role':'retrospective development stress test',
                   'dataset_previously_inspected':True,
                   'limitations':['Not a new blind cross-network test',
                     'Flow-weighted recall may overrepresent attack floods',
                     'No raw PCAP/application semantic evidence is used',
                     'Source-IoT labels offer only horizontal-scan positives',
                     'False positives per hour and within-TCP rates need reporting',
                     'The unlabeled EMA update guard is heuristic, not a correctness guarantee']})
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps({'dataset':args.mode,'methods':result['methods'],
                     'audit':result['audit']},indent=2))
    print('Saved:',out)

if __name__=='__main__':main()
