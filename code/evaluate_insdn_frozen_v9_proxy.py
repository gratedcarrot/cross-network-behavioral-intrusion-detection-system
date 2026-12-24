#!/usr/bin/env python3
"""Research-only InSDN CSV -> explicit proxy Zeek fields -> frozen V8+V9.
Does NOT infer ground-truth Zeek conn_state from CICFlowMeter. Two prespecified
conversion proxies expose uncertainty. No target labels reach model or guard.
Model SHA256 locked. Source archives not modified. No training/calibration.
"""
import os, sys, json, zipfile, hashlib, collections, argparse
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

ROOT=Path(__file__).resolve().parent
V9ROOT=ROOT/'V9_ThreePath_Research_Prototype'
sys.path.insert(0,str(V9ROOT))
sys.path.insert(0,str(V9ROOT/'V8_CrossNetwork_Behavioral_IDS'/'core'))
from adaptive_repr import SIGNALS
from evaluate_v8 import Evaluator,metric
from v9.evidence_guard import make_v9_evaluator,finish_v9
EXPECTED='735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675'
LABELS=['Normal_data.csv','OVS.csv','metasploitable-2.csv']
MODEL=V9ROOT/'V8_CrossNetwork_Behavioral_IDS'/'models'/'v8_multiscale_specialists.joblib'

def filehash(p):
    h=hashlib.sha256()
    with open(p,'rb') as s:
        for block in iter(lambda:s.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def convert(df,mode):
    t=pd.to_datetime(df['Timestamp'].astype(str),dayfirst=True,format='mixed',utc=True,errors='raise')
    proto=pd.to_numeric(df['Protocol'],errors='raise').astype(int)
    pmap={6:'tcp',17:'udp',1:'icmp'}
    state=np.full(len(df),'-',dtype=object)
    tcp=(proto==6).to_numpy()
    rst=(pd.to_numeric(df['RST Flag Cnt'],errors='coerce').fillna(0)>0).to_numpy()
    fin=(pd.to_numeric(df['FIN Flag Cnt'],errors='coerce').fillna(0)>0).to_numpy()
    syn=(pd.to_numeric(df['SYN Flag Cnt'],errors='coerce').fillna(0)>0).to_numpy()
    ack=(pd.to_numeric(df['ACK Flag Cnt'],errors='coerce').fillna(0)>0).to_numpy()
    bwd=pd.to_numeric(df['Tot Bwd Pkts'],errors='coerce').fillna(0).clip(lower=0).to_numpy()
    state[tcp]='S1'  # uncertain: bidirectional but neither complete nor reset is proven
    state[tcp&fin]='SF'  # FIN observed, cannot prove normal handshake and closure
    state[tcp&(bwd==0)]='S0'  # no reverse packets is proxy for no observed response
    if mode=='syn_no_ack':
        state[tcp&syn&~ack&~fin]='S0'  # aggressive alternative proxy, not reliable inference
    state[tcp&rst]='REJ'  # RST observed is only a crude reset/rejection proxy
    n=lambda name:pd.to_numeric(df[name],errors='coerce').fillna(0).clip(lower=0).to_numpy(np.float64)
    op=n('Tot Fwd Pkts');rp=n('Tot Bwd Pkts')
    ob=n('TotLen Fwd Pkts');rb=n('TotLen Bwd Pkts')
    oh=n('Fwd Header Len');rh=n('Bwd Header Len')
    pack={
       'ts':t.astype('int64').to_numpy().astype(np.float64)/1e9,
       'uid':np.repeat('-',len(df)),
       'id.orig_h':df['Src IP'].astype(str).to_numpy(),
       'id.orig_p':df['Src Port'].astype(str).to_numpy(),
       'id.resp_h':df['Dst IP'].astype(str).to_numpy(),
       'id.resp_p':df['Dst Port'].astype(str).to_numpy(),
       'proto':proto.map(pmap).fillna('unknown').to_numpy(),
       'service':np.repeat('-',len(df)),
       'duration':n('Flow Duration')/1e6,
       'orig_bytes':ob,
       'resp_bytes':rb,
       'conn_state':state,
       'missed_bytes':np.zeros(len(df)),
       'history':np.repeat('-',len(df)),
       'orig_pkts':op,
       'orig_ip_bytes':ob+oh+20*op,
       'resp_pkts':rp,
       'resp_ip_bytes':rb+rh+20*rp,
    }
    z=pd.DataFrame(pack)
    return z

def run_one(bundle,source,mode,bsize):
    d=convert(source,mode)
    y=np.where(source['Label'].astype(str).str.strip().eq('Normal'),0,1).astype(np.int8)
    attacks=source['Label'].astype(str).str.strip().to_numpy(dtype=str)
    o=np.argsort(d.ts.to_numpy(np.float64),kind='stable')
    d=d.iloc[o].reset_index(drop=True)
    y=y[o];attacks=attacks[o]
    ev=make_v9_evaluator(bundle,bsize)
    b=(d.ts.to_numpy(np.float64)//600).astype('int64')
    edges=np.r_[0,np.flatnonzero(b[1:]!=b[:-1])+1,len(b)]
    for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        ev.process(d.iloc[lo:hi][list(SIGNALS)],y[lo:hi],attacks[lo:hi])
        if i%300==0 and i:
            print(' progress',mode,'bin',i,'of',len(edges)-1,'rows',hi,flush=True)
    result=finish_v9(ev)
    result['counts_by_converted_state']=d.conn_state.value_counts().to_dict()
    result['conversion_mode']=mode
    return result

def summarize(parts,mode):
    agg={}
    for method in ['v8_scan','v8_credential','v8_other','v8_direct','v9_three_path_episodes']:
        c=collections.Counter()
        for part in parts.values():
            for k in ['TP','FN','FP','TN']:c[k]+=part['methods'][method][k]
        agg[method]=metric(c)
    family={}
    for part in parts.values():
        for k,classes in part['by_attack_family'].items():
            if k not in family:family[k]={}
            for method,m in classes.items():
                if method not in family[k]:family[k][method]=collections.Counter()
                for name in ['TP','FN']:family[k][method][name]+=m[name]
    for k in family:
        for name in family[k]:
            family[k][name]=metric(family[k][name])
    proto={}
    for part in parts.values():
        for k,classes in part['by_protocol'].items():
            if k not in proto:proto[k]={}
            for method,m in classes.items():
                if method not in proto[k]:proto[k][method]=collections.Counter()
                for nm in ['TP','FN','FP','TN']:proto[k][method][nm]+=m[nm]
    for k in proto:
        for name in proto[k]:
            proto[k][name]=metric(proto[k][name])
    counts=collections.Counter()
    for part in parts.values():
        counts.update(part['counts'])
    return {'mode':mode,'methods':agg,'by_family':family,
      'by_protocol':proto,'counts':dict(counts),'files':parts}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default=str(ROOT/'archive (5).zip'))
    ap.add_argument('--output',default=str(ROOT/'INSDN_FROZEN_V9_PROXY_RESULTS.json'))
    ap.add_argument('--chunk-size',type=int,default=10000)
    args=ap.parse_args()
    assert filehash(MODEL)==EXPECTED,'Model checksum mismatch'
    bundle=joblib.load(MODEL)
    assert bundle['source_only']
    results={}
    audit={}
    with zipfile.ZipFile(args.input) as z:
        files=z.namelist()
        for n in LABELS:
            filename=next(x for x in files if x.endswith('/'+n))
            df=pd.read_csv(z.open(filename),low_memory=False)
            audit[n]={'rows':len(df),'class_counts':df['Label'].astype(str).str.strip().value_counts().to_dict(),
                  'protocol_counts':df['Protocol'].astype(str).value_counts().to_dict(),
                  'minute_only_timestamps':int(df.Timestamp.astype(str).str.match(r'^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}$').sum()),
                  'negative_durations':int((df['Flow Duration']<0).sum()),
                  'tcp_zero_reverse_packets':int(((df.Protocol==6)&(df['Tot Bwd Pkts']==0)).sum())}
            for mode in ['reverse_packets','syn_no_ack']:
                print('START',mode,n,'rows',len(df),flush=True)
                part=run_one(bundle,df,mode,args.chunk_size)
                results.setdefault(mode,{})[n]=part
                v=part['methods']['v9_three_path_episodes']
                print('DONE',mode,n,'recall',v['recall'],'fpr',v['fpr'],flush=True)
    outcome={m:summarize(r,m) for m,r in results.items()}
    report={'dataset':'InSDN 2020, CICFlowMeter CSVs: exploratory compatibility proxy',
      'archive_sha256':filehash(args.input),
      'frozen_v8_model_sha256':EXPECTED,
      'source_only_model':True,'no_retraining_or_threshold_update':True,
      'labels_not_used_to_choose_or_build_state_proxy':True,
      'cannot_reconstruct_native_zeek_conn_state':True,
      'must_not_count_as_verified_external_success':True,
      'proxy_definitions':{
        'reverse_packets':'TCP with FIN->SF; no backward packets->S0; RST->REJ; otherwise S1. RST and FIN are only approximate state clues. Every observed TCP flow has >=1 reverse packet.',
        'syn_no_ack':'Same except SYN present and no ACK/FIN->S0; mixes possible half-open and other traffic. Not equivalent to Zeek S0.'},
      'other_limitations':[
         'CICFlowMeter duration was converted from microseconds to seconds. Negative durations clipped to zero.',
         'Untrusted timestamps parsed with explicit mixed formats and day-first. Minute-only timestamps artificially collapse 1-second burst windows.',
         'Zeek orig_ip_bytes / resp_ip_bytes reconstructed approximately using CIC payload and header counters plus 20 bytes per packet.',
         'CIC protocol 0 is retained as unknown, never silently relabeled as TCP or ICMP.',
         'Normal_data.csv contains all normal-labelled flows; attack labels are in other two files (file/campaign confounding).',
         'No raw PCAP or true Zeek connection state here. This is a sensitivity stress test not valid native Zeek V9 external validation.',
         'All V8 weights and three-path V9 thresholds frozen; mappings pre-specified and both reported.'] ,
      'input_audit':audit,
      'results':outcome}
    Path(args.output).write_text(json.dumps(report,indent=2,default=str))
    print('FINISHED',args.output,flush=True)
    for mode,result in outcome.items():
        print(mode,'GLOBAL V9',result['methods']['v9_three_path_episodes'],
            'GLOBAL V8 direct',result['methods']['v8_direct'],flush=True)
if __name__=='__main__':main()
