#!/usr/bin/env python3
"""Frozen 3-way comparison on four held-out Zeek-format target evaluations.

- IoT-23-only Hybrid Detector (scan and other specialists, credential inactive)
- Frozen original IoT-23+CIC Hybrid Detector
- Previously trained IoT-23+CIC stateless conventional LightGBM

Same sensor-only rows, same target ground truth, no fitting/threshold changes.
All datasets are retrospective/development evaluation, not blind validation.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, io, json, re, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

# Confirm counts against the original frozen V9 reference and abort on mismatch.
EXPECTED = {
    'ctu-idseval6': {'rows':286702,'malicious':174797,'benign':78742,'unknown':33163},
    'ton-iot': {'rows':2000000,'malicious':1761319,'benign':238681,'unknown':0},
    'mirai34': {'rows':23145,'malicious':21222,'benign':1923,'unknown':0},
    'hideandseek': {'rows':1008748,'malicious':539473,'benign':469275,'unknown':0},
}
EXPECTED_DUAL_CM = {
    'ctu-idseval6': {'TP':164094,'FN':10703,'FP':620,'TN':78122},
    'ton-iot': {'TP':1730469,'FN':30850,'FP':768,'TN':237913},
    'mirai34': {'TP':20819,'FN':403,'FP':65,'TN':1858},
    'hideandseek': {'TP':539438,'FN':35,'FP':43645,'TN':425630},
}
EXPECTED_SHA = {
    'iot': 'c0e2276a213a72099b36f8baf682ccb6869758d68a15aa74a61fc87237a3c3a2',
    'dual': '735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675',
    'stateless': 'a7711528f1921623f71a7f525b93ac46d204493fb3861ad22980f5542bf43681',
    'features': 'e466ea6c7302324102db7e121e45f4b0eebd2256e320156a1c505b7b761f241a',
}
TON_FILES = ['Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_1.csv',
             'Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_10.csv']
TON_COLS=['ts','src_ip','src_port','dst_ip','dst_port','proto','service','duration',
          'src_bytes','dst_bytes','conn_state','missed_bytes','src_pkts',
          'src_ip_bytes','dst_pkts','dst_ip_bytes','label','type']
TON_RENAME={'src_ip':'id.orig_h','src_port':'id.orig_p','dst_ip':'id.resp_h',
            'dst_port':'id.resp_p','src_bytes':'orig_bytes','dst_bytes':'resp_bytes',
            'src_pkts':'orig_pkts','dst_pkts':'resp_pkts','src_ip_bytes':'orig_ip_bytes',
            'dst_ip_bytes':'resp_ip_bytes'}
CM_KEYS=('TP','FN','FP','TN')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def metric(d):
    x={k:int(d.get(k,0)) for k in CM_KEYS}
    tp,fn,fp,tn=[x[k] for k in CM_KEYS]
    r=tp/(tp+fn) if tp+fn else None
    f=fp/(fp+tn) if fp+tn else None
    x.update(recall=r,fpr=f,
             balanced_accuracy=(r+1-f)/2 if r is not None and f is not None else None,
             precision=tp/(tp+fp) if tp+fp else None,
             positive_prediction_rate=(tp+fp)/(tp+fn+fp+tn) if tp+fn+fp+tn else None)
    return x


def add_cm(c,y,p):
    y=np.asarray(y,np.int8);p=np.asarray(p,bool)
    c['TP']+=int(((y==1)&p).sum());c['FN']+=int(((y==1)&~p).sum())
    c['FP']+=int(((y==0)&p).sum());c['TN']+=int(((y==0)&~p).sum())


def load_feature_function(file):
    spec=importlib.util.spec_from_file_location('source_stateless_lightgbm_features_four',str(file))
    if spec is None or spec.loader is None:raise RuntimeError('Cannot load baseline feature module')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    fn=getattr(m,'features',None)
    if not callable(fn):raise RuntimeError('Expected features(df) in conventional LightGBM source')
    return fn


def get_lab(label):
    s=str(label).strip().lower()
    if s in ('malicious','1','1.0'):return 1
    if s in ('benign','0','0.0'):return 0
    return -1


def convert_labels(series):
    s=series.astype(str).str.strip().str.lower()
    y=np.full(len(s),-1,dtype=np.int8)
    y[s.isin(['malicious','1','1.0']).to_numpy()]=1
    y[s.isin(['benign','0','0.0']).to_numpy()]=0
    return y


def iter_df_bins(df,label,attack):
    """Stable full-capture chronological 10-minute bins (original V9 convention)."""
    ts=pd.to_numeric(df.ts,errors='raise').to_numpy(np.float64)
    if not np.isfinite(ts).all():raise RuntimeError('Nonfinite Zeek timestamp')
    idx=np.argsort(ts,kind='stable')
    bins=(ts[idx]//600).astype(np.int64)
    edges=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1,len(idx)]
    y=np.asarray(label,np.int8);a=np.asarray(attack,str)
    for lo,hi in zip(edges[:-1],edges[1:]):
        indices=idx[lo:hi]
        yield df.iloc[indices],y[indices],a[indices]


def iter_ctu(path):
    """Six independent, reset Zeek captures, exactly as original V9 CTU run."""
    from evaluate_v5 import read_zeek
    with zipfile.ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if n.startswith('zeek/') and n.endswith('.conn-labeled.log'))
        if len(names)!=6:raise RuntimeError(f'CTU-IDSEVAL-6 requires exactly 6 native Zeek files, got {names}')
        for name in names:
            print('CTU CAPTURE',name,flush=True)
            df=read_zeek(z.read(name))
            if not all(k in df.columns for k in ('label','detailedlabel','uid','ts')):
                raise RuntimeError(f'Missing fields in CTU capture {name}')
            if df.uid.duplicated().any():raise RuntimeError(f'Duplicate Zeek uid within {name}')
            y=convert_labels(df['label'])
            a=df['detailedlabel'].astype(str).to_numpy()
            capture=name.split('/')[-1].removesuffix('.conn-labeled.log')
            yield ('start',capture,None,None,None)
            for block in iter_df_bins(df,y,a):yield ('block',capture,*block)
            yield ('end',capture,None,None,None)


def iter_ton(path,strict=True):
    """Original V9 ToN protocol: 2 named CSVs, preserve continuous evaluator state."""
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist())
        for n in TON_FILES:
            if n not in names:raise RuntimeError('ToN ZIP missing original member '+n)
        yield ('start','ton-iot',None,None,None)
        for n in TON_FILES:
            print('ToN-ZENODO',n,flush=True)
            carry=None;rows=0
            with z.open(n) as fh:
                for raw in pd.read_csv(fh,usecols=TON_COLS,chunksize=75000,low_memory=False):
                    if not raw['label'].isin([0,1]).all():raise RuntimeError('ToN invalid labels')
                    ts=pd.to_numeric(raw.ts,errors='raise').to_numpy(float)
                    if not np.isfinite(ts).all() or np.any(np.diff(ts)<0):
                        raise RuntimeError('ToN original timestamps not sorted')
                    rows+=len(raw)
                    df=raw.rename(columns=TON_RENAME)
                    df['uid']='-';df['history']='-'
                    if carry is not None:
                        df=pd.concat([carry,df],ignore_index=True)
                        carry=None
                    b=(pd.to_numeric(df.ts).to_numpy(float)//600).astype(np.int64)
                    edges=np.r_[0,np.flatnonzero(np.diff(b)!=0)+1,len(b)]
                    for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                        part=df.iloc[lo:hi]
                        if j==len(edges)-2:
                            carry=part.copy()
                        else:
                            yy=pd.to_numeric(part.label,errors='raise').to_numpy(np.int8)
                            yield ('block','ton-iot',part,yy,part.type.astype(str).to_numpy())
            if carry is not None:
                yy=pd.to_numeric(carry.label,errors='raise').to_numpy(np.int8)
                yield ('block','ton-iot',carry,yy,carry.type.astype(str).to_numpy())
            if strict and rows!=1000000:raise RuntimeError(f'ToN {n}: {rows} rows, expected 1,000,000')
        yield ('end','ton-iot',None,None,None)


def open_iot_labeled(path):
    path=Path(path)
    if path.suffix.lower()=='.gz':
        import gzip
        return gzip.open(path,'rt',encoding='utf-8',errors='replace')
    return path.open('r',encoding='utf-8',errors='replace')


def iter_iot_labeled(path,name):
    """Replay a native IoT-23 labeled conn.log in stable chronological order.

    Some published IoT-23 Zeek connection logs are NOT ordered by ``ts``.
    A monotonicity assumption in the first kit rejected Mirai at line 62.

    Use a local scratch SQLite database for an external, stable sort by the
    original timestamp, breaking ties by the original file row number. This
    preserves the unchanged V9 10-minute-bin processing semantics without
    reading all of the (potentially million-row) Hide-and-Seek capture into RAM.

    Labels are stored separately and passed ONLY to metrics; raw sensor columns
    alone are provided to the models, as in the original experiment. No model
    training, features, calibration or thresholds are modified.
    """
    import math, os, sqlite3, tempfile
    cols=None;n=0;out_of_order=0;last_ts=None
    expected_header=['ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p','proto',
                     'service','duration','orig_bytes','resp_bytes','conn_state',
                     'local_orig','local_resp','missed_bytes','history','orig_pkts',
                     'orig_ip_bytes','resp_pkts','resp_ip_bytes']
    yield ('start',name,None,None,None)
    with tempfile.TemporaryDirectory(prefix=f'{name}_zeek_order_') as td:
        db=sqlite3.connect(str(Path(td)/'events.sqlite3'))
        try:
            # This is disposable scratch space, never the source or a model file.
            db.execute('PRAGMA journal_mode=OFF')
            db.execute('PRAGMA synchronous=OFF')
            db.execute('CREATE TABLE flows (seq INTEGER PRIMARY KEY, ts REAL NOT NULL, '
                       'timebin INTEGER NOT NULL, zeek TEXT NOT NULL, label INTEGER NOT NULL, '
                       'family TEXT NOT NULL)')
            pending=[]
            with open_iot_labeled(path) as fh:
                for number,line in enumerate(fh,1):
                    if line.startswith('#fields\t'):
                        fields=line.rstrip('\r\n').split('\t')[1:21]
                        if fields!=expected_header:
                            raise RuntimeError(f'{name}: unsupported Zeek #fields line {number}: {fields}')
                        cols=fields
                        continue
                    if line.startswith('#') or not line.strip():continue
                    if cols is None:raise RuntimeError(f'{name}: #fields header missing')
                    cells=line.rstrip('\r\n').split('\t')
                    if len(cells)==21:
                        trail=re.split(r'\s{2,}',cells[-1].strip())
                        if len(trail)<3:trail=cells[-1].split()
                        if len(trail)<3:
                            raise RuntimeError(f'{name}: malformed label tail line {number}: {cells[-1][:140]}')
                        detail=trail[2];label=trail[1]
                    elif len(cells)>=23:
                        label=cells[21].strip();detail=cells[22].strip()
                    else:
                        raise RuntimeError(f'{name}: record has {len(cells)} tab columns at line {number}; expected 21 or >=23')
                    try:t=float(cells[0])
                    except ValueError as e:raise RuntimeError(f'{name}: bad timestamp line {number}') from e
                    if not math.isfinite(t):raise RuntimeError(f'{name}: nonfinite timestamp line {number}')
                    if last_ts is not None and t<last_ts:out_of_order+=1
                    last_ts=t
                    # seq preserves original row order among equal-time records.
                    pending.append((n,t,int(t//600),json.dumps(cells[:20],ensure_ascii=False,separators=(',',':')),
                                    int(get_lab(label)),str(detail)))
                    n+=1
                    if len(pending)>=10000:
                        db.executemany('INSERT INTO flows VALUES (?,?,?,?,?,?)',pending)
                        pending=[]
                        if n%250000<10000:
                            print(f'{name} staged {n:,} Zeek flows for chronological replay',flush=True)
                if pending:db.executemany('INSERT INTO flows VALUES (?,?,?,?,?,?)',pending)
            db.commit()
            if n==0:raise RuntimeError(f'{name}: no Zeek records parsed')
            print(f'{name}: {n:,} rows, {out_of_order:,} timestamp inversions in source file; '
                  'stable chronological replay',flush=True)
            db.execute('CREATE INDEX idx_time_order ON flows(ts,seq)')
            db.commit()
            last_bin=None;buffer=[];yy=[];families=[]
            for b,row_json,lab,detail in db.execute(
                    'SELECT timebin,zeek,label,family FROM flows ORDER BY ts ASC, seq ASC'):
                if last_bin is not None and b!=last_bin:
                    yield ('block',name,pd.DataFrame(buffer,columns=cols),
                           np.asarray(yy,np.int8),np.asarray(families,str))
                    buffer=[];yy=[];families=[]
                if last_bin is not None and b<last_bin:
                    raise RuntimeError(f'{name}: timestamp sorting failed; descending bin')
                last_bin=b
                buffer.append(json.loads(row_json));yy.append(int(lab));families.append(detail)
            if buffer:
                yield ('block',name,pd.DataFrame(buffer,columns=cols),
                       np.asarray(yy,np.int8),np.asarray(families,str))
        finally:
            db.close()
    print(f'{name} native IoT-23 Zeek records {n:,}; chronological replay finished',flush=True)
    yield ('end',name,None,None,None)


class LiveModels:
    def __init__(self,args):
        original=Path(args.original).expanduser().resolve()
        if not (original/'v9/evidence_guard.py').is_file():raise FileNotFoundError(original)
        sys.path.insert(0,str(original))
        sys.path.insert(0,str(original/'V8_CrossNetwork_Behavioral_IDS/core'))
        sys.path.insert(0,str(Path(args.iot_head_module).expanduser().resolve()))
        from iot_only_heads import AlwaysBenignCredential
        from v9.evidence_guard import make_v9_evaluator,finish_v9
        from v8_representation import FEATURES
        from adaptive_repr import SIGNALS
        self.make_evaluator=make_v9_evaluator
        self.finish_evaluator=finish_v9
        self.signal_names=list(SIGNALS)
        feature_module=Path(args.baseline_code).expanduser()
        files={'iot':Path(args.iot_model).expanduser(),'dual':Path(args.dual_model).expanduser(),
               'stateless':Path(args.stateless_model).expanduser(),'features':feature_module}
        for k,p in files.items():
            if not p.is_file():raise FileNotFoundError(f'Missing {k}: {p}')
            hash_value=sha256(p)
            if not args.smoke_test and hash_value!=EXPECTED_SHA[k]:
                raise RuntimeError(f'{k} SHA-256 mismatch: {hash_value} expected {EXPECTED_SHA[k]}')
            print('VALIDATED',k,str(p),hash_value,flush=True)
        self.hashes={k:sha256(p) for k,p in files.items()}
        self.iot=joblib.load(files['iot'])
        self.dual=joblib.load(files['dual'])
        self.stateless=joblib.load(files['stateless'])
        for label,bundle in [('iot',self.iot),('dual',self.dual)]:
            if bundle.get('version')!='8.0.0-multiscale-episodes' or bundle.get('features')!=list(FEATURES):
                raise RuntimeError(f'{label}: wrong Hybrid Detector schema')
            if tuple(bundle.get('model_heads',{}))!=('scan','credential','other'):
                raise RuntimeError(f'{label}: wrong specialist heads')
            if not bundle.get('source_only') or bundle.get('thresholds') is None:
                raise RuntimeError(f'{label}: unexpected model provenance')
        if not isinstance(self.iot['model_heads']['credential'],AlwaysBenignCredential):
            raise RuntimeError('IoT-only model has trained credential specialist; not valid ablation')
        if self.stateless.get('model')!='IoT23_Hakai_Muhstik_plus_CIC2017_Tuesday_stateless_LightGBM':
            raise RuntimeError('Wrong stateless training model')
        if self.stateless.get('threshold')!=.5 or not self.stateless.get('source_only'):
            raise RuntimeError('Stateless source-only or threshold mismatch')
        if not args.smoke_test:
            recorded=self.stateless.get('training_provenance',{}).get('training_source_hashes',{}).get('baseline_code')
            if recorded!=self.hashes['features']:
                raise RuntimeError('Conventional features() code hash differs from training')
        self.feature_fn=load_feature_function(feature_module)
        self.stateless_feature_names=list(self.stateless['feature_columns'])
        self.batch_size=args.batch_size
        self.chunk_size=args.chunk_size

    def new_capture(self):
        return {'iot':self.make_evaluator(self.iot,self.chunk_size),
                'dual':self.make_evaluator(self.dual,self.chunk_size),
                'stateless_cm':collections.Counter(),
                'stateless_proto':collections.defaultdict(collections.Counter),
                'counts':collections.Counter(),
                'rows':0,'last_ts':None,'last_bin':None,'bins':0,'unknown_alerts':0}

    def score_bin(self,cap,df,y,attacks):
        if len(df)==0:return
        if len(df)!=len(y) or len(df)!=len(attacks):raise RuntimeError('Labels and sensors have different rows')
        # Keep sensor-only columns; target label, family, and metadata excluded.
        if set(self.signal_names)-set(df.columns):
            raise RuntimeError('Missing original Zeek sensor fields: '+str(sorted(set(self.signal_names)-set(df.columns))))
        signal=df[self.signal_names].copy()
        ts=pd.to_numeric(signal.ts,errors='raise').to_numpy(np.float64)
        if not np.isfinite(ts).all():raise RuntimeError('Invalid timestamp')
        if len(np.unique((ts//600).astype(np.int64)))!=1:raise RuntimeError('Not a single ten-minute bin')
        if cap['last_bin'] is not None and (ts//600)[0]<cap['last_bin']:
            raise RuntimeError('Time inversion between batches')
        cap['last_bin']=int(ts[0]//600)
        # Original V9 sorts inside evaluator.process, not in stateless features.
        cap['iot'].process(signal,y,attacks)
        cap['dual'].process(signal,y,attacks)
        # Connection-level LightGBM sees exactly its original sensor features.
        for lo in range(0,len(signal),self.batch_size):
            chunk=signal.iloc[lo:lo+self.batch_size]
            X=self.feature_fn(chunk)
            if list(X.columns)!=self.stateless_feature_names:raise RuntimeError('Stateless feature order mismatch')
            score=self.stateless['estimator'].predict_proba(X,num_threads=1)[:,1]
            if not np.isfinite(score).all():raise RuntimeError('Non-finite stateless probabilities')
            flags=score>.5
            labels=y[lo:lo+len(chunk)]
            valid=labels>=0
            add_cm(cap['stateless_cm'],labels[valid],flags[valid])
            cap['unknown_alerts']+=int(flags[~valid].sum())
            proto=chunk.proto.astype(str).str.lower().to_numpy()
            for p in np.unique(proto[valid]):
                j=valid&(proto==p)
                add_cm(cap['stateless_proto'][str(p)],labels[j],flags[j])
        cap['counts']['rows']+=len(y)
        cap['counts']['malicious']+=int((y==1).sum())
        cap['counts']['benign']+=int((y==0).sum())
        cap['counts']['unknown']+=int((y<0).sum())
        cap['bins']+=1

    def end_capture(self,cap):
        first=self.finish_evaluator(cap['iot'])
        second=self.finish_evaluator(cap['dual'])
        for key in EXPECTED['ctu-idseval6']:
            if first['counts'].get(key,0)!=cap['counts'][key] or second['counts'].get(key,0)!=cap['counts'][key]:
                raise RuntimeError('V9 and conventional population mismatch '+key)
        return {'counts':dict(cap['counts']),
                'iot_only':first,
                'dual_source':second,
                'combined_lightgbm':{'overall':metric(cap['stateless_cm']),
                   'by_protocol':{k:metric(v) for k,v in cap['stateless_proto'].items()},
                   'unknown_alerts':cap['unknown_alerts']}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=tuple(EXPECTED))
    p.add_argument('--input',required=True)
    p.add_argument('--iot-model',required=True)
    p.add_argument('--dual-model',required=True)
    p.add_argument('--stateless-model',required=True)
    p.add_argument('--baseline-code',required=True)
    p.add_argument('--original',required=True)
    p.add_argument('--iot-head-module',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--chunk-size',type=int,default=10000)
    p.add_argument('--batch-size',type=int,default=25000)
    p.add_argument('--smoke-test',action='store_true',help='Only synthetic-test mode; never use for research results')
    args=p.parse_args()
    if args.chunk_size<100 or args.batch_size<100:raise ValueError('Invalid chunk size')
    inp=Path(args.input).expanduser()
    if not inp.is_file():raise FileNotFoundError(inp)
    models=LiveModels(args)
    if args.dataset=='ctu-idseval6':it=iter_ctu(inp)
    elif args.dataset=='ton-iot':it=iter_ton(inp,strict=not args.smoke_test)
    elif args.dataset=='mirai34':it=iter_iot_labeled(inp,'mirai34')
    else:it=iter_iot_labeled(inp,'hideandseek')
    cap=None;all_ctu=collections.Counter();all_ionly=collections.Counter();all_dual=collections.Counter();all_stateless=collections.Counter()
    all_counts=collections.Counter();details={};last_name=None
    for event,name,df,y,attacks in it:
        if event=='start':
            if cap is not None:raise RuntimeError('Capture overlap')
            cap=models.new_capture();last_name=name
        elif event=='block':
            if cap is None or name!=last_name:raise RuntimeError('Invalid capture stream')
            models.score_bin(cap,df,y,attacks)
        elif event=='end':
            if cap is None or name!=last_name:raise RuntimeError('Invalid capture close')
            result=models.end_capture(cap)
            details[name]=result
            all_counts.update(result['counts'])
            for k,group in [('iot_only',all_ionly),('dual_source',all_dual)]:
                cm=result[k]['methods']['v9_three_path_episodes']
                group.update({x:cm[x] for x in CM_KEYS})
            all_stateless.update({k:result['combined_lightgbm']['overall'][k] for k in CM_KEYS})
            print('COMPLETED',name,'rows',cap['counts']['rows'],'IoT-only',metric(result['iot_only']['methods']['v9_three_path_episodes']),
                  'Dual',metric(result['dual_source']['methods']['v9_three_path_episodes']),flush=True)
            cap=None;last_name=None
        else:raise RuntimeError('Unknown stream event')
    if cap is not None:raise RuntimeError('Unclosed capture')
    got={k:int(all_counts[k]) for k in EXPECTED[args.dataset]}
    if not args.smoke_test and got!=EXPECTED[args.dataset]:
        raise RuntimeError(f'NOT comparable: target count mismatch {got} != {EXPECTED[args.dataset]}')
    final_dual={k:int(all_dual[k]) for k in CM_KEYS}
    if not args.smoke_test and final_dual!=EXPECTED_DUAL_CM[args.dataset]:
        raise RuntimeError(f'Original dual-source V9 did NOT reproduce saved results: {final_dual} != {EXPECTED_DUAL_CM[args.dataset]}. '
                           'Investigate source order and evaluation before using IoT-only comparisons.')
    result={'dataset':args.dataset,
            'experiment':'frozen IoT-only hybrid vs frozen IoT+CIC hybrid vs frozen combined-source stateless LightGBM',
            'input_path':str(inp),'input_sha256':sha256(inp),
            'model_sha256':models.hashes,
            'counts':got,
            'models':{'iot_only_hybrid':metric(all_ionly),'original_dual_source_hybrid':metric(all_dual),
                      'combined_source_stateless_lightgbm':metric(all_stateless)},
            'dual_source_original_results_reproduced':not args.smoke_test,
            'by_capture':details,
            'evaluation_protocol':{'thresholds_unchanged':True,'model_training':False,'target_threshold_calibration':False,
                                  'labels_excluded_from_features':True,
                                  'ctu_captures_independently_reset':True if args.dataset=='ctu-idseval6' else None,
                                  'ton_capture_continuous':True if args.dataset=='ton-iot' else None},
            'caveats':['Retrospective: target datasets were inspected during Hybrid Detector development.',
                       'IoT-only credential specialist is inactive because IoT-23 supplies zero credential-positive examples.',
                       'Removing CIC changes source-domain sampling and calibration, not only row counts.',
                       'CIC labels archive for combined LightGBM differs from original dual-source Hybrid source-recorded hash.',
                       'Flow-weighted recall overrepresenting long attack sessions is possible; evaluate TCP-specific false-positive rates.',
                       'IoT-23 Mirai and Hide-and-Seek are within-family holdouts, not independent external-network sources.']}
    out=Path(args.output).expanduser();out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print('FINAL',args.dataset,json.dumps(result['models'],indent=2),flush=True)
    print('RESULT FILE',out,flush=True)

if __name__=='__main__':main()
