#!/usr/bin/env python3
"""Score an unchanged combined IoT23+CIC stateless LightGBM on audited IoT-SFC.

Streams the exact deduplicated Zeek IoT-SFC partitions used by original V8/V9
and scores all source target records, NOT a favorable sample. Target labels
are removed before the frozen feature function is called. No target training.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CSV_HEADER=['ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p',
 'proto','service','duration','orig_bytes','resp_bytes','orig_pkts','resp_pkts',
 'orig_ip_bytes','resp_ip_bytes','conn_state','history','missed_bytes',
 'label','type_of_attack']
EXPECTED=(11547665,5829876,5717789)
COUNTS=('TP','FN','FP','TN')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def report(c):
    r={k:int(c.get(k,0)) for k in COUNTS}
    tp,fn,fp,tn=(r[k] for k in COUNTS)
    p=tp+fn;n=fp+tn
    rec=tp/p if p else None
    fpr=fp/n if n else None
    r.update(recall=rec,fpr=fpr,
             balanced_accuracy=(rec+1-fpr)/2 if p and n else None,
             precision=tp/(tp+fp) if tp+fp else None,
             positive_prediction_rate=(tp+fp)/(p+n) if p+n else None)
    return r


def add_counts(c,y,p):
    c['TP']+=int(np.sum((y==1)&p));c['FN']+=int(np.sum((y==1)&~p))
    c['FP']+=int(np.sum((y==0)&p));c['TN']+=int(np.sum((y==0)&~p))


def load_features(path):
    sp=importlib.util.spec_from_file_location('iot23_stateless_feature_code_iot_sfc',str(path))
    if sp is None or sp.loader is None:raise RuntimeError('Cannot load baseline feature code')
    mod=importlib.util.module_from_spec(sp);sys.modules[sp.name]=mod;sp.loader.exec_module(mod)
    if not callable(getattr(mod,'features',None)):
        raise RuntimeError('Missing original features()')
    return mod.features


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared-dir',required=True)
    ap.add_argument('--model',required=True)
    ap.add_argument('--baseline-code',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--batch-size',type=int,default=25000)
    ap.add_argument('--smoke-test',action='store_true',help='For synthetic unit tests only; never include results in paper')
    args=ap.parse_args()
    root=Path(args.prepared_dir).expanduser()
    if args.batch_size<100:raise ValueError('Batch size must be >=100')
    manifest_path=root/'preparation_manifest.json'
    if not manifest_path.is_file():raise FileNotFoundError(f'Missing audited IoT-SFC manifest {manifest_path}')
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('status')!='audit_pass' or manifest.get('duplicate_uid_64bit_digests')!=0:
        raise RuntimeError('IoT-SFC deduplication audit invalid or nonzero duplicate UID hashes')
    files=sorted((root/'hours').glob('*.csv.gz'))
    if not files:raise FileNotFoundError('IoT-SFC audited compressed partitions missing')
    M=Path(args.model).expanduser(); C=Path(args.baseline_code).expanduser()
    for p in [M,C]:
        if not p.is_file():raise FileNotFoundError(p)
    bundle=joblib.load(M)  # trusted local model artifact
    if bundle.get('threshold')!=.5 or not bundle.get('source_only'):
        raise RuntimeError('Wrong model bundle or threshold')
    if bundle.get('model')!='IoT23_Hakai_Muhstik_plus_CIC2017_Tuesday_stateless_LightGBM':
        raise RuntimeError('Expected the IoT+CIC conventional LightGBM')
    meta=bundle.get('training_provenance') or {}
    original_code_hash=(meta.get('training_source_hashes') or {}).get('baseline_code')
    if original_code_hash!=sha256(C):
        raise RuntimeError('Feature code hash differs from CIC training run')
    feat=load_features(C)
    needed=list(bundle['feature_columns'])
    global_c=collections.Counter()
    protocol=collections.defaultdict(collections.Counter)
    family=collections.defaultdict(collections.Counter)
    day=collections.defaultdict(collections.Counter)
    rows=0;attacks=0;benign=0;unknown=0;unknown_pred=0
    print(f'Evaluating {len(files)} audited IoT-SFC compressed partitions.',flush=True)
    for j,file in enumerate(files,1):
        with pd.read_csv(file,compression='gzip',dtype=str,
                         keep_default_na=False,chunksize=args.batch_size) as itr:
            for df in itr:
                if list(df.columns)!=CSV_HEADER:
                    raise RuntimeError(f'Unexpected schema in {file.name}: {list(df.columns)}')
                labs=df['label'].astype(str).to_numpy()
                is_pos=np.isin(labs,['1','1.0'])
                is_neg=np.isin(labs,['0','0.0'])
                if np.any(is_pos & is_neg):raise RuntimeError('Conflicting target labels')
                y=np.where(is_pos,1,np.where(is_neg,0,-1)).astype(np.int8)
                X=feat(df.drop(columns=['label','type_of_attack']))
                if list(X.columns)!=needed:raise RuntimeError('Target feature schema differs from source')
                if len(X)!=len(df):raise RuntimeError('Prediction population changed')
                score=bundle['estimator'].predict_proba(X,num_threads=1)[:,1]
                pred=score>.5
                valid=y>=0
                add_counts(global_c,y[valid],pred[valid])
                rows+=len(df);attacks+=int(np.sum(y==1));benign+=int(np.sum(y==0))
                unknown+=int(np.sum(~valid));unknown_pred+=int(np.sum(pred[~valid]))
                prot=df['proto'].astype(str).str.lower().to_numpy()
                for proto in np.unique(prot[valid]):
                    idx=valid & (prot==proto)
                    add_counts(protocol[str(proto)],y[idx],pred[idx])
                atk=df['type_of_attack'].astype(str).to_numpy()
                for fam in np.unique(atk[y==1]):
                    idx=(y==1)&(atk==fam)
                    add_counts(family[str(fam)],y[idx],pred[idx])
                t=pd.to_datetime(pd.to_numeric(df['ts'],errors='raise').to_numpy(),unit='s',utc=True)
                dates=t.strftime('%Y-%m-%d').to_numpy()
                for d in np.unique(dates[valid]):
                    idx=valid & (dates==d)
                    add_counts(day[str(d)],y[idx],pred[idx])
        if j%20==0 or j==len(files):
            print(f'IoT-SFC {j}/{len(files)} partitions; scored {rows:,} rows',flush=True)
    expected=int(manifest['conn_records_valid'])
    if rows!=expected:raise RuntimeError(f'SFC manifest row count mismatch {rows} != {expected}')
    if not args.smoke_test and (rows,attacks,benign)!=EXPECTED:
        raise RuntimeError(f'IoT-SFC population mismatch: {(rows,attacks,benign)} vs {EXPECTED}. '
                           'Do not compare different subsets to existing baseline/V9.')
    if not args.smoke_test and unknown!=0:raise RuntimeError('Unexpected unscored rows in audited IoT-SFC')
    if sum(global_c.values())!=attacks+benign:raise RuntimeError('Scored-count sum mismatch')
    result={
      'dataset':'IoT-SFC V3 audited deduplicated Zeek',
      'model':'IoT23_Hakai_Muhstik_plus_CIC2017_Tuesday_stateless_LightGBM',
      'model_sha256':sha256(M),
      'baseline_feature_code_sha256':sha256(C),
      'training_labels_byte_match_v8':meta.get('cic_labels_byte_identical_to_v8'),
      'input_manifest_sha256':sha256(manifest_path),
      'input_manifest_source_archive_md5':manifest.get('source_archive_md5',manifest.get('zip_md5')),
      'prepared_dir':str(root),
      'partitions':len(files),
      'counts':{'rows':rows,'malicious':attacks,'benign':benign,'unknown':unknown},
      'overall':report(global_c),
      'by_protocol':{k:report(c) for k,c in sorted(protocol.items())},
      'by_attack_family':{k:report(c) for k,c in sorted(family.items())},
      'by_day':{k:report(c) for k,c in sorted(day.items())},
      'unscored_unknown_predicted_positive':unknown_pred,
      'threshold':.5,
      'source_only_training':True,
      'target_training':False,
      'target_threshold_calibration':False,
      'smoke_test':bool(args.smoke_test),
      'notes':['Identical audited IoT-SFC deduplicated Zeek population expected as frozen V9.',
               'IoT-23 and CIC training labels are source-only. Target attack labels used for scoring only.',
               'Fixed original baseline 0.5 threshold and stateless feature code.',
               'CIC source label archive may not be byte-identical to original V8.',
               'IoT-SFC was inspected during Hybrid Detector development; not blind validation.']
    }
    dest=Path(args.output).expanduser();dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('RESULT:',json.dumps(result['overall'],indent=2),flush=True)
    print('SAVED:',dest,flush=True)

if __name__=='__main__':main()
