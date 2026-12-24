#!/usr/bin/env python3
"""Score the *existing*, frozen IoT23+CIC conventional LightGBM on CTU-SME-11.

No training, parameter fitting, threshold selection, or target-feature calibration.
Native Zeek .labeled files are consumed without extracting archive members.
The same seven files and ground-truth mapping as the original V8/V9 CTU loader
are used; unknown traffic is scored but excluded from confusion matrices.
"""
from __future__ import annotations
import argparse, collections, contextlib, hashlib, importlib.util, io, json, re, sys, tarfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

EXPECTED_MODEL_SHA256 = 'a7711528f1921623f71a7f525b93ac46d204493fb3861ad22980f5542bf43681'
EXPECTED_FEATURE_SHA256 = 'e466ea6c7302324102db7e121e45f4b0eebd2256e320156a1c505b7b761f241a'
EXPECTED_DAYS = {f'2023-02-{d:02d}': c for d,c in zip(range(20,27),
                            [13899,66326,35672,19455,28904,17919,2365])}
EXPECTED = {'rows':184540,'malicious':2038,'benign':173108,'unknown':9394}
MODEL_NAME = 'IoT23_Hakai_Muhstik_plus_CIC2017_Tuesday_stateless_LightGBM'
REQUIRED = ['ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p','proto',
            'service','duration','orig_bytes','resp_bytes','conn_state','history',
            'missed_bytes','orig_pkts','orig_ip_bytes','resp_pkts','resp_ip_bytes',
            'label','detailedlabel']
KEYS=('TP','FN','FP','TN')
DAY_RE=re.compile(r'(?:^|/)(2023-02-2[0-6])/zeek/conn\.log\.labeled$',re.I)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def metric(c):
    a={k:int(c.get(k,0)) for k in KEYS}
    tp,fn,fp,tn=map(a.get,KEYS)
    positives=tp+fn;negatives=fp+tn
    r=tp/positives if positives else None
    f=fp/negatives if negatives else None
    a.update(recall=r,fpr=f,
             balanced_accuracy=(r+1-f)/2 if r is not None and f is not None else None,
             precision=tp/(tp+fp) if tp+fp else None,
             positive_prediction_rate=(tp+fp)/(positives+negatives) if positives+negatives else None)
    return a


def update(c,y,p):
    c['TP']+=int(np.count_nonzero((y==1)&p))
    c['FN']+=int(np.count_nonzero((y==1)&(~p)))
    c['FP']+=int(np.count_nonzero((y==0)&p))
    c['TN']+=int(np.count_nonzero((y==0)&(~p)))


def load_features(path):
    spec=importlib.util.spec_from_file_location('original_iot23_baseline_ctu_sme11',str(path))
    if spec is None or spec.loader is None:raise RuntimeError('Cannot load original baseline feature code')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    features=getattr(mod,'features',None)
    if not callable(features):raise RuntimeError('Original baseline missing features()')
    return features


class Source:
    """Supports exactly the labeled Zeek originals in ZIP, tar(.bz2), or directory."""
    def __init__(self,path):
        self.path=Path(path).expanduser()
        self.archive=None;self.kind='directory' if self.path.is_dir() else None
        if self.kind is None:
            if not self.path.is_file():raise FileNotFoundError(self.path)
            if zipfile.is_zipfile(self.path):
                self.kind='zip';self.archive=zipfile.ZipFile(self.path)
            elif tarfile.is_tarfile(self.path):
                self.kind='tar';self.archive=tarfile.open(self.path,mode='r:*')
            else:raise ValueError('Source must be ZIP, tar/tar.bz2, or extracted directory')
        if self.kind=='zip':
            members=[(n,n) for n in self.archive.namelist() if not n.endswith('/')]
        elif self.kind=='tar':
            members=[(m.name,m) for m in self.archive.getmembers() if m.isfile()]
        else:
            members=[(p.relative_to(self.path).as_posix(),p) for p in self.path.rglob('conn.log.labeled')]
        chosen={}
        for name,obj in members:
            # The directory may itself start directly at a daily folder.
            norm=name.replace('\\','/')
            match=DAY_RE.search(norm)
            if not match:continue
            day=match.group(1)
            if day in chosen:
                raise RuntimeError(f'Duplicate CTU-SME-11 daily file for {day}: {name} and {chosen[day][0]}')
            chosen[day]=(name,obj)
        if set(chosen)!=set(EXPECTED_DAYS):
            raise RuntimeError(f'Expected seven CTU-SME-11 native Zeek daily logs. '
                               f'Found {sorted(chosen)}; missing {sorted(set(EXPECTED_DAYS)-set(chosen))}. '
                               'Supply the original archive or extracted CTU-SME-11 tree.')
        self.days=chosen

    def open(self,day):
        name,obj=self.days[day]
        if self.kind=='zip':return self.archive.open(obj,'r')
        if self.kind=='tar':
            stream=self.archive.extractfile(obj)
            if stream is None:raise ValueError(f'Cannot read {name}')
            return stream
        return open(obj,'rb')

    def close(self):
        if self.archive is not None:self.archive.close()


def data_rows(binary,member,batch_size):
    """Uses the *same* Zeek TSV labels as the frozen V9 CTU loader."""
    with io.TextIOWrapper(binary,encoding='utf-8',errors='replace',newline='') as stream:
        header=None
        for lineno,line in enumerate(stream,1):
            if line.startswith('#fields\t'):
                header=line.rstrip('\r\n').split('\t')[1:]
                break
            if line and not line.startswith('#'):
                raise RuntimeError(f'{member}: unexpected data before Zeek #fields at line {lineno}')
        if header is None:raise RuntimeError(f'{member}: missing Zeek #fields header')
        absent=set(REQUIRED)-set(header)
        if absent:raise RuntimeError(f'{member}: expected Zeek columns missing: {sorted(absent)}')
        if len(header)!=len(set(header)):raise RuntimeError(f'{member}: duplicate field names')
        for chunk in pd.read_csv(stream,sep='\t',names=header,comment='#',dtype=str,
                                 keep_default_na=False,chunksize=batch_size):
            if chunk.isna().any().any():
                raise RuntimeError(f'{member}: malformed TSV or unexpected empty columns')
            yield chunk


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,help='Original CTU-SME-11 archive (.tar.bz2/.zip) or extracted tree')
    p.add_argument('--model',required=True,help='Previously trained IoT+CIC model; never retrains')
    p.add_argument('--baseline-code',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--batch-size',type=int,default=20000)
    p.add_argument('--smoke-test',action='store_true',help='Only for synthetic developer checks; omit for real results')
    a=p.parse_args()
    if a.batch_size<100:raise ValueError('Batch size must be at least 100')
    model_path=Path(a.model).expanduser();feature_path=Path(a.baseline_code).expanduser()
    for src in (model_path,feature_path):
        if not src.is_file():raise FileNotFoundError(src)
    model_hash=sha256(model_path);code_hash=sha256(feature_path)
    if not a.smoke_test:
        if model_hash!=EXPECTED_MODEL_SHA256:
            raise RuntimeError(f'Model SHA-256 differs from IoT-SFC experiment: {model_hash}. '
                               f'Expected {EXPECTED_MODEL_SHA256}. No retraining allowed.')
        if code_hash!=EXPECTED_FEATURE_SHA256:
            raise RuntimeError(f'Original stateless feature code differs: {code_hash}')
    bundle=joblib.load(model_path)  # trusted local user-trained model only
    if bundle.get('model')!=MODEL_NAME or bundle.get('threshold')!=.5 or bundle.get('source_only') is not True:
        raise RuntimeError('Unexpected model bundle, threshold, or training provenance')
    audit=bundle.get('training_provenance') or {}
    if not a.smoke_test and (audit.get('training_source_hashes') or {}).get('baseline_code')!=code_hash:
        raise RuntimeError('Inference feature code differs from model training feature code')
    features=load_features(feature_path)
    source=Source(a.input)
    all_cm=collections.Counter()
    protocols=collections.defaultdict(collections.Counter)
    families=collections.defaultdict(collections.Counter)
    daily=collections.defaultdict(collections.Counter)
    counts=collections.Counter()
    perday={};seen_uids=set();unknown_pos=0;date_disagreements=collections.Counter();time_ranges={}
    try:
        for day in sorted(source.days):
            member=source.days[day][0]
            day_n=0;day_c=collections.Counter();first_ts=None;last_ts=None
            print(f'CTU-SME-11: scoring {day}: {member}',flush=True)
            with source.open(day) as stream:
                for df in data_rows(stream,member,a.batch_size):
                    # Native labels are held OUTSIDE feature generation.
                    original_y=df['label'].astype(str).str.strip().str.lower().to_numpy()
                    malicious=original_y=='malicious';benign=original_y=='benign'
                    y=np.full(len(df),-1,dtype=np.int8)
                    y[malicious]=1;y[benign]=0
                    uids=df['uid'].astype(str).to_numpy()
                    if np.any(pd.isna(uids)) or np.any(uids==''):
                        raise RuntimeError(f'{member}: missing Zeek UIDs')
                    if len(np.unique(uids))!=len(uids):
                        raise RuntimeError(f'{member}: duplicate UID inside a batch')
                    if not seen_uids.isdisjoint(uids):
                        raise RuntimeError(f'{member}: repeated UID across batches or days')
                    seen_uids.update(uids)
                    # Enforce day alignment from native timestamp values.
                    timestamp=pd.to_numeric(df['ts'],errors='coerce').to_numpy(dtype=float)
                    if not np.isfinite(timestamp).all():raise RuntimeError(f'{member}: bad Zeek ts')
                    # Capture dates are labels for the archive members; any UTC
                    # day-boundary differences are audited, not silently dropped.
                    dates=np.asarray(pd.to_datetime(timestamp,unit='s',utc=True).strftime('%Y-%m-%d'))
                    date_disagreements[day]+=int(np.count_nonzero(dates!=day))
                    vmin=float(np.min(timestamp));vmax=float(np.max(timestamp))
                    first_ts=vmin if first_ts is None else min(first_ts,vmin)
                    last_ts=vmax if last_ts is None else max(last_ts,vmax)
                    X=features(df.drop(columns=['label','detailedlabel']))
                    if len(X)!=len(df) or list(X.columns)!=list(bundle['feature_columns']):
                        raise RuntimeError('Feature population/column order mismatch with trained LightGBM')
                    prob=bundle['estimator'].predict_proba(X,num_threads=1)[:,1]
                    if not np.isfinite(prob).all():raise RuntimeError('Non-finite probabilities')
                    pred=prob>.5  # Same fixed policy as IoT-SFC scorer
                    valid=y>=0
                    update(all_cm,y[valid],pred[valid]);update(day_c,y[valid],pred[valid])
                    update(daily[day],y[valid],pred[valid])
                    proto=df['proto'].astype(str).str.lower().to_numpy()
                    for name in np.unique(proto[valid]):
                        ii=valid&(proto==name)
                        update(protocols[str(name)],y[ii],pred[ii])
                    family=df['detailedlabel'].astype(str).to_numpy()
                    for name in np.unique(family[malicious]):
                        ii=malicious&(family==name)
                        update(families[str(name)],y[ii],pred[ii])
                    day_n+=len(df)
                    counts['rows']+=len(df)
                    counts['malicious']+=int(malicious.sum())
                    counts['benign']+=int(benign.sum())
                    counts['unknown']+=int((~valid).sum())
                    unknown_pos+=int(pred[~valid].sum())
            perday[day]=day_n
            time_ranges[day]=[first_ts,last_ts]
            if not a.smoke_test and day_n!=EXPECTED_DAYS[day]:
                raise RuntimeError(f'{day}: population differs from original V9. Got {day_n}, expected {EXPECTED_DAYS[day]}')
            print(f'  {day_n:,} rows; cumulative {counts["rows"]:,}',flush=True)
    finally:
        source.close()
    got={k:int(counts[k]) for k in EXPECTED}
    if not a.smoke_test and got!=EXPECTED:
        raise RuntimeError(f'Class population differs from frozen V9: got {got}, expected {EXPECTED}')
    if len(seen_uids)!=counts['rows']:
        raise RuntimeError('Zeek UID integrity/count mismatch')
    if sum(all_cm.values())!=counts['malicious']+counts['benign']:
        raise RuntimeError('Confusion matrix does not reconcile with labels')
    result={
        'dataset':'CTU-SME-11 / Experiment-VM-Microsoft-Windows7AD-1',
        'model':MODEL_NAME,'model_sha256':model_hash,
        'feature_code_sha256':code_hash,'threshold':.5,
        'training_source_only':True,'target_training':False,'target_calibration':False,
        'input':{'path':str(Path(a.input).expanduser()),
                 'type':source.kind,
                 'archive_sha256':sha256(Path(a.input).expanduser()) if source.kind!='directory' else None,
                 'daily_file_names':{d:source.days[d][0] for d in source.days},
                 'daily_connection_counts':perday,
                 'utc_day_mismatch_counts':dict(date_disagreements),
                 'zeek_timestamp_range_by_member':time_ranges},
        'counts':got,'overall':metric(all_cm),
        'by_protocol':{k:metric(v) for k,v in sorted(protocols.items())},
        'by_attack_family':{k:metric(v) for k,v in sorted(families.items())},
        'by_day':{k:metric(v) for k,v in sorted(daily.items())},
        'unknown_background_predicted_positive':unknown_pos,
        'training_labels_byte_identical_to_frozen_v9':audit.get('cic_labels_byte_identical_to_v8'),
        'smoke_test':bool(a.smoke_test),
        'notes':['The model is reused byte-identically from IoT-SFC testing; no retraining.',
                 'Native Zeek target label and detailedlabel are removed before feature computation.',
                 'Unknown/background rows are scored but excluded from TP/FP/FN/TN.',
                 'This is a previously inspected, retrospective Zeek benchmark.',
                 'Original V8 source-label archive provenance discrepancy remains unresolved.']}
    dest=Path(a.output).expanduser();dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('RESULT',json.dumps(result['overall'],indent=2),flush=True)
    print('WROTE',dest,flush=True)

if __name__=='__main__':main()
