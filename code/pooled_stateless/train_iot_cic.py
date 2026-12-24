#!/usr/bin/env python3
"""Source-only, conventional, stateless LightGBM: IoT-23 + CIC Tuesday.

The goal is a matched-source conventional control for the frozen V9/Hybrid
Detector, NOT an additional hybrid model. The feature function, feature order,
LightGBM hyperparameters, and .5 threshold come from the original IoT-only A.
Training pool boundaries follow the original V8 source training pipeline.
No target network data, labels, scores or thresholds are accessed by training.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from iot23_loader import load_iot, FIELDS
from legacy_cic_adapter import read_zeek, read_labels, assign_labels

EXPECTED_SHA = {
    'baseline_model': '4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b',
    'baseline_code': 'e466ea6c7302324102db7e121e45f4b0eebd2256e320156a1c505b7b761f241a',
    'hakai': '4877ca8f0f01902fbd18d28b7d06cb3d0be082355b7f2c8862c9deef1782eb8a',
    'muhstik': '9851009bbca03e15089fa1a356dd4b5eee4a98161a51703626058a0b507f50d0',
    'cic_sensors': 'cf41f21d4cc8ef599c29e42a8319be935dadbba1205b761dc00335424166ec44',
    'cic_labels_v8': '414f59848ae08b635caae8d57547c46c91c4941d83c882ce468fe3f398d7af1c',
}
# Counts independently established by the original V8 training and subsequent CIC-only audit.
EXPECTED_FIT_TOTAL = 168408
CIC_CUTOFF = pd.Timestamp('2017-07-04T14:00:00Z').timestamp()
MODEL_NAME = 'IoT23_Hakai_Muhstik_plus_CIC2017_Tuesday_stateless_LightGBM'


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):
            h.update(c)
    return h.hexdigest()


def get_features(path):
    spec=importlib.util.spec_from_file_location('original_iot23_stateless_code_dualsource',str(path))
    if spec is None or spec.loader is None:raise RuntimeError('Could not load original stateless feature code')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    features=getattr(module,'features',None)
    if not callable(features):raise RuntimeError('Original baseline does not define features()')
    return features


def score_metric(y,p):
    y=np.asarray(y,dtype=np.int8)
    p=np.asarray(p,dtype=bool)
    tp=int(np.sum((y==1)&p)); fn=int(np.sum((y==1)&~p))
    fp=int(np.sum((y==0)&p)); tn=int(np.sum((y==0)&~p))
    r=tp/(tp+fn) if tp+fn else None
    f=fp/(fp+tn) if fp+tn else None
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,recall=r,fpr=f,
                balanced_accuracy=(r+1-f)/2 if r is not None and f is not None else None)


def source_time_splits(df, source):
    """Replicate V8's source time splits, then remove unknown CIC labels."""
    ts=pd.to_numeric(df['ts'],errors='raise').to_numpy(float)
    if not np.isfinite(ts).all():raise RuntimeError(f'{source}: nonfinite timestamps')
    order=np.argsort(ts,kind='stable')
    if source=='CIC_Tuesday':
        pre=order[ts[order]<CIC_CUTOFF]
        held=order[ts[order]>=CIC_CUTOFF]
        pivot=int(.65*len(pre))
        groups={'fit':pre[:pivot], 'calibration':pre[pivot:], 'holdout':held}
        valid=df['valid'].to_numpy(dtype=bool)
        groups={phase:ix[valid[ix]] for phase,ix in groups.items()}
    else:
        n=len(order)
        groups={'fit':order[:int(.6*n)], 'calibration':order[int(.6*n):int(.8*n)],
                'holdout':order[int(.8*n):]}
    return groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('hakai','muhstik','cic-sensors','cic-labels','baseline-model','baseline-code','output'):
        p.add_argument('--'+name,required=True)
    args=p.parse_args()
    paths={key:Path(getattr(args,key)).expanduser() for key in
           ('hakai','muhstik','cic_sensors','cic_labels','baseline_model','baseline_code','output')}
    for key in ('hakai','muhstik','cic_sensors','cic_labels','baseline_model','baseline_code'):
        if not paths[key].is_file():raise FileNotFoundError(paths[key])
    digests={k:sha256(paths[k]) for k in
             ('hakai','muhstik','cic_sensors','cic_labels','baseline_model','baseline_code')}
    for key in ('hakai','muhstik','cic_sensors','baseline_model','baseline_code'):
        if digests[key]!=EXPECTED_SHA[key]:
            raise RuntimeError(f'{key} SHA256 mismatch. Expected {EXPECTED_SHA[key]}, got {digests[key]}. '
                               'Do not continue with a different source/model without auditing.')
    labels_byte_match = digests['cic_labels']==EXPECTED_SHA['cic_labels_v8']
    if not labels_byte_match:
        print('WARNING: CIC labels archive hash differs from the original V8 training manifest.',flush=True)
        print('The ORIGINAL V8 label adapter will still be used; source lineage must be qualified in the manuscript.',flush=True)

    frozen_a=joblib.load(paths['baseline_model']) # trusted local original source model
    if frozen_a.get('threshold')!=.5 or 'estimator' not in frozen_a or 'feature_columns' not in frozen_a:
        raise RuntimeError('Unexpected original stateless baseline bundle or threshold')
    feat=get_features(paths['baseline_code'])
    feature_cols=list(frozen_a['feature_columns'])
    params=frozen_a['estimator'].get_params(deep=False).copy()
    params['n_jobs']=1

    print('Loading verified IoT-23 Hakai and Muhstik...',flush=True)
    hakai=load_iot(paths['hakai'],'IoT23_Hakai')
    muhstik=load_iot(paths['muhstik'],'IoT23_Muhstik')
    print('Loading CIC native Zeek sensor archive and original V8 label adapter...',flush=True)
    cic=read_zeek(paths['cic_sensors'])
    if not {'uid','ts'}.issubset(cic.columns):raise RuntimeError('CIC Zeek lacks UID/timestamp')
    if cic['uid'].duplicated().any():raise RuntimeError('CIC Zeek duplicate UID')
    lab=read_labels(paths['cic_labels'])
    assign_labels(cic,lab)
    valid=cic['valid'].to_numpy(bool)
    attack=cic['y'].to_numpy(bool)
    counts={'total':len(cic),'valid':int(valid.sum()),'unknown':int((~valid).sum()),
            'positive':int(np.sum(valid&attack)),'negative':int(np.sum(valid&~attack))}
    print('CIC original-adapter label counts:',json.dumps(counts),flush=True)
    if counts['valid']<200000 or counts['positive']<1000 or counts['negative']<100000:
        raise RuntimeError('Too few CIC source labels after V8-style alignment; abort')

    datasets={'IoT23_Hakai':hakai,'IoT23_Muhstik':muhstik,'CIC_Tuesday':cic}
    splits={name:source_time_splits(d,name) for name,d in datasets.items()}
    classes={}
    for name,d in datasets.items():
        y=d['y'].to_numpy(dtype=np.int8) if name=='CIC_Tuesday' else d['target'].to_numpy(dtype=np.int8)
        classes[name]=y
        for phase,ix in splits[name].items():
            pos=int(np.sum(y[ix])); neg=int(len(ix)-pos)
            print(f'{name:14s} {phase:12s}: {len(ix):>8,} ({pos:>7,} attack, {neg:>7,} benign)',flush=True)
            if phase=='fit' and (pos<100 or neg<100):
                raise RuntimeError(f'{name}: source training lacks both classes')

    fit_n=sum(len(s['fit']) for s in splits.values())
    if fit_n!=EXPECTED_FIT_TOTAL:
        raise RuntimeError(f'Source-fit population {fit_n} differs from the original V8 {EXPECTED_FIT_TOTAL}; '
                           'stop, inspect labels and timestamps')
    print(f'Combined source fit: {fit_n:,} records; matching original V8 fit count',flush=True)

    # Capture weighting policy is determined before any IoT-SFC evaluation:
    #  50% IoT-23 domain (25% Hakai, 25% Muhstik); 50% CIC Tuesday.
    #  Inside each capture, benign vs malicious each receive 50% of capture weight.
    capture_share={'IoT23_Hakai':.25,'IoT23_Muhstik':.25,'CIC_Tuesday':.50}
    xs=[];ys=[];ws=[];summary={}
    def make_X(frame):
        # Deliberately whitelist *only* original connection fields. No labels,
        # detailed labels, split flags, CIC matching keys, or target metadata enter X.
        raw=frame.reindex(columns=FIELDS,fill_value='-')
        X=feat(raw)
        if list(X.columns)!=feature_cols:
            raise RuntimeError('Feature columns/order differ from frozen Model A')
        if len(X)!=len(frame):raise RuntimeError('Input/feature row mismatch')
        return X

    for name,d in datasets.items():
        ix=splits[name]['fit']
        y=classes[name][ix]
        X=make_X(d.iloc[ix].copy())
        weights=np.zeros(len(ix),dtype=float)
        for cl in (0,1):
            mask=(y==cl)
            weights[mask]=capture_share[name]/(2*int(mask.sum()))
        xs.append(X);ys.append(y);ws.append(weights)
        summary[name]={'fit_rows':int(len(ix)),'fit_positive':int(np.sum(y)),
                       'fit_negative':int(len(ix)-np.sum(y)),
                       'source_weight_fraction':capture_share[name],
                       'per_class_weight_fraction':capture_share[name]/2}
        print(f'Features: {name} -> {X.shape}',flush=True)
    import gc
    X=pd.concat(xs,ignore_index=True)
    Y=np.concatenate(ys).astype(np.int8)
    W=np.concatenate(ws)
    del xs,ys,ws
    gc.collect()
    if (len(X),len(Y),len(W))!=(fit_n,fit_n,fit_n):raise RuntimeError('Combined data sizes do not match')
    old_total=float(W.sum())
    W*=fit_n/old_total # Mean=1.0, required with original LightGBM L1/L2 scale
    if not np.isfinite(W).all() or (W<=0).any() or abs(W.mean()-1)>1e-10:
        raise RuntimeError('Sample weight normalization failure')
    print('Training weights:',json.dumps({'total':float(W.sum()),'mean':float(W.mean()),
                                           'min':float(W.min()),'max':float(W.max())}),flush=True)
    print('Training stateless LightGBM using ORIGINAL Model A hyperparameters, no tuning...',flush=True)
    mdl=LGBMClassifier(**params)
    mdl.fit(X,Y,sample_weight=W)
    nontrivial=sum(int(t.get('num_leaves',1))>1 for t in mdl.booster_.dump_model()['tree_info'])
    fit=score_metric(Y,mdl.predict_proba(X,num_threads=1)[:,1]>.5)
    print('Combined fit sanity:',json.dumps({'metrics':fit,'nontrivial_trees':nontrivial}),flush=True)
    if nontrivial==0 or fit['TP']==0 or fit['TN']==0:
        raise RuntimeError('Combined model is degenerate even on source fit; abort target evaluation')
    del X,Y,W
    gc.collect()

    source_diagnostics={}
    for name,d in datasets.items():
        source_diagnostics[name]={}
        for phase in ('calibration','holdout'):
            ix=splits[name][phase]
            y=classes[name][ix]
            if not len(ix):continue
            # Score source holdouts only for diagnostics, NOT to tune model.
            pred=mdl.predict_proba(make_X(d.iloc[ix].copy()),num_threads=1)[:,1]>.5
            diag=score_metric(y,pred)
            source_diagnostics[name][phase]=diag
            print('Source diagnostic:',name,phase,json.dumps(diag),flush=True)
    output=paths['output'];output.parent.mkdir(parents=True,exist_ok=True)
    audit={
       'experiment':'IoT-23 Hakai/Muhstik + CIC-IDS2017 Tuesday -> source-only stateless LightGBM',
       'model_name':MODEL_NAME,
       'training_source_hashes':digests,
       'recorded_v8_cic_labels_hash':EXPECTED_SHA['cic_labels_v8'],
       'cic_labels_byte_identical_to_v8':labels_byte_match,
       'cic_source_label_alignment':'original V8 legacy_cic_adapter: symmetric five-tuple + minute; +3h and documented afternoon +12h correction; homogeneous labels only',
       'cic_source_label_counts':counts,
       'cic_label_adapter_sha256':sha256(Path(__file__).with_name('legacy_cic_adapter.py')),
       'iot23_parser_sha256':sha256(Path(__file__).with_name('iot23_loader.py')),
       'source_split_policy':'IoT23 each capture chronological 60% fit, 20% calibration, 20% holdout; CIC Tuesday pre-14:00 UTC chronological 65% fit / 35% calibration; after 14:00 source holdout. Unknown CIC rows removed AFTER splitting.',
       'training_rows':fit_n,'source_fit_counts':summary,
       'weighting_rule':'IoT-23 domain weight 50% (Hakai 25%, Muhstik 25%), CIC Tuesday weight 50%; within each capture each binary class 50%; final sample weights mean=1.0',
       'weight_mean':1.0,
       'original_a_lightgbm_params':params,
       'original_a_feature_columns':feature_cols,
       'threshold':.5,
       'target_dataset_training':False,
       'target_dataset_threshold_calibration':False,
       'fit_sanity':{'metrics':fit,'nontrivial_trees':nontrivial},
       'source_diagnostics':source_diagnostics,
       'limitations':['CIC source labels ZIP checksum differs from recorded V8 archive when cic_labels_byte_identical_to_v8 is false.',
                      'Matching source families and time boundaries does not make stateless versus specialists a single-factor experiment: representation, specialist objectives, thresholds and sample weighting differ.',
                      'Original IoT-only A was trained with a different sampling/weighting design; compare A versus combined model descriptively, not as a clean causal source-only ablation.',
                      'CIC retrospective minute-level label matching is imperfect.',
                      'The IoT-SFC target was inspected during prior Hybrid Detector development: this is a retrospective controlled benchmark, not blind prospective validation.']
    }
    bundle={'estimator':mdl,'threshold':.5,'feature_columns':feature_cols,
            'model':MODEL_NAME,'source_only':True,'training_provenance':audit}
    joblib.dump(bundle,output,compress=3)
    audit_path=output.parent/'IOT_CIC_TRAINING_AUDIT.json'
    audit_path.write_text(json.dumps(audit,indent=2,default=str)+'\n',encoding='utf-8')
    print('Saved combined model:',output,'SHA256:',sha256(output),flush=True)
    print('Saved training audit:',audit_path,flush=True)

if __name__=='__main__':main()
