#!/usr/bin/env python3
"""Train Version 8 multiscale specialists using ONLY IoT-23 and CIC-IDS2017.

The source-label role dictionary is:
    IoT-23 horizontal port scans -> scan;
    CIC-IDS2017 FTP/SSH-Patator -> credential;
    other IoT-23 malicious traffic -> other;
    source benign -> benign.
This is an operational taxonomy, not a universal statement about attack intent.

All target datasets are excluded from fitting, calibration and model selection.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from train_sources_v4 import read_iot_labeled,timestamp_splits
from legacy_cic_adapter import read_zeek,read_labels,assign_labels
from v8_representation import HostBehavior, FEATURES

HEADS=('scan','credential','other')
def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()

def prep(raw,domain,capture):
    t=pd.to_numeric(raw.ts,errors='raise').to_numpy(float)
    order=np.argsort(t,kind='stable')
    raw=raw.iloc[order].reset_index(drop=True)
    engine=HostBehavior()
    features=[]
    for a in range(0,len(raw),10000):
        features.append(engine.update(raw.iloc[a:a+10000]))
    x=pd.concat(features,ignore_index=True)
    sp=timestamp_splits(raw,'CIC' if domain=='CICIDS2017' else 'IoT23')
    if domain=='CICIDS2017':
        valid=raw.valid.to_numpy(bool)
        attack=raw.label.astype(str).to_numpy()
        benign=valid & ~raw.y.to_numpy(bool)
        scan=np.zeros(len(raw),bool)
        cred=valid & raw.y.to_numpy(bool) & np.isin(attack,('SSH-Patator','FTP-Patator'))
        other=valid & raw.y.to_numpy(bool) & ~cred
    else:
        valid=np.ones(len(raw),bool)
        attack=raw.attack_type.astype(str).to_numpy()
        benign=~raw.y.to_numpy(bool)
        scan=raw.y.to_numpy(bool) & (attack=='PartOfAHorizontalPortScan')
        cred=np.zeros(len(raw),bool)
        other=raw.y.to_numpy(bool) & ~scan
    return {'x':x,'split':sp,'valid':valid,'benign':benign,
            'scan':scan,'credential':cred,'other':other,
            'domain':domain,'capture':capture,
            'guard_activations':engine.guard_events}

def fit(args):
    parts=[]
    for capture,path in [('hakai',args.iot_hakai),('muhstik',args.iot_muhstik)]:
        raw=read_iot_labeled(path,capture)
        part=prep(raw,'IoT23',capture)
        print('IoT',capture,len(raw),{h:int(part[h].sum()) for h in HEADS},flush=True)
        parts.append(part)
    raw=read_zeek(args.cic_sensors)
    assign_labels(raw,read_labels(args.cic_labels))
    part=prep(raw,'CICIDS2017','Tuesday')
    print('CIC',len(raw),{h:int(part[h].sum()) for h in HEADS},flush=True)
    parts.append(part)

    x=pd.concat([p['x'] for p in parts],ignore_index=True)
    split=np.concatenate([p['split'] for p in parts])
    valid=np.concatenate([p['valid'] for p in parts])
    benign=np.concatenate([p['benign'] for p in parts])
    dom=np.concatenate([np.repeat(p['domain'],len(p['x'])) for p in parts])
    capture=np.concatenate([np.repeat(p['capture'],len(p['x'])) for p in parts])
    flags={h:np.concatenate([p[h] for p in parts]) for h in HEADS}
    # Specialist training is restricted to TCP comparisons, limiting
    # simple TCP-attack/UDP-benign domain shortcuts. Other head includes
    # non-TCP source positives when present.
    tcp=(x.bh_is_tcp.to_numpy(float)>.5)
    select_train=(split==0)&valid
    select_cal=(split==1)&valid
    select_diag=(split==2)&valid

    rnd=np.random.default_rng(20261217)
    models={};thresholds={};report={}
    for h in HEADS:
        subset=tcp if h in ('scan','credential') else np.ones(len(x),bool)
        pos=flags[h]
        # Other attack families are omitted from the *negative* class for
        # this head. A scan must not be labeled "known benign" to a credential
        # detector merely because it isn't credential theft.
        fit_mask=select_train&subset&(benign|pos)
        pos_all=np.flatnonzero(fit_mask&pos)
        neg_all=np.flatnonzero(fit_mask&benign)
        if len(pos_all)<100 or len(neg_all)<100:
            raise ValueError(f'Insufficient source training {h}: {len(pos_all)} pos {len(neg_all)} neg')
        indices=[]
        for domain in np.unique(dom):
            for label, pool in (('benign',benign),('attack',pos)):
                loc=np.flatnonzero(fit_mask & (dom==domain) & pool)
                if len(loc):
                    indices.extend(rnd.choice(loc,size=min(len(loc),60000),replace=False).tolist())
        indices=np.asarray(indices,np.int64)
        yy=pos[indices].astype(np.uint8)
        # Equal positive and negative total contribution.
        sw=np.where(yy==1,1./max(yy.sum(),1),1./max((yy==0).sum(),1))
        sw/=sw.mean()
        mdl=LGBMClassifier(n_estimators=160,learning_rate=.04,
            num_leaves=15,max_depth=5,min_child_samples=120,
            reg_alpha=1.0,reg_lambda=15.,
            colsample_bytree=.85,random_state=20261217,n_jobs=4,verbosity=-1)
        mdl.fit(x.iloc[indices],yy,sample_weight=sw)
        models[h]=mdl

        # Calibrate only on true source BENIGN records, per protocol/domain.
        cal_idx=np.flatnonzero(select_cal & subset & benign)
        cal_pred=mdl.predict_proba(x.iloc[cal_idx],num_threads=1)[:,1]
        cal_dom=dom[cal_idx]
        by_domain={}
        for domain in sorted(set(cal_dom)):
            vals=cal_pred[cal_dom==domain]
            if len(vals)>=100:
                by_domain[domain]={'n':int(len(vals)),
                                  'q99':float(np.quantile(vals,.99,method='higher'))}
        if not by_domain:raise RuntimeError('No source benign calibration')
        threshold=float(max([.5]+[v['q99'] for v in by_domain.values()]))
        thresholds[h]=threshold

        # Source diagnostic: no threshold tuned on held-out rows.
        idx=np.flatnonzero(select_diag & subset & (pos|benign))
        scores=mdl.predict_proba(x.iloc[idx],num_threads=1)[:,1]
        alarm=scores>threshold
        yy=pos[idx]
        diag={'rows':int(len(idx)),'positives':int(yy.sum()),
              'recall':float(alarm[yy].mean()) if yy.any() else None,
              'fpr':float(alarm[~yy].mean()) if (~yy).any() else None}
        report[h]={'training_rows':int(len(indices)),
                   'training_attack_rows':int(pos[indices].sum()),
                   'threshold':threshold,'calibration':by_domain,
                   'source_holdout':diag}
        print(h,report[h],flush=True)
    bundle={
       'version':'8.0.0-multiscale-episodes',
       'model_heads':models,'thresholds':thresholds,
       'features':list(FEATURES),
       'source_only':True,'training_sources':['IoT-23 Hakai+Muhstik','CIC-IDS2017 Tuesday'],
       'calibration_policy':'max across source domains of empirical benign TCP 99th percentile (other: all proto); lower bound .5',
       'attack_labels_used_in_target_updates':False,
       'source_inputs':{a:sha256(getattr(args,a)) for a in ['iot_hakai','iot_muhstik','cic_sensors','cic_labels']}
    }
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,out,compress=3)
    report_out={'model':str(out.name),'sha256':sha256(out),
       'source_rows':int(len(x)),
       'source_label_counts':{h:int(flags[h].sum()) for h in HEADS},
       'models':report,'feature_names':list(FEATURES),
       'data_provenance':bundle['source_inputs'],
       'caveats':['CIC minute-level label matching is retrospective.',
                  'Horizontal port scans are a restricted scanning training class.',
                  'Source test shares capture lineage with training for IoT-23.',
                  'Model is NOT trained on UWF, CTU or IoT-SFC.',
                  'No guarantee of benign target-network FPR.']
    }
    out.with_suffix('.training.json').write_text(json.dumps(report_out,indent=2))
    print('Model saved:',out,'SHA256:',sha256(out))
    return report_out

def main():
    a=argparse.ArgumentParser()
    for name in ['iot_hakai','iot_muhstik','cic_sensors','cic_labels','output']:
        a.add_argument('--'+name.replace('_','-'),required=True)
    fit(a.parse_args())

if __name__=='__main__':main()
