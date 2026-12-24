#!/usr/bin/env python3
"""Train V7 scan behavior branch only on IoT-23 and CIC-IDS2017.

CIC matched labels are retrospectively inferred by the prior alignment method;
this is SOURCE development, not blind evaluation.
IoT labels identify horizontal port scans. No UWF/CTU/IoT-SFC is read.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from train_sources_v4 import read_iot_labeled, timestamp_splits
from legacy_cic_adapter import read_zeek, read_labels, assign_labels
from v7_behavior import CausalBehavior300, FEATURES, score_scan, scan_eligibility

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()

def prepare_dataset(raw, domain, label_col):
    raw=raw.copy()
    raw=raw.iloc[np.argsort(pd.to_numeric(raw.ts).to_numpy(float),kind="stable")].reset_index(drop=True)
    # Both training and inference see all traffic, even records lacking an
    # evaluation label, because those records contribute to causal history.
    engine=CausalBehavior300()
    parts=[]
    for a in range(0,len(raw),10000):
        parts.append(engine.update(raw.iloc[a:a+10000]))
    X=pd.concat(parts,ignore_index=True)
    if tuple(X.columns)!=FEATURES:raise ValueError("feature schema mismatch")
    split=timestamp_splits(raw,"CIC" if domain=="CICIDS2017" else "IoT23")
    if domain=="CICIDS2017":
        valid=raw.valid.to_numpy(bool)
        benign=valid & ~raw.y.to_numpy(bool)
        scan=np.zeros(len(raw),dtype=bool)  # no scanning labels in Tuesday source
    else:
        benign=~raw.y.to_numpy(bool)
        scan=raw.attack_type.astype(str).eq("PartOfAHorizontalPortScan").to_numpy()
        valid=np.ones(len(raw),dtype=bool)
    return X, split, valid, benign, scan, domain

def run(args):
    pieces=[]
    paths=(("IoT23",args.iot_muhstik,"muhstik"),
           ("IoT23",args.iot_hakai,"hakai"))
    for dom,path,capture in paths:
        raw=read_iot_labeled(path,capture)
        pieces.append(prepare_dataset(raw,dom,"attack_type"))
    raw=read_zeek(args.cic_sensors)
    labels=read_labels(args.cic_labels)
    assign_labels(raw,labels)
    pieces.append(prepare_dataset(raw,"CICIDS2017","label"))

    X=pd.concat([p[0] for p in pieces],ignore_index=True)
    split=np.concatenate([p[1] for p in pieces])
    valid=np.concatenate([p[2] for p in pieces])
    benign=np.concatenate([p[3] for p in pieces])
    scan=np.concatenate([p[4] for p in pieces])
    domain=np.concatenate([np.repeat(p[5],len(p[0])) for p in pieces])
    chosen = valid & (benign | scan)
    train = chosen & (split==0)
    calib = valid & (split==1) & benign
    if scan[train].sum()<100 or benign[train].sum()<100:
        raise RuntimeError("Too few training samples")
    rnd=np.random.default_rng(20261217)
    # stratify by domain and class to avoid a single capture dominating.
    samples=[]
    for dom in np.unique(domain):
        for outcome,mask in (("benign",benign),("scan",scan)):
            idx=np.flatnonzero(train&(domain==dom)&mask)
            if len(idx):
                samples.extend(rnd.choice(idx,size=min(len(idx),50000),replace=False))
    selected=np.array(samples,dtype=np.int64)
    yy=scan[selected].astype(np.uint8)
    weight=np.empty(len(selected),dtype=float)
    for flag in (False,True):
        k=yy==int(flag)
        weight[k] = 1.0 / max(k.sum(),1)
    weight/=weight.mean()
    classifier=LGBMClassifier(
        n_estimators=170,num_leaves=11,max_depth=4,
        learning_rate=.045, min_child_samples=160,
        reg_lambda=20.,reg_alpha=1.0,
        colsample_bytree=.85, random_state=20261217,
        n_jobs=4,verbose=-1
    )
    print(f"Training scan branch on {len(selected):,} source records "
          f"({int(yy.sum()):,} source horizontal-scan positives)",flush=True)
    classifier.fit(X.iloc[selected],yy,sample_weight=weight)
    # Source-only benign calibration; allocate <=0.5% empirical benign alarms
    # per domain where enough samples exist. No target data are consulted.
    pred=classifier.predict_proba(X.iloc[np.flatnonzero(calib)],
                                  num_threads=1)[:,1]
    cdom=domain[calib]
    eligible=scan_eligibility(X.iloc[np.flatnonzero(calib)])
    per_domain={}
    limits=[]
    for dom in ("IoT23","CICIDS2017"):
        scores=pred[(cdom==dom)&eligible]
        if len(scores)<100:
            scores=pred[cdom==dom]
        if len(scores):
            q=float(np.quantile(scores,.995,method="higher"))
            limits.append(q)
            per_domain[dom]={"benign_calibration_rows":int((cdom==dom).sum()),
                            "eligible_benign_rows":int(((cdom==dom)&eligible).sum()),
                            "q995_score":q}
    cutoff=max([.5]+limits)
    bundle={
        "version":"7.0-source-behavior",
        "scan_model":classifier,"features":list(FEATURES),
        "threshold":float(cutoff),"source_only":True,
        "source_domains":["IoT-23","CIC-IDS2017 Tuesday"],
        "source_calibration":per_domain,
        "positive_class":"PartOfAHorizontalPortScan",
        "raw_src_ip_used_only_as_stateful_group_key":True,
        "threshold_selection":"maximum 99.5 percentile eligible source benign by domain; lower bound 0.5",
        "input_sha256":{
            attr:sha256(getattr(args,attr))
            for attr in ["iot_muhstik","iot_hakai","cic_sensors","cic_labels"]
        }
    }
    dest=Path(args.output);dest.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,dest,compress=3)
    diagnostics={}
    offset=0
    for i,piece in enumerate(pieces):
        x_i,split_i,valid_i,benign_i,scan_i,dom=piece
        idx=np.arange(offset,offset+len(x_i),dtype=np.int64)
        offset+=len(x_i)
        holdout=(split_i==2)&valid_i
        if not holdout.any():continue
        _,alarm=score_scan(X.iloc[idx[holdout]],bundle)
        benign_part=benign_i[holdout];scan_part=scan_i[holdout]
        name=("IoT23/muhstik" if i==0 else
              "IoT23/hakai" if i==1 else "CICIDS2017")
        diagnostics[name]={
           "rows":int(holdout.sum()),"scan_count":int(scan_part.sum()),
           "source_scan_recall":float(alarm[scan_part].mean()) if scan_part.any() else None,
           "source_benign_fpr":float(alarm[benign_part].mean()) if benign_part.any() else None
        }
    report={
       "model_sha256":sha256(dest),"threshold":float(cutoff),
       "train_n":int(len(selected)),"source_calibration":per_domain,
       "source_diagnostics":diagnostics,
       "known_limits":[
          "IoT horizontal scan positive class only; no source labels for other scan types.",
          "CIC minute-based labels have documented matching limitations.",
          "External CTU, UWF and IoT-SFC were previously inspected; not untouched validation.",
          "No raw IP or destination port enters the model, but protocol/behavior may still vary by network.",
          "Source FPR calibration does not guarantee target-network FPR."
       ]}
    dest.with_suffix(".training.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for attr in ("iot_muhstik","iot_hakai","cic_sensors","cic_labels"):
        p.add_argument("--"+attr.replace("_","-"),required=True)
    p.add_argument("--output",required=True)
    run(p.parse_args())
