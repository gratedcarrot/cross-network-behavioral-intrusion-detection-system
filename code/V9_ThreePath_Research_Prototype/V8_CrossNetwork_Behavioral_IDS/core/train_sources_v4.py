#!/usr/bin/env python3
"""Train Version 4 on TWO SOURCE DOMAINS ONLY: IoT-23 and CIC-IDS2017 Tuesday.

IoT-23 source labeler files + CIC published labels are read without target data.
Neither UWF, CTU, nor IoT-SFC is imported.
The CIC published CSV/Zeek alignment is historical & imperfect: homogeneous
five-tuple-minute label groups only. Source metrics are not blind validation.
"""
import argparse, json, hashlib, os, zipfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from v4_adaptive import source_features, context_of
from v3_core import metrics, sha256
from legacy_cic_adapter import read_zeek,read_labels,assign_labels

def read_iot_labeled(path,capture):
    cols=None
    with open(path,encoding="utf-8",errors="replace") as f:
        for line in f:
            if line.startswith("#fields\t"):
                cols=line.rstrip("\n").split("\t")[1:21] + ["_zeek_tail"]
                break
    if len(cols or [])!=21:
        raise ValueError("Unexpected IoT-23 Zeek layout")
    df=pd.read_csv(path,sep="\t",comment="#",header=None,names=cols,
                   dtype=str,na_filter=False,engine="c",low_memory=False)
    if df.shape[1]!=21:
        raise ValueError("IoT-23 parse width mismatch")
    tail=df["_zeek_tail"].str.split(r"\s{3,}",regex=True)
    df["label_source"]=tail.str[1]
    df["attack_type"]=tail.str[2]
    if df.label_source.isna().any():
        raise ValueError("IoT-23 label extraction failed")
    if not df.label_source.isin(["Benign","Malicious"]).all():
        raise ValueError("Unexpected IoT-23 label values")
    df["y"]=df.label_source.eq("Malicious")
    df["domain"]="IoT23"
    df["capture"]=capture
    return df.drop(columns="_zeek_tail")

def timestamp_splits(df,source):
    """0 train 1 calibration 2 source-only diagnostic."""
    t=pd.to_numeric(df.ts).to_numpy(dtype=float)
    split=np.full(len(df),2,dtype=np.int8)
    if source=="CIC":
        cutoff=pd.Timestamp("2017-07-04T14:00:00Z").timestamp()
        trainable=np.flatnonzero(t<cutoff)
        a=trainable[np.argsort(t[trainable],kind="stable")]
        m=int(len(a)*.65)
        split[a[:m]]=0
        split[a[m:]]=1
    else:
        for cap in df.capture.unique():
            idx=np.flatnonzero(df.capture.to_numpy()==cap)
            order=idx[np.argsort(t[idx],kind="stable")]
            n=len(order)
            split[order[:int(n*.60)]]=0
            split[order[int(n*.60):int(n*.80)]]=1
    return split

def load_source(args):
    sources=[]
    for path,name in [(args.iot_muhstik,"muhstik"),
                      (args.iot_hakai,"hakai")]:
        raw=read_iot_labeled(path,name)
        raw=raw.sort_values("ts",key=lambda s:pd.to_numeric(s),kind="stable").reset_index(drop=True)
        X,diag=source_features(raw)
        split=timestamp_splits(raw,"IoT23")
        sources.append((X,raw.y.to_numpy(dtype=bool),context_of(raw),
                        split,np.full(len(raw),"IoT23"),raw.attack_type.to_numpy()))
        print(f"IoT-23/{name}: {len(raw):,}, attack={int(raw.y.sum()):,}",flush=True)
    raw=read_zeek(args.cic_sensors)
    labels=read_labels(args.cic_labels)
    assign_labels(raw,labels)
    X,_=source_features(raw) # all flows needed for temporal context
    ok=raw.valid.to_numpy(bool)
    sl=timestamp_splits(raw,"CIC")
    X=X.iloc[np.flatnonzero(ok)].reset_index(drop=True)
    y=raw.y.to_numpy(bool)[ok]
    ctx=context_of(raw)[ok]
    split=sl[ok]
    attack=raw.label.astype(str).to_numpy()[ok]
    sources.append((X,y,ctx,split,np.full(sum(ok),"CICIDS2017"),attack))
    print(f"CIC-IDS2017 Tuesday homogeneous-labeled Zeek: {len(X):,}"
          f" attack={int(y.sum()):,}; excluded {int((~ok).sum()):,}",flush=True)
    return sources

def fit(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    sources=load_source(args)
    X=pd.concat([x[0] for x in sources],ignore_index=True)
    y=np.concatenate([s[1] for s in sources])
    c=np.concatenate([s[2] for s in sources])
    split=np.concatenate([s[3] for s in sources])
    dom=np.concatenate([s[4] for s in sources])
    attack=np.concatenate([s[5] for s in sources])
    train=split==0;cal=split==1;diag=split==2
    if np.sum(train & y)<100 or np.sum(train & ~y)<100:
        raise RuntimeError("Insufficient source train labels")
    weights=np.zeros(int(train.sum()),dtype=np.float32)
    ytr=y[train];domtr=dom[train]
    for domain in np.unique(domtr):
        for flag in (False,True):
            idx=(domtr==domain)&(ytr==flag)
            n=int(idx.sum())
            if n:weights[idx]=1./n
    weights/=max(weights.mean(),1e-10)
    m=LGBMClassifier(
      n_estimators=150,learning_rate=0.04,num_leaves=15,max_depth=4,
      min_child_samples=150,reg_lambda=12,reg_alpha=1.,
      colsample_bytree=.80,subsample=1.,random_state=20261217,
      verbose=-1,n_jobs=4)
    print("Fitting LightGBM on source IoT+CIC ONLY:",int(train.sum()),flush=True)
    m.fit(X.iloc[np.flatnonzero(train)],ytr.astype(np.uint8),
          sample_weight=weights)
    pcal=m.predict_proba(X.iloc[np.flatnonzero(cal)],num_threads=1)[:,1]
    ccal=c[cal];dcal=dom[cal];ycal=y[cal]
    contexts=["tcp_s0","tcp_other","udp","other"]
    calibration={"source_only":True,"benign_fpr_quantile":.995,"contexts":{}}
    # Conservative context thresholds: use maximum cross-domain benign 99.5th
    # percentile, with fallback global and minimum sample sufficiency.
    all_benign=pcal[~ycal]
    if len(all_benign)<500:raise RuntimeError("No source benign calibration")
    overall_thr=float(np.quantile(all_benign,.995,method="higher"))
    for context in contexts:
        by_domain=[]
        benign_all=pcal[(ccal==context)&(~ycal)]
        for domain in np.unique(dcal):
            vals=pcal[(ccal==context)&(~ycal)&(dcal==domain)]
            if len(vals)>=100:
                by_domain.append(float(np.quantile(vals,.995,method="higher")))
        thr=max(by_domain) if by_domain else overall_thr
        # A rare context uses the global conservative threshold as a fallback.
        if len(benign_all)<100:thr=max(thr,overall_thr)
        # Trust zone is deliberately lower than the alarm cutoff and derives
        # ONLY from source-labeled benign records.
        safe=benign_all if len(benign_all)>=100 else all_benign
        qsafe=float(np.quantile(safe,.70,method="higher"))
        qmedian=float(np.median(safe[safe<=qsafe]))
        def logit(q):
            q=np.clip(q,1e-6,1.-1e-6)
            return float(np.log(q/(1.-q)))
        calibration["contexts"][context]={
          "threshold":thr,"threshold_logit":logit(thr),
          "source_safe_ceiling":qsafe,
          "source_safe_ceiling_logit":logit(qsafe),
          "source_reference_safe_median_logit":logit(qmedian),
          "source_cal_benign":int(len(benign_all)),
          "source_cal_benign_by_domain":{
            name:int(np.sum((ccal==context)&(~ycal)&(dcal==name)))
            for name in np.unique(dcal)
          }
        }
    model_bundle={
      "model":m, "version":"4.0.0-prototype",
      "features":list(X.columns),"calibration":calibration,
      "train_sources":["IoT-23 Muhstik+Hakai","CIC-IDS2017 Tuesday"],
      "target_network_labels_seen_during_fit":False,
      "source_label_limitations":"CIC labels matched by homogeneous five-tuple/minute; already inspected",
      "adaptation":"Guarded source-threshold offset from unlabeled trusted target scores",
      "source_inputs":{k:sha256(getattr(args,k)) for k in
           ("iot_muhstik","iot_hakai","cic_sensors","cic_labels")}
    }
    model_path=out/"v4_source_trained.joblib"
    joblib.dump(model_bundle,model_path,compress=3)
    # Source diagnostics (not unseen validations)
    rows=[]
    for phase,mask in (("fit",train),("source_calibration",cal),("source_diagnostic",diag)):
        if not mask.any():continue
        preds=m.predict_proba(X.iloc[np.flatnonzero(mask)],num_threads=1)[:,1]
        local_c=c[mask]
        cutoff=np.array([calibration["contexts"][t]["threshold"] for t in local_c])
        rule=preds>cutoff
        for domain in np.unique(dom[mask]):
            ix=dom[mask]==domain
            rows.append({"phase":phase,"domain":domain,
                         **metrics(y[mask][ix],rule[ix])})
    report={"status":"source_only_fitted; NO target-network evaluations",
       "model_sha256":sha256(model_path),
       "data_counts":{"all":int(len(y)),"train":int(train.sum()),
                      "calibration":int(cal.sum()),"source_diagnostic":int(diag.sum())},
       "calibration":calibration,
       "source_metrics":rows,
       "cautions":[
         "Metrics here are development-only; both sources previously inspected.",
         "CIC strict minute-aligned label mapping can introduce selection bias.",
         "IoT benign sample much smaller than malicious sample.",
         "Unlabeled adaptation cannot guarantee <=1% false-positive rate.",
         "Target datasets UWF, CTU, IoT-SFC must not be used to alter source model.",
         "Not every class (e.g. sniffing, ARP spoofing) is observable in Zeek conn fields."
       ]}
    (out/"source_training_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"model":str(model_path),"sha256":sha256(model_path),
      "counts":report["data_counts"],"source_diagnostic":[r for r in rows
       if r["phase"]=="source_diagnostic"]},indent=2),flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--iot-muhstik",required=True)
    ap.add_argument("--iot-hakai",required=True)
    ap.add_argument("--cic-sensors",required=True)
    ap.add_argument("--cic-labels",required=True)
    ap.add_argument("--output",required=True)
    fit(ap.parse_args())
