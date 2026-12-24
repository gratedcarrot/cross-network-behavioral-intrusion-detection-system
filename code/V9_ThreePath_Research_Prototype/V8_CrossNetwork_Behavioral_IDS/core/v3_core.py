#!/usr/bin/env python3
"""Version 3: conditional, protocol-aware Zeek/AI fusion.

The IoT-23 LightGBM is immutable. This module:
  1. Reconstructs causal trailing-window features from an entire capture.
  2. Gets source-model scores without using IP, port, time, labels as predictors.
  3. Scores a separate learned fusion model using the source score + behavior.
  4. Produces an audit-friendly per-flow prediction.

The feature code must see ALL connections in the capture (including unlabeled
connections) before labels are filtered, to avoid artificial rate dilution.
No ground truth is read by this module.

Use only joblib model artifacts produced by the trusted accompanying scripts.
"""
from __future__ import annotations
import collections, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

WINDOW=300.0
NUM=("duration","orig_bytes","resp_bytes","missed_bytes","orig_pkts",
     "orig_ip_bytes","resp_pkts","resp_ip_bytes")
REQUIRED=("ts","id.orig_h","id.resp_h","id.resp_p","proto","conn_state")
ALIASES={
 "src_ip_zeek":"id.orig_h","dest_ip_zeek":"id.resp_h",
 "src_port_zeek":"id.orig_p","dest_port_zeek":"id.resp_p",
 "src_ip":"id.orig_h","dst_ip":"id.resp_h",
 "src_port":"id.orig_p","dst_port":"id.resp_p",
 "id.orig_host":"id.orig_h", "id.resp_host":"id.resp_h",
}
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()

def canonicalize(frame):
    d=frame.copy()
    for original,dest in ALIASES.items():
        if original in d and dest not in d:d[dest]=d[original]
    for k in REQUIRED:
        if k not in d:raise ValueError("Missing required Zeek field: "+k)
    for k in NUM:
        if k not in d:raise ValueError("Missing model feature: "+k)
    for k in ("service","history"):
        if k not in d:raise ValueError("Missing model feature: "+k)
    if "uid" not in d:d["uid"]=["row_%d"%i for i in range(len(d))]
    if "id.orig_p" not in d:d["id.orig_p"]="unknown"
    d["ts_num"]=pd.to_numeric(d["ts"],errors="raise")
    if not np.isfinite(d["ts_num"].to_numpy()).all():
        raise ValueError("Invalid timestamps: cannot compute causal windows")
    d["proto"]=d.proto.astype(str).str.lower()
    d["conn_state"]=d.conn_state.astype(str)
    return d

def trailing_counts(ts, keys, seconds=WINDOW):
    """Causal counts in trailing `seconds`, including current event."""
    n=len(ts)
    group,_=pd.factorize(pd.MultiIndex.from_frame(keys),sort=False)
    order=np.lexsort((ts,group))
    gs=group[order]; tt=ts[order]
    bounds=np.r_[0,np.flatnonzero(gs[1:]!=gs[:-1])+1,n]
    result=np.empty(n,dtype=np.int32)
    for a,b in zip(bounds[:-1],bounds[1:]):
        v=tt[a:b]
        result[order[a:b]]=np.arange(b-a)-np.searchsorted(v,v-seconds,side="left")+1
    return result

def distinct_s0_destinations(ts, src, dst, is_s0, seconds=WINDOW):
    """Causal count distinct destinations for TCP S0 starts per source."""
    q=collections.defaultdict(collections.deque)
    c=collections.defaultdict(collections.Counter)
    n=len(ts); out=np.zeros(n,dtype=np.int32)
    for i in np.argsort(ts,kind="stable"):
        if not is_s0[i]:continue
        source=src[i]; target=dst[i]; now=ts[i]
        dq=q[source]; counter=c[source]
        while dq and dq[0][0]<now-seconds:
            _,old=dq.popleft()
            counter[old]-=1
            if counter[old]==0:del counter[old]
        dq.append((now,target))
        counter[target]+=1
        out[i]=len(counter)
    return out

def frozen_ai_prob(d, source_bundle, batch=25000):
    bundle=source_bundle
    model=bundle["model"]
    numeric=bundle["numeric"]; cat=bundle["protocols"]
    needed=numeric+cat
    missing=[s for s in needed if s not in d]
    if missing:raise ValueError("Missing IoT source model fields: "+str(missing))
    probs=np.empty(len(d),dtype=np.float32)
    for a in range(0,len(d),batch):
        b=min(a+batch,len(d))
        X=d.iloc[a:b][needed].copy()
        for k in numeric:
            X[k]=np.log1p(np.clip(pd.to_numeric(
                X[k].replace("-",np.nan),errors="coerce").fillna(0),0,1e12))
        for k in cat:X[k]=X[k].fillna("-").astype(str)
        X=pd.get_dummies(X,columns=cat,dtype=np.uint8).reindex(
            columns=bundle["features"],fill_value=0)
        probs[a:b]=model.predict_proba(X,num_threads=1)[:,1]
    return probs

FEATURES=[
 "source_ai","source_ai_logit","is_tcp","is_udp","is_s0","is_sf","is_rej",
 "is_rsto","is_rstos0","is_other_state","svc_http","svc_dns","svc_ssl",
 "svc_ssh","svc_ftp","svc_unknown","hist_s","hist_h","hist_r",
 "ln_duration","ln_orig_bytes","ln_resp_bytes","ln_orig_pkts",
 "ln_resp_pkts","ln_missed_bytes","ln_ip_bytes_sum",
 "ln_pair_rate300","ln_src_rate300","ln_s0_fanout300",
 "pair_rate_ge70","s0_fanout_ge20",
]

def features(d,source_bundle,ai=None):
    """Return (X, diagnostic) with deterministic column order."""
    dd=canonicalize(d)
    ts=dd.ts_num.to_numpy(dtype=np.float64)
    src=dd["id.orig_h"].astype(str).to_numpy(dtype=object)
    dst=dd["id.resp_h"].astype(str).to_numpy(dtype=object)
    proto=dd.proto.astype(str).to_numpy(dtype=object)
    state=dd.conn_state.astype(str).to_numpy(dtype=object)
    s0=(proto=="tcp")&(state=="S0")
    pair=trailing_counts(ts,dd[["id.orig_h","id.resp_h","id.resp_p","proto"]])
    src_count=trailing_counts(ts,dd[["id.orig_h"]])
    fanout=distinct_s0_destinations(ts,src,dst,s0)
    if ai is None:ai=frozen_ai_prob(dd,source_bundle)
    ai=np.asarray(ai,dtype=np.float32)
    if len(ai)!=len(dd):raise ValueError("Score length mismatch")
    def ln(k):
        return np.log1p(np.clip(
          pd.to_numeric(dd[k].replace("-",np.nan),errors="coerce").fillna(0)
            .to_numpy(dtype=np.float64),0,1e12)).astype(np.float32)
    svc=dd.service.fillna("-").astype(str).str.lower()
    history=dd.history.fillna("-").astype(str)
    state_s=dd.conn_state.astype(str)
    X=pd.DataFrame({
      "source_ai":ai,
      "source_ai_logit":np.log(np.clip(ai,1e-6,1-1e-6)/
                               (1-np.clip(ai,1e-6,1-1e-6))).astype(np.float32),
      "is_tcp":(proto=="tcp").astype(np.uint8),
      "is_udp":(proto=="udp").astype(np.uint8),
      "is_s0":s0.astype(np.uint8),
      "is_sf":(state=="SF").astype(np.uint8),
      "is_rej":(state=="REJ").astype(np.uint8),
      "is_rsto":(state=="RSTO").astype(np.uint8),
      "is_rstos0":(state=="RSTOS0").astype(np.uint8),
      "is_other_state":(~np.isin(state,["S0","SF","REJ","RSTO","RSTOS0"])).astype(np.uint8),
      "svc_http":svc.isin(["http","http,ssl"]).astype(np.uint8),
      "svc_dns":svc.eq("dns").astype(np.uint8),
      "svc_ssl":svc.isin(["ssl","tls","https"]).astype(np.uint8),
      "svc_ssh":svc.eq("ssh").astype(np.uint8),
      "svc_ftp":svc.isin(["ftp","ftp-data"]).astype(np.uint8),
      "svc_unknown":svc.isin(["-","unknown",""]).astype(np.uint8),
      "hist_s":history.str.contains("S",regex=False).astype(np.uint8),
      "hist_h":history.str.contains("h",regex=False).astype(np.uint8),
      "hist_r":history.str.contains("R",regex=False).astype(np.uint8),
      "ln_duration":ln("duration"),
      "ln_orig_bytes":ln("orig_bytes"),
      "ln_resp_bytes":ln("resp_bytes"),
      "ln_orig_pkts":ln("orig_pkts"),
      "ln_resp_pkts":ln("resp_pkts"),
      "ln_missed_bytes":ln("missed_bytes"),
      "ln_ip_bytes_sum":np.log1p(
        np.clip(pd.to_numeric(dd.orig_ip_bytes.replace("-",np.nan),errors="coerce").fillna(0).to_numpy()+
        pd.to_numeric(dd.resp_ip_bytes.replace("-",np.nan),errors="coerce").fillna(0).to_numpy(),0,1e12)).astype(np.float32),
      "ln_pair_rate300":np.log1p(pair).astype(np.float32),
      "ln_src_rate300":np.log1p(src_count).astype(np.float32),
      "ln_s0_fanout300":np.log1p(fanout).astype(np.float32),
      "pair_rate_ge70":(pair>=70).astype(np.uint8),
      "s0_fanout_ge20":(fanout>=20).astype(np.uint8),
    }).reindex(columns=FEATURES)
    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise RuntimeError("Non-finite fusion features")
    diag=pd.DataFrame({"ts":ts,"uid":dd.uid.astype(str).to_numpy(),
        "p_iot":ai,"rate300":pair,"src_rate300":src_count,
        "s0_fanout300":fanout,"is_s0":s0})
    return X,diag

def score_v3(X,v3_bundle):
    if list(X.columns)!=list(v3_bundle["features"]):
        raise ValueError("V3 feature schema mismatch")
    return v3_bundle["fusion_model"].predict_proba(X,num_threads=1)[:,1]

def metrics(y,p):
    y=np.asarray(y,dtype=bool)
    p=np.asarray(p,dtype=bool)
    tp=int(np.sum(y&p));fn=int(np.sum(y&~p))
    fp=int(np.sum(~y&p));tn=int(np.sum(~y&~p))
    recall=tp/(tp+fn) if tp+fn else None
    fpr=fp/(fp+tn) if fp+tn else None
    precision=tp/(tp+fp) if tp+fp else None
    return {"N":len(y),"TP":tp,"FN":fn,"FP":fp,"TN":tn,
            "recall":recall,"fpr":fpr,"precision":precision,
            "f1":(2*recall*precision/(recall+precision)) if recall is not None and precision is not None and (recall+precision)>0 else None}
