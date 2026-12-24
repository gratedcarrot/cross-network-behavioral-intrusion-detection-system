#!/usr/bin/env python3
"""CIC-IDS2017 Tuesday temporal/protocol-aware fusion diagnostic.
Research-only retrospective benchmark. Does not modify original IoT LightGBM.
Requires: numpy, pandas, joblib, lightgbm. All feature windows are causal.
Example:
python reproduce_temporal_hybrid.py \
 --sensor-zip Tuesday-WorkingHours_SENSOR_LOGS.zip \
 --checksum-zip Tuesday-WorkingHours_SURICATA_CHECKSUM_CONTROL.zip \
 --labels-zip GeneratedLabelledFlows.zip \
 --model iot23_temporal_frozen.pkl --out results_reproduced
"""
import argparse
import collections
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

SECURITY_CATEGORIES = {
    "Attempted Information Leak", "Malware Command and Control Activity Detected",
    "Misc Attack"
}
DEV_TEST_CUT = pd.Timestamp("2017-07-04T14:00:00Z").timestamp()
HIGH_AI = 0.995
SCAN_DISTINCT_TARGETS = 20
DEV_CAP_GATE = 0.002
DEV_CAP_FULL = 0.004


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda:f.read(4*1024*1024),b""):
            h.update(buf)
    return h.hexdigest()


def canonical_key(df,sh,sp,dh,dp,proto):
    a = df[sh].astype(str)+"|"+df[sp].astype(str)
    b = df[dh].astype(str)+"|"+df[dp].astype(str)
    return pd.Series(np.where(a<=b,a+">"+b,b+">"+a),index=df.index)+"|"+df[proto].astype(str).str.lower()


def read_zeek(zippath):
    with zipfile.ZipFile(zippath) as z:
        with z.open("conn.log") as f:
            fields = next(x.decode().strip().split("\t")[1:] for x in f if x.startswith(b"#fields\t"))
        with z.open("conn.log") as f:
            df = pd.read_csv(f,sep="\t",comment="#",names=fields,header=None,dtype=str,na_filter=False)
    df["ts_num"] = pd.to_numeric(df.ts)
    df["minute"] = (df.ts_num//60).astype("int32")
    df["key"] = canonical_key(df,"id.orig_h","id.orig_p","id.resp_h","id.resp_p","proto")
    df["km"] = df.key+"#"+df.minute.astype(str)
    return df


def read_labels(zippath):
    cols={"Source IP","Source Port","Destination IP","Destination Port","Protocol","Timestamp","Label"}
    with zipfile.ZipFile(zippath) as z:
        label_name = next(n for n in z.namelist() if "Tuesday-WorkingHours.pcap_ISCX.csv" in n)
        with z.open(label_name) as f:
            lab = pd.read_csv(f,usecols=lambda c:c.strip() in cols,encoding="utf-8-sig",low_memory=False)
    lab.columns=lab.columns.str.strip()
    dt=pd.to_datetime(lab.Timestamp,format="%d/%m/%Y %H:%M",errors="raise")
    # Verified against original Tuesday Zeek packet start times.
    # Published Tuesday CSV uses 12h timestamps without AM/PM:
    # hours 1-5 correspond to afternoon; local clock lags PCAP UTC by 3 hours.
    lab["minute"]=(dt.astype("int64")//(60*10**9)+3*60+
                   np.where(dt.dt.hour.between(1,5),12*60,0)).astype("int32")
    lab["proto"]=lab.Protocol.map({6:"tcp",17:"udp",1:"icmp"}).fillna("unknown")
    lab["key"]=canonical_key(lab,"Source IP","Source Port","Destination IP","Destination Port","proto")
    lab["km"]=lab.key+"#"+lab.minute.astype(str)
    return lab


def assign_labels(df,lab):
    group=lab.groupby("km").agg(n_label=("km","size"),unique_label=("Label","nunique"),label=("Label","first"))
    counts=df.groupby("km").size()
    df["label"]=df.km.map(group.label)
    df["unique_label"]=df.km.map(group.unique_label)
    df["n_label"]=df.km.map(group.n_label)
    df["n_zeek"]=df.km.map(counts)
    df["valid"]=df.unique_label.eq(1)
    df["strict"]=df.valid & df.n_label.eq(1) & df.n_zeek.eq(1)
    df["y"]=df.valid & df.label.ne("BENIGN")
    return group


def frozen_ai_prob(df,modelpath):
    bundle=joblib.load(modelpath)  # trusted experiment artifact only
    model=bundle["model"]
    model.set_params(n_jobs=1)
    numerics=bundle["numeric"]; categoricals=bundle["protocols"]
    p=np.empty(len(df),dtype=np.float32)
    for start in range(0,len(df),25000):
        end=min(start+25000,len(df))
        X=df.iloc[start:end][numerics+categoricals].copy()
        for col in numerics:
            X[col]=np.log1p(np.clip(
                pd.to_numeric(X[col].replace("-",np.nan),errors="coerce").fillna(0),
                0,1e12))
        for col in categoricals: X[col]=X[col].fillna("unknown").astype(str)
        X=pd.get_dummies(X,columns=categoricals,dtype=np.uint8).reindex(
            columns=bundle["features"],fill_value=0)
        p[start:end]=model.predict_proba(X,num_threads=1)[:,1]
    return p,bundle


def causal_rate300(df):
    ts=df.ts_num.to_numpy(np.float64)
    grp,_=pd.factorize(pd.MultiIndex.from_frame(
        df[["id.orig_h","id.resp_h","id.resp_p","proto"]]),sort=False)
    order=np.lexsort((ts,grp))
    sgrp=grp[order];st=ts[order]
    count=np.empty(len(df),dtype=np.int32)
    boundaries=np.r_[0,np.flatnonzero(sgrp[1:]!=sgrp[:-1])+1,len(df)]
    for s,e in zip(boundaries[:-1],boundaries[1:]):
        v=st[s:e]
        count[order[s:e]]=np.arange(e-s)-np.searchsorted(v,v-300,side="left")+1
    return count


def causal_s0_distinct_targets(df):
    ts=df.ts_num.to_numpy(np.float64)
    src=df["id.orig_h"].to_numpy(dtype=object)
    dst=df["id.resp_h"].to_numpy(dtype=object)
    s0=(df.proto.eq("tcp")&df.conn_state.eq("S0")).to_numpy()
    q=collections.defaultdict(collections.deque)
    cnt=collections.defaultdict(collections.Counter)
    out=np.zeros(len(df),dtype=np.int32)
    for j in np.argsort(ts,kind="stable"):
        if not s0[j]:continue
        s=src[j]; d=dst[j]; now=ts[j]
        one=q[s]; counts=cnt[s]
        while one and one[0][0]<now-300:
            _,old=one.popleft()
            counts[old]-=1
            if counts[old]==0:del counts[old]
        one.append((now,d));counts[d]+=1
        out[j]=len(counts)
    return out


def security_keys(zippath):
    keys=set()
    categories=collections.Counter()
    event_total=0
    selected=[]
    with zipfile.ZipFile(zippath) as z:
        with z.open("eve_flow_alert_minimal.json") as f:
            for raw in f:
                if b'"event_type":"alert"' not in raw: continue
                e=json.loads(raw);event_total+=1
                alert=e.get("alert") or {}
                cat=alert.get("category","")
                categories[cat]+=1
                if cat not in SECURITY_CATEGORIES:continue
                flow=e.get("flow") or {}
                sh=flow.get("src_ip",e.get("src_ip"))
                sp=str(flow.get("src_port",e.get("src_port")))
                dh=flow.get("dest_ip",e.get("dest_ip"))
                dp=str(flow.get("dest_port",e.get("dest_port")))
                proto=e.get("proto","").lower()
                a=f"{sh}|{sp}"; b=f"{dh}|{dp}"
                minute=int(pd.to_datetime(flow.get("start",e.get("timestamp")),utc=True).timestamp()//60)
                key=f"{min(a,b)}>{max(a,b)}|{proto}#{minute}"
                keys.add(key)
                selected.append({"category":cat,"signature":alert.get("signature"),
                                "signature_id":alert.get("signature_id"),"key":key})
    return keys,categories,event_total,selected


def counts_metrics(y,p):
    y=np.asarray(y,dtype=bool);p=np.asarray(p,dtype=bool)
    tp=int((y&p).sum()); fn=int((y&~p).sum())
    fp=int((~y&p).sum()); tn=int((~y&~p).sum())
    prec=tp/(tp+fp) if tp+fp else None
    rec=tp/(tp+fn) if tp+fn else None
    return {"TP":tp,"FN":fn,"FP":fp,"TN":tn,
            "recall":rec,"fpr":fp/(fp+tn) if fp+tn else None,
            "precision":prec,"f1":2*rec*prec/(rec+prec) if rec is not None and prec is not None and rec+prec else None}


def choose_k(dev,dev_cap,kind):
    y=dev.y.to_numpy(bool)
    # Tune only against FTP-development data.
    max_fp=int(np.floor((~y).sum()*dev_cap))
    p=dev.ai_prob.to_numpy()
    c=dev.rate300.to_numpy()
    s=(dev.scan20|dev.security_high).to_numpy(bool)
    best=None
    for K in range(1,301):
        if kind=="simple":
            pred=(p>=.5)&(c>=K)
        elif kind=="full":
            pred=(p>=HIGH_AI)|((p>=.5)&(c>=K))|s
        else:raise ValueError(kind)
        fp=int((~y & pred).sum())
        tp=int((y & pred).sum())
        if fp<=max_fp and (best is None or tp>best[0] or (tp==best[0] and K>best[1])):
            best=(tp,K,fp)
    if best is None:raise RuntimeError("No valid K satisfies development FPR cap")
    return best[1],{"development_fpr_cap":dev_cap,"max_fp":max_fp,"ftp_tp":best[0],"ftp_fp":best[2]}


def bootstrap_ci(d,methods,n=2000,block=300,seed=20261216):
    lab=d.y.to_numpy(bool)
    code,inv=np.unique((d.ts_num//block).astype("int64"),return_inverse=True)
    rng=np.random.default_rng(seed)
    sample=rng.integers(0,len(code),(n,len(code)))
    res={}
    for k in methods:
        p=d[k].to_numpy(bool)
        comp={}
        for cn,flag in {"tp":lab&p,"fn":lab&~p,"fp":~lab&p,"tn":~lab&~p}.items():
            comp[cn]=np.bincount(inv,weights=flag.astype(np.int8),minlength=len(code))[sample].sum(axis=1)
        tp,fn,fp,tn=(comp[x] for x in ("tp","fn","fp","tn"))
        with np.errstate(invalid="ignore",divide="ignore"):
            reca=np.where(tp+fn, tp/(tp+fn),np.nan)
            fpr=fp/(fp+tn)
            prec=np.where(tp+fp,tp/(tp+fp),np.nan)
        res[k]={"recall_ci95":np.nanpercentile(reca,[2.5,97.5]).tolist(),
                "fpr_ci95":np.nanpercentile(fpr,[2.5,97.5]).tolist(),
                "precision_ci95":np.nanpercentile(prec,[2.5,97.5]).tolist()}
    return res


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--sensor-zip",required=True)
    ap.add_argument("--checksum-zip",required=True)
    ap.add_argument("--labels-zip",required=True)
    ap.add_argument("--model",required=True)
    ap.add_argument("--out",default="temporal_hybrid_reproduced")
    a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    z=read_zeek(a.sensor_zip)
    l=read_labels(a.labels_zip)
    lg=assign_labels(z,l)
    z["ai_prob"],bundle=frozen_ai_prob(z,a.model)
    z["ai05"]=z.ai_prob>=.5
    z["rate300"]=causal_rate300(z)
    z["s0"]=z.proto.eq("tcp")&z.conn_state.eq("S0")
    z["scan20"]=z.s0&(causal_s0_distinct_targets(z)>=SCAN_DISTINCT_TARGETS)
    keys,categories,total_alerts,selected=security_keys(a.checksum_zip)
    z["security_high"]=z.km.isin(keys)
    z["period"]=np.where(z.ts_num<DEV_TEST_CUT,"FTP_development","SSH_test")
    dev=z[z.valid & z.period.eq("FTP_development")]
    k1,select1=choose_k(dev,DEV_CAP_GATE,"simple")
    k2,select2=choose_k(dev,DEV_CAP_FULL,"full")
    z["behavior_only"]=z.rate300>=k1
    z["temporal_gate"]=z.ai05&(z.rate300>=k1)
    z["confidence_aware_no_suri"]=(z.ai_prob>=HIGH_AI)|(z.ai05&(z.rate300>=k2))|z.scan20
    z["confidence_aware"]=z.confidence_aware_no_suri|z.security_high
    methods=["ai05","behavior_only","s0","security_high","temporal_gate",
             "confidence_aware_no_suri","confidence_aware"]
    result=[]
    for scope in ["valid","strict"]:
        for period in ["FTP_development","SSH_test"]:
            d=z[z[scope] & z.period.eq(period)]
            for method in methods:
                result.append({"scope":scope,"period":period,"method":method,"n":len(d),
                               **counts_metrics(d.y,d[method])})
    # A group can contain several Zeek rows: count one group positive if any row flagged.
    gg=z[z.valid].groupby("km",sort=False).agg(
        period=("period","first"),label=("label","first"),y=("y","first"),
        **{m:(m,"max") for m in methods})
    for period in ["FTP_development","SSH_test"]:
        d=gg[gg.period.eq(period)]
        for method in methods:
            result.append({"scope":"homogeneous_groups","period":period,"method":method,
                           "n":len(d),**counts_metrics(d.y,d[method])})
    pd.DataFrame(result).to_csv(out/"method_comparison.csv",index=False)
    ci=bootstrap_ci(z[z.valid & z.period.eq("SSH_test")],
                    ["ai05","temporal_gate","confidence_aware"])
    label_summary={
        "Zeek_total":len(z),"CIC_csv_rows":len(l),
        "Zeek_homogeneous_rows":int(z.valid.sum()),
        "Zeek_strict_rows":int(z.strict.sum()),
        "Zeek_homogeneous_malicious":int(z.y.sum()),
        "label_five_tuple_minute_groups":len(lg),
        "ambiguous_label_groups":int(lg.unique_label.gt(1).sum()),
        "matched_ambiguous_groups":int((lg.unique_label.gt(1)&lg.index.isin(z.km)).sum()),
        "FTP_development_rows":int((z.valid&z.period.eq("FTP_development")).sum()),
        "SSH_test_rows":int((z.valid&z.period.eq("SSH_test")).sum())
    }
    report={
        "status":"retrospective exploratory test; not independent network validation",
        "metrics_observation_unit":"Zeek connection rows with homogeneous five-tuple/minute CIC labels",
        "split_utc":"2017-07-04 14:00:00 UTC",
        "chosen_k_gate":k1,"chosen_k_full":k2,
        "selection_simple":select1,"selection_full":select2,
        "sensor_alerts_checksum_control":total_alerts,
        "sensor_alert_categories":dict(categories),
        "selected_security_alerts":selected,
        "confidence_aware_high_ai_probability":HIGH_AI,
        "scan_distinct_destinations_threshold":SCAN_DISTINCT_TARGETS,
        "uncertainty_method":"2000 bootstrap replicates by 5-minute blocks; descriptive only",
        "bootstrap_5min":ci,"label_summary":label_summary,
        "source_sha256":{
            "sensor_zip":file_sha256(a.sensor_zip),
            "checksum_zip":file_sha256(a.checksum_zip),
            "labels_zip":file_sha256(a.labels_zip),
            "frozen_model":file_sha256(a.model)
        },
        "notes":[
          "CIC timestamp conversion assumes date day-first, UTC offset +3h and +12h for hours 1-5; verify independently.",
          "Only homogeneous-label five-tuple/minute matches retained; strict subset is highly selective.",
          "No model retraining. Temporal thresholds are calibrated on CIC FTP development flows: not a zero-shot cross-network test.",
          "The Tuesday file and labels have been inspected previously; SSH results are retrospective time-held-out, not an entirely blind external validation.",
          "IoT source IPs, target port numbers, and CIC labels are not included in individual-flow ML predictors.",
          "Suricata category-based alerts may be noisy; adding them is a hypothesis under test, not proof of confidence.",
          "Large numbers of connections come from a few campaigns; row-level iid assumptions do not hold."
        ]
    }
    (out/"audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({"K_gate":k1,"K_full":k2,"label_summary":label_summary,
                      "SSH_test":[r for r in result if r["scope"]=="valid" and r["period"]=="SSH_test"],
                      "suricata_security_alerts":len(selected)},indent=2))

if __name__=="__main__":
    main()
