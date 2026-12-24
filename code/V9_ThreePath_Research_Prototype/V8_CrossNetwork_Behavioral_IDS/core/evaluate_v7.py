#!/usr/bin/env python3
"""V7 source-calibrated scanning branch and V6 shadow baseline, paired evaluation.

WARNING: CTU/UWF/IoT-SFC have been inspected in earlier experiments.
Treat them as retrospective development benchmarks; do not call them blind.
Detector interfaces only accept SENSOR FIELDS. Labels enter metrics afterward.
"""
from __future__ import annotations
import argparse, collections, hashlib, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from adaptive_repr import SIGNALS, predict_source
from adaptive_guard_v6 import AdaptiveNormality as V6Guard
from online_features import Causal300, build_features
from v7_behavior import CausalBehavior300, score_scan
from evaluate_v5 import load_ctu, load_uwf, CSV_HEADER

METHODS=("v5_source_combined","v6_shadow_guard","v7_scan_only",
         "v7_guard_or_scan", "v7_source_or_scan")
def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1048576),b''):h.update(buf)
    return h.hexdigest()

def cm(y, flag):
    y=np.asarray(y,dtype=np.int8)
    flag=np.asarray(flag,dtype=bool)
    valid=y>=0
    yy=y[valid]==1;pp=flag[valid]
    return collections.Counter({
        "TP":int(np.sum( yy & pp)), "FN":int(np.sum( yy & ~pp)),
        "FP":int(np.sum(~yy & pp)), "TN":int(np.sum(~yy & ~pp)),
    })

def report(c):
    tp,fn,fp,tn=[int(c.get(k,0)) for k in ("TP","FN","FP","TN")]
    return {"TP":tp,"FN":fn,"FP":fp,"TN":tn,
            "recall":tp/(tp+fn) if tp+fn else None,
            "fpr":fp/(fp+tn) if fp+tn else None,
            "precision":tp/(tp+fp) if tp+fp else None}

class Scorer:
    def __init__(self,source,scan,chunk_size=10000):
        self.source=source;self.scan=scan
        self.chunk_size=int(chunk_size)
        self.history=Causal300();self.behavior=CausalBehavior300()
        self.adapter=V6Guard(source)
        self.counters=collections.defaultdict(collections.Counter)
        self.protocol=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.day=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.family=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
        self.rows=0;self.unknown=0;self.eligible_scans=0
        self.prev_bin=None;self.bins=0

    def process_bin(self, d, y, families):
        if len(d)==0:return
        # Stable chronological ordering. The *only* columns accepted by the
        # inference engines are unlabelled Zeek sensor columns.
        tt=pd.to_numeric(d.ts,errors='raise').to_numpy(float)
        order=np.argsort(tt,kind='stable')
        sensor=d.iloc[order][list(SIGNALS)].reset_index(drop=True)
        y=np.asarray(y,dtype=np.int8)[order]
        families=np.asarray(families,dtype=str)[order]
        ts=pd.to_numeric(sensor.ts).to_numpy(float)
        if np.any(np.diff(ts)<0):raise AssertionError("sort failure")
        b=int(ts[0]//600)
        if np.any((ts//600).astype(np.int64)!=b):raise ValueError("mixed 10-minute bins")
        if self.prev_bin is not None and b<self.prev_bin:
            raise ValueError("nonchronological bins")
        self.prev_bin=b;self.bins+=1

        scorearrays=collections.defaultdict(list)
        embeddings=[];probs=[];contexts=[]
        for lo in range(0,len(sensor),self.chunk_size):
            batch=sensor.iloc[lo:lo+self.chunk_size]
            counts=self.history.update(batch)
            Xbase=build_features(batch,counts)
            src=predict_source(Xbase,self.source)
            behavior=self.behavior.update(batch)
            scan_scores,scan_alerts=score_scan(behavior,self.scan)
            scorearrays["v5_source_combined"].append(src["source_combined"])
            scorearrays["v7_scan_only"].append(scan_alerts)
            embeddings.append(src["emb"]);probs.append(src["prob"])
            contexts.append(src["context"])
            self.eligible_scans+=int((scan_scores > 0).sum())  # diagnostics only
        v6=self.adapter.predict_bin(np.concatenate(embeddings),
                np.concatenate(probs),np.concatenate(contexts))["alert"]
        base=np.concatenate(scorearrays["v5_source_combined"])
        scan=np.concatenate(scorearrays["v7_scan_only"])
        methods={"v5_source_combined":base,"v6_shadow_guard":v6,
                 "v7_scan_only":scan,
                 "v7_guard_or_scan":v6|scan,
                 "v7_source_or_scan":base|scan}
        when=pd.to_datetime(ts[0],unit="s",utc=True).strftime("%Y-%m-%d")
        proto=sensor.proto.str.lower().to_numpy(str)
        valid=y>=0
        self.unknown+=int((~valid).sum());self.rows+=len(y)
        for name,alerts in methods.items():
            self.counters[name].update(cm(y,alerts))
            self.day[when][name].update(cm(y,alerts))
            for p in np.unique(proto[valid]):
                idx=(proto==p)&valid
                self.protocol[p][name].update(cm(y[idx],alerts[idx]))
            for f in np.unique(families[y==1]):
                idx=(families==f)&(y==1)
                # attack-only metrics; no per-family FPR
                self.family[str(f)][name].update(
                    {"TP":int(alerts[idx].sum()),
                     "FN":int((~alerts[idx]).sum())})

    def finish(self):
        return {
           "counts":{"rows":self.rows,"unknown":self.unknown,
               "malicious":int(self.counters["v6_shadow_guard"]["TP"]
                              +self.counters["v6_shadow_guard"]["FN"]),
               "benign":int(self.counters["v6_shadow_guard"]["FP"]
                           +self.counters["v6_shadow_guard"]["TN"])},
           "methods":{k:report(self.counters[k]) for k in METHODS},
           "by_protocol":{p:{k:report(v[k]) for k in METHODS}
                           for p,v in sorted(self.protocol.items())},
           "by_day":{day:{k:report(v[k]) for k in METHODS}
                     for day,v in sorted(self.day.items())},
           "by_attack_family":{family:{k:report(v[k]) for k in METHODS}
                               for family,v in sorted(self.family.items())},
           "v6_adapter_audit":self.adapter.audit(),
           "v7_history_audit":{"source_events":self.behavior.total,
               "maximum_active_behaviors":self.behavior.peak,
               "original_v5_history_events":self.history.total,
               "chronological_bins":self.bins}
        }

def run(mode,path,scorer):
    if mode in ("ctu","uwf"):
        raw,y,families,info=(load_ctu(path) if mode=="ctu" else load_uwf(path))
        ts=pd.to_numeric(raw.ts).to_numpy(float)
        order=np.argsort(ts,kind="stable")
        binid=np.floor(ts[order]/600).astype(np.int64)
        bounds=np.r_[0,np.flatnonzero(binid[1:]!=binid[:-1])+1,len(order)]
        for j,(start,end) in enumerate(zip(bounds[:-1],bounds[1:])):
            ix=order[start:end]
            scorer.process_bin(raw.iloc[ix],y[ix],families[ix])
            if (j+1)%100==0:print("bins",j+1,"/",len(bounds)-1,flush=True)
        return {"source_info":info}
    root=Path(path)
    manifest=json.loads((root/"preparation_manifest.json").read_text())
    if manifest.get("status")!="audit_pass" or manifest.get("duplicate_uid_64bit_digests")!=0:
        raise ValueError("Only audited, unique-UID IoT-SFC prepared input is allowed")
    files=sorted((root/"hours").glob("*.csv.gz"))
    if not files:raise ValueError("Prepared 10-minute partitions missing")
    for j,file in enumerate(files):
        d=pd.read_csv(file,compression="gzip",dtype=str,
                    keep_default_na=False,low_memory=False)
        if list(d.columns)!=CSV_HEADER:raise ValueError("Unexpected IoT-SFC fields")
        yy=d.label.astype(str).str.strip().to_numpy(str)
        y=np.where(np.isin(yy,("1","1.0")),1,
           np.where(np.isin(yy,("0","0.0")),0,-1)).astype(np.int8)
        scorer.process_bin(d,y,d.type_of_attack.astype(str).to_numpy(str))
        if (j+1)%20==0 or j+1==len(files):
            print(f"{j+1}/{len(files)} bins; {scorer.rows:,} connections",flush=True)
    if scorer.rows!=manifest["conn_records_valid"]:
        raise ValueError("Manifest count mismatch")
    return {"prepared_source_archive_md5":manifest.get("source_archive_md5",manifest.get("zip_md5")),
            "prepared_unique_connections":manifest["conn_records_valid"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=("ctu","uwf","iot-sfc"))
    p.add_argument("--input",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--chunk-size",type=int,default=10000)
    p.add_argument("--model-dir",default=str(Path(__file__).resolve().parent.parent/"models"))
    a=p.parse_args()
    folder=Path(a.model_dir)
    v5path=folder/"v5_source_encoder.joblib"
    scanpath=folder/"v7_scan_behavior.joblib"
    if not v5path.exists() or not scanpath.exists():raise FileNotFoundError("Models missing")
    source=joblib.load(v5path);scan=joblib.load(scanpath)
    if source["version"]!="5.0.0-adaptive-representation" or scan["version"]!="7.0-source-behavior":
        raise ValueError("Model version mismatch")
    scorer=Scorer(source,scan,a.chunk_size)
    provenance=run(a.mode,a.input,scorer)
    result=scorer.finish()
    result.update({"dataset":a.mode,"source_info":provenance,
         "model_sha256":{"v5":sha256(v5path),"v7_scan":sha256(scanpath)},
         "v7_scan_source_calibration":scan["source_calibration"],
         "v7_scan_threshold":scan["threshold"],
         "target_labels_used_during_training_or_inference":False,
         "dataset_previously_inspected":True,
         "role":"retrospective development stress test; NOT blind independent validation",
         "target_recall":.85,"reference_fpr":.05,
         "warnings":[
           "Source-only benign calibration cannot guarantee cross-network FPR.",
           "CTU/UWF/IoT-SFC previously inspected and are not blind tests.",
           "Attack family TP-only cannot independently give per-family FPR.",
           "Model adaptation can be disabled by strict V6 shadow veto; report accepted refits.",
           "IoT-SFC warmup includes attack-labeled records but labels do not guide adaptation.",
           "One scan alarm per flow differs from attack-session-level detection."
         ]})
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps({"dataset":a.mode,"methods":result["methods"],
           "v6_promoted_refits":result["v6_adapter_audit"].get("local_model_refits")},indent=2),
          flush=True)
    print("Saved:",output,flush=True)

if __name__=="__main__":main()
