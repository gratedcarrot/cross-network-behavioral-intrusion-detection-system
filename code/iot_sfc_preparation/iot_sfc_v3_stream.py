#!/usr/bin/env python3
"""Frozen V3 external evaluation on IoT-SFC v2 without extracting its ~15GB CSV.

Two phases:
  prepare: stream the official compressed mixed-log CSV, retain ONLY native
           Zeek conn records and their published binary labels, partition UTC
           10-minute bins while preserving every valid conn record.
  score:   visit UTC 10-minute bins in chronological order, sort partitions by
           its real Zeek timestamp, and preserve a >=300s trailing connection
           context across all chunk/bin boundaries. Run the original frozen
           IoT23 model and V3 fusion; neither weights nor thresholds are fitted.

Outputs ONLY aggregate metrics and data-quality information. Never use
type_of_attack/attack/log_timestamp/source_ip as model features.

CAUTION: full mixed dataset is very large. Work directory uses disk space.
"""
from __future__ import annotations
import argparse, collections, csv, datetime, gzip, hashlib, json, math, os
import sys, time, zipfile, contextlib
from pathlib import Path
from collections import Counter, defaultdict, OrderedDict

EXPECTED_ZIP_MD5 = "f4f5d496169670e9774d64127c117a48"
INNER_CSV = "iot_dataset_complete.csv"
SECONDS = 300.
HEADER = (
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
    "proto", "service", "duration", "orig_bytes", "resp_bytes",
    "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes",
    "conn_state", "history", "missed_bytes", "label", "type_of_attack",
)
ORIG = {
    "id.orig_h": "orig_h", "id.orig_p": "orig_p",
    "id.resp_h": "resp_h", "id.resp_p": "resp_p",
    "label": "attack",
}
METHODS = [
    "IoT AI >=0.5",
    "Old AI AND K70",
    "Simple S0 suppression",
    "S0-aware scan rescue",
    "V3 learned fusion",
]
CM_KEYS=("TP","FN","FP","TN")
def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()
def md5(path):
    h=hashlib.md5()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

class BinWriters:
    def __init__(self, directory, maxopen=10):
        self.directory=directory
        self.maxopen=maxopen
        self.cache=OrderedDict()
        self.files=set()
    def write(self,hour,row):
        if hour in self.cache:
            stream,wr=self.cache.pop(hour)
            self.cache[hour]=(stream,wr)
        else:
            path=self.directory/f"{hour}.csv.gz"
            new = not path.exists()
            stream=gzip.open(path,"at",encoding="utf-8",newline="",compresslevel=1)
            wr=csv.writer(stream,lineterminator="\n")
            if new:wr.writerow(HEADER)
            self.cache[hour]=(stream,wr)
            self.files.add(hour)
            if len(self.cache)>self.maxopen:
                _,(old,_) = self.cache.popitem(last=False)
                old.close()
        self.cache[hour][1].writerow(row)
    def close(self):
        for stream,_ in self.cache.values():stream.close()
        self.cache.clear()

def prepare(args):
    import array
    import numpy as np
    root=Path(args.work).expanduser().resolve()
    part=root/"hours"
    if part.exists() and list(part.glob("*.csv.gz")):
        raise SystemExit(f"Refusing to overwrite existing hourly partitions: {part}")
    root.mkdir(parents=True,exist_ok=True); part.mkdir(exist_ok=True)
    zippath=Path(args.zip).expanduser().resolve()
    if not zippath.exists():raise SystemExit(f"Archive not found: {zippath}")
    archive_md5=md5(zippath)
    if archive_md5.lower()!=EXPECTED_ZIP_MD5:
        raise SystemExit(
            f"Archive MD5 mismatch: got {archive_md5}, expected {EXPECTED_ZIP_MD5}. "
            "Verify this is the official IoT-SFC v2 ZIP before proceeding."
        )
    print("Archive MD5 confirmed:",archive_md5, flush=True)
    counts=Counter(); by_hour=Counter(); categories=Counter()
    by_log=Counter(); labels=Counter(); protocol=Counter()
    bad={"bad_field_count":0,"missing_uid":0,"invalid_timestamp":0}
    writers=BinWriters(part,args.max_open_files)
    uidfile=root/"uid_fingerprints.u64"
    bin_names={}
    accepted=("0","1","0.0","1.0")
    csv.field_size_limit(min(sys.maxsize, 2**31-1))
    total=0
    try:
        with zipfile.ZipFile(zippath) as archive:
            names=archive.namelist()
            if INNER_CSV not in names:
                raise ValueError(f"Expected {INNER_CSV!r}, found {names[:15]}")
            with archive.open(INNER_CSV) as raw:
                import io
                with io.TextIOWrapper(raw,encoding="utf-8-sig",errors="replace",newline="") as text:
                    reader=csv.reader(text)
                    head=next(reader)
                    pos={k:i for i,k in enumerate(head)}
                    required=set([ORIG.get(x,x) for x in HEADER]+["log_type"])
                    missing=sorted(required-set(pos))
                    if missing:raise ValueError("CSV missing required columns: "+str(missing))
                    if len(head)!=88:
                        raise ValueError(f"Expected 88 columns but got {len(head)}")
                    ids=[pos[ORIG.get(x,x)] for x in HEADER]
                    poslog=pos["log_type"]
                    with uidfile.open("wb",buffering=2**20) as idsink:
                        for row in reader:
                            total+=1
                            if len(row)!=len(head):
                                bad["bad_field_count"]+=1
                                continue
                            logtype=row[poslog].strip().lower()
                            by_log[logtype or "(empty)"]+=1
                            if logtype not in ("conn","conn.log"):continue
                            uid=row[pos["uid"]].strip()
                            if not uid:
                                bad["missing_uid"]+=1
                                continue
                            try:
                                t=float(row[pos["ts"]])
                                if not math.isfinite(t) or not (1000000000<t<2500000000):
                                    raise ValueError("timestamp out of range")
                                hourid=int(t//600)
                            except (ValueError, OverflowError):
                                bad["invalid_timestamp"]+=1
                                continue
                            if hourid not in bin_names:
                                bin_names[hourid]=datetime.datetime.fromtimestamp(
                                   hourid*600,datetime.timezone.utc).strftime("%Y-%m-%d_%H%M")
                            hr=bin_names[hourid]
                            values=[row[i] for i in ids]
                            writers.write(hr,values)
                            counts["valid_conn"]+=1
                            by_hour[hr]+=1
                            label=values[-2].strip()
                            labels[label or "(empty)"]+=1
                            categories[(label or "(empty)", values[-1].strip() or "(empty)")]+=1
                            protocol[values[6].strip() or "(empty)"]+=1
                            idsink.write(hashlib.blake2b(uid.encode("utf-8"),digest_size=8).digest())
                            if total%5000000==0:
                                print(f"Rows read: {total:,}, conn rows: {counts['valid_conn']:,}",
                                      flush=True)
    finally:
        writers.close()
    # Independent of uid labels; 64-bit digest collision is possible in theory,
    # so any repeated digest blocks scoring pending exact string resolution.
    with uidfile.open("rb") as f:
        ids=np.fromfile(f,dtype="<u8")
    ids.sort()
    dup_hashes=int(np.sum(ids[1:]==ids[:-1])) if len(ids)>1 else 0
    del ids
    uidfile.unlink()
    status="audit_pass" if dup_hashes==0 and sum(bad.values())==0 and (
        labels["0"]+labels["1"]+labels["0.0"]+labels["1.0"]>0) else "audit_review_required"
    report={
       "status":status, "zip_md5":archive_md5,
       "source_zip_basename":zippath.name,
       "expected_inner_name":INNER_CSV,
       "dataset_records_all_log_types":total,
       "conn_records_valid":int(counts["valid_conn"]),
       "log_type_counts":dict(by_log),
       "binary_labels_in_conn_rows":dict(labels),
       "conn_attack_type_counts":[{"label":label,"type_of_attack":attack,"N":v}
                                  for (label,attack),v in sorted(categories.items(),
                                         key=lambda x:-x[1])],
       "protocol_counts":dict(protocol),
       "utc_10minute_partition_counts":dict(sorted(by_hour.items())),
       "partitions":len(by_hour),
       "partition_minutes":10,
       "bad_rows":bad,
       "duplicate_uid_64bit_digests":dup_hashes,
       "label_valid_values":list(accepted),
       "notes":[
         "One row retained per native Zeek conn event; other log types excluded.",
         "All valid conn rows, including unlabeled, are used for temporal history.",
         "Labels are copied only from the published attack column.",
         "Part files are partitioned by Zeek ts UTC, NOT log_timestamp (local hour).",
         "UID duplicate check uses 64-bit BLAKE2b digests; any collisions need exact review.",
         "Unlabeled or unrecognized labels are excluded from scoring, not treated as benign.",
         "Attack sessions were NOT used to relabel traffic.",
       ],
    }
    manifest=root/"preparation_manifest.json"
    manifest.write_text(json.dumps(report,indent=2))
    print("Prepared",counts['valid_conn'],"native conn records in",len(by_hour),"UTC 10-minute partitions",flush=True)
    print("Audit status:",status,"--",manifest,flush=True)
    if status!="audit_pass":
        print("Review audit before scoring; skipped/duplicate rows could affect validity.",
              flush=True)
    return report

def metrics_from(cm):
    tp,fn,fp,tn=(int(cm.get(k,0)) for k in CM_KEYS)
    p=tp/(tp+fp) if tp+fp else None
    r=tp/(tp+fn) if tp+fn else None
    fpr=fp/(fp+tn) if fp+tn else None
    f1=(2*p*r/(p+r)) if p is not None and r is not None and p+r else None
    return {"TP":tp,"FN":fn,"FP":fp,"TN":tn,"recall":r,"fpr":fpr,
            "precision":p,"f1":f1}
def update_counts(counter,y,flag):
    import numpy as np
    counter["TP"]+=int(np.sum(y & flag))
    counter["FN"]+=int(np.sum(y & ~flag))
    counter["FP"]+=int(np.sum(~y & flag))
    counter["TN"]+=int(np.sum(~y & ~flag))

def score(args):
    import numpy as np
    import pandas as pd
    import joblib
    modeldir=Path(args.model_dir).expanduser().resolve()
    sys.path.insert(0,str(modeldir))
    from v3_core import frozen_ai_prob,features,score_v3
    root=Path(args.work).expanduser().resolve()
    prep=json.loads((root/"preparation_manifest.json").read_text())
    if prep["status"]!="audit_pass":
        raise SystemExit("Preparation failed data-quality gate; inspect preparation_manifest.json.")
    sourcep=modeldir/"models/iot23_temporal_frozen.pkl"
    fusionp=modeldir/"models/v3_fusion_frozen.joblib"
    source=joblib.load(sourcep)
    fusion=joblib.load(fusionp)
    if sha256(sourcep)!=fusion["source_sha256"]:
        raise SystemExit("Frozen source SHA256 mismatch; refusing evaluation.")
    if not (float(fusion["threshold"])==0.07783354128977198):
        raise SystemExit("Version 3 cutoff differs from frozen registered value.")
    hourly=sorted((root/"hours").glob("*.csv.gz"))
    if not hourly:raise SystemExit("No prepared UTC-hour conn partitions.")
    overall=defaultdict(Counter)
    by_type=defaultdict(lambda:defaultdict(Counter))
    by_day=defaultdict(lambda:defaultdict(Counter))
    by_hour=defaultdict(lambda:defaultdict(Counter))
    cat_n=Counter()
    discard=Counter()
    partitions_evaluated=0
    history=pd.DataFrame(columns=HEADER)
    prev_bin=None
    for j,path in enumerate(hourly):
        df=pd.read_csv(path,compression="gzip",dtype=str,keep_default_na=False,
                       na_filter=False,low_memory=False)
        if list(df.columns)!=list(HEADER):
            raise ValueError(f"Partition {path} has changed feature schema")
        ts=pd.to_numeric(df["ts"],errors="raise").to_numpy(dtype=np.float64)
        if not np.isfinite(ts).all():
            raise ValueError(f"Invalid timestamp in {path}")
        order=np.argsort(ts,kind="stable")
        df=df.iloc[order].reset_index(drop=True)
        ts=ts[order]
        if np.unique(df.uid).size!=len(df):
            raise ValueError(f"Repeated uid inside {path} (cannot score until audited)")
        hour_name=path.name.removesuffix(".csv.gz")
        date=hour_name[:10]
        if prev_bin is not None and (int(ts[0]//600)-prev_bin)>1:
            history=history.iloc[0:0].copy()
        prev_bin=int(ts[-1]//600)
        pos=0
        while pos<len(df):
            end=min(pos+args.batch_size,len(df))
            # Never split exactly equal timestamps across batches, since V3
            # trailing_counts treats simultaneous same-key events together.
            while end<len(df) and ts[end]==ts[end-1]:
                end+=1
            current=df.iloc[pos:end].copy()
            start=float(ts[pos])
            if len(history):
                hts=pd.to_numeric(history["ts"],errors="raise")
                history=history.loc[hts>=start-SECONDS].copy()
            # Historical rows only contribute to temporal keys; do not score
            # their AI again, and never leak future labels into features.
            ncontext=len(history)
            combined=pd.concat((history,current),ignore_index=True,sort=False)
            ai_new=frozen_ai_prob(current,source)
            ai_vec=np.concatenate((np.zeros(ncontext,dtype=np.float32),ai_new))
            x,diagnostics=features(combined,source,ai=ai_vec)
            x=x.iloc[ncontext:].reset_index(drop=True)
            d=diagnostics.iloc[ncontext:].reset_index(drop=True)
            p3=score_v3(x,fusion)
            s0=d.is_s0.to_numpy(bool)
            rate=d.rate300.to_numpy()
            fanout=d.s0_fanout300.to_numpy()
            flags={
                "IoT AI >=0.5":ai_new>=.5,
                "Old AI AND K70":(ai_new>=.5)&(rate>=70),
                "Simple S0 suppression":(ai_new>=.5)&~s0,
                "S0-aware scan rescue":((ai_new>=.5)&~s0)|(
                    (ai_new>=.5)&s0&((rate>=70)|(fanout>=20))),
                "V3 learned fusion":p3>fusion["threshold"],
            }
            labs=current.label.str.strip().to_numpy()
            valid=np.isin(labs,["0","1","0.0","1.0"])
            y=np.isin(labs[valid],["1","1.0"])
            cat=current.type_of_attack.astype(str).str.strip().to_numpy()
            cat=np.where(cat=="","(missing)",cat)
            discard["unrecognized_label"]+=int(np.sum(~valid))
            for method,arr in flags.items():
                pred=arr[valid]
                update_counts(overall[method],y,pred)
                update_counts(by_day[date][method],y,pred)
                update_counts(by_hour[hour_name][method],y,pred)
                for attack in np.unique(cat[valid&np.isin(labs,["1","1.0"])]):
                    isattack=valid&np.isin(labs,["1","1.0"])&(cat==attack)
                    n=int(np.sum(isattack))
                    tp=int(np.sum(arr[isattack]))
                    by_type[attack][method]["TP"]+=tp
                    by_type[attack][method]["FN"]+=n-tp
            for attack,n in Counter(cat[valid&np.isin(labs,["1","1.0"])]).items():
                cat_n[attack]+=int(n)
            # Retain only recent *connection rows* (no model probabilities or
            # labels are used for temporal aggregation).
            latest=float(ts[end-1])
            history=combined.loc[pd.to_numeric(combined.ts,errors="raise")>=latest-SECONDS].copy()
            pos=end
        partitions_evaluated+=1
        if (j+1)%12==0 or (j+1)==len(hourly):
            print(f"Processed UTC 10-minute partitions: {j+1}/{len(hourly)}",flush=True)
    overall_out={method:metrics_from(overall[method]) for method in METHODS}
    categories_out={
      attack:{"N":count, "methods":{
        method:{"TP":int(by_type[attack][method]["TP"]),
                "FN":int(by_type[attack][method]["FN"]),
                "recall":(by_type[attack][method]["TP"]/count if count else None)}
        for method in METHODS}}
      for attack,count in sorted(cat_n.items(),key=lambda p:-p[1])
    }
    result={
       "status":"scored_frozen_independent_test",
       "preparation_manifest_sha256":sha256(root/"preparation_manifest.json"),
       "zip_md5":prep["zip_md5"],
       "source_sha256":sha256(sourcep),
       "fusion_sha256":sha256(fusionp),
       "frozen_threshold":float(fusion["threshold"]),
       "model_dir":str(modeldir),
       "timestamp_basis":"Unix seconds in CSV ts; sorted by UTC 10-minute partitions",
       "window_seconds":SECONDS,
       "context_carry_across_partition_boundaries":True,
       "batch_size":args.batch_size,
       "partitions_scored":partitions_evaluated,
       "partition_minutes":10,
       "conn_records_prepared":prep["conn_records_valid"],
       "unknown_label_records_excluded":int(discard["unrecognized_label"]),
       "overall":overall_out,
       "attack_types":categories_out,
       "by_day":{d:{m:metrics_from(cm) for m,cm in mt.items()}
                 for d,mt in sorted(by_day.items())},
       "by_utc_10minute_partition":{h:{m:metrics_from(cm) for m,cm in mt.items()}
                 for h,mt in sorted(by_hour.items())},
       "acceptance":{"recall_min":.85,"fpr_max":.01,
         "pass":bool(
            overall_out["V3 learned fusion"]["recall"] is not None and
            overall_out["V3 learned fusion"]["fpr"] is not None and
            overall_out["V3 learned fusion"]["recall"]>=.85 and
            overall_out["V3 learned fusion"]["fpr"]<=.01),
       },
       "caveats":[
          "Model and fixed threshold were not updated based on IoT-SFC.",
          "Published attack labels were used as-is, not corrected from attack windows.",
          "Originating data merged Zeek events from multiple sensors/nodes.",
          "Flow start timestamps are used for temporal grouping; model bytes/duration"
          " may be available only after flow termination, so latency is NOT validated.",
          "Even if aggregate pass is true, per-attack family failures and labeling"
          " limitations must be reported.",
       ],
    }
    out=Path(args.result).expanduser().resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        bundle.writestr("IoT_SFC_V3_Results.json",json.dumps(result,indent=2))
        bundle.write(root/"preparation_manifest.json",arcname="IoT_SFC_Connection_Audit.json")
    print("All-hours frozen evaluation completed; result:",out,flush=True)
    print("V3:",overall_out["V3 learned fusion"],flush=True)
    print("Acceptance:",result["acceptance"],flush=True)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    p=sub.add_parser("prepare",help="stream mixed ZIP to UTC 10-minute native Zeek conn partitions")
    p.add_argument("--zip",required=True)
    p.add_argument("--work",required=True)
    p.add_argument("--max-open-files",type=int,default=10)
    s=sub.add_parser("score",help="score partitioned native conn rows without fitting")
    s.add_argument("--work",required=True)
    s.add_argument("--model-dir",required=True)
    s.add_argument("--result",required=True)
    s.add_argument("--batch-size",type=int,default=25000)
    args=parser.parse_args()
    if args.mode=="prepare":prepare(args)
    else:score(args)

if __name__=="__main__":main()
