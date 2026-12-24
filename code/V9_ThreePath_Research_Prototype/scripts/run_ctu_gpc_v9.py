#!/usr/bin/env python3
"""Evaluate CTU GPC-1-1 native labeled Zeek connections with frozen V9.

Reads raw Zeek TSV line by line into an on-disk SQLite store, scores in
timestamp order, and never uses labels for predictions, fitting, or selection.
The script reports eligibility including available benign TCP connections.

The data can contain "Unknown" and "Background"; those records remain in
causal traffic history but are excluded from recall/FPR denominators.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import joblib

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "V8_CrossNetwork_Behavioral_IDS" / "core"))
from adaptive_repr import SIGNALS
from v9.evidence_guard import make_v9_evaluator, finish_v9

MODEL_SHA256="735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675"
BENCHMARK="CTU-Capture-Malicious-Malware-GPC-1-1"
STATUS = re.compile(r"(?<![A-Za-z0-9_])(malicious|benign|background|unknown)(?![A-Za-z0-9_])", re.I)
EXPLICIT_LABELS=("label","label_binary","status","binary_label")
FAMILY_NAMES=("detailedlabel","detailed-label","detailed_label","type_of_attack","attack_type")
NON_FINITE={float("inf"),float("-inf")}

def hashfile(file):
    h=hashlib.sha256()
    with open(file,"rb") as f:
        for piece in iter(lambda:f.read(2**20),b""):
            h.update(piece)
    return h.hexdigest()

def schema(f):
    fields=None
    for raw in f:
        if raw.startswith(b"#fields\t"):
            fields=raw.decode("utf-8","replace").rstrip("\r\n").split("\t")[1:]
            break
        if not raw.startswith(b"#"):
            raise ValueError("Expected #fields header before data in native Zeek log.")
    if not fields: raise ValueError("No Zeek #fields header found.")
    return fields

def get_labels(items, names):
    # Recognize direct named label columns and appended NetflowLabeler
    # columns (CTU uses both variants in public research collections).
    values = dict(zip(names,items))
    label=None;detail=None;mode=None
    for col in EXPLICIT_LABELS:
        v=values.get(col,"").strip()
        if v:
            ma=STATUS.fullmatch(v)
            if ma:
                label=ma.group(1).lower();mode="named-"+col
                break
    for col in FAMILY_NAMES:
        v=values.get(col,"").strip()
        if v and v!="-": detail=v;break

    tail=[]
    if len(items)>len(names):
        tail=items[len(names):]
    if len(items)==len(names) and not label:
        # Some variants append two or more spaces + "Label   Detail"
        # to the last Zeek data column rather than add proper tabs.
        last=items[-1]
        ma=re.search(r"(?:\s{2,}|\t)(Malicious|Benign|Background|Unknown)(?:\s{2,}|\t|$)",last,re.I)
        if ma:
            label=ma.group(1).lower()
            mode="padded-label-tail"
            detail=detail or last[ma.end():].strip(" \t-") or "Unknown"
            values[names[-1]]=last[:ma.start()].strip()
    if not label and tail:
        # Accept only status as a standalone token, not part of an attack
        # family such as "From_malicious-..."
        joined="\t".join(tail).strip()
        ma=STATUS.search(joined)
        if ma:
            label=ma.group(1).lower()
            mode="extra-columns"
            detail=detail or joined[ma.end():].strip(" \t-") or "Unknown"
    if not label and not any(col in names for col in EXPLICIT_LABELS):
        # IoT-23-style labeled conn.log uses one spare final field and
        # three+ spaces between normal value / label / detailed label.
        for candidate in reversed(items[-2:]):
            match=re.search(r"\s{2,}(Malicious|Benign|Background|Unknown)(?:\s{2,}|$)",candidate,re.I)
            if match:
                label=match.group(1).lower()
                detail=detail or candidate[match.end():].strip(" \t-") or "Unknown"
                mode="embedded-trailer"
                break
    if not label:
        raise ValueError(f"Cannot determine exact Benign/Malicious/Unknown label; "
                         f"columns={names[-5:]}, raw tail={items[-5:]}")
    if label not in ("malicious","benign","background","unknown"):
        raise ValueError("Unsupported class: "+str(label))
    return values,label,detail or ("Benign" if label=="benign" else "Unknown"),mode

def timestamp_utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat()

def process_source(conn, path, chunk):
    fields=None
    pending=[]
    audit=Counter()
    label_modes=Counter()
    start_ts=float("inf")
    end_ts=float("-inf")
    h=hashlib.sha256()
    # One streaming pass; hash includes #fields and source records
    with open(path,"rb",buffering=2**20) as f:
        fields=schema(f)
    missing=[s for s in SIGNALS if s not in fields]
    if missing:
        raise ValueError(f"Native Zeek file lacks required sensor fields: {missing}. "
                         f"Available fields: {fields}")
    # Define SQLite schema with a unique UID and insertion order for
    # deterministic stable chronological ordering.
    conn.executescript("""
        CREATE TABLE flows (
            uid TEXT PRIMARY KEY,
            ts REAL NOT NULL,
            seq INTEGER NOT NULL,
            payload TEXT NOT NULL,
            y INTEGER NOT NULL,
            family TEXT NOT NULL,
            proto TEXT NOT NULL
        );
        """)
    def batch_flush():
        nonlocal pending
        if not pending:return
        prev=conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO flows(uid,ts,seq,payload,y,family,proto) VALUES (?,?,?,?,?,?,?)",
            pending)
        inserted=conn.total_changes-prev
        dupe_count=len(pending)-inserted
        audit["duplicate_uid_rows"]+=dupe_count
        if dupe_count:
            for uid,ts,seq,payload,y,family,proto in pending:
                known=conn.execute(
                    "SELECT ts,payload,y,family,proto FROM flows WHERE uid=?",(uid,)).fetchone()
                if known!=(ts,payload,y,family,proto):
                    raise ValueError(f"Conflicting duplicate UID {uid}: timestamp, features, "
                                     "label or attack category differed")
        conn.commit()
        pending=[]
    names=fields
    with open(path,"rb",buffering=2**20) as fh:
        for line in fh:
            h.update(line)
            if line.startswith(b"#") or not line.strip():
                continue
            audit["source_rows"]+=1
            raw=line.decode("utf-8","replace").rstrip("\r\n")
            items=raw.split("\t")
            if len(items)<len(names):
                raise ValueError(f"Line {audit['source_rows']}: TSV only has {len(items)} values; "
                                 f"#fields defines {len(names)}. "
                                 f"Example tail: {raw[-180:]!r}")
            values,label,detail,mode=get_labels(items,names)
            label_modes[mode]+=1
            row={key:values.get(key,"-") for key in SIGNALS}
            uid=str(row["uid"])
            if not uid or uid=="-": raise ValueError("Zeek record missing uid")
            ts=float(row["ts"])
            if not math.isfinite(ts): raise ValueError("Non-finite timestamp in file")
            start_ts=min(start_ts,ts);end_ts=max(end_ts,ts)
            y={"malicious":1,"benign":0,"background":-1,"unknown":-1}[label]
            proto=str(row["proto"]).lower()
            audit[f"raw_{label}"]+=1
            audit[f"raw_{label}_{proto}"]+=1
            pending.append((uid,ts,audit["source_rows"],json.dumps(row,separators=(",",":")),y,detail,proto))
            if len(pending)>=chunk: batch_flush()
            if audit["source_rows"]%1000000==0:
                print(f"Read {audit['source_rows']:,} records into disk store...",flush=True)
    batch_flush()
    conn.execute("CREATE INDEX idx_flow_time ON flows(ts,seq)")
    conn.commit()
    unique=conn.execute("SELECT count(*) FROM flows").fetchone()[0]
    assert audit["source_rows"]-unique==audit["duplicate_uid_rows"]
    rows=conn.execute("SELECT y,proto,count(*) FROM flows GROUP BY y,proto").fetchall()
    family=conn.execute("SELECT family,count(*) FROM flows WHERE y=1 GROUP BY family ORDER BY count(*) DESC LIMIT 30").fetchall()
    total={f"{['benign','malicious','unknown'][{0:0,1:1,-1:2}[y]]}_{p}":n
           for y,p,n in rows}
    n_benign=sum(n for y,p,n in rows if y==0)
    n_mal=sum(n for y,p,n in rows if y==1)
    benign_tcp=sum(n for y,p,n in rows if y==0 and p=="tcp")
    auditinfo={
        "original_rows":audit["source_rows"],"unique_uids":unique,
        "removed_duplicate_uids":audit["source_rows"]-unique,
        "time_range_utc":[timestamp_utc(start_ts),timestamp_utc(end_ts)],
        "raw_class_counts":{k[4:]:v for k,v in audit.items() if k.startswith("raw_") and "_" not in k[4:]},
        "unique_label_protocol_counts":total,
        "unique_benign":n_benign,"unique_malicious":n_mal,
        "unique_benign_tcp":benign_tcp,
        "attack_families_top30":dict(family),
        "label_extraction_modes":dict(label_modes),
        "header_fields":names,
        "sha256":h.hexdigest()
    }
    print("AUDIT",json.dumps({k:auditinfo[k] for k in ("unique_uids","unique_benign",
                  "unique_benign_tcp","unique_malicious","unique_label_protocol_counts")},
                  indent=2),flush=True)
    return auditinfo

def score(conn, chunksize):
    model=HERE / "V8_CrossNetwork_Behavioral_IDS/models/v8_multiscale_specialists.joblib"
    actual_sha=hashfile(model)
    if actual_sha!=MODEL_SHA256:raise ValueError("Frozen V8 model SHA mismatch: "+actual_sha)
    bundle=joblib.load(model)
    assert bundle["source_only"]
    ev=make_v9_evaluator(bundle,chunksize)
    binprev=None;batch=[];labs=[];families=[]
    scored=0;distinctbins=0
    def flush():
        nonlocal batch,labs,families,scored
        if not batch:return
        ev.process(pd.DataFrame(batch),np.array(labs,dtype=np.int8),np.array(families,dtype=str))
        scored+=len(batch)
        batch=[];labs=[];families=[]
        if scored%500000<chunksize:
            print(f"Scored {scored:,} connections",flush=True)
    for ts,payload,y,family in conn.execute("SELECT ts,payload,y,family FROM flows ORDER BY ts,seq"):
        b=math.floor(ts/600)
        if binprev!=b:
            flush();distinctbins+=1;binprev=b
        batch.append(json.loads(payload))
        labs.append(y)
        families.append(family)
        if len(batch)>=chunksize:flush()
    flush()
    final=finish_v9(ev)
    if final["counts"]["rows"]!=scored:
        raise RuntimeError("Evaluation row count mismatch")
    final["audit"]["actual_distinct_ten_minute_bins"]=distinctbins
    final["audit"]["scoring_batches"]=ev.bins
    return final

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,help="Original CTU GPC zeek/conn.log.labeled")
    parser.add_argument("--output",required=True,help="JSON in Windows Downloads")
    parser.add_argument("--read-batch-size",type=int,default=5000)
    parser.add_argument("--score-batch-size",type=int,default=2000)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--tmp-dir",help="Optional directory for temporary SQLite workspace")
    args=parser.parse_args()
    if min(args.read_batch_size,args.score_batch_size)<1:parser.error("batch sizes must be positive")
    path=Path(args.input).expanduser()
    if not path.is_file():parser.error(f"Missing labeled log: {path}")
    tmpdir=Path(args.tmp_dir).expanduser() if args.tmp_dir else path.parent
    tmpdir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v9_ctu_gpc_",dir=str(tmpdir)) as folder:
        dbpath=Path(folder)/"flows.sqlite3"
        print("Temporary database:",dbpath,flush=True)
        conn=sqlite3.connect(dbpath)
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("PRAGMA cache_size=-8192")
        try:
            audit=process_source(conn,path,args.read_batch_size)
            if args.audit_only: result=None
            else: result=score(conn,args.score_batch_size)
        finally:
            conn.close()
    out={
        "dataset":BENCHMARK,
        "benchmark_role":"Exploratory native-Zeek external capture; same CTU institution as CTU-IDSEVAL/SME, not independent institution",
        "weights_thresholds_guard_unchanged":True,
        "no_target_training_or_calibration":True,
        "labels_used_for_scoring_only":True,
        "model_sha256":MODEL_SHA256,
        "input_file":str(path),
        "audit":audit,
        "result":result,
        "eligibility":{
            "has_labeled_attacks":audit["unique_malicious"]>0,
            "has_labeled_benign":audit["unique_benign"]>0,
            "has_benign_tcp":audit["unique_benign_tcp"]>0,
            "sufficient_class_coverage_for_primary_test":(
                audit["unique_malicious"]>=1000 and audit["unique_benign"]>=1000
                and audit["unique_benign_tcp"]>=100),
            "proposed_minimum_class_coverage":{
                "malicious_flows":1000,
                "benign_flows":1000,
                "benign_tcp_flows":100
            }
        },
        "limitations":[
            "No target-specific tuning; frozen detector.",
            "CTU GPC expert labels are host/rule-informed; traffic from infected host is marked malicious, and Unknown/Background rows remain unscored.",
            "A benign TCP sample is essential to contextualize the overall FPR.",
            "Single host/campaign Zbot over 26 days; not a broad malware-family benchmark.",
            "Shared institution/source lineage with other CTU datasets must be disclosed.",
            "Rows are deduplicated by Zeek uid; conflicting uid labels/timestamps cause evaluation to abort.",
            "Attack flow recall is not malware campaign or time-to-first-alert detection."
        ]
    }
    output=Path(args.output).expanduser()
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2),encoding="utf-8")
    if result:
        print("V9",json.dumps(result["methods"]["v9_three_path_episodes"],indent=2))
    print("Saved",output,flush=True)

if __name__=="__main__":
    main()
