#!/usr/bin/env python3
"""Read-only ground-truth UID integrity audit for prepared IoT-SFC v2 conn files.

Does not change the frozen Version 3 model, the labels, or prepared CSV files.
Read `~/iot_sfc_v3_work/hours/*.csv.gz`, count matching Zeek connection UIDs,
test whether matching UIDs describe identical or different records, and report
any mixed 0/1 labels. Uses 64 disk buckets to stay memory-friendly.

Usage:
  python IoT_SFC_UID_Integrity_Audit.py \
    --work "$HOME/iot_sfc_v3_work" \
    --output "/mnt/c/Users/Pratap/Downloads/IoT_SFC_UID_AUDIT.json"
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

try:
    import numpy as np
except ImportError:
    raise SystemExit("numpy is required. Activate the existing v3_iot_package virtual environment.")

# UID hash, hash of all connection features (excluding UID, label and category),
# binary label, attack category code, UTC day index.
ST = struct.Struct("<16s16sBBH")
DT = np.dtype([("uid", "S16"), ("flow", "S16"), ("label", "u1"),
               ("category", "u1"), ("day", "<u2")])
assert ST.size == DT.itemsize == 36
BUCKETS = 64
EXPECTED = [
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
    "proto", "service", "duration", "orig_bytes", "resp_bytes",
    "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes",
    "conn_state", "history", "missed_bytes", "label", "type_of_attack",
]

def digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, help="Work folder created by `prepare`")
    ap.add_argument("--output", required=True, help="Small JSON result to upload")
    args = ap.parse_args()
    work = Path(args.work).expanduser().resolve()
    manifest_path = work / "preparation_manifest.json"
    prep = json.loads(manifest_path.read_text(encoding="utf-8"))
    if prep["status"] != "audit_review_required":
        print("Warning: original preparation status:", prep["status"], flush=True)
    files = sorted((work/"hours").glob("*.csv.gz"))
    if not files:
        raise SystemExit(f"No prepared partition .csv.gz files found under {work/'hours'}")
    expected_n = int(prep["conn_records_valid"])
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    categories = {}
    type_lookup = []
    progress_every = max(20, len(files)//10)
    start = time.monotonic()

    print("Auditing existing prepared connection partitions (no re-extraction).", flush=True)
    with tempfile.TemporaryDirectory(prefix="iot_sfc_uid_audit_", dir=str(work)) as temp:
        tmp = Path(temp)
        # 64 files, at most ~9 MB of data in RAM per bucket during sorting.
        paths = [tmp/f"uids_{j:02d}.bin" for j in range(BUCKETS)]
        writers = [p.open("wb", buffering=65536) for p in paths]
        try:
            for number, fn in enumerate(files, start=1):
                with gzip.open(fn, "rt", encoding="utf-8", newline="") as inp:
                    r = csv.reader(inp)
                    head = next(r)
                    if head != EXPECTED:
                        raise ValueError(f"Unexpected prepared schema in {fn}: {head}")
                    for row in r:
                        if len(row) != len(EXPECTED):
                            raise ValueError(f"Invalid field count in {fn}")
                        uid = digest(row[1])
                        # All native flow fields except uid, binary label and attack type.
                        flow = digest("\x1e".join(row[:1] + row[2:18]))
                        label_text = row[18].strip()
                        label = {"0":0,"0.0":0,"1":1,"1.0":1}.get(label_text,2)
                        cat = row[19].strip()
                        if cat not in categories:
                            if len(categories)>=256:
                                raise ValueError("Too many attack categories for compact audit format")
                            categories[cat] = len(categories)
                            type_lookup.append(cat)
                        catcode = categories[cat]
                        day = int(float(row[0])//86400)
                        if not 0 <= day <= 65535:
                            raise ValueError(f"Invalid UTC day at {fn}")
                        writers[uid[0] % BUCKETS].write(
                            ST.pack(uid, flow, label, catcode, day))
                        count += 1
                if number % progress_every == 0 or number == len(files):
                    print(f"Scanned {number:,}/{len(files):,} partitions; "
                          f"{count:,}/{expected_n:,} connections", flush=True)
        finally:
            for f in writers:
                f.close()
        if count != expected_n:
            raise ValueError(f"Row count mismatch: expected {expected_n}, saw {count}")

        totals = collections.Counter()
        examples = []
        for number,p in enumerate(paths, start=1):
            if p.stat().st_size % ST.size != 0:
                raise ValueError(f"Corrupt audit bucket: {p}")
            data = np.fromfile(p,dtype=DT)
            if len(data)==0:
                continue
            ordered = np.argsort(data["uid"], kind="stable")
            uids = data["uid"]
            flows = data["flow"]
            labs = data["label"]
            types = data["category"]
            days = data["day"]
            i = 0
            while i < len(ordered):
                k = int(ordered[i])
                ident = uids[k]
                j = i+1
                if j == len(ordered) or uids[int(ordered[j])] != ident:
                    totals["unique_uid_groups"] += 1
                    i = j
                    continue

                # Only repeated UID groups require detailed checking.
                first = (bytes(flows[k]),int(labs[k]),int(types[k]))
                content = {first}
                feature = {first[0]}
                label_values = {first[1]}
                category_values = {first[2]}
                day_values = {int(days[k])}
                while j<len(ordered) and uids[int(ordered[j])] == ident:
                    z=int(ordered[j])
                    ft=bytes(flows[z])
                    lc=int(labs[z])
                    tc=int(types[z])
                    content.add((ft,lc,tc))
                    feature.add(ft)
                    label_values.add(lc)
                    category_values.add(tc)
                    day_values.add(int(days[z]))
                    j+=1
                n=j-i
                totals["unique_uid_groups"] += 1
                totals["duplicate_uid_groups"] += 1
                totals["rows_in_duplicate_uid_groups"] += n
                totals["extra_uid_occurrences"] += n-1
                totals["exact_repeated_content_extras"] += n-len(content)
                if len(feature)>1:
                    totals["different_flow_features_uid_groups"]+=1
                    totals["rows_in_different_flow_groups"]+=n
                if len(label_values)>1:
                    totals["mixed_binary_label_uid_groups"]+=1
                    totals["rows_in_mixed_label_groups"]+=n
                if len(category_values)>1:
                    totals["different_attack_category_uid_groups"]+=1
                    totals["rows_in_different_category_groups"]+=n
                if len(day_values)>1:
                    totals["uid_reused_across_utc_days_groups"]+=1
                    totals["rows_in_cross_day_groups"]+=n
                if len(content)>1:
                    totals["nonidentical_content_uid_groups"]+=1
                    totals["rows_in_nonidentical_content_uid_groups"]+=n
                if len(examples)<18 and (
                    len(feature)>1 or len(label_values)>1 or len(category_values)>1):
                    examples.append({
                        "uid_blake2b_128":bytes(ident).hex(),
                        "total_rows":n,
                        "distinct_flow_signatures":len(feature),
                        "binary_labels":sorted(label_values),
                        "attack_categories":[type_lookup[x] for x in sorted(category_values)],
                        "distinct_utc_days":len(day_values),
                    })
                i=j
            del data, ordered
            if number%16==0 or number==BUCKETS:
                print(f"Analyzed {number}/{BUCKETS} ID hash buckets.",flush=True)
        result = {
            "source":"IoT-SFC v2 / prepared native Zeek conn partitions",
            "method":"128-bit BLAKE2b UID + native flow-feature hashes; compact external 64-bucket audit",
            "model_or_threshold_changed":False,
            "records_scanned":count,
            "reported_repeated_64bit_fingerprints":prep["duplicate_uid_64bit_digests"],
            "audit":dict(totals),
            "cross_check_duplicate_count_matches_manifest": (
                int(totals["extra_uid_occurrences"]) ==
                int(prep["duplicate_uid_64bit_digests"])
            ),
            "label_values":{"0":"benign","1":"attack","2":"other"},
            "attack_categories_by_code":type_lookup,
            "examples_of_uid_disagreements":examples,
            "elapsed_seconds":round(time.monotonic()-start,2),
            "notes":[
                "Report only: not an inference or performance test.",
                "Identical content means identical 17 native Zeek feature columns, binary label and attack category, for a repeated UID; it does not establish sensor independence.",
                "A repeated UID with nonidentical flow features is not automatically a removable duplicate.",
                "Flow signature excludes the UID and label fields, and includes timestamp and all model-input fields.",
                "The prepared format does not retain the original source_ip column; resolving sensor overlap might require source-side metadata.",
                "No use of attack labels, host addresses, or event windows to optimize the detector."
            ]
        }
        output.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("Audit report:", output,flush=True)
        print(json.dumps({
            "records":count,
            "extra_uid_occurrences":totals["extra_uid_occurrences"],
            "duplicate_UID_groups":totals["duplicate_uid_groups"],
            "exact_content_extras":totals["exact_repeated_content_extras"],
            "groups_with_different_flow_features":totals["different_flow_features_uid_groups"],
            "groups_with_mixed_labels":totals["mixed_binary_label_uid_groups"],
            "crosscheck_pass":result["cross_check_duplicate_count_matches_manifest"],
        },indent=2),flush=True)
        print("Upload the JSON audit. Do not run the `score` command before reviewing it.")

if __name__ == "__main__":
    main()
