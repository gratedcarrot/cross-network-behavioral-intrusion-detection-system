#!/usr/bin/env python3
"""Create a label-preserving, deduplicated IoT-SFC V3 evaluation work directory.

INPUT:  prepared Zeek conn partitions from the official frozen V3 `prepare`
        command, plus the independently generated UID integrity audit JSON.
OUTPUT: separate prepared work dir with one connection row per native Zeek UID.
        Original data, trained models, and V3 inference code are NOT modified.

Safety requirements:
 - The audit must confirm that ALL extra copies have identical native features
   and consistent labels/categories; zero UID-content discrepancies.
 - Each duplicate UID must have an identical normalized record in its partition.
 - Identical UID contents include the timestamp, guaranteeing the duplicates
   reside in the same UTC ten-minute partition.
 - A mismatched audit, source file, partition, or row count aborts before
   publishing an audit_pass manifest.
 - Recompute row counts, attack breakdown, and temporal history from unique rows.

Usage:
 python IoT_SFC_V3_Deduplicate_Prepared.py \
   --work "$HOME/iot_sfc_v3_work" \
   --audit "/mnt/c/Users/Pratap/Downloads/IoT_SFC_UID_AUDIT.json" \
   --out "$HOME/iot_sfc_v3_work_dedup"
"""
from __future__ import annotations
import argparse
import collections
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

FIELDS = [
    "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "id.resp_p",
    "proto", "service", "duration", "orig_bytes", "resp_bytes",
    "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes",
    "conn_state", "history", "missed_bytes", "label", "type_of_attack",
]
LABEL = {"0": "0", "0.0": "0", "1": "1", "1.0": "1"}
ZIP_MD5 = "f4f5d496169670e9774d64127c117a48"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()

def contents_signature(row: list[str]) -> bytes:
    """Match the earlier UID audit's notion of identical content.

    Hash the 17 native Zeek fields (including ts, excluding uid),
    canonicalized binary label, and trimmed attack category.
    """
    payload = row[:1] + row[2:18] + [
        LABEL.get(row[18].strip(), row[18].strip()),
        row[19].strip(),
    ]
    return hashlib.blake2b("\x1e".join(payload).encode("utf-8"),
                           digest_size=16).digest()

def partition_bin(stem: str) -> int:
    start = datetime.strptime(stem, "%Y-%m-%d_%H%M").replace(tzinfo=timezone.utc)
    return int(start.timestamp() // 600)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True, help="Original preparation folder")
    ap.add_argument("--audit", required=True, help="IoT_SFC_UID_AUDIT.json")
    ap.add_argument("--out", required=True, help="A NEW derived work folder")
    a = ap.parse_args()

    work = Path(a.work).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    auditfile = Path(a.audit).expanduser().resolve()
    if out == work or (work in out.parents):
        raise SystemExit("Refusing in-place or nested modification of the source work folder.")
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Output folder is not empty; use a new --out folder.")
    manifest_file = work / "preparation_manifest.json"
    prep = json.loads(manifest_file.read_text(encoding="utf-8"))
    audit = json.loads(auditfile.read_text(encoding="utf-8"))
    counts = audit["audit"]

    expected_all = int(prep["conn_records_valid"])
    expected_extra = int(prep["duplicate_uid_64bit_digests"])
    expected_unique = int(counts["unique_uid_groups"])
    asserted_extra = int(counts["extra_uid_occurrences"])

    assert_conditions = {
        "expected official archive": prep["zip_md5"] == ZIP_MD5,
        "original preparation flagged duplicates": prep["status"] == "audit_review_required",
        "no malformed/missing data": not any(int(v) for v in prep["bad_rows"].values()),
        "audit reflects original row count": int(audit["records_scanned"]) == expected_all,
        "duplicate count independently cross-checked":
            audit.get("cross_check_duplicate_count_matches_manifest") is True,
        "audit duplicates match manifest": expected_extra == asserted_extra,
        "all extra rows exactly repeated content":
            asserted_extra == int(counts["exact_repeated_content_extras"]),
        "unique and extra rows account for all": expected_unique+asserted_extra == expected_all,
        "no differing duplicate content": int(counts.get("nonidentical_content_uid_groups", 0)) == 0,
        "no different flow features": int(counts.get("different_flow_features_uid_groups", 0)) == 0,
        "no mixed labels": int(counts.get("mixed_binary_label_uid_groups", 0)) == 0,
        "no differing attack categories": int(counts.get("different_attack_category_uid_groups", 0)) == 0,
        "no UID reuse across different UTC days":
            int(counts.get("uid_reused_across_utc_days_groups", 0)) == 0,
        "no examples of conflicting records": not audit.get("examples_of_uid_disagreements"),
    }
    bad_checks = [name for name, ok in assert_conditions.items() if not ok]
    if bad_checks:
        raise SystemExit("Refusing deduplication, failed preconditions: " +
                         "; ".join(bad_checks))

    inp = sorted((work/"hours").glob("*.csv.gz"))
    if len(inp) != int(prep["partitions"]):
        raise SystemExit("Unexpected prepared file count.")
    out_hours = out/"hours"
    out_hours.mkdir(parents=True, exist_ok=True)
    totals = collections.Counter()
    label_counts = collections.Counter()
    category_counts = collections.Counter()
    proto_counts = collections.Counter()
    parts = collections.Counter()

    for number, path in enumerate(inp, 1):
        name = path.name.removesuffix(".csv.gz")
        expected_bin = partition_bin(name)
        target = out_hours/path.name
        temp = out_hours/(path.name+".part")
        seen = {}  # original UID -> 128-bit normalized content fingerprint
        bin_rows = 0
        with gzip.open(path, "rt", encoding="utf-8", newline="") as src, \
             gzip.open(temp, "wt", encoding="utf-8", newline="",
                       compresslevel=1) as dst:
            r = csv.reader(src)
            w = csv.writer(dst, lineterminator="\n")
            header = next(r, None)
            if header != FIELDS:
                raise ValueError(f"Unexpected prepared schema in {path}")
            w.writerow(FIELDS)
            for row in r:
                totals["input"] += 1
                if len(row) != len(FIELDS):
                    raise ValueError(f"Malformed prepared row in {path}")
                uid = row[1]
                if not uid:
                    raise ValueError(f"Missing UID in {path}")
                try:
                    t = float(row[0])
                except ValueError:
                    raise ValueError(f"Invalid timestamp in {path}")
                if not math.isfinite(t) or int(t//600) != expected_bin:
                    raise ValueError(f"Wrong UTC partition for UID {uid} in {path}")
                fingerprint = contents_signature(row)
                prev = seen.get(uid)
                if prev is not None:
                    if prev != fingerprint:
                        raise ValueError(
                            f"UID {uid} has different content in partition {path}; "
                            "original files remain unchanged. STOP."
                        )
                    totals["removed"] += 1
                    continue
                seen[uid] = fingerprint
                w.writerow(row)
                totals["unique"] += 1
                bin_rows += 1
                label_counts[row[18].strip()] += 1
                category_counts[(row[18].strip(), row[19].strip())] += 1
                proto_counts[row[6].strip()] += 1
        if bin_rows <= 0:
            raise ValueError(f"Empty derived partition: {path}")
        parts[name] = bin_rows
        os.replace(temp, target)
        if number % 100 == 0 or number == len(inp):
            print(
                f"Partitions: {number:,}/{len(inp):,}; "
                f"original: {totals['input']:,}; unique: {totals['unique']:,}; "
                f"duplicates removed: {totals['removed']:,}",
                flush=True,
            )
    if totals["input"] != expected_all or totals["removed"] != expected_extra or \
       totals["unique"] != expected_unique:
        raise ValueError(
            f"Dedup count mismatch: {dict(totals)}, expected "
            f"input={expected_all}, removed={expected_extra}, unique={expected_unique}. "
            "DO NOT SCORE. Original files are unchanged."
        )
    derived = dict(prep)
    derived["status"] = "audit_pass"
    derived["conn_records_valid"] = int(totals["unique"])
    derived["duplicate_uid_64bit_digests"] = 0
    derived["binary_labels_in_conn_rows"] = dict(label_counts)
    derived["conn_attack_type_counts"] = [
        {"label": lab, "type_of_attack": attack, "N": n}
        for (lab, attack), n in sorted(
            category_counts.items(), key=lambda kv: -kv[1]
        )
    ]
    derived["protocol_counts"] = dict(proto_counts)
    derived["utc_10minute_partition_counts"] = dict(sorted(parts.items()))
    derived["partitions"] = len(parts)
    derived["deduplication"] = {
        "method": "one row per original Zeek uid; verified exact normalized "
                  "native-flow content in each UTC 10-minute partition",
        "source_preparation_sha256": sha256(manifest_file),
        "uid_audit_sha256": sha256(auditfile),
        "original_connection_rows": expected_all,
        "unique_connection_rows": expected_unique,
        "removed_exact_duplicate_copies": expected_extra,
        "audit_no_conflicts": True,
        "original_source_folder_unmodified": True,
        "source_archive_md5": ZIP_MD5,
        "model_or_threshold_modified": False,
        "notes": [
            "This is a new derived manifest, not a modification to the original audit.",
            "Each repeated UID had the same timestamp and native flow features; "
            "therefore duplicate UIDs cannot span different 10-minute bins.",
            "Source sensor identity is not retained in the prepared format; "
            "flow-level independence across underlying monitoring points "
            "cannot be established from this check alone.",
            "Binary labels were used solely to check duplicate consistency "
            "and report class counts, never to change inference thresholds.",
        ],
    }
    derived["notes"] = list(prep.get("notes", [])) + [
        "Derived deduplicated evaluation: one row per original Zeek connection UID.",
        "The source preparation manifest and audit are preserved in this work folder.",
    ]
    # Save immutable audit provenance alongside the derived score-ready manifest.
    (out/"source_preparation_manifest.json").write_text(
        manifest_file.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (out/"source_uid_integrity_audit.json").write_text(
        auditfile.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (out/"preparation_manifest.json").write_text(
        json.dumps(derived, indent=2), encoding="utf-8"
    )
    print("\nDEDUPLICATION COMPLETE / VERIFIED", flush=True)
    print(f"Original rows: {totals['input']:,}", flush=True)
    print(f"Exact duplicate copies removed: {totals['removed']:,}", flush=True)
    print(f"Unique connections prepared: {totals['unique']:,}", flush=True)
    print(f"Score-ready work directory: {out}", flush=True)
    print("Frozen V3 models, thresholds and source data were not changed.", flush=True)

if __name__ == "__main__":
    main()
