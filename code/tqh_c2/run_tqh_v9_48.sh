#!/usr/bin/env bash
# All-cell frozen V9 runner. RUN A SINGLE CELL FIRST as described in README.
set -euo pipefail
if [[ "$#" -ne 3 ]]; then
 echo 'Usage: bash run_tqh_v9_48.sh <prepared_dir> <existing_run_ctu_gpc_v9.py> <v9_results_dir>' >&2
 exit 2
fi
DATA="$(realpath "$1")"
SCRIPT="$(realpath "$2")"
OUT="$3"
if [[ ! -f "$SCRIPT" ]]; then echo "Missing: $SCRIPT" >&2; exit 1; fi
mkdir -p "$OUT" "$OUT/_tmp"
count=0
for cellfile in "$DATA"/{A,B,C,D}/*/conn.log.labeled; do
 [[ -f "$cellfile" ]] || { echo "Missing cell $cellfile" >&2; exit 1; }
 profile="$(basename "$(dirname "$(dirname "$cellfile")")")"
 cell="$(basename "$(dirname "$cellfile")")"
 report="$OUT/$profile/$cell/v9.json"
 mkdir -p "$(dirname "$report")"
 echo "[$((count+1))/48] Scoring frozen V9: $profile/$cell"
 python "$SCRIPT" \
  --input "$cellfile" \
  --tmp-dir "$OUT/_tmp" \
  --read-batch-size 5000 \
  --score-batch-size 2000 \
  --output "$report"
 [[ -s "$report" ]] || { echo "No nonempty V9 JSON: $report" >&2; exit 1; }
 count=$((count+1))
done
[[ "$count" -eq 48 ]] || { echo "Expected 48 cells, got $count" >&2; exit 1; }
echo "Finished all $count cells: $OUT"
