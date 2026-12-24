#!/usr/bin/env python3
"""Prepare TQH-C2 release-1.2.5 JSON Zeek logs for frozen Zeek IDS runners.

Does not train, calibrate, score, or use topology labels as model features.
Each cell remains an independent time-sorted capture; restore/reset detector
state between cells. Store original UID, label and original archive integrity.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

COLUMNS = [
 'ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p','proto',
 'service','duration','orig_bytes','resp_bytes','conn_state','local_orig',
 'local_resp','missed_bytes','history','orig_pkts','orig_ip_bytes',
 'resp_pkts','resp_ip_bytes','tunnel_parents','label','detailed_label','detailedlabel'
]
TYPES = [
 'time','string','addr','port','addr','port','enum','string','interval','count',
 'count','string','bool','bool','count','string','count','count','count',
 'count','set[string]','string','string','string'
]
assert len(COLUMNS)==len(TYPES)
LABELS = {'malicious_c2':'Malicious','malicious_recon':'Malicious',
 'malicious_lateral':'Malicious','benign':'Benign','benign_external':'Benign',
 'unknown':'Background'}
CORE = ['ts','uid','id.orig_h','id.resp_h','id.orig_p','id.resp_p','proto']

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def read_jsonl(z,member):
 with z.open(member) as f:
  return [json.loads(x) for x in f if x.strip()]

def atom(v):
 if v is None: return '-'
 if isinstance(v,bool): return 'T' if v else 'F'
 if isinstance(v,(list,tuple)):
  return ','.join(map(str,v)) if v else '(empty)'
 if isinstance(v,str):return v if v else '-'
 return str(v)

def run(args):
 out=Path(args.out).expanduser().resolve()
 out.mkdir(parents=True,exist_ok=True)
 reports=[]; tally=Counter(); cells=set()
 for archive in [Path(args.abc),Path(args.d)]:
  if not archive.is_file():raise FileNotFoundError(archive)
  print('Reading',archive)
  with ZipFile(archive) as z:
   names=set(z.namelist())
   for conn_name in sorted(n for n in names if n.endswith('/conn.log')):
    prefix=conn_name[:-len('conn.log')]
    cell=prefix.rstrip('/')
    if cell in cells:raise ValueError(f'Duplicate cell in archives: {cell}')
    cells.add(cell)
    truth_name=prefix+'labeled.jsonl'
    counts_name=prefix+'labeled.jsonl.counts.json'
    if truth_name not in names or counts_name not in names:
     raise ValueError(f'Missing annotations for {cell}')
    records=read_jsonl(z,conn_name)
    truths=read_jsonl(z,truth_name)
    countfile=json.loads(z.read(counts_name))
    truth_by_uid={}
    for truth in truths:
     uid=truth['uid']
     if uid in truth_by_uid:raise ValueError(f'Duplicate label UID {cell}/{uid}')
     truth_by_uid[uid]=truth
    if len(truth_by_uid)!=len(records):raise ValueError(f'UID cardinality mismatch: {cell}')
    original_order={}
    paired=[]; raw_counts=Counter(); prev_ts=None; reversals=0
    for i,row in enumerate(records):
     uid=row.get('uid')
     if not uid or uid in original_order:raise ValueError(f'Duplicate/missing conn UID {cell}/{uid}')
     original_order[uid]=i
     if uid not in truth_by_uid:raise ValueError(f'Unlabeled UID {cell}/{uid}')
     label=truth_by_uid[uid]
     if label.get('label') not in LABELS:
      raise ValueError(f'Unexpected label {cell}/{uid}/{label.get("label")}')
     for key in CORE:
      rawkey={'id.orig_h':'orig_h','id.resp_h':'resp_h','id.orig_p':'orig_p','id.resp_p':'resp_p'}.get(key,key)
      a,b=row.get(key),label.get(rawkey)
      if a is None or b is None:continue
      if str(a)!=str(b) and not (key=='ts' and abs(float(a)-float(b))<0.000001):
       raise ValueError(f'Joined record mismatch {cell}/{uid}/{key}: {a} vs {b}')
     ts=row.get('ts')
     if not isinstance(ts,(int,float)):raise ValueError(f'Invalid ts {cell}/{uid}')
     if prev_ts is not None and ts<prev_ts:reversals+=1
     prev_ts=ts
     raw_counts[label['label']]+=1
     paired.append((row,label,i))
    if set(original_order)!=set(truth_by_uid):raise ValueError(f'UID set mismatch: {cell}')
    if countfile.get('flows_total')!=len(records):raise ValueError(f'Published count mismatch {cell}')
    for k,v in raw_counts.items():
     if countfile.get('flows_'+k)!=v:
      raise ValueError(f'Published family count mismatch {cell}: {k}')
    # Stable chronological order; fixed tie policy uses original file index.
    paired.sort(key=lambda obj:(obj[0]['ts'],obj[2]))
    target=out/cell
    target.mkdir(parents=True,exist_ok=True)
    with (target/'conn.log.labeled').open('w',encoding='utf-8',newline='\n') as f:
     f.write('#separator \\x09\n#set_separator\t,\n#empty_field\t(empty)\n#unset_field\t-\n#path\tconn\n')
     f.write('#fields\t'+'\t'.join(COLUMNS)+'\n')
     f.write('#types\t'+'\t'.join(TYPES)+'\n')
     for row,lab,_ in paired:
      vals=[]
      for field in COLUMNS:
       if field=='label': val=LABELS[lab['label']]
       elif field in ('detailed_label','detailedlabel'):val=lab['label']
       else:val=row.get(field)
       vals.append(atom(val))
      for v in vals:
       if '\t' in v or '\n' in v or '\r' in v:
        raise ValueError(f'Illegal Zeek TSV tab/newline in {cell}')
      f.write('\t'.join(vals)+'\n')
    with (target/'ground_truth.csv').open('w',encoding='utf-8',newline='') as f:
     w=csv.writer(f);w.writerow(['uid','ts','original_index','raw_label','binary_label','proto'])
     for row,lab,i in paired:
      w.writerow([row['uid'],row['ts'],i,lab['label'],1 if LABELS[lab['label']]=='Malicious' else 0 if LABELS[lab['label']]=='Benign' else -1,row.get('proto','')])
    record={'cell':cell,'profile':cell[0], 'rows':len(records),'families':dict(raw_counts),
      'source_archive':archive.name,'conn_member':conn_name,'conn_original_sha256':hashlib.sha256(z.read(conn_name)).hexdigest(),
      'label_member':truth_name,'label_original_sha256':hashlib.sha256(z.read(truth_name)).hexdigest(),
      'chronological_sort':'ts ascending; stable on original line index',
      'timestamp_reversals_in_original_conn_log':reversals,
      'converted_sha256':sha(target/'conn.log.labeled')}
    reports.append(record)
    tally.update(raw_counts)
    print(f"{cell:19s}: {len(records):6d} rows, {raw_counts['malicious_c2']:5d} C2, {raw_counts['malicious_recon']:4d} recon, {reversals:5d} original time reversals")
 if len(cells)!=48:raise ValueError(f'Expected 48 cells, got {len(cells)}')
 if sum(tally.values())!=152765:raise ValueError(f'Expected 152,765 rows, got {sum(tally.values())}')
 report={'release':'TQH-C2 v1.2.5','total_rows':sum(tally.values()),'total_cells':len(cells),
    'label_counts':dict(tally),'raw_archive_sha256':{str(x):sha(Path(x)) for x in (args.abc,args.d)},
    'preparation':'Only flow format conversion, UID label join and stable ts sort; no model training/threshold modification.',
    'caveat':'Offline start-time sorting; Zeek conn.log fields are known on flow termination, not necessarily at start timestamp.',
    'cells':reports}
 (out/'PREPARATION_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
 print('Prepared',len(cells),'cells /',sum(tally.values()),'flows at',out)
 print('Labels:',dict(tally))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--abc',required=True,help='TQH-C2_labels_v110.zip')
 p.add_argument('--d',required=True,help='TQH-C2_labels_D.zip')
 p.add_argument('--out',required=True,help='Output directory, 48 distinct cells')
 run(p.parse_args())
