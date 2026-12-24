#!/usr/bin/env python3
"""Frozen IoT-23-only conventional LightGBM baseline on V9's IoT-SFC population.

No training, no target calibration, no target-specific threshold selection.  Reads
already-prepared, audited chronological IoT-SFC ``hours/*.csv.gz`` partitions.
Model trained on IoT-23 Hakai/Muhstik (60% train, 20% source calibration).
These results use the exact population/labels as V9 if count and MD5 checks pass.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import joblib
from iot23_single_source_baseline import metrics, score_chunk, add, filehash

HERE=Path(__file__).resolve().parent
EXPECTED={'rows':11547665,'malicious':5829876,'benign':5717789,'unknown':0}
EXPECTED_SOURCE_MD5='f4f5d496169670e9774d64127c117a48'
EXPECTED_MODEL_SHA='4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b'
CSV_HEADER=['ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p',
 'proto','service','duration','orig_bytes','resp_bytes','orig_pkts','resp_pkts',
 'orig_ip_bytes','resp_ip_bytes','conn_state','history','missed_bytes',
 'label','type_of_attack']
EXCLUDE_SCAN={'.venv','venv','.git','.cache','.local','.rustup','node_modules',
              '__pycache__','.npm','.cargo','.vscode','.gradle','.m2','Downloads',
              '.config','AppData','site-packages'}

def inspect_dir(root):
 root=Path(root).expanduser().resolve()
 p=root/'preparation_manifest.json'
 if not p.is_file(): return None
 try: m=json.loads(p.read_text())
 except (ValueError,OSError): return None
 if m.get('status')!='audit_pass' or m.get('duplicate_uid_64bit_digests')!=0:
  return None
 if m.get('conn_records_valid')!=EXPECTED['rows']:return None
 if not (root/'hours').is_dir():return None
 if not any((root/'hours').glob('*.csv.gz')):return None
 return m

def discover(home):
 candidates=[]
 for folder, dirs, names in os.walk(home):
  dirs[:]=[d for d in dirs if d not in EXCLUDE_SCAN and not d.startswith('tmp_')]
  if 'preparation_manifest.json' not in names:continue
  m=inspect_dir(folder)
  if m is not None:
   candidates.append((str(Path(folder).resolve()), m))
 # Prefer the original V9 input provenance, not just the row count.
 exact=[(p,m) for p,m in candidates if m.get('source_archive_md5',m.get('zip_md5'))==EXPECTED_SOURCE_MD5]
 if len(exact)==1:return Path(exact[0][0]),exact[0][1]
 if len(exact)>1:
  raise ValueError('Multiple IoT-SFC input directories with matching V9 checksum: '
                   +repr([p for p,_ in exact])+'; pass --input-dir explicitly.')
 if candidates:
  raise ValueError('Found prepared IoT-SFC directories, but none with the exact V9 source MD5: '
                   +repr([(p,m.get('source_archive_md5',m.get('zip_md5'))) for p,m in candidates])
                   +'; pass correct --input-dir; do not compare different populations.')
 raise FileNotFoundError('Could not locate audited IoT-SFC partitions under '+str(home)
        +'. To locate your copy run: find "$HOME" -name preparation_manifest.json -print\n'
        +'Then rerun with --input-dir /path/to/prepared-directory')

def compare(a,ref):
 def pair_metrics(b, v):
  return { 'conventional':b, 'v9':v,
   'recall_delta_percentage_points_v9_minus_conventional':
    (v['recall']-b['recall'])*100 if b['recall'] is not None and v['recall'] is not None else None,
   'fpr_delta_percentage_points_v9_minus_conventional':
    (v['fpr']-b['fpr'])*100 if b['fpr'] is not None and v['fpr'] is not None else None}
 return {'dataset':'iot-sfc',
  'population_counts_verified_equal':True,
  'reference_v9_model_sha256':ref['frozen_v8_model_sha256'],
  'conventional_model_sha256':a['model_sha256'],
  'overall':pair_metrics(a['overall'],ref['methods']['v9_three_path_episodes']),
  'by_protocol':{k:pair_metrics(b,ref['by_protocol'][k]['v9_three_path_episodes'])
                 for k,b in a['by_protocol'].items() if k in ref['by_protocol']},
  'by_attack_family':{k:pair_metrics(b,ref['by_attack_family'][k]['v9_three_path_episodes'])
                       for k,b in a['by_attack_family'].items() if k in ref['by_attack_family']},
  'caveats':['Frozen IoT-23-only per-flow LightGBM vs V9 trained on IoT-23 + CIC-IDS2017: data sources AND architecture differ.',
             'IoT-SFC was previously inspected during V9 development; not blind external validation.',
             'Performance at a single operating point, not a matched-FPR ROC comparison.',
             'Aggregate FPR can hide benign TCP-specific false alarms; report by protocol.']}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--input-dir',default='auto',help='Directory containing preparation_manifest.json and hours/*.csv.gz; default auto discovery')
 p.add_argument('--model',default=str(HERE/'iot23_only_lightgbm.joblib'))
 p.add_argument('--reference-v9',default=str(HERE/'V9_IOT_SFC_RESULTS.json'))
 p.add_argument('--chunk-size',type=int,default=4096)
 p.add_argument('--output',required=True)
 p.add_argument('--comparison-output')
 a=p.parse_args()
 if a.chunk_size<128 or a.chunk_size>100000:p.error('--chunk-size must be between 128 and 100000')
 input_dir,manifest=discover(Path.home()) if a.input_dir=='auto' else (Path(a.input_dir).expanduser().resolve(),inspect_dir(a.input_dir))
 if manifest is None:raise ValueError('Input folder must contain audited IoT-SFC manifest and hours/*.csv.gz')
 md5=manifest.get('source_archive_md5',manifest.get('zip_md5'))
 if md5!=EXPECTED_SOURCE_MD5:raise ValueError(f'IoT-SFC source archive MD5 differs from frozen V9 ({md5})')
 ref=json.loads(Path(a.reference_v9).read_text())
 if ref.get('counts')!=EXPECTED:raise ValueError('V9 reference counts differ from expected')
 if ref.get('source_info',{}).get('source_md5')!=md5:raise ValueError('V9 data source MD5 mismatch')
 model_sha=filehash(a.model)
 if model_sha!=EXPECTED_MODEL_SHA:raise ValueError('Incorrect conventional AI baseline model SHA256: '+model_sha)
 b=joblib.load(a.model)
 if b.get('manifest',{}).get('source_training_captures')!=['Hakai','Muhstik']:
  raise ValueError('Not the original frozen IoT-23-only baseline.')
 print('Prepared input:',input_dir,flush=True)
 print('V9 source MD5 matched:',md5,flush=True)
 files=sorted((input_dir/'hours').glob('*.csv.gz'))
 if not files: raise ValueError('No hour partition files found')
 print(f'{len(files)} source partitions; frozen baseline SHA256 {model_sha}',flush=True)
 agg={'overall':Counter(),'protocol':defaultdict(Counter),'family':defaultdict(Counter),'raw_rows':0}
 days=defaultdict(Counter);counts=Counter();last_bin=None
 for i,file in enumerate(files,1):
  local=Counter();onebin=None;day=None
  # Bound memory: streaming chunks even when one 10-minute partition is very large.
  for part in pd.read_csv(file,compression='gzip',dtype=str,keep_default_na=False,
                          chunksize=a.chunk_size,low_memory=False):
   if list(part.columns)!=CSV_HEADER:raise ValueError('IoT-SFC schema mismatch: '+str(file))
   ts=pd.to_numeric(part.ts,errors='raise').to_numpy(float)
   if not np.isfinite(ts).all():raise ValueError('Nonfinite timestamp: '+str(file))
   bins=np.floor(ts/600).astype(np.int64)
   if np.any(bins!=bins[0]) or (onebin is not None and bins[0]!=onebin):
    raise ValueError('Mixed timestamp bins in '+str(file))
   onebin=int(bins[0])
   label=part.label.astype(str).str.strip()
   y=np.where(label.isin(['1','1.0']),1,
     np.where(label.isin(['0','0.0']),0,-1)).astype(np.int8)
   counts.update({'rows':len(y),'malicious':int((y==1).sum()),
                  'benign':int((y==0).sum()),'unknown':int((y<0).sum())})
   before=agg['overall'].copy()
   score_chunk(b,part,y,part.proto.astype(str).str.lower(),part.type_of_attack.astype(str),agg)
   for k in ('TP','FN','FP','TN'):local[k]+=int(agg['overall'][k]-before[k])
   if day is None:
    day=pd.to_datetime(ts[0],unit='s',utc=True).strftime('%Y-%m-%d')
  if onebin is None:raise ValueError('Empty source partition '+str(file))
  if last_bin is not None and onebin<last_bin:raise ValueError('Out of order partition '+str(file))
  last_bin=onebin
  days[day].update(local)
  if i%50==0 or i==len(files):
   print(f'Completed {i}/{len(files)} partitions; {counts["rows"]:,} flows',flush=True)
 if dict(counts)!=EXPECTED:
  raise ValueError(f'Nonmatching IoT-SFC population; observed={dict(counts)}; expected={EXPECTED}. No result saved.')
 result={'baseline':'IoT-23-only conventional LightGBM; stateless Zeek-flow classifier',
         'dataset':'iot-sfc','model_sha256':model_sha,
         'model_training_provenance':b['manifest'],
         'no_target_training_or_calibration':True,
         'input_preparation_manifest':manifest,
         'input_prepared_folder':str(input_dir),
         'source_archive_md5':md5,
         'same_population_as_v9':True,
         'source_partition_files':len(files),
         'counts':dict(counts),'overall':metrics(agg['overall']),
         'by_protocol':{k:metrics(v) for k,v in sorted(agg['protocol'].items())},
         'by_attack_family':{k:metrics(v) for k,v in sorted(agg['family'].items())},
         'by_day':{k:metrics(v) for k,v in sorted(days.items())},
         'limitations':['IoT-23-only model is a comparison, not matched-data architecture ablation.',
          'These data were previously used for exploratory V9 analysis, not blind validation.',
          'Metrics are per connection; correlated attack sessions may dominate.']}
 cmp=compare(result,ref)
 out=Path(a.output).expanduser();out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,indent=2))
 cpath=Path(a.comparison_output).expanduser() if a.comparison_output else out.with_name(out.stem+'_VS_V9.json')
 cpath.write_text(json.dumps(cmp,indent=2))
 print('\nCONVENTIONAL AI',json.dumps(result['overall'],indent=2),flush=True)
 print('\nV9',json.dumps(ref['methods']['v9_three_path_episodes'],indent=2),flush=True)
 print('Saved baseline:',out,flush=True)
 print('Saved comparison:',cpath,flush=True)

if __name__=='__main__':main()
