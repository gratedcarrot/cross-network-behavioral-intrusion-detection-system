#!/usr/bin/env python3
"""Frozen, IoT-23-only conventional LightGBM evaluation on CTU-SME-11.

Requires the *same seven Zeek daily files* as previously used for the frozen
V9 test. No retraining, no threshold selection on CTU labels.
"""
from __future__ import annotations
import argparse, json, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import joblib
from iot23_single_source_baseline import (score_chunk, zeek_bytes_reader, add,
                                           metrics, filehash)

EXPECTED_MEMBERS=[
 f'CTU-SME-11/Experiment-VM-Microsoft-Windows7AD-1/2023-02-{day:02d}/zeek/conn.log.labeled'
 for day in range(20,27)]
EXPECTED_COUNTS={'rows':184540, 'malicious':2038, 'benign':173108, 'unknown':9394}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--archive',required=True)
 p.add_argument('--model',default=str(Path(__file__).parent/'iot23_only_lightgbm.joblib'))
 p.add_argument('--output',required=True)
 p.add_argument('--chunk-size',type=int,default=10000)
 a=p.parse_args()
 if a.chunk_size<1:p.error('--chunk-size must be positive')
 b=joblib.load(a.model)
 if b.get('manifest',{}).get('source_training_captures')!=['Hakai','Muhstik']:
  raise RuntimeError('Model is not the IoT23 single-source frozen baseline')
 agg={'overall':Counter(),'protocol':defaultdict(Counter),'family':defaultdict(Counter),'raw_rows':0}
 captures={};unique_uids=set();summed=Counter();daily_results={}
 with zipfile.ZipFile(a.archive) as z:
  files=sorted(n for n in z.namelist() if n.endswith('/zeek/conn.log.labeled'))
  if files!=EXPECTED_MEMBERS:
   raise ValueError('Mismatch: expected exact seven CTU-SME-11 Windows7AD days used for V9. Got '+repr(files))
  for name in files:
   d=zeek_bytes_reader(z.read(name))
   if len(d.uid)!=d.uid.nunique():raise ValueError('Repeated UID within '+name)
   repeated=set(d.uid).intersection(unique_uids)
   if repeated:raise ValueError('Repeated UID between CTU capture files')
   unique_uids.update(d.uid)
   label=d.label.astype(str).str.strip().str.lower()
   y=np.where(label.eq('malicious'),1,np.where(label.eq('benign'),0,-1)).astype('int8')
   summed.update({'rows':len(y),'malicious':int((y==1).sum()),
     'benign':int((y==0).sum()),'unknown':int((y<0).sum())})
   local={'overall':Counter(),'protocol':defaultdict(Counter),'family':defaultdict(Counter),'raw_rows':0}
   for lo in range(0,len(y),a.chunk_size):
    part=d.iloc[lo:lo+a.chunk_size]
    score_chunk(b,part,y[lo:lo+len(part)],part.proto.astype(str).str.lower(),
                part.detailedlabel.astype(str),local)
   captures[name]={'rows':len(y),'malicious':int((y==1).sum()),
       'benign':int((y==0).sum()),'unknown':int((y<0).sum()),
       'metrics':metrics(local['overall'])}
   add(agg['overall'],local['overall'])
   agg['raw_rows']+=local['raw_rows']
   for k,v in local['protocol'].items():add(agg['protocol'][k],v)
   for k,v in local['family'].items():agg['family'][k].update(v)
   print(f'Scored: {name} ({len(y):,} rows)',flush=True)
 if dict(summed)!=EXPECTED_COUNTS:
  raise ValueError(f'CTU-SME11 input population differs from frozen-V9 population: {dict(summed)} != {EXPECTED_COUNTS}')
 out={
  'baseline':'IoT-23-only conventional LightGBM; flow-only, no episodes',
  'dataset':'CTU-SME-11/Experiment-VM-Microsoft-Windows7AD-1',
  'model_sha256':filehash(a.model),'input_sha256':filehash(a.archive),
  'source_training':b['manifest']['source_training_captures'],
  'training_provenance':b['manifest'],
  'identical_population_checks':{'expected_v9':EXPECTED_COUNTS,'actual':dict(summed),
       'same_seven_day_file_names':True,'no_duplicate_uids':True},
  'no_target_training_or_calibration':True,
  'overall':metrics(agg['overall']),
  'by_protocol':{k:metrics(v) for k,v in sorted(agg['protocol'].items())},
  'by_attack_family':{k:metrics(v) for k,v in sorted(agg['family'].items())},
  'captures':captures,
  'caveats':['Matches V9 capture names and label totals, but the V9 JSON does not record a comparable input archive SHA256.',
      'Model trained only on Hakai/Muhstik, V9 trained on IoT-23 and CIC Tuesday.',
      'All metrics are flow-weighted, not attack-session measurements.']}
 output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(out,indent=2))
 print(json.dumps({'dataset':out['dataset'],'overall':out['overall'],'saved':str(output)},indent=2),flush=True)

if __name__=='__main__':main()
