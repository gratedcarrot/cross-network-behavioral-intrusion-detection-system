#!/usr/bin/env python3
"""Reproduce CTU-IDSEVAL-6 V9 run on six separately reset Zeek captures."""
from pathlib import Path
import sys,joblib,argparse,zipfile,json,hashlib,collections
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from v9.evidence_guard import make_v9_evaluator,finish_v9
EXPECTED='735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675'
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--zeek',required=True,help='Original zeek.zip of six labeled captures')
 p.add_argument('--model-dir',default=str(HERE/'V8_CrossNetwork_Behavioral_IDS'))
 p.add_argument('--output',default='V9_CTU_IDSEVAL6_DEV_RESULTS.json')
 p.add_argument('--chunk-size',type=int,default=10000)
 a=p.parse_args()
 sys.path.insert(0,str(Path(a.model_dir)/'core'))
 from evaluate_v5 import read_zeek
 from evaluate_v8 import metric
 modelpath=Path(a.model_dir)/'models/v8_multiscale_specialists.joblib'
 assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==EXPECTED
 bundle=joblib.load(modelpath);assert bundle['source_only']
 totals=collections.Counter()
 individual={}
 with zipfile.ZipFile(a.zeek) as z:
  files=sorted(x for x in z.namelist() if x.startswith('zeek/') and x.endswith('.conn-labeled.log'))
  assert len(files)==6
  for name in files:
   df=read_zeek(z.read(name))
   label=df.label.astype(str).str.strip().str.lower()
   y=np.where(label=='malicious',1,np.where(label=='benign',0,-1)).astype(np.int8)
   ts=pd.to_numeric(df.ts).to_numpy(float)
   order=np.argsort(ts,kind='stable')
   bins=(ts[order]//600).astype(np.int64)
   bounds=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1,len(order)]
   ev=make_v9_evaluator(bundle,a.chunk_size)
   for lo,hi in zip(bounds[:-1],bounds[1:]):
    ix=order[lo:hi]
    ev.process(df.iloc[ix],y[ix],df.detailedlabel.astype(str).to_numpy()[ix])
   r=finish_v9(ev)
   cm=r['methods']['v9_three_path_episodes']
   for k in ('TP','FN','FP','TN'):totals[k]+=cm[k]
   n=name.split('/')[-1].replace('.conn-labeled.log','')
   individual[n]={'methods':r['methods'],'by_protocol':r['by_protocol'],'by_attack_family':r['by_attack_family'],
                  'audit':r['audit'],'count':r['counts']}
   print('CAPTURE',n,'V9',cm,flush=True)
 output={'model_sha256':EXPECTED,'dataset':'CTU-IDSEVAL-6','status':'retrospective development',
         'capture_state_reset':True,'overall_v9':metric(totals),'captures':individual}
 Path(a.output).write_text(json.dumps(output,indent=2))
 print('OVERALL',output['overall_v9'])
if __name__=='__main__':main()
