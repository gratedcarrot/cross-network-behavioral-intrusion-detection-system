#!/usr/bin/env python3
"""Reproduce V9 experimental ToN-IoT evaluation from the original Zenodo ZIP.

No label enters model inference or V9 evidence gate. Model V8 frozen.
This is development data, NOT an untouched new network.
"""
from pathlib import Path
import argparse,hashlib,zipfile,sys,json,collections
import pandas as pd,numpy as np,joblib

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from v9.evidence_guard import make_v9_evaluator,finish_v9
C=['ts','src_ip','src_port','dst_ip','dst_port','proto','service','duration','src_bytes','dst_bytes','conn_state','missed_bytes','src_pkts','src_ip_bytes','dst_pkts','dst_ip_bytes','label','type']
R={'src_ip':'id.orig_h','src_port':'id.orig_p','dst_ip':'id.resp_h','dst_port':'id.resp_p',
'src_bytes':'orig_bytes','dst_bytes':'resp_bytes','src_pkts':'orig_pkts','dst_pkts':'resp_pkts',
'src_ip_bytes':'orig_ip_bytes','dst_ip_bytes':'resp_ip_bytes'}
FILES=['Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_1.csv',
'Ton_Iot/Processed_datasets/Processed_Network_dataset/Network_dataset_10.csv']
EXPECTED='735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675'
def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**20),b''): h.update(block)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--archive',required=True,help='Zenodo Ton_Iot.zip')
 p.add_argument('--model-dir',default=str(HERE/'V8_CrossNetwork_Behavioral_IDS'))
 p.add_argument('--chunk-size',type=int,default=10000)
 p.add_argument('--output',default='V9_ZENODO_DEV_RESULTS.json')
 a=p.parse_args()
 sys.path.insert(0,str(Path(a.model_dir)/'core'))
 from adaptive_repr import SIGNALS
 modelpath=Path(a.model_dir)/'models/v8_multiscale_specialists.joblib'
 assert sha256(modelpath)==EXPECTED
 bundle=joblib.load(modelpath)
 assert bundle['source_only']
 ev=make_v9_evaluator(bundle,a.chunk_size)
 file_counts={};processed=0;carry=None
 with zipfile.ZipFile(a.archive) as z:
  for file_id,name in enumerate(FILES,1):
   count=collections.Counter()
   with z.open(name) as file:
    for raw in pd.read_csv(file,usecols=C,chunksize=75000,low_memory=False):
     assert raw.label.isin([0,1]).all()
     assert (raw.ts.diff().dropna()>=0).all()
     count['rows']+=len(raw)
     count['benign']+=int((raw.label==0).sum())
     count['malicious']+=int((raw.label==1).sum())
     df=raw.rename(columns=R)
     df['uid']='-';df['history']='-'
     if carry is not None:
      prev,prevfid=carry
      assert prevfid==file_id
      df=pd.concat([prev,df],ignore_index=True)
      carry=None
     bins=(df.ts.to_numpy(np.float64)//600).astype('int64')
     edges=np.r_[0,np.flatnonzero(np.diff(bins)!=0)+1,len(df)]
     for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
      part=df.iloc[lo:hi]
      if j==len(edges)-2:
       carry=(part.copy(),file_id)
      else:
       ev.process(part[list(SIGNALS)],part.label.to_numpy(np.int8),part.type.astype(str).to_numpy(str))
       processed+=len(part)
   if carry is not None:
    last,prevfid=carry
    ev.process(last[list(SIGNALS)],last.label.to_numpy(np.int8),last.type.astype(str).to_numpy(str))
    processed+=len(last)
    carry=None
   file_counts[name.rsplit('/',1)[-1]]=dict(count)
   print('CAPTURE',file_id,'processed',processed,flush=True)
 result=finish_v9(ev)
 assert result['counts']['rows']==2_000_000==processed
 result.update({'dataset':'ToN-IoT Zenodo, processed files 1 and 10',
   'frozen_v8_model_sha256':EXPECTED,
   'archive_sha256':sha256(a.archive),
   'development_used_target_diagnostics_to_design_rule':True,
   'no_target_labels_passed_to_model_or_guard':True,
   'same_network_as_kaggle_toniot':True,
   'file_counts':file_counts,
   'limitations':['Not a newly held-out network; ToN-IoT labels were inspected during development.',
       'Only scanning and DoS categories represented in processed files.',
       'Source/label and protocol/label confounding may cause optimistic scores.',
       'No UDP or ICMP detection improvements (the frozen V8 model remains TCP-centric).',
       'S0 behavior evidence is not malware attribution and may miss slow single-host scans.',
       'Flow-weighted recall reflects large attack campaigns, not attack-session recall.']})
 Path(a.output).write_text(json.dumps(result,indent=2))
 print('FINAL V9',json.dumps(result['methods']['v9_three_path_episodes'],indent=2),flush=True)
 print('FILE',a.output,flush=True)
if __name__=='__main__':main()
