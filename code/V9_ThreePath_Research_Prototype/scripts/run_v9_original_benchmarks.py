#!/usr/bin/env python3
"""Run frozen-V8 + V9 three-path guard on existing CTU-SME-11, UWF, IoT-SFC.
This does NOT use labels for inference. Targets already inspected for V8 are
development/stress tests rather than new blind cross-network validations.
"""
from pathlib import Path
import argparse,sys,joblib,hashlib,json
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from v9.evidence_guard import make_v9_evaluator,finish_v9
EXPECTED='735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675'
def hashfile(f):
 h=hashlib.sha256()
 with open(f,'rb') as s:
  for block in iter(lambda:s.read(2**20),b''):h.update(block)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--mode',choices=['ctu','uwf','iot-sfc'],required=True)
 p.add_argument('--input',required=True)
 p.add_argument('--model-dir',default=str(HERE/'V8_CrossNetwork_Behavioral_IDS'))
 p.add_argument('--chunk-size',type=int,default=10000)
 p.add_argument('--output',required=True)
 a=p.parse_args()
 sys.path.insert(0,str(Path(a.model_dir)/'core'))
 from evaluate_v8 import run
 mod=Path(a.model_dir)/'models/v8_multiscale_specialists.joblib'
 assert hashfile(mod)==EXPECTED
 bundle=joblib.load(mod);assert bundle['source_only']
 ev=make_v9_evaluator(bundle,a.chunk_size)
 source_meta=run(a.mode,a.input,ev)
 final=finish_v9(ev)
 final['source_info']=source_meta
 final['frozen_v8_model_sha256']=EXPECTED
 final['dataset']=a.mode
 final['target_labels_not_used_for_decisions']=True
 Path(a.output).write_text(json.dumps(final,indent=2))
 print(json.dumps({'counts':final['counts'],'v9':final['methods']['v9_three_path_episodes']},indent=2))
if __name__=='__main__':main()
