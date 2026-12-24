#!/usr/bin/env python3
"""Apply ORIGINAL V8 evaluator and V9 verifier unchanged to IoT-only learned heads."""
from __future__ import annotations
import argparse, json, sys, hashlib
from pathlib import Path
import joblib
import numpy as np
from iot_only_heads import AlwaysBenignCredential

EXPECTED_HEADS = ('scan','credential','other')
EXPECTED_COUNTS = {
 'iot-sfc':{'rows':11547665,'malicious':5829876,'benign':5717789,'unknown':0},
 'ctu':{'rows':184540,'malicious':2038,'benign':173108,'unknown':9394},
}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def metric(c):
    tp,fn,fp,tn=(int(c.get(k,0)) for k in ('TP','FN','FP','TN'))
    r=tp/(tp+fn) if tp+fn else None
    f=fp/(fp+tn) if fp+tn else None
    return {'TP':tp,'FN':fn,'FP':fp,'TN':tn,
            'recall':r,'fpr':f,
            'balanced_accuracy': (r+1-f)/2 if r is not None and f is not None else None,
            'precision': tp/(tp+fp) if tp+fp else None}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--mode',required=True,choices=('iot-sfc','ctu'))
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--chunk-size',type=int,default=10000)
    p.add_argument('--smoke-test',action='store_true',help='Developer-only synthetic fixture; never use for paper')
    a=p.parse_args()
    if a.chunk_size<100:raise ValueError('chunk-size must be >=100')
    original=Path(a.original).resolve()
    sys.path.insert(0,str(original))
    sys.path.insert(0,str(original/'V8_CrossNetwork_Behavioral_IDS/core'))
    from v9.evidence_guard import make_v9_evaluator, finish_v9
    from evaluate_v8 import run
    from v8_representation import FEATURES
    path=Path(a.model).resolve()
    bundle=joblib.load(path)  # locally trained trusted user research artifact
    if bundle.get('version')!='8.0.0-multiscale-episodes':
        raise RuntimeError('Incorrect model version')
    if bundle.get('features')!=list(FEATURES):
        raise RuntimeError('Feature schema mismatch with original V8')
    if tuple(bundle['model_heads'])!=EXPECTED_HEADS:
        raise RuntimeError('Wrong model head order; expected original scan,credential,other')
    if not isinstance(bundle['model_heads']['credential'],AlwaysBenignCredential):
        raise RuntimeError('Credential head unexpectedly trained; IoT-only model must be CIC-free')
    if bundle.get('training_sources')!=['IoT-23 Hakai+Muhstik']:
        raise RuntimeError('Non-IoT source present in the ablation model')
    if any(t < .5 for t in bundle['thresholds'].values()):
        raise RuntimeError('Unexpected below-minimum specialist threshold')
    evaluator=make_v9_evaluator(bundle,a.chunk_size)
    src=run(a.mode,a.input,evaluator)
    res=finish_v9(evaluator)
    got={k:int(res['counts'].get(k,0)) for k in EXPECTED_COUNTS[a.mode]}
    if not a.smoke_test and got!=EXPECTED_COUNTS[a.mode]:
        raise RuntimeError(f'NOT comparable to prior original V9: {got} expected {EXPECTED_COUNTS[a.mode]}')
    for name,m in res['methods'].items():
        m.update(metric(m))
    for group in ('by_protocol','by_attack_family','by_day'):
        for k,g in res[group].items():
            for name,m in g.items():m.update(metric(m))
    if not a.smoke_test and res['methods']['v8_credential']['TP']!=0:
        raise RuntimeError('Credential head is not disabled')
    res.update({
      'dataset': 'IoT-SFC V3' if a.mode=='iot-sfc' else 'CTU-SME-11 / Windows7AD-1',
      'model': 'IoT-23-only Hybrid Detector source ablation',
      'training_sources':['IoT-23 Hakai','IoT-23 Muhstik'],
      'model_sha256':sha256(path),
      'frozen_dual_source_reference_sha256':'735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675',
      'source_info':src,
      'no_target_training_or_calibration': True,
      'target_labels_used_for_scoring_only': True,
      'credential_head_status': 'inactive_no_iot23_credential_positive_training_labels',
      'evaluator': 'Unchanged original V8 Evaluator and V9 CausalS0Verifier',
      'smoke_test':bool(a.smoke_test),
      'caveats':[
        'IoT-only training cannot preserve a trained credential specialist because all credential-positive source labels came from CIC-IDS2017.',
        'Other specialists retrained with original code and unchanged features/hyperparameters/episode/evidence logic.',
        'IoT-SFC and CTU-SME-11 have been inspected during development; not blind evaluation.',
        'Source class/source-domain weighting necessarily changes when CIC is removed.',
        'These are offline Zeek flow evaluations, not real-time causality proofs.'
      ]})
    out=Path(a.output).expanduser();out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(res,indent=2)+'\n')
    print('SCORE COMPLETE',a.mode,'rows',got['rows'], 'model',res['model_sha256'],flush=True)
    print(json.dumps({'direct':res['methods']['v8_direct'],
                      'final':res['methods']['v9_three_path_episodes']},indent=2),flush=True)
    print('RESULT',out,flush=True)

if __name__=='__main__':main()
