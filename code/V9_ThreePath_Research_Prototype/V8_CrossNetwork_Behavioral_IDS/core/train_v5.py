#!/usr/bin/env python3
"""Train source denoising representation on IoT-23 and CIC-IDS2017 ONLY.

No UWF, CTU or IoT-SFC files are opened. The V4 source classifier is reused
without retraining, source labels select benign examples for denoising.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from train_sources_v4 import load_source
from adaptive_repr import encode,predict_source

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()

def cm(y,p):
 y=np.asarray(y,bool);p=np.asarray(p,bool)
 tp=int((y&p).sum());fn=int((y&~p).sum())
 fp=int((~y&p).sum());tn=int((~y&~p).sum())
 return {'TP':tp,'FN':fn,'FP':fp,'TN':tn,
         'recall':tp/(tp+fn) if tp+fn else None,
         'fpr':fp/(fp+tn) if fp+tn else None}

def fit(a):
 pieces=load_source(a)
 X=pd.concat([v[0] for v in pieces],ignore_index=True)
 y=np.concatenate([v[1] for v in pieces])
 contexts=np.concatenate([v[2] for v in pieces])
 split=np.concatenate([v[3] for v in pieces])
 domains=np.concatenate([v[4] for v in pieces])
 source=joblib.load(a.original_v4)
 if source['version']!='4.0.0-prototype' or list(X.columns)!=list(source['features']):
  raise ValueError('Untrusted pretrained V4 source model or field order mismatch')
 good=(split==0)&(~y)
 rng=np.random.default_rng(20261217)
 # Balanced sampling of BENIGN SOURCE traffic only, labels never used in loss.
 idx=np.concatenate([rng.choice(np.flatnonzero(good&(domains==dom)),
               size=25000,replace=True) for dom in ('IoT23','CICIDS2017')])
 x=X.to_numpy(np.float32)
 scaler=StandardScaler().fit(x[idx])
 clean=np.clip((x[idx]-scaler.mean_)/np.maximum(scaler.scale_,1e-6),-6,6).astype(np.float32)
 corrupted=clean.copy(); corrupted[rng.random(clean.shape)<.20]=0.
 auto=MLPRegressor(hidden_layer_sizes=(32,12,32),activation='relu',
       alpha=.01,batch_size=512,learning_rate_init=.001,max_iter=35,
       early_stopping=True,n_iter_no_change=6,validation_fraction=.10,
       random_state=20261217,verbose=False)
 print('Fitting denoising autoencoder on 50,000 sampled SOURCE benign flows',flush=True)
 auto.fit(corrupted,clean)
 bundle={'version':'5.0.0-adaptive-representation',
   'source_classifier':source['model'],'scale':scaler,
   'autoencoder':auto,'features':list(X.columns),
   'source_v4_sha256':sha256(a.original_v4),
   'source_datasets':['IoT-23','CIC-IDS2017 Tuesday'],
   'calibration':{},
   'adaptation':'unlabeled target isolation forest in frozen source-denoising latent space'}
 # Calibrate source-only thresholds using SOURCE benign calibration split.
 calib=(split==1)&(~y)
 _,rec=encode(X,bundle)
 rcal=rec[calib];ccal=contexts[calib];dcal=domains[calib]
 global_ae=float(np.quantile(rcal,.9995))
 pcal=source['calibration']['contexts']
 for ctx in ('tcp_s0','tcp_other','udp','other'):
  mask=ccal==ctx
  limits=[]
  for dom in ('IoT23','CICIDS2017'):
   ix=mask&(dcal==dom)
   if int(ix.sum())>=50:limits.append(float(np.quantile(rcal[ix],.9995)))
  th=max(limits) if limits else global_ae
  if mask.sum()<50:th=max(th,global_ae)
  bundle['calibration'][ctx]={
    'ai_threshold':float(pcal[ctx]['threshold']),
    'source_safe_ai':float(pcal[ctx]['source_safe_ceiling']),
    'ae_threshold':float(th),
    'source_calibration_benign_count':int(mask.sum())}
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 outfile=out/'v5_source_encoder.joblib'
 joblib.dump(bundle,outfile,compress=3)
 # Development-only: source held-out times already inspected in prior work.
 diagnostics={}
 for dom in ('IoT23','CICIDS2017'):
  ix=(split==2)&(domains==dom)
  Xd=X.iloc[np.flatnonzero(ix)]
  pp=predict_source(Xd,bundle)
  diagnostics[dom]={
     'sample_count':int(ix.sum()),'malicious_count':int(y[ix].sum()),
     'source_classifier':cm(y[ix],pp['ai']),
     'source_encoder_plus_classifier':cm(y[ix],pp['source_combined'])}
 report={'model_sha256':sha256(outfile),'source_v4_sha256':sha256(a.original_v4),
   'masked_reconstruction_rows':int(len(clean)),
   'denoising_iterations':int(auto.n_iter_),
   'denoising_training_loss':float(auto.loss_),
   'source_train_examples':int((split==0).sum()),
   'source_calibration_examples':int((split==1).sum()),
   'source_diag_examples':int((split==2).sum()),
   'source_diagnostics':diagnostics,
   'source_input_sha256':{k:sha256(getattr(a,k)) for k in
       ['iot_muhstik','iot_hakai','cic_sensors','cic_labels']},
   'scientific_limits':[
     'CIC labels matched retrospectively using same 5-tuple/minute methodology as prior work.',
     'Validation-domain labels are NOT used in source training or online adaptation.',
     'Both source domains have been inspected in earlier phases; source diagnostic is not blind.',
     'These source results do not establish transfer.']}
 (out/'source_training_manifest.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'sha256':report['model_sha256'],'source_diagnostics':diagnostics},indent=2))
 return report

if __name__=='__main__':
 p=argparse.ArgumentParser()
 for name in ('iot_muhstik','iot_hakai','cic_sensors','cic_labels'):
  p.add_argument('--'+name.replace('_','-'),required=True)
 p.add_argument('--original-v4',required=True)
 p.add_argument('--output',required=True)
 fit(p.parse_args())
