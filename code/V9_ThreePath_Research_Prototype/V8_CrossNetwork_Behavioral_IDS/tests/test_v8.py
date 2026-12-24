#!/usr/bin/env python3
"""V8 stateful feature and episode invariants. Run: python tests/test_v8.py"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'core'))
from v8_representation import HostBehavior,EpisodeDecisions,FEATURES
from evaluate_v8 import Evaluator

def make_sample(n=900):
    rng=np.random.default_rng(42)
    t=100000+np.arange(n)*.23
    ports=np.where(np.arange(n)%8<5,'22',
            np.where(np.arange(n)%9==0,'443','1883'))
    src=np.where(np.arange(n)%11<8,'10.0.0.6','10.0.0.7')
    dst=np.where(np.arange(n)%9<6,'172.16.0.3',
             np.array(['172.16.0.%d'%(10+(i%25)) for i in range(n)]))
    state=np.where(np.arange(n)%13<9,'S0','SF')
    data={
      'ts':t.astype(str),'uid':['U-%d'%i for i in range(n)],
      'id.orig_h':src,'id.orig_p':['40000']*n,
      'id.resp_h':dst,'id.resp_p':ports,
      'proto':['tcp']*n,
      'service':np.where(ports=='443','http','-'),
      'duration':np.where(state=='S0','-','0.03'),
      'orig_bytes':np.where(state=='S0','-','43'),
      'resp_bytes':np.where(state=='S0','-','8'),
      'orig_pkts':['1']*n,
      'resp_pkts':np.where(state=='S0','0','1'),
      'orig_ip_bytes':['52']*n,'resp_ip_bytes':['0']*n,
      'conn_state':state,
      'history':np.where(state=='S0','S','ShADadFf'),
      'missed_bytes':['0']*n
    }
    return pd.DataFrame(data)

def test():
    df=make_sample()
    a=HostBehavior().update(df)
    engine=HostBehavior()
    b=pd.concat([engine.update(df.iloc[i:i+97])
                 for i in range(0,len(df),97)],ignore_index=True)
    np.testing.assert_allclose(a.to_numpy(),b.to_numpy(),rtol=1e-6,atol=1e-6)
    assert list(a.columns)==list(FEATURES)
    np.testing.assert_allclose(a.to_numpy(),a.to_numpy())
    assert not np.isnan(a.to_numpy()).any()

    # A connection labelled malicious vs benign must not change an input.
    altered=df.copy();altered['label']=np.where(np.arange(len(df))%2,'1','0')
    x=HostBehavior().update(altered)
    np.testing.assert_array_equal(x.to_numpy(),a.to_numpy())

    alarm=np.zeros(len(df),bool)
    alarm[[10,20,30,600,660,700]]=True
    z1=EpisodeDecisions().decide(df,a,alarm)['episode']
    inst=EpisodeDecisions()
    z2=np.concatenate([inst.decide(df.iloc[i:i+83],b.iloc[i:i+83],alarm[i:i+83])['episode']
        for i in range(0,len(df),83)])
    np.testing.assert_array_equal(z1,z2)
    assert all(z1[alarm])
    assert not z1[:10].any() # no backfilled alerts

    art=joblib.load(ROOT/'models/v8_multiscale_specialists.joblib')
    assert art['source_only'] and art['features']==list(FEATURES)
    clf={k:mdl.predict_proba(a)[:,1] for k,mdl in art['model_heads'].items()}
    for c in clf.values():
        assert np.all(np.isfinite(c)) and np.all((0<=c)&(c<=1))
    from adaptive_repr import SIGNALS
    assert not any(w in FEATURES for w in ('uid','label','id.orig_h','id.resp_p'))
    evaluator=Evaluator(art,127)
    y=np.where(np.arange(len(df))%2==0,1,0).astype(np.int8)
    # Full synthetic bin. Its timestamps are all within one 10min boundary? 
    # Start 100000 mod600=400, 900*.23=207 => spans boundary. Use only first 350.
    evaluator.process(df.iloc[:350],y[:350],np.where(y[:350]==1,'attack','normal'))
    out=evaluator.finish()
    for metric in out['methods'].values():
        assert sum(metric[k] for k in ['TP','FN','FP','TN'])==350

    # Target labels do not reach feature extraction or the episode decision API.
    print('PASS: chronological equivalence, label isolation, multi-head inference,')
    print('      no backward episode alerts, feature schema, synthetic end-to-end scoring')

if __name__=='__main__':test()
