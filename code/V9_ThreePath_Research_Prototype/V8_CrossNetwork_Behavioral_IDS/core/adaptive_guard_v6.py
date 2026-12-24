#!/usr/bin/env python3
"""V6 experimental guarded promotion: separate reference calibration.

No target label is accepted by the detector API. All adaptation comes from
previous unlabeled batches; current batch is predicted BEFORE any update.
Reference training uses only IoT-23/CIC; supplied source V4 head is frozen.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from sklearn.ensemble import IsolationForest
from v4_adaptive import source_features, context_of

SIGNALS=('ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p',
        'proto','service','duration','orig_bytes','resp_bytes','conn_state',
        'history','missed_bytes','orig_pkts','orig_ip_bytes','resp_pkts','resp_ip_bytes')
CONTEXTS=('tcp_s0','tcp_other','udp','other')

def encode(X, artifact):
    """The bottleneck of the source-trained masked denoising autoencoder."""
    x=np.asarray(X,dtype=np.float32)
    scaler=artifact['scale']
    x=np.clip((x-scaler.mean_)/np.maximum(scaler.scale_,1e-6),-6.,6.)
    z=x.astype(np.float32)
    latent=None
    mlp=artifact['autoencoder']
    for i,(w,b) in enumerate(zip(mlp.coefs_[:-1],mlp.intercepts_[:-1])):
        z=np.maximum(z@w+b,0).astype(np.float32)
        if i==1:latent=z.copy()
    reconstruction=z@mlp.coefs_[-1]+mlp.intercepts_[-1]
    error=np.mean((reconstruction-x)**2,axis=1).astype(np.float32)
    return latent,error

def predict_source(X,artifact):
    if list(X.columns)!=list(artifact['features']):
        raise ValueError('Source model feature order changed')
    prob=artifact['source_classifier'].predict_proba(X,num_threads=1)[:,1]
    emb,err=encode(X,artifact)
    # Context derives ONLY from per-flow source features, NOT target labels.
    p=X.is_tcp.to_numpy(bool);s0=X.is_s0.to_numpy(bool)
    u=X.is_udp.to_numpy(bool)
    context=np.where(p,np.where(s0,'tcp_s0','tcp_other'),
                     np.where(u,'udp','other')).astype(str)
    calib=artifact['calibration']
    ai_th=np.array([calib[c]['ai_threshold'] for c in context],dtype=np.float64)
    ae_th=np.array([calib[c]['ae_threshold'] for c in context],dtype=np.float64)
    ai=prob>ai_th
    combined=ai|(err>ae_th)
    return {'prob':prob,'emb':emb,'reconstruction_error':err,
            'context':context,'ai':ai,'source_combined':combined}

class AdaptiveNormality:
    """Local anomaly detection on source embeddings, trained without target labels.

    5k initial unlabeled flows for fitting, next 1k for initial cutoff.
    Entire 10-minute bins containing those flows are warmup (no alarms).
    Periodic guarded refits train on screened historical embeddings; any
    proposed model is recalibrated on a fresh subsequent unlabeled window.
    This is a heuristic; neither contamination resistance nor FPR is guaranteed.
    """
    def __init__(self,artifact,seed=20261217,initial_train=5000,
                 initial_cal=1000,trees=160,quantile=.995,
                 retrain_every=20000):
        self.artifact=artifact;self.rng=np.random.default_rng(seed)
        self.initial_train=initial_train;self.initial_cal=initial_cal
        self.trees=trees;self.quantile=quantile
        self.retrain_every=retrain_every
        self.boot=[];self.boot_n=0;self.model=None;self.threshold=None
        self.reference_score=None;self.accepted=deque(maxlen=7000)
        self.accepted_since_retrain=0
        self.shadow_model=None;self.shadow_scores=[];self.shadow_n=0
        self.bins=0;self.warmup_flows=0;self.scored_flows=0
        self.updated_batches=0;self.frozen_batches=0;self.refits=0
        self.pending_refits_rejected=0;self.history_rates=deque(maxlen=48)
        self.anchor=None;self.promotion_log=[]
        self.anchor_tolerance=.015;self.max_anchor_alarm=.03

    def fit_if(self,emb):
        return IsolationForest(n_estimators=self.trees,
             max_samples=min(512,len(emb)),n_jobs=1,
             random_state=20261217+self.refits).fit(emb)

    def predict_bin(self,emb,prob,context):
        emb=np.asarray(emb,dtype=np.float32)
        prob=np.asarray(prob,dtype=float)
        context=np.asarray(context,dtype=str)
        n=len(emb)
        if not(len(prob)==len(context)==n):raise ValueError('Lengths differ')
        self.bins+=1
        empty={'alert':np.zeros(n,dtype=bool),
               'eligible':np.zeros(n,dtype=bool)}
        if self.model is None:
            self.boot.append(emb)
            self.boot_n+=n;self.warmup_flows+=n
            if self.boot_n>=self.initial_train+self.initial_cal:
                samples=np.concatenate(self.boot,axis=0)
                train=samples[:self.initial_train]
                calib=samples[self.initial_train:self.initial_train+self.initial_cal]
                self.model=self.fit_if(train)
                self.reference_score=-self.model.score_samples(calib)
                self.threshold=float(np.quantile(self.reference_score,self.quantile))
                self.accepted.extend([x.copy() for x in train])
                self.anchor=calib.copy()
                self.boot=[]
            self.history_rates.append(n)
            return empty
        # All current decisions are made with PREVIOUS target state.
        score=-self.model.score_samples(emb)
        flagged=score>self.threshold
        self.scored_flows+=n
        # Shadow refit is evaluated only AFTER the active model predicted.
        if self.shadow_model is not None:
            shadow=-self.shadow_model.score_samples(emb)
            self.shadow_scores.append(shadow)
            self.shadow_n+=n
        cal=self.artifact['calibration']
        ai_threshold=np.array([cal[c]['ai_threshold'] for c in context],dtype=float)
        safe_ai=np.array([cal[c]['source_safe_ai'] for c in context],dtype=float)
        alarm_fraction=float(flagged.mean()) if n else 0
        source_alarm_fraction=float((prob>ai_threshold).mean()) if n else 0
        burst=(len(self.history_rates)>=8 and n>max(500,4*np.median(self.history_rates)))
        protected=alarm_fraction>.25 or source_alarm_fraction>.30 or burst
        self.history_rates.append(n)
        if self.shadow_model is not None and self.shadow_n>=1000:
            nextscore=np.concatenate(self.shadow_scores)[:1000]
            threshold_new=float(np.quantile(nextscore,self.quantile))
            # V6 SHADOW GATE: candidate threshold anchored on initial
            # *historical* observations rather than the current potentially
            # attacked window. No ground truth is accessed.
            old_anchor=-self.model.score_samples(self.anchor)
            new_anchor=-self.shadow_model.score_samples(self.anchor)
            threshold_new=float(np.quantile(new_anchor,self.quantile))
            old_alert=(old_anchor>self.threshold)
            new_alert=(new_anchor>threshold_new)
            disagreement=float(np.mean(old_alert!=new_alert))
            new_anchor_rate=float(np.mean(new_alert))
            # Additional reference: the 1% most anomalous under old model
            # should still be anomalous under candidate (top 2% rank).
            anchor_n=len(old_anchor)
            high_n=max(1,int(np.ceil(.01*anchor_n)))
            suspicious=np.argsort(old_anchor)[-high_n:]
            new_top=np.argsort(new_anchor)[-max(1,int(np.ceil(.02*anchor_n))):]
            retention=float(np.isin(suspicious,new_top).mean())
            accept=(not protected and np.isfinite(threshold_new)
                    and new_anchor_rate<=self.max_anchor_alarm
                    and disagreement<=self.anchor_tolerance
                    and retention>=.8)
            self.promotion_log.append({
                'bin':int(self.bins),'accepted':bool(accept),
                'protected':bool(protected),'anchor_flip':disagreement,
                'anchor_alarm_rate':new_anchor_rate,
                'suspicious_anchor_retention':retention,
                'old_threshold':float(self.threshold),
                'candidate_threshold':threshold_new})
            if accept:
                self.model=self.shadow_model
                self.threshold=threshold_new
                # Use the fixed anchor distribution, not new traffic.
                self.reference_score=new_anchor
                self.refits+=1
            else:self.pending_refits_rejected+=1
            self.shadow_model=None;self.shadow_scores=[];self.shadow_n=0
        if protected:
            self.frozen_batches+=1
            return {'alert':flagged,'eligible':np.ones(n,dtype=bool)}
        self.updated_batches+=1
        safe=(prob<=safe_ai)&(score<=np.quantile(self.reference_score,.8))
        idx=np.flatnonzero(safe)
        if len(idx)>512:idx=self.rng.choice(idx,512,replace=False)
        for i in idx:self.accepted.append(emb[i].copy())
        self.accepted_since_retrain+=len(idx)
        if (self.shadow_model is None and
            self.accepted_since_retrain>=self.retrain_every and
            len(self.accepted)>=6000):
            retained=np.asarray(self.accepted,dtype=np.float32)
            self.shadow_model=self.fit_if(retained[-5000:])
            self.shadow_scores=[];self.shadow_n=0
            self.accepted_since_retrain=0
        return {'alert':flagged,'eligible':np.ones(n,dtype=bool)}

    def audit(self):
        return {'initial_unlabeled_warmup':self.warmup_flows,
                'post_warmup_scored':self.scored_flows,
                'bins':self.bins,'updated_batches':self.updated_batches,
                'frozen_batches':self.frozen_batches,
                'local_model_refits':self.refits,
                'rejected_model_refits':self.pending_refits_rejected,
                'calibration_threshold':self.threshold,
                'target_attack_labels_accessed':False,
                'shadow_proposals':len(self.promotion_log),
                'shadow_rejections':self.pending_refits_rejected,
                'promotion_examples':self.promotion_log[:50]}

def score_full(raw,artifact,step=600):
    """Full memory for CTU/UWF; labels are not accepted or examined."""
    df=raw[list(SIGNALS)].copy()
    ts=np.asarray(df.ts,dtype=np.float64)
    order=np.argsort(ts,kind='stable')
    X,_=source_features(df)
    pred=predict_source(X,artifact)
    local=AdaptiveNormality(artifact)
    alert=np.zeros(len(df),dtype=bool)
    eligible=np.zeros(len(df),dtype=bool)
    groups=(np.floor(ts[order]/step)).astype(np.int64)
    bounds=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(order)]
    for a,b in zip(bounds[:-1],bounds[1:]):
        ix=order[a:b]
        r=local.predict_bin(pred['emb'][ix],pred['prob'][ix],pred['context'][ix])
        alert[ix]=r['alert'];eligible[ix]=r['eligible']
    return {'ai':pred['ai'],'source_combined':pred['source_combined'],
            'adaptive':alert,'eligible':eligible,'audit':local.audit()}
