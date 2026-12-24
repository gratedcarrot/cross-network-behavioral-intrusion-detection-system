#!/usr/bin/env python3
"""V4 source-trained cross-network classifier + guarded label-free online adapter.

No target labels are consulted by feature construction, classifier prediction,
context thresholds, drift monitoring or adaptation. Labels enter only metrics.
Only the source-trained classifier and source benign calibration are saved.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import numpy as np
import pandas as pd
from v3_core import features as v3_features, canonicalize, metrics as confusion_metrics

DROP=("source_ai","source_ai_logit")
WINDOW_SECONDS=300.0

def source_features(raw):
    # Original IoT-23 pretrained model is NOT used in V4 features.
    # Causal counts are computed from full chronological traffic, including unknown labels.
    X,diagnostic=v3_features(raw,source_bundle=None,
      ai=np.zeros(len(raw),dtype=np.float32))
    return X.drop(columns=list(DROP)),diagnostic

def context_of(raw):
    x=canonicalize(raw)
    proto=x["proto"].astype(str).str.lower().to_numpy()
    state=x["conn_state"].astype(str).to_numpy()
    c=np.where(proto=="tcp",np.where(state=="S0","tcp_s0","tcp_other"),
       np.where(proto=="udp","udp","other"))
    return c.astype(str)

def _logit(p):
    x=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    return np.log(x/(1-x))

def _sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))

@dataclass
class BatchDiagnostics:
    n: int
    trusted: int
    adaptive_contexts: int
    protection_frozen: bool
    offsets: dict

class AdaptiveCalibrator:
    """Causal label-free, guarded normalization of the alarm threshold.

    Prediction for batch t uses ONLY states recorded from batches <t.
    Adaptive state consumes current scores AFTER predictions are emitted.
    Target-label columns are never accepted by this interface.

    Deliberately bounded to avoid learning bursts of attacks as benign.
    This is an experimental method; no guarantee of target FPR <=1%.
    """
    def __init__(self, calibration, minimum_trusted=256, memory=4096,
                 max_logit_delta=0.25, adaptation_strength=0.50,
                 min_safe_fraction=0.20, max_unadapted_alarm_rate=0.35):
        self.params=calibration
        self.minimum_trusted=int(minimum_trusted)
        self.memory=int(memory)
        self.max_logit_delta=float(max_logit_delta)
        self.adaptation_strength=float(adaptation_strength)
        self.min_safe_fraction=float(min_safe_fraction)
        self.max_unadapted_alarm_rate=float(max_unadapted_alarm_rate)
        self.hist={c:deque(maxlen=self.memory) for c in calibration['contexts']}
        self.batches=0
        self.frozen_batches=0
        self.trusted_total=0

    def _offset(self,context):
        d=self.params["contexts"][context]
        accepted=self.hist[context]
        if len(accepted)<self.minimum_trusted:
            return 0.
        med=float(np.median(np.fromiter(accepted,dtype=np.float64)))
        delta=med-float(d["source_reference_safe_median_logit"])
        return self.adaptation_strength*float(np.clip(
            delta,-self.max_logit_delta,self.max_logit_delta))

    def predict_batch(self, probs, contexts, update=True):
        probs=np.asarray(probs,dtype=float)
        contexts=np.asarray(contexts,dtype=str)
        if len(probs)!=len(contexts):
            raise ValueError("scores and contexts differ in length")
        if not np.all(np.isfinite(probs)) or np.any(probs<0) or np.any(probs>1):
            raise ValueError("non-finite or out-of-range model scores")
        known=set(self.params["contexts"])
        if set(np.unique(contexts))-known:
            raise ValueError("unknown protocol context")
        offsets={c:self._offset(c) for c in known}
        base=np.array([self.params["contexts"][c]["threshold_logit"] for c in contexts])
        delta=np.array([offsets[c] for c in contexts])
        logit=_logit(probs)
        strict=logit>base
        adaptive=logit>(base+delta)
        # Guard uses *unadapted* decisions, independent of current updates.
        safe=np.array([self.params["contexts"][c]["source_safe_ceiling_logit"]
                       for c in contexts])
        trusted=logit<=safe
        safe_fraction=float(np.mean(trusted)) if len(trusted) else 0.
        alarm_rate=float(np.mean(strict)) if len(strict) else 0.
        frozen=(safe_fraction<self.min_safe_fraction or
                alarm_rate>self.max_unadapted_alarm_rate)
        if update and len(probs):
            self.batches+=1
            if frozen:self.frozen_batches+=1
            else:
                for c in known:
                    keep=logit[trusted&(contexts==c)]
                    self.hist[c].extend(map(float,keep))
                    self.trusted_total+=len(keep)
        return strict,adaptive,BatchDiagnostics(
            n=len(probs),trusted=int(trusted.sum()) if not frozen else 0,
            adaptive_contexts=sum(bool(len(self.hist[c])>=self.minimum_trusted)
                                  for c in known),
            protection_frozen=frozen,offsets=offsets)

    def state(self):
        return {
          "batches":self.batches,"frozen_batches":self.frozen_batches,
          "trusted_updates":self.trusted_total,
          "trusted_counts":{k:len(v) for k,v in self.hist.items()},
          "current_logit_offsets":{k:self._offset(k) for k in self.hist},
        }

def evaluate_causally(raw, model_bundle, batch_seconds=600, return_scores=False):
    """For one capture; labels ignored and not accessed.

    Features for an event are causal even though built in a batch over the
    complete capture. Batches are separated by start-time bin; all predictions
    within bin precede its adaptive update.
    """
    X, diag=source_features(raw)
    if list(X.columns)!=list(model_bundle["features"]):
        raise ValueError("V4 model feature mismatch")
    p=model_bundle["model"].predict_proba(X,num_threads=1)[:,1]
    c=context_of(raw)
    ts=np.asarray(diag.ts)
    order=np.argsort(ts,kind="stable")
    adapt=AdaptiveCalibrator(model_bundle["calibration"])
    base_flags=np.zeros(len(raw),dtype=bool)
    adapted_flags=np.zeros(len(raw),dtype=bool)
    offsets=np.zeros(len(raw),dtype=np.float32)
    groups=(np.floor(ts[order]/batch_seconds)).astype('int64')
    idxs=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(order)]
    diagnostics=[]
    for a,b in zip(idxs[:-1],idxs[1:]):
        ix=order[a:b]
        base, dynamic, info=adapt.predict_batch(p[ix],c[ix])
        base_flags[ix]=base
        adapted_flags[ix]=dynamic
        offsets[ix]=np.array([info.offsets[k] for k in c[ix]])
        diagnostics.append({"epoch":int(groups[a]), "N":int(b-a),
                            "trusted":info.trusted,"update_frozen":info.protection_frozen,
                            "offsets":info.offsets})
    out={"source_only":base_flags,"adaptive":adapted_flags,
         "state":adapt.state(),"diagnostics":diagnostics}
    if return_scores:
        out["scores"]=p
        out["contexts"]=c
        out["adaptation_offsets"]=offsets
    return out
