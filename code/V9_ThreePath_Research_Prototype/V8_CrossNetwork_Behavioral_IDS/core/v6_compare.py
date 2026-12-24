#!/usr/bin/env python3
"""V6 shadow promotion benchmark (development-only; no target labels in inference)."""
import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import joblib
import adaptive_repr
import evaluate_v5
from adaptive_guard_v6 import AdaptiveNormality as Guarded
Original = adaptive_repr.AdaptiveNormality

def run(mode, path, model, arm, chunk_size):
    class Selected(Guarded if arm=="guarded" else Original):
        def __init__(self, artifact, *args, **kwargs):
            if arm=="frozen":
                kwargs["retrain_every"]=10**18
            super().__init__(artifact,*args,**kwargs)
    adaptive_repr.AdaptiveNormality=Selected
    evaluate_v5.AdaptiveNormality=Selected
    if mode=="iot-sfc":
        out=evaluate_v5.score_iot_sfc(path,model,chunk_size)
        method="adaptive_local_isolation"
        return {"counts":out["counts"],"metrics":out["methods"][method],
                "by_day":{d:methods[method] for d,methods in out["by_day"].items()},
                "by_family":{d:methods[method] for d,methods in out["by_family"].items()},
                "adaptation_audit":out["adaptation_audit"]}
    if mode=="ctu":
        raw,y,families,info=evaluate_v5.load_ctu(path)
    else:
        raw,y,families,info=evaluate_v5.load_uwf(path)
    out=evaluate_v5.score_dataset(raw,y,families,model,mode,info)
    return {"counts":out["labeled"],
            "metrics":out["methods"]["adaptive_local_isolation"],
            "by_family":out["attack_families"],
            "adaptation_audit":out["adaptation_audit"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",required=True,choices=["ctu","uwf","iot-sfc"])
    p.add_argument("--input",required=True)
    p.add_argument("--arm",choices=["guarded","original","frozen"],default="guarded")
    p.add_argument("--output",required=True)
    p.add_argument("--chunk-size",type=int,default=10000)
    p.add_argument("--model",default=str(Path(__file__).parent/"models/v5_source_encoder.joblib"))
    a=p.parse_args()
    path=Path(a.model)
    model=joblib.load(path)
    assert model.get("version")=="5.0.0-adaptive-representation"
    out=run(a.mode,a.input,model,a.arm,a.chunk_size)
    out.update(dataset=a.mode,arm=a.arm,model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
       training_target_labels_used=False, retrospective_development=True,
       note="No target labels are input into adaptation. V6 shadow gate is an experimental heuristic.")
    Path(a.output).write_text(json.dumps(out,indent=2,default=str))
    print("RESULT",a.arm,a.mode,json.dumps(out["metrics"]["end_to_end"],indent=2),flush=True)
    print("saved",a.output,flush=True)
if __name__=="__main__":main()
