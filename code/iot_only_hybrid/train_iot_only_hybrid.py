#!/usr/bin/env python3
"""True IoT-23 source ablation of the ORIGINAL V8/V9 Zeek Hybrid Detector.

Reuses original V8: Zeek IoT source reader, temporal HostBehavior features,
60/20/20 source splits, sampling, LightGBM parameters, threshold calibration,
specialist taxonomy and RNG seed. NO CIC or target flows are read.

Caveat: original taxonomy has no IoT-23 credential positives. Credential
head must be inactive rather than fitted on invented labels.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from iot_only_heads import AlwaysBenignCredential

EXPECTED_ORIGINAL_MODEL = '735cf3406bcdff1b74d1d34eb441d4807801ceaf74dc4f8937b07e883bb3a675'
EXPECTED = {
    'hakai': '4877ca8f0f01902fbd18d28b7d06cb3d0be082355b7f2c8862c9deef1782eb8a',
    'muhstik': '9851009bbca03e15089fa1a356dd4b5eee4a98161a51703626058a0b507f50d0',
}
EXPECTED_ROWS = {'hakai': (10403, 8222, 2181), 'muhstik': (156103, 151567, 4536)}


def hashfile(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(a):
    original = Path(a.original).resolve()
    model_path = original / 'V8_CrossNetwork_Behavioral_IDS/models/v8_multiscale_specialists.joblib'
    core = original / 'V8_CrossNetwork_Behavioral_IDS/core'
    if not model_path.is_file() or not core.is_dir():
        raise FileNotFoundError('Original full V9 prototype source archive not found at ' + str(original))
    if hashfile(model_path) != EXPECTED_ORIGINAL_MODEL:
        raise RuntimeError('Original frozen two-source model hash mismatch; refusing uncontrolled comparison')
    sys.path.insert(0, str(core))
    from train_sources_v4 import read_iot_labeled
    from train_v8_sources import prep, HEADS
    from v8_representation import FEATURES
    frozen = joblib.load(model_path)  # user-provided trusted research bundle
    if frozen['version'] != '8.0.0-multiscale-episodes' or frozen['features'] != list(FEATURES):
        raise RuntimeError('Original V8 model/feature schema differs')
    for name in EXPECTED:
        actual = hashfile(getattr(a, name))
        if actual != EXPECTED[name]:
            raise RuntimeError(f'{name} source hash mismatch: {actual}; expected {EXPECTED[name]}')

    # The original frozen V8 training manifest *recorded reversed path slots*:
    # original CLI --iot-hakai was given Muhstik bytes, and --iot-muhstik
    # was given Hakai bytes. We match actual source order exactly to keep
    # the IoT-only fit as close as possible to the original RNG/feature path.
    legacy_slots = [('hakai', Path(a.muhstik)), ('muhstik', Path(a.hakai))]
    if (frozen['source_inputs'].get('iot_hakai') != EXPECTED['muhstik'] or
            frozen['source_inputs'].get('iot_muhstik') != EXPECTED['hakai']):
        raise RuntimeError('Legacy original slot-to-file mapping changed; abort before training')
    print('Original manifest IoT source slots are reversed; reproducing original file ordering', flush=True)
    parts = []
    for slot, path in legacy_slots:
        raw = read_iot_labeled(path, slot)
        true_name = 'muhstik' if slot == 'hakai' else 'hakai'
        expected_n, expected_pos, expected_neg = EXPECTED_ROWS[true_name]
        counts = (len(raw), int(raw['y'].sum()), int((~raw['y']).sum()))
        if counts != (expected_n, expected_pos, expected_neg):
            raise RuntimeError(f'{true_name} source population differs: {counts}')
        part = prep(raw, 'IoT23', slot)
        counts_by_head = {h: int(part[h].sum()) for h in HEADS}
        print(f'{true_name} (legacy slot {slot}): {counts}, roles {counts_by_head}', flush=True)
        parts.append(part)
    x = pd.concat([p['x'] for p in parts], ignore_index=True)
    split = np.concatenate([p['split'] for p in parts])
    valid = np.concatenate([p['valid'] for p in parts])
    benign = np.concatenate([p['benign'] for p in parts])
    dom = np.concatenate([np.repeat(p['domain'], len(p['x'])) for p in parts])
    flags = {h: np.concatenate([p[h] for p in parts]) for h in HEADS}
    if flags['credential'].sum() != 0:
        raise AssertionError('Unexpected credential positives from IoT-23; attack taxonomy changed')
    if len(x) != sum(EXPECTED_ROWS[k][0] for k in EXPECTED):
        raise AssertionError('Source feature rows differ')
    train = (split == 0) & valid
    cal = (split == 1) & valid
    diag = (split == 2) & valid
    tcp = x.bh_is_tcp.to_numpy(float) > .5
    rng = np.random.default_rng(20261217)
    models = {}
    thresholds = {}
    report = {}
    for h in HEADS:
        if h == 'credential':
            models[h] = AlwaysBenignCredential()
            thresholds[h] = .5
            report[h] = {
                'status': 'inactive_no_iot_credential_positive_labels',
                'training_rows': 0, 'training_attack_rows': 0, 'threshold': .5,
                'reason': 'Original IoT-23 taxonomy contains no credential positives; CIC strictly excluded',
            }
            print('credential: inactive (no legitimate IoT-23 credential-positive examples)', flush=True)
            continue
        subset = tcp if h == 'scan' else np.ones(len(x), dtype=bool)
        pos = flags[h]
        fit_mask = train & subset & (benign | pos)
        pos_all = np.flatnonzero(fit_mask & pos)
        neg_all = np.flatnonzero(fit_mask & benign)
        if len(pos_all) < 100 or len(neg_all) < 100:
            raise RuntimeError(f'Insufficient source training for {h}: {len(pos_all)} pos / {len(neg_all)} benign')
        indices = []
        for domain in np.unique(dom):
            for cls, pool in (('benign', benign), ('attack', pos)):
                loc = np.flatnonzero(fit_mask & (dom == domain) & pool)
                if len(loc):
                    indices.extend(rng.choice(loc, size=min(len(loc), 60000), replace=False).tolist())
        indices = np.asarray(indices, np.int64)
        y = pos[indices].astype(np.uint8)
        weights = np.where(y == 1, 1. / max(y.sum(), 1), 1. / max((y == 0).sum(), 1))
        weights /= weights.mean()
        model = LGBMClassifier(n_estimators=160, learning_rate=.04,
            num_leaves=15, max_depth=5, min_child_samples=120,
            reg_alpha=1., reg_lambda=15., colsample_bytree=.85,
            random_state=20261217, n_jobs=4, verbosity=-1)
        model.fit(x.iloc[indices], y, sample_weight=weights)
        models[h] = model
        # Original V8 calibration: max(.5, benign 99th percentile in each source domain)
        cal_idx = np.flatnonzero(cal & subset & benign)
        if len(cal_idx) < 100:
            raise RuntimeError(f'Insufficient source benign calibration for {h}')
        probs = model.predict_proba(x.iloc[cal_idx], num_threads=1)[:, 1]
        cal_dom = dom[cal_idx]
        by_domain = {}
        for domain in sorted(set(cal_dom)):
            vals = probs[cal_dom == domain]
            if len(vals) >= 100:
                by_domain[domain] = {'n': int(len(vals)), 'q99': float(np.quantile(vals, .99, method='higher'))}
        if not by_domain:
            raise RuntimeError(f'No usable source calibration domain for {h}')
        threshold = float(max([.5] + [v['q99'] for v in by_domain.values()]))
        thresholds[h] = threshold
        idx = np.flatnonzero(diag & subset & (pos | benign))
        prob = model.predict_proba(x.iloc[idx], num_threads=1)[:, 1]
        alert = prob > threshold
        yy = pos[idx]
        report[h] = {
            'status': 'trained_iot23_only', 'training_rows': int(len(indices)),
            'training_attack_rows': int(y.sum()), 'training_benign_rows': int(len(indices)-y.sum()),
            'threshold': threshold, 'calibration': by_domain,
            'source_holdout': {'rows': int(len(idx)), 'positives': int(yy.sum()),
                'recall': float(alert[yy].mean()) if yy.any() else None,
                'fpr': float(alert[~yy].mean()) if (~yy).any() else None},
            'nontrivial_trees': int(sum(t['num_leaves'] > 1 for t in model.booster_.dump_model()['tree_info']))
        }
        if report[h]['nontrivial_trees'] < 10:
            raise RuntimeError(f'{h}: degenerate model; refuse to evaluate')
        print(h, report[h], flush=True)
    bundle = {
        'version': '8.0.0-multiscale-episodes',
        'model_heads': models, 'thresholds': thresholds,
        'features': list(FEATURES), 'source_only': True,
        'training_sources': ['IoT-23 Hakai+Muhstik'],
        'calibration_policy': 'Original V8 benign 99th percentile by available source domain; floor .5',
        'attack_labels_used_in_target_updates': False,
        'source_inputs': {'hakai_actual_file': EXPECTED['hakai'], 'muhstik_actual_file': EXPECTED['muhstik']},
        'ablation': 'remove all CIC training and calibration; credential head inactive; all V9 inference unchanged',
    }
    out = Path(a.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out, compress=3)
    audit = {
        'experiment': 'IoT-23-only original Hybrid Detector source ablation',
        'frozen_dual_source_reference_sha256': EXPECTED_ORIGINAL_MODEL,
        'trained_model_sha256': hashfile(out),
        'rows_iot23_source': int(len(x)),
        'training_source_sha256': EXPECTED,
        'legacy_training_argument_path_swap_reproduced': True,
        'source_label_counts': {h: int(flags[h].sum()) for h in HEADS},
        'models': report, 'features': list(FEATURES),
        'feature_engine': 'Unchanged original V8 HostBehavior, includes 1s/300s and flow morphology',
        'episode_engine': 'Unchanged original V8 EpisodeDecisions',
        'evidence_guard': 'Unchanged original V9 CausalS0Verifier',
        'original_training_logic': {'random_seed': 20261217, 'source_splits': 'IoT-23 chronological 60/20/20 each capture',
            'per_class_sample_cap': 60000, 'balance': 'equal specialist-positive and true-benign total weight',
            'threshold': 'max(.5, source-benign 99th percentile)',
            'lightgbm': {'n_estimators': 160, 'learning_rate': .04, 'max_depth': 5,
                         'num_leaves': 15, 'min_child_samples': 120, 'reg_alpha': 1.,
                         'reg_lambda': 15., 'colsample_bytree': .85}},
        'no_cic_loaded': True, 'target_training': False, 'target_calibration': False,
        'comparability_limitation': 'Credential head cannot be retrained without CIC positive labels, so it is explicitly inactive. Other specialist source composition and source-domain calibrations also change when CIC is removed.',
        'warnings': ['Experimental IoT-only ablation; do not replace the original frozen dual-source Hybrid Detector.',
                     'CTU-SME-11 and IoT-SFC were already inspected during Hybrid Detector development.',
                     'Original IoT source manifest uses reversed argument slots; matched here explicitly.'],
    }
    audit_path = out.parent/'IOT_ONLY_HYBRID_TRAINING_AUDIT.json'
    audit_path.write_text(json.dumps(audit, indent=2)+'\n')
    print('TRAINING COMPLETE', json.dumps({'model_sha256': audit['trained_model_sha256'],
                                       'heads': {k:v['status'] for k,v in report.items()}}, indent=2), flush=True)
    print('AUDIT', audit_path, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hakai', required=True)
    p.add_argument('--muhstik', required=True)
    p.add_argument('--original', required=True, help='Extracted original V9_ThreePath_Research_Prototype')
    p.add_argument('--output', required=True)
    run(p.parse_args())

if __name__ == '__main__':
    main()
