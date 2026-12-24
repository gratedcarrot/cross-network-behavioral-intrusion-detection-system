#!/usr/bin/env python3
"""Isolated TQH-C2 evidence-guard ablation for the frozen V9 research pipeline.

Runs original CTU-GPC runner with the *one* final suppression expression
replaced in a dynamically loaded, in-memory copy of v9/evidence_guard.py.
The on-disk source and trained model are NEVER modified. In this variant,
'v9_three_path_episodes' is the pre-guard V8 episode alert; the key name
comes from finish_v9(), which we intentionally leave unchanged.

Requires the already prepared 48 TQH-C2 labeled Zeek cells and the 48 saved
unmodified V9-final results. This is a research ablation, not a runtime guard
for a production IDS. Run only with code and model files you trust.
"""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import types

METHOD = 'v9_three_path_episodes'
DIRECT = 'v8_direct'
CM_KEYS = ('TP', 'FN', 'FP', 'TN')
# Evidence guard location verified in the user's locally inspected source.
OLD = "propagated=original['episode'] & keep"
NEW = "propagated=original['episode']"
OLD_COUNT = "self.suppressed_alerts+=int((original['episode']&~keep).sum())"
NEW_COUNT = 'self.suppressed_alerts+=0  # guard bypass: no alerts suppressed'
KNOWN_V9_OVERALL = {'TP': 310, 'FN': 27700, 'FP': 16, 'TN': 124739}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def patch_source(root):
    original = root / 'v9' / 'evidence_guard.py'
    raw = original.read_text(encoding='utf-8')
    if raw.count(OLD) != 1 or raw.count(OLD_COUNT) != 1:
        raise RuntimeError('Original evidence_guard.py differs from inspected version; refusing unverified patch. '
                           f'Found suppression expression {raw.count(OLD)} times and counter {raw.count(OLD_COUNT)} times.')
    patched = raw.replace(OLD, NEW, 1).replace(OLD_COUNT, NEW_COUNT, 1)
    if len(patched) < 2000 or patched.count('return {\'direct\':original[\'direct\'], \'episode\':propagated}') != 1:
        raise RuntimeError('Unexpected guarded-episode implementation: aborting instead of guessing.')
    sha = hashlib.sha256(raw.encode('utf-8')).hexdigest()
    return original, patched, sha


def one_cell(root, zeek_path, output_path, tmp_dir):
    original, source, sha = patch_source(root)
    if not (root / 'scripts' / 'run_ctu_gpc_v9.py').exists():
        raise FileNotFoundError('Missing original frozen runner')
    if not zeek_path.exists():
        raise FileNotFoundError(zeek_path)
    if output_path.exists():
        output_path.unlink()  # never accidentally reuse a stale result
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Import the real package, then override only this module IN MEMORY before
    # the unchanged runner imports make_v9_evaluator / finish_v9.
    sys.path.insert(0, str(root))
    importlib.import_module('v9')
    m = types.ModuleType('v9.evidence_guard')
    m.__package__ = 'v9'
    m.__file__ = str(original)
    exec(compile(source, str(original) + ' [guard bypass for ablation]', 'exec'), m.__dict__)
    sys.modules['v9.evidence_guard'] = m
    setattr(sys.modules['v9'], 'evidence_guard', m)

    runner = root / 'scripts' / 'run_ctu_gpc_v9.py'
    sys.argv = [str(runner), '--input', str(zeek_path), '--tmp-dir', str(tmp_dir),
                '--read-batch-size', '5000', '--score-batch-size', '2000',
                '--output', str(output_path)]
    runpy.run_path(str(runner), run_name='__main__')

    result = load_json(output_path)
    if METHOD not in result.get('result', {}).get('methods', {}):
        raise RuntimeError('Unmodified runner did not emit expected method after guard bypass.')
    result['ablation_note'] = ('V8 episode decisions BEFORE the V9 S0 evidence guard. '
                              'The saved method name is v9_three_path_episodes only because '
                              'the unchanged finish_v9() retains that key.')
    result['evidence_guard_applied'] = False
    result['original_evidence_guard_sha256'] = sha
    result['frozen_model_modified'] = False
    output_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'PRE-GUARD complete: {zeek_path.parent.name}', flush=True)


def counts(j, key, cell):
    methods = j.get('result', {}).get('methods', {})
    if key not in methods:
        raise ValueError(f'{cell}: method {key} absent; keys {list(methods)}')
    d = methods[key]
    c = {k: int(d[k]) for k in CM_KEYS}
    if min(c.values()) < 0:
        raise ValueError(f'{cell}: negative confusion count')
    return c


def summary(c):
    p, n = c['TP'] + c['FN'], c['FP'] + c['TN']
    if not p or not n:
        raise ValueError('Missing positive or negative class in aggregation')
    r, f = c['TP'] / p, c['FP'] / n
    return {**c, 'malicious': p, 'benign': n, 'recall': r, 'fpr': f,
            'balanced_accuracy': (r + 1 - f) / 2}


def aggregate(cs):
    s = Counter()
    for c in cs:
        s.update(c)
    return summary(s)


def compare(pre_dir, v9_dir, report):
    by_cell = {}
    for profile in 'ABCD':
        for cell in sorted((v9_dir / profile).iterdir()):
            if not cell.is_dir():
                continue
            name = cell.name
            orig_path = cell / 'v9.json'
            if not orig_path.is_file():
                continue
            preg_path = pre_dir / profile / name / 'v8_preguard.json'
            if not preg_path.is_file():
                raise RuntimeError(f'Missing pre-guard report: {preg_path}')
            orig, preg = load_json(orig_path), load_json(preg_path)
            if preg.get('evidence_guard_applied') is not False:
                raise RuntimeError(f'{profile}/{name}: pre-guard provenance marker missing')
            base = counts(preg, METHOD, name)
            post = counts(orig, METHOD, name)
            if (base['TP']+base['FN'],base['FP']+base['TN']) != (post['TP']+post['FN'],post['FP']+post['TN']):
                raise RuntimeError(f'{profile}/{name}: inconsistent attack/benign population')
            # The guard only suppresses. It cannot create an alert.
            if base['TP'] < post['TP'] or base['FP'] < post['FP']:
                raise RuntimeError(f'{profile}/{name}: impossible new V9 alert; check ablation')
            # Original direct predictions must be identical when model, data,
            # preprocessor and direct score pipeline are unchanged.
            if counts(orig, DIRECT, name) != counts(preg, DIRECT, name):
                raise RuntimeError(f'{profile}/{name}: V8 direct results changed; abort')
            h1 = orig.get('audit', {}).get('sha256')
            h2 = preg.get('audit', {}).get('sha256')
            if h1 and h2 and h1 != h2:
                raise RuntimeError(f'{profile}/{name}: input hashes differ')
            by_cell[f'{profile}/{name}'] = {
                'v8_episodes_pre_guard': summary(base),
                'v9_episodes_post_guard': summary(post),
                'attacks_suppressed_by_guard': base['TP']-post['TP'],
                'false_alarms_suppressed_by_guard': base['FP']-post['FP']
            }
    if len(by_cell) != 48:
        raise RuntimeError(f'Expected 48 comparisons, got {len(by_cell)}')
    by_profile = {}
    for p in 'ABCD':
        cells = [v for k,v in by_cell.items() if k.startswith(p+'/')]
        before = aggregate([v['v8_episodes_pre_guard'] for v in cells])
        after = aggregate([v['v9_episodes_post_guard'] for v in cells])
        by_profile[p] = {'v8_episodes_pre_guard': before,
                         'v9_episodes_post_guard': after,
                         'delta_balanced_accuracy_pp': 100*(after['balanced_accuracy']-before['balanced_accuracy']),
                         'attack_alerts_removed': before['TP']-after['TP'],
                         'false_alarms_removed': before['FP']-after['FP']}
    before = aggregate([v['v8_episodes_pre_guard'] for v in by_cell.values()])
    after = aggregate([v['v9_episodes_post_guard'] for v in by_cell.values()])
    if {k:after[k] for k in CM_KEYS} != KNOWN_V9_OVERALL:
        raise RuntimeError(f'V9 aggregate mismatch vs prior verified TQH-C2 totals: {after}')
    overall = {'v8_episodes_pre_guard': before, 'v9_episodes_post_guard': after,
               'delta_balanced_accuracy_pp': 100*(after['balanced_accuracy']-before['balanced_accuracy']),
               'attack_alerts_removed': before['TP']-after['TP'],
               'false_alarms_removed': before['FP']-after['FP']}
    output = {'dataset':'TQH-C2 1.2.5',
              'comparison':'Frozen V8 episodes immediately before the evidence guard vs V9 after guard',
              'note':'One-line in-memory suppression bypass. Identical specialists, episodes, input order and thresholds. Model was not refit.',
              'overall':overall, 'by_profile':by_profile, 'by_cell':by_cell}
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    for label, obj in [('OVERALL', overall), *by_profile.items()]:
        a, b = obj['v8_episodes_pre_guard'], obj['v9_episodes_post_guard']
        print(f'{label}: pre-guard recall={a["recall"]:.3%} FPR={a["fpr"]:.3%} BA={a["balanced_accuracy"]:.3%}'
              f' | post-guard recall={b["recall"]:.3%} FPR={b["fpr"]:.3%} BA={b["balanced_accuracy"]:.3%}'
              f' | attacks suppressed={obj.get("attack_alerts_removed", 0)}'
              f' | benign alerts suppressed={obj.get("false_alarms_removed", 0)}'
              f' | ΔBA={obj["delta_balanced_accuracy_pp"]:+.5f} pp')
    print('Saved:',report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,help='Root of V9_ThreePath_Research_Prototype')
    p.add_argument('--prepared',type=Path,help='Root containing prepared/A..D/<cell>/conn.log.labeled')
    p.add_argument('--v9-results',type=Path,help='Existing complete frozen-V9 results root')
    p.add_argument('--out-dir',type=Path,help='Root for preguard outputs')
    p.add_argument('--report',type=Path,help='Final comparison JSON')
    p.add_argument('--check-only',action='store_true',help='Check inputs and patch without executing models')
    p.add_argument('--compare-only',action='store_true',help='Compare existing full ablation outputs')
    # private subprocess mode; users should not call it directly
    p.add_argument('--_single',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--_input',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--_output',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--_tmp',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args._single:
        one_cell(args.root.resolve(),args._input.resolve(),args._output.resolve(),args._tmp.resolve());return
    required=('root','prepared','v9_results','out_dir','report')
    for name in required:
        if getattr(args,name) is None:
            p.error(f'--{name.replace("_", "-")} required')
    root=args.root.resolve()
    runner=root/'scripts'/'run_ctu_gpc_v9.py'
    if not runner.is_file():
        raise FileNotFoundError(runner)
    evidence, patched, original_sha=patch_source(root)
    # Select exactly the four known profiles.
    paths = [path for profile in 'ABCD' for path in sorted((args.prepared/profile).glob('*/conn.log.labeled'))]
    if len(paths)!=48:
        raise RuntimeError(f'Expected 48 input cell logs, got {len(paths)}')
    for profile in 'ABCD':
        if len([x for x in paths if x.parent.parent.name==profile])!=12:
            raise RuntimeError(f'Missing TQH-C2 cells under profile {profile}')
        vpaths=list((args.v9_results/profile).glob('*/v9.json'))
        if len(vpaths)!=12:
            raise RuntimeError(f'Expected 12 existing V9 results for {profile}, got {len(vpaths)}')
    print(f'Frozen runner: {runner}')
    print(f'Original guard file SHA256: {original_sha}')
    print(f'Input cells verified: {len(paths)}. Already-scored V9: 48.',flush=True)
    if args.check_only:
        print('CHECK PASSED. No model inference performed; model/source files unchanged.');return
    if not args.compare_only:
        for idx, path in enumerate(paths,1):
            profile=path.parent.parent.name
            cell=path.parent.name
            out=args.out_dir/profile/cell/'v8_preguard.json'
            print(f'[{idx}/48] V8 episodes BEFORE guard: {profile}/{cell}',flush=True)
            command=[sys.executable,str(Path(__file__).resolve()),
                     '--_single','--root',str(root), '--_input',str(path),
                     '--_output',str(out), '--_tmp',str(args.out_dir/'_tmp')]
            subprocess.run(command,check=True)
    compare(args.out_dir,args.v9_results,args.report)

if __name__=='__main__':
    main()
