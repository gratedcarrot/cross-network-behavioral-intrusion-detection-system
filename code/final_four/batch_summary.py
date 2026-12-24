#!/usr/bin/env python3
"""Consolidate four verified comparisons without replacing their original result files."""
import argparse,json
from pathlib import Path
NAMES=('ctu-idseval6','ton-iot','mirai34','hideandseek')
MODS=('iot_only_hybrid','original_dual_source_hybrid','combined_source_stateless_lightgbm')
p=argparse.ArgumentParser();p.add_argument('--input-dir',required=True);p.add_argument('--output',required=True)
a=p.parse_args();folder=Path(a.input_dir);out={}
for ds in NAMES:
    file=folder/f'REMAINING_{ds.upper().replace("-","_")}.json'
    if not file.is_file():raise FileNotFoundError(f'Missing result: {file}')
    d=json.loads(file.read_text())
    if d.get('dataset')!=ds or not d.get('dual_source_original_results_reproduced'):
        raise RuntimeError(f'Unverified original dual-source comparison {file}')
    out[ds]={'rows':d['counts'],'models':d['models'],
             'delta_iot_minus_dual_recall_pp':100*(d['models']['iot_only_hybrid']['recall']-d['models']['original_dual_source_hybrid']['recall']),
             'delta_iot_minus_dual_fpr_pp':100*(d['models']['iot_only_hybrid']['fpr']-d['models']['original_dual_source_hybrid']['fpr']),
             'source_file':str(file)}
result={'purpose':'final four source-ablation/conventional comparison','cases':out,
        'cautions':['All four are retrospective evaluations; Mirai and Hide-and-Seek are within IoT23 family.',
                    'FPR alone can hide TCP-specific false positives; inspect detailed per-capture results.',
                    'No single-factor evidence for CIR training benefits: IoT-only credential head inactive; source weighting changes.',
                    'Do not interpret a 0.5 balanced accuracy from predicting every flow benign as successful attack detection.']}
path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
print('FINAL SUMMARY',path)
for ds,d in out.items():
    print('\n',ds)
    for m in MODS:
        x=d['models'][m]
        print('  %-34s recall=%7.3f%%  FPR=%7.3f%%  BA=%7.3f%%'%(m,x['recall']*100,x['fpr']*100,x['balanced_accuracy']*100))
