#!/usr/bin/env python3
"""Compare verified per-cell V9 confusion matrices with the frozen baseline.

Requires 48 V9 cell JSON results. Refuses cross-population comparisons.
This does not generate V9 predictions, does not adjust V9 or its threshold.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import Counter,defaultdict

KEYS=('TP','FN','FP','TN')

def score(c):
 d={k:int(c[k]) for k in KEYS}
 pos=d['TP']+d['FN'];neg=d['FP']+d['TN']
 d.update(recall=d['TP']/pos if pos else None,
          fpr=d['FP']/neg if neg else None,
          balanced_accuracy=(d['TP']/pos+1-d['FP']/neg)/2 if pos and neg else None)
 return d

def candidate_matrices(root):
 out=[]
 def recur(o,path):
  if isinstance(o,dict):
   if set(KEYS)<=o.keys():
    try:
     c={k:int(o[k]) for k in KEYS}
     if all(c[k]>=0 for k in KEYS):out.append(('/'.join(path),c))
    except (TypeError,ValueError):pass
   for k,v in o.items():recur(v,path+[str(k)])
  elif isinstance(o,list):
   for i,v in enumerate(o):recur(v,path+[str(i)])
 recur(root,[])
 return out

def get_v9_counts(path,expected):
 data=json.loads(path.read_text())
 cands=[(name,c) for name,c in candidate_matrices(data)
        if c['TP']+c['FN']==expected['TP']+expected['FN']
        and c['FP']+c['TN']==expected['FP']+expected['TN']]
 # Several methods can share a population. Prefer a specifically labeled V9 method.
 v9=[(name,c) for name,c in cands if 'v9' in name.lower() or 'three_path' in name.lower()]
 if v9:cands=v9
 distinct={tuple(c[k] for k in KEYS) for _,c in cands}
 if len(distinct)!=1:
  raise ValueError(f'{path}: no unique compatible V9 confusion matrix. '
                   f'Candidates: {[(n,c) for n,c in cands][:6]}')
 return score(dict(zip(KEYS,next(iter(distinct))))),[name for name,_ in cands]

def summed(group):
 c=Counter()
 for metrics in group:
  for k in KEYS:c[k]+=metrics[k]
 return score(c)

def run(args):
 base=json.loads(Path(args.baseline).read_text())
 results=Path(args.v9_results)
 v9_cells={}; paths={}; checks=[]
 for cell,basecell in sorted(base['by_cell'].items()):
  path=results/cell/'v9.json'
  if not path.is_file():raise FileNotFoundError(f'Missing V9 result: {path}')
  metrics,method_paths=get_v9_counts(path,basecell['metrics'])
  v9_cells[cell]=metrics;paths[cell]=method_paths
  checks.append({
    'cell':cell,
    'baseline':basecell['metrics'],
    'v9':metrics,
    'delta_recall_pp':round((metrics['recall']-basecell['metrics']['recall'])*100,5) if metrics['recall'] is not None and basecell['metrics']['recall'] is not None else None,
    'delta_fpr_pp':round((metrics['fpr']-basecell['metrics']['fpr'])*100,5) if metrics['fpr'] is not None and basecell['metrics']['fpr'] is not None else None,
    'delta_balanced_accuracy_pp':round((metrics['balanced_accuracy']-basecell['metrics']['balanced_accuracy'])*100,5) if metrics['balanced_accuracy'] is not None and basecell['metrics']['balanced_accuracy'] is not None else None
  })
 if len(v9_cells)!=48:raise ValueError('Expected exactly 48 completed V9 tests')
 profile_reports={}
 for profile in 'ABCD':
  b=summed([base['by_cell'][cell]['metrics'] for cell in v9_cells if cell.startswith(profile+'/')])
  v=summed([m for cell,m in v9_cells.items() if cell.startswith(profile+'/')])
  profile_reports[profile]={'baseline':b,'v9':v,'delta_recall_pp':(v['recall']-b['recall'])*100,
    'delta_fpr_pp':(v['fpr']-b['fpr'])*100,
    'delta_balanced_accuracy_pp':(v['balanced_accuracy']-b['balanced_accuracy'])*100,
    'strict_recall_and_fpr_improvement':v['recall']>b['recall'] and v['fpr']<b['fpr']}
 b=summed([data['metrics'] for data in base['by_cell'].values()]);v=summed(v9_cells.values())
 result={
 'dataset':'TQH-C2 1.2.5',
 'frozen_baseline_sha256':base['baseline_sha256'],
 'comparison_basis':'48 identical sets of labeled UID-matched flows; standalone detector state per cell',
 'overall':{'baseline':b,'v9':v,'delta_balanced_accuracy_pp':(v['balanced_accuracy']-b['balanced_accuracy'])*100},
 'by_profile':profile_reports,'by_cell':checks,
 'v9_confusion_matrix_paths':paths,
 'cautions':['Results are retrospective/offline, not a fresh external blind validation if the dataset was inspected before inference.',
     'Zeek log timestamps represent connection start; logs may be emitted when the flow ends.',
     'Label classes malicious_c2 + malicious_recon combined as positive. Per-family V9 recall needs V9 per-flow predictions or family-level counts.',
     'V9 and conventional IDS use different source training compositions. Attribution to architecture alone invalid.',
     'All 48 cells are related experiment configurations, not 48 independent network environments.']}
 output=Path(args.out);output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print('TQH-C2 overall:',json.dumps(result['overall'],indent=2))
 for profile,c in profile_reports.items():
  print(f'{profile}: baseline recall={c["baseline"]["recall"]:.4%}, FPR={c["baseline"]["fpr"]:.4%}; V9 recall={c["v9"]["recall"]:.4%}, FPR={c["v9"]["fpr"]:.4%}; ΔBA={c["delta_balanced_accuracy_pp"]:+.2f}pp')
 print('Saved',output)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--baseline',required=True,help='TQHC2_BASELINE_RESULTS.json')
 p.add_argument('--v9-results',required=True,help='Root with 48 A/A_i30_j0/v9.json etc')
 p.add_argument('--out',required=True,help='Comparison JSON output')
 run(p.parse_args())
