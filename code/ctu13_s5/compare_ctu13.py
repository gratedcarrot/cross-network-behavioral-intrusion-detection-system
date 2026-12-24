#!/usr/bin/env python3
"""Compare frozen IoT-23 baseline with frozen V9 on identical CTU13 S5 records."""
import argparse,json,hashlib
from pathlib import Path

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def ba(m):return (m['recall']+1-m['fpr'])/2

def compare(args):
 audit=json.loads(Path(args.audit).read_text())
 base=json.loads(Path(args.baseline).read_text())
 v9=json.loads(Path(args.v9).read_text())
 d=v9.get('result',v9)
 if base['input_sha256']!=audit['output']['sha256']:raise RuntimeError('Baseline input SHA mismatch')
 if base['model_sha256']!='4e0d2366688e2c0b24dd7f47351fc062a5adfaacaa0479b33d2f9a457ee38d4b':raise RuntimeError('Baseline model differs')
 if v9['model_sha256']!='735cf3406bcdff1b74d1d34eb441d4801ceaf74dc4f8937b07e883bb3a675':raise RuntimeError('V9 model differs')
 if 'audit' in v9 and v9['audit'].get('unique_uids')!=audit['original_zeek_rows']:raise RuntimeError('V9 UID count differs')
 if v9.get('audit',{}).get('unique_benign')!=audit['class_counts_zeek']['Benign'] or v9.get('audit',{}).get('unique_malicious')!=audit['class_counts_zeek']['Malicious']:
  raise RuntimeError('V9 class denominator does not match baseline audit')
 m1=base['overall'];m2=d['methods']['v9_three_path_episodes']
 for k in ('TP','FN','FP','TN'):
  if k not in m2:raise RuntimeError('Missing V9 key '+k)
 if (m1['TP']+m1['FN'],m1['FP']+m1['TN']) != (m2['TP']+m2['FN'],m2['FP']+m2['TN']):raise RuntimeError('Model populations differ')
 def vec(m):return {k:m[k] for k in ('TP','FN','FP','TN','recall','fpr','precision')}
 delta={'recall_pp':100*(m2['recall']-m1['recall']),
        'fpr_pp':100*(m2['fpr']-m1['fpr']),
        'balanced_accuracy_pp':100*(ba(m2)-ba(m1)),
        'strict_both_improved': bool(m2['recall']>m1['recall'] and m2['fpr']<m1['fpr'])}
 out={'dataset':audit['dataset'],'source_audit':str(args.audit),'source_match':{'matched_malicious':audit['class_counts_zeek']['Malicious'],'matched_benign':audit['class_counts_zeek']['Benign'],'excluded_unknown':audit['class_counts_zeek']['Unknown']},
      'baseline_model_sha256':base['model_sha256'],'v9_model_sha256':v9['model_sha256'],
      'overall':{'baseline':vec(m1),'v9':vec(m2),'baseline_balanced_accuracy':ba(m1),'v9_balanced_accuracy':ba(m2),'delta':delta},
      'by_protocol':{},'by_attack_family':{},
      'limitations':['Background and unmatched flows are unlabeled, not verified benign; excluded from denominators.',
                     'Exact-match subset excludes some benign and attack-labeled binetflows.',
                     'This scenario includes some SSL and custom-encryption-labeled attacks.',
                     'Both comparisons are retrospective; the CTU institution has appeared in other experimental captures.']}
 for proto,a in base['by_protocol'].items():
  b=d.get('by_protocol',{}).get(proto,{}).get('v9_three_path_episodes')
  if b:
   if a['TP']+a['FN']!=b['TP']+b['FN'] or a['FP']+a['TN']!=b['FP']+b['TN']:raise RuntimeError('Protocol population mismatch '+proto)
   out['by_protocol'][proto]={'baseline':a,'v9':b}
 # V9 saves labeled-only family confusion in by_attack_family when available.
 families=d.get('by_attack_family',{})
 for fam,a in base['by_attack_family'].items():
  row=families.get(fam)
  b=row.get('v9_three_path_episodes') if isinstance(row,dict) else None
  if b:
   if a['TP']+a['FN']!=b['TP']+b['FN']:raise RuntimeError('Attack-family population mismatch '+fam)
   out['by_attack_family'][fam]={'baseline':a,'v9':b}
 if out['by_attack_family']:
  flags=('ssl','tls','encrypted-data','custom-encryption')
  subs={x:{'baseline':{'TP':0,'FN':0},'v9':{'TP':0,'FN':0}} for x in ('explicit_encryption_tag','no_explicit_encryption_tag')}
  for fam,metrics in out['by_attack_family'].items():
   name=fam.lower();key='explicit_encryption_tag' if 'not-encrypted' not in name and any(w in name for w in flags) else 'no_explicit_encryption_tag'
   for det in ('baseline','v9'):
    for key2 in ('TP','FN'):subs[key][det][key2]+=metrics[det][key2]
  for row in subs.values():
   for m in row.values():m['recall']=m['TP']/(m['TP']+m['FN']) if m['TP']+m['FN'] else None
  out['attack_subgroups']=subs
 path=Path(args.out).expanduser();path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out['overall'],indent=2))
 print('Attack-family matches',len(out['by_attack_family']))
 print('Saved',path)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--audit',required=True);p.add_argument('--baseline',required=True);p.add_argument('--v9',required=True);p.add_argument('--out',required=True);compare(p.parse_args())
