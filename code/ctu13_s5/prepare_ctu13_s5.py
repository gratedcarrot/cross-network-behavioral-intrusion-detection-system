#!/usr/bin/env python3
"""Strict join of CTU-13 S5 original Bro conn.log with expert binetflow labels.

Do not relabel Background or unmatched traffic as benign. Preserve every
Zeek event so the V9 detector retains the same temporal history. Labels
are used for scoring only and never intended as detector input features.
"""
import argparse, collections, csv, datetime as dt, hashlib, json
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo('Europe/Prague')
FIELDS = ('ts','uid','id.orig_h','id.orig_p','id.resp_h','id.resp_p','proto')
PROTOS = ('tcp','udp','icmp')

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def base_class(raw):
    name=raw.removeprefix('flow=')
    bits=name.split('-')
    if 'Botnet' in bits: return 'Malicious'
    if 'Normal' in bits: return 'Benign'
    return 'Unknown'

def bkey(row):
    start=row['StartTime'].strip()
    if '.' not in start:
        start+='.'+'000000'
    else:
        base,frac=start.split('.',1)
        start=base+'.'+(frac+'000000')[:6]
    return (start, row['SrcAddr'].strip(),row['Sport'].strip(),row['DstAddr'].strip(),row['Dport'].strip(),row['Proto'].strip().lower())

def zkey(row):
    epoch,_,frac=row['ts'].partition('.')
    local=dt.datetime.fromtimestamp(int(epoch),tz=dt.timezone.utc).astimezone(TZ)
    start=local.strftime('%Y/%m/%d %H:%M:%S')+'.'+(frac+'000000')[:6]
    return (start,row['id.orig_h'],row['id.orig_p'],row['id.resp_h'],row['id.resp_p'],row['proto'].lower())

def prepare(args):
    z=Path(args.zeek).expanduser().resolve(); b=Path(args.binetflow).expanduser().resolve()
    o=Path(args.output).expanduser().resolve(); a=Path(args.audit).expanduser().resolve()
    for p in (z,b):
        if not p.is_file():raise FileNotFoundError(p)
    label_dict={}; class_counts_all=collections.Counter(); duplicate_keys=[]
    with b.open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        required={'StartTime','SrcAddr','Sport','DstAddr','Dport','Proto','Label'}
        if not required.issubset(reader.fieldnames):raise ValueError('Missing binetflow fields '+str(required-set(reader.fieldnames)))
        for line_num,row in enumerate(reader,2):
            key=bkey(row); label=row['Label'].strip(); class_counts_all[base_class(label)]+=1
            if key in label_dict:duplicate_keys.append((line_num,key))
            else:label_dict[key]=label
    if duplicate_keys:raise ValueError('Ambiguous duplicate binetflow tuple/time keys; first '+repr(duplicate_keys[0]))
    fields=None; counts=collections.Counter(); proto_counts=collections.defaultdict(collections.Counter)
    matched_labels=collections.Counter(); matched_bkeys=set(); uids=set(); fields_seen=False
    o.parent.mkdir(parents=True,exist_ok=True);a.parent.mkdir(parents=True,exist_ok=True)
    with z.open('r',encoding='utf-8',errors='replace',newline='') as src, o.open('w',encoding='utf-8',newline='') as dst:
        for line_no,line in enumerate(src,1):
            if line.startswith('#fields\t'):
                fields=line.rstrip('\r\n').split('\t')[1:]
                if not set(FIELDS).issubset(fields):raise ValueError('Missing expected Zeek fields: '+repr(set(FIELDS)-set(fields)))
                if 'label' in fields or 'detailedlabel' in fields:raise ValueError('Input already labeled, refusing overwrite')
                dst.write(line.rstrip('\r\n')+'\tlabel\tdetailedlabel\n')
                fields_seen=True
            elif line.startswith('#types\t'):
                dst.write(line.rstrip('\r\n')+'\tstring\tstring\n')
            elif line.startswith('#') or not line.strip():dst.write(line)
            else:
                if fields is None:raise ValueError('Data before Zeek fields header')
                values=line.rstrip('\r\n').split('\t')
                if len(values)!=len(fields):raise ValueError(f'Zeek column count issue at line {line_no}')
                row=dict(zip(fields,values))
                uid=row['uid']
                if uid in uids:raise ValueError('Duplicate UID '+uid)
                uids.add(uid)
                key=zkey(row)
                label=label_dict.get(key)
                if label is None:
                    cls='Unknown';detail='unmatched'
                    counts['unmatched_zeek']+=1
                else:
                    if key in matched_bkeys:raise ValueError('Multiple Zeek rows matching binetflow key')
                    matched_bkeys.add(key);cls=base_class(label);detail=label.replace('\t',' ').replace('\n',' ')
                    matched_labels[cls]+=1
                counts[cls]+=1;proto_counts[row['proto']][cls]+=1
                dst.write('\t'.join(values)+'\t'+cls+'\t'+detail+'\n')
    if not fields_seen:raise ValueError('Missing Zeek #fields')
    missing_bkeys=set(label_dict)-matched_bkeys
    unmatched_classes=collections.Counter(base_class(label_dict[k]) for k in missing_bkeys)
    if counts['Malicious']==0 or counts['Benign']==0:raise ValueError('No matched scored classes')
    audit={
        'dataset':'CTU-13 Scenario 5 / CTU-Malware-Capture-Botnet-46',
        'source':{'zeek':str(z),'zeek_sha256':hash_file(z),'binetflow':str(b),'binetflow_sha256':hash_file(b)},
        'time_alignment':'Zeek ts Unix UTC; binetflow StartTime Europe/Prague (2011 August UTC+02:00), exact six-component key',
        'matching_policy':'exact source and destination IP and port, protocol, timestamp to microsecond; no approximate joins',
        'output':{'labeled_zeek':str(o),'sha256':hash_file(o)},
        'original_zeek_rows':sum(counts[c] for c in ('Malicious','Benign','Unknown')),
        'original_binetflow_rows':sum(class_counts_all.values()),
        'unique_matching_binetflow_keys':len(matched_bkeys),
        'match_fraction_binetflow':len(matched_bkeys)/len(label_dict),
        'class_counts_zeek':{c:counts[c] for c in ('Malicious','Benign','Unknown')},
        'matched_by_protocol':{p:dict(v) for p,v in sorted(proto_counts.items())},
        'all_binetflow_classes':dict(class_counts_all),
        'unmatched_binetflow_classes':dict(unmatched_classes),
        'unmatched_zeek_records':counts['unmatched_zeek'],
        'cautions':[
            'Background is not a verified negative class; background and unmatched records excluded from metrics.',
            'The dataset includes some SSL/custom-encryption-labeled botnet flows and is not purely plaintext.',
            'Unmatched labeled flows cannot be scored; exact-match subset may not represent the complete attack population.',
            'Unknown rows are retained in detector input as contextual evidence without scored labels.',
            'Source data and label files have different flows and formats.'
        ]
    }
    a.write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:audit[k] for k in ('original_zeek_rows','original_binetflow_rows','unique_matching_binetflow_keys','class_counts_zeek','unmatched_binetflow_classes','match_fraction_binetflow')},indent=2))
    print('Saved',o,'and',a)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--zeek',required=True);p.add_argument('--binetflow',required=True);p.add_argument('--output',required=True);p.add_argument('--audit',required=True)
    prepare(p.parse_args())
