"""Validated IoT-23 Hakai/Muhstik labeled Zeek loader.

Adapted from the earlier TQH Model B kit, tested against exact known source
counts. No target data or target-label mappings are present.
"""
from __future__ import annotations
import gzip,hashlib,json
from pathlib import Path
FIELDS='ts uid id.orig_h id.orig_p id.resp_h id.resp_p proto service duration orig_bytes resp_bytes conn_state local_orig local_resp missed_bytes history orig_pkts orig_ip_bytes resp_pkts resp_ip_bytes tunnel_parents'.split()

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def opensource(p):
    p=Path(p)
    if p.suffix.lower()=='.gz':return gzip.open(p,'rt',encoding='utf-8',errors='replace')
    return p.open('rt',encoding='utf-8',errors='replace')

def normal_proto(s):
    x=str(s).strip().lower()
    return {'6':'tcp','17':'udp','1':'icmp','tcp':'tcp','udp':'udp','icmp':'icmp'}.get(x,x)

def key_name(s):return re.sub('[^a-z0-9]','',str(s).lower())

def safe_int(v):
    try:return int(float(str(v).strip()))
    except (ValueError,TypeError):return None

def load_zeek(f):
    """Read native Zeek or IoT-23 labeled logs without guessing ground truth.

    IoT-23's original .labeled export has a documented mixed delimiter:
    the last TAB column contains three SPACE-separated fields:
    tunnel_parents, label, detailed-label. The #fields header may merge
    them as well. Only split on whitespace when it matches the declared
    schema exactly; refuse unexpected non-comment records.
    """
    import pandas as pd
    names = None
    rows = []
    for lineno, raw in enumerate(f, 1):
        s = raw.rstrip('\r\n')
        if not s:
            continue
        if s.startswith('#fields') and (len(s) == 7 or s[7] in ('\t', ' ')):
            # Flatten headers that store "tunnel_parents label detailed-label"
            # in a *single* tab token.  Handles both all-tab and mixed formats.
            names = s[7:].split()
            if not names or names[0] != 'ts' or 'uid' not in names:
                raise ValueError(f'Invalid Zeek #fields header at line {lineno}: {s!r}')
            continue
        if s.startswith('#'):
            continue
        if s.lstrip().startswith('{'):
            rec = json.loads(s)
            if not isinstance(rec, dict):
                raise ValueError(f'Unexpected JSON record at line {lineno}')
            rows.append(rec)
            continue
        if names is None:
            raise ValueError(f'Zeek data requires #fields header (line {lineno})')

        vals = s.split('\t')
        if len(vals) != len(names):
            # IoT-23 hybrid TSV/space format. Full whitespace splitting is
            # safe here because individual native Zeek fields have no spaces.
            expanded = s.split()
            if len(expanded) == len(names):
                vals = expanded
            elif len(expanded) == len(names) + 2 and 'label' not in names:
                vals = expanded
                current = names + ['label', 'detailed-label']
                rows.append(dict(zip(current, vals)))
                continue
            else:
                raise ValueError(f'Invalid Zeek data row at line {lineno}: '
                                 f'{len(vals)} tab fields; '
                                 f'{len(expanded)} whitespace fields; '
                                 f'header has {len(names)} fields')
        rows.append(dict(zip(names, vals)))

    if not rows:
        raise ValueError('No Zeek connection records found')
    frame = pd.DataFrame.from_records(rows)
    for col in FIELDS:
        if col not in frame.columns:
            frame[col] = '-'
    frame['ts'] = pd.to_numeric(frame['ts'], errors='coerce')
    if frame['ts'].isna().any():
        raise ValueError(f'Bad Zeek timestamps: {int(frame["ts"].isna().sum())} rows')
    return frame

def load_iot(p,source):
    import pandas as pd
    with opensource(p) as f:df=load_zeek(f)
    lab_col=next((c for c in ['label','Label','binary_label','status'] if c in df.columns),None)
    if lab_col is None:raise ValueError(f'{source}: cannot find explicit binary ground-truth label column; parsed columns={list(df.columns)}')
    lab=df[lab_col].astype(str).str.strip().str.lower()
    positive=lab.isin(['malicious','attack','1'])
    negative=lab.isin(['benign','normal','0'])
    known=positive|negative
    if known.sum()<100:raise ValueError(f'{source}: too few labeled rows')
    if (positive&negative).any():raise ValueError('Overlapping IoT classes')
    df=df.loc[known].copy()
    df['target']=positive.loc[known].astype(int).values
    df=df.sort_values('ts',kind='stable').reset_index(drop=True)
    expected_counts = {'IoT23_Hakai': (10403, 8222, 2181),
                       'IoT23_Muhstik': (156103, 151567, 4536)}
    if source in expected_counts:
        actual_counts = (len(df), int(df.target.sum()), int(len(df)-df.target.sum()))
        if actual_counts != expected_counts[source]:
            raise ValueError(f'{source}: unexpected labeled population {actual_counts}, '
                             f'expected {expected_counts[source]} (rows, attacks, benign). '
                             'Refusing to train with inconsistent labels.')
    print(f'{source}: {len(df):,} source rows, attacks={sum(df.target):,}, benign={len(df)-sum(df.target):,}',flush=True)
    return df


