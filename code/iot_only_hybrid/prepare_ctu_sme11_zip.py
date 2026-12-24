#!/usr/bin/env python3
"""Losslessly repackage the original CTU-SME-11 seven-day .tar.bz2 for V9's unmodified ZIP reader."""
from __future__ import annotations
import argparse, hashlib, io, json, re, tarfile, zipfile
from pathlib import Path

EXPECTED = {f'2023-02-{d:02d}' for d in range(20, 27)}
PATTERN = re.compile(r'(?:^|/)(2023-02-2[0-6])/zeek/conn\.log\.labeled$')

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def run(args):
    src = Path(args.input)
    dest = Path(args.output)
    if not src.is_file(): raise FileNotFoundError(src)
    if zipfile.is_zipfile(src):
        raise RuntimeError('Input already ZIP; pass it directly to the evaluator without repackaging')
    if not tarfile.is_tarfile(src):
        raise ValueError('Input must be original tar.bz2 archive')
    dest.parent.mkdir(parents=True, exist_ok=True)
    found = {}
    digests = {}
    counts = {}
    with tarfile.open(src, mode='r:*') as tar:
        for member in tar.getmembers():
            m = PATTERN.search(member.name)
            if not m or not member.isfile():continue
            day=m.group(1)
            if day in found:raise ValueError(f'Duplicate CTU daily log {day}')
            found[day]=member
        if set(found)!=EXPECTED:
            raise ValueError(f'Missing/unexpected CTU-SME-11 native Zeek logs: {sorted(found)}')
        with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for day,member in sorted(found.items()):
                stream=tar.extractfile(member)
                if stream is None:raise RuntimeError('Cannot read '+member.name)
                data=stream.read()
                if not data.startswith(b'#') or b'#fields\t' not in data[:4096]:
                    raise ValueError(f'Missing Zeek #fields in {member.name}')
                sha=hashlib.sha256(data).hexdigest()
                digests[day]=sha
                counts[day]=sum(1 for line in data.splitlines() if line and not line.startswith(b'#'))
                z.writestr(member.name, data)
                print(f'CTU {day}: {counts[day]:,} records',flush=True)
    audit={'source_archive_sha256':sha256(src), 'converted_zip_sha256':sha256(dest),
           'conversion':'byte-identical original daily Zeek logs; ZIP instead of tar for original V9 loader',
           'day_uncompressed_sha256':digests,'daily_row_counts':counts}
    if not args.smoke_test and sum(counts.values())!=184540:
        raise ValueError(f'Expected 184,540 Zeek rows; got {sum(counts.values())}')
    (dest.parent/'CTU_SME11_ZIP_CONVERSION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('CTU native Zeek archive converted for original V9 ZIP reader',dest,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--smoke-test',action='store_true',help='Synthetic testing only; not for real results');run(p.parse_args())
