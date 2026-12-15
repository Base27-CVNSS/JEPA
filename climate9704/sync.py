"""Validate the frozen release and its derived files. Standard library, Python 3.10+."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'Climate9704-v1.0'
ARCHIVE = ROOT / 'docs' / (VERSION + '.zip')
ZIP_SHA = 'b8df67bd89b0946a1af220dae24b02fcedd07ebf015d3777baada3c39be7bd67'
DEMO_SHA = 'a4a891a23dfdd9f02bfd295c646c7be1db74873444c3f91aaccf9757ce070ccf'
DATA = ROOT / 'data/climate9704'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_release():
    raw = ARCHIVE.read_bytes()
    require(sha256(raw).hexdigest() == ZIP_SHA, 'Unexpected archive SHA-256')
    with ZipFile(io.BytesIO(raw)) as z:
        files = {n.removeprefix(VERSION+'/'): z.read(n) for n in z.namelist()}
        require(len(files) == len(z.namelist()), 'Duplicate archive paths')
    manifest = dict()
    for line in files['SHA256SUMS'].decode().splitlines():
        digest, name = line.split('  ', 1)
        require(name not in manifest, 'Duplicate checksum')
        manifest[name] = digest
    require(set(files) == set(manifest) | {'SHA256SUMS'}, 'Incomplete manifest')
    for name, digest in manifest.items():
        require(sha256(files[name]).hexdigest() == digest, name)
    return files


def rows(blob):
    return csv.DictReader(io.StringIO(blob.decode('utf-8')))


def check_data(files):
    sites = {s['patch_id']: s for s in rows(files['sites.csv'])}
    require(len(sites) == 9704, 'Invalid site count')
    counts = Counter(s['split'] for s in sites.values())
    require(counts == {'train':5822, 'val':1941, 'test':1941}, 'Wrong splits')
    blocks = defaultdict(set)
    months = defaultdict(set)
    for s in sites.values():
        blocks[s['block']].add(s['split'])
    require(len(blocks) == 256 and all(len(v)==1 for v in blocks.values()), 'Block leakage')
    for r in rows(files['monthly.csv']):
        k, m = r['patch_id'], int(r['month'])
        require(k in sites and 1 <= m <= 12 and m not in months[k], 'Bad site/month')
        months[k].add(m)
    require(len(months)==9704 and all(len(m)==12 for m in months.values()), 'Incomplete series')
    demo = (ROOT/'docs/data.js').read_bytes()
    require(sha256(demo).hexdigest()==DEMO_SHA, 'Demo snapshot differs from frozen v1.0')
    obj = json.loads(demo.decode().removeprefix('const DATA=').strip().removesuffix(';'))
    history = list(rows(files['model/history.csv']))
    require(obj['history']==[float(r['val_prediction']) for r in history], 'History mismatch')
    require(obj['refs']==list(rows(files['results/metrics.csv'])), 'Metrics mismatch')
    expected = {k for k,s in sites.items() if s['split']=='test'}
    flags = io.StringIO()
    writer = csv.writer(flags,lineterminator='\n')
    writer.writerow(['patch_id','region','state','lon','lat','ppt_observed','ppt_JEPA','flag'])
    for r,p in zip(rows(files['results/predictions.csv']),obj['points'],strict=True):
        k = r['patch_id']
        require(k in expected, 'Unexpected or repeated test ID: '+k)
        expected.remove(k)
        s = sites[k]
        require(all(s[j]==r[j] for j in ('region','state','block')), k)
        require(p[:5]==[k,s['region'],s['state'],float(s['lon']),float(s['lat'])], k)
        for i,v in enumerate(('ppt','tmean')):
            values = [float(r[v+'_'+field]) for field in ('observed','JEPA','persistence')]
            require(all(map(math.isfinite,values)) and p[7+3*i:10+3*i]==values, k)
            require(values[0]==float(s[v+'_2023']) and values[2]==float(s[v+'_2022']), k)
        if float(r['ppt_JEPA'])<0:
            writer.writerow([k,s['region'],s['state'],s['lon'],s['lat'],
                             r['ppt_observed'],r['ppt_JEPA'],'negative_rain_estimate'])
    require(not expected, 'Missing predictions')
    return flags.getvalue().encode()


def sync(files, write=False):
    exports = {DATA/name:files[name] for name in ['sites.csv','sources.json','SHA256SUMS']}
    exports.update({DATA/'predictions.csv':files['results/predictions.csv'],
                    DATA/'quality_flags.csv':check_data(files),
                    ROOT/'climate9704/metrics.csv':files['results/metrics.csv'],
                    ROOT/'climate9704/history.csv':files['model/history.csv']})
    changed = [p for p,v in exports.items() if not p.exists() or p.read_bytes()!=v]
    if write:
        for p in changed:
            p.parent.mkdir(exist_ok=True,parents=True)
            tmp = p.with_suffix(p.suffix+'.tmp')
            tmp.write_bytes(exports[p])
            tmp.replace(p)
    elif changed:
        raise ValueError('Out of sync: '+', '.join(str(p.relative_to(ROOT)) for p in changed))
    print('Verified archive, 9704 sites, 116448 monthly records, 1941 predictions and demo.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true',help='Refresh derived CSVs and source catalog')
    parser.add_argument('--full',action='store_true',help='Also replay inference with CPU PyTorch')
    args = parser.parse_args()
    release = read_release()
    sync(release,args.write)
    if args.full:
        from verify import verify
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name, content in release.items():
                path = root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(content)
            verify(root)
