"""Freeze the verified test rows, maps and numerical references for the offline site."""
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import pyogrio,shapely
from pyproj import Transformer

HERE=Path(__file__).resolve().parent
ZIP_SHA='b8df67bd89b0946a1af220dae24b02fcedd07ebf015d3777baada3c39be7bd67'


def build(archive,states):
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==ZIP_SHA
    z=zipfile.ZipFile(archive)
    def read(name):
        return z.read('Climate9704-v1.0/'+name)
    def rows(name):
        return list(csv.DictReader(io.StringIO(read(name).decode())))
    assert read('results/metrics.csv')==(HERE/'metrics.csv').read_bytes()
    assert read('model/history.csv')==(HERE/'history.csv').read_bytes()
    assert hashlib.sha256(states.read_bytes()).hexdigest()==json.loads(read('sources.json'))['states']['sha256']
    _,_,w,(iso,postal)=pyogrio.raw.read(states.read_bytes(),columns=['iso_a2','postal'])
    p=shapely.from_wkb(w[(iso=='US') & ~np.isin(postal,['AK','HI'])])
    tf=Transformer.from_crs(4269,5070,always_xy=True)
    def project(lon,lat):
        x,y=tf.transform(lon,lat)
        return 500+x/5200,571-y/5200
    land=[]
    for g in shapely.get_parts(p):
        if g.area<.03:
            continue
        a=shapely.get_coordinates(g.simplify(.09).exterior)
        x,y=project(*a.T)
        land.append('M'+' '.join(f'{i:.1f},{j:.1f}' for i,j in zip(x,y))+'Z')
    sites={r['patch_id']:r for r in rows('sites.csv')}
    data=[]
    for r in rows('results/predictions.csv'):
        k=r['patch_id']
        s=sites[k]
        assert s['split']=='test' and s['region']==r['region'] and s['state']==r['state']
        lon,lat=float(s['lon']),float(s['lat'])
        x,y=project(lon,lat)
        vals=[float(r[f'{v}_{m}']) for v in ('ppt','tmean') for m in ('observed','JEPA','persistence')]
        assert vals[0]==float(s['ppt_2023']) and vals[3]==float(s['tmean_2023'])
        data.append([k,s['region'],s['state'],lon,lat,round(x,2),round(y,2),*vals])
    assert len(set(r[0] for r in data))==1941
    obj=dict(land=''.join(land),points=data,history=[float(r['val_prediction']) for r in rows('model/history.csv')],
             refs=rows('results/metrics.csv'))
    (HERE.parent/'docs/data.js').write_text('const DATA='+json.dumps(obj,separators=(',',':'))+';\n')
    print(len(data),np.array([r[5:7] for r in data]).min(0),np.array([r[5:7] for r in data]).max(0))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('archive',type=Path)
    a.add_argument('states',type=Path)
    args=a.parse_args()
    build(args.archive,args.states)
