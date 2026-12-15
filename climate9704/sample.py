"""Freeze a distinct CONUS benchmark. Run in a fresh output directory."""
from pathlib import Path
import argparse, hashlib, json, zipfile
import numpy as np
import pandas as pd
import rasterio
import pyogrio
import shapely
import requests
from sklearn.model_selection import GroupKFold

BASE = 'https://services.nacse.org/prism/data/get/us/4km'
NAT = 'https://naturalearth.s3.amazonaws.com/10m_'
VARS = ['ppt','tmean','tmin','tmax','tdmean']


def region(lat, lon):
    if lon < -115:
        return 'Pacific_NW' if lat > 42 else 'Southwest'
    if lon < -100:
        return 'Mountain_West' if lat > 40 else ('Great_Plains' if lat > 32 else 'Southwest')
    if lon < -85:
        return 'Great_Plains' if lat > 40 else 'Southeast'
    return 'Northeast' if lat > 37 else 'Southeast'


def build(cache, out):
    cache.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    if (out/'sites.csv').exists():
        raise FileExistsError('Use a fresh destination')
    sources = {}
    def fetch(name, url):
        path = cache / (name+'.zip')
        if not path.is_file():
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            tmp = path.with_suffix('.part')
            tmp.write_bytes(r.content)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip():
                    raise ValueError(name)
            tmp.replace(path)
        sources[name] = dict(url=url, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path

    def raster(v, period):
        path = fetch(v+'_'+period, f'{BASE}/{v}/{period}')
        with zipfile.ZipFile(path) as z:
            tif, = [f for f in z.namelist() if f.endswith('.tif')]
            if v+'_' not in tif or not tif.endswith(period+'.tif'):
                raise ValueError(tif)
            raw = z.read(tif)
        sources[v+'_'+period]['tif_sha256'] = hashlib.sha256(raw).hexdigest()
        with rasterio.MemoryFile(raw) as mem, mem.open() as src:
            if src.crs.to_epsg()!=4269 or src.shape!=(621,1405):
                raise ValueError('Grid changed')
            return src.read(1,masked=True).filled(np.nan),src.transform

    rain, grid = raster('ppt','2022')
    rr, cc = np.where(np.isfinite(rain))
    x, y = grid * (cc+.5, rr+.5)
    states = fetch('states', NAT+'cultural/ne_10m_admin_1_states_provinces.zip')
    lakes = fetch('lakes', NAT+'physical/ne_10m_lakes.zip')
    _,_,wkb,(iso,postal) = pyogrio.raw.read(states.read_bytes(), columns=['iso_a2','postal'])
    inside = (iso=='US') & ~np.isin(postal,['AK','HI'])
    if inside.sum()!=49:
        raise ValueError('Expected 48 states and DC')
    polys = shapely.from_wkb(wkb[inside])
    points = shapely.points(x,y)
    state = np.full(len(x),'', dtype='U2')
    i,j = shapely.STRtree(polys).query(points,predicate='within')
    state[i] = postal[inside][j]
    lake = shapely.from_wkb(pyogrio.raw.read(lakes.read_bytes(),columns=[])[2])
    water = shapely.STRtree(lake).query(points,predicate='intersects')[0]
    state[water] = ''
    # Uniform without replacement on the eligible PRISM grid, not area-weighted.
    ix = np.random.default_rng(42).choice(np.flatnonzero(state!=''),9704,replace=False)
    r,c = rr[ix],cc[ix]
    df = pd.DataFrame(dict(patch_id=[f'PC22_{a:03d}_{b:04d}' for a,b in zip(r,c)],
        row=r,col=c,lon=x[ix].round(8),lat=y[ix].round(8),state=state[ix]))
    df['region'] = [region(a,b) for a,b in zip(df.lat,df.lon)]
    df['block'] = (np.floor(df.lon/2)*1000+np.floor(df.lat/2)).astype(int)
    fold = np.full(len(df),-1)
    for k,(_,ids) in enumerate(GroupKFold(5).split(df,groups=df.block)):
        fold[ids] = k
    df['fold'] = fold
    df['split'] = np.select([fold==0,fold==1],['test','val'],default='train')
    def sample(v,t):
        a,g = raster(v,t)
        if g!=grid or not np.isfinite(a[r,c]).all():
            raise ValueError(f'Grid or coverage mismatch {v} {t}')
        return a[r,c]
    for v in VARS:
        df[v+'_2022'] = sample(v,'2022')
    for v in VARS[:2]:
        df[v+'_2023'] = sample(v,'2023')
    series = []
    for m in range(1,13):
        d = pd.DataFrame({'patch_id':df.patch_id,'month':m})
        for v in VARS:
            d[v] = sample(v,f'2022{m:02d}')
        series.append(d)
    monthly = pd.concat(series).sort_values(['patch_id','month'])
    if not df.patch_id.is_unique or df.groupby('block').split.nunique().max()!=1:
        raise ValueError('Invalid split')
    df.to_csv(out/'sites.csv',index=False)
    monthly.to_csv(out/'monthly.csv',index=False)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(df.groupby(['region','split']).size().unstack(), df.state.nunique(),df.block.nunique())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    build(a.cache,a.out)
