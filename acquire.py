"""Rebuild a new, aligned 2022 CONUS corpus from Google Earth Engine."""
import argparse
from pathlib import Path
import ee
import numpy as np
import pandas as pd
import requests
import rasterio
from rasterio.warp import transform
from fleet import source, CHANNELS, TARGETS, AE

REF = source('1')
CRS = 'EPSG:5070'


def products():
    def annual(asset):
        return ee.ImageCollection(asset).filterDate('2022-01-01', '2023-01-01')

    def mask(im):
        scl = im.select('SCL')
        valid = scl.remap([0, 1, 3, 8, 9, 10], [0]*6, 1)
        return im.select(REF.S2_BANDS).updateMask(valid).divide(10000).copyProperties(
            im, ['system:time_start'])

    s2 = annual('COPERNICUS/S2_SR_HARMONIZED').filter(
        ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 60)).map(mask)
    quarters = [s2.filter(ee.Filter.calendarRange(m, m+2, 'month')).median()
                for m in (1, 4, 7, 10)]
    sar = annual('COPERNICUS/S1_GRD').filter(ee.Filter.eq('instrumentMode', 'IW'))
    for pol in ['VV', 'VH']:
        sar = sar.filter(ee.Filter.listContains('transmitterReceiverPolarisation', pol))
    lst = annual('MODIS/061/MOD11A2').select(['LST_Day_1km', 'LST_Night_1km'])
    dem = ee.Image('USGS/SRTMGL1_003')
    soil = [ee.Image(f'projects/soilgrids-isric/{v}_mean').select(f'{v}_0-5cm_mean')
            for v in ['clay', 'sand', 'soc']]
    images = dict(s2_optical=s2.median(), s2_phenology=ee.Image.cat(*quarters),
                  modis_lst=lst.mean().multiply(.02), s1_sar=sar.select(['VV','VH']).median(),
                  topo_soil=ee.Image.cat(dem, ee.Terrain.slope(dem), ee.Terrain.aspect(dem), *soil))
    return {k: v.toFloat().unmask(-9999, False) for k, v in images.items()}


def points(n):
    states = ee.FeatureCollection('TIGER/2018/States').filter(
        ee.Filter.inList('STUSPS', ['AK','HI','PR','GU','VI','MP','AS']).Not())
    samples = ee.FeatureCollection.randomPoints(states.geometry(), n, 42)
    return samples.map(lambda f: f.set({'lon': f.geometry().coordinates().get(0),
                                         'lat': f.geometry().coordinates().get(1)}))


def candidates(root, n):
    cache = root / 'candidates.parquet'
    if cache.exists():
        df = pd.read_parquet(cache)
        if len(df) != n:
            raise ValueError('Use a new directory to change sample size')
        return df
    pts = points(n)
    rows = []
    for start in range(0, n, 500):
        rows.extend(f['properties'] for f in pts.toList(min(500, n-start), start).getInfo())
    df = pd.DataFrame(rows)[['lon', 'lat']]
    df['patch_id'] = [f'p{i:06d}' for i in range(len(df))]
    df.to_parquet(cache)
    return df


def download(folder, row, name, im):
    dest = folder / name / f'{row.patch_id}.tif'
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    xs, ys = transform('EPSG:4326', CRS, [row.lon], [row.lat])
    x, y = xs[0], ys[0]
    rect = ee.Geometry.Rectangle([x-1920, y-1920, x+1920, y+1920], CRS, False)
    url = im.getDownloadURL(dict(region=rect, dimensions=[128, 128],
                                 crs=CRS, format='GEO_TIFF'))
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    with rasterio.MemoryFile(response.content) as mem, mem.open() as src:
        data = src.read()
        if data.shape != (CHANNELS[name], 128, 128) or not np.allclose(src.res, 30, atol=.1):
            raise ValueError(f'Unexpected grid {name} {data.shape} {src.res}')
        valid = np.isfinite(data) & (data != -9999)
        if valid.mean(axis=(1, 2)).min() < .8:
            return False
        for band, ok in zip(data, valid):
            band[~ok] = np.median(band[ok])
        tmp = dest.with_suffix('.part')
        with rasterio.open(tmp, 'w', **src.meta) as dst:
            dst.write(data)
        tmp.replace(dest)
    return True


def acquire(root, n):
    root.mkdir(exist_ok=True, parents=True)
    if (root / 'models').exists():
        raise FileExistsError('Do not alter the corpus after training')
    frame = candidates(root, n)
    for key in ['LIGHT_PATH', 'KOPPEN_PATH', 'AE_PATH']:
        setattr(REF, key, root / getattr(REF, key).name)
    # AlphaEarth is tiled: keep every tile, not just the first image.
    REF.build_ae = lambda year: ee.ImageCollection(
        'GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL').filterDate(
        '2022-01-01','2023-01-01').mosaic()
    values = REF.fetch_labels_threepass(frame)
    df = frame.merge(values, on='patch_id', validate='one_to_one')
    df = df.dropna(subset=[*TARGETS.index, *AE])
    df = df[~df.nlcd_class.isin([0, 11])]
    images = products()
    keep = []
    for i, row in enumerate(df.itertuples(), 1):
        if all(download(root / 'patches', row, name, images[name]) for name in CHANNELS):
            keep.append(row.patch_id)
        print(f'{i}/{len(df)}  kept={len(keep)}', flush=True)
    if not keep:
        raise ValueError('No complete patches')
    df[df.patch_id.isin(keep)].reset_index(drop=True).to_parquet(root / 'labels.parquet')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--project', required=True)
    parser.add_argument('--count', type=int, default=10000)
    args = parser.parse_args()
    ee.Initialize(project=args.project)
    acquire(args.root, args.count)
