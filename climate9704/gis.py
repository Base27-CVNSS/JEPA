"""Build a GIS package and validate its layer counts and IDs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer


def write(path,layer,df,geom,crs,kind):
    pyogrio.raw.write(str(path),shapely.to_wkb(geom),[df[k].to_numpy() for k in df],
        fields=list(df),driver='GPKG',geometry_type=kind,layer=layer,crs=crs,
        layer_metadata={'SOURCE':'PRISM Group, Oregon State University, https://prism.oregonstate.edu, accessed 2026-12-15'})
    info,_,wkb,cols = pyogrio.raw.read(path,layer=layer,columns=['patch_id'])
    if len(wkb)!=len(df) or not shapely.is_valid(shapely.from_wkb(wkb)).all():
        raise ValueError(layer)
    np.testing.assert_array_equal(cols[0],df.patch_id.values)


def export(root,path):
    if path.exists():
        raise FileExistsError(path)
    sites = pd.read_csv(root/'sites.csv')
    write(path,'sites_2022',sites,shapely.points(sites.lon,sites.lat),'EPSG:4269','Point')
    x,y = Transformer.from_crs(4269,5070,always_xy=True).transform(sites.lon,sites.lat)
    extent = shapely.box(x-1920,y-1920,x+1920,y+1920)
    np.testing.assert_allclose(shapely.area(extent),3840**2)
    write(path,'planned_30m_windows',sites[['patch_id','split','region']],extent,'EPSG:5070','Polygon')
    pred = pd.read_csv(root/'results/predictions.csv').merge(sites[['patch_id','lon','lat']],
            validate='one_to_one',on='patch_id')
    write(path,'test_2023',pred,shapely.points(pred.lon,pred.lat),'EPSG:4269','Point')
    print(pyogrio.list_layers(path))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('path',type=Path)
    a=p.parse_args()
    export(a.root,a.path)
