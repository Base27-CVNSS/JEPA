"""Offline verification of the independent climate data and trained weights."""
import argparse, hashlib, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from train import encode,FEATURES


def verify(root):
    for row in (root/'SHA256SUMS').read_text().splitlines():
        sha,name = row.split('  ',1)
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Invalid manifest')
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=sha:
            raise ValueError(name)
    df,h = encode(root,root/'model/best.npz')
    out = root/'results'
    np.testing.assert_allclose(h,np.load(out/'embeddings.npy',allow_pickle=False),rtol=2e-5,atol=2e-5)
    np.testing.assert_array_equal(df.patch_id,pd.read_csv(out/'embedding_keys.csv').patch_id)
    month = pd.read_csv(root/'monthly.csv').groupby('patch_id')
    for var in FEATURES:
        agg = month[var].agg('sum' if var=='ppt' else 'mean').loc[df.patch_id]
        np.testing.assert_allclose(agg,df[var+'_2022'],atol=.001,rtol=0)
    test = df.split.eq('test')
    pred = pd.read_csv(out/'predictions.csv')
    scores = pd.read_csv(out/'metrics.csv')
    np.testing.assert_array_equal(pred.patch_id,df.loc[test,'patch_id'])
    with np.load(out/'ridge.npz',allow_pickle=False) as z:
        x = (h[test.values].astype(float)-z['mu']) / np.maximum(z['sd'],1e-8)
        for var in FEATURES[:2]:
            y = df.loc[test,var+'_2023'].to_numpy()
            yp = x@z[var+'_coef']+z[var+'_intercept']
            np.testing.assert_allclose(yp,pred[var+'_JEPA'],rtol=1e-4,atol=.02 if var=='ppt' else .001)
            for method,values in [('JEPA',yp),('persistence',df.loc[test,var+'_2022'].to_numpy())]:
                r2 = 1-np.square(y-values).sum()/np.square(y-y.mean()).sum()
                ref = scores.query("region=='ALL' and method==@method and variable==@var")
                np.testing.assert_allclose(r2,ref.r2.item(),atol=1e-5)
    with sqlite3.connect((root/'climate9704.gpkg').resolve().as_uri()+'?mode=ro',uri=True) as db:
        for layer,n in [('sites_2022',9704),('planned_30m_windows',9704),('test_2023',1941)]:
            if db.execute(f'SELECT count(DISTINCT patch_id) FROM {layer}').fetchone()[0]!=n:
                raise ValueError(layer)
    print('Verified SHA-256, monthly totals, GIS counts, embeddings, predictions and test R².')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    verify(p.parse_args().root)
