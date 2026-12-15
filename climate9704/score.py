"""Fit annual readouts without test labels and evaluate against persistence."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from train import encode


def evaluate(root,model,out):
    out.mkdir(parents=True,exist_ok=False)
    sites,h = encode(root,model/'best.npz')
    hist = pd.read_csv(model/'history.csv')
    with np.load(model/'best.npz',allow_pickle=False) as z:
        assert z['epoch']==hist.loc[hist.val_prediction.idxmin(),'epoch']
    if h.shape!=(9704,64) or not np.isfinite(h).all():
        raise ValueError('Invalid embedding')
    np.save(out/'embeddings.npy',h,allow_pickle=False)
    sites[['patch_id','lon','lat']].to_csv(out/'embedding_keys.csv',index=False)
    tr,va,te = [sites.split.eq(k).values for k in ['train','val','test']]
    h = h.astype(float)
    mu,sd = h[tr].mean(0),h[tr].std(0)
    z = (h-mu)/np.maximum(sd,1e-8)
    weights = dict(mu=mu,sd=sd)
    pred = sites.loc[te,['patch_id','block','state','region']].copy()
    records = []
    for var in ['ppt','tmean']:
        y = sites[var+'_2023'].values
        candidates = []
        for alpha in [.01,.1,1.,10.,100.,1000.]:
            reg = Ridge(alpha=alpha).fit(z[tr],y[tr])
            candidates.append((mean_squared_error(y[va],reg.predict(z[va])),alpha,reg))
        _,alpha,reg = min(candidates,key=lambda r:r[0])
        weights.update({var+'_coef':reg.coef_,var+'_intercept':reg.intercept_,var+'_alpha':alpha})
        pred[var+'_observed'] = y[te]
        for method,yp in [('JEPA',reg.predict(z[te])),('persistence',sites[var+'_2022'].values[te])]:
            pred[var+'_'+method] = yp
            for area in ['ALL',*sorted(pred.region.unique())]:
                keep = np.ones(te.sum(),bool) if area=='ALL' else pred.region.eq(area).values
                a,b = y[te][keep],yp[keep]
                records.append(dict(variable=var,method=method,region=area,n=len(a),
                    r2=r2_score(a,b),rmse=np.sqrt(mean_squared_error(a,b)),
                    mae=mean_absolute_error(a,b),bias=(b-a).mean()))
    np.savez(out/'ridge.npz',**weights)
    pred.to_csv(out/'predictions.csv',index=False)
    metrics = pd.DataFrame(records)
    metrics.to_csv(out/'metrics.csv',index=False)
    print(metrics[metrics.region.eq('ALL')].to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['root','model','out']:
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    evaluate(a.root,a.model,a.out)
