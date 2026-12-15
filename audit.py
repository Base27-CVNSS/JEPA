"""Compare independent run outputs with published rounded values, without imputation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from fleet import HERE, TARGETS
from experiment import read_scores, summarize, cohens_d_paired

B = HERE / 'benchmarks'


def agent_values(path):
    if not path or not path.exists():
        return {}
    df = read_scores(path)
    agg = summarize(df)
    values = {}
    for row in agg[agg.method=='dual_rag'].to_dict('records'):
        for metric in ['d','p','mean_delta','wins','losses','ties']:
            values[row['category'], metric] = row[metric]
    for judge, part in df.groupby('judge_model'):
        group = next((j for j in ['haiku','gpt-oss'] if j in judge.lower()), None)
        if not group:
            continue
        wide = part.pivot(index='qid', columns='condition', values='weighted_score')
        for left, right in [('dual_rag','ae_only'), ('multi_select','ae_only'),
                            ('dual_rag','multi_select')]:
            values[group, left+'-'+right] = cohens_d_paired(wide[left].values, wide[right].values)['d']
    return values


def compare(root, scores=None):
    out = root / 'results'
    rows = []

    def add(fig, key, metric, paper, value, places):
        error = value - paper
        status = ('missing' if not np.isfinite(value) else
                  'match' if abs(error) <= (0 if places==0 else .5*10**(-places)+1e-12)
                  else 'different')
        rows.append(dict(figure=fig, key=key, metric=metric, paper=paper,
                         measured=value, error=error, decimals=places, status=status))

    def table(name, keys):
        path = out / (name+'.csv')
        return pd.read_csv(path).set_index(keys, verify_integrity=True).to_dict('index') if path.exists() else {}

    results = table('comparison',['variable','sensor'])
    for fig, ref, metric, digits in [('2',TARGETS,'measured',2),
                                    ('5b',pd.read_csv(B/'gain.csv',index_col=0),'gain',3)]:
        for (v,s), value in ref.stack().items():
            add(fig, v+'/'+s, metric, value, results.get((v,s),{}).get(metric,np.nan), digits)
    for fig, filename, result, keys in [
            ('3a','geometry','geometry',['sensor']), ('3b','pairs','pairs',['a','b']),
            ('5a','combined','comparison',['variable','sensor']),
            ('5c','holdout','comparison',['variable','sensor'])]:
        measured = table(result,keys)
        for ref in pd.read_csv(B/(filename+'.csv')).to_dict('records'):
            key = tuple(ref.pop(k) for k in keys)
            vals = measured.get(key[0] if len(keys)==1 else key,{})
            for metric, val in ref.items():
                places = 1 if fig.startswith('3') else 3 if metric.startswith('paired') else 2
                if metric == 'positive_regions':
                    places = 0
                add(fig, '/'.join(key), metric, val, vals.get(metric,np.nan), places)
    agents = agent_values(scores or root/'scores.csv')
    for r in pd.read_csv(B/'agent.csv').itertuples():
        add('7',r.group,r.metric,r.value,agents.get((r.group,r.metric),np.nan),r.decimals)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--scores', type=Path)
    a = p.parse_args()
    if not a.root.is_dir():
        p.error('Expected an existing run directory')
    report = compare(a.root, a.scores)
    report.to_csv(a.root/'audit.csv',index=False)
    print(pd.crosstab(report.figure, report.status))
    print('Published precision only. Does not certify identical raw data or model weights.')
    if not report.status.eq('match').all():
        raise SystemExit(1)
