"""Optional reconstruction of the unavailable router and judges. Offline by default."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from reference.agent.minijepa_eval_diagnostics import wilcoxon_paired, cohens_d_paired
from fleet import CHANNELS, TARGETS, AE, labels, HERE
from evaluate import aligned
from reference.agent import minijepa_query_sets as queries

COUNTS = dict(single_modality=30, multi_modality=20, sar_favorable=20, ae_favorable=20)
CONDITIONS = ['ae_only', 'multi_select', 'dual_rag']
SIGNALS = dict(s2_optical='annual optical reflectance, cloud limited',
               modis_lst='day/night surface temperature, coarse resolution',
               s1_sar='VV/VH radar through clouds, ambiguous moisture and roughness',
               topo_soil='static terrain and soil, no events',
               s2_phenology='quarterly reflectance, cloud limited',
               alphaearth='annual generalist, no event timing')


def read_scores(path):
    if path.suffix == '.jsonl':
        df = pd.read_json(path, lines=True, convert_dates=False)
    else:
        df = pd.read_csv(path, dtype={'qid': str})
    if 'weighted_score' not in df:
        df = df.rename(columns={'weighted': 'weighted_score'})
    return df


def summarize(df, full=True):
    key = ['qid', 'category', 'judge_model']
    if df[key+['condition']].isna().any().any() or (full and (
            set(df.condition) != set(CONDITIONS)
            or df.groupby('qid').category.nunique().max() != 1
            or not df.groupby(['qid','condition']).judge_model.nunique().eq(2).all()
            or ('system_model' in df and df.system_model.nunique() != 1))):
        raise ValueError('Incomplete or mixed experiment')
    if df.duplicated(key+['condition']).any() or not df.weighted_score.between(1, 5).all():
        raise ValueError('Duplicate or invalid scores')
    wide = df.pivot(index=key, columns='condition', values='weighted_score')
    if full and (len(df) != 540 or wide[CONDITIONS].isna().any().any()
                 or df.judge_model.nunique() != 2 or df.qid.nunique() != 90
                 or df.drop_duplicates('qid').category.value_counts().to_dict() != COUNTS):
        raise ValueError('Expected 90 questions × 3 conditions × 2 judges')
    wide = wide.dropna(subset=CONDITIONS).groupby(key[:2])[CONDITIONS].mean().reset_index()
    rng = np.random.default_rng(42)
    rows = []
    for cat, group in [('all', wide), *wide.groupby('category')]:
        for method in CONDITIONS[1:]:
            delta = (group[method]-group.ae_only).to_numpy().round(10)
            row = dict(category=cat, method=method, n=len(delta), mean_delta=delta.mean(),
                       wins=sum(delta>0), losses=sum(delta<0), ties=sum(delta==0))
            a, b = group[method].to_numpy(), group.ae_only.to_numpy()
            row.update(p=wilcoxon_paired(a,b)['p'], d=cohens_d_paired(a,b)['d'])
            if len(delta)>=3 and delta.std(ddof=1)>0:
                boot = rng.choice(delta, (10000, len(delta)))
                std = boot.std(axis=1, ddof=1)
                mask = std>1e-10
                low, high = np.percentile(boot.mean(1)[mask]/std[mask], [2.5,97.5])
                row.update(low=low, high=high)
            rows.append(row)
    return pd.DataFrame(rows)


def ask(model, task, payload):
    url = os.environ['LLM_URL']
    headers = {'Authorization': 'Bearer '+os.environ['LLM_KEY']}
    msg = [dict(role='system', content=task), dict(role='user', content=json.dumps(payload))]
    r = requests.post(url, headers=headers, json=dict(model=model, messages=msg,
                      temperature=0), timeout=180)
    r.raise_for_status()
    return r.json()['choices'][0]['message']['content']


def prepare(root, df):
    import faiss
    queries.LABELS_FILE = root / 'labels.parquet'
    qs = queries.build_query_set(target_per_category=COUNTS)
    if Counter(q.category for q in qs) != COUNTS or len({q.qid for q in qs}) != 90:
        raise ValueError('Insufficient distinct questions for the four categories')
    metrics = pd.read_csv(root / 'results/comparison.csv')
    geometry = pd.read_csv(root / 'results/geometry.csv').set_index('sensor')
    ids = df[['patch_id','lon','lat']]
    folder = root / 'index'
    folder.mkdir(exist_ok=True)
    cards, indices = {}, {}
    for name, signal in SIGNALS.items():
        card = dict(signal=signal)
        if name == 'alphaearth':
            x = df[AE].to_numpy('float32')
        else:
            x = aligned(df, root / 'embeddings' / f'{name}.parquet')
            card['geometry'] = geometry.loc[name].round(3).to_dict()
            card['r2'] = metrics[metrics.sensor==name].set_index('variable').measured.round(3).to_dict()
            card['dimensions'] = {}
            for var in TARGETS.index:
                rho = pd.read_csv(root / 'results' / f'{name}_{var}.csv').set_index('dim').rho
                card['dimensions'][var] = rho.abs().nlargest(2).index.tolist()
        index = faiss.IndexFlatL2(64)
        index.add(np.ascontiguousarray(x))
        faiss.write_index(index, str(folder / f'{name}.faiss'))
        ids.to_parquet(folder / f'{name}_keys.parquet')
        indices[name] = index
        cards[name] = card
    (folder / 'cards.json').write_text(json.dumps(cards, indent=2))
    (folder / 'queries.json').write_text(json.dumps([vars(q) for q in qs], indent=2))
    return qs, indices, cards


def retrieve(df, index, i):
    _, neighbors = index.search(index.reconstruct(int(i))[None,:], 6)
    keep = [int(j) for j in neighbors[0] if j != i and j >= 0][:5]
    return df.loc[keep, ['patch_id','lon','lat',*TARGETS.index]].to_dict('records')


def run(root, online=False, call=ask):
    df = labels(root)
    qs, indices, cards = prepare(root, df)
    if not online:
        return
    model = os.environ['SYSTEM_MODEL']
    judges = [os.environ['JUDGE_1'], os.environ['JUDGE_2']]
    if judges[0] == judges[1]:
        raise ValueError('Use two independent judges')
    log = root / 'scores.csv'
    if log.exists():
        raise FileExistsError(log)
    rows = []
    for q in qs:
        i = ((df.lon-q.source_data['lon'])**2+(df.lat-q.source_data['lat'])**2).idxmin()
        for cond in CONDITIONS:
            selected = ['alphaearth']
            if cond != 'ae_only':
                allowed = cards if cond == 'dual_rag' else {s: cards[s] for s in CHANNELS}
                selected = json.loads(call(model, 'Return only a JSON array of relevant source names.',
                                           [q.question, allowed]))
                if not isinstance(selected, list) or not selected or not set(selected)<=set(allowed):
                    raise ValueError('Invalid routing plan')
            context = {s: retrieve(df, indices[s], i) for s in selected}
            answer = call(model, 'Answer the hydrology question using these analogues. Cite sensors '
                          'and patch IDs. Distinguish analogues from local observations.', [q.question, context])
            for judge in judges:
                rubric = json.loads(call(judge, 'Score grounding, scientific accuracy, completeness, '
                    'coherence and practical utility. Return only a JSON array of five numbers 1 to 5.',
                    [q.question, context, answer, q.judge_rubric_hint]))
                if len(rubric)!=5 or not all(1<=v<=5 for v in rubric):
                    raise ValueError('Invalid rubric')
                rows.append(dict(qid=q.qid, category=q.category, question=q.question, condition=cond,
                    judge_model=judge, system_model=model, response=answer, selected_modalities=selected,
                    expected_modalities=q.expected_modalities, weighted_score=np.mean(rubric),
                    **dict(zip('GACHU',rubric))))
            pd.DataFrame(rows).to_csv(log, index=False)
    summarize(pd.DataFrame(rows)).to_csv(root / 'effects.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--online', action='store_true')
    p.add_argument('--scores', type=Path)
    args = p.parse_args()
    if args.scores:
        print(summarize(read_scores(args.scores)).to_string(index=False))
    elif args.root:
        run(args.root, args.online)
    else:
        sample = pd.read_csv(HERE / 'reference/sample_outputs/evaluation_responses_sample.csv')
        print('Illustrative sample only. Complete triplets only.')
        print(summarize(sample, False).to_string(index=False))
