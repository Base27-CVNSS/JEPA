"""Train all five sensor encoders using the authors' v1.0.3 recipe."""
import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CHANNELS = dict(s2_optical=10, modis_lst=2, s1_sar=2, topo_soil=6, s2_phenology=40)
TARGETS = pd.read_csv(HERE / 'fig2.csv', index_col=0)
AE = [f'A{i:02}' for i in range(64)]


def source(prefix):
    path, = (HERE / 'reference/scripts').glob(prefix + '_*.py')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def labels(root):
    df = pd.read_parquet(root / 'labels.parquet')
    if df.patch_id.duplicated().any() or not df.patch_id.str.fullmatch(
            '[A-Za-z0-9_-]+', na=False).all():
        raise ValueError('Expected unique, safe string patch_id values')
    if not np.isfinite(df[['lat', 'lon', *AE]].to_numpy(float)).all():
        raise ValueError('Incomplete coordinates or AlphaEarth')
    return df.reset_index(drop=True)


def fit(root, sensor, epochs=100, batch=64, seed=42):
    import torch
    import matplotlib
    matplotlib.use('Agg')
    m = source('5')
    torch.manual_seed(seed)
    np.random.seed(seed)
    df = labels(root)
    if len(df) - max(8, int(.05 * len(df))) < batch:
        raise ValueError('Too few patches for one complete training batch')
    m.IN_CHANNELS = CHANNELS[sensor]
    m.PATCH_DIR = root / 'patches' / sensor
    m.CKPT_DIR = root / 'models' / sensor
    m.REPORT_DIR = root / 'curves' / sensor
    m.LABELS_FILE = root / 'labels.parquet'
    m.MANIFEST = root / 'manifest.parquet'
    df[['patch_id', 'lat', 'lon']].assign(status='ok').to_parquet(m.MANIFEST)
    # Spawn workers on Windows would lose the per-sensor module settings.
    def loader(*args, **kwargs):
        kwargs['num_workers'] = 0
        return torch.utils.data.DataLoader(*args, **kwargs)
    m.DataLoader = loader
    if m.CKPT_DIR.exists() and list(m.CKPT_DIR.glob('*.pt')):
        raise FileExistsError(f'Use a fresh model directory: {m.CKPT_DIR}')
    m.train(SimpleNamespace(smoke=False, no_resume=True, batch_size=batch,
                            epochs=epochs, lr=m.LR, sensor=sensor, seed=seed))
    # Only load the local checkpoint just produced by this process.
    best = torch.load(m.CKPT_DIR / 'hydrojepa_full_best.pt',
                      weights_only=False, map_location='cpu')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = m.ViTEncoder()
    encoder.load_state_dict(best['context_enc'])
    encoder.to(device).eval()
    dataset = m.HydroJEPADataset(df.patch_id.tolist(), best['stats'])
    rows = []
    with torch.inference_mode():
        for x, ids in loader(dataset, batch_size=batch):
            vec = encoder(x.to(device)).mean(1).cpu().numpy()
            rows.append(pd.DataFrame(vec, index=ids))
    result = pd.concat(rows).rename_axis('patch_id')
    result.columns = [f'H{i:02}' for i in range(64)]
    if not np.isfinite(result.values).all():
        raise ValueError('Invalid embedding')
    out = root / 'embeddings'
    out.mkdir(exist_ok=True)
    result.reset_index().to_parquet(out / f'{sensor}.parquet', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--sensor', choices=CHANNELS)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=64)
    a = p.parse_args()
    for name in ([a.sensor] if a.sensor else CHANNELS):
        fit(a.root, name, a.epochs, a.batch)
