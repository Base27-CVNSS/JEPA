"""Verify both source snapshots or import HydroJEPA's keyed index exports."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
        return h.hexdigest()


def verify(export=None, archive=None):
    versions = json.loads((HERE / 'versions/sha256.json').read_text())
    if archive and digest(archive) != versions['v1.0.2']['archive']:
        raise ValueError('Unexpected ZIP checksum')
    sources = {}
    for tag, info in versions.items():
        sources[tag] = {}
        for name, expected in info['files'].items():
            path = HERE / 'versions' / tag / name
            if not path.is_file():
                path = HERE / 'reference' / name
            if digest(path) != expected:
                raise ValueError(f'Mismatch: {tag} {name}')
            sources[tag][name] = path
        print(tag, len(sources[tag]), 'verified')
    if export:
        export.mkdir(parents=True, exist_ok=False)
        for name, path in sources['v1.0.2'].items():
            dest = export / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


def restore(labels_file, index, root, expected=9704):
    import numpy as np
    import pandas as pd
    from fleet import CHANNELS, AE, TARGETS
    from evaluate import DIMS

    df = pd.read_parquet(labels_file)
    if df.patch_id.isna().any() or len(df) != expected:
        raise ValueError(f'Expected {expected} labelled patch IDs')
    df['patch_id'] = df.patch_id.astype(str)
    coords = df.set_index('patch_id', verify_integrity=True)[['lon','lat']]
    if not np.isfinite(coords.values).all() or not set(TARGETS.index)<=set(df):
        raise ValueError('Invalid coordinates or target columns')
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / 'bundle'
        (stage / 'embeddings').mkdir(parents=True)
        hashes = {'labels.parquet': digest(labels_file)}
        for name in [*CHANNELS, 'alphaearth']:
            npy = index / f'{name}.npy'
            if name == 'alphaearth' and not npy.exists():
                if not np.isfinite(df[AE].values).all():
                    raise ValueError('Missing AlphaEarth')
                continue
            keyfile = index / f'{name}_keys.parquet'
            keys = pd.read_parquet(keyfile)
            keys['patch_id'] = keys.patch_id.astype(str)
            x = np.load(npy, allow_pickle=False)
            if x.shape != (expected, 64) or len(keys)!=expected or not np.isfinite(x).all():
                raise ValueError(f'Invalid {name} matrix')
            ref = keys.set_index('patch_id', verify_integrity=True).loc[coords.index]
            np.testing.assert_allclose(ref[['lon','lat']], coords, atol=1e-5, rtol=0)
            tab = pd.DataFrame(x, index=keys.patch_id, columns=DIMS).loc[coords.index]
            if name == 'alphaearth':
                if set(AE)<=set(df):
                    np.testing.assert_allclose(df[AE].values, tab.values, atol=1e-6)
                df[AE] = tab.values
            else:
                tab.reset_index().to_parquet(stage / 'embeddings' / f'{name}.parquet', index=False)
            for p in (keyfile, npy):
                hashes[p.name] = digest(p)
        df.to_parquet(stage / 'labels.parquet', index=False)
        (stage / 'inputs.json').write_text(json.dumps(hashes, indent=2))
        stage.rename(root)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--export-v102', type=Path)
    p.add_argument('--zip', type=Path)
    p.add_argument('--import-index', type=Path, nargs=3, metavar=('LABELS','INDEX','OUTPUT'))
    a = p.parse_args()
    verify(a.export_v102, a.zip)
    if a.import_index:
        restore(*a.import_index)
