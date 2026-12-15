"""Offline test with synthetic GeoTIFFs. No paper scores are estimated here."""
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings
import numpy as np
import pandas as pd
import rasterio
import torch
from fleet import CHANNELS, AE, fit, source


def smoke(root):
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    m = source('5')
    ctx, tgt = m.make_masks(10)
    assert ctx.shape == (10, 38) and tgt.shape == (10, 26)
    assert (torch.cat([ctx, tgt], 1).sort().values == torch.arange(64)).all()
    ids = [f'p{i}' for i in range(10)]
    pd.DataFrame(rng.normal(size=(10, 64)), columns=AE).assign(
        lat=40., lon=-100., patch_id=ids).to_parquet(root / 'labels.parquet')
    warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)
    for name, count in CHANNELS.items():
        folder = root / 'patches' / name
        folder.mkdir(parents=True)
        for pid in ids:
            with rasterio.open(folder / f'{pid}.tif', 'w', driver='GTiff',
                               height=128, width=128, count=count, dtype='float32') as f:
                f.write(rng.standard_normal((count, 128, 128), dtype=np.float32))
        fit(root, name, epochs=1, batch=2)
        df = pd.read_parquet(root / 'embeddings' / f'{name}.parquet')
        assert df.patch_id.tolist() == ids and df.shape == (10, 65)
        assert (df.iloc[:, 1:].std() > 0).all()
        print(name, 'OK', flush=True)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        smoke(Path(tmp))
