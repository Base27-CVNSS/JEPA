"""Compare every float32 embedding byte across two CPU smoke runs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from smoke import smoke, CHANNELS


def hashes():
    out = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        smoke(path)
        for sensor in CHANNELS:
            df = pd.read_parquet(path / 'embeddings' / f'{sensor}.parquet')
            data = df.set_index('patch_id').sort_index().to_numpy('<f4')
            out[sensor] = sha256(data.tobytes()).hexdigest()
    return out


if __name__ == '__main__':
    first, second = hashes(), hashes()
    print('sensor,synthetic_run_1_sha256,synthetic_run_2_sha256')
    for name in CHANNELS:
        print(name, first[name], second[name], sep=',')
    if first != second:
        raise SystemExit('Embedding mismatch')
