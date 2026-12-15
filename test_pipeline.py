import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from fleet import AE, CHANNELS, TARGETS, labels
from evaluate import DIMS, aligned, cca, evaluate, folds


class TestPipeline(unittest.TestCase):
    def test_evaluation(self):
        rng = np.random.default_rng(9)
        n = 240
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'embeddings').mkdir()
            coords = [(45,-120),(34,-118),(44,-110),(45,-94),(42,-74),(29,-84)]
            df = pd.DataFrame(coords*40, columns=['lat','lon'])
            df['patch_id'] = [f'p{i}' for i in range(n)]
            df[AE] = rng.normal(size=(n, 64))
            df[TARGETS.index] = rng.normal(size=(n, 7))
            df['elevation'] = rng.uniform(0, 4000, n)
            df['nlcd_class'] = np.resize([23,82,90,41,81], n)
            df['lon'] += rng.uniform(.01,.05,n)
            df.to_parquet(root / 'labels.parquet')
            for name in CHANNELS:
                file = root / 'embeddings' / f'{name}.parquet'
                x = rng.normal(size=(n,64)).astype('float32')
                e = pd.DataFrame(x, columns=DIMS).assign(patch_id=df.patch_id)
                e.iloc[::-1].to_parquet(file)
                np.testing.assert_array_equal(aligned(labels(root), file), x)
            np.testing.assert_allclose(cca(x, x), 1., atol=1e-8)
            _, blocks, held, groups = folds(df)
            for tr, te in blocks + held:
                self.assertFalse(set(groups[tr]) & set(groups[te]))
            evaluate(root, trees=1, probes=25, draws=50)
            results = pd.read_csv(root / 'results/comparison.csv')
            self.assertEqual(len(results), 35)
            np.testing.assert_allclose(results.difference, results.measured-results.paper)
            self.assertEqual(len(pd.read_csv(root / 'results/regions.csv')), 210)
            from experiment import run
            from unittest.mock import patch
            def mock_llm(model, task, payload):
                if model != 'router':
                    return '[4,4,3,5,4]'
                if task.startswith('Return'):
                    return '["s1_sar"]'
                return 'mock'
            with patch.dict('os.environ', SYSTEM_MODEL='router', JUDGE_1='a', JUDGE_2='b'):
                run(root, online=True, call=mock_llm)
            self.assertEqual(len(pd.read_csv(root / 'scores.csv')), 540)
            from audit import compare
            report = compare(root)
            self.assertEqual(len(report), 176)
            self.assertFalse(report[report.figure!='7'].status.eq('missing').any())
            self.assertFalse(report.status.eq('match').all())
            self.assertEqual(len(pd.read_csv(root/'results/s1_sar__joint_gain_folds.csv')), 35)
            from restore import restore
            for name in CHANNELS:
                keyed = pd.read_parquet(root/'embeddings'/f'{name}.parquet')
                np.save(root/'index'/f'{name}.npy', keyed.set_index('patch_id').loc[df.patch_id].values)
            restore(root/'labels.parquet',root/'index',root/'restored',expected=n)
            np.testing.assert_array_equal(aligned(df,root/'restored/embeddings'/file.name),x)
            keyfile = root/'index/s1_sar_keys.parquet'
            bad = pd.read_parquet(keyfile)
            bad.loc[0,'lat'] += 1
            bad.to_parquet(keyfile)
            with self.assertRaises(AssertionError):
                restore(root/'labels.parquet',root/'index',root/'bad',expected=n)
            self.assertFalse((root/'bad').exists())
            e.iloc[1:].to_parquet(file)
            with self.assertRaises(ValueError):
                aligned(df, file)

    def test_patch_grid(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import rasterio
        import acquire
        row = SimpleNamespace(lon=-100., lat=40., patch_id='p1')
        image = SimpleNamespace(getDownloadURL=lambda options: 'mock')
        with TemporaryDirectory() as tmp, patch('acquire.ee.Geometry.Rectangle'), \
             patch('acquire.requests.get') as get:
            for missing in (40, 1):
                with rasterio.MemoryFile() as mem:
                    with mem.open(driver='GTiff', height=128, width=128, count=2,
                                  dtype='float32', crs='EPSG:5070',
                                  transform=rasterio.transform.from_origin(0,0,30,30)) as dst:
                        a = np.ones((2,128,128), dtype='float32')
                        a[:, :missing] = -9999
                        dst.write(a)
                    get.return_value.content = mem.read()
                    self.assertEqual(acquire.download(Path(tmp), row, 's1_sar', image), missing==1)
            with rasterio.open(Path(tmp)/'s1_sar/p1.tif') as src:
                self.assertTrue((src.read()==1).all())

    def test_missing_is_not_a_match(self):
        from audit import compare
        from experiment import summarize, read_scores, HERE
        with TemporaryDirectory() as tmp:
            report = compare(Path(tmp))
            self.assertEqual(len(report), 176)
            self.assertTrue(report.status.eq('missing').all())
            sample = read_scores(HERE/'reference/sample_outputs/evaluation_responses_sample.csv')
            with self.assertRaises(ValueError):
                summarize(sample)
            raw = Path(tmp)/'judge_scores.jsonl'
            sample.rename(columns={'weighted_score':'weighted'}).to_json(raw, lines=True, orient='records')
            self.assertEqual(summarize(read_scores(raw),False).iloc[0].n,3)

    def test_source_versions(self):
        from restore import verify
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/'source'
            verify(dest)
            self.assertEqual(sum(p.is_file() for p in dest.rglob('*')),30)
