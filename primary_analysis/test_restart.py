"""Synthetic interruption/restart test; no real data or model fitting."""
import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import pipeline, config, models
from .test_release import synthetic
from .storage import PACKAGE, new_run, atomic, write_json, digest

class RestartTests(unittest.TestCase):
    def test_completed_inner_fold_is_reused_after_interruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            p=new_run(root/'private',root/'raw'/'export.csv')
            d=synthetic(400)
            atomic(p/'cohort.csv.gz',lambda f:d.to_csv(f,index=False,compression='gzip'))
            atomic(p/'folds.csv.gz',lambda f:d[['source_row_index']].to_csv(f,index=False,compression='gzip'))
            job=dict(id='minimal__mlp__fold0',set_id='minimal',family='mlp',fold=0)
            write_json(p/'manifest.json',dict(jobs=[job],checkpoint='synthetic-unused',
                source_hashes={x.name:digest(x) for x in PACKAGE.glob('*.py')},
                cohort_sha256=digest(p/'cohort.csv.gz'),folds_sha256=digest(p/'folds.csv.gz')))
            calls=[]
            def interrupted(*args,**kwargs):
                calls.append(1)
                if len(calls)==2:raise RuntimeError('synthetic interruption')
                return dict(synthetic=True)
            def probabilities(bundle,query):
                return np.repeat(.25,len(query))
            with patch.object(models,'fit',side_effect=interrupted),patch.object(models,'predict',side_effect=probabilities):
                with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):
                    pipeline.worker(p,job['id'])
            saved=p/(job['id']+'.candidate0.inner0.npz')
            before=digest(saved)
            with patch.object(models,'fit',return_value=dict(synthetic=True)) as fit,patch.object(models,'predict',side_effect=probabilities):
                pipeline.worker(p,job['id'])
                self.assertEqual(fit.call_count,9)  # 8 remaining inner fits + outer refit
            self.assertEqual(digest(saved),before)
            self.assertTrue((p/(job['id']+'.json')).is_file())

if __name__=='__main__':unittest.main()
