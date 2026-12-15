"""Portable synthetic tests. No original analysis modules or patient files."""
import importlib,unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from . import models,config,validation,ensembles,metrics,raw_cohort

def synthetic(n=400):
    r=np.random.default_rng(19)
    d=pd.DataFrame({'source_row_index':np.arange(n),'exact_record_group':['g'+str(i) for i in range(n)],'outcome_m1':np.tile([0,0,0,1],n//4),
        'age_years':r.integers(20,90,n),'diagnosis_year':r.integers(2010,2023,n),'breslow_mm':r.uniform(.1,8,n),'mitotic_rate_per_mm2':r.integers(0,10,n)})
    for c in config.SETS['clinical_year'].categorical:d[c]=r.choice(['a','b'],n)
    d.loc[0,'breslow_mm']=np.nan
    return d

class ReleaseTests(unittest.TestCase):
    def test_output_directory_boundaries(self):
        import tempfile
        from pathlib import Path
        from .storage import new_run
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);raw=root/'raw'/'export.csv'
            raw.parent.mkdir()
            for forbidden in [raw.parent,raw.parent/'nested',root]:
                with self.assertRaises(ValueError):new_run(forbidden,raw)
            result=new_run(root/'allowed',raw)
            self.assertTrue((result/'PRIVATE_RUN.json').is_file())
            with self.assertRaises(FileExistsError):new_run(result,raw)
    def test_checkpoint_hashing(self):
        import hashlib,tempfile
        from pathlib import Path
        from .data_contract import file_hash
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'synthetic.txt';p.write_bytes(b'synthetic')
            self.assertEqual(file_hash(p),hashlib.sha256(b'synthetic').hexdigest())
    def test_no_time_based_partition(self):
        import inspect
        self.assertNotIn('time_based_partition',inspect.getsource(raw_cohort.prepare))
    def test_features(self):
        for sid in config.SETS:
            self.assertNotIn('t_stage',config.validate_set(sid).columns)
        with self.assertRaises(ValueError):config.validate_set('time_split')
    def test_folds(self):
        d=synthetic();fs=validation.splits(d,5,config.SEED)
        self.assertEqual(sorted(np.concatenate([v for _,v in fs]).tolist()),list(range(len(d))))
        for i,v in fs:self.assertFalse(set(d.iloc[i].exact_record_group)&set(d.iloc[v].exact_record_group))
    def test_invalid_m(self):
        for value in ['M10','M1z','unrecorded']:self.assertTrue(pd.isna(raw_cohort.normalize_m(value)))
        self.assertEqual(raw_cohort.normalize_m('pM1a'),'M1')
    def test_blend_invalid_inputs(self):
        p=np.array([[.1,.2],[.7,.8],[.2,.3],[.6,.5]]);y=[0,1,0,1]
        with self.assertRaises(ValueError):ensembles.fit_blend('typo',p,y,('a','b'))
        with self.assertRaises(ValueError):ensembles.fit_blend(ensembles.METHODS[0],p,y,('a','a'))
        with self.assertRaises(ValueError):ensembles.fit_blend(ensembles.METHODS[0],p,[0,0,0,0],('a','b'))
        with self.assertRaises(ValueError):ensembles.fit_blend(ensembles.METHODS[0],p*np.nan,y,('a','b'))
        for method in ensembles.METHODS:
            b=ensembles.fit_blend(method,p,y,('a','b'));out=ensembles.predict_blend(b,p,('a','b'))
            self.assertTrue(np.isfinite(out).all())
            with self.assertRaises(ValueError):ensembles.predict_blend(b,p,('b','a'))
    def test_metrics(self):
        r=np.random.default_rng(61)
        for _ in range(25):
            y=r.integers(0,2,200);p=np.round(r.random(200),1);ids=np.arange(200)
            v=metrics.weighted_metrics(metrics.plan(y,p,ids),np.ones(200))
            self.assertAlmostEqual(v[0],average_precision_score(y,p),places=13)
            self.assertAlmostEqual(v[1],roc_auc_score(y,p),places=13)
    def test_lr_fit_and_excluded_fields(self):
        d=synthetic();tr=d.iloc[:320];q=d.iloc[320:].drop(columns='outcome_m1')
        b=models.fit('lr',config.candidates('lr')[0],tr,'minimal',17)
        expected=models.predict(b,q);q=q.assign(outcome_m1=1,t_stage='T4',patient_id='INVALID')
        np.testing.assert_array_equal(expected,models.predict(b,q))
        self.assertEqual(tuple(b['spec'].columns),config.SETS['minimal'].columns)
    def test_mlp_smoke(self):
        d=synthetic();params=dict(hidden_layer_sizes=[8],alpha=.01,epochs=2)
        b=models.fit('mlp',params,d.iloc[:320],'minimal',19)
        self.assertEqual(len(models.predict(b,d.iloc[320:])),80)
        self.assertEqual(params['epochs'],2)
    def test_ebm_grouped_smoke(self):
        d=synthetic();b=models.fit('ebm',dict(max_rounds=10,outer_bags=2,interactions=0),d.iloc[:320],'minimal',19)
        self.assertEqual(len(models.predict(b,d.iloc[320:])),80)

if __name__=='__main__':unittest.main()
