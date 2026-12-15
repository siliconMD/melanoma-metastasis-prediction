import unittest
import numpy as np
import pandas as pd
from . import config, pipeline


class AlignedSensitivityContractTests(unittest.TestCase):
    def test_analysis_job_counts(self):
        expected={'race':35,'known-race':35,'c449':70,'no-year':35}
        for analysis,count in expected.items():
            actual=len(config.active_sets(analysis))*len(config.BASE_MODELS)*config.OUTER_FOLDS
            self.assertEqual(actual,count)

    def test_nonredundant_predictors_and_ablation_definitions(self):
        for spec in config.SETS.values():
            self.assertFalse({'t_stage','outcome_m1','patient_id','exact_record_group'} & set(spec.columns))
            self.assertIn('breslow_mm',spec.numeric)
            self.assertIn('ulceration',spec.categorical)
            self.assertIn('breslow_value_status',spec.categorical)
            self.assertIn('mitotic_value_status',spec.categorical)
        self.assertIn('race_ethnicity',config.SETS['primary_with_race'].categorical)
        self.assertNotIn('site_group',config.SETS['c449_without_site'].categorical)
        self.assertNotIn('diagnosis_year',config.SETS['primary_without_year'].numeric)

    def test_fixed_outer_split_uses_saved_fold_labels(self):
        frame=pd.DataFrame({'source_row_index':range(8),'exact_record_group':['a','a','b','c','d','e','f','g'],'outcome_m1':[0]*8})
        meta=frame.copy();meta['outer_fold']=[2,2,0,1,2,3,4,0]
        train,valid=pipeline._outer_split(frame,meta,2)
        np.testing.assert_array_equal(valid,[0,1,4])
        self.assertFalse(set(frame.iloc[train].exact_record_group)&set(frame.iloc[valid].exact_record_group))

    def test_holm_family_remains_three_primary_model_comparisons(self):
        self.assertEqual(config.MAIN_MODELS,('lr','ebm','mlp','ensemble'))


if __name__=='__main__':
    unittest.main()
