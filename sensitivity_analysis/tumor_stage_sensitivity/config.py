from tstage_engine.config import Predictors,candidates

COMMON_NUMERIC=('age_years','diagnosis_year','mitotic_rate_per_mm2')
# Match the locked final component models: mitotic recording format is retained,
# but no redundant binary missingness term is added.
COMMON_CATEGORICAL=('sex','site_group','histology_group','mitotic_value_status')
SETS={
 'simple_t':Predictors(COMMON_NUMERIC,COMMON_CATEGORICAL+('t_stage',)),
 'detailed_t':Predictors(COMMON_NUMERIC,COMMON_CATEGORICAL+('t_detailed',)),
}
COMPONENT_PARENT_SET='clinical_year'
FAMILIES=('lr','ebm','mlp','catboost','tabicl')
ENSEMBLE_MEMBERS=('mlp','catboost','tabicl')
DISPLAY={'lr':'Logistic regression','ebm':'Explainable boosting machine','mlp':'Multilayer perceptron','catboost':'CatBoost','tabicl':'TabICLv2','ensemble':'Multilayer perceptron + CatBoost + TabICLv2 ensemble'}
SEED=20260949;OUTER_FOLDS=5;INNER_FOLDS=3;EXPECTED_N=56420;EXPECTED_EVENTS=694

def validate():
 for name,spec in SETS.items():
  cols=set(spec.columns)
  if 'race_ethnicity' in cols:raise ValueError('Race forbidden')
  if not ({'t_stage','t_detailed'}&cols):raise ValueError('Missing T representation')
  if {'breslow_mm','ulceration','breslow_missing'}&cols:raise ValueError('Structural redundancy')
  if {'t_stage','t_detailed'}&set(spec.numeric):raise ValueError('T must be categorical')
 return True
