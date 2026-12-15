"""Locked specifications for the nonredundant T-stage sensitivity."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Predictors:
    numeric: tuple
    categorical: tuple
    @property
    def columns(self): return self.numeric + self.categorical

COMMON_NUMERIC = ('age_years', 'diagnosis_year', 'mitotic_rate_per_mm2')
COMMON_CATEGORICAL = ('sex', 'site_group', 'histology_group', 'mitotic_missing', 'mitotic_value_status')
SETS = {
    'simple_t': Predictors(COMMON_NUMERIC, COMMON_CATEGORICAL + ('t_stage',)),
    'detailed_t': Predictors(COMMON_NUMERIC, COMMON_CATEGORICAL + ('t_detailed',)),
    'components': Predictors(COMMON_NUMERIC + ('breslow_mm',), COMMON_CATEGORICAL + ('ulceration', 'breslow_missing')),
}
FAMILIES = ('lr', 'ebm', 'mlp', 'catboost', 'tabicl')
ENSEMBLE_MEMBERS = ('mlp', 'catboost', 'tabicl')
DISPLAY = {
    'lr': 'Logistic regression', 'ebm': 'Explainable boosting machine',
    'mlp': 'Multilayer perceptron', 'catboost': 'CatBoost',
    'tabicl': 'TabICLv2', 'ensemble': 'Multilayer perceptron + CatBoost + TabICLv2 ensemble',
}
SEED = 20260949
OUTER_FOLDS = 5
INNER_FOLDS = 3
EXPECTED_N = 56420
EXPECTED_EVENTS = 694

def candidates(family):
    if family == 'lr': return [dict(C=1.0, knots=0)]
    if family == 'ebm': return [{}]
    if family == 'mlp': return [
        dict(hidden_layer_sizes=[64], alpha=.01, epochs=80),
        dict(hidden_layer_sizes=[64, 32], alpha=.1, epochs=100),
        dict(hidden_layer_sizes=[128, 64], alpha=1., epochs=100)]
    if family == 'catboost': return [
        dict(iterations=400, depth=3, learning_rate=.03, l2_leaf_reg=10),
        dict(iterations=600, depth=4, learning_rate=.03, l2_leaf_reg=10),
        dict(iterations=400, depth=5, learning_rate=.03, l2_leaf_reg=20)]
    if family == 'tabicl': return [dict(n_estimators=4, device='cpu')]
    raise ValueError('Unsupported family: ' + str(family))

def validate():
    if set(SETS) != {'simple_t', 'detailed_t', 'components'}: raise ValueError('Unexpected representations')
    for name, spec in SETS.items():
        cols = set(spec.columns)
        if 'race_ethnicity' in cols: raise ValueError('Race is forbidden')
        if {'outcome_m1', 'derived_m', 'patient_id'} & cols: raise ValueError('Outcome/identifier leakage')
        t = bool({'t_stage', 't_detailed'} & cols)
        components = bool({'breslow_mm', 'ulceration', 'breslow_missing'} & cols)
        if t == components: raise ValueError(name + ' must use exactly one pathology representation')
        if t and {'breslow_mm', 'ulceration', 'breslow_missing'} & cols: raise ValueError('Structural redundancy')
    return True

