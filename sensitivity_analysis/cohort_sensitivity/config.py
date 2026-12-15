"""Frozen September 18 predictor encodings for aligned sensitivity analyses."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Predictors:
    numeric: tuple
    categorical: tuple

    @property
    def columns(self):
        return self.numeric + self.categorical


NUMERIC = ('age_years', 'diagnosis_year', 'breslow_mm', 'mitotic_rate_per_mm2')
CATEGORICAL = (
    'sex', 'site_group', 'histology_group', 'ulceration',
    'breslow_value_status', 'mitotic_value_status',
)

SETS = {
    'primary_with_race': Predictors(NUMERIC, CATEGORICAL + ('race_ethnicity',)),
    'known_race_with_race': Predictors(NUMERIC, CATEGORICAL + ('race_ethnicity',)),
    'c449_with_site': Predictors(NUMERIC, CATEGORICAL),
    'c449_without_site': Predictors(NUMERIC, tuple(x for x in CATEGORICAL if x != 'site_group')),
    'primary_without_year': Predictors(tuple(x for x in NUMERIC if x != 'diagnosis_year'), CATEGORICAL),
}

ANALYSES = {
    'race': ('primary_with_race',),
    'known-race': ('known_race_with_race',),
    'c449': ('c449_with_site', 'c449_without_site'),
    'no-year': ('primary_without_year',),
}

SEED = 20260949
OUTER_FOLDS = 5
INNER_FOLDS = 3
BOOTSTRAP_SEED = 20260995
BOOTSTRAP_DRAWS = 2000
BASE_MODELS = ('lr', 'spline_lr', 'ebm', 'random_forest', 'mlp', 'catboost', 'tabicl')
MAIN_MODELS = ('lr', 'ebm', 'mlp', 'ensemble')
DISPLAY = {
    'lr': 'Logistic regression',
    'spline_lr': 'Spline logistic regression',
    'ebm': 'Explainable boosting machine',
    'random_forest': 'Random forest',
    'mlp': 'Multilayer perceptron',
    'catboost': 'CatBoost',
    'tabicl': 'TabICLv2',
    'ensemble': 'Multilayer perceptron + CatBoost + TabICLv2 ensemble',
}
CHECKPOINT_SHA256 = 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
CHECKPOINT_NAME = 'tabicl-classifier-v2-20260212.ckpt'


def candidates(family):
    if family == 'lr':
        return [dict(C=1., knots=0)]
    if family == 'spline_lr':
        return [dict(C=.1, knots=3), dict(C=10., knots=3), dict(C=10., knots=5)]
    if family == 'ebm':
        return [{}]
    if family == 'random_forest':
        return [
            dict(n_estimators=400, max_depth=8, min_samples_leaf=20, max_features=.8),
            dict(n_estimators=400, max_depth=None, min_samples_leaf=50, max_features=.8),
            dict(n_estimators=400, max_depth=None, min_samples_leaf=100, max_features=1.),
        ]
    if family == 'mlp':
        return [
            dict(hidden_layer_sizes=[64], alpha=.01, epochs=80),
            dict(hidden_layer_sizes=[64, 32], alpha=.1, epochs=100),
            dict(hidden_layer_sizes=[128, 64], alpha=1., epochs=100),
        ]
    if family == 'catboost':
        return [
            dict(iterations=400, depth=3, learning_rate=.03, l2_leaf_reg=10),
            dict(iterations=600, depth=4, learning_rate=.03, l2_leaf_reg=10),
            dict(iterations=400, depth=5, learning_rate=.03, l2_leaf_reg=20),
        ]
    if family == 'tabicl':
        return [dict(n_estimators=4, device='cpu')]
    raise ValueError('Unsupported family: ' + str(family))


def fit_seed(fold, part):
    return SEED + 1000 + 20 * fold + part


def active_sets(analysis):
    try:
        return ANALYSES[analysis]
    except KeyError as exc:
        raise ValueError('Unknown sensitivity analysis: ' + str(analysis)) from exc


def validate_set(set_id):
    if set_id not in SETS:
        raise ValueError('Unknown predictor set')
    spec = SETS[set_id]
    forbidden = {'t_stage', 'outcome_m1', 'patient_id', 'exact_record_group'}
    if forbidden & set(spec.columns):
        raise ValueError('Forbidden component predictor')
    if len(spec.columns) != len(set(spec.columns)):
        raise ValueError('Duplicate predictor')
    return spec
