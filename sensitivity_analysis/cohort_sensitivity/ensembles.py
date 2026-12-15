"""Portable candidate ensemble utility; not a complete manuscript reproduction.

Implements the established weighting rules with explicit input/method checks.
Call fit_blend only on training-side predictions. This utility cannot establish
the provenance of supplied predictions or remove model-selection bias.
No file access, downloads, calibration or implicit algorithm substitution.
"""
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

METHODS = (
    'Equal-weight blend', 'Expanded log-loss blend',
    'AP-targeted greedy blend', 'Regularized logistic stack',
)

def validated_matrix(predictions, members):
    matrix = np.asarray(predictions, dtype=float)
    labels = tuple(members)
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError('Predictions must be a nonempty rows-by-models matrix.')
    if len(labels) != matrix.shape[1] or len(set(labels)) != len(labels):
        raise ValueError('Supply one unique, ordered member name per column.')
    if not all(isinstance(name, str) and name for name in labels):
        raise ValueError('Member names must be nonempty strings.')
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError('Predictions must be finite probabilities in [0, 1].')
    return matrix, labels

def fit_blend(method, predictions, outcome, members):
    if method not in METHODS:
        raise ValueError(f'Unknown ensemble method: {method!r}')
    matrix, labels = validated_matrix(predictions, members)
    y = np.asarray(outcome)
    if y.ndim != 1 or len(y) != len(matrix) or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('Outcome must be an aligned binary vector containing both classes.')
    n = matrix.shape[1]
    result = {'method': method, 'members': labels, 'training_rows': len(y)}
    if method == 'Equal-weight blend':
        weights = np.ones(n) / n
    elif method == 'Expanded log-loss blend':
        solution = minimize(
            lambda w: log_loss(y, np.clip(matrix @ w, 1e-9, 1 - 1e-9), labels=[0, 1]),
            np.ones(n) / n, method='SLSQP', bounds=[(0, 1)] * n,
            constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}],
            options={'ftol': 1e-12, 'maxiter': 1000},
        )
        if not solution.success or not np.isfinite(solution.x).all():
            raise RuntimeError(f'Ensemble weight optimization failed: {solution.message}')
        weights = np.clip(solution.x, 0, 1)
        if weights.sum() <= 0:
            raise RuntimeError('Weight optimization produced no positive contribution.')
        weights /= weights.sum()
        result['optimizer_message'] = str(solution.message)
    elif method == 'AP-targeted greedy blend':
        total = np.zeros(len(y)); counts = np.zeros(n)
        best = -1.0; weights = None; trajectory = []
        for step in range(1, 21):
            scores = [average_precision_score(y, (total + matrix[:, j]) / step) for j in range(n)]
            j = int(np.argmax(scores)); total += matrix[:, j]; counts[j] += 1
            trajectory.append({'step': step, 'selected': labels[j], 'ap': float(scores[j])})
            if scores[j] > best:
                best = float(scores[j]); weights = counts.copy() / step
        result['trajectory'] = trajectory
    else:
        model = Pipeline([
            ('scale', StandardScaler()),
            ('lr', LogisticRegression(C=1., solver='newton-cholesky', max_iter=1000, tol=1e-9, class_weight=None)),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(logit(np.clip(matrix, 1e-6, 1-1e-6)), y)
        result.update(kind='logistic', model=model)
        return result
    if weights is None or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
        raise RuntimeError('Invalid ensemble weights.')
    result.update(kind='weights', weights=weights)
    return result

def predict_blend(bundle, predictions, members):
    matrix, labels = validated_matrix(predictions, members)
    if labels != bundle['members']:
        raise ValueError('Prediction member names/order differ from fitted weights.')
    if bundle['kind'] == 'weights':
        p = matrix @ bundle['weights']
    elif bundle['kind'] == 'logistic':
        p = bundle['model'].predict_proba(logit(np.clip(matrix, 1e-6, 1-1e-6)))[:, 1]
    else:
        raise ValueError('Unknown fitted ensemble representation.')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise RuntimeError('The ensemble produced invalid probabilities.')
    return p
