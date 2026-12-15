# Extracted from JID_Letter_V2_NonTemporal_Insights.py; original SHA256 f361e030ac212ab7a8944e4d9dcd1fcd1c9c948b5a4f94835043718b4c964cf6
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

METRICS = ['ap', 'auroc', 'brier', 'top5_sensitivity', 'top5_ppv', 'mean_risk']

def plan(y, p, ids):
    order = np.lexsort((ids, -p))
    score = p[order]
    ends = np.r_[np.flatnonzero(np.diff(score) != 0), len(score) - 1]
    return (order, ends, y[order], p[order])

def weighted_metrics(pl, w):
    order, ends, y, p = pl
    weights = w[order].astype(float)
    total = np.cumsum(weights)
    tp = np.cumsum(weights * y)
    positives = tp[-1]
    negatives = total[-1] - positives
    if positives == 0 or negatives == 0:
        return np.full(6, np.nan)
    tp_t = tp[ends]
    total_t = total[ends]
    fp_t = total_t - tp_t
    precision = np.divide(tp_t, total_t, out=np.zeros_like(tp_t), where=total_t > 0)
    ap = np.sum(np.diff(np.r_[0.0, tp_t]) * precision) / positives
    dtp = np.diff(np.r_[0.0, tp_t])
    dfp = np.diff(np.r_[0.0, fp_t])
    auc = np.sum(dtp * (negatives - fp_t + dfp / 2)) / (positives * negatives)
    k = np.ceil(total[-1] * 0.05)
    used = np.clip(k - (total - weights), 0, weights)
    captured = np.sum(used * y)
    return np.array([ap, auc, np.sum(weights * (y - p) ** 2) / total[-1], captured / positives, captured / k, np.sum(weights * p) / total[-1]])

def calibration(y, p):
    clipped = int(np.sum((p < 1e-08) | (p > 1 - 1e-08)))
    if np.ptp(p) < 1e-12 or len(np.unique(y)) < 2:
        return dict(calibration_status='Not estimable', calibration_intercept=np.nan, calibration_slope=np.nan, calibration_logit_clipped_n=clipped)
    p = np.clip(p, 1e-08, 1 - 1e-08)
    x = np.column_stack([np.ones(len(p)), np.log(p / (1 - p))])

    def fun(b):
        eta = x @ b
        return (np.mean(np.logaddexp(0, eta) - y * eta), x.T @ (expit(eta) - y) / len(y))
    r = minimize(fun, [0.0, 1.0], jac=True, method='BFGS', options=dict(gtol=1e-09, maxiter=500))
    ok = np.isfinite(r.x).all() and np.max(np.abs(fun(r.x)[1])) < 1e-06
    return dict(calibration_status='Descriptive pooled OOF diagnostic' if ok else 'Fit not accepted', calibration_logit_clipped_n=clipped, calibration_intercept=float(r.x[0]) if ok else np.nan, calibration_slope=float(r.x[1]) if ok else np.nan)

def select(p, ids, fraction):
    return np.lexsort((ids, -p))[:int(np.ceil(len(p) * fraction))]
