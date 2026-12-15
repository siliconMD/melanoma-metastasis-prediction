"""Independent alignment, selection, metric and contribution checks on a new run."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if not __package__:
    __package__ = Path(__file__).resolve().parent.name
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from . import config, validation
from .storage import check_run, read_json, write_json, digest


def same(actual, expected, tolerance=1e-12):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)


def verify(run_path, partial=False):
    root, manifest = check_run(run_path)
    d = pd.read_csv(root / 'cohort.csv.gz', low_memory=False)
    meta = pd.read_csv(root / 'folds.csv.gz', float_precision='round_trip')
    if len(d) != manifest['n'] or int(d.outcome_m1.sum()) != manifest['events']:
        raise ValueError('Unexpected primary population')
    if not d.source_row_index.is_unique or not meta.source_row_index.is_unique:
        raise ValueError('Repeated source-row identifier')
    for field in ['source_row_index', 'exact_record_group', 'outcome_m1']:
        np.testing.assert_array_equal(d[field], meta[field])
    if meta.groupby('exact_record_group').outer_fold.nunique().max() != 1:
        raise ValueError('Exact-record group split between outer folds')
    checked = []
    for job in manifest['jobs']:
        ident = job['id']
        if not (root / (ident + '.json')).exists():
            if partial:
                continue
            raise ValueError('Unfinished job: ' + ident)
        log = read_json(root / (ident + '.json'))
        if log['status'] != 'complete' or log['job'] != job:
            raise ValueError('Completion record mismatch: ' + ident)
        for suffix, key in [('.npz', 'prediction_sha256'), ('.pkl.gz', 'model_sha256')]:
            if digest(root / (ident + suffix)) != log[key]:
                raise ValueError('Changed artifact: ' + ident + suffix)
        train = np.flatnonzero(meta.outer_fold.to_numpy(int) != job['fold'])
        query = np.flatnonzero(meta.outer_fold.to_numpy(int) == job['fold'])
        if set(d.iloc[train][validation.GROUP]) & set(d.iloc[query][validation.GROUP]):
            raise ValueError('Outer exact-record-group overlap')
        np.testing.assert_array_equal(meta.iloc[query].outer_fold, job['fold'])
        with np.load(root / (ident + '.npz')) as z:
            np.testing.assert_array_equal(z['source_rows'], d.iloc[query].source_row_index)
            prob = z['probabilities'].copy()
            if prob.shape != (len(query),) or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
                raise ValueError('Invalid outer prediction: ' + ident)
            if job['family'] in ('spline_lr', 'random_forest', 'mlp', 'catboost', 'tabicl'):
                np.testing.assert_array_equal(z['inner_source_rows'], d.iloc[train].source_row_index)
                inner = validation.splits(d.iloc[train], 3, config.SEED + 100 + job['fold'])
                params = config.candidates(job['family'])
                if len(log['candidates']) != len(params):
                    raise ValueError('Candidate-grid size changed')
                for index, candidate in enumerate(log['candidates']):
                    if candidate['parameters'] != params[index]:
                        raise ValueError('Candidate parameters changed')
                    path = root / (ident + f'.candidate{index}.npz')
                    if digest(path) != candidate['prediction_sha256']:
                        raise ValueError('Candidate prediction integrity failure')
                    with np.load(path) as cache:
                        np.testing.assert_array_equal(cache['source_rows'], d.iloc[train].source_row_index)
                        inside = cache['probabilities']
                        scores = [average_precision_score(d.iloc[train].iloc[b].outcome_m1, inside[b]) for _, b in inner]
                        same(scores, candidate['inner_ap'])
                        same(np.mean(scores), candidate['mean_inner_ap'])
                        if index == log['selected_candidate']:
                            np.testing.assert_array_equal(z['inner_oof'], inside)
                if job['family'] != 'tabicl':
                    expected = max(range(len(params)), key=lambda j: log['candidates'][j]['mean_inner_ap'])
                    if log['selected_candidate'] != expected or log['selected_parameters'] != params[expected]:
                        raise ValueError('Selection did not follow training-side criterion')
            elif log['selected_candidate'] != 0 or log['selected_parameters'] != config.candidates(job['family'])[0]:
                raise ValueError('Fixed comparator parameters changed')
        checked.append(ident)
    result = dict(status='partial_verified' if partial else 'verified',
                  completed_jobs=len(checked), expected_jobs=len(manifest['jobs']),
                  cohort_sha256=digest(root / 'cohort.csv.gz'),
                  manifest_sha256=digest(root / 'manifest.json'),
                  exact_record_groups=int(meta.exact_record_group.nunique()),
                  outer_group_overlap=False, training_side_configuration_selection_verified=True)
    if not partial:
        assembly = read_json(root / 'assembly.json')
        for name, key in [('predictions.csv.gz', 'predictions_sha256'), ('weights.json', 'weights_sha256')]:
            if digest(root / name) != assembly[key]:
                raise ValueError('Changed assembled output')
        pred = pd.read_csv(root / 'predictions.csv.gz', float_precision='round_trip')
        pd.testing.assert_frame_equal(pred[list(meta)], meta, check_exact=True)
        weights = read_json(root / 'weights.json')
        active_sets=manifest['active_sets']
        expected_contribution_records = len(active_sets) * config.OUTER_FOLDS
        if len(weights) != expected_contribution_records:
            raise ValueError(f'Expected {expected_contribution_records} fold/set contribution records')
        weight_keys = {(x['set_id'], x['outer_fold']) for x in weights}
        if weight_keys != {(s, k) for s in active_sets for k in range(5)}:
            raise ValueError('Missing or duplicate contribution record')
        for entry in weights:
            if entry['members'] != ['mlp', 'catboost', 'tabicl']:
                raise ValueError('Ensemble member order changed')
            w = np.asarray(entry['weights'])
            if w.shape != (3,) or np.min(w) < -1e-12:
                raise ValueError('Invalid ensemble weights')
            same(w.sum(), 1.)
            s = pred.loc[pred.outer_fold.eq(entry['outer_fold'])]
            matrix = s[[entry['set_id'] + ' | ' + name for name in entry['members']]].to_numpy()
            same(matrix @ w, s[entry['set_id'] + ' | ensemble'])
        reported = pd.read_csv(root / 'fold_results.csv')
        expected_metric_rows = len(active_sets) * len(config.MAIN_MODELS) * config.OUTER_FOLDS
        if len(reported) != expected_metric_rows:
            raise ValueError(f'Expected {expected_metric_rows} main fold result rows')
        for sid in active_sets:
            for name in config.MAIN_MODELS:
                for k in range(5):
                    s = pred.loc[pred.outer_fold.eq(k)]
                    y, q = s.outcome_m1.to_numpy(int), s[sid + ' | ' + name].to_numpy()
                    top = np.lexsort((s.source_row_index.to_numpy(), -q))[:int(np.ceil(.05 * len(q)))]
                    expected = [average_precision_score(y, q), roc_auc_score(y, q), brier_score_loss(y, q),
                                y[top].sum() / y.sum(), y[top].mean(), q.mean()]
                    rows = reported.loc[reported.set_id.eq(sid) & reported.model.eq(config.DISPLAY[name]) & reported.fold.eq(k)]
                    if len(rows) != 1:
                        raise ValueError('Missing or duplicate reported metric row')
                    same(rows[['ap', 'auroc', 'brier', 'top5_sensitivity', 'top5_ppv', 'mean_risk']].iloc[0], expected)
        result.update(main_fold_metric_rows_verified=expected_metric_rows, ensemble_reconstruction_records=expected_contribution_records,
                      predictions_sha256=assembly['predictions_sha256'],
                      publication_ready=False,
                      remaining='Historical supplementary coverage, paired refinement, source/privacy/license gates are separate.')
    write_json(root / ('partial_verification.json' if partial else 'independent_verification.json'), result)
    print(result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    verify(args.run, args.partial)
