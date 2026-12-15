# Extracted from JID_Letter_V2_Group_Validation.py; original SHA256 bf4dffa9317696ac6638ed8cd2e5e09a540c0d992449a02661557361145162e4
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

GROUP = 'exact_record_group'

def exact_groups(raw):
    if not (raw.index.is_unique and raw.columns.is_unique):
        raise ValueError('Scientific input validation failed')
    values = [json.dumps(list(r), ensure_ascii=False, separators=(',', ':')) for r in raw.astype(str).itertuples(index=False, name=None)]
    digests = [hashlib.sha256(v.encode('utf-8')).hexdigest() for v in values]
    check = pd.DataFrame({'digest': digests, 'record': values})
    if not check.groupby('digest').record.nunique().max() == 1:
        raise ValueError('Scientific input validation failed')
    return pd.Series(digests, index=raw.index, name=GROUP)

def group_info(data):
    if not (GROUP in data and data[GROUP].notna().all()):
        raise ValueError('Missing exact-record metadata')
    codes, uniques = pd.factorize(data[GROUP], sort=True)
    y = data.outcome_m1.to_numpy(int)
    labels = np.zeros(len(uniques), dtype=int)
    for label in [0, 1]:
        labels[np.unique(codes[y == label])] = label
    if not np.array_equal(labels[codes], y):
        raise ValueError('An exact-record group has conflicting outcomes')
    return (codes, labels)

def splits(data, n_splits, seed):
    group_info(data)
    result = list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(data, data.outcome_m1.astype(int), data[GROUP]))
    covered = []
    for i, j in result:
        if not not set(data.iloc[i][GROUP]) & set(data.iloc[j][GROUP]):
            raise ValueError('Scientific input validation failed')
        if not data.iloc[i].outcome_m1.nunique() == data.iloc[j].outcome_m1.nunique() == 2:
            raise ValueError('Scientific input validation failed')
        covered.extend(j)
    if not sorted(covered) == list(range(len(data))):
        raise ValueError('Scientific input validation failed')
    return result

def ebm_bags(data, outer_bags, validation_size, seed):
    """interpret 0.7.8 expects samples x bags; +1 training, -1 validation.

    Equal record weights: no class balancing or oversampling. Sampling groups
    stratified by outcome approximates the requested validation fraction.
    """
    codes, labels = group_info(data)
    bags = np.ones((len(data), outer_bags), dtype=np.int8)
    if validation_size == 0:
        return bags
    generator = StratifiedShuffleSplit(outer_bags, test_size=validation_size, random_state=seed)
    for k, (_, validation) in enumerate(generator.split(np.zeros(len(labels)), labels)):
        bags[np.isin(codes, validation), k] = -1
        if not set(bags[:, k]) == {-1, 1}:
            raise ValueError('Scientific input validation failed')
    return bags

def fit_ebm(model, x, data, seed):
    params = model['model'].get_params()
    bags = ebm_bags(data, params['outer_bags'], params['validation_size'], seed)
    model.fit(x, data.outcome_m1.astype(int), model__bags=bags)
    return model

def bootstrap_sampler(data, stratified=False):
    codes, labels = group_info(data)
    order = np.argsort(codes, kind='stable')
    boundaries = np.r_[0, np.cumsum(np.bincount(codes))]
    members = [order[boundaries[i]:boundaries[i + 1]] for i in range(len(labels))]
    pos, neg = (np.flatnonzero(labels == 1), np.flatnonzero(labels == 0))

    def draw(rng):
        groups = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] if stratified else rng.integers(0, len(labels), len(labels))
        return np.concatenate([members[i] for i in groups])
    return draw
