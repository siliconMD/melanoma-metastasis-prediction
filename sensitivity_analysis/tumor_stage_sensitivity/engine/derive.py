"""Derive simple and era-aware detailed categorical T variables without ordinality."""
import pandas as pd

VALID_FULL = {'T1','T1a','T1b','T2','T2a','T2b','T3','T3a','T3b','T4','T4a','T4b','TX'}
DETAILED_LEVELS = (
    '2010_2017_T1a','2010_2017_T1b','2018_2022_T1a','2018_2022_T1b',
    'T1_subcategory_unspecified','T2a','T2b','T2_subcategory_unspecified',
    'T3a','T3b','T3_subcategory_unspecified','T4a','T4b','T4_subcategory_unspecified','TX_Unknown')

def add_t_categories(data):
    d = data.copy()
    raw = d['t_full'].astype('string').fillna('TX')
    unexpected = set(raw.unique()) - VALID_FULL
    if unexpected: raise ValueError('Unexpected detailed T values: ' + repr(sorted(unexpected)))
    d['t_stage'] = raw.str.extract(r'^(T[1-4])', expand=False).fillna('TX').astype(object)
    detailed = raw.astype(object).copy()
    for c in ('T1','T2','T3','T4'): detailed.loc[raw.eq(c)] = c + '_subcategory_unspecified'
    detailed.loc[raw.eq('TX')] = 'TX_Unknown'
    # AJCC edition changes can alter the meaning of T1a/T1b, so retain era explicitly.
    for c in ('T1a','T1b'):
        detailed.loc[raw.eq(c) & d.diagnosis_year.lt(2018)] = '2010_2017_' + c
        detailed.loc[raw.eq(c) & d.diagnosis_year.ge(2018)] = '2018_2022_' + c
    if set(detailed.unique()) - set(DETAILED_LEVELS): raise ValueError('Unmapped detailed T categories')
    d['t_detailed'] = detailed
    return d

