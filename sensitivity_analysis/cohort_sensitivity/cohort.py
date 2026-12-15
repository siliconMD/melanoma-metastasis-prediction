# Extracted from JID_Letter_V2_Audit_Data.py; original SHA256 06896aa130464d12f2103f6f5c535eddcdf6fe17f567d0b86f3a818b4ef2fa33
import numpy as np
import pandas as pd
from . import raw_cohort as cohort
from .validation import GROUP, exact_groups
from .eligibility import candidate_masks

VERSION = '2026-09-07-prepublication-audit-amendment-v1'

def format_valid(series, rule):
    s = series.astype('string').fillna('').str.strip()
    valid = s.isin(rule['labels']) | s.eq('')
    numeric = pd.to_numeric(s, errors='coerce')
    for lo, hi in rule['numeric_ranges']:
        valid |= numeric.between(lo, hi) & np.isclose(numeric * (10 if hi == 9.7 else 1), (numeric * (10 if hi == 9.7 else 1)).round(), equal_nan=False)
    return valid.fillna(False)

def prepare(raw, dictionary):
    data = cohort.prepare(raw).copy()
    required = ['age_outside_protocol', 'year_outside_protocol', 'histology_outside_protocol', 'site_outside_protocol', 'sequence_outside_protocol', 'breslow_invalid_raw', 'ulceration_invalid_raw', 'mitotic_invalid_raw']
    data['previous_exclusion_policy_eligible'] = data.analytic_eligible
    data['any_required_invalid_raw'] = data[required].any(axis=1)
    data['any_invalid_raw_value_legacy'] = data.any_invalid_raw_value
    data['any_invalid_raw_value'] = data.any_required_invalid_raw
    data['analytic_eligible'] = data.export_selection_eligible & ~data.any_required_invalid_raw & data.outcome_m1.notna()
    data['primary_component_model_eligible'] = data.analytic_eligible & data.component_complete
    data['primary_stage_model_eligible'] = data.analytic_eligible & data.stage_model_complete
    additions = {GROUP: exact_groups(raw)}
    profiles = []
    for i, col in enumerate(raw, 1):
        invalid = ~format_valid(raw[col], dictionary[col])
        if col in cohort.T_BY_ERA.values():
            invalid &= ~raw[col].eq('0')
        key = f'field_{i:02d}'
        additions[key + '_raw'] = raw[col].astype('string')
        additions[key + '_unresolved_format'] = invalid
        suspicious = raw[col].eq('1S') if col == 'Derived EOD 2018 Stage Group Recode (2018+)' else pd.Series(False, index=raw.index)
        additions[key + '_schema_review_required'] = suspicious
        additions[key + '_clean_label'] = raw[col].astype('string').mask(invalid | suspicious)
        profiles.append({'field_key': key, 'column': col, 'unresolved_format_n': int(invalid.sum()), 'schema_review_required_n': int(suspicious.sum()), 'validation_scope': dictionary[col]['validation'], 'clinical_use': 'Do not use raw/clean label as a model feature without field-specific derivation'})
    data = pd.concat([data, pd.DataFrame(additions, index=raw.index)], axis=1)
    data['any_export_format_unresolved'] = data.filter(regex='^field_\\d+_unresolved_format$').any(axis=1)
    for stage, parser in [('t', cohort.normalize_t), ('n', cohort.normalize_n), ('m', cohort.normalize_m)]:
        source = data[stage + '_raw_era_selected']
        missing = source.map(cohort.is_missing_label) | source.str.upper().isin(['MX', 'NX', 'TX', 'CX', 'PX'])
        data[stage + '_invalid_raw'] = source.map(parser).isna() & ~missing
    data['data_contract_version'] = VERSION
    data['exact_record_group_size'] = data.groupby(GROUP)[GROUP].transform('size')
    data['exact_record_extra'] = data.duplicated(GROUP)
    masks = candidate_masks(data)
    data['primary_cutaneous_eligible'] = data.analytic_eligible & masks['Same exclusions; C44.0-C44.8 only']
    return (data, pd.DataFrame(profiles))
