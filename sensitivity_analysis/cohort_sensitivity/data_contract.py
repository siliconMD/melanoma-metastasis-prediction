# Extracted from JID_Letter_V2_Data_Contract.py; original SHA256 7dd7bd2dbcef7b25422f51611491c1ec43a27fc0007ea44a1ecc7828fd1c70fe
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

VERSION = '2026-09-07-demographic-amendment-v1'
RAW_SHA256 = '4f0cf83f16ea2bfa982081a6e4789f9f85e795f1e2218891fbd05547d69097e6'
MELANOMA_HISTOLOGIES = frozenset({'8720', '8721', '8722', '8723', '8726', '8727', '8728', '8730', '8740', '8741', '8742', '8743', '8744', '8745', '8746', '8761', '8770', '8771', '8772', '8773', '8774', '8780', '8790'})
RACE_ETHNICITY = frozenset({'Non-Hispanic White', 'Non-Hispanic Black', 'Non-Hispanic American Indian/Alaska Native', 'Non-Hispanic Asian or Pacific Islander', 'Hispanic (All Races)', 'Non-Hispanic Unknown Race'})
ZERO = '0 mitoses per square mm; Mitoses absent; No mitoses present'
LESS_ONE = 'Stated as "less than 1 mitosis/square mm"; Stated as "nonmitogenic"'
AT_LEAST_ONE = 'Stated as "at least 1 mitosis/square mm"; Stated as "mitogenic"'
TOP_CODE = '11 or more mitoses/square mm'
MITOTIC_MISSING_LABELS = frozenset({'', 'Blank(s)', 'Not documented; Not assessed or unknown if assessed', 'Mitotic rate described with denominator other than square millimeter (mm)', 'Test ordered, results not in chart', 'Not applicable: Information not collected for this case', 'Not available (IL 2018+)', 'Not available (TX 2010-2011 and 2016-2021)'})
MITOTIC_GROUPS = ['0', 'positive_to_3', '4_to_7', '8_or_more', 'less_than_1_qualitative', 'at_least_1_qualitative']

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def melanoma_eligible(series):
    fields = series.astype('string').str.extract('^(\\d{4})/([0-9])(?::|$)')
    return (fields[0].isin(MELANOMA_HISTOLOGIES) & fields[1].eq('3')).fillna(False)

def eligibility_flags(raw):
    age_text = raw['Age recode with single ages and 90+'].astype('string')
    ages = pd.to_numeric(age_text.str.extract('^(\\d{1,2})(?:\\+)? years$', expand=False), errors='coerce')
    year = pd.to_numeric(raw['Year of diagnosis'], errors='coerce')
    site = raw['Primary Site - labeled'].astype('string')
    result = pd.DataFrame(index=raw.index)
    result['age_outside_protocol'] = ~ages.between(20, 90).fillna(False)
    result['year_outside_protocol'] = ~(year.between(2010, 2022) & year.eq(year.round())).fillna(False)
    result['histology_outside_protocol'] = ~melanoma_eligible(raw['ICD-O-3 Hist/behav'])
    result['site_outside_protocol'] = ~site.str.match('^C44\\.[0-9](?:-|$)', na=False)
    result['sequence_outside_protocol'] = ~raw['Sequence number'].eq('One primary only').fillna(False)
    result['export_selection_eligible'] = ~result.any(axis=1)
    return result

def clean_category(series, allowed):
    """Keep documented unknowns; normalize invalid/blank derived values to Missing."""
    s = series.astype('string')
    valid = s.isin(allowed)
    expected_missing = s.isna() | s.isin(['', 'Unknown', 'Blank(s)', 'Missing'])
    return (s.where(valid, 'Missing'), ~valid & ~expected_missing)

def demographic_fields(raw):
    """Author-approved handling of the existing export; never overwrite raw fields.

    Reconstruction uses recorded component fields, not an interpretation of 12.
    Flags/provenance are audit metadata, not additional prediction features.
    """
    out = pd.DataFrame(index=raw.index)
    out['sex_raw'] = raw['Sex'].astype('string')
    out['sex'], out['sex_invalid_raw'] = clean_category(out.sex_raw, {'Male', 'Female'})
    out['sex_unresolved_source_code'] = out.sex_invalid_raw
    out['sex_source_status'] = pd.Series('Recorded', index=raw.index, dtype='string')
    out.loc[out.sex.eq('Missing'), 'sex_source_status'] = 'Missing in source'
    out.loc[out.sex_invalid_raw, 'sex_source_status'] = 'Unresolved source code'
    out['race_ethnicity_raw'] = raw['Race and origin recode (NHW, NHB, NHAIAN, NHAPI, Hispanic)'].astype('string')
    out['race_ethnicity'], out['race_ethnicity_invalid_raw'] = clean_category(out.race_ethnicity_raw, RACE_ETHNICITY)
    reconstruct = (out.race_ethnicity_raw.eq('12') & raw['Race recode (White, Black, Other)'].eq('White') & raw['Origin recode NHIA (Hispanic, Non-Hisp)'].eq('Non-Spanish-Hispanic-Latino')).fillna(False)
    out['race_ethnicity_reconstructed'] = reconstruct
    out.loc[reconstruct, 'race_ethnicity'] = 'Non-Hispanic White'
    out['race_ethnicity_unresolved_source_code'] = out.race_ethnicity_invalid_raw & ~reconstruct
    out['race_ethnicity_source'] = pd.Series('Recorded combined race/origin', index=raw.index, dtype='string')
    out.loc[out.race_ethnicity.eq('Missing'), 'race_ethnicity_source'] = 'Missing in source'
    out.loc[out.race_ethnicity_unresolved_source_code, 'race_ethnicity_source'] = 'Unresolved source code'
    out.loc[reconstruct, 'race_ethnicity_source'] = 'Reconstructed from separate White and non-Hispanic fields'
    return out

def mitotic_fields(series):
    """Exact numeric field plus nominal status; interval/top-coded values are not exact.

    'missing' means no interpretable per-mm² rate/category, not absent exact number.
    Thus qualitative and >=11 records stay in documented-pathology cohorts.
    """
    s = series.astype('string').fillna('')
    parsed = pd.to_numeric(s, errors='coerce')
    exact = parsed.between(0, 10) & parsed.eq(parsed.round())
    numeric = parsed.where(exact).astype(float)
    numeric.loc[s.eq(ZERO)] = 0.0
    status = pd.Series('Missing', index=s.index, dtype='string')
    status.loc[numeric.notna()] = 'Exact numeric'
    status.loc[s.eq(LESS_ONE)] = 'Less than 1 (qualitative)'
    status.loc[s.eq(AT_LEAST_ONE)] = 'At least 1 (qualitative)'
    status.loc[s.eq(TOP_CODE)] = '11 or more (top-coded)'
    missing_label = s.isin(MITOTIC_MISSING_LABELS)
    invalid = status.eq('Missing') & ~missing_label
    result = pd.DataFrame(index=s.index)
    result['mitotic_rate_per_mm2'] = numeric
    result['mitotic_value_status'] = status
    result['mitotic_missing'] = status.eq('Missing')
    result['mitotic_numeric_missing'] = numeric.isna()
    result['mitotic_invalid_raw'] = invalid
    result['mitotic_qualitative_code'] = s.isin([LESS_ONE, AT_LEAST_ONE])
    result['mitotic_topcoded_11_plus'] = s.eq(TOP_CODE)
    return result

def mitotic_groups(data):
    if 'mitotic_value_status' not in data:
        raise ValueError('Unsupported legacy mitotic schema; rebuild from the documented raw export.')
    m = pd.to_numeric(data['mitotic_rate_per_mm2'], errors='coerce')
    status = data['mitotic_value_status']
    group = pd.Series(pd.NA, index=data.index, dtype='string')
    exact = status.eq('Exact numeric')
    group.loc[exact & m.eq(0)] = '0'
    group.loc[exact & m.between(1, 3)] = 'positive_to_3'
    group.loc[exact & m.between(4, 7)] = '4_to_7'
    group.loc[exact & m.between(8, 10) | status.eq('11 or more (top-coded)')] = '8_or_more'
    group.loc[status.eq('Less than 1 (qualitative)')] = 'less_than_1_qualitative'
    group.loc[status.eq('At least 1 (qualitative)')] = 'at_least_1_qualitative'
    return pd.Series(pd.Categorical(group, categories=MITOTIC_GROUPS), index=data.index)
