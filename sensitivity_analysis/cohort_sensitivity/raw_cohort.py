import re
import numpy as np
import pandas as pd
from .data_contract import VERSION, eligibility_flags, melanoma_eligible, demographic_fields, mitotic_fields
SUMMARY_STAGE = 'Combined Summary Stage with Expanded Regional Codes (2004+)'
YEAR = 'Year of diagnosis'
AGE = 'Age recode with single ages and 90+'
PATIENT_ID = 'Patient ID'
T_BY_ERA = {'2010-2015': 'Derived AJCC T, 7th ed (2010-2015)', '2016-2017': 'Derived SEER Combined T (2016-2017)', '2018-2022': 'Derived EOD 2018 T Recode (2018+)'}
N_BY_ERA = {'2010-2015': 'Derived AJCC N, 7th ed (2010-2015)', '2016-2017': 'Derived SEER Combined N (2016-2017)', '2018-2022': 'Derived EOD 2018 N Recode (2018+)'}
M_BY_ERA = {'2010-2015': 'Derived AJCC M, 7th ed (2010-2015)', '2016-2017': 'Derived SEER Combined M (2016-2017)', '2018-2022': 'Derived EOD 2018 M Recode (2018+)'}
STAGE_GROUP_BY_ERA = {'2010-2015': 'Derived AJCC Stage Group, 7th ed (2010-2015)', '2016-2017': 'Derived SEER Cmb Stg Grp (2016-2017)', '2018-2022': 'Derived EOD 2018 Stage Group Recode (2018+)'}
PATHOLOGY_RAW = {'breslow': 'Breslow Thickness Recode (2010+)', 'ulceration': 'Ulceration Recode (2010+)', 'mitotic': 'Mitotic Rate Melanoma Recode (2010+)'}
MET_SITE_COLUMNS = {'bone': 'SEER Combined Mets at DX-bone (2010+)', 'brain': 'SEER Combined Mets at DX-brain (2010+)', 'liver': 'SEER Combined Mets at DX-liver (2010+)', 'lung': 'SEER Combined Mets at DX-lung (2010+)', 'distant_ln': 'Mets at DX-Distant LN (2016+)', 'other': 'Mets at DX-Other (2016+)'}

def era_for_year(year):
    if 2010 <= year <= 2015:
        return '2010-2015'
    if 2016 <= year <= 2017:
        return '2016-2017'
    if 2018 <= year <= 2022:
        return '2018-2022'
    raise ValueError('Unexpected diagnosis year: %r' % year)

def select_era_value(raw, mapping, years):
    values = []
    for idx, year in years.items():
        era = era_for_year(int(year))
        values.append(raw.at[idx, mapping[era]])
    return pd.Series(values, index=raw.index, dtype='string')

def is_missing_label(value):
    return str(value).strip().lower() in {'', 'blank(s)', 'unknown', 'not applicable', 'n/a', '88', '99'}

def normalize_t(value):
    raw_value = str(value).strip()
    if is_missing_label(raw_value):
        return pd.NA
    normalized = re.sub('^[cp]', '', raw_value, flags=re.IGNORECASE).upper()
    if not normalized.startswith('T'):
        normalized = 'T' + normalized
    normalized = re.sub('NOS$', '', normalized)
    if normalized in {'TX', 'TIS'}:
        return normalized
    match = re.fullmatch('(T[0-4])([AB])?', normalized)
    if not match:
        return pd.NA
    return match.group(1) + (match.group(2).lower() if match.group(2) else '')

def major_t(value):
    if pd.isna(value):
        return pd.NA
    match = re.match('^(T[1-4])', str(value))
    return match.group(1) if match else pd.NA

def normalize_n(value):
    raw_value = str(value).strip()
    if is_missing_label(raw_value):
        return pd.NA
    normalized = re.sub('^[cp]', '', raw_value, flags=re.IGNORECASE).upper()
    if not normalized.startswith('N'):
        normalized = 'N' + normalized
    normalized = re.sub('NOS$', '', normalized)
    if normalized == 'NX':
        return normalized
    match = re.fullmatch('(N[0-3])([A-C])?', normalized)
    if not match:
        return pd.NA
    return match.group(1) + (match.group(2).lower() if match.group(2) else '')

def major_n(value):
    if pd.isna(value):
        return pd.NA
    match = re.match('^(N[0-3])', str(value))
    return match.group(1) if match else pd.NA

def normalize_m(value):
    raw_value = str(value).strip()
    if is_missing_label(raw_value):
        return pd.NA
    normalized = re.sub('^[cp]', '', raw_value, flags=re.IGNORECASE).upper()
    if not normalized.startswith('M'):
        normalized = 'M' + normalized
    if re.fullmatch('M0(?:NOS)?', normalized):
        return 'M0'
    if re.fullmatch('M1(?:NOS|[A-D](?:\\([01]\\))?)?', normalized):
        return 'M1'
    return pd.NA

def parse_breslow(series):
    special = {'Greater than 0.0 and less than or equal to 0.1': 0.1, '9.8 millimeters or larger': 9.8}
    numeric = pd.to_numeric(series.replace(special), errors='coerce')
    recognized_missing = series.isna() | series.isin({'', 'Blank(s)', 'No mass/tumor found', 'Unknown/Indeterminate/Not assessed; In situ; Microinvasion/microscopic foci only', 'Not applicable: Information not collected for this case', 'Not available (TX 2010-2011 and 2016-2021)'})
    invalid = numeric.notna() & ((numeric <= 0) | (numeric > 9.8)) | numeric.isna() & ~recognized_missing
    numeric = numeric.mask(invalid)
    no_tumor = series.eq('No mass/tumor found')
    missing = numeric.isna()
    status = pd.Series('Unknown/not assessed', index=series.index, dtype='string')
    exact_numeric = pd.to_numeric(series, errors='coerce').between(0.1, 9.7)
    status.loc[exact_numeric] = 'Exact numeric'
    status.loc[series.eq('Greater than 0.0 and less than or equal to 0.1')] = '≤0.1 mm (interval-coded)'
    status.loc[series.eq('9.8 millimeters or larger')] = '≥9.8 mm (top-coded)'
    status.loc[no_tumor] = 'No tumor found'
    status.loc[invalid] = 'Invalid source value'
    return (numeric.astype(float), missing, invalid, no_tumor, status)

def parse_ulceration(series):
    mapped = series.map({'Ulceration not identified/not present': 'Absent', 'Ulceration present': 'Present'}).astype('string')
    invalid = ~series.isin({'Ulceration not identified/not present', 'Ulceration present', 'Not documented/assessed; No mention in path report; Pathologist cant determine'})
    mapped = mapped.fillna('Unknown')
    return (mapped, mapped.eq('Unknown'), invalid)

def parse_mitotic(series):
    fields = mitotic_fields(series)
    return tuple((fields[c] for c in ['mitotic_rate_per_mm2', 'mitotic_missing', 'mitotic_invalid_raw', 'mitotic_qualitative_code', 'mitotic_topcoded_11_plus']))

def parse_met_site(series, kind, years):
    if kind in {'bone', 'brain', 'liver', 'lung'}:
        mapped = series.map({'No': 0, 'Yes': 1})
        expected_missing = series.isin({'Unknown', 'N/A', ''})
    elif kind == 'distant_ln':
        mapped = series.map({'None; no lymph node metastases': 0, 'Yes; distant lymph node metastases': 1})
        expected_missing = series.isin({'Unknown', 'Blank(s)', ''})
    else:
        mapped = series.map({'None; no other metastases': 0, 'Yes; distant mets in known site(s) other than bone, brain, liver, lung, dist LN': 1, 'generalized metastases such as carinomatosis': 1})
        expected_missing = series.isin({'Unknown', 'Blank(s)', ''})
    invalid = mapped.isna() & ~expected_missing
    if kind in {'distant_ln', 'other'}:
        mapped = mapped.mask(years < 2016)
    return (mapped.astype('Int64'), invalid)

def site_group(series):
    code = series.str.extract('^(C44\\.\\d)', expand=False)
    return code.map({'C44.0': 'Head and neck', 'C44.1': 'Head and neck', 'C44.2': 'Head and neck', 'C44.3': 'Head and neck', 'C44.4': 'Head and neck', 'C44.5': 'Trunk', 'C44.6': 'Upper limb and shoulder', 'C44.7': 'Lower limb and hip', 'C44.8': 'Overlapping skin', 'C44.9': 'Unspecified skin site'}).astype('string')

def histology_group(series):
    code = series.str.extract('^(\\d{4})', expand=False)
    return code.map({'8720': 'Melanoma NOS', '8721': 'Nodular melanoma', '8742': 'Lentigo maligna melanoma', '8743': 'Superficial spreading melanoma', '8744': 'Acral lentiginous melanoma', '8745': 'Desmoplastic melanoma'}).fillna('Other rare melanoma').where(melanoma_eligible(series), 'Ineligible histology').astype('string')

def surgery_status(reason, code):
    result = pd.Series('Unknown', index=reason.index, dtype='string')
    result.loc[reason.eq('Surgery performed')] = 'Performed'
    no_surgery = reason.str.startswith('Not recommended', na=False) | reason.str.startswith('Not performed', na=False) | reason.str.startswith('Recommended but not performed', na=False)
    result.loc[no_surgery] = 'Not performed'
    code_numeric = pd.to_numeric(code, errors='coerce')
    code_status = pd.Series('Unknown', index=code.index, dtype='string')
    code_status.loc[code_numeric.eq(0)] = 'Not performed'
    code_status.loc[code_numeric.gt(0) & ~code_numeric.eq(99)] = 'Performed'
    conflict = result.isin(['Performed', 'Not performed']) & code_status.isin(['Performed', 'Not performed']) & result.ne(code_status)
    return (result, code_status, conflict)

def missingness_summary(data):
    definitions = {'Adult age eligibility': ~data['adult_eligible'], 'Breslow thickness': data['breslow_missing'], 'Ulceration': data['ulceration_missing'], 'Mitotic rate': data['mitotic_missing'], 'Any component pathology': ~data['component_complete'], 'T1-T4 category': ~data['t_valid'], 'Harmonized M outcome': data['outcome_m1'].isna(), 'Combined Summary Stage outcome': data['outcome_summary_distant'].isna()}
    rows = []
    for variable, missing in definitions.items():
        rows.append({'variable': variable, 'n_total': len(data), 'n_missing': int(missing.sum()), 'percent_missing': float(100 * missing.mean()), 'n_observed': int((~missing).sum())})
    return pd.DataFrame(rows)

def missingness_patterns(data):
    pattern = pd.Series(np.where(data['breslow_missing'], 'B', '-'), index=data.index) + pd.Series(np.where(data['ulceration_missing'], 'U', '-'), index=data.index) + pd.Series(np.where(data['mitotic_missing'], 'M', '-'), index=data.index)
    labels = {'---': 'Complete components', 'B--': 'Breslow only missing', '-U-': 'Ulceration only missing', '--M': 'Mitotic rate only missing', 'BU-': 'Breslow and ulceration missing', 'B-M': 'Breslow and mitotic rate missing', '-UM': 'Ulceration and mitotic rate missing', 'BUM': 'All three components missing'}
    work = data.assign(missing_pattern=pattern)
    rows = []
    for key, group in work.groupby('missing_pattern', dropna=False):
        known_m = group['outcome_m1'].notna()
        events = int(group.loc[known_m, 'outcome_m1'].sum())
        rows.append({'missing_pattern': key, 'description': labels.get(key, key), 'n': len(group), 'n_m_known': int(known_m.sum()), 'm1_events': events, 'm1_percent_among_known': float(100 * events / known_m.sum()) if known_m.any() else np.nan})
    return pd.DataFrame(rows).sort_values(['n'], ascending=False)

def outcome_concordance(data):
    m_label = data['m_stage'].fillna('M missing')
    summary_label = data['summary_outcome_label']
    table = pd.crosstab(summary_label, m_label, dropna=False)
    table = table.reindex(index=['Distant', 'Nondistant', 'Unknown'], fill_value=0)
    table = table.reindex(columns=['M0', 'M1', 'M missing'], fill_value=0)
    return table.rename_axis('summary_stage_outcome').reset_index()

def continuous_smd(included, excluded):
    included = pd.to_numeric(included, errors='coerce').dropna()
    excluded = pd.to_numeric(excluded, errors='coerce').dropna()
    pooled = np.sqrt((included.var(ddof=1) + excluded.var(ddof=1)) / 2)
    if not np.isfinite(pooled) or pooled == 0:
        return np.nan
    return float((included.mean() - excluded.mean()) / pooled)

def binary_smd(p_included, p_excluded):
    pooled = np.sqrt((p_included * (1 - p_included) + p_excluded * (1 - p_excluded)) / 2)
    if not np.isfinite(pooled) or pooled == 0:
        return np.nan
    return float((p_included - p_excluded) / pooled)

def prepare(raw):
    years = pd.to_numeric(raw[YEAR], errors='raise').astype(int)
    era = years.map(era_for_year)
    data = pd.DataFrame(index=raw.index)
    data.index.name = 'source_row_index'
    data['patient_id'] = raw[PATIENT_ID].astype('string')
    data['diagnosis_year'] = years
    data['coding_era'] = era
    data['age_years'] = pd.to_numeric(raw[AGE].str.extract('(\\d+)', expand=False), errors='coerce')
    data['age_90_plus'] = raw[AGE].eq('90+ years')
    flags = eligibility_flags(raw)
    for col in flags:
        data[col] = flags[col]
    data['adult_eligible'] = ~data['age_outside_protocol']
    for column, values in demographic_fields(raw).items():
        data[column] = values
    data['race'] = raw['Race recode (White, Black, Other)'].astype('string')
    data['ethnicity'] = raw['Origin recode NHIA (Hispanic, Non-Hisp)'].astype('string')
    data['marital_status'] = raw['Marital status at diagnosis'].astype('string')
    data['income_category'] = raw['Median household income inflation adj to 2023'].astype('string')
    data['rural_urban'] = raw['Rural-Urban Continuum Code'].astype('string')
    data['primary_site'] = raw['Primary Site - labeled'].astype('string')
    data['site_group'] = site_group(data['primary_site'])
    data['laterality'] = raw['Laterality'].astype('string')
    data['histology'] = raw['ICD-O-3 Hist/behav'].astype('string')
    data['histology_group'] = histology_group(data['histology'])
    breslow, bmiss, binvalid, no_tumor, bstatus = parse_breslow(raw[PATHOLOGY_RAW['breslow']])
    ulceration, umiss, uinvalid = parse_ulceration(raw[PATHOLOGY_RAW['ulceration']])
    mitotic, mmiss, minvalid, mqualitative, mtopcoded = parse_mitotic(raw[PATHOLOGY_RAW['mitotic']])
    data['breslow_mm'] = breslow
    data['breslow_missing'] = bmiss
    data['breslow_invalid_raw'] = binvalid
    data['breslow_no_tumor'] = no_tumor
    data['breslow_value_status'] = bstatus
    data['ulceration'] = ulceration
    data['ulceration_missing'] = umiss
    data['ulceration_invalid_raw'] = uinvalid
    data['mitotic_rate_per_mm2'] = mitotic
    data['mitotic_missing'] = mmiss
    data['mitotic_invalid_raw'] = minvalid
    data['mitotic_qualitative_code'] = mqualitative
    data['mitotic_topcoded_11_plus'] = mtopcoded
    detailed_mitotic = mitotic_fields(raw[PATHOLOGY_RAW['mitotic']])
    data['mitotic_value_status'] = detailed_mitotic['mitotic_value_status']
    data['mitotic_numeric_missing'] = detailed_mitotic['mitotic_numeric_missing']
    data['pathology_missing_count'] = data[['breslow_missing', 'ulceration_missing', 'mitotic_missing']].sum(axis=1).astype(int)
    data['component_complete'] = data['pathology_missing_count'].eq(0)
    data['component_quantitative_complete'] = data['component_complete'] & ~mqualitative
    data['t_raw_era_selected'] = select_era_value(raw, T_BY_ERA, years)
    data['t_full'] = data['t_raw_era_selected'].map(normalize_t).astype('string')
    data['t_stage'] = data['t_full'].map(major_t).astype('string')
    data['t_valid'] = data['t_stage'].isin(['T1', 'T2', 'T3', 'T4'])
    data['n_raw_era_selected'] = select_era_value(raw, N_BY_ERA, years)
    data['n_full'] = data['n_raw_era_selected'].map(normalize_n).astype('string')
    data['n_stage'] = data['n_full'].map(major_n).astype('string')
    data['m_raw_era_selected'] = select_era_value(raw, M_BY_ERA, years)
    data['m_stage'] = data['m_raw_era_selected'].map(normalize_m).astype('string')
    data['outcome_m1'] = data['m_stage'].map({'M0': 0, 'M1': 1}).astype('Int64')
    data['stage_group_raw_era_selected'] = select_era_value(raw, STAGE_GROUP_BY_ERA, years)
    data['summary_stage'] = raw[SUMMARY_STAGE].astype('string')
    summary_labels = {'In situ': 'Nondistant', 'Localized only': 'Nondistant', 'Regional by direct extension only': 'Nondistant', 'Regional lymph nodes involved only': 'Nondistant', 'Regional by both direct extension and lymph node involvement': 'Nondistant', 'Distant site(s)/node(s) involved': 'Distant', 'Unknown/unstaged/unspecified/DCO': 'Unknown', 'Not applicable/Benign/Borderline': 'Unknown', 'Blank(s)': 'Unknown', '': 'Unknown'}
    data['summary_outcome_label'] = data['summary_stage'].map(summary_labels).fillna('Unknown')
    data['summary_invalid_raw'] = ~data['summary_stage'].fillna('').isin(summary_labels)
    data['outcome_summary_distant'] = data['summary_outcome_label'].map({'Nondistant': 0, 'Distant': 1}).astype('Int64')
    data['summary_in_situ_flag'] = data['summary_stage'].eq('In situ')
    both_known = data['outcome_m1'].notna() & data['outcome_summary_distant'].notna()
    data['m_summary_agree'] = pd.Series(pd.NA, index=data.index, dtype='boolean')
    data.loc[both_known, 'm_summary_agree'] = data.loc[both_known, 'outcome_m1'] == data.loc[both_known, 'outcome_summary_distant']
    data['outcome_concordant'] = pd.Series(pd.NA, index=data.index, dtype='Int64')
    agreement = both_known & data['m_summary_agree'].fillna(False)
    data.loc[agreement, 'outcome_concordant'] = data.loc[agreement, 'outcome_m1']
    data['outcome_discordance'] = 'Not jointly observed'
    data.loc[agreement, 'outcome_discordance'] = 'Agree'
    data.loc[both_known & data['outcome_m1'].eq(0) & data['outcome_summary_distant'].eq(1), 'outcome_discordance'] = 'Summary distant / M0'
    data.loc[both_known & data['outcome_m1'].eq(1) & data['outcome_summary_distant'].eq(0), 'outcome_discordance'] = 'Summary nondistant / M1'
    site_columns = []
    site_invalid_columns = []
    for short_name, raw_column in MET_SITE_COLUMNS.items():
        parsed, invalid = parse_met_site(raw[raw_column], short_name, years)
        column = 'met_site_' + short_name
        invalid_column = column + '_invalid_raw'
        data[column] = parsed
        data[invalid_column] = invalid
        site_columns.append(column)
        site_invalid_columns.append(invalid_column)
    data['documented_met_site_count'] = data[site_columns].fillna(0).sum(axis=1).astype(int)
    data['any_documented_met_site'] = data['documented_met_site_count'].gt(0).astype(int)
    era_relevant_complete = data[['met_site_bone', 'met_site_brain', 'met_site_liver', 'met_site_lung']].notna().all(axis=1)
    era_relevant_complete &= np.where(years >= 2016, data[['met_site_distant_ln', 'met_site_other']].notna().all(axis=1), True)
    data['met_site_documentation_complete'] = era_relevant_complete
    data['any_met_site_validated'] = pd.Series(pd.NA, index=data.index, dtype='Int64')
    data.loc[data['any_documented_met_site'].eq(1), 'any_met_site_validated'] = 1
    data.loc[data['any_documented_met_site'].eq(0) & era_relevant_complete, 'any_met_site_validated'] = 0
    data['any_met_site_invalid_raw'] = data[site_invalid_columns].any(axis=1)
    data['diagnostic_confirmation'] = raw['Diagnostic Confirmation'].astype('string')
    data['reporting_source'] = raw['Type of Reporting Source'].astype('string')
    data['surgery_primary_code'] = raw['RX Summ--Surg Prim Site (1998+)'].astype('string')
    data['reason_no_surgery'] = raw['Reason no cancer-directed surgery'].astype('string')
    status, status_from_code, conflict = surgery_status(data['reason_no_surgery'], data['surgery_primary_code'])
    data['surgery_primary_status'] = status
    data['surgery_primary_status_from_code'] = status_from_code
    data['surgery_status_conflict'] = conflict
    data['m_evaluation_2010_2015'] = raw['CS Mets Eval (2004-2015)'].astype('string')
    data['m_source_2016_2017'] = raw['Derived SEER Combined M Src (2016-2017)'].astype('string')
    data['stage_model_complete'] = data['t_valid'] & ~data['mitotic_missing']
    data['any_invalid_raw_value'] = data[['age_outside_protocol', 'year_outside_protocol', 'histology_outside_protocol', 'site_outside_protocol', 'sequence_outside_protocol', 'breslow_invalid_raw', 'ulceration_invalid_raw', 'mitotic_invalid_raw', 'any_met_site_invalid_raw']].any(axis=1)
    data['any_optional_category_invalid_raw'] = data[['sex_invalid_raw', 'race_ethnicity_invalid_raw']].any(axis=1)
    data['analytic_eligible'] = data['export_selection_eligible'] & ~data['any_invalid_raw_value'] & data['outcome_m1'].notna()
    data['primary_component_model_eligible'] = data['analytic_eligible'] & data['component_complete']
    data['primary_stage_model_eligible'] = data['analytic_eligible'] & data['stage_model_complete']
    data['data_contract_version'] = VERSION
    return data
