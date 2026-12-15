import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from .data_contract import mitotic_groups
PREFIX="V2_firth_associations_"
SITES = ['Head and neck', 'Lower limb and hip', 'Overlapping skin', 'Trunk', 'Unspecified skin site', 'Upper limb and shoulder']
SITE_KEYS = ['head_neck', 'lower_limb', 'overlapping', 'trunk', 'unspecified', 'upper_limb']
LABELS = {'mitotic_positive_to_3': '1–3/mm²', 'mitotic_4_to_7': '4–7/mm²', 'mitotic_8_or_more': '≥8/mm² (includes ≥11 top-code)', 'mitotic_less_than_1_qualitative': '<1/mm², qualitative', 'mitotic_at_least_1_qualitative': '≥1/mm², qualitative', 'age_per_10y': 'Age, per 10 years', 'year_since_2010': 'Diagnosis year, per year', 'sex_male': 'Male vs female', 'site_lower_limb': 'Lower limb/hip vs head/neck', 'site_overlapping': 'C44.8 overlapping vs head/neck', 'site_trunk': 'Trunk vs head/neck', 'site_unspecified': 'Unspecified skin site vs head/neck', 'site_upper_limb': 'Upper limb/shoulder vs head/neck', 'log1p_breslow': 'Breslow, per unit log(1 + mm)', 'ulceration_present': 'Ulceration present vs absent', 'T_T2': 'T2 vs T1', 'T_T3': 'T3 vs T1', 'T_T4': 'T4 vs T1', 'Intercept': 'Intercept (not a clinical contrast)'}

def designs(d):
    m = pd.get_dummies(d.mitotic_group, prefix='mitotic', drop_first=True, dtype=float)
    clinical = pd.DataFrame({'age_per_10y': d.age_years / 10, 'year_since_2010': d.diagnosis_year - 2010, 'sex_male': d.sex.eq('Male').astype(float)})
    if not d.site_group.isin(SITES).all():
        raise ValueError('Unexpected anatomical-site level in association population')
    for label, key in zip(SITES[1:], SITE_KEYS[1:]):
        clinical['site_' + key] = d.site_group.eq(label).astype(float)
    c = pd.DataFrame({'log1p_breslow': np.log1p(d.breslow_mm), 'ulceration_present': d.ulceration.eq('Present').astype(float)})
    t = pd.DataFrame({'T_' + label: d.t_stage.eq(label).astype(float) for label in ['T2', 'T3', 'T4']})
    result = {}
    for name, cov in [('Unadjusted', None), ('Component adjusted', pd.concat([clinical, c], axis=1)), ('Stage adjusted', pd.concat([clinical, t], axis=1))]:
        x = m.copy() if cov is None else pd.concat([m, cov], axis=1)
        x.insert(0, 'Intercept', 1.0)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('Nonfinite association design')
        if np.linalg.matrix_rank(x) != x.shape[1]:
            raise ValueError('Rank-deficient association design')
        if any(v.startswith('T_') for v in x) and 'log1p_breslow' in x:
            raise ValueError('Stage and component encodings must not be combined')
        result[name] = x
    return result

def forests(r, output_dir):
    FIG=Path(output_dir)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figures = []
    for population, suffix in [('Documented components', ''), ('Quantitative-group sensitivity', '_quantitative')]:
        part = r.loc[r.population.eq(population)]
        for models, stem in [(['Unadjusted'], 'S3_unadjusted'), (['Component adjusted', 'Stage adjusted'], 'S4_adjusted')]:
            terms = list(dict.fromkeys(part.loc[part.model.isin(models) & part.term.ne('Intercept'), 'term']))
            fig, axes = plt.subplots(1, len(models), figsize=(12 if len(models) > 1 else 9, max(4.4, len(terms) * 0.49 + 2)), squeeze=False, sharey=True)
            for ax, model in zip(axes[0], models):
                s = part.loc[part.model.eq(model)].set_index('term')
                for i, term in enumerate(terms):
                    if term not in s.index:
                        continue
                    row = s.loc[term]
                    color = '#18597D' if term.startswith('mitotic_') else '#585858'
                    ax.errorbar(row.OR, i, xerr=[[row.OR - row.lower_95], [row.upper_95 - row.OR]], fmt='o', color=color, capsize=3, ms=4)
                ax.set_xscale('log')
                ax.axvline(1, color='#888888', ls='--', lw=1)
                ax.set_yticks(range(len(terms)), [LABELS[t] for t in terms])
                ax.set_ylim(len(terms) - 0.4, -0.65)
                ax.grid(axis='x', alpha=0.17)
                ax.set_title(model, pad=12)
                ax.set_xlabel('Odds ratio (95% profile penalized-likelihood CI)')
            n = int(part.n.iloc[0])
            e = int(part.events.iloc[0])
            panel = stem[:2] + ('A' if population == 'Documented components' else 'B')
            fig.suptitle(f'{panel}  Firth associations with M1 at diagnosis\n{population}: n = {n:,}; events = {e:,}', fontsize=13, y=0.985)
            fig.text(0.02, 0.015, 'Mitotic reference: observed 0/mm². Pooled 2010–2022 descriptive associations.\nSeparate component and categorical-stage adjustment; no causal interpretation.', fontsize=9)
            fig.tight_layout(rect=(0, 0.085, 1, 0.93))
            path = FIG / (PREFIX + stem + suffix + '.png')
            fig.savefig(path, dpi=220)
            plt.close(fig)
            figures.append(path)
    return figures
