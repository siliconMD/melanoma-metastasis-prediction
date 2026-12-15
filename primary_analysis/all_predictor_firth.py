"""Reproduce the broad crude and nonredundant adjusted Firth associations."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_contract import mitotic_groups
from .storage import PACKAGE, atomic, check_run, digest, new_run, read_json, write_json


POPULATION = "Documented components"
EXPECTED_N = 49_403
EXPECTED_EVENTS = 422


def verified_primary_run(path):
    """Accept a current run or an immutable independently verified prior run.

    A source-only release may be newer than the private primary run it is
    auditing. In that case current source hashes cannot match by definition,
    so the run is admitted only through its saved independent verification and
    mutually consistent cohort, fold, manifest, assembly and prediction hashes.
    """
    try:
        return check_run(path)
    except RuntimeError:
        root=Path(path).expanduser().resolve()
        for name in ('PRIVATE_RUN.json','manifest.json','assembly.json','independent_verification.json','cohort.csv.gz','folds.csv.gz','predictions.csv.gz'):
            if not (root/name).is_file():raise ValueError('Incomplete independently verified primary run: '+name)
        manifest=read_json(root/'manifest.json');assembly=read_json(root/'assembly.json');verified=read_json(root/'independent_verification.json')
        if verified.get('status')!='verified':raise ValueError('Primary run lacks a successful independent verification')
        checks=(
            (digest(root/'manifest.json'),verified.get('manifest_sha256'),'manifest'),
            (digest(root/'cohort.csv.gz'),manifest.get('cohort_sha256'),'cohort manifest'),
            (digest(root/'cohort.csv.gz'),verified.get('cohort_sha256'),'cohort verification'),
            (digest(root/'folds.csv.gz'),manifest.get('folds_sha256'),'fold manifest'),
            (digest(root/'predictions.csv.gz'),assembly.get('predictions_sha256'),'prediction assembly'),
            (digest(root/'predictions.csv.gz'),verified.get('predictions_sha256'),'prediction verification'),
        )
        for actual,expected,label in checks:
            if not expected or actual!=expected:raise ValueError('Primary '+label+' hash mismatch')
        if (manifest.get('n'),manifest.get('events'))!=(56_420,694):raise ValueError('Unexpected verified primary population')
        return root,manifest

LABELS = {
    "age_40_59": "40–59 years", "age_60_79": "60–79 years",
    "age_80_plus": "≥80 years", "year_2014_2017": "2014–2017",
    "year_2018_2022": "2018–2022", "sex_male": "Male",
    "site_upper_limb": "Upper limb/shoulder", "site_trunk": "Trunk",
    "site_overlapping": "Overlapping skin", "site_lower_limb": "Lower limb/hip",
    "mitotic_positive_to_3": "1–3/mm²", "mitotic_4_to_7": "4–7/mm²",
    "mitotic_8_or_more": "≥8/mm² (includes ≥11 top-code)",
    "mitotic_less_than_1_qualitative": "<1/mm², qualitative",
    "mitotic_at_least_1_qualitative": "≥1/mm², qualitative",
    "hist_acral": "Acral lentiginous", "hist_desmoplastic": "Desmoplastic",
    "hist_lentigo": "Lentigo maligna", "hist_melanoma_nos": "NOS",
    "hist_nodular": "Nodular", "hist_other_rare": "Other rare",
    "log2_breslow": "Breslow thickness (per doubling)",
    "ulceration_present": "Present", "T_T2": "T2", "T_T3": "T3", "T_T4": "T4",
}

GROUPS = (
    ("Age at diagnosis (vs. 20–39 years)", ("age_40_59", "age_60_79", "age_80_plus")),
    ("Diagnosis year (vs. 2010–2013)", ("year_2014_2017", "year_2018_2022")),
    ("Sex (vs. female)", ("sex_male",)),
    ("Anatomic site (vs. head and neck)",
     ("site_upper_limb", "site_trunk", "site_overlapping", "site_lower_limb")),
    ("Mitotic rate (vs. observed 0/mm²)",
     ("mitotic_positive_to_3", "mitotic_4_to_7", "mitotic_8_or_more",
      "mitotic_less_than_1_qualitative", "mitotic_at_least_1_qualitative")),
    ("Histology (vs. superficial spreading)",
     ("hist_acral", "hist_desmoplastic", "hist_lentigo", "hist_melanoma_nos",
      "hist_nodular", "hist_other_rare")),
    ("Breslow thickness", ("log2_breslow",)),
    ("Ulceration (vs. absent)", ("ulceration_present",)),
    ("T stage (vs. T1)", ("T_T2", "T_T3", "T_T4")),
)


def association_population(cohort: pd.DataFrame) -> pd.DataFrame:
    keep = (
        cohort.component_complete
        & cohort.t_stage.isin(("T1", "T2", "T3", "T4"))
        & cohort.sex.isin(("Female", "Male"))
    )
    data = cohort.loc[keep].copy().reset_index(drop=True)
    data["mitotic_group"] = mitotic_groups(data)
    if (len(data), int(data.outcome_m1.sum())) != (EXPECTED_N, EXPECTED_EVENTS):
        raise ValueError("Unexpected documented-component association population")
    return data


def design_blocks(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    mitotic = pd.get_dummies(data.mitotic_group, prefix="mitotic", drop_first=True, dtype=float)
    age = pd.DataFrame({
        "age_40_59": data.age_years.between(40, 59).astype(float),
        "age_60_79": data.age_years.between(60, 79).astype(float),
        "age_80_plus": data.age_years.ge(80).astype(float),
    })
    year = pd.DataFrame({
        "year_2014_2017": data.diagnosis_year.between(2014, 2017).astype(float),
        "year_2018_2022": data.diagnosis_year.between(2018, 2022).astype(float),
    })
    sex = pd.DataFrame({"sex_male": data.sex.eq("Male").astype(float)})
    site_map = {
        "site_lower_limb": "Lower limb and hip", "site_overlapping": "Overlapping skin",
        "site_trunk": "Trunk", "site_upper_limb": "Upper limb and shoulder",
    }
    allowed_sites = {"Head and neck", *site_map.values()}
    if not set(data.site_group.dropna().unique()).issubset(allowed_sites):
        raise ValueError("Unexpected anatomical-site level")
    site = pd.DataFrame({term: data.site_group.eq(value).astype(float)
                         for term, value in site_map.items()})
    histology_map = {
        "hist_other_rare": "Other rare melanoma",
        "hist_melanoma_nos": "Melanoma NOS", "hist_nodular": "Nodular melanoma",
        "hist_lentigo": "Lentigo maligna melanoma",
        "hist_acral": "Acral lentiginous melanoma",
        "hist_desmoplastic": "Desmoplastic melanoma",
    }
    allowed_histology = {"Superficial spreading melanoma", *histology_map.values()}
    if not set(data.histology_group.dropna().unique()).issubset(allowed_histology):
        raise ValueError("Unexpected histology level")
    histology = pd.DataFrame({term: data.histology_group.eq(value).astype(float)
                              for term, value in histology_map.items()})
    if data.breslow_mm.isna().any() or data.breslow_mm.le(0).any():
        raise ValueError("Per-doubling Breslow encoding requires positive documented thickness")
    component = pd.DataFrame({
        "log2_breslow": np.log2(data.breslow_mm),
        "ulceration_present": data.ulceration.eq("Present").astype(float),
    })
    stage = pd.DataFrame({f"T_{level}": data.t_stage.eq(level).astype(float)
                          for level in ("T2", "T3", "T4")})
    blocks = {
        "Mitotic rate": mitotic, "Age at diagnosis": age, "Diagnosis year": year,
        "Sex": sex, "Anatomic site": site, "Histology": histology,
        "Component pathology": component, "T stage": stage,
    }
    if set().union(*(set(frame) for frame in blocks.values())) != set(LABELS):
        raise ValueError("All-predictor term contract changed")
    for name, frame in blocks.items():
        if frame.isna().any().any() or any(frame.nunique() < 2):
            raise ValueError(f"Invalid or constant design block: {name}")
    return blocks


def with_intercept(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.insert(0, "Intercept", 1.0)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite all-predictor design")
    if np.linalg.matrix_rank(result) != result.shape[1]:
        raise ValueError("Rank-deficient all-predictor design")
    return result


def model_designs(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    blocks = design_blocks(data)
    result = {f"Crude: {name}": with_intercept(frame) for name, frame in blocks.items()}
    common = pd.concat([blocks[name] for name in (
        "Mitotic rate", "Age at diagnosis", "Diagnosis year", "Sex",
        "Anatomic site", "Histology")], axis=1)
    result["Component adjusted"] = with_intercept(pd.concat(
        [common, blocks["Component pathology"]], axis=1))
    result["Stage adjusted"] = with_intercept(pd.concat(
        [common, blocks["T stage"]], axis=1))
    if any(term.startswith("T_") for term in result["Component adjusted"]):
        raise ValueError("T stage leaked into the component-adjusted model")
    if {"log2_breslow", "ulceration_present"} & set(result["Stage adjusted"]):
        raise ValueError("Component pathology leaked into the stage-adjusted model")
    return result


def _plot_rows():
    entries, positions, headers = [], {}, []
    for title, terms in GROUPS:
        headers.append(len(entries))
        entries.append(("header", title))
        for term in terms:
            positions[term] = len(entries)
            entries.append(("term", term))
    return entries, positions, headers


def _style_axis(axis, entries, headers, show_y=True):
    axis.set_xscale("log")
    axis.axvline(1, color="#888888", ls="--", lw=.8)
    axis.set_ylim(len(entries) - .4, -.65)
    axis.grid(axis="x", alpha=.17)
    axis.set_xlabel("Odds ratio (95% profile penalized-likelihood CI)", fontsize=10)
    if show_y:
        labels = [item if kind == "header" else "   " + LABELS[item]
                  for kind, item in entries]
        axis.set_yticks(range(len(entries)), labels)
        for tick, (kind, _) in zip(axis.get_yticklabels(), entries):
            tick.set_fontsize(9)
            if kind == "header":
                tick.set_fontweight("bold")
    else:
        axis.tick_params(axis="y", left=False, labelleft=False)
    for y in headers:
        axis.axhspan(y - .43, y + .43, color="#F1F1F1", zorder=-2)


def _add_points(axis, frame, positions):
    indexed = frame.set_index("term")
    for term, y in positions.items():
        if term not in indexed.index:
            continue
        row = indexed.loc[term]
        axis.errorbar(row.OR, y,
                      xerr=[[row.OR - row.lower_95], [row.upper_95 - row.OR]],
                      fmt="o", color="#000000", capsize=3.2, capthick=1.2,
                      ms=4.8, lw=1.2)


def render_figures(coefficients: pd.DataFrame, output: Path) -> list[Path]:
    entries, positions, headers = _plot_rows()
    crude = coefficients.loc[
        coefficients.model.str.startswith("Crude:") & coefficients.term.isin(positions)]
    if crude.term.nunique() != len(positions):
        raise ValueError("Crude forest plot is missing a required term")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axis = plt.subplots(figsize=(9.2, 10.8))
    _add_points(axis, crude, positions)
    _style_axis(axis, entries, headers)
    fig.tight_layout(rect=(0, .01, 1, 1))
    crude_path = output / "firth_crude_unified.png"
    fig.savefig(crude_path, dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 10.8), sharey=True)
    for index, (axis, model) in enumerate(zip(
            axes, ("Component adjusted", "Stage adjusted"))):
        _add_points(axis, coefficients.loc[coefficients.model.eq(model)], positions)
        _style_axis(axis, entries, headers, show_y=index == 0)
        axis.set_title(model, fontsize=11, pad=8)
    fig.tight_layout(rect=(0, .01, 1, 1), w_pad=1.2)
    adjusted_path = output / "firth_adjusted_unified.png"
    fig.savefig(adjusted_path, dpi=300)
    plt.close(fig)
    return [crude_path, adjusted_path]


def run(primary_run, output, rscript, r_library):
    source, _ = verified_primary_run(primary_run)
    cohort = pd.read_csv(source / "cohort.csv.gz", low_memory=False)
    data = association_population(cohort)
    output = new_run(output, source / "cohort.csv.gz")
    jobs = []
    for model, design in model_designs(data).items():
        identifier = model.lower().replace(":", "").replace(" ", "_")
        frame = design.assign(outcome_m1=data.outcome_m1.astype(int))
        atomic(output / f"{identifier}.csv", lambda f, value=frame: value.to_csv(f, index=False))
        jobs.append({"id": identifier, "population": POPULATION, "model": model})
    atomic(output / "jobs.csv", lambda f: pd.DataFrame(jobs).to_csv(f, index=False))
    env = dict(os.environ, R_LIBS=str(Path(r_library).expanduser().resolve()))
    with (output / "fit.log").open("x") as log:
        subprocess.run([rscript, str(PACKAGE / "firth_all_predictors.R"),
                        str(output), str(output)], check=True, env=env,
                       stdout=log, stderr=subprocess.STDOUT)
    coefficients = pd.read_csv(output / "firth_coefficients.csv")
    figures = render_figures(coefficients, output)
    write_json(output / "completion.json", {
        "status": "generated_pending_independent_verification",
        "n": EXPECTED_N, "events": EXPECTED_EVENTS,
        "race_ethnicity_adjustment": False,
        "design": "Eight variable-level crude models and two nonredundant adjusted models",
        "source_cohort_sha256": digest(source / "cohort.csv.gz"),
        "coefficients_sha256": digest(output / "firth_coefficients.csv"),
        "diagnostics_sha256": digest(output / "firth_fit_diagnostics.csv"),
        "figures": {path.name: digest(path) for path in figures},
    })
    print("Generated all-predictor Firth outputs; run the independent validator.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Verified primary private run")
    parser.add_argument("--output", required=True, help="New private output directory")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-library", required=True)
    args = parser.parse_args()
    run(args.run, args.output, args.rscript, args.r_library)


if __name__ == "__main__":
    main()
