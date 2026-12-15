"""Independent structural and numerical validation of all-predictor Firth output."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .all_predictor_firth import EXPECTED_EVENTS, EXPECTED_N, LABELS, POPULATION, model_designs, verified_primary_run
from .storage import digest, read_json, write_json


def verify(primary_run, association_run):
    source, _ = verified_primary_run(primary_run)
    output = Path(association_run).expanduser().resolve()
    completion = read_json(output / "completion.json")
    if completion.get("status") != "generated_pending_independent_verification":
        raise ValueError("Association completion state is not ready for verification")
    if completion.get("source_cohort_sha256") != digest(source / "cohort.csv.gz"):
        raise ValueError("Association source cohort differs from the verified primary run")
    for name, key in (("firth_coefficients.csv", "coefficients_sha256"),
                      ("firth_fit_diagnostics.csv", "diagnostics_sha256")):
        if digest(output / name) != completion[key]:
            raise ValueError(f"Changed association artifact: {name}")

    cohort = pd.read_csv(source / "cohort.csv.gz", low_memory=False)
    from .all_predictor_firth import association_population
    data = association_population(cohort)
    designs = model_designs(data)
    coefficients = pd.read_csv(output / "firth_coefficients.csv")
    diagnostics = pd.read_csv(output / "firth_fit_diagnostics.csv")
    if set(coefficients.population) != {POPULATION} or set(diagnostics.population) != {POPULATION}:
        raise ValueError("Unexpected association population label")
    if set(coefficients.model) != set(designs) or set(diagnostics.model) != set(designs):
        raise ValueError("Missing or unexpected all-predictor model")
    if len(diagnostics) != 10:
        raise ValueError("Expected eight crude and two adjusted diagnostics")
    if set(coefficients.term) - {"Intercept"} != set(LABELS):
        raise ValueError("Coefficient term coverage differs from the figure contract")
    for model, design in designs.items():
        terms = coefficients.loc[coefficients.model.eq(model), "term"].tolist()
        if terms != list(design.columns):
            raise ValueError(f"Coefficient order/design mismatch: {model}")
    component_terms = set(coefficients.loc[
        coefficients.model.eq("Component adjusted"), "term"])
    stage_terms = set(coefficients.loc[coefficients.model.eq("Stage adjusted"), "term"])
    if any(term.startswith("T_") for term in component_terms):
        raise ValueError("T stage present in component-adjusted coefficients")
    if {"log2_breslow", "ulceration_present"} & stage_terms:
        raise ValueError("Component pathology present in stage-adjusted coefficients")
    if any(term.startswith("race_") for term in coefficients.term):
        raise ValueError("Race/ethnicity unexpectedly present in Firth models")
    numeric = coefficients[["OR", "lower_95", "upper_95", "p_value"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite Firth coefficient output")
    if not ((coefficients.lower_95 < coefficients.OR)
            & (coefficients.OR < coefficients.upper_95)).all():
        raise ValueError("Invalid profile-likelihood interval ordering")
    if not diagnostics["n"].eq(EXPECTED_N).all():
        raise ValueError("Firth diagnostic population size differs")
    if not (diagnostics["parameters"] == diagnostics["rank"]).all():
        raise ValueError("Rank-deficient fitted Firth model")
    if not diagnostics["max_profile_convergence_error"].lt(1e-5).all():
        raise ValueError("Profile-likelihood convergence tolerance failed")
    warnings = diagnostics["warnings"].fillna("").astype(str).str.strip()
    if warnings.ne("").any():
        raise ValueError("Firth fitting emitted warnings")
    if not diagnostics["logistf_version"].astype(str).eq("1.26.1").all():
        raise ValueError("Unexpected logistf version")
    for name, expected in completion["figures"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Changed association figure: {name}")

    record = {
        "status": "verified", "n": EXPECTED_N, "events": EXPECTED_EVENTS,
        "models": len(designs), "coefficient_rows": len(coefficients),
        "source_cohort_sha256": digest(source / "cohort.csv.gz"),
        "coefficients_sha256": digest(output / "firth_coefficients.csv"),
        "diagnostics_sha256": digest(output / "firth_fit_diagnostics.csv"),
        "checks": [
            "all eight crude variable blocks present",
            "component and stage adjusted models are nonredundant",
            "race/ethnicity absent",
            "design/coefficient term order matches",
            "finite estimates and ordered profile intervals",
            "full-rank fits and profile convergence",
            "source and artifact hashes match",
        ],
    }
    write_json(output / "independent_verification.json", record)
    print("All-predictor Firth verification passed.")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Verified primary private run")
    parser.add_argument("--association-run", required=True)
    args = parser.parse_args()
    verify(args.run, args.association_run)


if __name__ == "__main__":
    main()
