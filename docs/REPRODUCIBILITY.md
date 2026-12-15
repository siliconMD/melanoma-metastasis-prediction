# Reproducibility guide

For a new reproduction run, start from the updated [v1.0.0 source release](https://github.com/siliconMD/melanoma-metastasis-prediction/releases/tag/v1.0.0) and record the commit you use. To resume or verify an existing run, use source files that match the checksums in that run’s manifest. Earlier runs may require an archived copy of their source. Use a new output directory when starting a run with updated code.

## Environment creation

Resolved dependency files document the software used on macOS arm64. They pin package versions but not binary wheel hashes; cross-platform numerical behavior requires independent verification.

```sh
python3.11 -m venv /runtime/core
/runtime/core/bin/python -m pip install -r environment/requirements-core-resolved.txt

python3.9 -m venv /runtime/catboost
/runtime/catboost/bin/python -m pip install -r environment/requirements-catboost-resolved.txt

python3.11 -m venv /runtime/tabicl
/runtime/tabicl/bin/python -m pip install -r environment/requirements-tabicl-resolved.txt

/runtime/core/bin/python -m pip check
/runtime/catboost/bin/python -m pip check
/runtime/tabicl/bin/python -m pip check
```

The optional Firth association workflow used R 4.5.1 and `logistf` 1.26.1. The recorded R dependency closure is in `environment/requirements-r.tsv`.

## Primary analysis and missing-data sensitivity

```sh
/runtime/core/bin/python -B primary_analysis/run.py prepare \
  --raw /private/export.csv --output /private/runs/primary \
  --checkpoint /private/checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --catboost-python /runtime/catboost/bin/python \
  --tabicl-python /runtime/tabicl/bin/python

/runtime/core/bin/python -B primary_analysis/complete.py \
  --run /private/runs/primary --workers 8
```

The outer test fold is excluded from preprocessing, tuning, ensemble-weight estimation, and model selection. Each record receives one out-of-fold prediction. Bootstrap intervals condition on these fitted predictions and therefore do not include refitting, model-search, or registry-clustering uncertainty.

The completion command also runs and validates `primary_analysis/diagnostics.py`. It writes pooled calibration intervals, completeness-stratified descriptive metrics, fold counts, the 40 plotted calibration-bin values, and a 600-dpi calibration figure to `/private/runs/primary_diagnostics`. To regenerate this diagnostic independently after a verified primary run:

```sh
/runtime/core/bin/python -B -m primary_analysis.diagnostics \
  --run /private/runs/primary --output /private/runs/primary_diagnostics
```

Each model's plotted calibration points summarize ten approximately equal-count bins of fixed out-of-fold predictions. They are descriptive and do not include refitting or model-selection uncertainty.

## Aligned race, site, and year sensitivities

Run only after the primary run passes `primary_analysis/verify.py`:

```sh
/runtime/core/bin/python -B aligned_sensitivities/orchestrate.py \
  --raw /private/export.csv \
  --output-root /private/runs \
  --checkpoint /private/checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --primary-run /private/runs/primary \
  --core-python /runtime/core/bin/python \
  --catboost-python /runtime/catboost/bin/python \
  --tabicl-python /runtime/tabicl/bin/python \
  --workers 8 --heavy-workers 2
```

The controller runs one sensitivity pool at a time to avoid four schedulers competing for the same memory. It resumes verified checkpoints and reduces concurrency under memory pressure without treating code errors as resource errors.

When all four private runs have completed reporting and independent verification, reconcile them without modifying the run directories:

```sh
/runtime/core/bin/python -B -m aligned_sensitivities.reconcile \
  --primary-run /private/runs/primary \
  --race-run /private/runs/race \
  --known-race-run /private/runs/known-race \
  --c449-run /private/runs/c449 \
  --no-year-run /private/runs/no-year \
  --output /private/runs/aligned-finalizer-bundle
```

The command fails before creating an output directory if any run or report is incomplete. It independently checks source and artifact hashes, unique row identities, one out-of-fold prediction per record, outer- and inner-fold group separation, training-only model selection, ensemble reconstruction, reported metrics and bootstrap summaries, and common primary ancestry. It also recomputes overall, specified-site, and C44.9-only performance from the two full-cohort C44.9 fits; the subgroups are evaluated without refitting. Its output contains aggregate CSV tables and `finalizer_bundle.json`; it does not contain patient-level rows, predictions, fitted models, or local input paths.

## Fail-closed manuscript results bundle

After the primary analysis, sensitivity analyses, Firth and EBM outputs, diagnostics, and manuscript source files are ready, build the schema-version-2 results bundle. Replace the manuscript and finalizer paths in this example with your local paths.

```sh
/runtime/core/bin/python -B scripts/build_results_bundle.py \
  --primary-run /private/runs/primary \
  --aligned-bundle /private/runs/aligned-finalizer-bundle \
  --missingness-run /private/runs/primary_missingness \
  --tstage-run /private/runs/tstage \
  --firth-run /private/runs/firth_all_predictors \
  --diagnostics-dir /private/runs/primary_diagnostics \
  --source-doc-dir /private/manuscript/submission-source \
  --output /private/runs/results-bundle-v2 \
  --finalizer /private/code/document_finalizer.py \
  --finalizer-python /runtime/documents/bin/python
```

The builder recomputes aggregate metrics and conditional intervals from verified out-of-fold artifacts, validates lineage and cross-analysis alignment, hashes every canonical source DOCX, creates six pinned aggregate provenance records, and asks the finalizer to validate the finished bundle. It never copies patient-level predictions into its output. A release tag and 40-character commit may be supplied together later; otherwise the bundle remains explicitly pending public-release verification. No output directory survives an error.

## Broad Firth association figures

The all-predictor generator reproduces eight variable-level crude Firth models and two mutually exclusive adjusted models in the documented-component population. The component-adjusted model uses Breslow thickness and ulceration; the stage-adjusted model substitutes categorical T stage. Race/ethnicity is absent from both. The narrower `association_cli.py` is a mitotic-focused sensitivity and is not a substitute for this workflow.

```sh
/runtime/core/bin/python -B -m primary_analysis.all_predictor_firth \
  --run /private/runs/primary \
  --output /private/runs/firth_all_predictors \
  --rscript /absolute/path/to/Rscript \
  --r-library /private/R-library

/runtime/core/bin/python -B -m primary_analysis.validate_all_predictor_firth \
  --run /private/runs/primary \
  --association-run /private/runs/firth_all_predictors
```

The generator verifies the 49,403-record/422-event population, builds full-rank reference-coded designs, fits `logistf` 1.26.1 with profile penalized-likelihood intervals, and renders the broad crude and adjusted forest plots. The separate validator checks source hashes, all expected terms, model separation, coefficient order, interval ordering, convergence, warnings, and figure hashes.

## T-stage sensitivity

The T-stage workflow requires the verified primary run, its fold map, and the same checkpoint. The `tstage_engine` package is internal; invoke only the wrapper:

```sh
/runtime/core/bin/python -B tstage_sensitivity/run.py prepare \
  --main-run /private/runs/primary \
  --output /private/runs/tstage \
  --checkpoint /private/checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --canonical-folds /private/runs/primary/folds.csv.gz

/runtime/core/bin/python -B tstage_sensitivity/run.py fit \
  --run /private/runs/tstage --workers 8
/runtime/core/bin/python -B tstage_sensitivity/run.py assemble --run /private/runs/tstage
/runtime/core/bin/python -B tstage_sensitivity/run.py report --run /private/runs/tstage
/runtime/core/bin/python -B tstage_sensitivity/run.py verify --run /private/runs/tstage
```

## Publication rule

Do not copy patient-level files into this repository. Final manuscripts, tables, and figures must cite values generated from one fully verified primary manifest and verified, schema-aligned sensitivity manifests. A source test pass is necessary but not sufficient for numerical certification.
