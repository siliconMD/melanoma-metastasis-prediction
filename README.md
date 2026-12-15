# Melanoma Metastasis Prediction

Source code for internally validated prediction of documented distant metastasis at diagnosis in adults with cutaneous melanoma. The repository compares logistic regression with flexible machine-learning models across three clinically defined predictor sets and includes aligned missing-data, race/ethnicity, anatomical-site, diagnosis-year, and nonredundant T-stage sensitivity workflows.

## Published analysis

This repository provides the analysis code for the published study. The paper cites [GitHub release v1.0.0](https://github.com/siliconMD/melanoma-metastasis-prediction/releases/tag/v1.0.0), which records the exact analysis version. See [Citing this project](CITATION.md) for the article citation and release commit.

The published source archive excludes SEER records, record identifiers, individual predictions, fitted models, logs, and external checkpoints. The software is intended for research and the models have only been validated internally. See [Output coverage](docs/OUTPUT_STATUS.md).

## Folder layout

- [Primary analysis](primary_analysis/) fits and validates the main models and runs the missing-data sensitivity check. It also contains the code for the calibration and Firth regression figures.
- [Cohort sensitivity](sensitivity_analysis/cohort_sensitivity/) checks race and ethnicity, known-race restriction, anatomical site, and diagnosis year using the primary validation folds.
- [Tumor-stage sensitivity](sensitivity_analysis/tumor_stage_sensitivity/) compares broad and detailed T-stage categories. Its [engine](sensitivity_analysis/tumor_stage_sensitivity/engine/) fits the models for that comparison.
- [Utilities](utilities/) checks release contents and builds the aggregate results bundle.
- [Environment](environment/) records software dependencies. [Docs](docs/) contains the data dictionary and reproduction instructions, and [Tests](tests/) contains repository-level checks.

Compatibility links support the original package paths used in the commands and reproduction guide.

## Verify the source files

From this folder, run `shasum -a 256 -c SOURCE_MANIFEST.sha256`. The manifest covers the source files and documentation in this branch. For the original file layout and checksums, use the [v1.0.0 source archive](https://github.com/siliconMD/melanoma-metastasis-prediction/releases/tag/v1.0.0).

## Required private inputs

1. The authorized 48-column SEER export described in [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md). The analysis checks its SHA-256 and ordered columns.
2. The official `tabicl-classifier-v2-20260212.ckpt` checkpoint, SHA-256 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0`.
3. Separate Python runtimes for the core, CatBoost, and TabICLv2 environments. The original runs used Python 3.11.8 for core/TabICLv2 and Python 3.9.6 for CatBoost.

Raw data and outputs must remain outside this repository. The code does not download data or checkpoints and disables supported telemetry in scheduler processes.

## Quick start

Create environments using the resolved files in `environment/`, then run from this folder. Replace every placeholder with an absolute path.

```sh
/runtime/core/bin/python -B primary_analysis/run.py prepare \
  --raw /private/export.csv \
  --output /private/runs/primary \
  --checkpoint /private/checkpoints/tabicl-classifier-v2-20260212.ckpt \
  --catboost-python /runtime/catboost/bin/python \
  --tabicl-python /runtime/tabicl/bin/python

/runtime/core/bin/python -B primary_analysis/complete.py \
  --run /private/runs/primary --workers 8
```

`complete.py` fits all three predictor sets, produces out-of-fold predictions for seven base learners, constructs the fixed MLP–CatBoost–TabICLv2 ensemble using inner-training predictions, generates reports/figures, verifies the run, executes and validates pooled calibration/completeness diagnostics, and executes the matched numeric-imputation sensitivity. It is restartable and preserves completed checkpoints. The calibration diagnostic creates a 600-dpi ten-bin figure and its underlying CSV in the sibling private directory named `<primary-run>_diagnostics`; it is the reproducible source for the manuscript calibration display, not a simplified quick-start substitute.

Detailed primary, aligned-sensitivity, and T-stage commands are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md). Figure-selection and calibration details are in [`docs/FIGURE_REPRODUCIBILITY.md`](docs/FIGURE_REPRODUCIBILITY.md).

After all four aligned sensitivities have completed their own reporters and independent verifiers, run `aligned_sensitivities/reconcile.py` as the first fail-closed gate. It independently rechecks the private artifacts without modifying them and writes a patient-free aggregate bundle, including the C44.9 overall and subgroup evaluations. Then run `utilities/build_results_bundle.py` to reconcile that output with the verified primary, missingness, T-stage, Firth, EBM, diagnostics, and canonical DOCX hashes. The exact commands are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

The manuscript's broad Firth forest plots require the separate all-predictor generator and independent validator documented there. The older `association_cli.py` is retained only for its narrower mitotic-recording sensitivity and must not be presented as reproducing the broad figures. A fresh release-source reproduction audit is documented in [`docs/FIRTH_REPRODUCTION_AUDIT.md`](docs/FIRTH_REPRODUCTION_AUDIT.md).

## Tests and release gate

Run the complete release suite and privacy check from a clean extraction of the published archive. Local notebook checkpoints can cause the privacy check to fail in a working folder.

```sh
/runtime/core/bin/python -B -m unittest -v \
  primary_analysis.test_release \
  primary_analysis.test_restart \
  primary_analysis.test_diagnostics \
  primary_analysis.test_reporting \
  primary_analysis.test_all_predictor_firth \
  aligned_sensitivities.test_aligned_contract \
  aligned_sensitivities.test_reconcile \
  tstage_sensitivity.test_contract \
  tests.test_results_bundle \
  tests.test_release_contract

/runtime/core/bin/python -B scripts/privacy_check.py .
```

These tests verify the source and privacy checks. Reproducing the paper’s results also requires running the analysis with authorized SEER data.

## License and data restrictions

The [MIT License](LICENSE) covers the project’s original code. See [Third-party notices](THIRD_PARTY_NOTICES.md) and [Data handling](docs/SECURITY_AND_PRIVACY.md) for dependency, checkpoint, and SEER data terms.
