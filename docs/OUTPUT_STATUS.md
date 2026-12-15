# Output coverage

The manuscript values derive from a single reconciled private-results manifest. The public repository is source-only: authorized SEER data, record identifiers, record-level predictions, fitted models, logs, and external checkpoints are intentionally excluded.

## Verified analysis components

- Five-fold primary analysis across simple pathology, expanded pathology, and expanded clinicopathology: completed and independently verified.
- Broad and detailed nonredundant T-stage sensitivity: completed and independently verified.
- Numeric missing-data sensitivity: completed with training-fold-only deterministic imputation and missingness indicators.
- Aligned race/ethnicity inclusion, known-race, C44.9 anatomical-site, and diagnosis-year sensitivities: completed, independently verified, and reconciled to the primary folds.
- Broad no-race Firth associations: independently validated for the documented-component population; see `FIRTH_REPRODUCTION_AUDIT.md`.

## Reproduction boundary

Qualified SEER users can recreate the private output directories using the commands in `REPRODUCIBILITY.md`, then use `aligned_sensitivities/reconcile.py` and `scripts/build_results_bundle.py` to regenerate the aggregate manuscript-results bundle. Source tests and the privacy gate validate code and release boundaries, not a substitute dataset.
