# Data dictionary and analytical contract

The private input is a 48-column SEER Research Data export for 2010–2022. The exact ordered column names and accepted source labels are recorded in [`export_dictionary.json`](export_dictionary.json). The software rejects a file with a different hash, row count, column count, or column order rather than silently adapting it.

## Analytical unit and identifiers

The analytical unit is an export record. `Patient ID` is retained only for source auditing and is never a model predictor. Because registry was not exported, the code does not assume that this identifier is globally unique across registries. Exact modeled-record groups are used only to keep indistinguishable predictor/outcome records together across cross-validation folds; they do not establish person identity.

No identifiers are written to reports intended for publication. Private derived cohorts, fold maps, predictions, fitted models, and audit extracts remain outside the source repository.

## Outcome

The binary endpoint is documented distant metastasis at diagnosis:

- M1: a recognized M1 value from the diagnosis-era-specific SEER M fields.
- M0: a recognized M0 value.
- Unknown/unusable M: excluded from binary model fitting and reported separately in cohort accounting.

Unknown M is never coded as M0.

## Primary predictor sets

1. **Simple pathology:** continuous Breslow thickness, ulceration, and Breslow recording format.
2. **Expanded pathology:** simple pathology plus exact mitotic rate, mitotic recording format, and histology.
3. **Expanded clinicopathology:** expanded pathology plus age, sex, anatomical site, and diagnosis year.

Race/ethnicity and T stage are absent from primary prediction. Missing/bounded recording states are preserved as explicit categorical values. The corresponding numeric value remains separate.

## Sensitivity predictors

- Race sensitivity adds race/ethnicity to the expanded clinicopathology set.
- Known-race sensitivity restricts that race-inclusive analysis to known race/ethnicity and is a different population, not a paired superiority test.
- C44.9 sensitivity includes unspecified skin site and compares otherwise matched models with and without anatomical site.
- No-year sensitivity removes diagnosis year.
- T-stage sensitivity replaces Breslow thickness, ulceration, and Breslow recording format with either broad T1–T4 categories or detailed categorical subcategories. It never combines T stage with its component representation.
- Missing-data sensitivity changes numeric handling using training-fold-only deterministic iterative imputation while retaining missingness/status indicators.

