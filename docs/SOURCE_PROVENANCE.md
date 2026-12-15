# Source provenance

The published source was staged from frozen local packages for the September 18, 2026 primary analysis, aligned sensitivity analyses, and T-stage wrapper. The original package names are recorded in the [published source snapshot](https://github.com/siliconMD/melanoma-metastasis-prediction/blob/v1.0.0/docs/SOURCE_PROVENANCE.md).

The T-stage wrapper originally depended on an older package name. Its required derivation, I/O, and execution layer was retained internally as `tstage_engine`, while imports of model, validation, and ensemble kernels were redirected to `primary_analysis`. The shared model, validation, and ensemble source files were byte-identical between the tested older dependency and the September 18 primary package before this refactor. Retired command-line entry points and older release candidates are not included.

The source-only tests verify the nonredundant predictor contracts, sensitivity definitions, restart behavior, metrics, calibration, ensemble input validation, absence of retired imports, and release privacy policy. Real-data numerical verification remains a separate private-run requirement.

The broad Firth generator was cleaned from the actual all-predictor workflow used for the manuscript figures and reconciled to the final no-race specification. All absolute paths were removed. Its separate validator was added so the broad figures cannot be certified by the narrower mitotic-focused association workflow.
