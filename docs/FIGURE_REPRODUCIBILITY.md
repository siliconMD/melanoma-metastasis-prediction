# Figure reproducibility

`primary_analysis/displays.py` reproduces the main discrimination figure and the selected EBM main-effect displays from a verified private run. The EBM artifact is required to contain exactly 10 main effects followed by 30 pairwise interactions. All 40 terms and the intercept must reconstruct the saved outer-fold probabilities to absolute tolerance `1e-12`.

The publication EBM display shows eight selected clinical/pathology main-effect functions: age, diagnosis year, Breslow thickness, exact mitotic rate, sex, anatomical site, histology, and ulceration. Breslow- and mitotic-recording-format functions remain in the fitted model but are not displayed. Categorical states with fewer than five fold-training observations are omitted. The ulceration-unknown state is also omitted from this selected-state display. These decisions and the omitted states are recorded in `figures_complete.json`; the plots are learned model functions, not independent effects or variable-importance rankings.

`primary_analysis/diagnostics.py` reproduces the calibration display from pooled fixed out-of-fold predictions. It saves the ten approximately equal-count bins for each of the four primary models in `calibration_by_decile.csv` and a 600-dpi `calibration_by_decile.png`. The plot is descriptive and is not a fitted calibration curve.
