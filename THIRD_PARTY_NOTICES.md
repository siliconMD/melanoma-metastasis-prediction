# Third-party notices

## Software and model checkpoint

The analysis imports installed packages including NumPy, SciPy, pandas, scikit-learn, Interpret, CatBoost, PyTorch, and R's logistf. The [environment files](environment/) record package versions for reproduction. Each dependency is governed by its own license. Retain applicable license and copyright notices if you redistribute these dependencies.

The workflow uses the TabICLv2 classification interface and requires the separately obtained `tabicl-classifier-v2-20260212.ckpt` checkpoint. Consult the [TabICL source license](https://github.com/soda-inria/tabicl/blob/main/LICENSE) for the code and the [TabICLv2 model card](https://huggingface.co/jingang/TabICL) for the checkpoint. The model card lists BSD 3-Clause. The published release excludes the checkpoint.

## Project code and SEER data

The project’s original code is covered by the [MIT License](LICENSE). SEER Research Data are available to qualified researchers under a separate data-use agreement. The published source release excludes SEER records, record identifiers, individual predictions, fitted models, run logs, and external checkpoints. See the [paper’s data availability statement](https://doi.org/10.1016/j.jid.2026.10.034).
