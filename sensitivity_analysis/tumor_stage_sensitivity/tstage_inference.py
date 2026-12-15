"""Create deterministic conditional intervals for the verified T-stage sensitivity.

This reporting-only step does not fit, tune, or select a model.  It applies
the same five-fold exact-record-group bootstrap (2,000 draws; seed 20260995)
used for the locked primary analysis to fixed out-of-fold predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from primary_analysis import metrics

DRAW_COUNT = 2000
SEED = 20260995
REPRESENTATIONS = ("simple_t", "detailed_t", "components")
MODELS = ("lr", "ebm", "mlp", "ensemble")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(data: pd.DataFrame, column: str) -> np.ndarray:
    caches = []
    for fold in range(5):
        frame = data.loc[data.outer_fold.eq(fold)]
        codes, groups = pd.factorize(frame.exact_record_group, sort=True)
        plan = metrics.plan(
            frame.outcome_m1.to_numpy(int), frame[column].to_numpy(),
            frame.source_row_index.to_numpy(),
        )
        caches.append((codes, len(groups), plan))
    rng = np.random.default_rng(SEED)
    values = np.zeros((DRAW_COUNT, len(metrics.METRICS)))
    for draw in range(DRAW_COUNT):
        for codes, n_groups, plan in caches:
            weights = np.bincount(
                rng.integers(0, n_groups, n_groups), minlength=n_groups
            )[codes]
            values[draw] += metrics.weighted_metrics(plan, weights) / 5
    if not np.isfinite(values).all():
        raise RuntimeError("Bootstrap produced a non-estimable draw")
    return values


def main(run_path: str) -> None:
    run = Path(run_path).resolve()
    verification = json.loads((run / "verification.json").read_text())
    if verification.get("status") != "verified":
        raise RuntimeError("T-stage predictions are not verified")
    assembly = json.loads((run / "assembly.json").read_text())
    prediction_path = run / "predictions.csv.gz"
    if digest(prediction_path) != assembly["predictions_sha256"]:
        raise RuntimeError("Prediction hash differs from verified assembly")
    data = pd.read_csv(prediction_path, float_precision="round_trip")
    rows = []
    for representation in REPRESENTATIONS:
        for model in MODELS:
            column = f"{representation} | {model}"
            fold_values = []
            for fold in range(5):
                frame = data.loc[data.outer_fold.eq(fold)]
                fold_values.append(metrics.weighted_metrics(
                    metrics.plan(frame.outcome_m1.to_numpy(int), frame[column].to_numpy(),
                                 frame.source_row_index.to_numpy()),
                    np.ones(len(frame)),
                ))
            point = np.mean(fold_values, axis=0)
            samples = bootstrap(data, column)
            np.savez_compressed(
                run / f"{representation}__{model}.tstage_bootstrap.npz",
                values=samples,
                predictions_sha256=assembly["predictions_sha256"],
            )
            interval = np.quantile(samples, [0.025, 0.975], axis=0)
            row = {"representation": representation, "model": model}
            for index, name in enumerate(metrics.METRICS):
                row[f"mean_fold_{name}"] = point[index]
                row[f"mean_fold_{name}_lower95"] = interval[0, index]
                row[f"mean_fold_{name}_upper95"] = interval[1, index]
            rows.append(row)
            print(f"Reported {column}", flush=True)
    result = pd.DataFrame(rows)
    output = run / "tstage_results.csv"
    result.to_csv(output, index=False)
    (run / "tstage_inference_status.json").write_text(json.dumps({
        "status": "complete",
        "draws": DRAW_COUNT,
        "seed": SEED,
        "interval_scope": "Conditional on fixed verified out-of-fold predictions; not a full-refit interval",
        "predictions_sha256": assembly["predictions_sha256"],
        "output_sha256": digest(output),
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    main(parser.parse_args().run)
