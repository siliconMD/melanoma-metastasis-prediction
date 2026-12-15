"""Audit record identity and cohort accounting without modifying source data.

Patient ID in SEER is unique only within a registry.  Because the study export
does not contain SEER registry, this script treats the exported row—not Patient
ID—as the auditable unit and never deduplicates automatically.

The detailed CSV contains patient-level identifiers and must remain local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


RAW_EXPECTED_SHA256 = (
    "4f0cf83f16ea2bfa982081a6e4789f9f85e795f1e2218891fbd05547d69097e6"
)


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def audit(raw_path: Path, run_path: Path, output_path: Path) -> dict:
    if sha256(raw_path) != RAW_EXPECTED_SHA256:
        raise ValueError("Raw export hash does not match the locked study export")

    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    derived = pd.read_csv(run_path / "all_derived.csv.gz", low_memory=False)
    cohort = pd.read_csv(run_path / "cohort.csv.gz", low_memory=False)

    if raw.shape != (59191, 48):
        raise ValueError(f"Unexpected raw-export shape: {raw.shape}")
    if len(derived) != len(raw):
        raise ValueError("Derived data do not contain one row per exported row")
    if not derived["source_row_index"].equals(pd.Series(range(len(raw)))):
        raise ValueError("Derived source-row indices do not align to the export")

    # Mutually exclusive accounting of every exported row.
    final_rows = set(cohort["source_row_index"].astype(int))
    known_valid = derived["analytic_eligible"].astype(bool)
    unknown_m = derived["outcome_m1"].isna()
    failed_contract = derived["outcome_m1"].notna() & ~known_valid
    excluded_primary = known_valid & ~derived["source_row_index"].isin(final_rows)
    final = derived["source_row_index"].isin(final_rows)
    categories = {
        "Final analytical cohort": final,
        "Known M; excluded by primary-tumor/site criteria": excluded_primary,
        "Known M; failed eligibility or required-field validation": failed_contract,
        "M stage unavailable": unknown_m,
    }
    membership = sum(mask.astype(int) for mask in categories.values())
    if not membership.eq(1).all():
        raise ValueError("Cohort-accounting categories are not exhaustive/disjoint")

    accounting = []
    for label, mask in categories.items():
        part = derived.loc[mask]
        accounting.append(
            {
                "group": label,
                "n": int(len(part)),
                "m0": int(part["outcome_m1"].eq(0).sum()),
                "m1": int(part["outcome_m1"].eq(1).sum()),
                "unknown_m": int(part["outcome_m1"].isna().sum()),
            }
        )

    failed_columns = [
        "age_outside_protocol",
        "year_outside_protocol",
        "histology_outside_protocol",
        "site_outside_protocol",
        "sequence_outside_protocol",
        "breslow_invalid_raw",
        "ulceration_invalid_raw",
        "mitotic_invalid_raw",
    ]
    failed_details = derived.loc[
        failed_contract,
        ["source_row_index", "patient_id", "outcome_m1"] + failed_columns,
    ].copy()
    failed_details_csv = output_path.with_name(
        output_path.stem + "_failed_required_validation_LOCAL_ONLY.csv"
    )
    failed_details.to_csv(failed_details_csv, index=False)

    # Sequential breakdown of the 2,218 records excluded after required-field
    # validation. This matches the final cohort construction order.
    valid = derived.loc[known_valid].copy()
    remaining = pd.Series(True, index=valid.index)
    exclusion_steps = []
    step_masks = [
        ("T0/Tis", valid["t_full"].isin(["T0", "TIS"])),
        ("Summary stage in situ", valid["summary_in_situ_flag"].astype(bool)),
        ("No primary tumor found", valid["breslow_no_tumor"].astype(bool)),
        (
            "Unspecified skin site (C44.9)",
            valid["primary_site"].str.startswith("C44.9", na=False),
        ),
    ]
    for label, condition in step_masks:
        removed = remaining & condition
        exclusion_steps.append(
            {
                "reason": label,
                "n": int(removed.sum()),
                "m0": int(valid.loc[removed, "outcome_m1"].eq(0).sum()),
                "m1": int(valid.loc[removed, "outcome_m1"].eq(1).sum()),
            }
        )
        remaining &= ~condition
    if int(remaining.sum()) != len(cohort):
        raise ValueError("Sequential exclusions do not reproduce the final cohort")

    # Repeated Patient IDs are expected across registries and cannot identify
    # duplicates without the omitted registry field.
    id_counts = raw["Patient ID"].value_counts(dropna=False)
    repeated_ids = id_counts[id_counts > 1]

    # Enumerate full-row matches, but do not label them duplicate patients:
    # identical exported rows can belong to different registries.
    full_match = raw.duplicated(keep=False)
    row_hash = pd.util.hash_pandas_object(raw, index=False)
    detailed_rows = []
    for group_number, (_, indices) in enumerate(
        row_hash[full_match].groupby(row_hash[full_match]).groups.items(), start=1
    ):
        indices = list(map(int, indices))
        reference = raw.iloc[indices[0]]
        # Guard against an unlikely pandas-hash collision.
        if not all(raw.iloc[i].equals(reference) for i in indices):
            raise RuntimeError("Hash collision encountered in full-row comparison")
        for index in indices:
            derived_row = derived.iloc[index]
            detailed_rows.append(
                {
                    "full_row_match_group": group_number,
                    "source_row_index": index,
                    "patient_id": raw.iloc[index]["Patient ID"],
                    "group_size": len(indices),
                    "diagnosis_year": raw.iloc[index]["Year of diagnosis"],
                    "m_stage": derived_row["m_stage"],
                    "outcome_m1": derived_row["outcome_m1"],
                    "in_final_cohort": bool(index in final_rows),
                }
            )

    details = pd.DataFrame(detailed_rows)
    folds = pd.read_csv(run_path / "folds.csv.gz", low_memory=False)
    details = details.merge(
        folds[["source_row_index", "exact_record_group", "outer_fold"]],
        on="source_row_index",
        how="left",
        validate="one_to_one",
    )
    grouped_fold_check = details.groupby("full_row_match_group").agg(
        exact_record_groups=("exact_record_group", "nunique"),
        outer_folds=("outer_fold", "nunique"),
    )
    full_matches_kept_together = bool(
        grouped_fold_check.eq(1).all(axis=None)
    )
    if not full_matches_kept_together:
        raise ValueError("Fully matching exported rows were split across folds")
    detailed_csv = output_path.with_name(
        output_path.stem + "_full_row_matches_LOCAL_ONLY.csv"
    )
    details.to_csv(detailed_csv, index=False)

    result = {
        "raw_path": str(raw_path),
        "raw_sha256": sha256(raw_path),
        "run_path": str(run_path),
        "export_rows": int(len(raw)),
        "export_columns": int(raw.shape[1]),
        "patient_id_distinct": int(raw["Patient ID"].nunique(dropna=False)),
        "repeated_patient_id_values": int(len(repeated_ids)),
        "rows_with_repeated_patient_id": int(repeated_ids.sum()),
        "full_row_match_groups": int(details["full_row_match_group"].nunique()),
        "rows_in_full_row_match_groups": int(len(details)),
        "additional_full_row_matches_beyond_one_per_group": int(
            len(details) - details["full_row_match_group"].nunique()
        ),
        "full_row_match_m1_events": int(details["outcome_m1"].fillna(0).sum()),
        "full_row_match_rows_in_final_cohort": int(details["in_final_cohort"].sum()),
        "full_row_matches_kept_in_one_exact_group_and_fold": full_matches_kept_together,
        "cohort_accounting": accounting,
        "primary_tumor_site_exclusion_steps": exclusion_steps,
        "detailed_local_only_csv": str(detailed_csv),
        "failed_validation_local_only_csv": str(failed_details_csv),
        "interpretation": (
            "Patient ID is registry-local and registry is absent. Retain all exported "
            "rows, keep fully matching modeled records in the same validation fold, "
            "and report records rather than unique patients. Do not deduplicate by "
            "Patient ID or by equality across the 48 exported fields."
        ),
    }
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.raw.resolve(), args.run.resolve(), args.output.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
