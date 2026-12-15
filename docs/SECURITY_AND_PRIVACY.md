# Security, privacy, and release policy

## Never publish

- Raw or derived SEER record-level data
- Patient identifiers or record-level fold assignments
- Patient-level predictions
- Fitted models or serialized preprocessing objects
- Runtime logs containing local paths
- External model checkpoints
- Temporary virtual environments or dependency caches
- Private run manifests that disclose local paths

Fitted TabICLv2 objects may retain training context and are treated as sensitive. SEER access remains governed by its data-use agreement; the MIT License covers only original project code.

## Local execution safeguards

Run outputs must be a new directory outside the repository and outside the raw-data directory. Source hashes, input hashes, checkpoint hashes, cohort/fold checks, and artifact hashes are recorded in the private run. Supported telemetry is disabled. Release packaging must use an explicit source allowlist or pass `scripts/privacy_check.py`.

## Incident prevention

Before each public commit:

1. Run all source-only tests.
2. Run `python -B scripts/privacy_check.py .` from the repository root.
3. Inspect `git status` and `git diff --cached --stat`.
4. Confirm no file was force-added against `.gitignore`.
5. Confirm the public data-availability statement does not promise results that the committed source cannot reproduce.

