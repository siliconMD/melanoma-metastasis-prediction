# Firth reproduction audit

The cleaned release workflow was executed against the independently verified 56,420-record primary artifact and independently validated on September 18, 2026. Its all-predictor association population contained the expected 49,403 records and 422 events.

The regenerated coefficient table had all 83 rows in the same model/term order as the previously verified private result. Every stored numeric field—coefficient, odds ratio, profile-likelihood limits, and P value—was exactly equal. The coefficient CSVs were byte-identical (SHA-256 `e4bec0a732a51f406656fa1c026e8dfd46c40a1466fcf6ca12bb740924a63570`), as were the fit-diagnostic CSVs (SHA-256 `3576e6e57e07407faffe0ee856f835aeed451fa5ca4a0b0020098dfae1b44001`).

The regenerated PNG hashes differ from the previously styled manuscript PNGs because the cleaned generator uses explicit current labels, filenames, dimensions, and rendering settings. The figures are generated directly from the byte-identical coefficient table; the independent validator checks their hashes against the release-run completion record. The manuscript-styled image files are not source evidence and are not distributed in this source-only release.
