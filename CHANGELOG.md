# Changelog

## 1215 manuscript alignment

- Add 13 supplementary analyses, dual-map ignition comparisons and the current figure and table crosswalk.
- Add checks for VIIRS persistence, spatial coverage, jurisdiction coverage and WUI extent shares. Preserve earlier checkpoints.

## Checkpoint reproducibility audit

- Add a file-level checkpoint registry and a separate, hash-bound manifest for released analysis inputs.
- Replay development recurrence and MFAD, recent calendar eligibility, the stable-propensity baseline, and recent administrative portfolio coverage from those inputs.
- Document the verified reproduction level for each module and the remaining prerequisites for raw-data reconstruction.

## 2026 manuscript revision

- Pin Global Fire Atlas v20260408 and twenty discovery fire seasons (2003–2022), with a separate 2023–2024 evaluation where eligible.
- Add the rebuilt matched-control, annual peer-reference, randomization, temporal evaluation, local clustering and independent VIIRS workflows.
- Update extreme-weather, crop-calendar, spatial-reuse, administrative-source and daily PM₂.₅ analyses. Preserve the ground-monitor comparison in the supplement.
- Add the distributed source data for main figures, supplementary figures and supplementary tables, with hashes and quantity definitions.
- Limit the working tree to code used or referenced by the revised workflow. Earlier research remains traceable through the repository history.
