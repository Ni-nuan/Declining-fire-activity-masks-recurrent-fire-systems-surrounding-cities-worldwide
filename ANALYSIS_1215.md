# 1215 analysis and display index

Use the current figure and table numbers below. Earlier numbers in directory names identify archived source files. The analysis scripts retain their original 1204 suffix. The revisions through 1215 include the interpretation of Guo map zeros in Table S3.

## Check the release

From the repository root, with the analysis environment active, run

```sh
python scripts/verify_release.py
python scripts/reproduce_checkpoint_inputs.py
python scripts/replay_1215.py
```

The last command verifies the [new file hashes](source_data/1215/sha256.json) and reads only distributed evidence. It reconstructs Table S3 percentages from area totals, checks the two E18 outcomes from city-held-out predictions (including 1,999 paired city resamples within folds), and pools the E12 and E13-Lite coverage numerators and denominators. These checks start from derived records. They do not fit models or reassign satellite observations.

## Display crosswalk

Experiment codes refer to folders under [source_data/1215](source_data/1215/). The [displays](source_data/1215/displays/) directory contains additional plot and table inputs. “Old” refers to paths under the earlier [source_data](source_data/) release, whose script mapping remains in [CODE_MAP.md](CODE_MAP.md).

| Current figure | Source |
| --- | --- |
| 1A–D | Old 1A–D. E14-Lite compares archived and current matched controls. Use the current C3S-origin estimates for 1D. |
| 2A–C | Old 2A–C |
| 2D | Old S2 and S3, later recurrence and recent annual status |
| 2E | E18, detections_high. Early recurrence uses at least five of ten seasons in 2003–2012. Persistent VIIRS activity exceeds the annual reference in at least six of eleven UTC years during 2014–2024. |
| 3A–C | Old 3A–C |
| 3D | E12, full_source, 5 km, 20% budget. The two windows use separate historical selections. Later area includes new cells. |
| 4A–B | Old 4A–B |
| 4C | E13-Lite, q80, known source area pooled across cities. Compare historical and geographic lists of equal size. |
| S1 | dual_wui/near_edge_comparison.csv |
| S2 | displays/new_absolute_physical.csv and new_absolute_reference.csv |
| S3, S4 | Old S2, S3 respectively |
| S5 | displays/new_viirs_annual.csv, new_viirs_density_ratios.csv and E18 |
| S6, S7 | Old 2D–E and old S4 respectively |
| S8 | Old S5 and old 3D |
| S9 | E12, all four budgets, both time windows |
| S10 | Old S6 |

| Current table | Evidence in display order |
| --- | --- |
| S1, S2 | displays/new_trends_table.csv and old Table S1 |
| S3 | dual_wui/recurrent_comparison.csv, city_indexed, pooled_4p8_50km, event_area_km2, all_links. The 323 recurrent units contribute 664,122 links. Use Schug 10 m and Guo 30 m, zero as unmapped. |
| S4, S5 | Old Table S2, then identification_sensitivity, E06 (peer definitions) and E07-Lite (individual attributes) |
| S6, S7 | Old Table S3 and displays/new_metric_correlation_table.csv |
| S8 | Old Table S4 and E10, continuous VIIRS outcomes |
| S9 | E09, similar historical fire levels, and E19, adjustment for background differences |
| S10 | Old Table S5 and E18, persistent VIIRS activity |
| S11–S13 | Old Tables S6–S8 in order |
| S14 | Old Table S9 and E13-Lite |
| S15, S16 | Old Tables S10 and S11 |
| S17 | E01, outer distances from 30 to 75 km |
| S18 | E02, population thresholds including 500,000, and E03, historical eligibility with fixed geometry |
| S19 | E04, full or intersected event area and geometric or land denominators |

## Upstream execution

The following drivers live in [scripts/rebuild_v20260408](scripts/rebuild_v20260408/). Use a separate working directory with the original project layout and the required upstream stages populated. Preserve existing completed stages. The distributed summary folders are read-only evidence and cannot substitute for these inputs.

1. Run `build_si_dual_wui_points.py` and `build_si_identification_sensitivity.py` with the development panels, temporal classifications, ignition records, WUI rasters and associated provenance. Outputs go to `outputs/manuscript_assets/supplementary/_review_20261203`.
2. Run `run_core_supplement_1204.py` for E01–E04, E06, E09, E10 and E12. Stage `67_core_supplement_1204` uses the Atlas event and perimeter records, city and land geometries, annual classifications, temporal scores, VIIRS, grid allocations and recent eligibility records.
3. Run `run_final_supplement_1204.py` after stage 67 for E07-Lite, E13-Lite, E14-Lite, E18 and E19. Stage `68_final_supplement_1204` also requires fold membership, VIIRS monthly support, historical and recent administrative assignments, spatial null outputs and matched-control archives. E14-Lite requires historical panels listed in `final_supplement_city_controls_1204.py`. Its older Atlas estimates serve only as diagnostics.

Stage paths are relative to `outputs/rebuild_v20260408`. Full builds require external data and intermediate checkpoints, including local hash manifests. Public drivers omit checks of private Word documents and production artwork. Public code fingerprints therefore differ from the author archive. The released CSVs preserve the original numerical outputs. Use [data sources](DATA_SOURCES.md) and the [checkpoint guide](REPRODUCIBILITY.md) for upstream dependencies.
