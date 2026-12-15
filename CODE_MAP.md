# Code map

For current numbering and the 13 additional experiments, use the [1215 crosswalk](ANALYSIS_1215.md). The tables below retain the original release labels.

Module names in the tables refer to `.py` files under [`scripts/rebuild_v20260408`](scripts/rebuild_v20260408/). Stage names refer to subdirectories of the untracked `outputs/rebuild_v20260408/`. These paths record the executed sequence and local input handoffs. [Reproducibility](REPRODUCIBILITY.md) identifies steps that need local checkpoints.

| Materials and Methods | Principal modules | Inputs | Stage outputs |
| --- | --- | --- | --- |
| Study design and analytical framework | `audit_fig1a_readiness`, `smoke_test_2003`, `prepare_result2_recent_holdout` | GHSL fixed centers and polygons; GFA local-season inputs and calendars | `00_readiness`, `01_smoke_2003`, eligibility registry in `20_result2_recent_holdout` |
| Annual fire activity and recurrence | `build_fig1a_development`, `build_fig1c_development` and dynamically imported `P33` | Ignitions, event properties and land cover, geometric denominators; annual activity cache | `02_fig1a_development`, `04_fig1c_development` |
| WUI and matched noncity landscapes | `build_fig1b_development`, `build_recurrent_ignition_wui`, `build_fig1d_development`, `build_fig1d_c3s_origin` | WUI VRT and tiles, C3S snapshots, matched noncity design and common support | `03_fig1b_development`, `05_fig1d_development/c3s_origin_v2`, `06_recurrent_ignition_wui` |
| Randomization, temporal persistence and spatial clustering | `build_fig1c_temporal_increment`, `build_result2_matched_null`, `build_result2_stable_propensity`, `build_result2_history_baseline`, `build_result2_joint_history`, `build_result2_spatial`, `build_result2_threshold_dependence`, `build_result2_recent_holdout` | Frozen annual unit histories, fixed control variables, city coordinates, eligible 2023–2024 Atlas records | Stages `07`–`11` and `20`; `04_fig1c_development/temporal_increment` |
| Independent VIIRS active-fire assessment | `validate_result2_viirs`, `verify_result2_viirs` | Early labels, matched bands, 132 C2.04 monthly containers | `66_result2_viirs_cross_sensor` |
| Extreme fire weather, harvest timing and spatial reuse | `build_result3_landscape_composition`, `recover_result3_fire_seasons`, `compare_result3_weather_windows`, `fit_result3_weather_response`, `extend_result3_weather_response`, `build_result3_crop_timing`, `extend_result3_crop_timing`, `build_result3_event_geometry_library`, `build_result3_spatial_grid`, `build_result3_extended_spatial` | Fixed stage-4 units, tile calendars, FWI values, crop-calendar records, verified event perimeters and later-season eligibility | `12_result3_landscape_composition`, `16_result3_weather_response`, `24_result3_event_geometry_library`, `28_result3_extended_spatial`, `30_result3_extended_crop_timing`, `32_result3_extended_weather_response` |
| Administrative attribution and source coverage | `resume_result4_boundary_pilot`, `build_result4_development_sources`, `build_result4_recent_administrative`, `build_result4_precision_production` | Eligible recurrent units, frozen geoBoundaries files including explicitly adopted exceptions, linked perimeters | `38_result4_boundary_adopted_pilot`, `40_result4_development_sources`, `41_result4_recent_administrative`, `43_result4_areal_allocation/run_v6_global_1mm` |
| Daily fire activity and urban PM₂.₅ | `build_result4_daily_receiver_inputs`, `extract_result4_daily_viirs`, `materialize_result4_wind_endpoint`, `build_result4_daily_source_inputs`, `check_result4_daily_fit_design`, `fit_result4_daily_pm`, `build_result4_ground_monitor_coverage`, `fit_result4_ground_monitor_comparison` | Fixed 12 cities, validated hourly wind and daily controls, CAMS 3-hour values, VIIRS links, eligible AirData/EEA records | `59`–`65`; PM coefficient/contrast outputs in `64_result4_daily_pm_fit` |

| Display | Producer or plotting component | Public evidence |
| --- | --- | --- |
| Fig. 1A–D | `draw_fig1a_development`, `draw_fig1b_development`, `draw_fig1c_development`, `draw_fig1d_c3s_origin` | [Fig. 1 panel data](source_data/main_figures/) |
| Fig. 2A–E | `draw_result2_null_comparison_v2`, `draw_result2_temporal_v5`, `draw_result2_history_baseline`, `draw_result2_spatial_v2`; final A–E layout and maps in `polish_main_figures` | [Fig. 2 panel data](source_data/main_figures/) |
| Fig. 3A–D | `draw_result3_landscape_composition_v2`, `draw_result3_extended_figures` | [Fig. 3 panel data](source_data/main_figures/) |
| Fig. 4A–B | `draw_result4_jurisdiction_case`, `draw_result4_coverage_and_pm_timing` | [Fig. 4 panel data](source_data/main_figures/) |
| Main figure assembly | `polish_main_figures`, `center_main_figure_legends` | Plotting outputs and local inputs described in [Reproducibility](REPRODUCIBILITY.md) |
| Fig. S1 | `draw_fig1c_development` | [`FigS1`](source_data/supplementary_figures/FigS1/) |
| Fig. S2 | `draw_result2_joint_history` | [`FigS2`](source_data/supplementary_figures/FigS2/) |
| Fig. S3 | `draw_result2_recent_holdout` | [`FigS3`](source_data/supplementary_figures/FigS3/) |
| Fig. S4 | `draw_result3_extended_figures` | [`FigS4`](source_data/supplementary_figures/FigS4/) |
| Fig. S5 | `draw_result3_spatial_dynamics`, `draw_result3_extended_figures` | [`FigS5`](source_data/supplementary_figures/FigS5/) |
| Fig. S6 | `draw_result4_coverage_and_pm_timing` | [`FigS6`](source_data/supplementary_figures/FigS6/) |
| Table S1 | `build_recurrent_ignition_wui` | [`TableS1`](source_data/supplementary_tables/TableS1/) |
| Table S2 | `build_result2_threshold_dependence` | [`TableS2`](source_data/supplementary_tables/TableS2/) |
| Table S3 | `build_result2_stable_propensity` | [`TableS3`](source_data/supplementary_tables/TableS3/) |
| Table S4 | `build_result2_history_baseline` | [`TableS4`](source_data/supplementary_tables/TableS4/) |
| Table S5 | `validate_result2_viirs` | [`TableS5`](source_data/supplementary_tables/TableS5/) |
| Table S6 | `extend_result3_weather_response` | [`TableS6`](source_data/supplementary_tables/TableS6/) |
| Table S7 | `extend_result3_crop_timing` | [`TableS7`](source_data/supplementary_tables/TableS7/) |
| Table S8 | `build_result4_precision_production` | [`TableS8`](source_data/supplementary_tables/TableS8/) |
| Table S9 | `build_result4_recent_administrative` | [`TableS9`](source_data/supplementary_tables/TableS9/) |
| Table S10 | `fit_result4_daily_pm` | [`TableS10`](source_data/supplementary_tables/TableS10/) |
| Table S11 | `fit_result4_ground_monitor_comparison` | [`TableS11`](source_data/supplementary_tables/TableS11/) |

The [manifest](source_data/manifest.csv) gives file-level upstream paths and data fields. Supplementary Methods 1–10 follow the same order as the main workflow, with separate extended methods for cohort/eligibility, annual activity, WUI/controls, randomization, temporal evaluation, clustering/VIIRS, weather/harvest, spatial reuse, administration, and air quality.

Two earlier repository scripts, `P36_multidimensional_downstream_integration.py` and `P45_multidimensional_main_figures.py`, are retained as historical references for the development readiness audit. Their standalone legacy analyses are outside the revised workflow.

The [checkpoint registry](config/checkpoint_registry.csv) identifies the principal file-level dependencies and their producing and consuming stages. The separate [analysis-input manifest](source_data/analysis_inputs/manifest.csv) describes the released projections. `scripts/reproduce_checkpoint_inputs.py` calls the production peer-reference and recurrence helpers, the calendar eligibility function, the beta-binomial predictor, and the administrative evaluation and summary functions. The original stage entry points retain their frozen integrity contracts.
