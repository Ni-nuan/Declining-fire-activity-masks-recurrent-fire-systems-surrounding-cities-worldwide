# Code map and execution guide

## Recommended execution sequence

1. **Acquire public inputs.** Use `code/01_data_acquisition/scripts/` or download the cited versions directly from the providers in [DATA_SOURCES.md](DATA_SOURCES.md).
2. **Build the analytical panel.** Run `P3_build_fire_event_month_panel.py`, then `P33_multidimensional_fire_activity_validation.py` and the recurrence validation scripts in `code/02_core_identification/scripts/`.
3. **Validate recurrence.** Run the VIIRS and GFED workflows in `code/03_external_validation/scripts/`.
4. **Evaluate urban context.** Run WUI/FUA overlays, translated noncity comparisons, and distance controls in `code/04_wui_and_city_context/scripts/`.
5. **Characterize pathways.** Run mobility, fire-weather, crop-calendar, and supporting GPP analyses in `code/05_landscape_pathways/scripts/`.
6. **Assess coordination and urban relevance.** Run administrative, policy-evidence, and source-receptor modules in `code/06_governance/scripts/` and `code/07_source_receptor/scripts/`.
7. **Run sensitivity analyses.** Use `code/08_robustness/scripts/` for alternative metrics, cohorts, references, boundaries, assignments, and denominators.
8. **Reproduce figures.** Use `code/09_figures/scripts/` after the required intermediate products have been generated.

## Method-to-code map

| Analytical component | Primary scripts |
|---|---|
| City cohort, distance gradients, and event preparation | `scripts/main_distance_gradient_analysis.py`; `P3_build_fire_event_month_panel.py` |
| Annual multidimensional fire activity and recurrent classification | `P33_multidimensional_fire_activity_validation.py`; `P34_multidimensional_metric_sensitivity.py`; `P35_multidimensional_metric_component_ablation.py`; `P66_threshold_independent_persistence.py` |
| Aggregate trends, temporal portability, and spatial clustering | `P8_spatiotemporal_recurrence_null_validation.py`; `P15_grouped_spatial_temporal_validation.py`; `P43_multidimensional_spatial_clustering.py` |
| Independent active-fire and fire-carbon validation | `P31_independent_viirs_validation.py`; `P67_viirs_active_day_intensity_validation.py`; `P9_gfed5_recurrent_system_carbon_accounting.py`; `P16_gfed_allocation_cluster_sensitivity.py` |
| Formal WUI and functional-urban-area benchmarks | `P7_wui_near_edge_concordance.py`; `P39_multidimensional_formal_wui_context.py`; `P40_multidimensional_fua_context.py`; `P60_dual_formal_wui_context.py` |
| Matched noncity and distance controls | `P14_city_proximity_distance_control.py`; `P19_city_association_matched_controls.py`; `P20_city_association_activity_signature.py`; `P68_distance_gradient_negative_controls.py` |
| Landscape composition and mobility | `P22_landcover_availability_normalization.py`; `P38_multidimensional_spatial_mobility.py` |
| Fire-weather and crop-calendar pathways | `P54_multidimensional_fwi_robustness.py`; `P55_complete_fwi_robustness.py`; `P70_crop_calendar_fire_weather_pathways.py` |
| Administrative span and policy-evidence screening | `P37_multidimensional_administrative_coordination.py`; `P71_policy_case_admission_audit.py` |
| Event-day source-receptor analysis | `P23_event_day_source_receptor_connection.py`; `P69_raw_dimension_source_receptor_validation.py`; `P77_source_receptor_identification_upgrade.py` |
| Population, boundary, assignment, and denominator robustness | `P44_multidimensional_population_threshold_sensitivity.py`; `P57_multidimensional_unique_assignment.py`; `P58_multidimensional_reference_contract_sensitivity.py`; `P59_multidimensional_outer_limit_sensitivity.py`; `P76_fire_area_attribution_and_land_denominator.py`; `P78_historical_population_eligibility_audit.py` |
| Main and supplementary figures | `P45_multidimensional_main_figures.py`; `P47_multidimensional_supplementary_figures.py`; `P102_finalize_pnas_figure_package.py`; `P108_refine_fig1_spatial_pattern.py` |

Scripts write intermediate and final products beneath `outputs/`. The exact subdirectory is defined near the top of each script. Execute scripts from the repository root so logs and relative ancillary files remain easy to locate.

## Reproducibility boundaries

- The repository contains analysis code only; source and derived datasets are not tracked.
- Several global downloads require provider accounts or accepted terms.
- The policy-evidence assessment uses externally documented case information but is descriptive and is not a global causal policy estimator.
- The event-day source-receptor module estimates conditional associations and falsification diagnostics; it is not chemical plume attribution or a health-effect model.
