# Reproducibility

## Check the distributed evidence

Use Python 3.12 from the repository root to run `python scripts/verify_release.py`. This standard-library check verifies every distributed data file against its SHA-256 and row count, checks the display-to-code references, and reconciles selected headline values directly with their frozen display inputs. The evidence files are the numerical inputs underlying the display, including full-precision values. The threshold and period examples in this document describe the revised analysis.

With the analysis dependencies installed, use the following commands for numerical and rendering checks. The first command runs 41 existing tests using small synthetic or temporary inputs. The second writes a one-page PDF for Fig. 1B and a one-page PDF for Fig. 2A–C to `outputs/display_replay/`. It checks the plotted values and Fig. 2 panel alignment. Use `--output` to choose another destination. The replay uses a fallback font when Arial is unavailable.

```sh
python -m unittest discover -s scripts/rebuild_v20260408 -p 'test_*.py'
python scripts/replay_display_panels.py
```

## Prepare a local analysis environment

```sh
conda env create -f environment.yml
conda activate recurrent-city-fires
```

The environment file is a compatible package specification. The exact Python package versions observed in the Windows `nx` analysis environment are listed in `requirements.txt`. The environment was not rebuilt from scratch during public packaging. The reproduction directory is local to the clone. The scripts keep the original `data/` and `outputs/rebuild_v20260408/` relative layouts. Set `PYTHONUTF8=1` on Windows if a shell defaults to a legacy code page. Acquisition scripts that use CDS/EWDS use a user's own provider configuration and agreement acceptance. Keep credentials outside the repository. See [DATA_SOURCES.md](DATA_SOURCES.md) and the [archive configuration](config/analysis.json).

## Dependency order

1. Download the versioned Atlas ignition and perimeter files and the GHSL boundaries. Supply the recorded baseline inputs for the fixed cohort and inherited geometry helpers. Run the discovery pipeline on local fire seasons 2003–2022.
2. Create the near-edge WUI and matched noncity products. The controls use the existing candidate catalogue and pair-support inputs. Build the temporal comparison, null distributions, stability benchmark and spatial ranks from the discovery outputs. Evaluate 2023 and 2024 only after freezing the discovery outputs and checking the local fire-season calendar. The later-window cohort contains 1,046 units.
3. Build the 2014–2024 UTC VIIRS validation. Follow the weather-calendar, harvest support and perimeter-identity checkpoints to extend the pathway and spatial analyses through the 2024 fire season for the relevant eligible samples.
4. Assemble administrative point assignments and fixed historical portfolios before evaluating later coverage. The primary assignment attributes full event extent by ignition point. The supplement contains the separate areal-allocation comparison. The 12-city PM model uses 2013–2024 UTC daily series after the ERA5/CAMS support-date and VIIRS-link checks. Use the separate ground-station route for the common-date comparison.
5. Use the plot functions listed in [CODE_MAP.md](CODE_MAP.md). Original panel assembly uses component files from the preceding plotting stages, fonts with suitably licensed availability, and the local plotting QA modules (`audit_panel_alignment` and `visual_qa`, available through `PYTHONPATH` or a common `CITY_FIRE_FIGURE_QA_DIR`). `CITY_FIRE_FONTS` points to a directory containing the Arial fonts used to assemble the main plates. No publication document assembly runs in this checkout.

`python scripts/download_gfa_assets.py` lists the pinned Atlas files and checksums. Add `--download` to retrieve and verify the two main archives, or `--download --all` to include the ancillary files and write the readiness manifest. The manifest records the original candidate holdout window of 2023–2025. The later calendar eligibility test restricts the actual holdout comparison to 2023–2024.

## Checkpoints and execution coverage

The `build_*`, `prepare_*` and `verify_*` files are source-level provenance for the frozen research workflow. Many stages enforce existing hash-bound checkpoints under `outputs/rebuild_v20260408/`. A few also hash historical baseline files and method notes. The public edition relocates references to the latter under `inputs/checkpoints/`. These input directories are ignored by Git. The complete checkpoint files, signed internal stage contracts, binaries and large geospatial caches are not distributed. Scripts that require them will stop until the matching inputs are present. This includes local fire-season eligibility, original matching scaffolding, per-event perimeter inputs, boundary adoption and PM timing. The checked-in `source_data/` tables are for result inspection and are not sufficient as replacement checkpoint inputs.

Public packaging verified source hashes and table values, ran the 41 focused tests, and replayed the Fig. 1B and Fig. 2A–C panels. Original research verification produced the numerical checkpoints. End-to-end execution against the global archives, GRIB decoding in this environment, and exact assembly of the full figure plates remain untested in the public checkout. See the [display data manifest](source_data/manifest.csv) for the verified file-level scope.
