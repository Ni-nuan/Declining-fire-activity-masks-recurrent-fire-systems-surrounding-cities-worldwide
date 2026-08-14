**This code-related work is currently in the submission stage and should not be used casually before it is officially accepted.**

# Declining fire activity masks recurrent fires across landscapes around cities worldwide

This repository contains the analysis and figure-reproduction code accompanying the manuscript **“Declining fire activity masks recurrent fires across landscapes around cities worldwide.”** It is a code-only release: no research data, manuscript files, credentials, or private policy/reference materials are distributed here.

## Study overview

The study asks whether declining aggregate fire activity can conceal landscapes that burn repeatedly around major cities. It analyzes 22 Global Fire Atlas fire-season years (2002–2023) for 524 Global Human Settlement Layer urban centers with at least one million residents in 2025.

The 0–4.8 km band is used as a geometric near-edge comparator. The primary recurrent-fire analysis uses two surrounding-landscape zones, 4.8–25 km and 25–50 km, producing 1,048 city-zone units. Annual fire activity combines:

- ignition-attributed final mapped fire-area density;
- cumulative event-duration density; and
- coarsened activity density based on unique 5 km by 7-day units.

A unit is classified as recurrent when at least two attributes exceed their leave-one-out contemporaneous fire-active peer references in at least 11 of 22 years. Subsequent analyses evaluate temporal portability, spatial clustering, independent VIIRS and GFED validation, overlap with two global wildland–urban interface (WUI) products and functional urban areas, matched noncity controls, landscape pathways, fire weather, crop-calendar timing, source mobility, administrative span, and event-day cityward PM2.5 associations.

The framework complements rather than replaces WUI assessment. WUI maps identify settlement–vegetation contact; this workflow screens wider agricultural and open-vegetation landscapes for persistent regional fire sources that may require pathway-specific and cross-jurisdictional monitoring.

## Repository structure

```text
code/
  01_data_acquisition/          Public-data download and inspection scripts
  02_core_identification/       Annual metrics, recurrence, trends, clustering
  03_external_validation/       VIIRS and GFED validation
  04_wui_and_city_context/      WUI/FUA overlays, distance and noncity controls
  05_landscape_pathways/        Fire weather, crop timing, mobility, GPP audit
  06_governance/                Administrative and policy-evidence analyses
  07_source_receptor/           Wind-directed fire and urban PM2.5 analyses
  08_robustness/                Metric, cohort, boundary, and assignment tests
  09_figures/                   Main and supplementary figure construction
scripts/
  main_distance_gradient_analysis.py
```

The original `Pxx` identifiers are retained to preserve traceability to the analytical record. See [CODE_MAP.md](CODE_MAP.md) for the method-to-code map and recommended execution order.

## Environment

The analyses were developed under Python 3.10. A reproducible environment can be created with Conda:

```bash
conda env create -f environment.yml
conda activate recurrent-city-fires
```

Alternatively:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Geospatial installations are generally more reliable through Conda because GDAL, PROJ, GEOS, and NetCDF binaries must be mutually compatible. Final SVG rendering also uses Node.js and Sharp:

```bash
npm install
```

## Data access and local layout

All input datasets are publicly available from their original providers. Dataset names, versions, DOI links, and the corresponding download scripts are listed in [DATA_SOURCES.md](DATA_SOURCES.md). Provider licenses and access conditions remain in force.

The scripts resolve the repository root from their own location and expect local inputs under `data/` and generated products under `outputs/`. Both directories are excluded from Git. Some download services require the user to accept provider terms or create a local API configuration such as `.cdsapirc`; private credentials must never be committed.

Because several global raster and reanalysis products are large, the complete pipeline is intended to be run in stages. Start with the cohort, event, and annual-metric workflow, then run the validation and pathway modules needed for a target figure or table.

## Reproduction scope

This release provides the scientific analysis and figure-generation code used in the study. Exact numerical reproduction requires the public source datasets, their cited versions, and the local directory layout described above. Derived data products are not redistributed in this repository.

## Citation

Please cite the associated article once its bibliographic record is available. Repository DOI and article citation information will be added after archival release.
