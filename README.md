This code-related work is currently in the submission stage and can not be used before it is officially accepted

# Declining fire activity masks recurrent fire landscapes surrounding cities worldwide

**Current release** · [1215 display index and reproduction steps](ANALYSIS_1215.md) cover four main figures, ten supplementary figures and nineteen tables. Run `python scripts/replay_1215.py` to check the additional evidence. The original file names retain earlier display numbers.

This repository supports the revised study of recurrent fire activity around major cities. The analysis uses Global Fire Atlas v20260408 and 524 urban centers with a reported 2025 population of at least one million. The 4.8–25 km and 25–50 km bands form 1,048 city–zone units. The 0–4.8 km band is a geometric near-edge comparator for the wildland–urban interface analysis.

In 2003–2022, a unit was recurrent when at least two of three annual fire attributes exceeded their contemporaneous peer references in at least ten of twenty fire seasons. The years 2023 and 2024 support later-period evaluation and selected extensions. Fire-season labels in the Atlas use local calendars. VIIRS and PM₂.₅ products use UTC calendar time. See [the workflow](REPRODUCIBILITY.md) for sample and period changes by analysis.

The three annual attributes are mapped fire extent, cumulative event duration, and activity frequency. For seasons meeting the annual rule, multidimensional fire-activity deviation (MFAD) averages the positive natural-log ratios of each attribute to its peer reference, with zero contributions from attributes at or below their references. Other seasons contribute zero. MFAD summarizes relative magnitude after classification. The recurrence label comes from the count of above-reference seasons.

| Path | Contents |
| --- | --- |
| [`scripts/rebuild_v20260408/`](scripts/rebuild_v20260408/) | Analysis and plotting code from the versioned rebuild, with original script names |
| [`code/`](code/) | Selected existing `Pxx` inputs and public acquisition utilities |
| [`source_data/manifest.csv`](source_data/manifest.csv) | Display-level source files, generator paths, units, fields, and SHA-256 hashes |
| [`source_data/analysis_inputs/`](source_data/analysis_inputs/) | Frozen analytical inputs for selected statistical replays, with a separate manifest |
| [`config/checkpoint_registry.csv`](config/checkpoint_registry.csv) | Audited checkpoint roles, released inputs and remaining dependencies |
| [`config/`](config/) | Frozen study settings and input records used for access and validation |
| [`CODE_MAP.md`](CODE_MAP.md) | Manuscript and supplement coverage by analysis stage |
| [`DATA_SOURCES.md`](DATA_SOURCES.md) | Product versions, providers and retrieval requirements |

Start with the bundled tables and the lightweight verification command:

```sh
python scripts/verify_release.py
```

With the analysis environment installed, `python scripts/replay_display_panels.py` redraws Fig. 1B and Fig. 2A–C using the bundled CSVs.

`python scripts/reproduce_checkpoint_inputs.py` recomputes development recurrence and MFAD, later calendar eligibility, the stable-propensity baseline, and recent administrative coverage from the released inputs. See the [verified scope by module](REPRODUCIBILITY.md#verified-reproduction-levels).

Python 3.12 was used for the rebuild. `environment.yml` describes the conda environment. `requirements.txt` is a version record for the Python packages. Geospatial builds with compatible GDAL, PROJ and GEOS libraries are needed for local raw-data workflows. [Reproducibility notes](REPRODUCIBILITY.md) describe the available execution paths and the additional inputs required by the original checkpointed workflow.

The repository distributes study-derived display data and selected code. Obtain provider data from the original repositories using their access terms and retain the cited versions. The manuscript is under preparation. The article citation and archival identifier will be recorded when available.
