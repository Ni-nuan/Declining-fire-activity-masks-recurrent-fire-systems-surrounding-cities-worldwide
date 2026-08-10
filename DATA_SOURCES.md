# Public data sources

This repository does not redistribute research data. The analysis uses the following public datasets; users should obtain them from the cited providers and comply with each provider's license and access requirements.

| Dataset | Role in the analysis | Public source |
|---|---|---|
| Updated Global Fire Atlas v20240409 | Event extent, duration, spread, ignition location, and start date | [Zenodo, DOI 10.5281/zenodo.11400062](https://doi.org/10.5281/zenodo.11400062) |
| MODIS MCD64A1 Collection 6.1 | Burned-area lineage of the Global Fire Atlas | [NASA LP DAAC, DOI 10.5067/MODIS/MCD64A1.061](https://doi.org/10.5067/MODIS/MCD64A1.061) |
| MODIS MCD12Q1 Collection 6.1 | Dominant event-landscape classification | [NASA LP DAAC, DOI 10.5067/MODIS/MCD12Q1.061](https://doi.org/10.5067/MODIS/MCD12Q1.061) |
| GHSL Urban Centre Database R2024A V1.1 | Global city cohort and urban-center geometries | [European Commission JRC, DOI 10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd](https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd) |
| GHSL Functional Urban Areas R2019A | Functional-urban-area benchmark | [European Commission JRC, DOI 10.2905/347F0337-F2DA-4592-87B3-E25975EC2C95](https://doi.org/10.2905/347F0337-F2DA-4592-87B3-E25975EC2C95) |
| Global WUI dataset (10 m) | Primary formal-WUI benchmark | [Zenodo, DOI 10.5281/zenodo.7941460](https://doi.org/10.5281/zenodo.7941460) |
| Independent global WUI dataset (30 m) | Second formal-WUI benchmark | [Zenodo, DOI 10.5281/zenodo.13745109](https://doi.org/10.5281/zenodo.13745109) |
| S-NPP/VIIRS VNP14IMGML Collection 2 | Cross-sensor active-fire validation; the SFTP helper reads `VIIRS_SFTP_USERNAME` and `VIIRS_SFTP_PASSWORD` from the local environment | [NASA LAADS DAAC](https://ladsweb.modaps.eosdis.nasa.gov/) |
| Global Fire Emissions Database v5/5.1 | Temporally held-out fire-carbon validation | [Zenodo, DOI 10.5281/zenodo.16794692](https://doi.org/10.5281/zenodo.16794692) |
| ERA5 | Climate matching and 10 m wind fields | [Copernicus Climate Data Store, DOI 10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47) |
| CEMS historical fire-danger indices | ERA5-driven Fire Weather Index and sensitivity measures | [Copernicus Climate Data Store, DOI 10.24381/cds.0e89c522](https://doi.org/10.24381/cds.0e89c522) |
| CAMS global reanalysis EAC4 | Urban fine particulate matter (PM2.5) | [Copernicus Atmosphere Data Store, DOI 10.24381/d58bbf47](https://doi.org/10.24381/d58bbf47) |
| Copernicus/C3S land cover | Independent mapped pathway areas | [Copernicus Climate Data Store, DOI 10.24381/cds.006f2c9a](https://doi.org/10.24381/cds.006f2c9a) |
| geoBoundaries | First- and second-level administrative overlays | [Harvard Dataverse, DOI 10.7910/DVN/PGAIQY](https://doi.org/10.7910/DVN/PGAIQY) |
| Global crop calendar | Harvest timing and postharvest windows | [SAGE crop calendar dataset](https://sage.nelson.wisc.edu/data-and-models/datasets/crop-calendar-dataset/) |
| GOSIF-GPP v2 | Supporting productivity and sample-eligibility audit | [University of New Hampshire](https://globalecology.unh.edu/data/GOSIF-GPP.html) |

Download helpers are in `code/01_data_acquisition/scripts/`. Some services require registration, acceptance of terms, or a user-owned API credential. No credential is included in this repository.
