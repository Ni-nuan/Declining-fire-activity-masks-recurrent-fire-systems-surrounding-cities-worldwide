"""Screen official hourly PM2.5 for the fixed Result4 city-day comparison."""
from hashlib import sha256
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'outputs/rebuild_v20260408'
OUT = BUILD / '65_result4_ground_monitor_preflight'
YEARS = range(2013, 2025)
FIRST = pd.Timestamp('2013-01-01', tz='UTC')
END = pd.Timestamp('2025-01-01', tz='UTC')
SITES = {
    '04-013-1003': (4736, 'Mesa', -111.86536, 33.41018),
    'GR0035A': (854, 'Lykovrisi', 23.777, 38.070),
    'GR0039A': (854, 'Agia Paraskevi', 23.819418, 37.995106),
}


def epa_hours(paths):
    ids = {'State Code': '04', 'County Code': '013', 'Site Num': '1003',
           'Parameter Code': '88101', 'POC': '3', 'Method Code': '182'}
    fields = list(ids) + ['Date GMT', 'Time GMT', 'Sample Measurement',
                          'Units of Measure', 'Qualifier']
    matches = []
    for path in paths:
        for chunk in pd.read_csv(path, usecols=fields, dtype=str, chunksize=300_000):
            subset = chunk.loc[chunk[list(ids)].eq(pd.Series(ids)).all(axis=1)]
            if len(subset):
                matches.append(subset)
    source = pd.concat(matches, ignore_index=True)
    if set(source['Units of Measure']) != {'Micrograms/cubic meter (LC)'}:
        raise ValueError('Unexpected EPA measurement units')
    # Keep finite flagged samples as reported; the inventory retains flags for review.
    hour = pd.to_datetime(source['Date GMT'] + ' ' + source['Time GMT'], utc=True)
    return pd.DataFrame({'utc_hour': hour, 'value': pd.to_numeric(source['Sample Measurement']),
                         'source_flag': source['Qualifier'].fillna('')})


def eea_hours(paths):
    fields = ['Start', 'End', 'Value', 'Unit', 'AggType', 'Validity', 'Verification', 'Pollutant']
    source = pd.concat([pd.read_parquet(p, columns=fields) for p in paths], ignore_index=True)
    mask = source['AggType'].eq('hour') & source['Validity'].eq(1) & source['Verification'].eq(1)
    x = source.loc[mask]
    if set(x['Unit']) != {'ug.m-3'} or set(x['Pollutant']) != {6001}:
        raise ValueError('Unexpected EEA pollutant or units')
    if not (x['End'] - x['Start']).eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Unexpected EEA hourly interval')
    hour = x['Start'].dt.tz_localize('Etc/GMT-1').dt.tz_convert('UTC')
    return pd.DataFrame({'utc_hour': hour, 'value': pd.to_numeric(x['Value']),
                         'source_flag': ''})


def main():
    ghsl = ROOT / 'data/interim/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg'
    layer = 'GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A'
    key = next(f for f in pyogrio.read_info(ghsl, layer=layer)['fields']
               if f.removeprefix('\ufeff') == 'ID_UC_G0')
    areas = gpd.read_file(ghsl, layer=layer, columns=[key],
                          where=f'"{key}" IN (854,4736)').to_crs(4326).set_index(key)
    receiver = pd.read_parquet(BUILD / '59_result4_daily_receiver_inputs/receiver_daily_utc.parquet',
                               columns=['city_id', 'utc_date'])
    receiver['utc_date'] = pd.to_datetime(receiver['utc_date'], utc=True)
    all_daily, all_coverage, sources, flags = [], [], [], []
    for site, (city, name, lon, lat) in SITES.items():
        if not areas.geometry.loc[city].covers(Point(lon, lat)):
            raise ValueError(f'{site} outside the fixed city geometry')
        if city == 4736:
            paths = sorted((OUT / 'epa_hourly').glob('hourly_88101_*.zip'))
            if not paths:
                continue
            hourly = epa_hours(paths)
            downloaded_years = {int(p.stem[-4:]) for p in paths}
        else:
            paths = sorted((OUT / 'eea_e1a').glob(f'SPO-{site}_06001_*.parquet'))
            hourly = eea_hours(paths)
            downloaded_years = set(YEARS)
        for path in paths:
            with path.open('rb') as stream:
                sources.append({'site': site, 'path': str(path.relative_to(ROOT)),
                                'sha256': sha256(stream.read()).hexdigest()})
        if hourly['utc_hour'].isna().any() or not hourly['utc_hour'].eq(hourly['utc_hour'].dt.floor('h')).all():
            raise ValueError(f'{site} contains invalid hour starts')
        use = hourly['utc_hour'].ge(FIRST) & hourly['utc_hour'].lt(END) & np.isfinite(hourly['value'])
        hourly = hourly.loc[use].drop_duplicates()
        if hourly['utc_hour'].duplicated().any():
            raise ValueError(f'{site} has conflicting records for a UTC hour')
        for flag, count in hourly['source_flag'].value_counts().items():
            flags.append({'site': site, 'source_flag': flag, 'finite_hour_count': count})
        hourly['utc_date'] = hourly['utc_hour'].dt.normalize()
        days = hourly.groupby('utc_date', as_index=False).agg(
            valid_hours=('value', 'size'), ground_pm25_ug_m3=('value', 'mean'))
        days['city_id'] = city
        days['site'] = site
        days = days.loc[days['valid_hours'].ge(18)]
        dates = receiver.loc[receiver['city_id'].eq(city), ['city_id', 'utc_date']]
        dates = dates.loc[dates['utc_date'].ge(FIRST) & dates['utc_date'].lt(END)]
        daily = dates.merge(days, on=['city_id', 'utc_date'], how='left', validate='one_to_one')
        daily['year'] = daily['utc_date'].dt.year
        coverage = daily.groupby('year', as_index=False).agg(
            possible_days=('utc_date', 'size'), valid_days=('valid_hours', 'count'))
        coverage['coverage'] = coverage['valid_days'] / coverage['possible_days']
        # AirData annual files use the local year. January 1 GMT may need the prior file.
        coverage['archive_checked'] = coverage['year'].isin(downloaded_years)
        coverage['year_pass'] = coverage['archive_checked'] & coverage['coverage'].ge(0.75)
        coverage['site'] = site
        coverage['site_name'] = name
        coverage['city_id'] = city
        coverage['site_pass'] = coverage['year_pass'].sum() >= 2
        all_coverage.append(coverage)
        valid_years = coverage.loc[coverage['year_pass'] & coverage['site_pass'], 'year']
        all_daily.append(daily.loc[daily['year'].isin(valid_years) & daily['valid_hours'].notna()])

    pd.concat(all_coverage).to_csv(OUT / 'site_year_coverage.csv', index=False)
    pd.concat(all_daily).to_parquet(OUT / 'screened_monitor_days_utc.parquet', index=False)
    pd.DataFrame(sources).to_csv(OUT / 'monitor_input_hashes.csv', index=False)
    pd.DataFrame(flags).to_csv(OUT / 'retained_sample_flags.csv', index=False)


if __name__ == '__main__':
    main()
