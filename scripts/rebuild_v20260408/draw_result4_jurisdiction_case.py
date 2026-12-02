"""Draw the Fig. 4 jurisdiction case from the fixed administrative results."""

import json

import geopandas as gpd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd
import pyogrio
from shapely import box, maximum_inscribed_circle

from draw_result4_administrative_figure import ROOT, CORE_NAME, RANK_NAME, sha, require_matplotlib_panel_alignment
import matplotlib.pyplot as plt

BASE = ROOT / 'outputs/rebuild_v20260408'
OUT = ROOT / 'outputs/manuscript_assets/result4/figure4_v2'
ADMIN = BASE / '41_result4_recent_administrative'
BOUNDS = BASE / '38_result4_boundary_adopted_pilot'
ZONE = BASE / '25_result3_spatial_grid'
GHSL = ROOT / 'data/interim/ghsl/GHS_UCDB_GLOBE_R2024A.gpkg'
LAYER = 'GHS_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A'


def source_manifest():
    def read(p):
        return json.loads(p.read_text(encoding='utf-8'))

    seals = [
        (read(ADMIN / 'verified_output_seal.json')['files'], [ADMIN / name for name in [
            CORE_NAME, RANK_NAME, 'focal_registry.csv']]),
        (read(BOUNDS / 'delivery_manifest.json'), [BOUNDS / name for name in [
            'candidate_boundaries_ADM2.parquet', 'core_assignments.csv']]),
        (read(ZONE / 'delivery_addendum_manifest.json'), [ZONE / 'analysis_zones.parquet']),
        (read(BASE / '40_result4_development_sources/analysis_contract.json')['protected_files'], [GHSL]),
    ]
    verified = {}
    for receipt, paths in seals:
        for path in paths:
            name = str(path.relative_to(ROOT))
            digest = sha(path)
            assert digest == receipt[name], name
            verified[name] = digest
    return verified


def pick_case():
    rank = pd.read_csv(ADMIN / RANK_NAME)
    total = rank.groupby('city_id')['rank'].max().rename('total')
    minimum = rank.loc[rank['cumulative_known_fraction'].ge(.8)].groupby('city_id')['rank'].min().rename('minimum')
    registry = pd.read_csv(ADMIN / 'focal_registry.csv')
    city = registry.drop_duplicates('city_id').set_index('city_id')[['city_name', 'country']]
    core = pd.read_csv(ADMIN / CORE_NAME).query('level == "ADM2" and core_comparison_defined').set_index('city_id')
    counts = registry.groupby('city_id')['zone'].nunique().rename('zones')
    candidates = city.join(counts).join(total).join(minimum).join(core[['unresolved_km2']])
    matching = candidates.loc[candidates['zones'].eq(2) & candidates['unresolved_km2'].eq(0) &
                              candidates['total'].eq(total.median()) & candidates['minimum'].eq(minimum.median())]
    return matching.sort_values(['city_name', 'country']), rank


def load_geometry(city_id, sources):
    key = next(f for f in pyogrio.read_info(GHSL, layer=LAYER)['fields'] if f.lstrip('\ufeff') == 'ID_UC_G0')
    centre = gpd.read_file(GHSL, layer=LAYER, columns=[key], where=f'"{key}"={city_id}')
    assert len(centre) == 1
    local_crs = centre.to_crs(4326).estimate_utm_crs()
    urban_point = centre.to_crs('ESRI:54009').geometry.centroid.to_crs(local_crs).iloc[0]
    centre = centre.to_crs(local_crs)
    zz = pd.read_parquet(ZONE / 'analysis_zones.parquet', filters=[('city_id', '==', int(city_id))])
    assert len(zz) == 2
    zones = gpd.GeoSeries.from_wkb(zz['projected_wkb'], crs='ESRI:54009').to_crs(local_crs)
    domain = zones.union_all()
    extent = box(*domain.bounds).buffer(12000, join_style='mitre').envelope
    ll_extent = gpd.GeoSeries([extent], crs=local_crs).to_crs(4326).iloc[0]
    admin = gpd.read_parquet(BOUNDS / 'candidate_boundaries_ADM2.parquet')
    admin = admin.loc[admin.intersects(ll_extent)].to_crs(local_crs)
    core = pd.read_csv(BOUNDS / 'core_assignments.csv').query('city_id == @city_id and level == "ADM2"').iloc[0]
    ids = set(sources['admin_id'])
    assert ids | {core.admin_id} <= set(admin['admin_id'])
    source = admin.merge(sources, on=['admin_id', 'iso3'], validate='one_to_one')
    source['geometry'] = source.geometry.intersection(domain)
    assert (source.geometry.area > 0).all()
    core_unit = admin.loc[admin['admin_id'].eq(core.admin_id)].geometry.iloc[0]
    assert core_unit.covers(urban_point)
    return centre, urban_point, zones, extent, admin, source, core_unit


def draw(case, geometry, gray=False):
    centre, point, zones, extent, admin, source, core = geometry
    colors = {'top': '#287D74', 'other': '#D2E3E1', 'urban': '#B75238', 'ink': '#263943', 'border': '#ABB4B7'}
    if gray:
        colors = {'top': '#595959', 'other': '#D5D5D5', 'urban': '#262626', 'ink': '#343434', 'border': '#ACACAC'}
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.035, right=.965, bottom=.175, top=.802)
    ax.set_aspect('equal')
    ax.set_facecolor('#FAFAFA')
    active = source.loc[source['rank'].le(case.minimum)]
    admin.boundary.intersection(extent).plot(ax=ax, color=colors['border'], linewidth=.40)
    source.plot(ax=ax, color=colors['other'], edgecolor='#FFFFFF', linewidth=.35, zorder=2)
    active.plot(ax=ax, color=colors['top'], edgecolor='#FFFFFF', linewidth=.42, zorder=3)
    zones.boundary.plot(ax=ax, color=colors['ink'], linewidth=.60, linestyle='--', zorder=4)
    gpd.GeoSeries([core.boundary.intersection(extent)], crs=admin.crs).plot(
        ax=ax, color=colors['ink'], linewidth=.68, zorder=4)
    centre.plot(ax=ax, color=colors['urban'], edgecolor='white', linewidth=.45, zorder=5)
    ax.scatter(point.x, point.y, s=11, c=colors['urban'], edgecolors='white', linewidths=.6, zorder=6)
    labels = []
    for row in active.itertuples(index=False):
        candidates = [row.geometry.intersection(zone) for zone in zones]
        rings = [maximum_inscribed_circle(piece) for piece in candidates if piece.area > 0]
        p = max(rings, key=lambda ring: ring.length).coords[0]
        label = ax.annotate(str(row.rank), p, color='white', ha='center', va='center',
                            fontsize=7, fontweight='bold', zorder=7)
        labels.append((row, label))

    xmin,ymin,xmax,ymax = extent.bounds
    ax.set(xlim=(xmin,xmax), ylim=(ymin,ymax), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(colors['border'])
        spine.set_linewidth(.45)
        spine.set_visible(True)
    x, y = xmin + .06*(xmax-xmin), ymin + .065*(ymax-ymin)
    ax.plot([x, x+20000], [y, y], linewidth=1, color=colors['ink'], solid_capstyle='butt', zorder=7)
    ax.annotate('20 km', (x+10000, y), xytext=(0, 3), textcoords='offset points',
                ha='center', color=colors['ink'], fontsize=6, zorder=7)
    fig.text(.035, .955, f'{case.city_name}, {case.country}', weight='bold', fontsize=9, va='top', color=colors['ink'])
    cover = 100 * active['cumulative_known_fraction'].max()
    fig.text(.035, .896, f'Four of 11 jurisdictions accounted for {cover:.1f}% of known source extent',
             fontsize=7, va='top', color=colors['ink'])
    key = '   ·   '.join(f'{r.rank} {r.shapeName}' for r in active.sort_values('rank').itertuples(index=False))
    fig.text(.035, .847, key, fontsize=6.6, va='top', color=colors['ink'])

    handles = [Patch(facecolor=colors['top'], label='Four leading source jurisdictions'),
               Patch(facecolor=colors['other'], label='Other source jurisdictions'),
               Line2D([0],[0], color=colors['ink'], linestyle='--', linewidth=.7, label='Recurrent landscapes'),
               Line2D([0],[0], color=colors['ink'], linewidth=.75, label='Core jurisdiction'),
               Patch(facecolor=colors['urban'], label='Urban center')]
    fig.legend(handles=handles, ncol=2, loc='lower left', bbox_to_anchor=(.035,.026),
               frameon=False, fontsize=6.1, handletextpad=.45, handlelength=1.45,
               borderaxespad=0, labelspacing=.40, columnspacing=1.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    clearance = {}
    for row, label in labels:
        others = source.loc[source['rank'].ne(row.rank)].geometry
        for size in (7., 6.5, 6., 5.5):
            label.set_fontsize(size)
            corners = ax.transData.inverted().transform(label.get_window_extent(renderer).get_points())
            footprint = box(*corners.ravel())
            if row.geometry.covers(footprint) and not others.intersects(footprint).any():
                break
        else:
            raise ValueError(f'Rank label {row.rank} overlaps an administrative edge at 5.5 pt')
        clearance[str(row.rank)] = float(footprint.distance(row.geometry.boundary))
    return fig, clearance


def main():
    (OUT / 'qa').mkdir(exist_ok=True)
    (OUT / 'source_data').mkdir(exist_ok=True)
    verified = source_manifest()
    matches, rank = pick_case()
    case = matches.iloc[0]
    ranks = rank.loc[rank['city_id'].eq(case.name)]
    geometry = load_geometry(case.name, ranks)
    matches.to_csv(OUT / 'source_data/case_selection.csv')
    source = geometry[5].drop(columns='geometry').sort_values('rank')
    source[['city_id','admin_id','shapeName','rank','mapped_extent_km2','cumulative_known_fraction']].to_csv(
        OUT / 'source_data/jurisdiction_ranking.csv', index=False)
    (OUT / 'source_data/source_manifest.json').write_text(json.dumps(verified, indent=2)+'\n', encoding='utf-8')

    plt.rcParams.update({'font.family':'Arial', 'font.size':7, 'pdf.fonttype':42,
                         'svg.fonttype':'none', 'savefig.facecolor':'white'})
    fig, clearance = draw(case, geometry)
    (OUT / 'qa/rank_label_clearance_m.json').write_text(json.dumps(clearance, indent=2)+'\n', encoding='utf-8')
    require_matplotlib_panel_alignment(fig, json_out=OUT / 'qa/fig4A_alignment.json', strict=True)
    fig.savefig(OUT / 'fig4A.pdf')
    fig.savefig(OUT / 'fig4A.svg')
    fig.savefig(OUT / 'fig4A.png', dpi=600)
    fig.savefig(OUT / 'fig4A.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(OUT / 'qa/fig4A_color_preview.png', dpi=300)
    plt.close(fig)
    fig, _ = draw(case, geometry, gray=True)
    fig.savefig(OUT / 'qa/fig4A_grayscale_preview.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
