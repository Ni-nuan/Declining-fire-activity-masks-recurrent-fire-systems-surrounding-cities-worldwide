"""Render two manuscript panels using the verified Result4 source tables."""

import json
from pathlib import Path
import shutil

from draw_result4_administrative_figure import ROOT, BASE, RANK_NAME, sha, require_matplotlib_panel_alignment
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ASSETS = ROOT / 'outputs/manuscript_assets'
FIGURE = ASSETS / 'result4/figure4_v3'
MAP = ASSETS / 'result4/figure4_v2'
SUPP = ASSETS / 'supplementary/_pending_citation_order/result4_pm25_timing'
ANALYSES = BASE.parent
FIT = ANALYSES / '64_result4_daily_pm_fit'
DESIGN = ANALYSES / '63_result4_daily_fit_design'
WINDOWS = {
    'pre_far': '4–7 days before', 'pre_near': '1–3 days before', 'day0': 'Same day',
    'post_near': '1–3 days after', 'post_far': '4–7 days after',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def load_coverage():
    ranks = BASE / RANK_NAME
    seal = read_json(BASE / 'verified_output_seal.json')['files']
    assert sha(ranks) == seal[str(ranks.relative_to(ROOT))]
    rank = pd.read_csv(ranks).sort_values(['city_id', 'rank'])
    assert not rank.duplicated(['city_id', 'rank']).any()
    by_count = rank.pivot(index='city_id', columns='rank', values='cumulative_known_fraction')
    assert len(by_count) == 166 and by_count[1].notna().all()
    grouped = rank.groupby('city_id')
    assert rank['rank'].eq(grouped.cumcount() + 1).all()
    assert np.allclose(by_count.max(axis=1), 1)
    increments = grouped['cumulative_known_fraction'].diff()
    assert increments.loc[rank['rank'].gt(1)].ge(0).all()
    counts = pd.Index(range(1, 11), name='jurisdictions')
    selected = by_count.reindex(columns=counts).ffill(axis=1)
    assert selected.notna().all().all()
    by_city = selected.mul(100)
    quantiles = by_city.quantile([.25, .5, .75], axis=0).T
    quantiles.columns = ['q25', 'median', 'q75']
    quantiles['city_count'] = len(by_city)
    assert quantiles.loc[[1, 3, 5], 'median'].round(1).to_list() == [33.1, 71.7, 90.3]
    return by_city, quantiles.reset_index(), {str(ranks.relative_to(ROOT)): sha(ranks)}


def load_pm():
    coeff_path = FIT / 'coefficients.csv'
    lock_path = DESIGN / 'fit_lock.json'
    fit_contract = read_json(FIT / 'execution_contract.json')
    assert sha(coeff_path) == read_json(FIT / 'verification.json')['output_sha256'][coeff_path.name]
    assert sha(lock_path) == fit_contract['input_sha256'][str(lock_path.relative_to(ROOT))]
    locked = read_json(lock_path)['outcome_day_minus_source_day']
    coeffs = pd.read_csv(coeff_path)
    names = [f'aligned_{key}' for key in WINDOWS]
    selection = coeffs.loc[coeffs['model'].eq('main_7') & coeffs['term'].isin(names)]
    assert selection['term'].is_unique
    selection = selection.set_index('term').reindex(names).reset_index()
    selection['window'] = list(WINDOWS.values())
    selection['first_day'] = [min(locked[key]) for key in WINDOWS]
    selection['last_day'] = [max(locked[key]) for key in WINDOWS]
    assert list(zip(selection['first_day'], selection['last_day'])) == [(-7, -4), (-3, -1), (0, 0), (1, 3), (4, 7)]
    assert selection.notna().all().all()
    assert (selection['simultaneous_95_low'] < 0).all() and (selection['simultaneous_95_high'] > 0).all()
    return selection, {str(f.relative_to(ROOT)): sha(f) for f in [coeff_path, lock_path]}


def coverage_plot(data, gray):
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.18, right=.89, bottom=.19, top=.77)
    accent, light = ('#4A4A4A', '#D6D6D6') if gray else ('#277D72', '#CBE1DC')
    x = data['jurisdictions']
    ax.fill_between(x, data['q25'], data['q75'], color=light, linewidth=0,
                    label='Middle 50% of cities', zorder=2)
    ax.plot(x, data['median'], 'o-', markersize=3.3, color=accent, linewidth=1.3,
            label='Median', zorder=4)
    ax.axhline(80, color='#65717A', linewidth=.65, linestyle=(0, (3, 2)), zorder=3)
    ax.annotate('80%', (1.012, 80), xycoords=ax.get_yaxis_transform(), xytext=(2, 0),
                textcoords='offset points', va='center', color='#4A565D', fontsize=6.2)
    ax.set(xlim=(.72, 10.26), ylim=(0, 104), xticks=range(1, 11), yticks=[0, 25, 50, 75, 100],
           xlabel='Number of leading source jurisdictions', ylabel='Known source extent covered (%)')
    ax.grid(axis='y', linewidth=.45, color='#E3E8EB')
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], ncol=2, loc='lower left', bbox_to_anchor=(0, 1.012),
              frameon=False, handlelength=1.8, columnspacing=1.3, borderaxespad=0, fontsize=6.3)
    ax.set_title('Most source extent came from a few jurisdictions', loc='left', pad=24, fontweight='bold')
    return fig


def pm_plot(data, gray):
    fig, ax = plt.subplots(figsize=(90 / 25.4, 75 / 25.4))
    fig.subplots_adjust(left=.34, right=.95, bottom=.20, top=.82)
    accent = '#303030' if gray else '#277D72'
    ax.axvline(0, color='#66747C', linewidth=.7, linestyle=(0, (3, 2)), zorder=1)
    for i, (key, row) in enumerate(zip(WINDOWS, data.itertuples(index=False), strict=True)):
        color, marker = (accent, 'D') if key == 'day0' else ('#626D73', 'o')
        bounds = [[row.estimate - row.simultaneous_95_low], [row.simultaneous_95_high - row.estimate]]
        ax.errorbar(row.estimate, i, xerr=bounds, fmt=marker, markersize=4.4 if key == 'day0' else 3.8,
                    color=color, markerfacecolor=color if key == 'day0' else 'white',
                    markeredgewidth=.8, elinewidth=1, capsize=2, zorder=3)
    ax.set(xlim=(-1.06, 3.35), ylim=(4.55, -.55), xticks=[-1, 0, 1, 2, 3])
    ax.set_xlabel('PM₂.₅ association (µg m⁻³ per 100 MW)', fontfamily='DejaVu Sans')
    ax.set_yticks(np.arange(len(data)), data['window'])
    ax.get_yticklabels()[2].set_weight('bold')
    ax.tick_params(axis='y', length=0, pad=5)
    ax.grid(axis='x', linewidth=.45, color='#E3E8EB')
    ax.set_axisbelow(True)
    ax.set_title('CAMS PM₂.₅ around fire activity', loc='left', pad=11, fontweight='bold',
                 fontfamily='DejaVu Sans')
    return fig


def export(builder, plot_data, folder, name):
    fig = builder(plot_data, gray=False)
    require_matplotlib_panel_alignment(fig, json_out=folder / 'qa' / f'{name}_alignment.json', strict=True)
    fig.savefig(folder / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(folder / f'{name}.svg', metadata={'Date': None})
    fig.savefig(folder / f'{name}.png', dpi=600)
    fig.savefig(folder / f'{name}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(folder / 'qa' / f'{name}_color_preview.png', dpi=300)
    plt.close(fig)
    fig = builder(plot_data, gray=True)
    fig.savefig(folder / 'qa' / f'{name}_grayscale_preview.png', dpi=300)
    plt.close(fig)


def main():
    for folder in [FIGURE, SUPP]:
        (folder / 'qa').mkdir(exist_ok=True)
        (folder / 'source_data').mkdir(exist_ok=True)
    prior = read_json(MAP / 'qa/package_verification.json')['asset_hashes']
    prior = {Path(k).name: v for k, v in prior.items()}
    copied = {}
    for suffix in ['pdf', 'svg', 'png', 'tiff']:
        original = MAP / f'fig4A.{suffix}'
        assert sha(original) == prior[original.name]
        shutil.copyfile(original, FIGURE / original.name)
        assert sha(FIGURE / original.name) == prior[original.name]
        copied[str(original.relative_to(ROOT))] = prior[original.name]

    by_city, summary, admin_inputs = load_coverage()
    pm, pm_inputs = load_pm()
    by_city.to_csv(FIGURE / 'source_data/coverage_by_city.csv')
    summary.to_csv(FIGURE / 'source_data/coverage_quantiles.csv', index=False)
    pm.to_csv(SUPP / 'source_data/timing_estimates.csv', index=False)
    write_json(FIGURE / 'source_data/input_hashes.json', {**copied, **admin_inputs})
    write_json(SUPP / 'source_data/input_hashes.json', pm_inputs)
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'axes.titlesize': 8.1, 'axes.linewidth': .55,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'result4-final-review',
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    export(coverage_plot, summary, FIGURE, 'fig4B')
    export(pm_plot, pm, SUPP, 'Fig_S_pm25_timing')


if __name__ == '__main__':
    main()
