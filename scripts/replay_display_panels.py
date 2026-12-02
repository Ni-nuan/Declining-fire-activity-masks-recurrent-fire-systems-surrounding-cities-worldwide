"""Redraw selected figure panels using the distributed display CSVs."""

from argparse import ArgumentParser
from pathlib import Path

from rebuild_v20260408.polish_main_figures import fig2_top, near_edge, use_style
from matplotlib import font_manager, pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'source_data/main_figures'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/display_replay')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    use_style()
    if not any(font.name == 'Arial' for font in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = 'DejaVu Sans'

    for name, draw, source in (
        ('Fig1B', near_edge, SOURCE / 'Fig1B/fire_extent_wui_concordance.csv'),
        ('Fig2ABC', fig2_top, SOURCE),
    ):
        with draw(source) as panel:
            assert panel.page_count == 1
            panel.save(args.output / f'{name}.pdf')
        print(f'Redrew {name} from bundled display CSVs')


if __name__ == '__main__':
    main()
