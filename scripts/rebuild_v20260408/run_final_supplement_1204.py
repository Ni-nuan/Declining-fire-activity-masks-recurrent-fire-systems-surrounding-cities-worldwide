"""Fill missing final-supplement packages and verify them with the nx runtime."""
import argparse
from pathlib import Path
import subprocess
import sys
import os


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/rebuild_v20260408/68_final_supplement_1204'


def run(script,*args):
    env=os.environ.copy()
    env.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/mpl_1204'))
    subprocess.run([sys.executable,'-X','utf8',str(HERE/script),*args],cwd=ROOT,env=env,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if not args.verify_only:
        absent=[case for case in ['E18','E19','E07-Lite'] if not (OUT/case/'provenance.json').exists()]
        if absent:
            run('final_supplement_information_1204.py',*absent)
        if not (OUT/'E13-Lite/provenance.json').exists():
            run('run_e13_lite_1204.py')
        if not (OUT/'E14-Lite/provenance.json').exists():
            run('final_supplement_city_controls_1204.py')
        if not all((OUT/p).exists() for p in ('E18/viirs_relative_persistence.pdf','E19/recurrence_background.pdf')):
            run('draw_final_supplement_1204.py')
    run('verify_final_supplement_1204.py')


if __name__=='__main__':
    main()
