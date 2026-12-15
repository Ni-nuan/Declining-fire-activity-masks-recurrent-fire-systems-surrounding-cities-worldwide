"""Run the eight additive 1204 supplementary experiments with nx Python."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true',help='Check delivered results without refitting or rematching')
    args=parser.parse_args()
    scripts=Path(__file__).resolve().parent
    stages=[
        ('core_supplement_1204.py','build_spatial','E01','E02','E03','E06'),
        ('core_supplement_spatial_1204.py','geometry','E04','E12'),
        ('core_supplement_information_1204.py','E09','E10'),
    ] if not args.verify_only else []
    for script,*options in [*stages,('verify_core_supplement_1204.py',)]:
        subprocess.run([sys.executable,'-X','utf8',str(scripts/script),*options],check=True)


if __name__=='__main__':
    main()
