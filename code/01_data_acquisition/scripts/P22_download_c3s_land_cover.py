from __future__ import annotations

import argparse
from pathlib import Path

import cdsapi


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "raw" / "c3s_land_cover"


def version_for_year(year: int) -> str:
    return "v2_0_7cds" if year <= 2015 else "v2_1_1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2002, 2012, 2022])
    parser.add_argument(
        "--area",
        nargs=4,
        type=float,
        metavar=("NORTH", "WEST", "SOUTH", "EAST"),
        help="Optional CDS sub-region used for a small request probe.",
    )
    parser.add_argument("--tag", default="global")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(timeout=600, quiet=False)
    for year in args.years:
        request: dict[str, object] = {
            "variable": "all",
            "year": [str(year)],
            "version": [version_for_year(year)],
        }
        if args.area:
            request["area"] = list(args.area)
        target = OUT / f"c3s_land_cover_{year}_{args.tag}.zip"
        if target.exists() and target.stat().st_size > 0:
            print(f"Existing file retained: {target} ({target.stat().st_size:,} bytes)", flush=True)
            continue
        print(f"Requesting {year}: {request}", flush=True)
        client.retrieve("satellite-land-cover", request, str(target))
        print(f"Downloaded: {target} ({target.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
