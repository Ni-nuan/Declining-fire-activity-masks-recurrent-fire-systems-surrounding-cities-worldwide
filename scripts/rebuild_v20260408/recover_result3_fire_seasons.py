"""Audit month-boundary season identifiability using development metadata only."""
from datetime import date
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyogrio

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rebuild_v20260408/14_result3_fire_season_recovery"
ARCHIVE = ROOT / "data/raw/gfa_v20260408_full/SHP_ignitions.zip"
YEARS = list(range(2003,2023))
CANDIDATES = [(offset,month) for offset in [-1,0,1] for month in range(1,13)]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def compatible(rows, offset, month):
    violations = []
    for row in rows:
        start = date(int(row.year)+offset,month,1)
        end = date(int(row.year)+offset+1,month,1)
        if date.fromisoformat(row.first_date) < start or date.fromisoformat(row.last_date) >= end:
            violations.append(int(row.year))
    return violations


def identify(support):
    candidates, tiles = [], []
    for tile, data in support.groupby("tile",sort=True):
        early = list(data[data.year<=2012].itertuples(index=False))
        late = list(data[data.year>=2013].itertuples(index=False))
        early_set,late_set,full_set = [],[],[]
        for offset,month in CANDIDATES:
            first = compatible(early,offset,month)
            second = compatible(late,offset,month)
            if not first: early_set.append((offset,month))
            if not second: late_set.append((offset,month))
            if not first and not second: full_set.append((offset,month))
            candidates.append(dict(tile=tile,start_year_offset=offset,start_month=month,
                early_compatible=not first,late_compatible=not second,full_compatible=not first and not second,
                early_violating_years=";".join(map(str,first)),late_violating_years=";".join(map(str,second))))
        verified = len(early_set)==1 and bool(late) and early_set[0] in late_set
        if not full_set: status="no_compatible_window"
        elif verified: status="early_unique_late_compatible"
        elif len(early_set)==1 and not late: status="early_unique_no_late_support"
        elif len(full_set)==1: status="full_unique_early_ambiguous"
        else: status="multiple_compatible_windows"
        unique = full_set[0] if len(full_set)==1 else (None,None)
        tiles.append(dict(tile=tile,records=int(data.records.sum()),early_years=len(early),late_years=len(late),
            early_candidates=len(early_set),late_candidates=len(late_set),full_candidates=len(full_set),
            status=status,recovered_start_year_offset=unique[0],recovered_start_month=unique[1]))
    return pd.DataFrame(candidates),pd.DataFrame(tiles)


def read_year(year):
    if year not in YEARS:
        raise ValueError("Only2003–2022metadata reads allowed")
    member = f"GFA_v20260408_ignitions_{year}.shp"
    frame = pyogrio.read_dataframe(f"/vsizip/{ARCHIVE.as_posix()}/{member}",
        columns=["start_date","MODIS_tile"],read_geometry=False,use_arrow=True)
    assert set(frame.columns)=={"start_date","MODIS_tile"}
    assert not frame.isna().any().any(), f"Missing metadata in {year}"
    raw_dates = frame.start_date.astype(str).str.strip()
    assert raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]00:00:00(?:\.0+)?)?").all(), f"Unreviewed date format in {year}"
    parsed = pd.to_datetime(raw_dates.str[:10],format="%Y-%m-%d",errors="raise")
    frame["date"] = parsed.dt.strftime("%Y-%m-%d")
    frame["tile"] = frame.MODIS_tile.astype(str).str.strip()
    assert frame.tile.str.fullmatch(r"h\d{2}v\d{2}").all(), f"Unreviewed tile format in {year}"
    assert frame.tile.str[1:3].astype(int).between(0,35).all()
    assert frame.tile.str[4:6].astype(int).between(0,17).all()
    grouped = frame.groupby("tile",as_index=False).agg(records=("date","size"),first_date=("date","min"),last_date=("date","max"))
    grouped.insert(0,"year",year)
    assert grouped.records.sum()==len(frame)
    return grouped,member,len(frame)


def main():
    assert not (OUT/"summary.json").exists(), "Preserve previous recovery"
    contract_path = OUT/"analysis_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["status"]=="PROSPECTIVE_AUTHOR_APPROVED_METADATA_ONLY_RECOVERY_CHECK"
    assert len(CANDIDATES)==36
    protected = json.loads((ROOT/"outputs/rebuild_v20260408/12_result3_landscape_composition/provenance.json").read_text(encoding="utf-8"))["protected_files"]
    seal = json.loads((ROOT/"outputs/rebuild_v20260408/12_result3_landscape_composition/visual_v2_original_style/figure_freeze_manifest.json").read_text(encoding="utf-8"))
    protected.update(seal["files"])
    for path in (ROOT/"outputs/rebuild_v20260408/13_result3_weather_readiness").rglob("*.json"):
        protected[str(path.relative_to(ROOT))]=digest(path)
    for name,expected in protected.items():
        assert digest(ROOT/name)==expected,name
    archive_sha = digest(ARCHIVE)
    parts,reads = [],[]
    for year in YEARS:
        part,member,n = read_year(year)
        parts.append(part)
        reads.append(dict(year=year,member=member,records=n,fields=["start_date","MODIS_tile"],geometry_read=False))
        print(f"Metadata{year}: {n}source rows, {len(part)}tiles",flush=True)
    support = pd.concat(parts,ignore_index=True).sort_values(["tile","year"]).reset_index(drop=True)
    candidates,tiles = identify(support)
    assert len(candidates)==36*len(tiles)
    support.to_csv(OUT/"tile_year_date_support.csv",index=False)
    candidates.to_csv(OUT/"candidate_windows.csv",index=False)
    tiles.to_csv(OUT/"tile_identifiability.csv",index=False)
    summary = dict(status="RECOVERY_CHECK_COMPLETE_NOT_OFFICIAL_CALENDAR_NOT_MODEL_AUTHORIZATION",
        years=YEARS,source_records=int(support.records.sum()),observed_tiles=len(tiles),tile_years=len(support),
        candidates_per_tile=36,status_counts={k:int(v) for k,v in tiles.status.value_counts().items()},
        early_unique_late_compatible=int(tiles.status.eq("early_unique_late_compatible").sum()),
        full_development_unique=int(tiles.full_candidates.eq(1).sum()),
        unresolved_multiple=int(tiles.full_candidates.gt(1).sum()),contradictory=int(tiles.full_candidates.eq(0).sum()),
        geographic_scope="Global tiles with development records only; relevant no-record tile coverage not established",
        interpretation="Conditional encoding identification, not official parameters or an independent scientific validation",
        no_weather_model=True,no_holdout_records_read=True)
    assert digest(ARCHIVE)==archive_sha
    for name,expected in protected.items():
        assert digest(ROOT/name)==expected,name
    (OUT/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    provenance = dict(contract_sha256=digest(contract_path),builder_sha256=digest(Path(__file__)),
        archive_sha256=archive_sha,source_reads=reads,protected_files=protected,
        protected_files_unchanged=len(protected),
        outputs={p.name:digest(p) for p in OUT.glob("*.csv")})
    (OUT/"provenance.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
