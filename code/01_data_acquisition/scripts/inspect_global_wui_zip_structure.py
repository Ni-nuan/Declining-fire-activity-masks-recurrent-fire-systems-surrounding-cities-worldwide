from pathlib import Path
import zipfile

base = Path("data/raw/global_wui_zenodo")
for filename in ["tabular_script_meta_data.zip", "AS.zip", "AF.zip", "EU.zip", "NA.zip", "OC.zip", "SA.zip"]:
    path = base / filename
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        print(f"--- {filename}: {len(names)} entries")
        for name in names[:25]:
            print(name)
        if len(names) > 25:
            print("...")
            for name in names[-5:]:
                print(name)
