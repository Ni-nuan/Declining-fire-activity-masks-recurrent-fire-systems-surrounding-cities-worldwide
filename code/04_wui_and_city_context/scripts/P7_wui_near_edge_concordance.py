from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from pyproj import Transformer
from scipy.stats import spearmanr, theilslopes


ROOT = Path(__file__).resolve().parents[3]
PKG = ROOT / "outputs" / "manuscript_ready_package"
MATCHES = ROOT / "outputs" / "robustness_unique_assignment_pop1m_annual" / "fire_city_band_matches_pop1m.csv.gz"
IGNITIONS = ROOT / "data" / "interim" / "updated_gfa" / "SHP_ignitions"
WUI_DIR = ROOT / "data" / "raw" / "global_wui_zenodo"
OUT = ROOT / "outputs" / "wui_near_edge_concordance_pop1m"
SOURCE = PKG / "05_source_data" / "FigS30_wui_near_edge_concordance"
FIG = PKG / "03_figures"
REPORT = PKG / "01_manuscript_text" / "123_wui_near_edge_concordance_results_v1.md"
CAPTION = PKG / "04_captions" / "FigS30_wui_near_edge_concordance_caption.md"
STEM = "FigS30_wui_near_edge_concordance"

CONTINENTS = ["AF", "AS", "EU", "NA", "OC", "SA"]
FORMAL_WUI = {1, 2, 3, 4}
WEIGHTS = {
    "Evergreen Broadleaf forest": 1.60, "Deciduous Broadleaf forest": 1.40,
    "Mixed forest": 1.40, "Evergreen Needleleaf forest": 1.30,
    "Deciduous Needleleaf forest": 1.30, "Woody savannas": 1.15,
    "Savannas": 1.00, "Closed shrublands": 0.95, "Open shrublands": 0.85,
    "Grasslands": 0.75, "Croplands": 0.65, "Urban and built-up": 0.30,
    "Water": 0.00,
}
COL = {"Formal WUI": "#7AA6C2", "0-2.4 km": "#89BE9C", "0-4.8 km": "#D5A157", "0-10 km": "#D48670"}


def ensure_dirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True); SOURCE.mkdir(parents=True, exist_ok=True)
    CAPTION.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf", "svg", "tiff"]: (FIG / ext).mkdir(parents=True, exist_ok=True)


def continent_order(country: str, region: str) -> list[str]:
    if "Africa" in region: return ["AF"]
    if "Asia" in region: return ["AS"]
    if "Europe" in region: return ["EU"]
    if "Northern America" in region: return ["NA"]
    if "Australia" in region or "Oceania" in region: return ["OC"]
    if "Latin America" in region or "Caribbean" in region:
        if country in {"Mexico", "Honduras", "Guatemala", "Nicaragua", "Cuba", "Dominican Republic", "Haiti"}: return ["NA", "SA"]
        return ["SA", "NA"]
    return CONTINENTS


def wui_uri(continent: str) -> str:
    p = (WUI_DIR / f"{continent}.zip").resolve()
    return f"/vsizip/{p.as_posix()}/{continent}/mosaic/WUI.vrt"


def load_matches() -> pd.DataFrame:
    use = ["year", "fire_ID", "size", "landcover", "city_id", "city_name", "country", "band", "distance_to_core_m"]
    d = pd.read_csv(MATCHES, usecols=use)
    d = d[(d.band != "urban_core") & (d.distance_to_core_m <= 10000)].copy()
    d["repi"] = d["size"] * d["landcover"].map(WEIGHTS).fillna(0.0)
    region = pd.read_csv(ROOT / "outputs" / "full_sample_reference_redesign_pop1m" / "full_sample_annual_panel_active_fire_median.csv.gz", usecols=["city_id", "region"]).drop_duplicates("city_id")
    return d.merge(region, on="city_id", how="left", validate="many_to_one")


def add_coordinates(d: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for year, q in d.groupby("year", sort=True):
        attrs = pyogrio.read_dataframe(IGNITIONS / f"GFA_v20240409_ignitions_{year}.shp", columns=["fire_ID", "lat", "lon"], read_geometry=False)
        attrs = attrs[attrs.fire_ID.isin(q.fire_ID.unique())].drop_duplicates("fire_ID")
        frames.append(q.merge(attrs, on="fire_ID", how="left", validate="many_to_one"))
        print(f"{year}: {len(q):,} near-edge event-city links", flush=True)
    out = pd.concat(frames, ignore_index=True)
    if out[["lat", "lon"]].isna().any().any(): raise ValueError("Missing ignition coordinates")
    return out


def sample_wui(d: pd.DataFrame) -> pd.DataFrame:
    src = {c: rasterio.open(wui_uri(c)) for c in CONTINENTS}
    tr = {c: Transformer.from_crs("EPSG:4326", src[c].crs, always_xy=True) for c in CONTINENTS}
    d = d.copy(); d["wui_class"] = 0; d["wui_archive"] = ""
    try:
        groups = d.groupby(["country", "region"], dropna=False).groups
        for (country, region), idx in groups.items():
            pending = np.asarray(list(idx), dtype=int)
            for c in continent_order(str(country), str(region)) + [x for x in CONTINENTS if x not in continent_order(str(country), str(region))]:
                if not len(pending): break
                x, y = tr[c].transform(d.loc[pending, "lon"].to_numpy(), d.loc[pending, "lat"].to_numpy())
                vals = np.fromiter((v[0] for v in src[c].sample(zip(x, y))), dtype=np.int16, count=len(pending))
                valid = (vals >= 1) & (vals <= 8)
                if valid.any():
                    hit = pending[valid]; d.loc[hit, "wui_class"] = vals[valid]; d.loc[hit, "wui_archive"] = c
                    pending = pending[~valid]
    finally:
        for s in src.values(): s.close()
    d["formal_wui"] = d.wui_class.isin(FORMAL_WUI)
    return d


def scope_panel(d: pd.DataFrame) -> pd.DataFrame:
    scopes = {
        "Formal WUI": d.formal_wui,
        "0-2.4 km": d.distance_to_core_m <= 2400,
        "0-4.8 km": d.distance_to_core_m <= 4800,
        "0-10 km": d.distance_to_core_m <= 10000,
    }
    frames = []
    keys = ["year", "city_id", "city_name", "country"]
    base = d[keys].drop_duplicates()
    years = pd.MultiIndex.from_product([range(2002, 2024), sorted(d.city_id.unique())], names=["year", "city_id"]).to_frame(index=False)
    meta = d[["city_id", "city_name", "country"]].drop_duplicates("city_id")
    years = years.merge(meta, on="city_id", how="left")
    for name, mask in scopes.items():
        q = d[mask].groupby(keys, as_index=False).agg(fire_size=("size", "sum"), repi=("repi", "sum"), n_fires=("fire_ID", "nunique"))
        q = years.merge(q, on=keys, how="left").fillna({"fire_size": 0, "repi": 0, "n_fires": 0}); q["scope"] = name
        frames.append(q)
    return pd.concat(frames, ignore_index=True)


def jensen_shannon(a: np.ndarray, b: np.ndarray) -> float:
    a = a / a.sum(); b = b / b.sum(); m = (a + b) / 2
    kl = lambda x, y: np.sum(np.where(x > 0, x * np.log2(x / y), 0))
    return float(np.sqrt((kl(a, m) + kl(b, m)) / 2))


def summaries(events: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    ref = panel[panel.scope == "Formal WUI"]
    for scope in ["0-2.4 km", "0-4.8 km", "0-10 km"]:
        q = panel[panel.scope == scope]
        z = ref.merge(q, on=["year", "city_id", "city_name", "country"], suffixes=("_wui", "_scope"))
        for metric in ["fire_size", "repi", "n_fires"]:
            rho, p = spearmanr(z[f"{metric}_wui"], z[f"{metric}_scope"])
            rows.append({"scope": scope, "metric": metric, "spearman_rho": rho, "p_value": p, "n_city_years": len(z)})
    agreement = pd.DataFrame(rows)
    ranks = []
    cumulative = panel.groupby(["scope", "city_id"], as_index=False).agg(repi=("repi", "sum"))
    wui = cumulative[cumulative.scope == "Formal WUI"].set_index("city_id").repi
    n20 = max(1, int(np.ceil(len(wui) * .20))); top_wui = set(wui.nlargest(n20).index)
    for scope in ["0-2.4 km", "0-4.8 km", "0-10 km"]:
        s = cumulative[cumulative.scope == scope].set_index("city_id").repi.reindex(wui.index, fill_value=0)
        rho = spearmanr(wui, s).statistic; top = set(s.nlargest(n20).index)
        ranks.append({"scope": scope, "cumulative_rank_rho": rho, "top20_jaccard": len(top & top_wui) / len(top | top_wui), "n_top20": n20})
    ranks = pd.DataFrame(ranks)
    composition = []
    cats = sorted(events.landcover.unique())
    for scope, mask in {"Formal WUI": events.formal_wui, "0-2.4 km": events.distance_to_core_m <= 2400, "0-4.8 km": events.distance_to_core_m <= 4800, "0-10 km": events.distance_to_core_m <= 10000}.items():
        s = events[mask].groupby("landcover").repi.sum().reindex(cats, fill_value=0)
        for cat, value in s.items(): composition.append({"scope": scope, "landcover": cat, "repi": value, "share": value / s.sum() if s.sum() else np.nan})
    composition = pd.DataFrame(composition)
    base = composition[composition.scope == "Formal WUI"].set_index("landcover").repi.to_numpy()
    js = []
    for scope in ["0-2.4 km", "0-4.8 km", "0-10 km"]:
        a = composition[composition.scope == scope].set_index("landcover").reindex(cats).repi.to_numpy()
        js.append({"scope": scope, "jensen_shannon_distance": jensen_shannon(base + 1e-12, a + 1e-12)})
    coverage = []
    total_wui = events.loc[events.formal_wui, "repi"].sum()
    for scope, limit in [("0-2.4 km", 2400), ("0-4.8 km", 4800), ("0-10 km", 10000)]:
        q = events.distance_to_core_m <= limit
        coverage.append({"scope": scope, "formal_wui_repi_captured": events.loc[q & events.formal_wui, "repi"].sum() / total_wui,
                         "scope_repi_in_formal_wui": events.loc[q & events.formal_wui, "repi"].sum() / events.loc[q, "repi"].sum(),
                         "valid_wui_pixel_share": (events.loc[q, "wui_class"] > 0).mean()})
    return agreement, ranks, composition, pd.DataFrame(coverage).merge(pd.DataFrame(js), on="scope")


def plot(agreement: pd.DataFrame, ranks: pd.DataFrame, composition: pd.DataFrame, coverage: pd.DataFrame, panel: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
                         "axes.titlesize": 7.8, "axes.labelsize": 7, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "savefig.transparent": True, "savefig.facecolor": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9)); a, b, c, d = axes.ravel()
    x = np.arange(3); cov = coverage.set_index("scope").reindex(["0-2.4 km", "0-4.8 km", "0-10 km"])
    a.bar(x-.18, cov.formal_wui_repi_captured*100, .36, color="#7AA6C2", label="Formal-WUI REPI captured")
    a.bar(x+.18, cov.scope_repi_in_formal_wui*100, .36, color="#89BE9C", label="Scope REPI inside formal WUI")
    a.set_xticks(x, cov.index); a.set_ylabel("Share (%)"); a.legend(frameon=False, fontsize=5.7, loc="upper center", bbox_to_anchor=(.5,-.20), ncol=2)
    q = agreement[agreement.metric == "repi"].set_index("scope").reindex(cov.index)
    b.bar(x-.18, q.spearman_rho, .36, color="#D5A157", label="City-year REPI")
    r = ranks.set_index("scope").reindex(cov.index); b.bar(x+.18, r.cumulative_rank_rho, .36, color="#D48670", label="Cumulative city rank")
    b.set_xticks(x, cov.index); b.set_ylim(0,1); b.set_ylabel("Spearman correlation"); b.legend(frameon=False, fontsize=5.7, loc="upper center", bbox_to_anchor=(.5,-.20), ncol=2)
    cum = panel.groupby(["scope", "city_id"], as_index=False).repi.sum().pivot(index="city_id", columns="scope", values="repi").fillna(0)
    c.scatter(np.log1p(cum["Formal WUI"]), np.log1p(cum["0-4.8 km"]), s=10, color="#D5A157", alpha=.55, edgecolor="white", lw=.2)
    c.set_xlabel("Formal-WUI cumulative log(1 + REPI)"); c.set_ylabel("0-4.8 km cumulative log(1 + REPI)")
    broad = {"Forest": lambda z: "forest" in z.lower(), "Open vegetation": lambda z: z in {"Woody savannas","Savannas","Closed shrublands","Open shrublands","Grasslands"}, "Cropland": lambda z: z=="Croplands", "Other": lambda z: True}
    comp_rows=[]
    for scope in ["Formal WUI","0-2.4 km","0-4.8 km","0-10 km"]:
        q=composition[composition.scope==scope].copy(); assigned=np.array(["Other"]*len(q),dtype=object)
        for name,fn in list(broad.items())[:-1]: assigned[[fn(z) for z in q.landcover]]=name
        q["group"]=assigned; s=q.groupby("group").repi.sum();
        for name,val in s.items(): comp_rows.append({"scope":scope,"group":name,"share":val/s.sum()})
    comp=pd.DataFrame(comp_rows); bottom=np.zeros(4); order=["Open vegetation","Cropland","Forest","Other"]; colors=["#78AAA0","#D5A157","#93AA7D","#BFC3C8"]
    for name,color in zip(order,colors):
        vals=comp[comp.group==name].set_index("scope").reindex(["Formal WUI","0-2.4 km","0-4.8 km","0-10 km"]).share.fillna(0).to_numpy()*100
        d.bar(np.arange(4),vals,bottom=bottom,color=color,label=name);bottom+=vals
    d.set_xticks(np.arange(4),["Formal\nWUI","0-2.4\nkm","0-4.8\nkm","0-10\nkm"]);d.set_ylabel("REPI composition (%)");d.legend(frameon=False,fontsize=5.5,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2)
    titles=["Spatial capture and purity","Annual and cumulative concordance","City-level cumulative agreement","Landscape composition"]
    for ax,title,label in zip(axes.ravel(),titles,"abcd"):
        ax.set_title(title,loc="left",fontweight="bold"); ax.grid(axis="y",color="#EDF0F2",lw=.4); ax.set_axisbelow(True)
        for s in ax.spines.values(): s.set_visible(True);s.set_linewidth(.52);s.set_color("#4B5563")
        ax.text(-.09,1.08,label,transform=ax.transAxes,fontweight="bold",fontsize=8.5)
    fig.suptitle("Formal WUI and geometric near-edge bands are compared as distinct spatial objects",fontsize=9.2,fontweight="bold",y=.988)
    fig.subplots_adjust(left=.11,right=.98,top=.89,bottom=.12,wspace=.38,hspace=.60)
    for ext in ["png","pdf","svg","tiff"]: fig.savefig(FIG/ext/f"{STEM}.{ext}",dpi=600 if ext in {"png","tiff"} else None,bbox_inches="tight",transparent=True)
    plt.close(fig)


def main() -> None:
    ensure_dirs(); cache = OUT / "near_edge_event_wui_classification.csv.gz"
    if cache.exists(): events = pd.read_csv(cache)
    else:
        events = sample_wui(add_coordinates(load_matches())); events.to_csv(cache,index=False,compression="gzip")
    panel = scope_panel(events); agreement, ranks, composition, coverage = summaries(events,panel)
    panel.to_csv(OUT/"wui_near_edge_city_year_panel.csv.gz",index=False,compression="gzip")
    agreement.to_csv(SOURCE/"figs30_city_year_concordance.csv",index=False);ranks.to_csv(SOURCE/"figs30_city_rank_concordance.csv",index=False)
    composition.to_csv(SOURCE/"figs30_landcover_composition.csv",index=False);coverage.to_csv(SOURCE/"figs30_spatial_capture_summary.csv",index=False)
    plot(agreement,ranks,composition,coverage,panel)
    c48=coverage.set_index("scope").loc["0-4.8 km"];a48=agreement[(agreement.scope=="0-4.8 km")&(agreement.metric=="repi")].iloc[0];r48=ranks.set_index("scope").loc["0-4.8 km"]
    REPORT.write_text(f"""# Formal WUI and near-edge concordance results\n\nThe formal 10 m Global WUI raster was sampled independently at GFA ignition locations within 10 km of 524 population-threshold urban-centre boundaries. Geometric bands were not treated as WUI definitions.\n\nFor the 0-4.8 km band, {c48.formal_wui_repi_captured:.1%} of formal-WUI REPI within the 10 km comparison domain was captured, while {c48.scope_repi_in_formal_wui:.1%} of band REPI occurred at formal-WUI pixels. City-year REPI concordance with formal WUI was rho={a48.spearman_rho:.3f}; cumulative city-rank concordance was rho={r48.cumulative_rank_rho:.3f}, and Top-20% Jaccard overlap was {r48.top20_jaccard:.3f}.\n\nInterpretation must distinguish spatial overlap from outcome concordance. A broad near-edge band can be described as WUI-adjacent only if the corresponding metric supports that statement; it is never relabelled as formal WUI.\n""",encoding="utf-8")
    CAPTION.write_text("**Figure S30 | Formal WUI and near-edge concordance.** Formal 10 m Global WUI classes were sampled independently at GFA ignition locations and compared with 0-2.4, 0-4.8 and 0-10 km geometric bands. Panels show formal-WUI capture and band purity, city-year and cumulative-rank concordance, city-level cumulative REPI agreement and landscape composition. The test evaluates empirical correspondence and does not redefine any distance band as WUI.",encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__": main()
