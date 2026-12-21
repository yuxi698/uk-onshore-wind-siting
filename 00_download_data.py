"""Optional source preparation for a full local rebuild. See SOURCES.md before use.

Source                      -> file in datasets/downloaded/
REPD Q3 2026 (DESNZ)        -> repd_q3_2026.csv
WorldPop 2025 1 km (GBR)    -> worldpop_gbr_2025_1km.tif
ONS countries / ITL1 2025   -> ons_countries_2025.geojson, ons_itl1_2025.geojson
WDPA polygons (UNEP-WCMC)   -> wdpa_gbr.gpkg
Natural Earth admin-1 (UK)  -> ne_admin1_uk.gpkg          (county names for labelling sites)
Natural Earth roads (UK)    -> ne_roads_uk.gpkg           (motorways and other major roads)
OSM aerodromes              -> osm_aerodromes.geojson
ESA WorldCover 2021 (10 m)  -> worldcover_frac_1km.tif   (class fractions on the 1 km grid)
Copernicus GLO-90 DEM       -> dem_slope_1km.tif         (mean elevation, mean slope, share of steep land)

Usage:  python 00_download_data.py            (all steps)
        python 00_download_data.py step_dem   (one step)
"""

import math
import sys
import time

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import Point

from config import BNG, CELL, DL, NX, NY, X0, X1, Y0, Y1

sys.stdout.reconfigure(encoding="utf-8")
S = requests.Session()
S.headers["User-Agent"] = "wind-siting-coursework/1.0 (python-requests)"
GRID_T = from_origin(X0, Y1, CELL, CELL)
LL = transform_bounds(BNG, "EPSG:4326", X0, Y0, X1, Y1, densify_pts=50)  # lon/lat box of the grid


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print("have", dest.name)
        return
    r = S.get(url, timeout=300)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print("saved", dest.name, len(r.content) // 1024, "kB")


def arcgis_layer(url, dest, where="1=1", fields="*", simplify=None, page=1000):
    """Page through an ArcGIS FeatureServer layer and save it as one file."""
    if dest.exists():
        print("have", dest.name)
        return
    feats, off = [], 0
    while True:
        p = dict(
            where=where,
            outFields=fields,
            f="geojson",
            outSR=4326,
            resultOffset=off,
            resultRecordCount=page,
        )
        if simplify:
            p["maxAllowableOffset"] = simplify
        js = None
        for attempt in range(6):
            try:
                r = S.get(url + "/query", params=p, timeout=300)
                r.raise_for_status()
                js = r.json()
                if "features" in js:
                    break
            except Exception as e:  # noqa: BLE001 - retry on any network error
                print("  retry", attempt, str(e)[:100])
            time.sleep(5)
        got = js.get("features", [])
        feats += got
        off += len(got)
        print("  ", dest.name, off)
        if len(got) < page:
            break
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    g.to_file(dest, driver="GPKG" if dest.suffix == ".gpkg" else "GeoJSON")
    print("saved", dest.name, len(g), "features")


def overpass(query, dest, to_row):
    if dest.exists():
        print("have", dest.name)
        return
    els = None
    for host in (
        "https://overpass-api.de/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ):
        try:
            r = S.post(host, data={"data": query}, timeout=1500)
            r.raise_for_status()
            els = r.json()["elements"]
            break
        except Exception as e:  # noqa: BLE001
            print("  overpass failed at", host, str(e)[:100])
    if els is None:
        raise SystemExit("Overpass unavailable - try again later")
    rows = [to_row(e) for e in els]
    g = gpd.GeoDataFrame([r for r in rows if r], crs=4326)
    g.to_file(dest, driver="GPKG" if dest.suffix == ".gpkg" else "GeoJSON")
    print("saved", dest.name, len(g), "features")


def step_vectors():
    fetch(
        "https://assets.publishing.service.gov.uk/media/6af42ff0a4004bdbe54e54a5/REPD_Publication_Q3_2026.csv",
        DL / "repd_q3_2026.csv",
    )
    fetch(
        "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/GBR/v1/1km_ua/constrained/"
        "gbr_pop_2025_CN_1km_R2025A_UA_v1.tif",
        DL / "worldpop_gbr_2025_1km.tif",
    )
    ons = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/"
    arcgis_layer(
        ons + "Countries_December_2025_Boundaries_UK_BUC/FeatureServer/0",
        DL / "ons_countries_2025.geojson",
    )
    arcgis_layer(ons + "ITL1_JAN_2025_UK_BUC/FeatureServer/0", DL / "ons_itl1_2025.geojson")
    arcgis_layer(
        "https://data-gis.unep-wcmc.org/server/rest/services/ProtectedSites/The_World_Database_of_Protected_Areas/FeatureServer/1",
        DL / "wdpa_gbr.gpkg",
        where="iso3='GBR'",
        fields="site_id,name_eng,desig_eng,iucn_cat,status,realm,rep_area,site_type",
        simplify=0.0005,
        page=500,
    )
    if not (
        DL / "ne_admin1_uk.gpkg"
    ).exists():  # county / unitary-authority names, used only to label the sites
        fetch(
            "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip",
            DL / "ne_10m_admin_1.zip",
        )
        ne = gpd.read_file(
            f"zip://{DL / 'ne_10m_admin_1.zip'}", columns=["admin", "name", "geometry"]
        )
        ne[ne.admin == "United Kingdom"][["name", "geometry"]].to_file(
            DL / "ne_admin1_uk.gpkg", driver="GPKG"
        )
        (DL / "ne_10m_admin_1.zip").unlink()
        print("saved ne_admin1_uk.gpkg")
    if not (
        DL / "ne_roads_uk.gpkg"
    ).exists():  # major roads (motorways, primary and secondary highways)
        fetch(
            "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_roads.zip",
            DL / "ne_10m_roads.zip",
        )
        rd = gpd.read_file(f"zip://{DL / 'ne_10m_roads.zip'}", bbox=tuple(LL))
        rd = rd[~rd["type"].str.contains("Ferry", na=False)][["type", "name", "geometry"]]
        rd.to_file(DL / "ne_roads_uk.gpkg", driver="GPKG")
        (DL / "ne_10m_roads.zip").unlink()
        print("saved ne_roads_uk.gpkg", len(rd), "features")


def _aerodrome(e):
    if "lon" in e:
        pt = Point(e["lon"], e["lat"])
    elif "center" in e:
        pt = Point(e["center"]["lon"], e["center"]["lat"])
    else:
        return None
    t = e.get("tags", {})
    return dict(
        name=t.get("name"),
        iata=t.get("iata"),
        icao=t.get("icao"),
        kind=t.get("aerodrome:type"),
        military=t.get("military"),
        geometry=pt,
    )


def step_osm():
    uk = 'area["ISO3166-1"="GB"][admin_level=2]->.uk;'
    overpass(
        f'[out:json][timeout:600];{uk}(nwr["aeroway"="aerodrome"](area.uk););out center tags;',
        DL / "osm_aerodromes.geojson",
        _aerodrome,
    )


def tiles(step):
    for lat in range(int(math.floor(LL[1] / step) * step), int(math.ceil(LL[3])), step):
        for lon in range(int(math.floor(LL[0] / step) * step), int(math.ceil(LL[2])), step):
            yield lat, lon


def step_worldcover():
    """ESA WorldCover 2021 v200: share of each land-cover class inside every 1 km cell (read at ~80 m)."""
    dest = DL / "worldcover_frac_1km.tif"
    if dest.exists():
        print("have", dest.name)
        return
    classes = [
        10,
        20,
        30,
        40,
        50,
        60,
        80,
        90,
        100,
    ]  # tree, shrub, grass, crop, built-up, bare, water, wetland, moss
    acc = np.zeros((len(classes), NY, NX), "float32")
    wsum = np.zeros((NY, NX), "float32")
    for lat, lon in tiles(3):
        name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
        url = f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{name}_Map.tif"
        try:
            with rasterio.open(url) as src:
                a = src.read(
                    1, out_shape=(src.height // 8, src.width // 8), resampling=Resampling.nearest
                )
                t = src.transform * src.transform.scale(8, 8)
                crs = src.crs
        except rasterio.errors.RasterioIOError:
            print("  no tile", name)
            continue
        if not (a > 0).any():
            continue
        cover = np.zeros((NY, NX), "float32")
        reproject(
            (a > 0).astype("float32"),
            cover,
            src_transform=t,
            src_crs=crs,
            dst_transform=GRID_T,
            dst_crs=BNG,
            resampling=Resampling.average,
        )
        new = cover > wsum  # tiles do not overlap; keep the tile that covers the cell best
        wsum = np.maximum(wsum, cover)
        for i, c in enumerate(classes):
            frac = np.zeros((NY, NX), "float32")
            reproject(
                (a == c).astype("float32"),
                frac,
                src_transform=t,
                src_crs=crs,
                dst_transform=GRID_T,
                dst_crs=BNG,
                resampling=Resampling.average,
            )
            acc[i] = np.where(new, frac, acc[i])
        print("  worldcover", name)
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        height=NY,
        width=NX,
        count=len(classes),
        dtype="float32",
        crs=BNG,
        transform=GRID_T,
        compress="deflate",
    ) as dst:
        dst.write(acc)
        for i, c in enumerate(classes):
            dst.set_band_description(i + 1, f"class_{c}")
    print("saved", dest.name)


def step_dem():
    """Copernicus GLO-90: slope is computed on the ~90 m data tile by tile, then averaged into 1 km cells."""
    dest = DL / "dem_slope_1km.tif"
    if dest.exists():
        print("have", dest.name)
        return
    elev = np.full((NY, NX), np.nan, "float32")
    slope = np.full((NY, NX), np.nan, "float32")
    steep = np.full((NY, NX), np.nan, "float32")
    for lat, lon in tiles(1):
        ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
        stem = f"Copernicus_DSM_COG_30_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
        try:
            with rasterio.open(
                f"/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/{stem}/{stem}.tif"
            ) as src:
                z = src.read(1).astype("float32")
                t = src.transform
                crs = src.crs
        except rasterio.errors.RasterioIOError:
            continue  # all-sea tiles do not exist
        dy = abs(t.e) * 111_320.0
        dx = t.a * 111_320.0 * math.cos(math.radians(lat + 0.5))
        gy, gx = np.gradient(z, dy, dx)
        sl = np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")
        for src_arr, dst_arr in ((z, elev), (sl, slope), ((sl > 10).astype("float32"), steep)):
            tmp = np.full((NY, NX), np.nan, "float32")
            reproject(
                src_arr,
                tmp,
                src_transform=t,
                src_crs=crs,
                dst_transform=GRID_T,
                dst_crs=BNG,
                resampling=Resampling.average,
                dst_nodata=np.nan,
            )
            ok = ~np.isnan(tmp) & np.isnan(dst_arr)
            dst_arr[ok] = tmp[ok]
        print("  dem", ns, lat, ew, lon)
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        height=NY,
        width=NX,
        count=3,
        dtype="float32",
        crs=BNG,
        transform=GRID_T,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(np.stack([elev, slope, steep]))
        for i, n in enumerate(["elevation_m", "mean_slope_deg", "share_steeper_than_10deg"]):
            dst.set_band_description(i + 1, n)
    print("saved", dest.name)


def wfs_layer(base, layer, dest, simplify_m=50):
    """Download one WFS layer as GeoJSON (in British National Grid), simplify it and save it."""
    if dest.exists():
        print("have", dest.name)
        return
    r = S.get(
        base,
        params=dict(
            service="WFS",
            version="2.0.0",
            request="GetFeature",
            typeNames=layer,
            outputFormat="application/json",
            srsName="EPSG:27700",
        ),
        timeout=1200,
    )
    r.raise_for_status()
    g = gpd.GeoDataFrame.from_features(r.json()["features"], crs=BNG)
    g["geometry"] = g.geometry.make_valid().simplify(simplify_m)
    g[["geometry"]].to_file(dest, driver="GPKG")
    print("saved", dest.name, len(g), "features")


def step_extra():
    """Layers added for the second version of the analysis: a second wind dataset, peat maps, Green Belt, turbine curves."""
    # Global Wind Atlas v3: mean wind speed at 100 m, 250 m grid (DTU / World Bank, CC BY 4.0)
    fetch(
        "https://globalwindatlas.info/api/gis/country/GBR/wind-speed/100",
        DL / "gwa_wind_speed_100m.tif",
    )
    # peat: Scotland (NatureScot, classes 1-2), England (Natural England, England Peat Map), Wales (Welsh Government, deep peat)
    wfs_layer(
        "https://ogc.nature.scot/geoserver/renewables/wfs",
        "renewables:carbonpeatlandwind",
        DL / "peat_scotland.gpkg",
    )
    arcgis_layer(
        "https://services.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services/peaty_soil_extent_v1/FeatureServer/0",
        DL / "peat_england.gpkg",
        where="Shape__Area>=20000",
        fields="DN",
        simplify=0.0005,
        page=1000,
    )
    wfs_layer(
        "https://datamap.gov.wales/geoserver/ows",
        "geonode:GWC21_Deep_Peat_and_Modified_Deep_Peat",
        DL / "peat_wales.gpkg",
    )
    # Green Belt in England (MHCLG, planning.data.gov.uk, Open Government Licence)
    if not (DL / "green_belt_england.gpkg").exists():
        fetch(
            "https://files.planning.data.gov.uk/dataset/green-belt.geojson",
            DL / "green_belt.geojson",
        )
        gb = gpd.read_file(DL / "green_belt.geojson").to_crs(BNG)
        gb["geometry"] = gb.geometry.make_valid().simplify(50)
        gb[["geometry"]].to_file(DL / "green_belt_england.gpkg", driver="GPKG")
        (DL / "green_belt.geojson").unlink()
        print("saved green_belt_england.gpkg", len(gb), "features")
    # turbine power curves from the Open Energy Platform turbine library (via windpowerlib)
    if not (DL / "turbine_power_curves.csv").exists():
        import pandas as pd
        from windpowerlib import WindTurbine

        rows = []
        for t in ("E48/800", "V80/2000", "V112/3300", "V117/3600", "E-141/4200"):
            pc = WindTurbine(turbine_type=t, hub_height=100).power_curve
            rows.append(
                pd.DataFrame(dict(turbine=t, wind_speed=pc.wind_speed, power_kw=pc.value / 1000))
            )
        pd.concat(rows).to_csv(DL / "turbine_power_curves.csv", index=False)
        print("saved turbine_power_curves.csv")


if __name__ == "__main__":
    for step in (step_vectors, step_osm, step_worldcover, step_dem, step_extra):
        if len(sys.argv) < 2 or step.__name__ in sys.argv[1:]:
            print("==", step.__name__)
            step()
