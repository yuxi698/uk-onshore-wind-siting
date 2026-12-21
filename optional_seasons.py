"""Re-sample seasonal speeds at English validation sites from the full course and Atlas files."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from scipy import ndimage
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

PROVIDED = Path(sys.argv[1]) / "datasets"
DL = PROVIDED / "downloaded"
BNG = "EPSG:27700"
T = from_origin(0, 1230000, 1000, 1000)
SHAPE = (1230, 660)


def fill_nearest(a):
    idx = ndimage.distance_transform_edt(np.isnan(a), return_distances=False, return_indices=True)
    return a[tuple(idx)]


ws = xr.open_dataset(PROVIDED / "wind_speed_5km.nc", engine="h5netcdf")[
    "wind_speed_baseline_median"
]
src_t = from_origin(float(ws.x[0]) - 2500, float(ws.y[0]) + 2500, 5000, 5000)
seasons = []
for s in ws.season.values:
    out = np.zeros(SHAPE, "float32")
    reproject(
        fill_nearest(ws.sel(season=s).values.astype("float32")),
        out,
        src_transform=src_t,
        src_crs=BNG,
        dst_transform=T,
        dst_crs=BNG,
        resampling=Resampling.bilinear,
    )
    seasons.append(out)
with rasterio.open(DL / "gwa_wind_speed_100m.tif") as r:
    gwa = np.full(SHAPE, np.nan, "float32")
    reproject(
        rasterio.band(r, 1),
        gwa,
        dst_transform=T,
        dst_crs=BNG,
        resampling=Resampling.average,
        dst_nodata=np.nan,
    )
gwa = fill_nearest(np.where(gwa > 0, gwa, np.nan))
ratio = gwa / ndimage.uniform_filter(
    gwa, size=5, mode="nearest"
)  # fine-scale pattern: cell relative to its 5 km neighbourhood

t = pd.read_csv("english_sample.csv")
iy = (1230000 - t.north) // 1000
ix = t.east // 1000
for j, s in enumerate(seasons):
    t["v" + str(j)] = (s * ratio)[iy, ix]
print(t.describe().round(3))
t.to_csv("outputs/seasonal_check.csv", index=False)
