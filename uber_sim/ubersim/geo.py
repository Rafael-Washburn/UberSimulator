"""Zone geometry: centroids, nearest neighbours (for driver repositioning and surge smoothing),
and a simplified GeoJSON for the map."""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import N_ZONES


@dataclass
class Geo:
    lon: np.ndarray    # (Z,)
    lat: np.ndarray    # (Z,)
    nbr: np.ndarray    # (Z,K) indices of the K nearest zones

    def save(self, path):
        np.savez_compressed(path, lon=self.lon, lat=self.lat, nbr=self.nbr)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["lon"], z["lat"], z["nbr"])


def nearest_neighbors(lon, lat, k=6):
    x = (lon - lon.mean()) * np.cos(np.radians(lat.mean()))
    y = lat - lat.mean()
    d = (x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1)[:, :k]


def _extract_shapefile(zip_path: str, extract_dir: Path) -> Path:
    """Unzip with Python (robust to nested folders) and return the .shp path."""
    if not zipfile.is_zipfile(zip_path):
        raise SystemExit(f"{zip_path} is not a valid zip file (interrupted or blocked download?). "
                         "Delete it and run `python -m ubersim.cli download` again.")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(extract_dir)
    shps = sorted(extract_dir.rglob("*.shp"))
    if not shps:
        raise SystemExit(f"no .shp file found inside {zip_path}")
    return shps[0]


def build_from_shapefile(zip_path: str, out_npz: str, out_geojson: str, k: int = 6, simplify_deg: float = 0.0004):
    """Needs geopandas. Reads TLC's taxi_zones.zip (EPSG:2263), writes centroids + GeoJSON (EPSG:4326)."""
    import geopandas as gpd

    shp = _extract_shapefile(zip_path, Path(out_npz).parent / "taxi_zones_shp")
    g = gpd.read_file(shp)
    g = g[g["LocationID"].between(1, N_ZONES)]
    # TLC lists some zones in several polygons; dissolve to one row per LocationID.
    g = g.dissolve(by="LocationID", aggfunc="first").reset_index().sort_values("LocationID")
    cent = gpd.GeoSeries(g.geometry.centroid, crs=g.crs).to_crs(4326)   # centroid in the projected CRS
    g = g.to_crs(4326)
    lon = np.full(N_ZONES, np.nan); lat = np.full(N_ZONES, np.nan)
    ids = g["LocationID"].to_numpy().astype(int) - 1
    lon[ids], lat[ids] = cent.x.to_numpy(), cent.y.to_numpy()
    lon = np.where(np.isnan(lon), np.nanmean(lon), lon); lat = np.where(np.isnan(lat), np.nanmean(lat), lat)
    Geo(lon, lat, nearest_neighbors(lon, lat, k)).save(out_npz)

    g["geometry"] = g.geometry.simplify(simplify_deg)
    out = g[["LocationID", "zone", "borough", "geometry"]]
    with open(out_geojson, "w") as f:
        f.write(out.to_json())
