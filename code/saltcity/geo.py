"""
geo.py — distances, and which ZIP code a point is in.

`haversine_km` is provided. You write `add_zips` and `zip_centers` with GeoPandas
(Lesson 6-4).
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from .settings import LATLON_CRS, METERS_CRS


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line ("as the crow flies") distance in kilometers.  *(Provided.)*

    Works on single numbers or on whole pandas columns at once:

        haversine_km(43.0480, -76.1545, 43.0405, -76.1185)   ->  3.02
        visits["d_home"] = haversine_km(visits["home_lat"], visits["home_lon"],
                                        visits["shop_lat"], visits["shop_lon"])

    A missing coordinate (NaN) gives a missing distance (NaN).
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    km = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    return km.item() if np.ndim(km) == 0 else km


def points_in_zips(df, lat_col, lon_col, zips):
    """Spatial-join points (from df's lat/lon columns) into zip polygons. Returns the zip code Series, aligned to df's index."""
    points = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, zips, how="left", predicate="within")
    return joined["zip"]

def add_zips(customers, zips):
    """Add home_zip and work_zip columns to a copy of customers, via spatial join."""
    out = customers.copy()
    out["home_zip"] = points_in_zips(out, "home_lat", "home_lon", zips).values
    out["work_zip"] = points_in_zips(out, "work_lat", "work_lon", zips).values
    return out

def zip_centers(zips):
    """Return a DataFrame with columns zip, lat, lon — the centroid of each zip polygon."""
    projected = zips.to_crs("EPSG:32618")
    centroids = projected.geometry.centroid
    centroids_ll = gpd.GeoSeries(centroids, crs="EPSG:32618").to_crs("EPSG:4326")
    return pd.DataFrame({
        "zip": zips["zip"].values,
        "lat": centroids_ll.y.values,
        "lon": centroids_ll.x.values,
    })
