"""WHISP-446: Built-in `std.geo` Haversine distance, bounding box & GeoJSON helpers."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple


EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    rlat1, rlon1, rlat2, rlon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = rlat2 - rlat1
    dlon = rlon2 - rlon1
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def bounding_box(points: Iterable[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    pts = list(points)
    if not pts:
        raise ValueError("points must be non-empty")
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    return (min(lats), min(lons), max(lats), max(lons))


def geojson_point(lat: float, lon: float, properties: Dict[str, object] | None = None) -> Dict[str, object]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": dict(properties or {}),
    }
