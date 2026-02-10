import math
import requests
from typing import Tuple, List, Dict, Any

LatLon = Tuple[float, float]

def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres."""
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def point_along_polyline(coords_lonlat: List[Tuple[float, float]], target_m: float) -> LatLon:
    """
    coords_lonlat: list of (lon, lat) points along route
    target_m: distance from start in metres
    returns (lat, lon)
    """
    if not coords_lonlat:
        raise ValueError("Empty route geometry")

    # If target is <= 0, return start
    start_lon, start_lat = coords_lonlat[0]
    if target_m <= 0:
        return (start_lat, start_lon)

    cum = 0.0
    for i in range(len(coords_lonlat) - 1):
        lon1, lat1 = coords_lonlat[i]
        lon2, lat2 = coords_lonlat[i + 1]
        seg = haversine_m(lat1, lon1, lat2, lon2)

        if seg <= 0:
            continue

        if cum + seg >= target_m:
            # Interpolate within this segment
            remaining = target_m - cum
            t = remaining / seg
            lat = lerp(lat1, lat2, t)
            lon = lerp(lon1, lon2, t)
            return (lat, lon)

        cum += seg

    # If target beyond route length, return end
    end_lon, end_lat = coords_lonlat[-1]
    return (end_lat, end_lon)

def osrm_route(origin: LatLon, dest: LatLon, base_url: str = "https://router.project-osrm.org") -> Dict[str, Any]:
    """
    origin/dest are (lat, lon)
    """
    (olat, olon) = origin
    (dlat, dlon) = dest
    url = f"{base_url}/route/v1/driving/{olon},{olat};{dlon},{dlat}"
    params = {
        "overview": "full",
        "geometries": "geojson",
        "steps": "false",
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if data.get("code") != "Ok" or not data.get("routes"):
        raise RuntimeError(f"OSRM error: {data}")
    return data["routes"][0]

def point_x_miles_from_origin_on_osrm_route(origin: LatLon, dest: LatLon, x_miles: float) -> LatLon:
    route = osrm_route(origin, dest)
    coords = route["geometry"]["coordinates"]  # list of [lon, lat]
    target_m = x_miles * 1609.344
    return point_along_polyline([(c[0], c[1]) for c in coords], target_m)

# ---- Example ----
if __name__ == "__main__":
    origin = (51.5074, -0.1278)      # London (lat, lon)
    dest   = (52.4862, -1.8904)      # Birmingham (lat, lon)

    p = point_x_miles_from_origin_on_osrm_route(origin, dest, 50)
    print("Point 50 miles along route:", p)  # (lat, lon)
