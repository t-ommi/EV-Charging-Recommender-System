import math
import time
from typing import Optional, Tuple

from geopy import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable

#Cache so we don't keep hitting the API for same address
_GEOCODE_CACHE: dict[str, Tuple[float, float]] = {}

def geocode_uk_address(address: str,
                       timeout_s: int = 10,
                       retries: int = 3,
                       backoff_s: float = 1.5) -> Optional[Tuple[float, float]]:
  """
  Converts a given address from the UK into a Tuple of latitude and longitude

  Parameters
  ----------
  address : str
    The UK address to geocode

  Returns
  -------
  Optional[Tuple[float, float]]
    The latitude and longitude of the geocoded address
  """

  if not address or not address.strip():
    return None

  # Use lowercase trimmed version as cache key
  key = address.strip().lower()
  if key in _GEOCODE_CACHE:
    return _GEOCODE_CACHE[key]

  # Nominatim requires a unique user agent
  geolocator = Nominatim(user_agent="ev-route-planner-tc")

  query = f"{address}, UK"

  for attempt in range(1, retries + 1):
    try:
      location = geolocator.geocode(query, timeout=timeout_s)

      if location is None:
        return None

      coords = (float(location.latitude), float(location.longitude))

      # Store in cache for future runs
      _GEOCODE_CACHE[key] = coords

      return coords

    # If the service times out or is temporarily unavailable, retry
    except (GeocoderTimedOut, GeocoderUnavailable):
      if attempt == retries:
        return None
      time.sleep(backoff_s * attempt)

  return None


def calc_distance_lonlat(lon1, lat1, lon2, lat2) -> float:
  """
  Calculate the distance between two points using the Haversine formula.
  Parameters
  ----------
  lon1 : float
    The longitude of the first point
  lat1 : float
    The latitude of the first point

  lon2 : float
    The longitude of the second point
  lat2 : float
    The latitude of the second point

  Returns
  -------
  float
    The distance between the two points

  """
  R = 6371.0
  lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
  dlon = lon2 - lon1
  dlat = lat2 - lat1
  a = (
      math.sin(dlat / 2) ** 2
      + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
  )
  a = min(1.0, a)
  c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
  return R * c