import math
from typing import Optional, Tuple

from geopy import Nominatim


def geocode_uk_address(address) -> Optional[Tuple[float, float]]:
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

  geolocator = Nominatim(user_agent="ev_routing_dev")
  location = geolocator.geocode(address + ", UK")
  if location is None:
    return None
  return location.latitude, location.longitude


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