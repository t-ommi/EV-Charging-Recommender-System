import json
from datetime import datetime
from typing import Dict, Any, List, Tuple, NamedTuple
from pymongo import MongoClient


from try5.charger_search import filter_chargers
from try5.geo_utilities import calc_distance_lonlat, geocode_uk_address
from try5.mongo_client import ensure_geojson, ensure_2dsphere_index
from try5.pareto_frontier import try_add_pareto, EPS_DIST_KM, EPS_TIME_H, EPS_STOPS
from try5.osrm import osrm_route, point_x_miles_routes

class Amenities(NamedTuple): #Define the amenities that route will filter with
    food: bool
    toilet: bool
    shop: bool

def route_finder(
    origin: str,
    destination: str,
    trip_leniency: float,
    range_left: float,
    vehicle_range: float,
    desired_soc: float,
    max_stops: int,
    soc_buffer: Tuple[float, float],
    connection_types: List[int] | None,
    include_amenities: Amenities,
    min_charging_speed: int,
    battery_capacity_kwh: float,
    per_leg_candidate_limit: int = 400,
    branch_factor: int = 40,
    exclude_private: bool = True,

    mongo_uri: str = "mongodb://localhost:27017",

) -> Dict[str, Any]:
  """
  Find all possible routes from origin to destination.

  Parameters
  -----------
  origin : str
    Origin of the route.
  destination : str
    Destination of the route.
  trip_leniency : float
    The amount of detour that a candidate route can exceed past the direct distance. E.g. 1.2 -> 20% additional route length.
  range_left: float
    Remaining range of vehicle.
  vehicle_range: float
    Vehicle range.
  desired_soc: float
    SoC must be greater than or equal to when reaching destination.
  max_stops: int
    Maximum number of stops.
  soc_buffer : Tuple[float,float]
    The lower and upper limit of SoC that vehicle should not operate below the lower limit or charge above the upper limit.
  per_leg_candidate_limit : int
    The maximum number of chargers to consider for each leg.
  connection_types : List[int] | None
    List of connection types that vehicle can use where none -> no restrictions
  include_amenities : Amenities
    Whether to include amenities in the route where it is [food, toilet, shop]
  exclude_private : bool
    Whether to exclude private chargers that are publicly inaccessible.
  min_charging_speed : int
    Minimum charging speed of charger preferred by user
  battery_capacity_kwh : float
    Battery capacity of vehicle (kwh).


  mongo_uri: str
    MongoDB URI.
  Returns
  -----------
  Dict[str, Any]
    All possible routes from origin to destination.
  """

  #Geocode the addresses and check that geocoding occurs correctly
  origin_coords = geocode_uk_address(origin)
  destination_coords = geocode_uk_address(destination)
  if origin_coords is None or destination_coords is None:
    raise RuntimeError(f"Could not geocode destination: {destination}")
    return {"Success": False, "Reason": "Geocoding failed.", "Origin": origin, "Destination": destination}

  #Retrieve the latitude and longitude of addresses
  origin_lat, origin_lon = origin_coords
  destination_lat, destination_lon = destination_coords

  osrm_fastest_route = osrm_route((origin_lat, origin_lon), (destination_lat, destination_lon))
  print(osrm_fastest_route)


  return {
    "Success": True,
  }

if __name__ == "__main__":
  amenities = Amenities(food=False,toilet=False,shop=False)
  result = route_finder(
      origin="14 Shaftesbury Ave, Southampton",
      destination="14 Sinclair Gardens, Bishopbriggs",
      range_left=350,
      vehicle_range=350,
      desired_soc=0.2,
      soc_buffer=(0.2,0.8),
      trip_leniency=1.4,
      max_stops=3,
      connection_types=None,
      include_amenities=amenities,
      min_charging_speed=0,
      battery_capacity_kwh=65,
      per_leg_candidate_limit=2000,
  )
  # Timestamped filename to avoid overwrites
  ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  out_file = f"routes_{ts}.json"

  with open(out_file, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

  print(f"Routes written to {out_file}")
  print(f"Routes found: {result['routes_found']}")
