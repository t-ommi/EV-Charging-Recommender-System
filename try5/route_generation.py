import json
from datetime import datetime
from typing import Dict, Any, List, Tuple, NamedTuple
from pymongo import MongoClient


from charger_search import filter_chargers
from geo_utilities import calc_distance_lonlat, geocode_uk_address
from mongo_client import ensure_geojson, ensure_2dsphere_index
from pareto_frontier import try_add_pareto, EPS_DIST_KM, EPS_TIME_H, EPS_STOPS
from osrm import osrm_route, point_x_miles_routes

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
  #TODO remove this example for now
  waitrose_route = {'geometry': {'coordinates': [[-1.391044, 50.928379], [-1.391119, 50.928178], [-1.391204, 50.927962], [-1.391392, 50.927484], [-1.391422, 50.927418], [-1.391461, 50.927366], [-1.39148, 50.927342], [-1.391514, 50.927301], [-1.391411, 50.927246], [-1.391293, 50.927183], [-1.391112, 50.927076], [-1.391073, 50.927055], [-1.391034, 50.927034], [-1.390995, 50.927013], [-1.390849, 50.926952], [-1.390932, 50.926921], [-1.391019, 50.926886], [-1.391062, 50.926866], [-1.391105, 50.926846], [-1.391287, 50.926763], [-1.39146, 50.926672], [-1.391639, 50.926578], [-1.391664, 50.926564], [-1.391688, 50.926551], [-1.391742, 50.926523], [-1.392011, 50.926355], [-1.392077, 50.926312], [-1.392216, 50.926219], [-1.392468, 50.926027], [-1.392674, 50.925854], [-1.392981, 50.925581], [-1.393002, 50.925563], [-1.393021, 50.925545], [-1.393268, 50.925315], [-1.393377, 50.925216], [-1.393438, 50.925161], [-1.393557, 50.925053], [-1.393851, 50.924769], [-1.393879, 50.924742], [-1.393974, 50.92465], [-1.394115, 50.924695], [-1.394146, 50.924705], [-1.394277, 50.924747], [-1.394308, 50.924757], [-1.394472, 50.924809], [-1.39457, 50.92484], [-1.394674, 50.924873], [-1.394809, 50.924916], [-1.394978, 50.924693], [-1.395078, 50.924615], [-1.395179, 50.924536], [-1.395133, 50.924469]], 'type': 'LineString'}, 'legs': [{'steps': [], 'distance': 649.1, 'duration': 118.5, 'summary': '', 'weight': 3391.7}], 'distance': 649.1, 'duration': 118.5, 'weight_name': 'routability', 'weight': 3391.7}

  print(osrm_fastest_route)


  return {
    "Success": True,
  }

if __name__ == "__main__":
  amenities = Amenities(food=False,toilet=False,shop=False)
  result = route_finder(
      origin="14 Shaftesbury Ave, Southampton",
      destination="Waitrose, Portswood",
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
  # # Timestamped filename to avoid overwrites
  # ts = datetime.now().strftime("%Y%m%d_%H%M%S")
  # out_file = f"routes_{ts}.json"
  #
  # with open(out_file, "w", encoding="utf-8") as f:
  #   json.dump(result, f, indent=2)
  #
  # print(f"Routes written to {out_file}")
  # print(f"Routes found: {result['routes_found']}")
