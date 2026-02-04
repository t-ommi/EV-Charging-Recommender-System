import json
from datetime import datetime
from typing import Dict, Any, List, Tuple, NamedTuple
from pymongo import MongoClient


from try4.charger_search import filter_chargers
from try4.geo_utilities import calc_distance_lonlat, geocode_uk_address
from try4.mongo_client import ensure_geojson, ensure_2dsphere_index
from try4.pareto_frontier import try_add_pareto, EPS_DIST_KM, EPS_TIME_H, EPS_STOPS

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

  #Calculate the distance of trip and the maximum allowable distance of candidate route
  direct_dist = calc_distance_lonlat(origin_lon, origin_lat, destination_lon, destination_lat)
  max_trip_dist = direct_dist * trip_leniency


  start_soc = max(0.0, min(1.0, range_left/vehicle_range))

  # Connect to MongoDB, verify the server is reachable, and access the OCM poi collection
  client = MongoClient(mongo_uri, serverSelectionTimeoutMS = 5000)
  client.admin.command("ping")
  poi_col = client["ocm_mirror"]["poi"]

  # Ensure Geo and Index, requirements for $near and $geoWithin to work
  ensure_geojson(poi_col)
  ensure_2dsphere_index(poi_col)

  routes: List[Dict[str, Any]] = []
  route_id = 0
  pruned = 0
  expanded = 0

  def dfs(
      cur_lat: float,
      cur_lon: float,
      cur_soc: float,
      total_distance: float,
      total_stop_time: float,
      legs: List[Dict[str, Any]],
      visited: set[int],
      stops: int
  ):
    """
    Search via depth-first search to find all possible routes from origin to destination
    and prune branch when exceeding trip_leniency or max_stops reached.

    Parameters
    -----------
    cur_lat : float
        Latitude.
    cur_lon : float
        Longitude.
    cur_soc : float
        Current Soc
    total_distance : float
        Current distance travelled in km.
    total_stop_time : float
        Total time at charging stations in hours.
    legs : List[Dict[str, Any]]
        List of previous stops information.
    visited : set
        A set of visited charger stations for that branch.
    stops : int
        Number of stops.

    Returns
    -----------
    List[Dict[str, Any]]
        List of routes.
    """

    def chargers_near(cur_lat, cur_lon, max_leg_distance, min_leg_distance,limit):
      """
      Query chargers within an annulus (ring) around the current position:
      chargers that are no farther than max_leg_distance and no closer than min_leg_distance.

      Distances are interpreted in kilometres and converted to metres for MongoDB.

      Parameters
      ----------
      cur_lat : float
          Latitude.
      cur_lon : float
          Longitude.
      max_leg_distance : float
          Maximum allowed distance to a charging station (km).
      min_leg_distance
          Minimum required distance to a charging station (km).
      Returns
      ----------
      List[Dict[str, Any]]
          List of chargers satisfying the distance band and any additional filters.
      """

      if max_leg_distance < 0 or min_leg_distance < 0:
        raise ValueError("Distances must be non-negative.")
      if min_leg_distance > max_leg_distance:
        raise ValueError(
            "min_leg_distance cannot be greater than max_leg_distance.")

      query = {
        "AddressInfo.CountryID": 1,  # UK
        "AddressInfo.Location": {
          "$near": {
            "$geometry": {"type": "Point", "coordinates": [cur_lon, cur_lat]},
            "$minDistance": int(min_leg_distance * 1000),
            "$maxDistance": int(max_leg_distance * 1000),
          }
        },
      }

      projection = {
        "_id": 0,  # 0 -> exclude this field
        "ID": 1,  # 1 -> include this field
        "UsageTypeID": 1,
        "UsageCost": 1,
        "AddressInfo.Title": 1,
        "AddressInfo.Town": 1,
        "AddressInfo.Postcode": 1,
        "AddressInfo.Latitude": 1,
        "AddressInfo.Longitude": 1,
        # If Connections has multiple fields -> returns the full array
        "Connections.PowerKW": 1,  # KW of that connection
        "Connections.Quantity": 1,  # Number of that connection
        "Connections.ConnectionTypeID": 1,
        # Connection Type with OCM ID e.g. -> [25 (Type 2), 33 (CCS Combo 2), 2 (CHAdeMO), 3 (BS1363 3-pin)]
        "Connections.CurrentTypeID": 1,
        # OCM Current Type ID of that connection [10 (AC-Single), 20 (AC-Three), 30 (DC)]
        "has_cafe_1km": 1,
        "has_food_1km": 1,
        "has_toilets_1km": 1,
        "has_shops_1km": 1,
      }

      candidate_chargers = list(
          poi_col.find(query, projection).limit(limit)
      )


      return filter_chargers(
          candidate_chargers,
          min_speed=min_charging_speed,
          connection_types=connection_types,
          exclude_private=exclude_private,
          include_food_cafe=include_amenities.food,
          include_toilet=include_amenities.toilet,
          include_shops_supermarkets=include_amenities.shop,
      )

    def estimate_charge_time(
        soc_start,
        soc_target,
        battery_capacity_kwh,
        charger_max_usable_kw,
    ) -> float:
      #Check for extraordinary cases
      if soc_target <= soc_start:
        return 0.0
      if battery_capacity_kwh <= 0:
        return float("inf")

      eff_kw = float(charger_max_usable_kw or 0.0)
      if eff_kw <= 0:
        return float("inf")

      energy_added = (soc_target - soc_start) * battery_capacity_kwh
      return energy_added / eff_kw


    nonlocal route_id
    nonlocal pruned, expanded
    expanded += 1

    #TODO: should be adjustable by the driver to prevent shortening battery lifespan
    recharged_soc = 1 #the level of soc to be charged at when stopping

    #Check if we reach destination
    to_dest = calc_distance_lonlat(cur_lon, cur_lat, destination_lon,destination_lat) #Distance to destination
    if stops == 3:
      print(
        f"[debug] stops=3 reached to_dest={to_dest:.1f}km total={total_distance:.1f}km")
      print(f"[debug] routes:{len(routes)}")

    lb_distance = total_distance + to_dest   # can't finish shorter than this
    lb_time = total_stop_time                # charging time can't decrease
    lb_stops = stops                         # stops can't decrease

    # If any Pareto route is already better than these lower bounds,
    # then this branch can never produce a new Pareto-optimal route.
    for r in routes:
        if (r["total_distance"] <= lb_distance + EPS_DIST_KM  and
            r["total_stop_time"] <= lb_time + EPS_TIME_H  and
            r["num_stops"] <= lb_stops + EPS_STOPS):
            pruned += 1
            return # Stop exploring branch

    soc_end = cur_soc - (to_dest/vehicle_range) #SoC when reaching destination

    if soc_end >= desired_soc and total_distance + to_dest <= max_trip_dist:
      print("Found route " + str(route_id))
      cand = ({
        "route_id": route_id,
        "total_distance": total_distance + to_dest,
        "total_stop_time": total_stop_time,
        "num_stops": stops,
        "legs": legs + [{
          "type": "Finish",
          "from": {"lat": cur_lat, "lon": cur_lon},
          "to": {"type": "destination", "name": destination,
                 "lat": destination_lat, "lon": destination_lon},
          "distance_km": to_dest,
          "soc_start": cur_soc,
          "soc_end": soc_end,
        }]
      })

      kept = try_add_pareto(routes, cand)
      if kept:
        route_id += 1
      #Don't return as we explore all options as longer routes may exist

    if stops >= max_stops: # Stop exploring this branch as maximum allowed charging stops has been reached
      return

    if cur_soc > soc_buffer[1]: # Prevent charging above upper limit of SoC buffer
      max_leg_distance = (cur_soc - soc_buffer[0]) * vehicle_range
      min_leg_distance = (cur_soc - soc_buffer[1]) * vehicle_range
    else:
      max_leg_distance = (cur_soc - soc_buffer[0]) * vehicle_range
      min_leg_distance = 0
      if max_leg_distance <= 0: #Stop exploring as vehicle is unable to reach any chargers due to insufficient SoC
        return

    # Fetch a larger pool so we don't miss chargers closer to destination
    raw_candidates = chargers_near(
        cur_lat, cur_lon,
        max_leg_distance, min_leg_distance,
        limit=per_leg_candidate_limit,  # try 3000-8000 depending on speed
    )

    #Re-rank by "how close this candidate is to the destination"
    cur_to_dest = calc_distance_lonlat(cur_lon, cur_lat, destination_lon,
                                       destination_lat)

    scored = []
    for rc in raw_candidates:
      ai = rc.get("AddressInfo") or {}
      rc_lon, rc_lat = ai.get("Longitude"), ai.get("Latitude")
      if rc_lon is None or rc_lat is None:
        continue
      rc_lon, rc_lat = float(rc_lon), float(rc_lat)

      dist_to_rc = calc_distance_lonlat(cur_lon, cur_lat, rc_lon, rc_lat)
      rc_to_dest = calc_distance_lonlat(rc_lon, rc_lat, destination_lon, destination_lat)

      #Check if candidate chargers moves closer to destination
      #if it prunes too hard, set to 0; if still wandering, set to 20
      if rc_to_dest > cur_to_dest - 5.0:
        continue

      lower_bound_total = total_distance + dist_to_rc + rc_to_dest
      scored.append((rc_to_dest, lower_bound_total, rc))

      # Sort: prefer candidates nearer the destination; tie-break with shorter lower bound total
    scored.sort(key=lambda t: (t[0], t[1]))

    branch = branch_factor #How much to branch out
    candidates = [rc for _, _, rc in scored[:branch]] #Select only k number of candidates from list to search among
    # print(
    #     "cur_soc", cur_soc,
    #     "max_leg_distance", round(max_leg_distance, 2),
    #     "min_leg_distance", round(min_leg_distance, 2)
    # )
    # print("candidates_found", len(candidates))

    for charger in candidates:
      charger_id = charger["ID"]
      if charger_id in visited: #Prevents loops and re-visiting same charger
        continue

      ai = charger.get("AddressInfo") or {}
      charger_lon, charger_lat = float(ai.get("Longitude")), float(ai.get("Latitude"))

      leg = calc_distance_lonlat(cur_lon, cur_lat, charger_lon, charger_lat)
      new_total = total_distance + leg

      if new_total >= max_trip_dist: #Check if travelling to charger will exceed distance limit
        continue

      # Lower-bound prune: even if we go straight to destination next, we'd exceed max_trip_dist
      remaining_to_dest = calc_distance_lonlat(charger_lon, charger_lat,
                                               destination_lon, destination_lat)

      if new_total + remaining_to_dest > max_trip_dist:
        continue


      arrival_soc = cur_soc - (leg/vehicle_range)
      if arrival_soc < soc_buffer[0]: #Check if SoC at arrival will fall below lower SoC buffer limit
        continue

      charger_max_usable_kw = float(charger.get("max_usable_kw",0.0))

      stop_duration = estimate_charge_time(
          soc_start=arrival_soc,
          soc_target=recharged_soc,
          battery_capacity_kwh=battery_capacity_kwh,
          charger_max_usable_kw=charger_max_usable_kw,
      )
      new_stop_time = total_stop_time + stop_duration

      dfs(
          cur_lat=charger_lat,
          cur_lon=charger_lon,
          cur_soc=recharged_soc,
          total_distance=new_total,
          total_stop_time=new_stop_time,
          legs=legs + [{
            "type": "Drive",
            "from": {"lat": cur_lat, "lon": cur_lon},
            "to": {
              "type": "charger",
              "id": charger_id,
              "title": ai.get("Title"),
              "town": ai.get("Town"),
              "postcode": ai.get("Postcode"),
              "lat": charger_lat,
              "lon": charger_lon,
              "additional info": {
                "connections": charger.get("compatible_connections"),
                "max_kw": float(charger.get("max_usable_kw", 0.0)),
                "food": charger.get("has_food_1km") or charger.get("has_cafe_1km"),
                "toilet": charger.get("has_toilets_1km"),
                "shops": charger.get("has_shops_1km"),
                },
              },
            "distance_km": leg,
            "soc_start": cur_soc,
            "soc_end": arrival_soc,
            "stop_duration": stop_duration,
            "total_stop_duration": new_stop_time,
          }],
      visited = visited | {charger_id},
      stops = stops + 1,
      )

  dfs(origin_lat,origin_lon,start_soc,0.0,0.0,[],set(),0)
  print("[debug] expanded:", expanded, "pruned:", pruned, "pareto:",
        len(routes))
  return {
    "Success": True,
    "origin": origin,
    "destination": destination,
    "origin_coords": {"lat": origin_lat, "lon": origin_lon},
    "destination_coords": {"lat": destination_lat, "lon": destination_lon},
    "direct_distance_km": direct_dist,
    "max_total_distance_km": max_trip_dist,
    "vehicle information": {
      "starting soc": start_soc,
      "connection types": connection_types,
      "battery_capacity_kwh": battery_capacity_kwh,
      "vehicle_range": vehicle_range,
    },
    "constraints": {
      "desired_SoC": desired_soc,
      "SoC_buffer": soc_buffer,
      "trip_leniency": trip_leniency,
      "minChargingSpeed": min_charging_speed,
      "exclude_private": exclude_private,
      "max_stops": max_stops,
      "amenities": include_amenities,
    },
    "routes_found": len(routes),
    "routes": routes[0] if routes else None,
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
