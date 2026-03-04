import json, csv
from datetime import datetime
from typing import Dict, Any, List, Tuple, NamedTuple
from pymongo import MongoClient

from charger_search import filter_chargers
from geo_utilities import calc_distance_lonlat, geocode_uk_address
from mongo_client import ensure_geojson, ensure_2dsphere_index
from pareto_frontier import try_add_pareto
from osrm import osrm_route, point_x_miles_routes


class Amenities(NamedTuple):  # Define the amenities that route will filter with
    food: bool
    toilet: bool
    shop: bool


def route_finder(origin: str, destination: str, trip_leniency: float, range_left_km: float, vehicle_range_km: float,
        desired_soc: float, max_stops: int, soc_buffer: Tuple[float, float], connection_types: List[int] | None,
        include_amenities: Amenities, min_charging_speed: int, battery_capacity_kwh: float,
        vehicle_charging_speed_kw: float, per_leg_candidate_limit: int = 200, search_radius_km: int = 10,
        branch_factor: int = 40, exclude_private: bool = True,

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
    range_left_km: float
      Remaining range of vehicle in km.
    vehicle_range_km: float
      Vehicle range in km.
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

    # Geocode the addresses and check that geocoding occurs correctly
    origin_coords = geocode_uk_address(origin)
    destination_coords = geocode_uk_address(destination)
    if origin_coords is None or destination_coords is None:
        raise RuntimeError(f"Could not geocode destination: {destination}")
        return {"Success": False, "Reason": "Geocoding failed.", "Origin": origin, "Destination": destination}

    # Retrieve the latitude and longitude of addresses
    origin_lat, origin_lon = origin_coords
    destination_lat, destination_lon = destination_coords

    osrm_fastest_route = osrm_route((origin_lat, origin_lon), (destination_lat, destination_lon))
    # TODO remove this example when needed
    # waitrose_route = {'geometry': {'coordinates': [[-1.391044, 50.928379], [-1.391119, 50.928178], [-1.391204, 50.927962], [-1.391392, 50.927484], [-1.391422, 50.927418], [-1.391461, 50.927366], [-1.39148, 50.927342], [-1.391514, 50.927301], [-1.391411, 50.927246], [-1.391293, 50.927183], [-1.391112, 50.927076], [-1.391073, 50.927055], [-1.391034, 50.927034], [-1.390995, 50.927013], [-1.390849, 50.926952], [-1.390932, 50.926921], [-1.391019, 50.926886], [-1.391062, 50.926866], [-1.391105, 50.926846], [-1.391287, 50.926763], [-1.39146, 50.926672], [-1.391639, 50.926578], [-1.391664, 50.926564], [-1.391688, 50.926551], [-1.391742, 50.926523], [-1.392011, 50.926355], [-1.392077, 50.926312], [-1.392216, 50.926219], [-1.392468, 50.926027], [-1.392674, 50.925854], [-1.392981, 50.925581], [-1.393002, 50.925563], [-1.393021, 50.925545], [-1.393268, 50.925315], [-1.393377, 50.925216], [-1.393438, 50.925161], [-1.393557, 50.925053], [-1.393851, 50.924769], [-1.393879, 50.924742], [-1.393974, 50.92465], [-1.394115, 50.924695], [-1.394146, 50.924705], [-1.394277, 50.924747], [-1.394308, 50.924757], [-1.394472, 50.924809], [-1.39457, 50.92484], [-1.394674, 50.924873], [-1.394809, 50.924916], [-1.394978, 50.924693], [-1.395078, 50.924615], [-1.395179, 50.924536], [-1.395133, 50.924469]], 'type': 'LineString'}, 'legs': [{'steps': [], 'distance': 649.1, 'duration': 118.5, 'summary': '', 'weight': 3391.7}], 'distance': 649.1, 'duration': 118.5, 'weight_name': 'routability', 'weight': 3391.7}
    # osrm_fastest_route = waitrose_route

    osrm_distance_km = osrm_fastest_route['distance'] / 1000
    print(osrm_distance_km)
    max_distance_km = osrm_distance_km * trip_leniency

    start_soc = max(0.0, min(1.0, range_left_km / vehicle_range_km))  # ensure SoC is between 0 and 1

    # Connect to MongoDB, verify the server is reachable, and access the OCM poi collection
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    poi_col = client["ocm_mirror"]["poi"]

    # Ensure Geo and Index, requirements for $near and $geoWithin to work
    ensure_geojson(poi_col)
    ensure_2dsphere_index(poi_col)

    routes: List[Dict[str, Any]] = []
    route_id = 0
    pruned = 0
    expanded = 0

    def dfs(cur_lat: float, cur_lon: float, cur_soc: float, total_distance: float, total_stop_time: float,
            total_cost: float, legs: List[Dict[str, Any]], visited: set[int], stops: int, recharged_soc: float = 1, ):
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
        recharged_soc : float`
            Level of SoC to charge vehicle to

        Returns
        -----------
        List[Dict[str, Any]]
            List of routes.
        """

        def chargers_near(current_lat, current_lon, max_leg_dist_km, radius_km, limit):
            if max_leg_dist_km < 0:
                raise ValueError("Distances must be non-negative.")

            point = point_x_miles_routes((current_lat, current_lon), (destination_lat, destination_lon),
                                         max_leg_dist_km)
            point_lat, point_lon = point

            query = {"AddressInfo.CountryID": 1,  # UK
                "AddressInfo.Location": {
                    "$near": {"$geometry": {"type": "Point", "coordinates": [point_lon, point_lat]},
                        "$maxDistance": int(radius_km * 1000), }}, }

            projection = {"_id": 0,  # 0 -> exclude this field
                "ID": 1,  # 1 -> include this field
                "UsageTypeID": 1, "UsageCost": 1, "AddressInfo.Title": 1, "AddressInfo.Town": 1,
                "AddressInfo.Postcode": 1, "AddressInfo.Latitude": 1, "AddressInfo.Longitude": 1,
                # If Connections has multiple fields -> returns the full array
                "Connections.PowerKW": 1,  # KW of that connection
                "Connections.Quantity": 1,  # Number of that connection
                "Connections.ConnectionTypeID": 1,
                # Connection Type with OCM ID e.g. -> [25 (Type 2), 33 (CCS Combo 2), 2 (CHAdeMO), 3 (BS1363 3-pin)]
                "Connections.CurrentTypeID": 1,
                # OCM Current Type ID of that connection [10 (AC-Single), 20 (AC-Three), 30 (DC)]
                "has_cafe_1km": 1, "has_food_1km": 1, "has_toilets_1km": 1, "has_shops_1km": 1, }

            candidate_chargers = list(poi_col.find(query, projection).limit(limit))

            return filter_chargers(candidate_chargers, min_speed=min_charging_speed, connection_types=connection_types,
                exclude_private=exclude_private, include_food_cafe=include_amenities.food,
                include_toilet=include_amenities.toilet, include_shops_supermarkets=include_amenities.shop, )

        def estimate_charge_time(soc_start, soc_target, battery_capacity_kwh, charger_max_usable_kw,
                vehicle_max_usable_kw, ) -> float:
            # Check for extraordinary cases
            if soc_target <= soc_start:
                return 0.0
            if battery_capacity_kwh <= 0:
                return float("inf")

            charging_kw = float(charger_max_usable_kw or 0.0)
            if charging_kw <= 0:
                return float("inf")

            if vehicle_max_usable_kw < charging_kw:
                charging_kw = vehicle_max_usable_kw

            energy_added = (soc_target - soc_start) * battery_capacity_kwh
            return energy_added / charging_kw

        def estimate_charge_cost(soc_start, soc_target, battery_capacity_kwh, charger_max_usable_kw, ):
            # Check for extraordinary cases
            if soc_target <= soc_start:
                return 0.0
            if battery_capacity_kwh <= 0:
                return float("inf")

            energy_added = (soc_target - soc_start) * battery_capacity_kwh

            # Assume cost is based on speed https://www.rac.co.uk/drive/electric-cars/charging/electric-car-public-charging-costs-rac-charge-watch/
            charging_kw = float(charger_max_usable_kw or 0.0)
            if charging_kw <= 0:
                return float("inf")
            elif charging_kw <= 49:
                cost = 0.708
            elif charging_kw <= 149:
                cost = 0.8135
            else:
                cost = 0.8252

            return cost * energy_added

        nonlocal route_id
        nonlocal pruned, expanded
        expanded += 1

        osrm_remaining_route = osrm_route((cur_lat, cur_lon), (destination_lat, destination_lon))

        # ----- Case: Check if vehicle reaches destination -----#
        dist_to_dest_km = osrm_remaining_route['distance'] / 1000.0
        soc_end = cur_soc - (dist_to_dest_km / vehicle_range_km)  # SoC when reaching destination

        if soc_end >= desired_soc and total_distance + dist_to_dest_km <= max_distance_km:
            cand = ({"route_id": route_id, "total_distance": total_distance + dist_to_dest_km,
                "total_stop_time": total_stop_time, "total_cost": total_cost, "num_stops": stops, "legs": legs + [
                    {"type": "Finish", "from": {"lat": cur_lat, "lon": cur_lon},
                        "to": {"type": "destination", "name": destination, "lat": destination_lat,
                               "lon": destination_lon}, "distance_km": dist_to_dest_km, "soc_start": cur_soc,
                        "soc_end": soc_end, }]})

            kept = try_add_pareto(routes,
                                  cand)  # Compare against the routes already found and check if new route found dominates other routes
            if kept:
                print("Added new route")
                print("Size: " + str(len(routes)))
                route_id += 1

        # ----- Case: If exceeded max number of stops -----#
        if stops >= max_stops:
            pruned += 1
            return

        if cur_soc > soc_buffer[1]:  # Prevent charging above upper limit of SoC buffer
            max_leg_distance_km = (cur_soc - soc_buffer[0]) * vehicle_range_km
            min_leg_distance_km = (cur_soc - soc_buffer[1]) * vehicle_range_km
        else:
            max_leg_distance_km = (cur_soc - soc_buffer[0]) * vehicle_range_km
            min_leg_distance_km = 0
            # ----- Case: Insufficient SoC/Negative Range Left -----#
            if max_leg_distance_km <= 0:
                pruned += 1
                return

        cand_chargers = chargers_near(cur_lat, cur_lon, max_leg_distance_km, search_radius_km,
                                      limit=per_leg_candidate_limit)
        print("Looking at: " + str(len(cand_chargers)))
        print("pruned: " + str(pruned) + " expanded: " + str(expanded) + " still looking at: " + str(expanded - pruned))

        for charger in cand_chargers:
            charger_id = charger["ID"]
            if charger_id in visited:  # Prevents loops and re-visiting same charger
                continue

            ai = charger.get("AddressInfo") or {}
            charger_lon, charger_lat = float(ai.get("Longitude")), float(ai.get("Latitude"))

            cur_to_dest = calc_distance_lonlat(cur_lon, cur_lat, destination_lon, destination_lat)
            chg_to_dest = calc_distance_lonlat(charger_lon, charger_lat, destination_lon, destination_lat)

            # Require forward progress toward destination (percentage-based)
            PROGRESS_RATIO = 0.1  # 2% progress requirement (good starting value)

            if chg_to_dest >= cur_to_dest * (1.0 - PROGRESS_RATIO):
                continue

            leg = calc_distance_lonlat(cur_lon, cur_lat, charger_lon, charger_lat)
            new_total = total_distance + leg

            if new_total >= max_distance_km:  # Check if travelling to charger will exceed distance limit
                continue

            # Lower-bound prune: even if we go straight to destination next, we'd exceed max_trip_dist
            remaining_to_dest = calc_distance_lonlat(charger_lon, charger_lat, destination_lon, destination_lat)

            if new_total + remaining_to_dest > max_distance_km:
                continue

            arrival_soc = cur_soc - (leg / vehicle_range_km)
            if arrival_soc < soc_buffer[0]:  # Check if SoC at arrival will fall below lower SoC buffer limit
                continue

            charger_max_usable_kw = float(
                charger.get("max_usable_kw", 0.0))  # TODO need to find max usable compatible connection

            stop_duration = estimate_charge_time(
                # TODO Need to factor in if they've stopped with facilities nearby and also if one of the ones they wanted
                soc_start=arrival_soc, soc_target=recharged_soc, battery_capacity_kwh=battery_capacity_kwh,
                charger_max_usable_kw=charger_max_usable_kw, vehicle_max_usable_kw=vehicle_charging_speed_kw)
            new_stop_time = total_stop_time + stop_duration

            charge_cost = estimate_charge_cost(soc_start=arrival_soc, soc_target=recharged_soc,
                battery_capacity_kwh=battery_capacity_kwh, charger_max_usable_kw=charger_max_usable_kw, )
            new_charge_cost = total_cost + charge_cost

            dfs(cur_lat=charger_lat, cur_lon=charger_lon, cur_soc=recharged_soc, total_distance=new_total,
                total_stop_time=new_stop_time, total_cost=new_charge_cost, legs=legs + [
                    {"type": "Drive", "from": {"lat": cur_lat, "lon": cur_lon},
                        "to": {"type": "charger", "id": charger_id, "title": ai.get("Title"), "town": ai.get("Town"),
                            "postcode": ai.get("Postcode"), "lat": charger_lat, "lon": charger_lon,
                            "additional info": {"connections": charger.get("compatible_connections"),
                                "max_kw": float(charger.get("max_usable_kw", 0.0)),
                                "food": charger.get("has_food_1km") or charger.get("has_cafe_1km"),
                                "toilet": charger.get("has_toilets_1km"), "shops": charger.get("has_shops_1km"), }, },
                        "distance_km": leg, "soc_start": cur_soc, "soc_end": arrival_soc,
                        "stop_duration": stop_duration, "total_stop_duration": new_stop_time, }],
                visited=visited | {charger_id}, stops=stops + 1, )

    dfs(origin_lat, origin_lon, start_soc, 0.0, 0.0, 0.0, [], set(), 0)

    print("[debug] expanded:", expanded, "pruned:", pruned, "pareto:", len(routes))
    return {"Success": True, "origin": origin, "destination": destination,
        "origin_coords": {"lat": origin_lat, "lon": origin_lon},
        "destination_coords": {"lat": destination_lat, "lon": destination_lon}, "osrm_distance_km": osrm_distance_km,
        "max_total_distance_km": max_distance_km,
        "vehicle information": {"starting soc": start_soc, "connection types": connection_types,
            "battery_capacity_kwh": battery_capacity_kwh, "vehicle_range": vehicle_range_km, },
        "constraints": {"desired_SoC": desired_soc, "SoC_buffer": soc_buffer, "trip_leniency": trip_leniency,
            "minChargingSpeed": min_charging_speed, "exclude_private": exclude_private, "max_stops": max_stops,
            "amenities": include_amenities, }, "routes_found": len(routes), "routes": routes, }


if __name__ == "__main__":
    amenities = Amenities(food=False, toilet=False, shop=False)
    result = route_finder(origin="14 Shaftesbury Ave, Southampton", destination="14 Sinclair Gardens, Bishopbriggs",
        range_left_km=350, vehicle_range_km=350, desired_soc=0.2, soc_buffer=(0.2, 0.8), trip_leniency=1.4, max_stops=3,
        connection_types=[25, 33, 2, 3], include_amenities=amenities, min_charging_speed=0, battery_capacity_kwh=65,
        vehicle_charging_speed_kw=50, per_leg_candidate_limit=200, )
    # Timestamped filename to avoid overwrites
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"routes_{ts}.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Routes written to {out_file}")
    print(f"Routes found: {result['routes_found']}")

    # ---- CSV Export in main ----
    csv_file = "../try7/routes_summary.csv"

    routes = result.get("routes", [])
    routes_for_pref = [
        {
            "route_id": r["route_id"],
            "total_distance": r["total_distance"],
            "total_stop_time": r["total_stop_time"],
            "total_cost": r["total_cost"]
        }
        for r in routes
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["route_id", "total_distance_km", "total_stop_time_h", "total_cost", "num_stops"])

        for r in routes:
            writer.writerow([r.get("route_id"), r.get("total_distance"), r.get("total_stop_time"), r.get("total_cost"),
                r.get("num_stops"), ])

    print(f"[debug] CSV written to {csv_file}")
