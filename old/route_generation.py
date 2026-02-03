from datetime import datetime
import json
from typing import Dict, Any, List, Tuple
from pymongo import MongoClient
from try3.charger_filter import filter_chargers
from try3.geo_utilities import geocode_uk_address, calc_distance_lonlat
from try3.mongo_client import ensure_geojson, ensure_2dsphere_index


def route_finder(
    origin: str,
    destination: str,
    range_left: float,
    vehicle_range: float,
    battery_capacity_kwh: float,
    # compatible_plugs: List[str], #TODO: create enum to store list of compatible chargers and use said list
    desired_soc: float, #The route must finish, with SoC above this number
    trip_leniency: float, #e.g. 1.2 -> 20% total detour
    soc_buffer: Tuple[float,float], #Routes can't go below specified SoC
    min_charging_speed: int,
    max_price,
    include_amenities: Tuple[bool,bool,bool], #[food,toilet,shop]
    exclude_private: bool =True,
    max_stops: int = 2,
    per_leg_candidate_limit: int =400, #Number of chargers to return for each leg
    mongo_uri: str = "mongodb://localhost:27017",
) -> Dict[str, Any]:
    """
        Find all possible routes from origin to destination with constraints provided.

        Parameters
        ----------
        origin : str
            Origin of the route.
        destination : str
            Destination of the route.
        range_left : float
            Lower bound of the route range.
        vehicle_range : float
            Vehicle range.
        battery_capacity_kwh : float
            Battery capacity of vehicle (kwh).
        desired_soc : float
            SoC that the vehicle must be at when reaching destination.
        trip_leniency : float
            The amount of detour that a candidate route can extend past the direct range. E.g. 1.2 -> 20% additional route length.
        soc_buffer : Tuple[float,float]
            The lower and upper limit of SoC that vehicle should not operate below the lower limit or charge above the upper limit.
        min_charging_speed : int
            Minimum charging speed of charger.
        max_price : float
            Max price of charger.
        include_amenities : Tuple[bool,bool,bool]
            Whether to include amenities in the route where [food, toilet, shop]
        exclude_private : bool
            Whether to exclude private chargers that are publicly inaccessible.
        max_stops : int
            Max number of stops to consider.
        per_leg_candidate_limit : int
            The maximum number of chargers to consider for each leg.
        mongo_uri : str
            MongoDB URI.

        Returns
        ----------
        Dict[str, Any]
            Dictionary of all possible routes from origin to destination.
    """

    #convert origin & destination into lon/lat
    origin_coords = geocode_uk_address(origin)
    destination_coords = geocode_uk_address(destination)
    if origin_coords is None or destination_coords is None:
        return {"Success": False, "reason": "Geocoding failed.", "origin": origin_coords, "destination": destination_coords}

    #retrieve the latitude and longitude
    origin_lat, origin_lon = origin_coords
    destination_lat, destination_lon = destination_coords

    direct_dist = calc_distance_lonlat(origin_lon,origin_lat,destination_lon,destination_lat)
    max_trip_dist = direct_dist * trip_leniency

    start_SoC = max(0.0, min(1.0, range_left/vehicle_range))

    client = MongoClient(mongo_uri,serverSelectionTimeoutMS = 5000)
    client.admin.command("ping")
    poi_col = client["ocm_mirror"]["poi"]

    #Ensure Geo and Index, requirements for $near and $geoWithin to work
    ensure_geojson(poi_col)
    ensure_2dsphere_index(poi_col)

    def estimate_charge_time_hours(
            soc_start: float,
            soc_target: float,
            battery_capacity_kwh: float,
            station_max_kw: float,
            vehicle_max_kw: float | None = None,
    ) -> float:
        #Check for extraordinary cases
        if soc_target <= soc_start:
            return 0.0
        if battery_capacity_kwh <= 0:
            return float("inf")

        eff_kw = float(station_max_kw or 0.0)
        if vehicle_max_kw is not None: #TODO: remove if we don't have a vehicle max kw
            eff_kw = min(eff_kw, float(vehicle_max_kw))

        #return infinite if charging is impossible
        if eff_kw <= 0:
            return float("inf")

        energy_added = (soc_target - soc_start) * battery_capacity_kwh  # kWh
        return energy_added / eff_kw

    def chargers_near(lat: float, lon: float, radius_km: float) -> List[Dict[str, Any]]:
        """
        Query chargers that are reachable from (lat, lon) within radius_km.

        Parameters
        ----------
        lat : float
            Latitude.
        lon : float
            Longitude.
        radius_km : float
            Radius of search area in km.

        Returns
        ----------
        List[Dict[str, Any]]
            List of chargers.
        """
        #Query Creation
        query = {
            "AddressInfo.CountryID": 1,  # UK country code
            "AddressInfo.Location": {
                "$near": {
                    "$geometry": {"type": "Point", "coordinates": [lon, lat]},
                    "$maxDistance": int(radius_km * 1000),
                }
            },
        }

        #Fields to output
        projection = {
            "_id": 0,
            "ID": 1,
            "UsageTypeID": 1,
            "UsageCost": 1,
            "AddressInfo.Title": 1,
            "AddressInfo.Town": 1,
            "AddressInfo.Postcode": 1,
            "AddressInfo.Latitude": 1,
            "AddressInfo.Longitude": 1,
            "Connections.PowerKW": 1,
            "Connections.Quantity": 1,
            "Connections.ConnectionTypeID": 1,
            "has_cafe_1km": 1,
            "has_food_1km": 1,
            "has_toilets_1km": 1,
            "has_shops_1km": 1,
        }

        candidate_chargers = list(poi_col.find(query, projection).limit(per_leg_candidate_limit))
        return filter_chargers(candidate_chargers,
                               speed=min_charging_speed,
                               price=max_price,
                               exclude_private=exclude_private,
                               include_food_cafe=include_amenities[0],
                               include_toilet=include_amenities[1],
                               include_shops_supermarkets=include_amenities[2],
                               )

    routes: List[Dict[str, Any]] = []
    route_id = 0

    def dfs(
            cur_lat: float,
            cur_lon: float,
            cur_soc: float,
            total_km: float,
            cur_total_stop_time: float,
            legs: List[Dict[str, Any]],
            visited: set,
            stops: int,
    ):
        """
        Search via depth-first search to find all possible routes from origin to destination and prune branch when exceeding trip_leniency or max_stops reached.

        Parameters
        -----------
        cur_lat : float
            Latitude.
        cur_lon : float
            Longitude.
        cur_soc : float
            Current Soc
        total_km : float
            Current distance travelled in km.
        cur_total_stop_time : float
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
        nonlocal route_id
        recharged_soc = 1

        #Check if we reach destination
        to_dest = calc_distance_lonlat(cur_lon,cur_lat,destination_lon,destination_lat)
        soc_end = cur_soc - (to_dest / vehicle_range)

        if soc_end >= desired_soc and total_km + to_dest <= max_trip_dist:
            routes.append({
                "route_id": route_id,
                "total_distance_km": total_km + to_dest,
                "stops": stops,
                "legs": legs + [{
                    "type": "drive",
                    "from": {"lat": cur_lat, "lon": cur_lon},
                    "to": {"type": "destination", "name": destination, "lat": destination_lat, "lon": destination_lon},
                    "distance_km": to_dest,
                    "soc_start": cur_soc,
                    "soc_end": soc_end,
                    "total_stop_duration": cur_total_stop_time,
                }]
            })
            route_id += 1
            #Don't return as we explore all options as longer routes may exist

        if stops >= max_stops:
            return

        # Prevent unnecessary charging, e.g. charging at 99%
        if cur_soc > soc_buffer[1]:
            leg_distance = soc_buffer[1] * vehicle_range
        # Maximum distance we can travel without SoC going lower than buffer
        else:
            leg_distance = (cur_soc - soc_buffer[0]) * vehicle_range
            if leg_distance <= 0:
                return

        #expand to chargers
        candidates = chargers_near(cur_lat, cur_lon, leg_distance)

        for station in candidates:
            station_id = station["ID"]
            #Prevents loops and re-visiting same chargers
            if station_id in visited:
                continue

            ai = station.get("AddressInfo") or {}
            station_lon, station_lat = float(ai.get("Longitude")), float(ai.get("Latitude"))

            leg = calc_distance_lonlat(cur_lon,cur_lat,station_lon,station_lat)
            new_total = total_km + leg
            #Check if this will exceed maximum distance when travelling to this station
            if new_total > max_trip_dist:
                continue

            new_soc = cur_soc - (leg / vehicle_range)
            #Check if SoC violates the buffer set
            if new_soc < soc_buffer[0]:
                continue

            station_max_kw = float(station.get("_max_kw", 0.0))

            stop_duration = estimate_charge_time_hours(
                soc_start=new_soc,
                soc_target=recharged_soc,
                battery_capacity_kwh=battery_capacity_kwh,
                station_max_kw=station_max_kw, #TODO: create method to get the max kw of compatible charger found
                vehicle_max_kw= 0 #vehicle_max_charge_kw, #TODO: create method to achieve max kw of vehicle which depends on AC or DC charging
            )
            new_total_stop_time = cur_total_stop_time + stop_duration

            dfs(
                cur_lat=station_lat,
                cur_lon=station_lon,
                cur_soc = 1.0,
                total_km = new_total,
                cur_total_stop_time=new_total_stop_time,
                legs = legs + [{
                    "type": "drive",
                    "from": {"lat": cur_lat, "lon": cur_lon},
                    "to": {
                        "type": "charger",
                        "id": station_id,
                        "title": ai.get("Title"),
                        "town": ai.get("Town"),
                        "postcode": ai.get("Postcode"),
                        "lat": station_lat,
                        "lon": station_lon,
                        "max_kw": float(station.get("_max_kw", 0.0)),
                        "usage_cost": station.get("_usage_cost_text", ""),
                    },
                    "distance_km": leg,
                    "soc_start": cur_soc,
                    "soc_end": new_soc,
                    "stop_duration": stop_duration,
                    "total_stop_duration": new_total_stop_time ,
                }],
                visited=visited | {station_id},
                stops=stops+1,
            )

    dfs(origin_lat,origin_lon,start_SoC,0.0,0,[],set(),0)

    #For now, sort routes by distance
    routes.sort(key=lambda r: r["total_distance_km"])

    return {
        "ok": True,
        "origin": origin,
        "destination": destination,
        "origin_coords": {"lat": origin_lat, "lon": origin_lon},
        "destination_coords": {"lat": destination_lat, "lon": destination_lon},
        "direct_distance_km": direct_dist,
        "max_total_distance_km": max_trip_dist,
        "Starting SoC": start_SoC,
        "constraints": {
            "desired_SoC": desired_soc,
            "SoC_buffer": soc_buffer,
            "trip_leniency": trip_leniency,
            "minChargingSpeed": min_charging_speed,
            "maxPrice": max_price,
            "exclude_private": exclude_private,
            "max_stops": max_stops,
        },
        "routes_found": len(routes),
        "routes": routes[0],
    }


if __name__ == '__main__':
    result = route_finder(origin="16 Shaftesbury Ave, Southampton",
                          destination="Downing Street, London",
                          range_left=50,
                          vehicle_range=60,
                          desired_soc=0.2,
                          soc_buffer=(0.1, 0.8),
                          trip_leniency=1.2,
                          min_charging_speed=10,
                          max_price=None,
                          include_amenities=(False, True,False), )

    # Timestamped filename to avoid overwrites
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = f"routes_{ts}.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Routes written to {out_file}")
    print(f"Routes found: {result['routes_found']}")