import math
from typing import Optional, Tuple
from geopy.geocoders import Nominatim

def geocode_uk_address(address) -> Optional[Tuple[float, float]]:
    """

    :param address: address to geocode
    :return: the longitude and latitude of the address
    """
    geolocator = Nominatim(user_agent="ev_routing_dev")
    location = geolocator.geocode(address + ", UK")
    if location is None:
        return None
    return location.latitude, location.longitude

def calc_distance_lonlat(lon1, lat1, lon2, lat2) -> float:
    R = 6371.0
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c
