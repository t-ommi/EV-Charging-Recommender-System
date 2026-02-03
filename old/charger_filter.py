from typing import List, Dict, Union, Any, Optional
import re

PRIVATE_USAGE_TYPE_IDS = {3, 6, 7}


def convert_speed_to_kw(speed: Union[int, float, None]) -> Optional[float]:
    """
    Convert speed requirement to a minimum kW threshold.
    Accepts:
      - numeric (e.g. 50)
      - labels: slow (~3), fast (~7), rapid (~50), ultra (~150)
    """
    if speed is None:
        return None

    if isinstance(speed, (int, float)):
        return float(speed)


def _max_connection_kw(poi: Dict[str, Any]) -> float:
    """Return max PowerKW across all connections for one charging station, 0.0 if missing."""
    max_kw = 0.0
    for c in poi.get("Connections", []) or []:
        kw = c.get("PowerKW")
        try:
            if kw is not None:
                max_kw = max(max_kw, float(kw))
        except (TypeError, ValueError):
            continue
    return max_kw


def _usage_cost_text(poi: Dict[str, Any]) -> str:
    """Get a usage cost string from common fields. If not found, return "" """
    # OCM often stores this at root as UsageCost (can be None or string)
    val = poi.get("UsageCost")
    if val is None:
        # Check further into nested fields
        val = (poi.get("AddressInfo") or {}).get("UsageCost")
    return "" if val is None else str(val)


def extract_price_per_kwh(text: str) -> Optional[float]:
    """
    Extract a per-kWh price from a UsageCost string.
    Examples:
      "£1.00 connection fee + 0.40/kWh" -> 0.40
      "0.79 per kWh" -> 0.79
      "£0.45/kWh" -> 0.45
      "Free" -> None
    """
    if not text:
        return None

    t = text.lower().replace(",", ".")

    # 1) Look specifically for per-kWh prices
    kwh_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:/kwh|per\s*kwh|per\s*kw\s*h)",
        t,
    )
    if kwh_matches:
        try:
            return min(float(x) for x in kwh_matches)
        except ValueError:
            pass

    # 2) Otherwise extract all numbers and take the lowest
    nums = re.findall(r"(\d+(?:\.\d+)?)", t)
    if not nums:
        return None

    try:
        return min(float(x) for x in nums)
    except ValueError:
        return None



def filter_chargers(
    chargers: List[Dict[str, Any]],
    speed: Union[int, float, None] = None,
    price: Union[int, float, None] = None,
    exclude_private: bool = True,
    include_toilet:bool = None,
    include_food_cafe:bool = None,
    include_shops_supermarkets:bool = None,
) -> List[Dict[str, Any]]:
    """
    Filter OCM POIs by:
      - minimum charging speed (kW) via Connections.PowerKW
      - max price (free or numeric) via UsageCost parsing
      - optional exclusion of private/restricted chargers by UsageTypeID

    Returns filtered POIs annotated with:
      - _max_kw
      - _usage_cost_text
    """
    min_kw = convert_speed_to_kw(speed)

    try:
        max_price = float(price)
    except (TypeError, ValueError):
        max_price = None

    # Common "private / restricted" UsageTypeIDs in OCM data
    PRIVATE_USAGE_TYPE_IDS = {3, 6, 7}

    out: List[Dict[str, Any]] = []
    for poi in chargers:
        if exclude_private and poi.get("UsageTypeID") in PRIVATE_USAGE_TYPE_IDS:
            continue

        max_kw = _max_connection_kw(poi)
        cost_text = _usage_cost_text(poi)

        poi = dict(poi)
        poi["_max_kw"] = max_kw
        poi["_usage_cost_text"] = cost_text

        # Speed hard constraint
        if min_kw is not None and max_kw < min_kw:
            continue

        # Price hard constraint
        if max_price is not None:
            extracted = extract_price_per_kwh(cost_text)
            if extracted is None:
                continue
            if extracted > max_price:
                continue

        # Amenity hard constraints
        if include_toilet is True and not _bool_field(poi, "has_toilets_1km"):
            continue

        if include_food_cafe is True and not (_bool_field(poi, "has_food_1km") or _bool_field(poi, "has_cafe_1km")):
            continue

        if include_shops_supermarkets is True and not _bool_field(poi, "has_shops_1km"):
            continue

        out.append(poi)

    out.sort(key=lambda p: (-float(p.get("_max_kw", 0.0)), str((p.get("AddressInfo") or {}).get("Title", ""))))
    return out

def _bool_field(poi: Dict[str, Any], key: str) -> bool:
    return bool(poi.get(key, False))
