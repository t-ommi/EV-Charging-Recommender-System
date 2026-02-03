def pareto_frontier():
    #beforehand
        #calc the total stop time
        #remove the hard constraint of amenities so that we can do soft constraints and penalise if a amenity is present or not

    #get list of routes
    #get routes attributes
    #find the routes that are better in all axes
    #return those routes

    return None



from typing import Iterable, Optional, Dict, Any

def connection_kw(conn: Dict[str, Any]) -> float:
    """Return kW for an OCM connection; fallback if PowerKW missing."""
    kw = conn.get("PowerKW")
    if isinstance(kw, (int, float)) and kw > 0:
        return float(kw)

    # Fallback estimate: kW ≈ V * A / 1000 (ignores phases; still better than 0)
    v = conn.get("Voltage")
    a = conn.get("Amps")
    if isinstance(v, (int, float)) and isinstance(a, (int, float)) and v > 0 and a > 0:
        return float(v) * float(a) / 1000.0

    return 0.0


def max_compatible_kw(
    poi: Dict[str, Any],
    compatible_connection_type_ids: Iterable[int],
    vehicle_ac_max_kw: Optional[float] = None,
    vehicle_dc_max_kw: Optional[float] = None,
) -> float:
    """
    Returns the maximum effective kW available at this POI that the vehicle can use,
    considering connector compatibility and vehicle AC/DC limits.
    """
    compat = set(compatible_connection_type_ids)
    best = 0.0

    for conn in poi.get("Connections", []) or []:
        ctype = conn.get("ConnectionTypeID")
        if ctype not in compat:
            continue

        kw = connection_kw(conn)
        if kw <= 0:
            continue

        # OCM often provides CurrentTypeID: (commonly) 10=AC single-phase, 20=AC three-phase, 30=DC
        current_type = conn.get("CurrentTypeID")

        effective = kw
        if current_type == 30:  # DC
            if vehicle_dc_max_kw is not None:
                effective = min(effective, float(vehicle_dc_max_kw))
        else:  # treat as AC if not explicitly DC
            if vehicle_ac_max_kw is not None:
                effective = min(effective, float(vehicle_ac_max_kw))

        if effective > best:
            best = effective

    return best
