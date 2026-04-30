from typing import List, Dict, Any

def filter_chargers(
    candidate_chargers,
    min_speed,
    connection_types,
    exclude_private,
    include_food_cafe,
    include_toilet,
    include_shops_supermarkets,
) -> List[Dict[str,Any]]:
  """
  Filter OCM POIs by:
    - Minimum charging speed (kW)
    - Compatible charger connections
    - Excluding private/restricted chargers
    - Nearby amenities such as food, toilets, shops within a km.

  Parameters
  ----------
  candidate_chargers : List[Dict[str,Any]]
    A list of chargers
  min_speed : int
    Minimum charging speed (kW)
  connection_types : List[int] | None
    List of connection types to filter by (OCM ID)
  exclude_private : bool
    Exclude private/restricted chargers
  include_food_cafe : bool
  include_toilet : bool
  include_shops_supermarkets : bool

  Returns
  -------
  List[Dict[str,Any]]
    A filtered list of chargers
  """

  def max_usable_kw(conns: List[Dict[str,Any]]) -> float:
    """
    Finds the maximum charging speed (kW) out of the list of connections

    Parameters
    ----------
    conns : List[Dict[str,Any]]
      A list of connections

    Returns
    -------
    float
      The highest charging speed (kW)
    """

    best = 0.0
    for c in conns:
      kw = c.get("PowerKW")
      if kw is None:
        continue
      try:
        kw_f = float(kw)
      except (ValueError, TypeError):
        continue
      if kw_f > best:
        best = kw_f
    return best

  # Common "private / restricted" UsageTypeIDs in OCM data
  PRIVATE_USAGE_TYPE_IDS = {3, 6, 7}

  if connection_types is not None:
    ct_set = set(connection_types)
  else:
    ct_set = None

  out: List[Dict[str,Any]] = []
  for charger in candidate_chargers:
    if exclude_private and charger.get("UsageTypeID") in PRIVATE_USAGE_TYPE_IDS: #Check if charger is private
      continue

    #Amenities filter (only if requested)
    if include_food_cafe and not (
        charger.get("has_food_1km") or charger.get("has_cafe_1km")):
      continue
    if include_toilet and not charger.get("has_toilets_1km"):
      continue
    if include_shops_supermarkets and not charger.get("has_shops_1km"):
      continue

    connections = charger.get("Connections") or []
    if ct_set is not None:
      compatible_conns = [c for c in connections if c.get("ConnectionTypeID") in ct_set] #Check that there is a compatible connection at POI
      if not compatible_conns: #If none, skip
        continue
    else:
      compatible_conns = connections

    usable_kw = max_usable_kw(compatible_conns)
    if usable_kw < float(min_speed): #Check that the maximum kw from compatible connections meets minimum speed requirements
      continue

    charger["max_usable_kw"] = usable_kw
    charger["compatible_connections"] = compatible_conns

    out.append(charger)

  return out