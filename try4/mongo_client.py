def ensure_geojson(poi_col) -> int:
  """
  Ensure each POI (charging station) has a AddressInfo.Location as GeoJSON Point:
      { type: "Point", coordinates:[lon,lat] }

  Parameters
  -----------
  poi_col: pymongo.collection.Collection
    MongoDB collection containing POI (Charging Stations) documents.

  Returns
  -----------
  int
    Number of POIs modified
  """
  filter_query = {
    "AddressInfo.Latitude": {"$type": "number"},
    "AddressInfo.Longitude": {"$type": "number"},
    "AddressInfo.Location": {"$exists": False},
  }
  update_pipeline = [{
    "$set": {
      "AddressInfo.Location": {
        "type": "Point",
        "coordinates": ["$AddressInfo.Longitude", "$AddressInfo.Latitude"],
      }
    }
  }]
  return poi_col.update_many(filter_query, update_pipeline).modified_count


def ensure_2dsphere_index(poi_col, field="AddressInfo.Location") -> str:
  """
  Ensure a 2dsphere index exists on the specified field. Allows the operation of $near and $geoWithin
  Parameters
  -----------
  poi_col: pymongo.collection.Collection
    MongoDB collection containing POI (Charging Stations) documents.
  field: str
    Path to the GeoJSON field to be indexed

  Returns
  ------------
  str
    The name of the existing or newly created 2dsphere index.
  """
  for idx in poi_col.list_indexes():
    if list(idx["key"].items()) == [(field, "2dsphere")]:
      return idx["name"]
  return poi_col.create_index([(field, "2dsphere")])