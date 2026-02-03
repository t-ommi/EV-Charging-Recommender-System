from pymongo import MongoClient


def get_poi_collection(uri="mongodb://localhost:27017"):
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    return client["ocm_mirror"]["poi"]

def ensure_geojson(poi_col) -> int:
    """
    Ensure each POI has a AddressInfo.Location as GeoJSON Point:
        { type: "Point", coordinates:[lon,lat] }

    returns: number of POIs modified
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
    Returns: the index name.
    """
    for idx in poi_col.list_indexes():
        if list(idx["key"].items()) == [(field, "2dsphere")]:
            return idx["name"]
    return poi_col.create_index([(field, "2dsphere")])