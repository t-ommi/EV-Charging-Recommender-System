from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Optional

from pymongo import MongoClient, UpdateOne
from pymongo.collection import Collection

from try3.mongo_client import ensure_geojson, ensure_2dsphere_index  # re-use your helpers :contentReference[oaicite:2]{index=2}


@dataclass(frozen=True)
class AmenityRule:
    name: str
    query: Dict[str, Any]          # query on OSM POIs
    has_field: str                 # field to write to charger doc
    nearest_field: str             # optional distance field


DEFAULT_RULES: List[AmenityRule] = [
    AmenityRule(
        name="cafe",
        query={"properties.amenity": "cafe"},
        has_field="has_cafe_1km",
        nearest_field="nearest_cafe_m",
    ),
    AmenityRule(
        name="toilets",
        query={"properties.amenity": "toilets"},
        has_field="has_toilets_1km",
        nearest_field="nearest_toilets_m",
    ),
    AmenityRule(
        name="food",
        query={"properties.amenity": {"$in": ["restaurant", "fast_food"]}},
        has_field="has_food_1km",
        nearest_field="nearest_food_m",
    ),
    AmenityRule(
        name="shops",
        query={"properties.shop": {"$in": ["supermarket", "convenience"]}},
        has_field="has_shops_1km",
        nearest_field="nearest_shop_m",
    ),
]


def ensure_osm_indexes(osm_places: Collection) -> None:
    """Ensure indexes needed for fast geo + tag lookups on OSM POIs."""
    # Geo index for $near
    existing = [list(idx["key"].items()) for idx in osm_places.list_indexes()]
    if [("geometry", "2dsphere")] not in existing:
        osm_places.create_index([("geometry", "2dsphere")])

    # Optional tag indexes (helpful, but not strictly required)
    if [("properties.amenity", 1)] not in existing:
        osm_places.create_index([("properties.amenity", 1)])


def enrich_chargers_with_amenities(
    mongo_uri: str = "mongodb://localhost:27017",
    chargers_db: str = "ocm_mirror",
    chargers_collection: str = "poi",
    osm_db: str = "osm_uk",
    osm_collection: str = "osm_places",
    radius_m: int = 1000,
    rules: Optional[List[AmenityRule]] = None,
    batch_size: int = 1000,
) -> Dict[str, Any]:
    """
    For each charger, set binary fields like has_cafe_1km based on whether an OSM POI
    is within radius_m. Works even if chargers and OSM are in different databases.
    """
    if rules is None:
        rules = DEFAULT_RULES

    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")

    chargers = client[chargers_db][chargers_collection]
    osm_places = client[osm_db][osm_collection]

    # Ensure chargers have AddressInfo.Location (GeoJSON) + 2dsphere index. :contentReference[oaicite:3]{index=3}
    modified = ensure_geojson(chargers)
    ensure_2dsphere_index(chargers, field="AddressInfo.Location")

    # Ensure OSM has geo index
    ensure_osm_indexes(osm_places)

    # Only pull what we need from chargers
    proj = {"_id": 1, "AddressInfo.Location": 1}

    cursor = chargers.find(
        {
            "AddressInfo.Location": {"$exists": True},
            "AddressInfo.CountryID": 1,  # <-- filter by country code
        },
        proj,
        batch_size=batch_size,
    )

    ops: List[UpdateOne] = []
    processed = 0

    for ch in cursor:
        loc = (ch.get("AddressInfo") or {}).get("Location")
        if not loc or loc.get("type") != "Point":
            continue

        update_set: Dict[str, Any] = {}

        # For each rule: find nearest matching POI within radius
        for rule in rules:
            hit = osm_places.find_one(
                {
                    **rule.query,
                    "geometry": {
                        "$near": {
                            "$geometry": loc,
                            "$maxDistance": int(radius_m),
                        }
                    },
                },
                {"_id": 1},  # we only need existence
            )

            has = hit is not None
            update_set[rule.has_field] = has
            # Optional: keep nearest distance later if you want (requires aggregation); set None for now
            update_set[rule.nearest_field] = None

        ops.append(UpdateOne({"_id": ch["_id"]}, {"$set": update_set}))
        processed += 1

        if processed % 500 == 0:
            print(f"[amenity_enricher] Processed {processed} chargers...")

        # Bulk write periodically
        if len(ops) >= batch_size:
            chargers.bulk_write(ops, ordered=False)
            ops.clear()

    if ops:
        chargers.bulk_write(ops, ordered=False)

    return {
        "ok": True,
        "chargers_processed": processed,
        "chargers_geojson_added": modified,
        "radius_m": radius_m,
        "rules": [r.name for r in rules],
    }


if __name__ == "__main__":
    result = enrich_chargers_with_amenities()
    print(result)
