import pytest
from try4.geo_utilities import geocode_uk_address, calc_distance_lonlat


def test_geocode_uk_address_valid():
    """Test that a valid address is geocoded correctly"""
    lat, lon = geocode_uk_address(address="Downing Street, London")
    assert lat == pytest.approx(51.5032, abs=1e-3)
    assert lon == pytest.approx(-0.1271, abs=1e-3)

@pytest.mark.integration
def test_geocode_uk_address_none():
    """Test that an invalid address returns None"""
    assert geocode_uk_address("asdf") is None

@pytest.mark.integration
def test_calc_distance_lonlat_valid():
    """Test that distance between two valid points is calculated correctly"""
    # London → Paris ≈ 343 km
    a = (-0.1278, 51.5074) #London
    b = (2.3522, 48.8566) #Paris

    d = calc_distance_lonlat(a[0], a[1], b[0], b[1])
    assert d == pytest.approx(343, abs=5)

def test_calc_distance_lonlat_zeroes():
    """Test that distances are 0 when both points are 0 for (lon, lat)"""
    p1 = (0,0)
    p2 = (0,0)

    d = calc_distance_lonlat(p1[0], p1[1], p2[0], p2[1])
    assert d == 0

def test_calc_distance_lonlat_identical():
    """Test that distances are 0 when both points are identical"""
    p1 = (-0.1278, 51.5074)
    p2 = (-0.1278, 51.5074)

    d = calc_distance_lonlat(p1[0], p1[1], p2[0], p2[1])
    assert d == 0

def test_calc_distance_lonlat_symmetry():
    a = (-0.1278, 51.5074)
    b = (2.3522, 48.8566)
    d1 = calc_distance_lonlat(a[0], a[1], b[0], b[1])
    d2 = calc_distance_lonlat(b[0], b[1], a[0], a[1])
    assert d1 == pytest.approx(d2)