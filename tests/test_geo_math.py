from __future__ import annotations

import math
import unittest

from geo_math import (
    MOON_RADIUS_M,
    angular_sep_deg,
    geodetic_to_enu,
    is_disk_intersection,
    lerp_angle_deg,
    moon_angular_radius_deg,
    object_angular_diameter_deg,
    score_transit,
)
from models import GeoPoint


class TestGeoMath(unittest.TestCase):
    def test_enu_directions_and_distances(self) -> None:
        obs = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=100.0)

        # Észak felé elmozdulás (nagyobb lat)
        north_pt = GeoPoint(lat_deg=47.3700, lon_deg=19.0900, alt_m=100.0)
        enu_n = geodetic_to_enu(obs, north_pt)
        self.assertGreater(enu_n.north_m, 1000.0)
        self.assertAlmostEqual(enu_n.east_m, 0.0, delta=1.0)
        self.assertAlmostEqual(enu_n.az_deg, 0.0, delta=0.05)

        # Kelet felé elmozdulás (nagyobb lon)
        east_pt = GeoPoint(lat_deg=47.3600, lon_deg=19.1050, alt_m=100.0)
        enu_e = geodetic_to_enu(obs, east_pt)
        self.assertGreater(enu_e.east_m, 1000.0)
        self.assertAlmostEqual(enu_e.north_m, 0.0, delta=1.0)
        self.assertAlmostEqual(enu_e.az_deg, 90.0, delta=0.05)

        # Függőleges emelkedés azonos lat/lon mellett
        up_pt = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=1100.0)
        enu_u = geodetic_to_enu(obs, up_pt)
        self.assertAlmostEqual(enu_u.up_m, 1000.0, delta=0.5)
        self.assertAlmostEqual(enu_u.range_m, 1000.0, delta=0.5)
        self.assertAlmostEqual(enu_u.el_deg, 90.0, delta=1e-6)

    def test_angular_separation_identities(self) -> None:
        self.assertAlmostEqual(angular_sep_deg(120.0, 25.0, 120.0, 25.0), 0.0, places=9)
        self.assertAlmostEqual(angular_sep_deg(0.0, 0.0, 180.0, 0.0), 180.0, places=6)
        self.assertAlmostEqual(angular_sep_deg(0.0, 0.0, 90.0, 0.0), 90.0, places=6)
        self.assertAlmostEqual(angular_sep_deg(45.0, 0.0, 45.0, 30.0), 30.0, places=6)

    def test_lerp_angle_across_360_boundary(self) -> None:
        self.assertAlmostEqual(lerp_angle_deg(359.0, 1.0, 0.5), 0.0, places=6)
        self.assertAlmostEqual(lerp_angle_deg(358.0, 2.0, 0.25), 359.0, places=6)

    def test_moon_and_aircraft_angular_sizes(self) -> None:
        # ~384 400 km távolságban a Hold sugara ~0.259°, átmérője ~0.518°
        moon_rad = moon_angular_radius_deg(384_400_000.0, MOON_RADIUS_M)
        self.assertAlmostEqual(moon_rad, 0.259, delta=0.005)

        # 36 m szárnyfesztávolság 20 km távolságból
        diam_deg = object_angular_diameter_deg(36.0, 20_000.0)
        expected_deg = math.degrees(2.0 * math.atan(18.0 / 20_000.0))
        self.assertAlmostEqual(diam_deg, expected_deg, places=8)

        self.assertTrue(
            is_disk_intersection(
                sep_deg=0.20, moon_radius_deg=0.26, aircraft_ang_diam_deg=0.10
            )
        )
        self.assertFalse(
            is_disk_intersection(
                sep_deg=0.50, moon_radius_deg=0.26, aircraft_ang_diam_deg=0.10
            )
        )

    def test_score_transit_bounds_and_ordering(self) -> None:
        centered_high = score_transit(
            sep_deg=0.0,
            moon_radius_deg=0.26,
            aircraft_ang_diam_deg=0.15,
            moon_el_deg=20.0,
            confidence=1.0,
        )
        edge_low = score_transit(
            sep_deg=0.25,
            moon_radius_deg=0.26,
            aircraft_ang_diam_deg=0.03,
            moon_el_deg=6.0,
            confidence=0.4,
        )
        self.assertGreater(centered_high, edge_low)
        self.assertLessEqual(centered_high, 100.0)
        self.assertGreaterEqual(edge_low, 0.0)


if __name__ == "__main__":
    unittest.main()
