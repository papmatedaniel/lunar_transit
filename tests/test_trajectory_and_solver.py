from __future__ import annotations

import math
import unittest

from geo_math import angular_sep_deg, geodetic_to_enu
from models import AircraftState, GeoPoint, MoonState
from solver import (
    SolverConfig,
    interpolate_moon_state,
    solve_best_spots,
    solve_for_observer,
)
from trajectory import (
    RouteTemplate,
    RouteWaypoint,
    ScheduledFlightSpec,
    advance_geodetic_point,
    extrapolate_live_aircraft,
    generate_scheduled_corridor_trajectories,
)


class TestTrajectoryAndSolver(unittest.TestCase):
    def test_moon_interpolation_wrap_around(self) -> None:
        series = [
            MoonState(
                ts_utc=1000.0,
                az_deg=359.5,
                el_deg=20.0,
                radius_deg=0.26,
                illumination=0.99,
            ),
            MoonState(
                ts_utc=1010.0,
                az_deg=0.5,
                el_deg=20.5,
                radius_deg=0.26,
                illumination=0.99,
            ),
        ]
        mid = interpolate_moon_state(series, 1005.0)
        self.assertIsNotNone(mid)
        assert mid is not None
        self.assertAlmostEqual(mid.az_deg, 0.0, places=5)
        self.assertAlmostEqual(mid.el_deg, 20.25, places=5)

    def test_synthetic_aircraft_transit_hit(self) -> None:
        observer = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=100.0)
        t0 = 1_795_540_000.0
        target_ts = t0 + 20.0

        # A Hold egy fix irányban áll a megfigyelőtől mérve
        moon_enu_dir = geodetic_to_enu(
            observer,
            advance_geodetic_point(
                observer, distance_m=40_000.0, track_deg=135.0, delta_alt_m=12_000.0
            ),
        )
        moon_series = [
            MoonState(
                ts_utc=t0 + dt,
                az_deg=moon_enu_dir.az_deg,
                el_deg=moon_enu_dir.el_deg,
                radius_deg=0.26,
                illumination=0.99,
            )
            for dt in range(0, 45, 5)
        ]

        # Olyan gép-állapot, amely pontosan `target_ts`-kor (t0 + 20s) halad el a Hold látóvonalán
        speed_mps = 200.0
        track_deg = 45.0
        crossing_pos = advance_geodetic_point(
            observer, distance_m=40_000.0, track_deg=135.0, delta_alt_m=12_000.0
        )
        start_pos = advance_geodetic_point(
            crossing_pos,
            distance_m=-speed_mps * 20.0,
            track_deg=track_deg,
            delta_alt_m=0.0,
        )

        ac = AircraftState(
            icao24="4d0123",
            callsign="WZZ101",
            ts_utc=t0,
            pos=start_pos,
            ground_speed_mps=speed_mps,
            track_deg=track_deg,
            vertical_rate_mps=0.0,
            wingspan_m=36.0,
        )
        samples = extrapolate_live_aircraft(ac, horizon_end_utc=t0 + 40.0, step_s=1.0)
        res = solve_for_observer(
            observer=observer,
            moon_series=moon_series,
            trajectories={"4d0123@WZZ101": samples},
            config=SolverConfig(mode="live", min_moon_el_deg=5.0, margin_deg=0.10),
        )

        self.assertEqual(len(res.hits), 1)
        hit = res.hits[0]
        self.assertAlmostEqual(hit.ts_best, target_ts, delta=1.0)
        self.assertLess(hit.min_sep_deg, 0.05)

    def test_scheduled_corridor_and_best_spots(self) -> None:
        observer = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=100.0)
        t_start = 1_795_540_000.0
        dep_ts = t_start + 60.0

        # Útvonal, amely elhalad a megfigyelőtől kb. 25 km-re délkeletre
        p1 = advance_geodetic_point(
            observer, distance_m=25_000.0, track_deg=135.0, delta_alt_m=8_000.0
        )
        p0 = advance_geodetic_point(
            p1, distance_m=15_000.0, track_deg=270.0, delta_alt_m=8_000.0
        )
        p2 = advance_geodetic_point(
            p1, distance_m=15_000.0, track_deg=90.0, delta_alt_m=8_000.0
        )

        d01 = math.hypot(
            geodetic_to_enu(p0, p1).east_m,
            geodetic_to_enu(p0, p1).north_m,
        )
        d12 = math.hypot(
            geodetic_to_enu(p1, p2).east_m,
            geodetic_to_enu(p1, p2).north_m,
        )

        route = RouteTemplate(
            route_id="CORR-TEST",
            name="Test Corridor",
            typical_alt_m=8_000.0,
            typical_speed_mps=150.0,
            typical_wingspan_m=40.0,
            waypoints=(
                RouteWaypoint(p0.lat_deg, p0.lon_deg, p0.alt_m, 0.0),
                RouteWaypoint(p1.lat_deg, p1.lon_deg, p1.alt_m, d01),
                RouteWaypoint(p2.lat_deg, p2.lon_deg, p2.alt_m, d01 + d12),
            ),
        )
        spec = ScheduledFlightSpec(
            flight_code="RYR402",
            route=route,
            sched_dep_utc=dep_ts,
            early_offset_s=0.0,
            late_offset_s=0.0,
            offset_step_s=60.0,
            base_confidence=0.6,
        )
        trajs = generate_scheduled_corridor_trajectories(
            spec=spec,
            window_start_utc=t_start,
            window_end_utc=t_start + 300.0,
            sample_step_s=2.0,
        )
        self.assertTrue(trajs)

        cross_ts = dep_ts + (d01 / 150.0)
        enu_at_cross = geodetic_to_enu(observer, p1)
        moon_series = [
            MoonState(
                ts_utc=cross_ts + dt,
                az_deg=enu_at_cross.az_deg,
                el_deg=enu_at_cross.el_deg,
                radius_deg=0.26,
                illumination=0.98,
            )
            for dt in range(-30, 35, 5)
        ]

        zones = solve_best_spots(
            center=observer,
            radius_km=5.0,
            moon_series=moon_series,
            trajectories=trajs,
            grid_step_m=1500.0,
            config=SolverConfig(mode="planned", min_moon_el_deg=5.0, margin_deg=0.20),
        )
        self.assertGreaterEqual(len(zones), 1)
        top_zone = zones[0]
        self.assertEqual(top_zone.flight_id, "RYR402")
        self.assertLessEqual(
            angular_sep_deg(
                top_zone.az_deg,
                top_zone.el_deg,
                enu_at_cross.az_deg,
                enu_at_cross.el_deg,
            ),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
