from __future__ import annotations

import io
import json
import unittest

from cli import CliProviders
from cli import main as cli_main
from engine import (
    AlertStateStore,
    TransitAlert,
    WatchConfig,
    check_site,
    plan_transits,
    step_live_watch,
)
from models import AircraftState, GeoPoint, MoonState
from storage.db import LunarTransitStorage, SqliteAlertStateStore
from trajectory import (
    RouteTemplate,
    RouteWaypoint,
    ScheduledFlightSpec,
    advance_geodetic_point,
)


class TestEngineStorageCli(unittest.TestCase):
    def test_live_watch_deduplication_and_update(self) -> None:
        observer = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=100.0)
        t0 = 1_795_540_000.0
        target_pos = advance_geodetic_point(
            observer, distance_m=30_000.0, track_deg=120.0, delta_alt_m=10_000.0
        )

        from geo_math import geodetic_to_enu

        enu = geodetic_to_enu(observer, target_pos)
        moon_series = [
            MoonState(
                ts_utc=t0 + i * 5.0,
                az_deg=enu.az_deg,
                el_deg=enu.el_deg,
                radius_deg=0.26,
                illumination=0.99,
            )
            for i in range(0, 30)
        ]

        start_pos = advance_geodetic_point(
            target_pos, distance_m=-200.0 * 40.0, track_deg=30.0, delta_alt_m=0.0
        )
        aircraft = [
            AircraftState(
                icao24="abc111",
                callsign="BAW850",
                ts_utc=t0,
                pos=start_pos,
                ground_speed_mps=200.0,
                track_deg=30.0,
                vertical_rate_mps=0.0,
                wingspan_m=45.0,
            )
        ]

        emitted: list[TransitAlert] = []
        store = AlertStateStore()
        cfg = WatchConfig(
            poll_interval_s=5.0,
            horizon_s=120.0,
            alert_min_lead_s=5.0,
            alert_max_lead_s=120.0,
            cooldown_s=90.0,
        )

        # Első hívás: kiadja az első riasztást
        first = step_live_watch(
            observer=observer,
            now_utc=t0,
            moon_provider=lambda _o, _s, _e, _st: moon_series,
            aircraft_provider=lambda _o, _r: aircraft,
            store=store,
            on_alert=emitted.append,
            cfg=cfg,
        )
        self.assertEqual(len(first), 1)
        self.assertFalse(first[0].is_update)

        # Második hívás 10s múlva változatlan becsléssel: cooldown miatt nem ismétel
        second = step_live_watch(
            observer=observer,
            now_utc=t0 + 10.0,
            moon_provider=lambda _o, _s, _e, _st: moon_series,
            aircraft_provider=lambda _o, _r: aircraft,
            store=store,
            on_alert=emitted.append,
            cfg=cfg,
        )
        self.assertEqual(len(second), 0)
        self.assertEqual(len(emitted), 1)

    def test_storage_and_cli_plan_check_watch(self) -> None:
        observer = GeoPoint(lat_deg=47.3600, lon_deg=19.0900, alt_m=100.0)
        t0 = 1_795_540_000.0

        with LunarTransitStorage(":memory:") as db:
            moon_states = [
                MoonState(
                    ts_utc=t0 + dt,
                    az_deg=140.0,
                    el_deg=22.0,
                    radius_deg=0.26,
                    illumination=0.99,
                )
                for dt in range(0, 300, 10)
            ]
            db.cache_moon_states(observer, moon_states)
            cached = db.get_cached_moon_states(observer, t0, t0 + 300.0)
            self.assertEqual(len(cached), len(moon_states))

            route = RouteTemplate(
                route_id="R1",
                name="Route 1",
                typical_alt_m=9000.0,
                typical_speed_mps=180.0,
                typical_wingspan_m=36.0,
                waypoints=(
                    RouteWaypoint(47.20, 19.00, 9000.0, 0.0),
                    RouteWaypoint(47.50, 19.30, 9000.0, 40_000.0),
                ),
            )
            spec = ScheduledFlightSpec(
                flight_code="LH1234", route=route, sched_dep_utc=t0 + 20.0
            )
            db.add_scheduled_flight(spec)
            loaded_specs = db.get_scheduled_flights_in_window(t0, t0 + 300.0)
            self.assertEqual(len(loaded_specs), 1)
            self.assertEqual(loaded_specs[0].flight_code, "LH1234")

            alert_store = SqliteAlertStateStore(storage=db, observer=observer)
            sample_alert = TransitAlert(
                alert_key="abc111:1",
                flight_id="abc111",
                callsign="BAW850",
                lead_time_s=35.0,
                ts_best=t0 + 35.0,
                min_sep_deg=0.04,
                slant_range_km=28.5,
                aircraft_ang_diam_deg=0.07,
                moon_radius_deg=0.26,
                az_deg=140.0,
                el_deg=22.0,
                crossing_duration_s=1.8,
                quality_score=82.0,
                is_update=False,
                emitted_at_utc=t0,
            )
            alert_store.record(sample_alert)
            self.assertIsNotNone(alert_store.get_last("abc111"))

            plan_rep = plan_transits(
                center=observer,
                radius_km=5.0,
                window_start_utc=t0,
                window_end_utc=t0 + 300.0,
                moon_provider=lambda _o, s, e, _st: db.get_cached_moon_states(
                    observer, s, e
                ),
                schedule_provider=lambda s, e: db.get_scheduled_flights_in_window(s, e),
                grid_step_m=2000.0,
                min_moon_el_deg=5.0,
            )
            self.assertEqual(plan_rep.visible_moon_states, len(moon_states))

            chk_rep = check_site(
                observer=observer,
                window_start_utc=t0,
                window_end_utc=t0 + 300.0,
                moon_provider=lambda _o, s, e, _st: db.get_cached_moon_states(
                    observer, s, e
                ),
                schedule_provider=lambda s, e: db.get_scheduled_flights_in_window(s, e),
                min_moon_el_deg=5.0,
            )
            self.assertTrue(chk_rep.moon_visible)

        # CLI --json teszt memóriás DB-vel
        providers = CliProviders(
            moon_provider=lambda _o, s, e, _st: [
                MoonState(
                    ts_utc=t0 + dt,
                    az_deg=140.0,
                    el_deg=22.0,
                    radius_deg=0.26,
                    illumination=0.99,
                )
                for dt in range(0, 120, 10)
            ],
            schedule_provider=lambda _s, _e: [],
            aircraft_provider=lambda _o, _r: [],
        )
        buf = io.StringIO()
        import contextlib

        with contextlib.redirect_stdout(buf):
            code = cli_main(
                argv=[
                    "check",
                    "--lat",
                    "47.36",
                    "--lon",
                    "19.09",
                    "--alt",
                    "100",
                    "--start",
                    str(int(t0)),
                    "--end",
                    str(int(t0 + 120)),
                    "--db",
                    ":memory:",
                    "--json",
                ],
                providers=providers,
            )
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["moon_visible"])


if __name__ == "__main__":
    unittest.main()
