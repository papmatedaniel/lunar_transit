from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from engine import AlertStateStore, TransitAlert
from models import GeoPoint, MoonState
from trajectory import RouteTemplate, RouteWaypoint, ScheduledFlightSpec

SCHEMA_SQL: str = """
CREATE TABLE IF NOT EXISTS moon_cache (
    lat_q REAL NOT NULL,
    lon_q REAL NOT NULL,
    ts_utc INTEGER NOT NULL,
    az_deg REAL NOT NULL,
    el_deg REAL NOT NULL,
    radius_deg REAL NOT NULL,
    illumination REAL NOT NULL,
    PRIMARY KEY (lat_q, lon_q, ts_utc)
);

CREATE TABLE IF NOT EXISTS route_templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    route_id TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    typical_alt_m REAL NOT NULL,
    typical_speed_mps REAL NOT NULL,
    typical_wingspan_m REAL NOT NULL,
    waypoints_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduled_flights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    flight_code TEXT NOT NULL,
    route_template_id INTEGER NOT NULL REFERENCES route_templates(id) ON DELETE CASCADE,
    sched_dep_utc INTEGER NOT NULL,
    wingspan_m REAL,
    speed_mps REAL,
    early_offset_s INTEGER NOT NULL DEFAULT -300,
    late_offset_s INTEGER NOT NULL DEFAULT 900,
    offset_step_s INTEGER NOT NULL DEFAULT 120,
    base_confidence REAL NOT NULL DEFAULT 0.45
);

CREATE TABLE IF NOT EXISTS alert_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    mode TEXT NOT NULL,
    flight_id TEXT NOT NULL,
    callsign TEXT,
    observer_key TEXT NOT NULL,
    alert_key TEXT NOT NULL,
    ts_best REAL NOT NULL,
    min_sep_deg REAL NOT NULL,
    slant_range_km REAL NOT NULL,
    aircraft_ang_diam_deg REAL NOT NULL,
    moon_radius_deg REAL NOT NULL,
    az_deg REAL NOT NULL,
    el_deg REAL NOT NULL,
    crossing_duration_s REAL NOT NULL,
    quality_score REAL NOT NULL,
    is_update INTEGER NOT NULL DEFAULT 0,
    notified_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alert_flight_time
    ON alert_history (flight_id, notified_at DESC);

CREATE INDEX IF NOT EXISTS idx_scheduled_flights_dep
    ON scheduled_flights (sched_dep_utc);
"""


def _quantize_coord(val_deg: float, step_deg: float = 0.05) -> float:
    """Koordinátát kvantál a cache-kulcs egységesítéséhez (0.05° kb. 3.5–5.5 km)."""
    if step_deg <= 0.0:
        return round(val_deg, 6)
    return round(math.floor(val_deg / step_deg + 0.5) * step_deg, 6)


def format_observer_key(observer: GeoPoint, decimals: int = 4) -> str:
    """Kanadai szöveges kulcs egy megfigyelőpozícióhoz."""
    return (
        f"{round(observer.lat_deg, decimals):.{decimals}f},"
        f"{round(observer.lon_deg, decimals):.{decimals}f},"
        f"{round(observer.alt_m, 1):.1f}"
    )


class LunarTransitStorage:
    """SQLite alapú perzisztencia a Hold-cache, útvonal-sablonok, menetrend és riasztások számára."""

    def __init__(
        self,
        db_path: str | Path = "lunar_transit.sqlite3",
        coord_step_deg: float = 0.05,
    ) -> None:
        self.db_path = Path(db_path)
        self.coord_step_deg = coord_step_deg
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> LunarTransitStorage:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    # --- Moon cache ---

    def cache_moon_states(self, observer: GeoPoint, states: list[MoonState]) -> None:
        """Elmenti vagy frissíti a kiszámított Hold-állapotokat a cache-ben."""
        if not states:
            return
        lat_q = _quantize_coord(observer.lat_deg, self.coord_step_deg)
        lon_q = _quantize_coord(observer.lon_deg, self.coord_step_deg)

        rows = [
            (
                lat_q,
                lon_q,
                int(round(st.ts_utc)),
                float(st.az_deg),
                float(st.el_deg),
                float(st.radius_deg),
                float(st.illumination),
            )
            for st in states
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO moon_cache (
                    lat_q, lon_q, ts_utc, az_deg, el_deg, radius_deg, illumination
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lat_q, lon_q, ts_utc) DO UPDATE SET
                    az_deg = excluded.az_deg,
                    el_deg = excluded.el_deg,
                    radius_deg = excluded.radius_deg,
                    illumination = excluded.illumination;
                """,
                rows,
            )

    def get_cached_moon_states(
        self,
        observer: GeoPoint,
        start_ts_utc: float,
        end_ts_utc: float,
    ) -> list[MoonState]:
        """Visszaadja a cache-elt Hold-állapotokat a megadott [start_ts_utc, end_ts_utc] intervallumban."""
        lat_q = _quantize_coord(observer.lat_deg, self.coord_step_deg)
        lon_q = _quantize_coord(observer.lon_deg, self.coord_step_deg)

        cur = self._conn.execute(
            """
            SELECT ts_utc, az_deg, el_deg, radius_deg, illumination
            FROM moon_cache
            WHERE lat_q = ? AND lon_q = ? AND ts_utc BETWEEN ? AND ?
            ORDER BY ts_utc ASC;
            """,
            (lat_q, lon_q, int(math.floor(start_ts_utc)), int(math.ceil(end_ts_utc))),
        )
        return [
            MoonState(
                ts_utc=float(row["ts_utc"]),
                az_deg=float(row["az_deg"]),
                el_deg=float(row["el_deg"]),
                radius_deg=float(row["radius_deg"]),
                illumination=float(row["illumination"]),
            )
            for row in cur.fetchall()
        ]

    # --- Route templates & scheduled flights ---

    def upsert_route_template(self, route: RouteTemplate) -> int:
        """Létrehozza vagy frissíti az útvonal-sablont, és visszaadja a belső SQLite `id`-t."""
        waypoints_payload = [
            {
                "lat_deg": wp.lat_deg,
                "lon_deg": wp.lon_deg,
                "alt_m": wp.alt_m,
                "dist_from_start_m": wp.dist_from_start_m,
            }
            for wp in route.waypoints
        ]
        waypoints_json = json.dumps(waypoints_payload, ensure_ascii=False)

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO route_templates (
                    route_id, name, typical_alt_m, typical_speed_mps, typical_wingspan_m, waypoints_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(route_id) DO UPDATE SET
                    name = excluded.name,
                    typical_alt_m = excluded.typical_alt_m,
                    typical_speed_mps = excluded.typical_speed_mps,
                    typical_wingspan_m = excluded.typical_wingspan_m,
                    waypoints_json = excluded.waypoints_json;
                """,
                (
                    route.route_id,
                    route.name,
                    float(route.typical_alt_m),
                    float(route.typical_speed_mps),
                    float(route.typical_wingspan_m),
                    waypoints_json,
                ),
            )
            row = self._conn.execute(
                "SELECT id FROM route_templates WHERE route_id = ?;",
                (route.route_id,),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to resolve route_id '{route.route_id}'")
        return int(row["id"])

    def get_route_template(self, route_id: str) -> RouteTemplate | None:
        """Betölt egy útvonal-sablont `route_id` alapján."""
        row = self._conn.execute(
            """
            SELECT route_id, name, typical_alt_m, typical_speed_mps, typical_wingspan_m, waypoints_json
            FROM route_templates
            WHERE route_id = ?;
            """,
            (route_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_route_template(row)

    def _row_to_route_template(self, row: sqlite3.Row) -> RouteTemplate:
        raw_wps = json.loads(row["waypoints_json"])
        waypoints = tuple(
            RouteWaypoint(
                lat_deg=float(item["lat_deg"]),
                lon_deg=float(item["lon_deg"]),
                alt_m=float(item["alt_m"]),
                dist_from_start_m=float(item["dist_from_start_m"]),
            )
            for item in raw_wps
        )
        return RouteTemplate(
            route_id=str(row["route_id"]),
            name=str(row["name"]),
            typical_alt_m=float(row["typical_alt_m"]),
            typical_speed_mps=float(row["typical_speed_mps"]),
            typical_wingspan_m=float(row["typical_wingspan_m"]),
            waypoints=waypoints,
        )

    def add_scheduled_flight(self, spec: ScheduledFlightSpec) -> int:
        """Elment egy menetrendi járatot (a hozzá tartozó útvonal-sablont is biztosítva)."""
        route_pk = self.upsert_route_template(spec.route)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO scheduled_flights (
                    flight_code, route_template_id, sched_dep_utc,
                    wingspan_m, speed_mps, early_offset_s, late_offset_s,
                    offset_step_s, base_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    spec.flight_code,
                    route_pk,
                    int(round(spec.sched_dep_utc)),
                    spec.wingspan_m,
                    spec.speed_mps,
                    int(round(spec.early_offset_s)),
                    int(round(spec.late_offset_s)),
                    int(round(spec.offset_step_s)),
                    float(spec.base_confidence),
                ),
            )
        return int(cur.lastrowid or 0)

    def get_scheduled_flights_in_window(
        self,
        window_start_utc: float,
        window_end_utc: float,
        lookback_s: float = 3600.0,
        lookahead_s: float = 3600.0,
    ) -> list[ScheduledFlightSpec]:
        """Visszaadja a vizsgált időablakban érintett menetrendi járatokat útvonalsablonnal együtt."""
        min_dep = int(math.floor(window_start_utc - max(0.0, lookback_s)))
        max_dep = int(math.ceil(window_end_utc + max(0.0, lookahead_s)))

        cur = self._conn.execute(
            """
            SELECT
                sf.flight_code,
                sf.sched_dep_utc,
                sf.wingspan_m,
                sf.speed_mps,
                sf.early_offset_s,
                sf.late_offset_s,
                sf.offset_step_s,
                sf.base_confidence,
                rt.route_id,
                rt.name,
                rt.typical_alt_m,
                rt.typical_speed_mps,
                rt.typical_wingspan_m,
                rt.waypoints_json
            FROM scheduled_flights AS sf
            JOIN route_templates AS rt ON sf.route_template_id = rt.id
            WHERE sf.sched_dep_utc BETWEEN ? AND ?
            ORDER BY sf.sched_dep_utc ASC, sf.id ASC;
            """,
            (min_dep, max_dep),
        )

        specs: list[ScheduledFlightSpec] = []
        for row in cur.fetchall():
            route = self._row_to_route_template(row)
            specs.append(
                ScheduledFlightSpec(
                    flight_code=str(row["flight_code"]),
                    route=route,
                    sched_dep_utc=float(row["sched_dep_utc"]),
                    wingspan_m=float(row["wingspan_m"])
                    if row["wingspan_m"] is not None
                    else None,
                    speed_mps=float(row["speed_mps"])
                    if row["speed_mps"] is not None
                    else None,
                    early_offset_s=float(row["early_offset_s"]),
                    late_offset_s=float(row["late_offset_s"]),
                    offset_step_s=float(row["offset_step_s"]),
                    base_confidence=float(row["base_confidence"]),
                )
            )
        return specs

    # --- Alert history ---

    def record_alert(
        self, alert: TransitAlert, observer: GeoPoint, mode: str = "live"
    ) -> int:
        """Naplózza a kiadott riasztást az `alert_history` táblába."""
        obs_key = format_observer_key(observer)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO alert_history (
                    mode, flight_id, callsign, observer_key, alert_key,
                    ts_best, min_sep_deg, slant_range_km, aircraft_ang_diam_deg,
                    moon_radius_deg, az_deg, el_deg, crossing_duration_s,
                    quality_score, is_update, notified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    mode,
                    alert.flight_id,
                    alert.callsign,
                    obs_key,
                    alert.alert_key,
                    float(alert.ts_best),
                    float(alert.min_sep_deg),
                    float(alert.slant_range_km),
                    float(alert.aircraft_ang_diam_deg),
                    float(alert.moon_radius_deg),
                    float(alert.az_deg),
                    float(alert.el_deg),
                    float(alert.crossing_duration_s),
                    float(alert.quality_score),
                    1 if alert.is_update else 0,
                    float(alert.emitted_at_utc),
                ),
            )
        return int(cur.lastrowid or 0)

    def get_last_alert_for_flight(
        self,
        flight_id: str,
        observer_key: str | None = None,
    ) -> TransitAlert | None:
        """Visszaadja az adott `flight_id`-hoz tartozó legutóbbi riasztást."""
        if observer_key is not None:
            row = self._conn.execute(
                """
                SELECT *
                FROM alert_history
                WHERE flight_id = ? AND observer_key = ?
                ORDER BY notified_at DESC, id DESC
                LIMIT 1;
                """,
                (flight_id, observer_key),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT *
                FROM alert_history
                WHERE flight_id = ?
                ORDER BY notified_at DESC, id DESC
                LIMIT 1;
                """,
                (flight_id,),
            ).fetchone()

        if row is None:
            return None

        notified_at = float(row["notified_at"])
        ts_best = float(row["ts_best"])
        return TransitAlert(
            alert_key=str(row["alert_key"]),
            flight_id=str(row["flight_id"]),
            callsign=str(row["callsign"]) if row["callsign"] is not None else None,
            lead_time_s=round(max(0.0, ts_best - notified_at), 1),
            ts_best=ts_best,
            min_sep_deg=float(row["min_sep_deg"]),
            slant_range_km=float(row["slant_range_km"]),
            aircraft_ang_diam_deg=float(row["aircraft_ang_diam_deg"]),
            moon_radius_deg=float(row["moon_radius_deg"]),
            az_deg=float(row["az_deg"]),
            el_deg=float(row["el_deg"]),
            crossing_duration_s=float(row["crossing_duration_s"]),
            quality_score=float(row["quality_score"]),
            is_update=bool(row["is_update"]),
            emitted_at_utc=notified_at,
        )


class SqliteAlertStateStore(AlertStateStore):
    """`AlertStateStore` kompatibilis adapter, amely SQLite-ban perzisztálja a riasztásokat."""

    def __init__(
        self,
        storage: LunarTransitStorage,
        observer: GeoPoint,
        mode: str = "live",
        scope_by_observer: bool = True,
    ) -> None:
        super().__init__()
        self._storage = storage
        self._observer = observer
        self._observer_key = format_observer_key(observer)
        self._mode = mode
        self._scope_by_observer = scope_by_observer

    def get_last(self, flight_id: str) -> TransitAlert | None:
        cached = super().get_last(flight_id)
        if cached is not None:
            return cached

        obs_filter = self._observer_key if self._scope_by_observer else None
        persisted = self._storage.get_last_alert_for_flight(
            flight_id=flight_id,
            observer_key=obs_filter,
        )
        if persisted is not None:
            super().record(persisted)
        return persisted

    def record(self, alert: TransitAlert) -> None:
        super().record(alert)
        self._storage.record_alert(
            alert=alert,
            observer=self._observer,
            mode=self._mode,
        )
