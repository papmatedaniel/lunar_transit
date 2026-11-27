from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from engine import ScheduleProvider
from storage.db import LunarTransitStorage
from trajectory import RouteTemplate, RouteWaypoint, ScheduledFlightSpec


def _parse_utc_ts(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    raise ValueError(f"Unsupported timestamp value: {value!r}")


def _parse_route_template(raw: dict[str, Any]) -> RouteTemplate:
    raw_wps = raw.get("waypoints")
    if not isinstance(raw_wps, list) or not raw_wps:
        raise ValueError("Route template must include a non-empty 'waypoints' list")

    waypoints = tuple(
        RouteWaypoint(
            lat_deg=float(wp["lat_deg"]),
            lon_deg=float(wp["lon_deg"]),
            alt_m=float(wp["alt_m"]),
            dist_from_start_m=float(wp["dist_from_start_m"]),
        )
        for wp in raw_wps
    )

    return RouteTemplate(
        route_id=str(raw["route_id"]),
        name=str(raw.get("name", raw["route_id"])),
        typical_alt_m=float(raw.get("typical_alt_m", waypoints[0].alt_m)),
        typical_speed_mps=float(raw.get("typical_speed_mps", 180.0)),
        typical_wingspan_m=float(raw.get("typical_wingspan_m", 35.8)),
        waypoints=waypoints,
    )


def load_scheduled_flights_from_json(
    payload: dict[str, Any],
    window_start_utc: float | None = None,
    window_end_utc: float | None = None,
    lookback_s: float = 3600.0,
    lookahead_s: float = 3600.0,
) -> list[ScheduledFlightSpec]:
    """
    JSON struktúrából (`{"routes": [...], "flights": [...]}`) épít `ScheduledFlightSpec` listát.
    Ha `window_start_utc` és `window_end_utc` meg van adva, előszűri a releváns indulásokat.
    """
    routes_by_id: dict[str, RouteTemplate] = {}
    for raw_route in payload.get("routes", []):
        if not isinstance(raw_route, dict):
            continue
        rt = _parse_route_template(raw_route)
        routes_by_id[rt.route_id] = rt

    min_dep = (
        window_start_utc - max(0.0, lookback_s)
        if window_start_utc is not None
        else float("-inf")
    )
    max_dep = (
        window_end_utc + max(0.0, lookahead_s)
        if window_end_utc is not None
        else float("inf")
    )

    specs: list[ScheduledFlightSpec] = []
    for raw_flight in payload.get("flights", []):
        if not isinstance(raw_flight, dict):
            continue

        route_id = str(raw_flight["route_id"])
        if route_id not in routes_by_id:
            if isinstance(raw_flight.get("route"), dict):
                routes_by_id[route_id] = _parse_route_template(raw_flight["route"])
            else:
                raise KeyError(f"Unknown route_id '{route_id}' in schedule payload")

        dep_ts = _parse_utc_ts(raw_flight["sched_dep_utc"])
        if not (min_dep <= dep_ts <= max_dep):
            continue

        specs.append(
            ScheduledFlightSpec(
                flight_code=str(raw_flight["flight_code"]),
                route=routes_by_id[route_id],
                sched_dep_utc=dep_ts,
                wingspan_m=float(raw_flight["wingspan_m"])
                if raw_flight.get("wingspan_m") is not None
                else None,
                speed_mps=float(raw_flight["speed_mps"])
                if raw_flight.get("speed_mps") is not None
                else None,
                early_offset_s=float(raw_flight.get("early_offset_s", -300.0)),
                late_offset_s=float(raw_flight.get("late_offset_s", 900.0)),
                offset_step_s=float(raw_flight.get("offset_step_s", 120.0)),
                base_confidence=float(raw_flight.get("base_confidence", 0.45)),
            )
        )

    specs.sort(key=lambda s: s.sched_dep_utc)
    return specs


def load_schedule_provider_from_json_file(
    json_path: str | Path,
    lookback_s: float = 3600.0,
    lookahead_s: float = 3600.0,
) -> ScheduleProvider:
    """Visszaad egy `ScheduleProvider` függvényt, amely JSON fájlból tölti be a menetrendet és útvonalakat."""
    path = Path(json_path)

    def _provider(start_utc: float, end_utc: float) -> list[ScheduledFlightSpec]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Schedule JSON root must be an object")
        return load_scheduled_flights_from_json(
            payload=raw,
            window_start_utc=start_utc,
            window_end_utc=end_utc,
            lookback_s=lookback_s,
            lookahead_s=lookahead_s,
        )

    return _provider


def load_schedule_provider_from_storage(
    storage: LunarTransitStorage,
    lookback_s: float = 3600.0,
    lookahead_s: float = 3600.0,
) -> ScheduleProvider:
    """Visszaad egy `ScheduleProvider` függvényt, amely az SQLite `LunarTransitStorage`-ból olvas."""

    def _provider(start_utc: float, end_utc: float) -> list[ScheduledFlightSpec]:
        return storage.get_scheduled_flights_in_window(
            window_start_utc=start_utc,
            window_end_utc=end_utc,
            lookback_s=lookback_s,
            lookahead_s=lookahead_s,
        )

    return _provider
