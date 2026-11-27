from __future__ import annotations

import math
from dataclasses import dataclass

from geo_math import wrap_deg_360
from models import AircraftState, GeoPoint

# Átlagos gömbi Föld-sugár (méterben) a felszíni távolságlépésekhez
EARTH_MEAN_RADIUS_M: float = 6_371_000.0


@dataclass(frozen=True)
class TrajectorySample:
    """Egy időpontban mintavételezett 4D pályapont."""

    ts_utc: float
    pos: GeoPoint
    wingspan_m: float
    source_kind: str  # "live_extrap" | "scheduled_corridor"
    confidence: float


@dataclass(frozen=True)
class RouteWaypoint:
    """Útvonal-folyosó egy pontja."""

    lat_deg: float
    lon_deg: float
    alt_m: float
    dist_from_start_m: float


@dataclass(frozen=True)
class RouteTemplate:
    """Útvonal-sablon (pl. megközelítési vagy indulási folyosó)."""

    route_id: str
    name: str
    typical_alt_m: float
    typical_speed_mps: float
    typical_wingspan_m: float
    waypoints: tuple[RouteWaypoint, ...]


@dataclass(frozen=True)
class ScheduledFlightSpec:
    """Menetrendi járat előrejelzési paraméterei."""

    flight_code: str
    route: RouteTemplate
    sched_dep_utc: float
    wingspan_m: float | None = None
    speed_mps: float | None = None
    early_offset_s: float = -300.0
    late_offset_s: float = 900.0
    offset_step_s: float = 120.0
    base_confidence: float = 0.45


def advance_geodetic_point(
    start: GeoPoint,
    distance_m: float,
    track_deg: float,
    delta_alt_m: float = 0.0,
    min_alt_m: float = 0.0,
    earth_radius_m: float = EARTH_MEAN_RADIUS_M,
) -> GeoPoint:
    """Elmozdítja a pontot `distance_m` ívtávolsággal `track_deg` irányba és `delta_alt_m` magassággal."""
    lat1 = math.radians(start.lat_deg)
    lon1 = math.radians(start.lon_deg)
    brng = math.radians(wrap_deg_360(track_deg))
    ang_dist = distance_m / earth_radius_m

    sin_lat1 = math.sin(lat1)
    cos_lat1 = math.cos(lat1)
    sin_ad = math.sin(ang_dist)
    cos_ad = math.cos(ang_dist)

    sin_lat2 = sin_lat1 * cos_ad + cos_lat1 * sin_ad * math.cos(brng)
    sin_lat2 = max(-1.0, min(1.0, sin_lat2))
    lat2 = math.asin(sin_lat2)

    y = math.sin(brng) * sin_ad * cos_lat1
    x = cos_ad - sin_lat1 * sin_lat2
    lon2 = lon1 + math.atan2(y, x)

    new_lat_deg = math.degrees(lat2)
    new_lon_deg = ((math.degrees(lon2) + 180.0) % 360.0) - 180.0
    new_alt_m = max(min_alt_m, start.alt_m + delta_alt_m)

    return GeoPoint(
        lat_deg=new_lat_deg,
        lon_deg=new_lon_deg,
        alt_m=new_alt_m,
    )


def extrapolate_live_aircraft(
    state: AircraftState,
    horizon_end_utc: float,
    step_s: float = 1.0,
    default_wingspan_m: float = 35.0,
    max_extrap_age_s: float = 300.0,
    min_ground_speed_mps: float = 15.0,
    confidence_decay_per_min: float = 0.08,
) -> list[TrajectorySample]:
    """Élő ADS-B állapotból rövid távú 4D pályamintákat állít elő."""
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    if state.ground_speed_mps < min_ground_speed_mps:
        return []
    if horizon_end_utc <= state.ts_utc:
        return []

    effective_end = min(horizon_end_utc, state.ts_utc + max_extrap_age_s)
    if effective_end <= state.ts_utc:
        return []

    wingspan = (
        state.wingspan_m
        if state.wingspan_m is not None and state.wingspan_m > 0.0
        else (
            state.length_m
            if state.length_m is not None and state.length_m > 0.0
            else default_wingspan_m
        )
    )

    samples: list[TrajectorySample] = []
    t = state.ts_utc
    while t <= effective_end + 1e-9:
        tau = max(0.0, t - state.ts_utc)
        dist_m = state.ground_speed_mps * tau
        delta_alt_m = state.vertical_rate_mps * tau
        pos = advance_geodetic_point(
            start=state.pos,
            distance_m=dist_m,
            track_deg=state.track_deg,
            delta_alt_m=delta_alt_m,
        )

        # Minél távolabb extrapolálunk az utolsó méréstől, annál jobban csökken a megbízhatóság
        age_min = tau / 60.0
        conf = max(0.15, min(0.99, 0.95 - confidence_decay_per_min * age_min))

        samples.append(
            TrajectorySample(
                ts_utc=t,
                pos=pos,
                wingspan_m=wingspan,
                source_kind="live_extrap",
                confidence=round(conf, 4),
            )
        )
        t += step_s

    return samples


def _interpolate_waypoint_pos(
    waypoints: tuple[RouteWaypoint, ...],
    dist_m: float,
    fallback_alt_m: float,
) -> GeoPoint | None:
    """Visszaadja a folyosón `dist_m` megtett távolsághoz tartozó interpolált pozíciót, vagy None-t, ha kívül esik."""
    if not waypoints:
        return None
    if (
        dist_m < waypoints[0].dist_from_start_m
        or dist_m > waypoints[-1].dist_from_start_m
    ):
        return None
    if len(waypoints) == 1:
        wp = waypoints[0]
        alt = wp.alt_m if wp.alt_m > 0.0 else fallback_alt_m
        return GeoPoint(lat_deg=wp.lat_deg, lon_deg=wp.lon_deg, alt_m=alt)

    for idx in range(len(waypoints) - 1):
        a = waypoints[idx]
        b = waypoints[idx + 1]
        if a.dist_from_start_m <= dist_m <= b.dist_from_start_m:
            span = b.dist_from_start_m - a.dist_from_start_m
            ratio = 0.0 if span <= 1e-9 else (dist_m - a.dist_from_start_m) / span
            lat = a.lat_deg + ratio * (b.lat_deg - a.lat_deg)
            lon = a.lon_deg + ratio * (b.lon_deg - a.lon_deg)
            alt_a = a.alt_m if a.alt_m > 0.0 else fallback_alt_m
            alt_b = b.alt_m if b.alt_m > 0.0 else fallback_alt_m
            alt = alt_a + ratio * (alt_b - alt_a)
            return GeoPoint(lat_deg=lat, lon_deg=lon, alt_m=alt)

    return None


def generate_scheduled_corridor_trajectories(
    spec: ScheduledFlightSpec,
    window_start_utc: float,
    window_end_utc: float,
    sample_step_s: float = 5.0,
) -> dict[str, list[TrajectorySample]]:
    """Menetrendi indulás és útvonal-sablon alapján 4D pályavariációkat generál a bizonytalansági sávban."""
    if sample_step_s <= 0.0:
        raise ValueError("sample_step_s must be positive")
    if window_end_utc <= window_start_utc:
        return {}
    if not spec.route.waypoints:
        return {}

    speed_mps = (
        spec.speed_mps
        if spec.speed_mps is not None and spec.speed_mps > 0.0
        else spec.route.typical_speed_mps
    )
    if speed_mps <= 0.0:
        return {}

    wingspan_m = (
        spec.wingspan_m
        if spec.wingspan_m is not None and spec.wingspan_m > 0.0
        else spec.route.typical_wingspan_m
    )

    total_dist_m = spec.route.waypoints[-1].dist_from_start_m
    start_dist_m = spec.route.waypoints[0].dist_from_start_m
    flight_duration_s = max(0.0, (total_dist_m - start_dist_m) / speed_mps)

    trajectories: dict[str, list[TrajectorySample]] = {}

    offset = spec.early_offset_s
    step_offset = spec.offset_step_s if spec.offset_step_s > 0.0 else 60.0
    offset_idx = 0

    while offset <= spec.late_offset_s + 1e-9:
        dep_ts = spec.sched_dep_utc + offset
        arr_ts = dep_ts + flight_duration_s

        # Csak azokat az offset-pályákat számoljuk ki, amelyek érintik a vizsgált időablakot
        if arr_ts >= window_start_utc and dep_ts <= window_end_utc:
            active_start = max(window_start_utc, dep_ts)
            active_end = min(window_end_utc, arr_ts)

            # Offset-hez igazított mintavételi időpontok
            first_t = (
                dep_ts
                + math.ceil((active_start - dep_ts) / sample_step_s) * sample_step_s
            )
            samples: list[TrajectorySample] = []
            t = first_t
            while t <= active_end + 1e-9:
                elapsed_s = t - dep_ts
                dist_m = start_dist_m + speed_mps * elapsed_s
                pos = _interpolate_waypoint_pos(
                    waypoints=spec.route.waypoints,
                    dist_m=dist_m,
                    fallback_alt_m=spec.route.typical_alt_m,
                )
                if pos is not None:
                    # A névleges menetrendhez (offset=0) közelebbi sávok magasabb bizalmat kapnak
                    max_span = max(
                        abs(spec.early_offset_s), abs(spec.late_offset_s), 1.0
                    )
                    rel_err = min(1.0, abs(offset) / max_span)
                    conf = max(
                        0.15, min(0.85, spec.base_confidence * (1.0 - 0.5 * rel_err))
                    )
                    samples.append(
                        TrajectorySample(
                            ts_utc=t,
                            pos=pos,
                            wingspan_m=wingspan_m,
                            source_kind="scheduled_corridor",
                            confidence=round(conf, 4),
                        )
                    )
                t += sample_step_s

            if samples:
                key = f"{spec.flight_code}@{int(round(offset)):+d}s#{offset_idx}"
                trajectories[key] = samples

        offset += step_offset
        offset_idx += 1

    return trajectories
