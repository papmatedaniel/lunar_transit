from __future__ import annotations

import math
from dataclasses import dataclass

from geo_math import (
    angular_sep_deg,
    geodetic_to_enu,
    is_disk_intersection,
    lerp_angle_deg,
    object_angular_diameter_deg,
    score_transit,
)
from models import GeoPoint, MoonState, TransitCandidate
from trajectory import EARTH_MEAN_RADIUS_M, TrajectorySample, advance_geodetic_point


@dataclass(frozen=True)
class SolverConfig:
    """Metszéskereső küszöbértékek és finomítási paraméterek."""

    mode: str = "live"
    min_moon_el_deg: float = 5.0
    max_range_m: float = 120_000.0
    margin_deg: float = 0.15
    near_miss_extra_deg: float = 1.5
    cluster_gap_s: float = 15.0
    min_diam_deg: float = 0.02
    ideal_diam_deg: float = 0.15
    ideal_moon_el_deg: float = 15.0


@dataclass(frozen=True)
class RecommendedSpotZone:
    """Ajánlott megfigyelési zóna a 'Hol álljak?' keresőből."""

    flight_id: str
    callsign: str | None
    center_pos: GeoPoint
    zone_radius_m: float
    spot_count: int
    ts_window_start: float
    ts_best: float
    ts_window_end: float
    min_sep_deg: float
    moon_radius_deg: float
    aircraft_ang_diam_deg: float
    slant_range_km: float
    az_deg: float
    el_deg: float
    crossing_duration_s: float
    max_quality_score: float
    confidence: float
    sample_observers: tuple[GeoPoint, ...]


@dataclass(frozen=True)
class SolveResult:
    """Egy pontra futtatott metszéskeresés eredménye."""

    hits: list[TransitCandidate]
    near_misses: list[TransitCandidate]


@dataclass(frozen=True)
class _PointHit:
    """Belső segédstruktúra egyetlen mintavételi találathoz."""

    ts_utc: float
    sep_deg: float
    moon_radius_deg: float
    aircraft_ang_diam_deg: float
    slant_range_km: float
    az_deg: float
    el_deg: float
    moon_el_deg: float
    confidence: float


def _parse_flight_id_and_callsign(traj_key: str) -> tuple[str, str | None]:
    """Kinyeri a járat-/pályaazonosítót és opcionális hívójelet a trajectory kulcsból."""
    if "@" in traj_key:
        flight_code = traj_key.split("@", 1)[0].strip()
        return flight_code or traj_key, flight_code or None
    return traj_key, traj_key


def interpolate_moon_state(
    moon_series: list[MoonState],
    ts_utc: float,
    max_bracket_gap_s: float = 120.0,
) -> MoonState | None:
    """Lineárisan interpolálja a Hold állapotát a `ts_utc` időpontra a rendezett `moon_series` alapján."""
    if not moon_series:
        return None
    if len(moon_series) == 1:
        only = moon_series[0]
        if abs(only.ts_utc - ts_utc) <= max_bracket_gap_s:
            return only
        return None

    if (
        ts_utc < moon_series[0].ts_utc - max_bracket_gap_s
        or ts_utc > moon_series[-1].ts_utc + max_bracket_gap_s
    ):
        return None

    if ts_utc <= moon_series[0].ts_utc:
        return moon_series[0]
    if ts_utc >= moon_series[-1].ts_utc:
        return moon_series[-1]

    # Bináris keresés a környező két pontra
    lo = 0
    hi = len(moon_series) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if moon_series[mid].ts_utc <= ts_utc:
            lo = mid
        else:
            hi = mid

    a = moon_series[lo]
    b = moon_series[hi]
    dt = b.ts_utc - a.ts_utc
    if dt <= 1e-9 or dt > max_bracket_gap_s:
        return a if abs(a.ts_utc - ts_utc) <= abs(b.ts_utc - ts_utc) else b

    ratio = max(0.0, min(1.0, (ts_utc - a.ts_utc) / dt))
    az_interp = lerp_angle_deg(a.az_deg, b.az_deg, ratio)
    el_interp = a.el_deg + ratio * (b.el_deg - a.el_deg)
    rad_interp = a.radius_deg + ratio * (b.radius_deg - a.radius_deg)
    illum_interp = a.illumination + ratio * (b.illumination - a.illumination)

    return MoonState(
        ts_utc=ts_utc,
        az_deg=az_interp,
        el_deg=el_interp,
        radius_deg=rad_interp,
        illumination=illum_interp,
    )


def _cluster_point_hits(
    observer: GeoPoint,
    flight_id: str,
    callsign: str | None,
    mode: str,
    point_hits: list[_PointHit],
    cluster_gap_s: float,
    margin_deg: float,
    min_diam_deg: float,
    ideal_diam_deg: float,
    ideal_moon_el_deg: float,
) -> list[TransitCandidate]:
    """Időben összefüggő mintatalálatokat klaszterez `TransitCandidate` objektumokká."""
    if not point_hits:
        return []

    sorted_hits = sorted(point_hits, key=lambda item: item.ts_utc)
    clusters: list[list[_PointHit]] = [[sorted_hits[0]]]

    for item in sorted_hits[1:]:
        prev_ts = clusters[-1][-1].ts_utc
        if (item.ts_utc - prev_ts) <= cluster_gap_s:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    candidates: list[TransitCandidate] = []
    for cluster in clusters:
        best = min(cluster, key=lambda item: item.sep_deg)
        ts_start = cluster[0].ts_utc
        ts_end = cluster[-1].ts_utc

        # Becsült korong-áthaladási idő: ha több mint 1 pont esett a korongra, azok span-je;
        # különben a repülőgép szögátmérője és a tipikus szögsebesség alapján becsülve
        if len(cluster) >= 2 and (ts_end - ts_start) > 0.0:
            duration_s = ts_end - ts_start
        else:
            duration_s = 1.5

        q_score = score_transit(
            sep_deg=best.sep_deg,
            moon_radius_deg=best.moon_radius_deg,
            aircraft_ang_diam_deg=best.aircraft_ang_diam_deg,
            moon_el_deg=best.moon_el_deg,
            confidence=best.confidence,
            margin_deg=margin_deg,
            min_diam_deg=min_diam_deg,
            ideal_diam_deg=ideal_diam_deg,
            ideal_moon_el_deg=ideal_moon_el_deg,
        )

        candidates.append(
            TransitCandidate(
                mode=mode,
                observer=observer,
                flight_id=flight_id,
                callsign=callsign,
                ts_window_start=ts_start,
                ts_best=best.ts_utc,
                ts_window_end=ts_end,
                min_sep_deg=round(best.sep_deg, 5),
                moon_radius_deg=round(best.moon_radius_deg, 5),
                aircraft_ang_diam_deg=round(best.aircraft_ang_diam_deg, 5),
                slant_range_km=round(best.slant_range_km, 3),
                az_deg=round(best.az_deg, 3),
                el_deg=round(best.el_deg, 3),
                crossing_duration_s=round(duration_s, 2),
                quality_score=q_score,
                confidence=round(best.confidence, 4),
            )
        )

    candidates.sort(key=lambda c: (-c.quality_score, c.min_sep_deg, c.ts_best))
    return candidates


def solve_for_observer(
    observer: GeoPoint,
    moon_series: list[MoonState],
    trajectories: dict[str, list[TrajectorySample]],
    config: SolverConfig | None = None,
) -> SolveResult:
    """Megvizsgálja egyetlen `observer` pontból a megadott pályák Hold-keresztezéseit."""
    cfg = config if config is not None else SolverConfig()
    sorted_moon = sorted(moon_series, key=lambda m: m.ts_utc)
    if not sorted_moon or not trajectories:
        return SolveResult(hits=[], near_misses=[])

    all_hits: list[TransitCandidate] = []
    all_near_misses: list[TransitCandidate] = []

    for traj_key, samples in trajectories.items():
        if not samples:
            continue

        flight_id, callsign = _parse_flight_id_and_callsign(traj_key)
        disk_point_hits: list[_PointHit] = []
        near_point_hits: list[_PointHit] = []

        for sample in sorted(samples, key=lambda s: s.ts_utc):
            moon = interpolate_moon_state(sorted_moon, sample.ts_utc)
            if moon is None or moon.el_deg <= cfg.min_moon_el_deg:
                continue

            enu = geodetic_to_enu(observer, sample.pos)
            if enu.el_deg <= 0.0 or enu.range_m > cfg.max_range_m or enu.range_m <= 0.0:
                continue

            sep_deg = angular_sep_deg(enu.az_deg, enu.el_deg, moon.az_deg, moon.el_deg)
            ang_diam_deg = object_angular_diameter_deg(sample.wingspan_m, enu.range_m)

            max_disk_sep = (
                moon.radius_deg + (0.5 * ang_diam_deg) + max(0.0, cfg.margin_deg)
            )
            max_near_sep = max_disk_sep + max(0.0, cfg.near_miss_extra_deg)

            point_hit = _PointHit(
                ts_utc=sample.ts_utc,
                sep_deg=sep_deg,
                moon_radius_deg=moon.radius_deg,
                aircraft_ang_diam_deg=ang_diam_deg,
                slant_range_km=enu.range_m / 1000.0,
                az_deg=enu.az_deg,
                el_deg=enu.el_deg,
                moon_el_deg=moon.el_deg,
                confidence=sample.confidence,
            )

            if is_disk_intersection(
                sep_deg=sep_deg,
                moon_radius_deg=moon.radius_deg,
                aircraft_ang_diam_deg=ang_diam_deg,
                margin_deg=cfg.margin_deg,
            ):
                disk_point_hits.append(point_hit)
            elif sep_deg <= max_near_sep:
                near_point_hits.append(point_hit)

        all_hits.extend(
            _cluster_point_hits(
                observer=observer,
                flight_id=flight_id,
                callsign=callsign,
                mode=cfg.mode,
                point_hits=disk_point_hits,
                cluster_gap_s=cfg.cluster_gap_s,
                margin_deg=cfg.margin_deg,
                min_diam_deg=cfg.min_diam_deg,
                ideal_diam_deg=cfg.ideal_diam_deg,
                ideal_moon_el_deg=cfg.ideal_moon_el_deg,
            )
        )

        # Majdnem-találatok: csak akkor tartjuk meg, ha az adott pályához nem volt közvetlen korong-találat
        if not disk_point_hits and near_point_hits:
            all_near_misses.extend(
                _cluster_point_hits(
                    observer=observer,
                    flight_id=flight_id,
                    callsign=callsign,
                    mode=cfg.mode,
                    point_hits=near_point_hits,
                    cluster_gap_s=cfg.cluster_gap_s,
                    margin_deg=cfg.margin_deg + cfg.near_miss_extra_deg,
                    min_diam_deg=cfg.min_diam_deg,
                    ideal_diam_deg=cfg.ideal_diam_deg,
                    ideal_moon_el_deg=cfg.ideal_moon_el_deg,
                )
            )

    all_hits.sort(key=lambda c: (-c.quality_score, c.min_sep_deg, c.ts_best))
    all_near_misses.sort(key=lambda c: (c.min_sep_deg, -c.quality_score, c.ts_best))
    return SolveResult(hits=all_hits, near_misses=all_near_misses)


def generate_grid_points(
    center: GeoPoint,
    radius_km: float,
    step_m: float,
) -> list[GeoPoint]:
    """Kör alakú keresési zónán belüli megfigyelőpont-rácsot generál."""
    if radius_km <= 0.0 or step_m <= 0.0:
        return [center]

    radius_m = radius_km * 1000.0
    points: list[GeoPoint] = []

    # Észak-déli és kelet-nyugati eltolásokkal négyzetes rács, körre vágva
    steps = int(math.ceil(radius_m / step_m))
    for i in range(-steps, steps + 1):
        north_m = i * step_m
        for j in range(-steps, steps + 1):
            east_m = j * step_m
            horiz_dist_m = math.hypot(east_m, north_m)
            if horiz_dist_m > radius_m:
                continue

            if horiz_dist_m == 0.0:
                points.append(center)
                continue

            bearing_deg = (math.degrees(math.atan2(east_m, north_m))) % 360.0
            pt = advance_geodetic_point(
                start=center,
                distance_m=horiz_dist_m,
                track_deg=bearing_deg,
                delta_alt_m=0.0,
                min_alt_m=center.alt_m,
            )
            points.append(
                GeoPoint(
                    lat_deg=pt.lat_deg,
                    lon_deg=pt.lon_deg,
                    alt_m=center.alt_m,
                )
            )

    return points


def _horizontal_distance_m(a: GeoPoint, b: GeoPoint) -> float:
    """Gyors gömbi távolság két pont között méterben."""
    lat1 = math.radians(a.lat_deg)
    lat2 = math.radians(b.lat_deg)
    d_lat = lat2 - lat1
    d_lon = math.radians(b.lon_deg - a.lon_deg)

    sin_half_lat = math.sin(0.5 * d_lat)
    sin_half_lon = math.sin(0.5 * d_lon)
    h = (
        sin_half_lat * sin_half_lat
        + math.cos(lat1) * math.cos(lat2) * sin_half_lon * sin_half_lon
    )
    h_clamped = max(0.0, min(1.0, h))
    return 2.0 * EARTH_MEAN_RADIUS_M * math.asin(math.sqrt(h_clamped))


def _aggregate_zones(
    candidates: list[TransitCandidate],
    zone_merge_radius_m: float,
    time_merge_window_s: float,
) -> list[RecommendedSpotZone]:
    """Közeli megfigyelőpontok találatait ajánlott zónákká csoportosítja."""
    if not candidates:
        return []

    # Csoportosítás flight_id és időbeli közelség szerint
    sorted_cands = sorted(
        candidates, key=lambda c: (c.flight_id, c.ts_best, -c.quality_score)
    )
    groups: list[list[TransitCandidate]] = []

    for cand in sorted_cands:
        placed = False
        for grp in groups:
            rep = grp[0]
            if rep.flight_id != cand.flight_id:
                continue
            if abs(rep.ts_best - cand.ts_best) > time_merge_window_s:
                continue
            if (
                _horizontal_distance_m(rep.observer, cand.observer)
                <= zone_merge_radius_m
            ):
                grp.append(cand)
                placed = True
                break
        if not placed:
            groups.append([cand])

    zones: list[RecommendedSpotZone] = []
    for grp in groups:
        best_cand = max(grp, key=lambda c: (c.quality_score, -c.min_sep_deg))
        avg_lat = sum(c.observer.lat_deg for c in grp) / len(grp)
        avg_lon = sum(c.observer.lon_deg for c in grp) / len(grp)
        avg_alt = sum(c.observer.alt_m for c in grp) / len(grp)
        center_pos = GeoPoint(lat_deg=avg_lat, lon_deg=avg_lon, alt_m=avg_alt)

        max_dist_m = max(
            (_horizontal_distance_m(center_pos, c.observer) for c in grp),
            default=0.0,
        )
        zone_radius_m = max(250.0, round(max_dist_m + 250.0, 1))

        ts_start = min(c.ts_window_start for c in grp)
        ts_best = best_cand.ts_best
        ts_end = max(c.ts_window_end for c in grp)
        min_sep = min(c.min_sep_deg for c in grp)
        max_score = max(c.quality_score for c in grp)
        avg_conf = sum(c.confidence for c in grp) / len(grp)

        observers_tuple = tuple(c.observer for c in grp[:10])

        zones.append(
            RecommendedSpotZone(
                flight_id=best_cand.flight_id,
                callsign=best_cand.callsign,
                center_pos=center_pos,
                zone_radius_m=zone_radius_m,
                spot_count=len(grp),
                ts_window_start=ts_start,
                ts_best=ts_best,
                ts_window_end=ts_end,
                min_sep_deg=round(min_sep, 5),
                moon_radius_deg=best_cand.moon_radius_deg,
                aircraft_ang_diam_deg=best_cand.aircraft_ang_diam_deg,
                slant_range_km=best_cand.slant_range_km,
                az_deg=best_cand.az_deg,
                el_deg=best_cand.el_deg,
                crossing_duration_s=best_cand.crossing_duration_s,
                max_quality_score=max_score,
                confidence=round(avg_conf, 4),
                sample_observers=observers_tuple,
            )
        )

    zones.sort(key=lambda z: (-z.max_quality_score, z.min_sep_deg, z.ts_best))
    return zones


def solve_best_spots(
    center: GeoPoint,
    radius_km: float,
    moon_series: list[MoonState],
    trajectories: dict[str, list[TrajectorySample]],
    grid_step_m: float = 500.0,
    zone_merge_radius_m: float = 1500.0,
    time_merge_window_s: float = 120.0,
    config: SolverConfig | None = None,
) -> list[RecommendedSpotZone]:
    """'Hol álljak?' kereső: végigpásztáz egy rácsot a keresőkörben, és ajánlott zónákat ad vissza."""
    cfg = config if config is not None else SolverConfig(mode="planned")
    grid_points = generate_grid_points(
        center=center, radius_km=radius_km, step_m=grid_step_m
    )

    all_candidates: list[TransitCandidate] = []
    for pt in grid_points:
        res = solve_for_observer(
            observer=pt,
            moon_series=moon_series,
            trajectories=trajectories,
            config=cfg,
        )
        all_candidates.extend(res.hits)

    return _aggregate_zones(
        candidates=all_candidates,
        zone_merge_radius_m=zone_merge_radius_m,
        time_merge_window_s=time_merge_window_s,
    )
