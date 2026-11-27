from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from geo_math import (
    MOON_RADIUS_M,
    WGS84_A,
    WGS84_E2,
    ecef_delta_to_enu,
    moon_angular_radius_deg,
    wrap_deg_360,
)
from models import GeoPoint, MoonState

if TYPE_CHECKING:
    from storage.db import LunarTransitStorage

# J2000.0 epoch (2000-01-01T12:00:00Z) Unix timestamp másodpercben
J2000_UNIX_TS: float = 946_728_000.0
SECONDS_PER_DAY: float = 86_400.0
JULIAN_CENTURY_DAYS: float = 36_525.0


def _deg_sin(deg: float) -> float:
    return math.sin(math.radians(deg))


def _deg_cos(deg: float) -> float:
    return math.cos(math.radians(deg))


def _deg_atan2(y_val: float, x_val: float) -> float:
    return wrap_deg_360(math.degrees(math.atan2(y_val, x_val)))


def _julian_centuries_j2000(ts_utc: float) -> float:
    """Visszaadja a J2000.0 óta eltelt Julian-századok számát (TT közelítéssel)."""
    # TT - UTC eltérés 2026-ban kb. 69.184 s
    tt_ts = ts_utc + 69.184
    days_since_j2000 = (tt_ts - J2000_UNIX_TS) / SECONDS_PER_DAY
    return days_since_j2000 / JULIAN_CENTURY_DAYS


def _gmst_rad(ts_utc: float) -> float:
    """Greenwich Mean Sidereal Time (GMST) radiánban az adott UTC időponthoz."""
    d_ut1 = (ts_utc - J2000_UNIX_TS) / SECONDS_PER_DAY
    t_ut1 = d_ut1 / JULIAN_CENTURY_DAYS
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d_ut1
        + 0.000387933 * (t_ut1 * t_ut1)
        - (t_ut1 * t_ut1 * t_ut1) / 38_710_000.0
    )
    return math.radians(wrap_deg_360(gmst_deg))


def _solar_ecliptic_lon_deg(t_cent: float) -> float:
    """A Nap geocentrikus ekliptikai hosszúsága fokban (alacsony/közepes pontosságú közelítés)."""
    mean_lon = wrap_deg_360(
        280.46646 + 36000.76983 * t_cent + 0.0003032 * (t_cent * t_cent)
    )
    mean_anom = wrap_deg_360(
        357.52911 + 35999.05029 * t_cent - 0.0001537 * (t_cent * t_cent)
    )
    eq_center = (
        (1.914602 - 0.004817 * t_cent - 0.000014 * (t_cent * t_cent))
        * _deg_sin(mean_anom)
        + (0.019993 - 0.000101 * t_cent) * _deg_sin(2.0 * mean_anom)
        + 0.000289 * _deg_sin(3.0 * mean_anom)
    )
    return wrap_deg_360(mean_lon + eq_center)


def _lunar_geocentric_ecliptic(t_cent: float) -> tuple[float, float, float]:
    """
    A Hold geocentrikus ekliptikai koordinátái:
    - lon_deg: ekliptikai hosszúság fokban
    - lat_deg: ekliptikai szélesség fokban
    - dist_km: Föld–Hold távolság km-ben
    """
    lp = wrap_deg_360(
        218.3164477 + 481267.88123421 * t_cent - 0.0015786 * (t_cent * t_cent)
    )
    d_elong = wrap_deg_360(
        297.8501921 + 445267.1114034 * t_cent - 0.0018819 * (t_cent * t_cent)
    )
    m_sun = wrap_deg_360(
        357.5291092 + 35999.0502909 * t_cent - 0.0001536 * (t_cent * t_cent)
    )
    m_moon = wrap_deg_360(
        134.9633964 + 477198.8675055 * t_cent + 0.0087414 * (t_cent * t_cent)
    )
    f_arg = wrap_deg_360(
        93.2720950 + 483202.0175233 * t_cent - 0.0036539 * (t_cent * t_cent)
    )

    lon_corr_deg = (
        6.288774 * _deg_sin(m_moon)
        + 1.274027 * _deg_sin(2.0 * d_elong - m_moon)
        + 0.658314 * _deg_sin(2.0 * d_elong)
        + 0.213618 * _deg_sin(2.0 * m_moon)
        - 0.185116 * _deg_sin(m_sun)
        - 0.114332 * _deg_sin(2.0 * f_arg)
        + 0.058793 * _deg_sin(2.0 * d_elong - 2.0 * m_moon)
        + 0.057066 * _deg_sin(2.0 * d_elong - m_sun - m_moon)
        + 0.053322 * _deg_sin(2.0 * d_elong + m_moon)
        + 0.045758 * _deg_sin(2.0 * d_elong - m_sun)
        - 0.040923 * _deg_sin(m_sun - m_moon)
        - 0.034720 * _deg_sin(d_elong)
        - 0.030383 * _deg_sin(m_sun + m_moon)
        + 0.015327 * _deg_sin(2.0 * d_elong - 2.0 * f_arg)
        - 0.012528 * _deg_sin(m_moon + 2.0 * f_arg)
        + 0.010980 * _deg_sin(m_moon - 2.0 * f_arg)
    )

    lat_corr_deg = (
        5.128122 * _deg_sin(f_arg)
        + 0.280602 * _deg_sin(m_moon + f_arg)
        + 0.277693 * _deg_sin(m_moon - f_arg)
        + 0.173237 * _deg_sin(2.0 * d_elong - f_arg)
        + 0.055413 * _deg_sin(2.0 * d_elong + f_arg - m_moon)
        + 0.046271 * _deg_sin(2.0 * d_elong - f_arg - m_moon)
        + 0.032573 * _deg_sin(2.0 * d_elong + f_arg)
        + 0.017198 * _deg_sin(2.0 * m_moon + f_arg)
        + 0.009266 * _deg_sin(2.0 * d_elong + m_moon - f_arg)
        + 0.008822 * _deg_sin(2.0 * m_moon - f_arg)
        + 0.008216 * _deg_sin(2.0 * d_elong - m_sun - f_arg)
        + 0.004324 * _deg_sin(2.0 * d_elong - 2.0 * m_moon - f_arg)
    )

    dist_corr_km = (
        -20.905355 * _deg_cos(m_moon)
        - 3.699111 * _deg_cos(2.0 * d_elong - m_moon)
        - 2.955968 * _deg_cos(2.0 * d_elong)
        - 0.569925 * _deg_cos(2.0 * m_moon)
        + 0.048888 * _deg_cos(m_sun)
        - 0.003149 * _deg_cos(2.0 * f_arg)
        + 0.246158 * _deg_cos(2.0 * d_elong - 2.0 * m_moon)
        - 0.152138 * _deg_cos(2.0 * d_elong - m_sun - m_moon)
        - 0.170733 * _deg_cos(2.0 * d_elong + m_moon)
        - 0.204398 * _deg_cos(2.0 * d_elong - m_sun)
        - 0.223622 * _deg_cos(m_sun - m_moon)
        - 0.098001 * _deg_cos(d_elong)
        + 0.044742 * _deg_cos(m_sun + m_moon)
    )

    lon_deg = wrap_deg_360(lp + lon_corr_deg)
    lat_deg = lat_corr_deg
    dist_km = 385_000.56 + dist_corr_km
    return lon_deg, lat_deg, dist_km


def lunar_illumination(ts_utc: float) -> float:
    """
    A Hold megvilágított korongjának aránya [0.0, 1.0] (0.0 = újhold, ~1.0 = telihold).
    A Nap és Hold ekliptikai hosszúságának elongációs szögéből számítva.
    """
    t_cent = _julian_centuries_j2000(ts_utc)
    sun_lon_deg = _solar_ecliptic_lon_deg(t_cent)
    moon_lon_deg, moon_lat_deg, _ = _lunar_geocentric_ecliptic(t_cent)

    # Éggömbi elongáció a Nap és a Hold között
    cos_elong = _deg_cos(moon_lat_deg) * _deg_cos(moon_lon_deg - sun_lon_deg)
    cos_elong = max(-1.0, min(1.0, cos_elong))
    elong_rad = math.acos(cos_elong)

    # Fázisszög (0 rad = telihold, pi rad = újhold)
    phase_angle_rad = math.pi - elong_rad
    illum = 0.5 * (1.0 + math.cos(phase_angle_rad))
    return round(max(0.0, min(1.0, illum)), 4)


def _observer_ecef(observer: GeoPoint) -> tuple[float, float, float]:
    lat = math.radians(observer.lat_deg)
    lon = math.radians(observer.lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    prime_n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)

    x = (prime_n + observer.alt_m) * cos_lat * math.cos(lon)
    y = (prime_n + observer.alt_m) * cos_lat * math.sin(lon)
    z = (prime_n * (1.0 - WGS84_E2) + observer.alt_m) * sin_lat
    return x, y, z


def _lunar_ecef(ts_utc: float) -> tuple[float, float, float, float]:
    """
    A Hold geocentrikus ECEF koordinátái (méterben) és Föld-középponti távolsága (méterben).
    """
    t_cent = _julian_centuries_j2000(ts_utc)
    lon_deg, lat_deg, dist_km = _lunar_geocentric_ecliptic(t_cent)
    dist_m = dist_km * 1000.0

    # Ekliptikai -> ekvatoriális átváltás (mean obliquity)
    eps_deg = 23.43929111 - 0.01300417 * t_cent
    lam = math.radians(lon_deg)
    bet = math.radians(lat_deg)
    eps = math.radians(eps_deg)

    cos_bet = math.cos(bet)
    x_ec = dist_m * cos_bet * math.cos(lam)
    y_ec = dist_m * cos_bet * math.sin(lam)
    z_ec = dist_m * math.sin(bet)

    x_eq = x_ec
    y_eq = y_ec * math.cos(eps) - z_ec * math.sin(eps)
    z_eq = y_ec * math.sin(eps) + z_ec * math.cos(eps)

    # Ekvatoriális -> forgó ECEF (GMST szerint)
    theta = _gmst_rad(ts_utc)
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)

    x_ecef = x_eq * cos_th + y_eq * sin_th
    y_ecef = -x_eq * sin_th + y_eq * cos_th
    z_ecef = z_eq
    return x_ecef, y_ecef, z_ecef, dist_m


def compute_moon_state(observer: GeoPoint, ts_utc: float) -> MoonState:
    """Kiszámítja a Hold topocentrikus azimutját, elevációját, szög-sugarát és megvilágítottságát."""
    ox, oy, oz = _observer_ecef(observer)
    mx, my, mz, _ = _lunar_ecef(ts_utc)

    enu = ecef_delta_to_enu(observer, mx - ox, my - oy, mz - oz)
    radius_deg = moon_angular_radius_deg(enu.range_m, MOON_RADIUS_M)
    illum = lunar_illumination(ts_utc)

    return MoonState(
        ts_utc=float(ts_utc),
        az_deg=round(enu.az_deg, 5),
        el_deg=round(enu.el_deg, 5),
        radius_deg=round(radius_deg, 5),
        illumination=illum,
    )


def generate_moon_series(
    observer: GeoPoint,
    start_ts_utc: float,
    end_ts_utc: float,
    step_s: float = 10.0,
    storage: LunarTransitStorage | None = None,
    state_fn: Callable[[GeoPoint, float], MoonState] = compute_moon_state,
) -> list[MoonState]:
    """
    Idősorozatot állít elő a Hold állapotairól `[start_ts_utc, end_ts_utc]` intervallumban.
    Ha `storage` meg van adva, használja a `moon_cache` táblát és elmenti a frissen számított pontokat.
    """
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    if end_ts_utc < start_ts_utc:
        return []

    target_timestamps: list[float] = []
    t = float(start_ts_utc)
    while t <= float(end_ts_utc) + 1e-9:
        target_timestamps.append(round(t, 4))
        t += step_s

    if not target_timestamps:
        return []

    cached_by_sec: dict[int, MoonState] = {}
    if storage is not None:
        cached_states = storage.get_cached_moon_states(
            observer, start_ts_utc, end_ts_utc
        )
        for st in cached_states:
            cached_by_sec[int(round(st.ts_utc))] = st

    results: list[MoonState] = []
    newly_computed: list[MoonState] = []

    for ts in target_timestamps:
        ts_int = int(round(ts))
        if abs(ts - ts_int) <= 1e-6 and ts_int in cached_by_sec:
            results.append(cached_by_sec[ts_int])
            continue

        computed = state_fn(observer, ts)
        results.append(computed)
        newly_computed.append(computed)

    if storage is not None and newly_computed:
        storage.cache_moon_states(observer, newly_computed)

    return results
