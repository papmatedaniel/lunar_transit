from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GeoPoint:
    lat_deg: float
    lon_deg: float
    alt_m: float


@dataclass(frozen=True)
class EnuVector:
    east_m: float
    north_m: float
    up_m: float
    range_m: float
    az_deg: float
    el_deg: float


@dataclass(frozen=True)
class MoonState:
    ts_utc: float
    az_deg: float
    el_deg: float
    radius_deg: float
    illumination: float


@dataclass(frozen=True)
class AircraftState:
    icao24: str
    callsign: str | None
    ts_utc: float
    pos: GeoPoint
    ground_speed_mps: float
    track_deg: float
    vertical_rate_mps: float
    wingspan_m: float | None = None
    length_m: float | None = None


@dataclass(frozen=True)
class TransitCandidate:
    mode: str
    observer: GeoPoint
    flight_id: str
    callsign: str | None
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
    quality_score: float
    confidence: float
