from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from models import AircraftState, GeoPoint
from trajectory import EARTH_MEAN_RADIUS_M

OPENSKY_STATES_ALL_URL: str = "https://opensky-network.org/api/states/all"

# Tipikus szárnyfesztávolságok (m) gépkategória/típus előtag alapján, ha az adatforrás nem adja meg
DEFAULT_WINGSPAN_BY_PREFIX: tuple[tuple[str, float], ...] = (
    ("A38", 79.8),
    ("B74", 64.4),
    ("B77", 64.8),
    ("A35", 64.8),
    ("B78", 60.1),
    ("A33", 60.3),
    ("A32", 35.8),
    ("B73", 35.8),
    ("E19", 28.7),
    ("DH8", 27.4),
    ("C17", 11.0),
)

JsonFetcher = Callable[[str, float], dict[str, Any]]


@dataclass(frozen=True)
class BoundingBox:
    """Földrajzi befoglaló téglalap (WGS84 fokban)."""

    min_lat_deg: float
    max_lat_deg: float
    min_lon_deg: float
    max_lon_deg: float


def bounding_box_for_radius(center: GeoPoint, radius_m: float) -> BoundingBox:
    """Megközelítő WGS84 befoglaló téglalapot számol `radius_m` sugárra a `center` pont körül."""
    safe_radius_m = max(1000.0, float(radius_m))
    d_lat_deg = math.degrees(safe_radius_m / EARTH_MEAN_RADIUS_M)

    cos_lat = max(0.05, math.cos(math.radians(center.lat_deg)))
    d_lon_deg = math.degrees(safe_radius_m / (EARTH_MEAN_RADIUS_M * cos_lat))

    min_lat = max(-90.0, center.lat_deg - d_lat_deg)
    max_lat = min(90.0, center.lat_deg + d_lat_deg)
    min_lon = ((center.lon_deg - d_lon_deg + 180.0) % 360.0) - 180.0
    max_lon = ((center.lon_deg + d_lon_deg + 180.0) % 360.0) - 180.0

    return BoundingBox(
        min_lat_deg=round(min_lat, 6),
        max_lat_deg=round(max_lat, 6),
        min_lon_deg=round(min_lon, 6),
        max_lon_deg=round(max_lon, 6),
    )


def infer_wingspan_m(
    callsign: str | None = None,
    aircraft_type_hint: str | None = None,
    fallback_m: float = 35.8,
) -> float:
    """Becsült szárnyfesztávolságot (m) ad típus- vagy hívójel-előtag alapján."""
    candidates = [
        (aircraft_type_hint or "").strip().upper(),
        (callsign or "").strip().upper(),
    ]
    for token in candidates:
        if not token:
            continue
        for prefix, span_m in DEFAULT_WINGSPAN_BY_PREFIX:
            if token.startswith(prefix):
                return span_m
    return fallback_m


def _default_json_fetcher(url: str, timeout_s: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "lunar-transit/1.0 (+https://github.com/local/lunar-transit)"
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("ADS-B response root must be a JSON object")
    return data


def parse_opensky_states_payload(
    payload: dict[str, Any],
    fallback_ts_utc: float | None = None,
    default_wingspan_m: float = 35.8,
) -> list[AircraftState]:
    """
    OpenSky `/api/states/all` formátumú JSON választ (`{"time": ..., "states": [[...], ...]}`)
    alakít normalizált `AircraftState` listává.

    OpenSky mezőindexek:
      0: icao24 (str)
      1: callsign (str | None)
      3: time_position (int | float | None)
      4: last_contact (int | float | None)
      5: longitude (float | None)
      6: latitude (float | None)
      7: baro_altitude (float | None)
      8: on_ground (bool)
      9: velocity (float | None) -> m/s
     10: true_track (float | None) -> deg
     11: vertical_rate (float | None) -> m/s
     13: geo_altitude (float | None)
    """
    raw_states = payload.get("states")
    if not isinstance(raw_states, list):
        return []

    root_time = payload.get("time")
    base_ts = (
        float(root_time)
        if isinstance(root_time, (int, float))
        else (float(fallback_ts_utc) if fallback_ts_utc is not None else time.time())
    )

    states: list[AircraftState] = []
    for row in raw_states:
        if not isinstance(row, list) or len(row) < 11:
            continue

        icao24 = str(row[0] or "").strip().lower()
        if not icao24:
            continue

        on_ground = bool(row[8]) if len(row) > 8 and row[8] is not None else False
        if on_ground:
            continue

        lon = row[5]
        lat = row[6]
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        if not (-90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0):
            continue

        geo_alt = (
            row[13] if len(row) > 13 and isinstance(row[13], (int, float)) else None
        )
        baro_alt = row[7] if len(row) > 7 and isinstance(row[7], (int, float)) else None
        alt_m = float(
            geo_alt
            if geo_alt is not None
            else (baro_alt if baro_alt is not None else 0.0)
        )
        if alt_m <= 0.0:
            continue

        speed_mps = (
            float(row[9]) if len(row) > 9 and isinstance(row[9], (int, float)) else 0.0
        )
        track_deg = (
            float(row[10])
            if len(row) > 10 and isinstance(row[10], (int, float))
            else 0.0
        )
        vert_mps = (
            float(row[11])
            if len(row) > 11 and isinstance(row[11], (int, float))
            else 0.0
        )

        pos_ts = row[3] if len(row) > 3 and isinstance(row[3], (int, float)) else None
        contact_ts = (
            row[4] if len(row) > 4 and isinstance(row[4], (int, float)) else None
        )
        ts_utc = float(
            pos_ts
            if pos_ts is not None
            else (contact_ts if contact_ts is not None else base_ts)
        )

        raw_callsign = row[1]
        callsign = (
            str(raw_callsign).strip()
            if isinstance(raw_callsign, str) and raw_callsign.strip()
            else None
        )
        wingspan = infer_wingspan_m(callsign=callsign, fallback_m=default_wingspan_m)

        states.append(
            AircraftState(
                icao24=icao24,
                callsign=callsign,
                ts_utc=ts_utc,
                pos=GeoPoint(lat_deg=float(lat), lon_deg=float(lon), alt_m=alt_m),
                ground_speed_mps=max(0.0, speed_mps),
                track_deg=track_deg % 360.0,
                vertical_rate_mps=vert_mps,
                wingspan_m=wingspan,
            )
        )

    return states


class AdsbHttpClient:
    """Élő ADS-B kliens befoglaló téglalap-szűréssel és egyszerű cache/backoff védelemmel."""

    def __init__(
        self,
        endpoint_url: str = OPENSKY_STATES_ALL_URL,
        timeout_s: float = 10.0,
        min_request_interval_s: float = 4.0,
        default_wingspan_m: float = 35.8,
        fetcher: JsonFetcher = _default_json_fetcher,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_s = timeout_s
        self.min_request_interval_s = min_request_interval_s
        self.default_wingspan_m = default_wingspan_m
        self._fetcher = fetcher
        self._clock_fn = clock_fn
        self._last_fetch_monotonic: float | None = None
        self._last_states: list[AircraftState] = []

    def build_url(self, bbox: BoundingBox) -> str:
        query = urllib.parse.urlencode(
            {
                "lamin": bbox.min_lat_deg,
                "lamax": bbox.max_lat_deg,
                "lomin": bbox.min_lon_deg,
                "lamax_lon": bbox.max_lon_deg,
            }
        ).replace("lamax_lon=", "lomax=")
        sep = "&" if "?" in self.endpoint_url else "?"
        return f"{self.endpoint_url}{sep}{query}"

    def fetch_states(
        self, observer: GeoPoint, max_range_m: float
    ) -> list[AircraftState]:
        """Lekéri a megfigyelő körüli `max_range_m` sugarú sáv aktuális `AircraftState` listáját."""
        now_mono = self._clock_fn()
        if (
            self._last_fetch_monotonic is not None
            and (now_mono - self._last_fetch_monotonic) < self.min_request_interval_s
            and self._last_states
        ):
            return list(self._last_states)

        bbox = bounding_box_for_radius(observer, max_range_m)
        url = self.build_url(bbox)

        try:
            payload = self._fetcher(url, self.timeout_s)
            parsed = parse_opensky_states_payload(
                payload=payload,
                fallback_ts_utc=time.time(),
                default_wingspan_m=self.default_wingspan_m,
            )
            self._last_fetch_monotonic = now_mono
            self._last_states = parsed
            return list(parsed)
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            return list(self._last_states)
