from __future__ import annotations

import math

from models import EnuVector, GeoPoint

# WGS84 ellipsoid konstansok
WGS84_A: float = 6_378_137.0
WGS84_F: float = 1.0 / 298.257223563
WGS84_E2: float = WGS84_F * (2.0 - WGS84_F)

# Hold átlagos egyenlítői sugara (méterben)
MOON_RADIUS_M: float = 1_737_400.0


def wrap_deg_360(deg: float) -> float:
    """Szöget [0.0, 360.0) tartományba normalizál."""
    return deg % 360.0


def wrap_deg_180(deg: float) -> float:
    """Szögeltérést [-180.0, 180.0) tartományba normalizál."""
    return ((deg + 180.0) % 360.0) - 180.0


def lerp_angle_deg(a_deg: float, b_deg: float, t: float) -> float:
    """Két szög (pl. azimut) lineáris interpolációja 0°/360° átlépés-biztosan."""
    diff = wrap_deg_180(b_deg - a_deg)
    return wrap_deg_360(a_deg + t * diff)


def geodetic_to_ecef(point: GeoPoint) -> tuple[float, float, float]:
    """WGS84 (lat, lon, alt) -> ECEF (X, Y, Z) méterben."""
    lat = math.radians(point.lat_deg)
    lon = math.radians(point.lon_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    prime_vertical_n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)

    x = (prime_vertical_n + point.alt_m) * cos_lat * cos_lon
    y = (prime_vertical_n + point.alt_m) * cos_lat * sin_lon
    z = (prime_vertical_n * (1.0 - WGS84_E2) + point.alt_m) * sin_lat
    return x, y, z


def ecef_delta_to_enu(
    observer: GeoPoint,
    dx: float,
    dy: float,
    dz: float,
) -> EnuVector:
    """ECEF eltolásvektort (dx, dy, dz) alakít lokális ENU-ra és azimut/elevációra."""
    lat = math.radians(observer.lat_deg)
    lon = math.radians(observer.lon_deg)

    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)

    east = -sin_lon * dx + cos_lon * dy
    north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz

    horiz = math.hypot(east, north)
    range_m = math.hypot(horiz, up)

    az_deg = wrap_deg_360(math.degrees(math.atan2(east, north)))
    el_deg = math.degrees(math.atan2(up, horiz))

    return EnuVector(
        east_m=east,
        north_m=north,
        up_m=up,
        range_m=range_m,
        az_deg=az_deg,
        el_deg=el_deg,
    )


def geodetic_to_enu(observer: GeoPoint, target: GeoPoint) -> EnuVector:
    """Két WGS84 pont közötti relatív vektort adja meg a megfigyelő ENU rendszerében."""
    ox, oy, oz = geodetic_to_ecef(observer)
    tx, ty, tz = geodetic_to_ecef(target)
    return ecef_delta_to_enu(observer, tx - ox, ty - oy, tz - oz)


def angular_sep_deg(
    az1_deg: float, el1_deg: float, az2_deg: float, el2_deg: float
) -> float:
    """Két éggömbi irány (azimut, eleváció) közötti szögtávolság fokban."""
    lat1 = math.radians(el1_deg)
    lat2 = math.radians(el2_deg)
    d_lat = lat2 - lat1
    d_lon = math.radians(wrap_deg_180(az2_deg - az1_deg))

    sin_half_lat = math.sin(0.5 * d_lat)
    sin_half_lon = math.sin(0.5 * d_lon)

    a = (
        sin_half_lat * sin_half_lat
        + math.cos(lat1) * math.cos(lat2) * sin_half_lon * sin_half_lon
    )
    a_clamped = max(0.0, min(1.0, a))
    return math.degrees(2.0 * math.asin(math.sqrt(a_clamped)))


def moon_angular_radius_deg(
    distance_m: float, moon_radius_m: float = MOON_RADIUS_M
) -> float:
    """A Hold látszólagos szög-sugara fokban adott távolság mellett."""
    if distance_m <= moon_radius_m:
        return 90.0
    ratio = max(-1.0, min(1.0, moon_radius_m / distance_m))
    return math.degrees(math.asin(ratio))


def object_angular_diameter_deg(size_m: float, distance_m: float) -> float:
    """Tárgy látszólagos szögátmérője fokban adott fizikai méret és távolság mellett."""
    if size_m <= 0.0 or distance_m <= 0.0:
        return 0.0
    return math.degrees(2.0 * math.atan((0.5 * size_m) / distance_m))


def is_disk_intersection(
    sep_deg: float,
    moon_radius_deg: float,
    aircraft_ang_diam_deg: float,
    margin_deg: float = 0.0,
) -> bool:
    """Igaz, ha a repülőgép kiterjesztett szög-sugara metszi a Hold korongját + margót."""
    max_allowed_sep = (
        moon_radius_deg + (0.5 * aircraft_ang_diam_deg) + max(0.0, margin_deg)
    )
    return sep_deg <= max_allowed_sep


def score_transit(
    sep_deg: float,
    moon_radius_deg: float,
    aircraft_ang_diam_deg: float,
    moon_el_deg: float,
    confidence: float,
    margin_deg: float = 0.0,
    min_diam_deg: float = 0.02,
    ideal_diam_deg: float = 0.15,
    ideal_moon_el_deg: float = 15.0,
) -> float:
    """0.0 és 100.0 közötti minőségi pontszámot számol."""
    effective_radius = max(
        1e-9, moon_radius_deg + (0.5 * aircraft_ang_diam_deg) + max(0.0, margin_deg)
    )
    center_ratio = max(0.0, 1.0 - (sep_deg / effective_radius))
    s_center = 40.0 * center_ratio

    if ideal_diam_deg <= min_diam_deg:
        size_ratio = 1.0 if aircraft_ang_diam_deg >= ideal_diam_deg else 0.0
    else:
        size_ratio = (aircraft_ang_diam_deg - min_diam_deg) / (
            ideal_diam_deg - min_diam_deg
        )
    size_ratio = max(0.0, min(1.0, size_ratio))
    s_size = 30.0 * size_ratio

    if ideal_moon_el_deg <= 0.0:
        alt_ratio = 1.0 if moon_el_deg > 0.0 else 0.0
    else:
        alt_ratio = max(0.0, min(1.0, moon_el_deg / ideal_moon_el_deg))
    s_alt = 20.0 * alt_ratio

    conf_clamped = max(0.0, min(1.0, confidence))
    s_conf = 10.0 * conf_clamped

    total = s_center + s_size + s_alt + s_conf
    return round(max(0.0, min(100.0, total)), 4)
