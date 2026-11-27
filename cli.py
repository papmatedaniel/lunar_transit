from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from engine import (
    LiveAircraftProvider,
    MoonSeriesProvider,
    ScheduleProvider,
    TransitAlert,
    WatchConfig,
    check_site,
    plan_transits,
    run_live_watch,
)
from models import AircraftState, GeoPoint, MoonState
from storage.db import LunarTransitStorage, SqliteAlertStateStore
from trajectory import ScheduledFlightSpec


@dataclass(frozen=True)
class CliProviders:
    """A CLI által használt külső/csillagászati adatszolgáltatók."""

    moon_provider: MoonSeriesProvider
    schedule_provider: ScheduleProvider
    aircraft_provider: LiveAircraftProvider


def parse_timestamp_utc(value: str) -> float:
    """ISO-8601 időpontot (pl. '2026-11-24T17:00:00Z' vagy eltolásos) vagy Unix epoch másodpercet parse-ol."""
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


def format_utc_iso(ts_utc: float) -> str:
    """UTC timestamp-et ISO-8601 formátumra alakít."""
    return datetime.fromtimestamp(ts_utc, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _default_empty_moon_provider(
    _observer: GeoPoint,
    _start_utc: float,
    _end_utc: float,
    _step_s: float,
) -> list[MoonState]:
    return []


def _default_empty_schedule_provider(
    _start_utc: float,
    _end_utc: float,
) -> list[ScheduledFlightSpec]:
    return []


def _default_empty_aircraft_provider(
    _observer: GeoPoint,
    _max_range_m: float,
) -> list[AircraftState]:
    return []


def build_default_providers(storage: LunarTransitStorage) -> CliProviders:
    """Alapértelmezett provider-összeállítás (SQLite menetrend-forrással + bővíthető moon/ADS-B hookokkal)."""

    def _schedule(start_utc: float, end_utc: float) -> list[ScheduledFlightSpec]:
        return storage.get_scheduled_flights_in_window(
            window_start_utc=start_utc,
            window_end_utc=end_utc,
        )

    return CliProviders(
        moon_provider=_default_empty_moon_provider,
        schedule_provider=_schedule,
        aircraft_provider=_default_empty_aircraft_provider,
    )


def _add_observer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lat", type=float, required=True, help="Megfigyelő szélessége fokban (WGS84)"
    )
    parser.add_argument(
        "--lon", type=float, required=True, help="Megfigyelő hosszúsága fokban (WGS84)"
    )
    parser.add_argument(
        "--alt",
        type=float,
        default=0.0,
        help="Megfigyelő magassága méterben (alap: 0.0)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default="lunar_transit.sqlite3",
        help="SQLite adatbázis fájl elérési útja (alap: lunar_transit.sqlite3)",
    )
    parser.add_argument("--json", action="store_true", help="JSON kimenet")


def build_parser() -> argparse.ArgumentParser:
    """Felépíti a 'lunar-transit' parancssori argumentum-elemzőt."""
    parser = argparse.ArgumentParser(
        prog="lunar-transit",
        description="Hold előtti repülőgép-átvonulás tervező, helyszín-ellenőrző és élő riasztó CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. plan
    plan_p = subparsers.add_parser(
        "plan", help="Előre tervezés menetrend és útvonal-folyosók alapján"
    )
    _add_observer_args(plan_p)
    plan_p.add_argument(
        "--start",
        type=str,
        required=True,
        help="Időablak kezdete (ISO-8601 vagy epoch s)",
    )
    plan_p.add_argument(
        "--end", type=str, required=True, help="Időablak vége (ISO-8601 vagy epoch s)"
    )
    plan_p.add_argument(
        "--radius-km",
        type=float,
        default=20.0,
        help="Keresési kör sugara km-ben (alap: 20.0)",
    )
    plan_p.add_argument(
        "--grid-step-m",
        type=float,
        default=500.0,
        help="Rács-lépésköz méterben (alap: 500.0)",
    )
    plan_p.add_argument(
        "--min-moon-el",
        type=float,
        default=8.0,
        help="Minimum holdmagasság fokban (alap: 8.0)",
    )
    plan_p.add_argument(
        "--min-illum",
        type=float,
        default=0.0,
        help="Minimum hold-megvilágítottság 0..1 (alap: 0.0)",
    )
    plan_p.add_argument(
        "--margin-deg", type=float, default=0.40, help="Szög-margó fokban (alap: 0.40)"
    )

    # 2. watch
    watch_p = subparsers.add_parser(
        "watch", help="Élő repülőgép-követés és riasztás a Hold-átvonulásokra"
    )
    _add_observer_args(watch_p)
    watch_p.add_argument(
        "--poll-s",
        type=float,
        default=8.0,
        help="Lekérdezési időköz másodpercben (alap: 8.0)",
    )
    watch_p.add_argument(
        "--horizon-s",
        type=float,
        default=180.0,
        help="Előrevetítési horizont s-ben (alap: 180.0)",
    )
    watch_p.add_argument(
        "--step-s",
        type=float,
        default=1.0,
        help="Pályamintavételi lépésköz s-ben (alap: 1.0)",
    )
    watch_p.add_argument(
        "--min-lead-s",
        type=float,
        default=10.0,
        help="Minimum előrejelzési idő s-ben (alap: 10.0)",
    )
    watch_p.add_argument(
        "--max-lead-s",
        type=float,
        default=180.0,
        help="Maximum előrejelzési idő s-ben (alap: 180.0)",
    )
    watch_p.add_argument(
        "--cooldown-s",
        type=float,
        default=90.0,
        help="Riasztási cooldown idő s-ben (alap: 90.0)",
    )
    watch_p.add_argument(
        "--min-moon-el",
        type=float,
        default=5.0,
        help="Minimum holdmagasság fokban (alap: 5.0)",
    )
    watch_p.add_argument(
        "--margin-deg", type=float, default=0.15, help="Szög-margó fokban (alap: 0.15)"
    )
    watch_p.add_argument(
        "--max-range-km",
        type=float,
        default=120.0,
        help="Maximum keresési távolság km-ben (alap: 120.0)",
    )
    watch_p.add_argument(
        "--max-iterations", type=int, default=None, help="Oopcionális ciklusszám-limit"
    )

    # 3. check
    check_p = subparsers.add_parser(
        "check", help="Adott pozíció ellenőrzése Hold-láthatóságra és áthaladásokra"
    )
    _add_observer_args(check_p)
    check_p.add_argument(
        "--start",
        type=str,
        required=True,
        help="Időablak kezdete (ISO-8601 vagy epoch s)",
    )
    check_p.add_argument(
        "--end", type=str, required=True, help="Időablak vége (ISO-8601 vagy epoch s)"
    )
    check_p.add_argument(
        "--step-s",
        type=float,
        default=3.0,
        help="Mintavételi lépésköz s-ben (alap: 3.0)",
    )
    check_p.add_argument(
        "--min-moon-el",
        type=float,
        default=5.0,
        help="Minimum holdmagasság fokban (alap: 5.0)",
    )
    check_p.add_argument(
        "--margin-deg", type=float, default=0.25, help="Szög-margó fokban (alap: 0.25)"
    )
    check_p.add_argument(
        "--near-miss-deg",
        type=float,
        default=1.5,
        help="Majdnem-találat plusz sáv fokban (alap: 1.5)",
    )
    check_p.add_argument(
        "--max-range-km",
        type=float,
        default=120.0,
        help="Maximum keresési távolság km-ben (alap: 120.0)",
    )
    check_p.add_argument(
        "--planned", action="store_true", help="Menetrend/útvonal-sablonok bevonása"
    )
    check_p.add_argument(
        "--live", action="store_true", help="Élő repülőgép-forrás bevonása"
    )

    return parser


def _format_alert_human(alert: TransitAlert) -> str:
    tag = "FRISSÍTÉS" if alert.is_update else "RIASZTÁS"
    call_part = f" ({alert.callsign})" if alert.callsign else ""
    return (
        f"[{tag}] {alert.flight_id}{call_part} | T-{alert.lead_time_s:.1f}s "
        f"({format_utc_iso(alert.ts_best)}) | az={alert.az_deg:.1f}° el={alert.el_deg:.1f}° | "
        f"sep={alert.min_sep_deg:.3f}° | d={alert.slant_range_km:.1f}km | "
        f"gép={alert.aircraft_ang_diam_deg:.3f}° | pont={alert.quality_score:.1f}"
    )


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(
    argv: Sequence[str] | None = None,
    providers: CliProviders | None = None,
) -> int:
    """CLI belépési pont; visszatérési kód: 0 sikeres futásnál."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    observer = GeoPoint(lat_deg=args.lat, lon_deg=args.lon, alt_m=args.alt)

    with LunarTransitStorage(db_path=args.db) as storage:
        active_providers = (
            providers if providers is not None else build_default_providers(storage)
        )

        if args.command == "plan":
            start_ts = parse_timestamp_utc(args.start)
            end_ts = parse_timestamp_utc(args.end)
            report = plan_transits(
                center=observer,
                radius_km=args.radius_km,
                window_start_utc=start_ts,
                window_end_utc=end_ts,
                moon_provider=active_providers.moon_provider,
                schedule_provider=active_providers.schedule_provider,
                grid_step_m=args.grid_step_m,
                min_moon_el_deg=args.min_moon_el,
                min_illumination=args.min_illum,
                margin_deg=args.margin_deg,
            )
            if args.json:
                _emit_json(asdict(report))
            else:
                print(
                    f"Tervezés kész: {len(report.zones)} ajánlott zóna "
                    f"(látható holdállapotok: {report.visible_moon_states})"
                )
                for idx, zone in enumerate(report.zones, start=1):
                    call_part = f" ({zone.callsign})" if zone.callsign else ""
                    print(
                        f"  #{idx} {zone.flight_id}{call_part} | "
                        f"zóna=({zone.center_pos.lat_deg:.5f}, {zone.center_pos.lon_deg:.5f}) "
                        f"r={zone.zone_radius_m:.0f}m | legjobb={format_utc_iso(zone.ts_best)} | "
                        f"az={zone.az_deg:.1f}° el={zone.el_deg:.1f}° | "
                        f"sep={zone.min_sep_deg:.3f}° | gép={zone.aircraft_ang_diam_deg:.3f}° | "
                        f"pont={zone.max_quality_score:.1f}"
                    )
            return 0

        if args.command == "watch":
            wcfg = WatchConfig(
                poll_interval_s=args.poll_s,
                horizon_s=args.horizon_s,
                step_s=args.step_s,
                alert_min_lead_s=args.min_lead_s,
                alert_max_lead_s=args.max_lead_s,
                cooldown_s=args.cooldown_s,
                min_moon_el_deg=args.min_moon_el,
                margin_deg=args.margin_deg,
                max_search_range_m=args.max_range_km * 1000.0,
                max_iterations=args.max_iterations,
            )
            alert_store = SqliteAlertStateStore(
                storage=storage, observer=observer, mode="live"
            )
            emitted_log: list[dict[str, Any]] = []

            def _on_alert(alert: TransitAlert) -> None:
                if args.json:
                    emitted_log.append(asdict(alert))
                else:
                    print(_format_alert_human(alert), flush=True)

            try:
                run_live_watch(
                    observer=observer,
                    moon_provider=active_providers.moon_provider,
                    aircraft_provider=active_providers.aircraft_provider,
                    on_alert=_on_alert,
                    store=alert_store,
                    cfg=wcfg,
                )
            except KeyboardInterrupt:
                if not args.json:
                    print("\nFigyelés leállítva.", flush=True)

            if args.json:
                _emit_json({"alerts": emitted_log})
            return 0

        if args.command == "check":
            start_ts = parse_timestamp_utc(args.start)
            end_ts = parse_timestamp_utc(args.end)
            use_planned = args.planned or (not args.planned and not args.live)
            use_live = args.live

            report = check_site(
                observer=observer,
                window_start_utc=start_ts,
                window_end_utc=end_ts,
                moon_provider=active_providers.moon_provider,
                schedule_provider=active_providers.schedule_provider
                if use_planned
                else None,
                aircraft_provider=active_providers.aircraft_provider
                if use_live
                else None,
                step_s=args.step_s,
                min_moon_el_deg=args.min_moon_el,
                margin_deg=args.margin_deg,
                near_miss_extra_deg=args.near_miss_deg,
                max_range_m=args.max_range_km * 1000.0,
            )
            if args.json:
                _emit_json(asdict(report))
            else:
                max_el_str = (
                    f"{report.max_moon_el_deg:.1f}°"
                    if report.max_moon_el_deg is not None
                    else "n/a"
                )
                print(
                    f"Helyszín ellenőrzés: hold_látható={report.moon_visible} "
                    f"(max_el={max_el_str}) | találatok={len(report.solve_result.hits)} | "
                    f"majdnem_találatok={len(report.solve_result.near_misses)}"
                )
                for idx, cand in enumerate(report.solve_result.hits, start=1):
                    call_part = f" ({cand.callsign})" if cand.callsign else ""
                    print(
                        f"  [TALÁLAT #{idx}] {cand.flight_id}{call_part} | "
                        f"legjobb={format_utc_iso(cand.ts_best)} | "
                        f"az={cand.az_deg:.1f}° el={cand.el_deg:.1f}° | "
                        f"sep={cand.min_sep_deg:.3f}° | d={cand.slant_range_km:.1f}km | "
                        f"gép={cand.aircraft_ang_diam_deg:.3f}° | pont={cand.quality_score:.1f}"
                    )
                for idx, nm in enumerate(report.solve_result.near_misses, start=1):
                    call_part = f" ({nm.callsign})" if nm.callsign else ""
                    print(
                        f"  [KÖZEL #{idx}] {nm.flight_id}{call_part} | "
                        f"legközelebb={format_utc_iso(nm.ts_best)} | "
                        f"sep={nm.min_sep_deg:.3f}° | az={nm.az_deg:.1f}° el={nm.el_deg:.1f}°"
                    )
            return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
