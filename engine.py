from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from models import AircraftState, GeoPoint, MoonState, TransitCandidate
from solver import (
    RecommendedSpotZone,
    SolverConfig,
    SolveResult,
    solve_best_spots,
    solve_for_observer,
)
from trajectory import (
    ScheduledFlightSpec,
    TrajectorySample,
    extrapolate_live_aircraft,
    generate_scheduled_corridor_trajectories,
)

# Típusaliasok a külső adatszolgáltatókhoz és perzisztenciához
MoonSeriesProvider = Callable[[GeoPoint, float, float, float], list[MoonState]]
LiveAircraftProvider = Callable[[GeoPoint, float], list[AircraftState]]
ScheduleProvider = Callable[[float, float], list[ScheduledFlightSpec]]
AlertCallback = Callable[["TransitAlert"], None]


@dataclass(frozen=True)
class WatchConfig:
    """Élő riasztó állapotgép paraméterei."""

    poll_interval_s: float = 8.0
    horizon_s: float = 180.0
    step_s: float = 1.0
    alert_min_lead_s: float = 10.0
    alert_max_lead_s: float = 180.0
    cooldown_s: float = 90.0
    min_ts_delta_s: float = 8.0
    min_sep_delta_deg: float = 0.15
    max_aircraft_age_s: float = 30.0
    min_ground_speed_mps: float = 20.0
    max_search_range_m: float = 120_000.0
    min_moon_el_deg: float = 5.0
    margin_deg: float = 0.15
    max_iterations: int | None = None


@dataclass(frozen=True)
class TransitAlert:
    """Kiadott vagy frissített élő riasztás."""

    alert_key: str
    flight_id: str
    callsign: str | None
    lead_time_s: float
    ts_best: float
    min_sep_deg: float
    slant_range_km: float
    aircraft_ang_diam_deg: float
    moon_radius_deg: float
    az_deg: float
    el_deg: float
    crossing_duration_s: float
    quality_score: float
    is_update: bool
    emitted_at_utc: float


@dataclass(frozen=True)
class PlanReport:
    """Előre tervező mód ('plan') kimenete."""

    center: GeoPoint
    radius_km: float
    window_start_utc: float
    window_end_utc: float
    visible_moon_states: int
    zones: list[RecommendedSpotZone]


@dataclass(frozen=True)
class SiteCheckReport:
    """Helyszín-ellenőrző mód ('check') kimenete."""

    observer: GeoPoint
    window_start_utc: float
    window_end_utc: float
    moon_visible: bool
    max_moon_el_deg: float | None
    solve_result: SolveResult


class AlertStateStore:
    """Memóriabeli (és SQLite-tal könnyen helyettesíthető) riasztási állapot-tároló."""

    def __init__(self) -> None:
        self._last_by_flight: dict[str, TransitAlert] = {}

    def get_last(self, flight_id: str) -> TransitAlert | None:
        return self._last_by_flight.get(flight_id)

    def record(self, alert: TransitAlert) -> None:
        self._last_by_flight[alert.flight_id] = alert


def should_emit_alert(
    candidate: TransitCandidate,
    now_utc: float,
    previous: TransitAlert | None,
    cfg: WatchConfig,
) -> tuple[bool, bool]:
    """Visszaadja: (ki_kell_e_adni, frissites_e)."""
    lead_s = candidate.ts_best - now_utc
    if lead_s < cfg.alert_min_lead_s or lead_s > cfg.alert_max_lead_s:
        return False, False

    if previous is None:
        return True, False

    elapsed_since_prev = now_utc - previous.emitted_at_utc
    ts_shifted = abs(candidate.ts_best - previous.ts_best) > cfg.min_ts_delta_s
    sep_shifted = (
        abs(candidate.min_sep_deg - previous.min_sep_deg) > cfg.min_sep_delta_deg
    )

    if elapsed_since_prev >= cfg.cooldown_s:
        return True, True
    if ts_shifted or sep_shifted:
        return True, True

    return False, False


def _build_live_trajectories(
    aircraft_states: list[AircraftState],
    now_utc: float,
    horizon_end_utc: float,
    cfg: WatchConfig,
) -> dict[str, list[TrajectorySample]]:
    """Kiszűri a friss, mozgó gépeket és legenerálja az extrapolált pályáikat."""
    trajectories: dict[str, list[TrajectorySample]] = {}

    for state in aircraft_states:
        age_s = now_utc - state.ts_utc
        if age_s > cfg.max_aircraft_age_s:
            continue
        if state.ground_speed_mps < cfg.min_ground_speed_mps:
            continue

        samples = extrapolate_live_aircraft(
            state=state,
            horizon_end_utc=horizon_end_utc,
            step_s=cfg.step_s,
            min_ground_speed_mps=cfg.min_ground_speed_mps,
        )
        if not samples:
            continue

        label = (
            state.callsign.strip()
            if state.callsign and state.callsign.strip()
            else state.icao24
        )
        key = f"{state.icao24}@{label}"
        trajectories[key] = samples

    return trajectories


def step_live_watch(
    observer: GeoPoint,
    now_utc: float,
    moon_provider: MoonSeriesProvider,
    aircraft_provider: LiveAircraftProvider,
    store: AlertStateStore,
    on_alert: AlertCallback,
    cfg: WatchConfig | None = None,
) -> list[TransitAlert]:
    """Egyetlen élő figyelési ciklust hajt végre (tesztelhető fix `now_utc`-val is)."""
    wcfg = cfg if cfg is not None else WatchConfig()
    horizon_end_utc = now_utc + max(wcfg.step_s, wcfg.horizon_s)

    moon_series = moon_provider(observer, now_utc, horizon_end_utc, wcfg.step_s)
    if not moon_series:
        return []

    max_moon_el = max(m.el_deg for m in moon_series)
    if max_moon_el <= wcfg.min_moon_el_deg:
        return []

    aircraft_states = aircraft_provider(observer, wcfg.max_search_range_m)
    trajectories = _build_live_trajectories(
        aircraft_states=aircraft_states,
        now_utc=now_utc,
        horizon_end_utc=horizon_end_utc,
        cfg=wcfg,
    )
    if not trajectories:
        return []

    solver_cfg = SolverConfig(
        mode="live",
        min_moon_el_deg=wcfg.min_moon_el_deg,
        max_range_m=wcfg.max_search_range_m,
        margin_deg=wcfg.margin_deg,
        near_miss_extra_deg=0.0,
    )
    result = solve_for_observer(
        observer=observer,
        moon_series=moon_series,
        trajectories=trajectories,
        config=solver_cfg,
    )

    emitted_alerts: list[TransitAlert] = []
    for cand in result.hits:
        prev = store.get_last(cand.flight_id)
        emit, is_update = should_emit_alert(
            candidate=cand,
            now_utc=now_utc,
            previous=prev,
            cfg=wcfg,
        )
        if not emit:
            continue

        lead_s = round(max(0.0, cand.ts_best - now_utc), 1)
        alert_key = f"{cand.flight_id}:{int(round(cand.ts_best // 15.0))}"
        alert = TransitAlert(
            alert_key=alert_key,
            flight_id=cand.flight_id,
            callsign=cand.callsign,
            lead_time_s=lead_s,
            ts_best=cand.ts_best,
            min_sep_deg=cand.min_sep_deg,
            slant_range_km=cand.slant_range_km,
            aircraft_ang_diam_deg=cand.aircraft_ang_diam_deg,
            moon_radius_deg=cand.moon_radius_deg,
            az_deg=cand.az_deg,
            el_deg=cand.el_deg,
            crossing_duration_s=cand.crossing_duration_s,
            quality_score=cand.quality_score,
            is_update=is_update,
            emitted_at_utc=now_utc,
        )
        store.record(alert)
        on_alert(alert)
        emitted_alerts.append(alert)

    return emitted_alerts


def run_live_watch(
    observer: GeoPoint,
    moon_provider: MoonSeriesProvider,
    aircraft_provider: LiveAircraftProvider,
    on_alert: AlertCallback,
    store: AlertStateStore | None = None,
    cfg: WatchConfig | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
) -> None:
    """Folyamatos élő riasztó hurok időköz-kompenzált várakozással."""
    wcfg = cfg if cfg is not None else WatchConfig()
    active_store = store if store is not None else AlertStateStore()

    iteration = 0
    while True:
        if wcfg.max_iterations is not None and iteration >= wcfg.max_iterations:
            break

        cycle_start = clock_fn()
        moon_series = moon_provider(
            observer,
            cycle_start,
            cycle_start + max(wcfg.step_s, wcfg.horizon_s),
            wcfg.step_s,
        )
        moon_low = (not moon_series) or (
            max(m.el_deg for m in moon_series) <= wcfg.min_moon_el_deg
        )

        step_live_watch(
            observer=observer,
            now_utc=cycle_start,
            moon_provider=lambda _obs, _s, _e, _st, ms=moon_series: ms,
            aircraft_provider=aircraft_provider,
            store=active_store,
            on_alert=on_alert,
            cfg=wcfg,
        )

        iteration += 1
        if wcfg.max_iterations is not None and iteration >= wcfg.max_iterations:
            break

        elapsed = max(0.0, clock_fn() - cycle_start)
        target_sleep = (
            max(wcfg.poll_interval_s, 30.0) if moon_low else wcfg.poll_interval_s
        )
        sleep_s = max(0.25, target_sleep - elapsed)
        sleep_fn(sleep_s)


def plan_transits(
    center: GeoPoint,
    radius_km: float,
    window_start_utc: float,
    window_end_utc: float,
    moon_provider: MoonSeriesProvider,
    schedule_provider: ScheduleProvider,
    grid_step_m: float = 500.0,
    coarse_moon_step_s: float = 15.0,
    traj_step_s: float = 5.0,
    min_moon_el_deg: float = 8.0,
    min_illumination: float = 0.0,
    margin_deg: float = 0.40,
) -> PlanReport:
    """Előre tervező mód: menetrend + útvonal-folyosók alapján ajánlott zónákat és időablakokat keres."""
    raw_moon = moon_provider(
        center, window_start_utc, window_end_utc, coarse_moon_step_s
    )
    visible_moon = [
        m
        for m in raw_moon
        if m.el_deg > min_moon_el_deg and m.illumination >= min_illumination
    ]

    if not visible_moon:
        return PlanReport(
            center=center,
            radius_km=radius_km,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            visible_moon_states=0,
            zones=[],
        )

    flight_specs = schedule_provider(window_start_utc, window_end_utc)
    combined_trajectories: dict[str, list[TrajectorySample]] = {}
    for spec in flight_specs:
        generated = generate_scheduled_corridor_trajectories(
            spec=spec,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            sample_step_s=traj_step_s,
        )
        combined_trajectories.update(generated)

    solver_cfg = SolverConfig(
        mode="planned",
        min_moon_el_deg=min_moon_el_deg,
        max_range_m=max(120_000.0, radius_km * 1000.0 + 90_000.0),
        margin_deg=margin_deg,
        near_miss_extra_deg=0.0,
    )
    zones = solve_best_spots(
        center=center,
        radius_km=radius_km,
        moon_series=visible_moon,
        trajectories=combined_trajectories,
        grid_step_m=grid_step_m,
        config=solver_cfg,
    )

    return PlanReport(
        center=center,
        radius_km=radius_km,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        visible_moon_states=len(visible_moon),
        zones=zones,
    )


def check_site(
    observer: GeoPoint,
    window_start_utc: float,
    window_end_utc: float,
    moon_provider: MoonSeriesProvider,
    schedule_provider: ScheduleProvider | None = None,
    aircraft_provider: LiveAircraftProvider | None = None,
    now_utc: float | None = None,
    step_s: float = 3.0,
    min_moon_el_deg: float = 5.0,
    margin_deg: float = 0.25,
    near_miss_extra_deg: float = 1.5,
    max_range_m: float = 120_000.0,
) -> SiteCheckReport:
    """Helyszín-ellenőrző mód: adott pozícióból vizsgálja a Hold láthatóságát és a várható áthaladásokat."""
    moon_series = moon_provider(observer, window_start_utc, window_end_utc, step_s)
    max_el = max((m.el_deg for m in moon_series), default=None)
    moon_visible = max_el is not None and max_el > min_moon_el_deg

    if not moon_visible:
        return SiteCheckReport(
            observer=observer,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            moon_visible=False,
            max_moon_el_deg=max_el,
            solve_result=SolveResult(hits=[], near_misses=[]),
        )

    trajectories: dict[str, list[TrajectorySample]] = {}

    if schedule_provider is not None:
        for spec in schedule_provider(window_start_utc, window_end_utc):
            trajectories.update(
                generate_scheduled_corridor_trajectories(
                    spec=spec,
                    window_start_utc=window_start_utc,
                    window_end_utc=window_end_utc,
                    sample_step_s=step_s,
                )
            )

    if aircraft_provider is not None:
        ref_now = now_utc if now_utc is not None else window_start_utc
        live_horizon = max(window_end_utc, ref_now + 180.0)
        live_states = aircraft_provider(observer, max_range_m)
        live_cfg = WatchConfig(
            step_s=step_s, horizon_s=max(1.0, live_horizon - ref_now)
        )
        trajectories.update(
            _build_live_trajectories(
                aircraft_states=live_states,
                now_utc=ref_now,
                horizon_end_utc=live_horizon,
                cfg=live_cfg,
            )
        )

    solver_cfg = SolverConfig(
        mode="site_check",
        min_moon_el_deg=min_moon_el_deg,
        max_range_m=max_range_m,
        margin_deg=margin_deg,
        near_miss_extra_deg=near_miss_extra_deg,
    )
    result = solve_for_observer(
        observer=observer,
        moon_series=moon_series,
        trajectories=trajectories,
        config=solver_cfg,
    )

    return SiteCheckReport(
        observer=observer,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        moon_visible=True,
        max_moon_el_deg=max_el,
        solve_result=result,
    )
