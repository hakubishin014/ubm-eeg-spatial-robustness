"""Mandatory P3 common GPU stage runner enforcing CU guards, stage caps,
reservation logs, active watchdog, shard manifest integrity, P3-1/P3-4 gates, and HOLD locks.

Resolves adversarial_p2.md M-1, M-6, M-7, m-2 AND Pre-GPU Gates G-1, G-2, G-3:
- Single entrypoint `run_gpu_stage(...)` for all P3 GPU scripts (no `allow_hold_override`
  argument exists).
- [G-1] `dry_run=True` enforces all budget/cap/stop-work/hard-cap/shard guards without
  mutating `cu_ledger.csv` or `cu_reservations.jsonl`, masks `CUDA_VISIBLE_DEVICES=""`,
  asserts `torch.cuda.is_available()` is False, and never executes `stage_fn`.
- [G-1] Self-propelled background `SessionWatchdog` monitors both wall-clock limit and
  progress heartbeats, supports `faulthandler`/hard-exit on hang, and guarantees
  interruption logging (`TIMED_OUT`/`ABORTED`) + provisional elapsed-time ledger entry
  on timeout or abnormal exit.
- [G-1] Repo-wide AST checker (`find_direct_cu_guard_violations`) prohibits direct or
  aliased calls to `enforce_cu_budget` and `append_cu_ledger` across `src/`, `scripts/`,
  and `notebooks/`.
- [G-2] Enforces `l4_1batch_smoke_max_cu` (0.1 CU) strictly on `p3_1_subcohort_calibration`,
  tracks cumulative `1.5 CU` contingency reserve consumption and per-stage cumulative CU,
  reconciles `est_cu` against `minutes * rate` and `colab_cu_remaining_before/after`
  (>25% discrepancy -> `RECONCILE_REQUIRED`), and codifies the P3-1 1.25x re-derivation
  reduction engine and P3-4 unlock gate.
- [G-3] `validate_shard_manifest` recomputes live file SHA-256 on disk, verifies exact
  318-ID set equality against `subject_folds_seed42.json::per_subject_counts`, checks
  per-run and per-subject window counts (4,450 total), asserts excluded subjects
  (sub-088/092/100) are absent, and enforces all-False `bad_channel_mask` content.
"""

from __future__ import annotations

import ast
import datetime as _dt
import faulthandler
import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_experiment_config  # noqa: E402
from src.data.shard_builder import compute_file_sha256  # noqa: E402
from src.smoke_test_l4 import (  # noqa: E402
    CU_HARD_CAP,
    CU_STOP_WORK,
    DEFAULT_L4_CU_PER_HOUR,
    DEFAULT_LEDGER,
    append_cu_ledger,
    enforce_cu_budget,
)

DEFAULT_CONFIG_PATH = Path("configs/exp_matrix.yaml")
DEFAULT_RESERVATIONS_PATH = Path("runs/cu_reservations.jsonl")
DEFAULT_SHARD_MANIFEST_PATH = Path("runs/shards/shard_manifest.json")

CU_DISCREPANCY_TOLERANCE = 0.25
SMOKE_ALLOWED_STAGE_ID = "p3_1_subcohort_calibration"
P3_4_STAGE_ID = "p3_4_optional_task4_replication"

RESOLVED_RESERVATION_EVENTS = frozenset({"CLOSED", "RECONCILED"})
SESSION_STOP_EVENTS = frozenset({"TIMED_OUT", "ABORTED", "STOPPED", "RESTARTED"})
DEFAULT_MAX_CONCURRENT_SESSIONS = 1
DEFAULT_MAX_SESSION_STOPS = 4
FORBIDDEN_DIRECT_CU_SYMBOLS = frozenset({"enforce_cu_budget", "append_cu_ledger"})
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class CUStopWorkError(RuntimeError):
    """Raised when projected CU reaches >= 14.0 CU without explicit repro_only authorization."""


class CUHardCapError(RuntimeError):
    """Raised unconditionally when projected CU reaches >= 16.0 CU."""


class CUStageBudgetError(ValueError):
    """Raised when planned_est_cu violates stage ceiling, smoke cap, contingency cap, or VM overhead floor."""


class P34GateLockedError(CUStageBudgetError):
    """Raised when attempting P3-4 without satisfying all P3-4 unlock gate criteria."""


class DryRunGPUAccessError(RuntimeError):
    """Raised when CUDA is reported available during a dry_run invocation."""


class OrphanReservationError(RuntimeError):
    """Raised when an unreconciled OPEN/TIMED_OUT/ABORTED/RECONCILE_REQUIRED reservation exists."""


class SessionGuardError(RuntimeError):
    """Raised when concurrent-session or session stop/restart limits are violated."""


class SessionWatchdogTimeoutError(TimeoutError):
    """Raised when a GPU session exceeds its wall-clock or progress-stall watchdog cap."""


class ShardManifestError(ValueError):
    """Raised when pre-GPU shard manifest fails count, ID-set, window, SHA-256, or bad-mask checks."""


def get_cu_budget_status(
    ledger_path: Path = DEFAULT_LEDGER,
    planned_est_cu: float = 0.0,
) -> Dict[str, Any]:
    """Common-runner facade for read-only CU ledger status checks."""
    return enforce_cu_budget(ledger_path, planned_est_cu=planned_est_cu)


def compute_max_session_minutes(
    planned_est_cu: float,
    *,
    cu_rate_per_hour: float = DEFAULT_L4_CU_PER_HOUR,
    hard_cap_minutes: Optional[float] = None,
) -> float:
    """Derive wall-clock session watchdog cap (minutes) directly from planned_est_cu."""
    if planned_est_cu <= 0.0:
        raise ValueError(f"planned_est_cu must be > 0 for watchdog calculation, got {planned_est_cu}.")
    if cu_rate_per_hour <= 0.0:
        raise ValueError(f"cu_rate_per_hour must be > 0, got {cu_rate_per_hour}.")
    derived = (planned_est_cu / cu_rate_per_hour) * 60.0
    if hard_cap_minutes is not None:
        return min(float(hard_cap_minutes), derived)
    return derived


class SessionWatchdog:
    """Self-propelled wall-clock + progress-stall watchdog preventing hung GPU sessions from draining CU."""

    def __init__(
        self,
        max_session_minutes: float,
        *,
        start_monotonic: Optional[float] = None,
        progress_timeout_seconds: Optional[float] = None,
        poll_interval_seconds: float = 0.5,
        on_timeout: Optional[Callable[[Dict[str, Any]], None]] = None,
        hard_exit_on_timeout: bool = False,
        exit_fn: Optional[Callable[[int], None]] = None,
        enable_faulthandler_timeout: bool = False,
    ) -> None:
        if max_session_minutes <= 0.0:
            raise ValueError(f"max_session_minutes must be > 0, got {max_session_minutes}.")
        if progress_timeout_seconds is not None and progress_timeout_seconds <= 0.0:
            raise ValueError(f"progress_timeout_seconds must be > 0, got {progress_timeout_seconds}.")
        if poll_interval_seconds <= 0.0:
            raise ValueError(f"poll_interval_seconds must be > 0, got {poll_interval_seconds}.")

        self.max_session_minutes = float(max_session_minutes)
        self.start_monotonic = time.monotonic() if start_monotonic is None else float(start_monotonic)
        self.progress_timeout_seconds = (
            None if progress_timeout_seconds is None else float(progress_timeout_seconds)
        )
        self.poll_interval_seconds = float(poll_interval_seconds)
        self._on_timeout = on_timeout
        self.hard_exit_on_timeout = bool(hard_exit_on_timeout)
        self._exit_fn = exit_fn if exit_fn is not None else os._exit
        self.enable_faulthandler_timeout = bool(enable_faulthandler_timeout)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_heartbeat_monotonic = self.start_monotonic
        self.progress_log: List[Dict[str, Any]] = []
        self.timed_out = False
        self.timeout_reason: Optional[str] = None
        self.timeout_info: Optional[Dict[str, Any]] = None

    def elapsed_minutes(self, now_monotonic: Optional[float] = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        return max(0.0, (now - self.start_monotonic) / 60.0)

    def _trigger_timeout(self, reason: str, elapsed_min: float, stall_sec: float) -> None:
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
        info: Dict[str, Any] = {}
        with self._lock:
            if self.timed_out:
                return
            self.timed_out = True
            self.timeout_reason = reason
            info = {
                "reason": reason,
                "elapsed_minutes": round(elapsed_min, 6),
                "max_session_minutes": round(self.max_session_minutes, 6),
                "stall_seconds": round(stall_sec, 6),
                "last_heartbeat": self.progress_log[-1] if self.progress_log else None,
            }
            self.timeout_info = info
            callback = self._on_timeout

        if callback is not None:
            try:
                callback(info)
            except Exception:
                pass
        if self.hard_exit_on_timeout:
            self._exit_fn(124)

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_seconds):
            now = time.monotonic()
            elapsed = self.elapsed_minutes(now_monotonic=now)
            with self._lock:
                stall_sec = max(0.0, now - self.last_heartbeat_monotonic)
            if elapsed > self.max_session_minutes:
                self._trigger_timeout("wall_clock_timeout", elapsed, stall_sec)
                return
            if self.progress_timeout_seconds is not None and stall_sec > self.progress_timeout_seconds:
                self._trigger_timeout("progress_stall_timeout", elapsed, stall_sec)
                return

    def start(self) -> "SessionWatchdog":
        """Start the active background daemon watchdog monitor."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        if self.enable_faulthandler_timeout:
            faulthandler.dump_traceback_later(
                max(1.0, self.max_session_minutes * 60.0),
                exit=self.hard_exit_on_timeout,
            )
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="p3-session-watchdog",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the active background daemon watchdog cleanly."""
        self._stop_event.set()
        if self.enable_faulthandler_timeout:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def heartbeat(
        self,
        progress_info: Optional[str] = None,
        *,
        now_monotonic: Optional[float] = None,
    ) -> float:
        """Record stage progress heartbeat and verify wall-clock budget."""
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        elapsed = self.elapsed_minutes(now_monotonic=now)
        with self._lock:
            self.last_heartbeat_monotonic = now
            self.progress_log.append(
                {
                    "elapsed_minutes": round(elapsed, 6),
                    "progress": progress_info or "heartbeat",
                }
            )
            if len(self.progress_log) > 100:
                self.progress_log = self.progress_log[-100:]
        return self.check(now_monotonic=now)

    def check(self, now_monotonic: Optional[float] = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        elapsed = self.elapsed_minutes(now_monotonic=now)
        with self._lock:
            already_timed_out = self.timed_out
            reason = self.timeout_reason
            stall_sec = max(0.0, now - self.last_heartbeat_monotonic)

        if already_timed_out:
            raise SessionWatchdogTimeoutError(
                f"SESSION_WATCHDOG_TIMEOUT ({reason}): elapsed={elapsed:.3f} min, "
                f"max_session_minutes={self.max_session_minutes:.3f} min, stall={stall_sec:.3f} s."
            )
        if elapsed > self.max_session_minutes:
            self._trigger_timeout("wall_clock_timeout", elapsed, stall_sec)
            raise SessionWatchdogTimeoutError(
                f"SESSION_WATCHDOG_TIMEOUT (wall_clock_timeout): elapsed={elapsed:.3f} min exceeded "
                f"max_session_minutes={self.max_session_minutes:.3f} min."
            )
        if self.progress_timeout_seconds is not None and stall_sec > self.progress_timeout_seconds:
            self._trigger_timeout("progress_stall_timeout", elapsed, stall_sec)
            raise SessionWatchdogTimeoutError(
                f"SESSION_WATCHDOG_TIMEOUT (progress_stall_timeout): stall={stall_sec:.3f} s exceeded "
                f"progress_timeout_seconds={self.progress_timeout_seconds:.3f} s."
            )
        return elapsed


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _read_reservation_records(reservations_path: Path) -> List[Dict[str, Any]]:
    if not reservations_path.exists():
        return []
    records: List[Dict[str, Any]] = []
    for line_no, raw in enumerate(reservations_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt JSONL at {reservations_path}:{line_no}: {exc}") from exc
    return records


def list_open_reservations(reservations_path: Path) -> List[Dict[str, Any]]:
    """Return all reservations whose latest event is not CLOSED/RECONCILED (OPEN/TIMED_OUT/ABORTED/RECONCILE_REQUIRED)."""
    records = _read_reservation_records(reservations_path)
    state_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        rid = str(rec.get("reservation_id", "")).strip()
        if not rid:
            continue
        ev = str(rec.get("event", "")).upper()
        entry = state_by_id.setdefault(
            rid,
            {
                "reservation_id": rid,
                "latest_event": ev,
                "open_record": None,
                "provisional_logged_cu": 0.0,
            },
        )
        entry["latest_event"] = ev
        if ev == "OPEN":
            entry["open_record"] = rec
            entry["stage_id"] = rec.get("stage_id")
            entry["planned_est_cu"] = rec.get("planned_est_cu", 0.0)
            entry["colab_cu_remaining_before"] = rec.get("colab_cu_remaining_before")
        if rec.get("provisional_logged_cu") is not None:
            entry["provisional_logged_cu"] = max(
                float(entry["provisional_logged_cu"]),
                float(rec["provisional_logged_cu"]),
            )
        entry["latest_record"] = rec

    return [
        entry
        for entry in state_by_id.values()
        if entry["latest_event"] not in RESOLVED_RESERVATION_EVENTS
    ]


def compute_cumulative_contingency_used(reservations_path: Path) -> float:
    """Sum cumulative contingency_reallocation_cu across all OPEN reservations (G-2)."""
    total = 0.0
    for rec in _read_reservation_records(reservations_path):
        if str(rec.get("event", "")).upper() == "OPEN":
            total += float(rec.get("contingency_reallocation_cu", 0.0))
    return round(total, 6)


def compute_cumulative_stage_cu(reservations_path: Path, stage_id: str) -> Dict[str, float]:
    """Compute cumulative spent CU and allocated contingency for a specific stage_id."""
    records = _read_reservation_records(reservations_path)
    by_id: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        rid = str(rec.get("reservation_id", "")).strip()
        if not rid:
            continue
        ev = str(rec.get("event", "")).upper()
        if ev == "OPEN":
            if rec.get("stage_id") == stage_id:
                by_id[rid] = {
                    "planned_est_cu": float(rec.get("planned_est_cu", 0.0)),
                    "contingency_reallocation_cu": float(rec.get("contingency_reallocation_cu", 0.0)),
                    "spent_cu": None,
                }
        elif rid in by_id:
            if rec.get("actual_est_cu") is not None:
                by_id[rid]["spent_cu"] = float(rec["actual_est_cu"])

    spent_total = sum(
        v["planned_est_cu"] if v["spent_cu"] is None else v["spent_cu"]
        for v in by_id.values()
    )
    contingency_total = sum(v["contingency_reallocation_cu"] for v in by_id.values())
    return {
        "spent_cu": round(spent_total, 6),
        "allocated_contingency_cu": round(contingency_total, 6),
    }


def assert_no_orphan_reservations(reservations_path: Path) -> None:
    """Block starting any new GPU stage while any OPEN/TIMED_OUT/ABORTED/RECONCILE_REQUIRED reservation exists."""
    orphans = list_open_reservations(reservations_path)
    if orphans:
        summary = [f"{o['reservation_id']}({o['latest_event']})" for o in orphans]
        raise OrphanReservationError(
            f"ORPHAN_OR_UNRECONCILED_CU_RESERVATIONS ({len(orphans)}): {summary}. "
            "Reconcile actual Colab remaining-CU delta via reconcile_cu_reservation() before launching new GPU work."
        )


def count_active_sessions(reservations_path: Path) -> int:
    """Count reservations whose latest event is currently OPEN."""
    records = _read_reservation_records(reservations_path)
    latest_by_id: Dict[str, str] = {}
    for rec in records:
        rid = str(rec.get("reservation_id", "")).strip()
        if not rid:
            continue
        latest_by_id[rid] = str(rec.get("event", "")).upper()
    return sum(1 for ev in latest_by_id.values() if ev == "OPEN")


def count_session_stops(
    reservations_path: Path,
    *,
    stage_id: Optional[str] = None,
) -> int:
    """Count stop/abort/timeout/restart events recorded in reservations JSONL."""
    records = _read_reservation_records(reservations_path)
    stage_by_id: Dict[str, str] = {}
    if stage_id is not None:
        for rec in records:
            if str(rec.get("event", "")).upper() == "OPEN":
                rid = str(rec.get("reservation_id", "")).strip()
                if rid and rec.get("stage_id") is not None:
                    stage_by_id[rid] = str(rec["stage_id"])

    count = 0
    for rec in records:
        ev = str(rec.get("event", "")).upper()
        if ev not in SESSION_STOP_EVENTS:
            continue
        if stage_id is not None:
            rid = str(rec.get("reservation_id", "")).strip()
            rec_stage = rec.get("stage_id")
            resolved_stage = str(rec_stage) if rec_stage is not None else stage_by_id.get(rid)
            if resolved_stage != stage_id:
                continue
        count += 1
    return count


def assert_session_guards(
    reservations_path: Path,
    *,
    max_concurrent_sessions: int = DEFAULT_MAX_CONCURRENT_SESSIONS,
    max_session_stops: int = DEFAULT_MAX_SESSION_STOPS,
    active_sessions: Optional[int] = None,
    stage_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Enforce max concurrent Colab sessions and max stop/abort/restart count."""
    if int(max_concurrent_sessions) < 1:
        raise SessionGuardError(
            f"INVALID_MAX_CONCURRENT_SESSIONS: {max_concurrent_sessions} (must be >= 1)."
        )
    if int(max_session_stops) < 0:
        raise SessionGuardError(
            f"INVALID_MAX_SESSION_STOPS: {max_session_stops} (must be >= 0)."
        )

    ledger_active = count_active_sessions(reservations_path)
    reported_active = 0 if active_sessions is None else int(active_sessions)
    if reported_active < 0:
        raise SessionGuardError(
            f"INVALID_ACTIVE_SESSIONS: {reported_active} (must be >= 0)."
        )
    effective_active = max(ledger_active, reported_active)
    if effective_active >= int(max_concurrent_sessions):
        raise SessionGuardError(
            f"MAX_CONCURRENT_SESSIONS_EXCEEDED: active_sessions={effective_active} "
            f">= max_concurrent_sessions={int(max_concurrent_sessions)} "
            f"(ledger_open={ledger_active}, reported={reported_active})."
        )

    stop_count = count_session_stops(reservations_path, stage_id=stage_id)
    if stop_count >= int(max_session_stops):
        raise SessionGuardError(
            f"MAX_SESSION_STOPS_EXCEEDED: session_stops={stop_count} "
            f">= max_session_stops={int(max_session_stops)}. GPU execution blocked."
        )

    return {
        "max_concurrent_sessions": int(max_concurrent_sessions),
        "max_session_stops": int(max_session_stops),
        "active_sessions": effective_active,
        "session_stops": stop_count,
        "remaining_stops": int(max_session_stops) - stop_count,
    }


def open_cu_reservation(
    reservations_path: Path,
    *,
    stage_id: str,
    planned_est_cu: float,
    max_session_minutes: float,
    contingency_reallocation_cu: float = 0.0,
    colab_cu_remaining_before: Optional[float] = None,
) -> str:
    """Append an OPEN reservation entry before launching a GPU stage."""
    rid = f"res_{uuid.uuid4().hex[:12]}"
    _append_jsonl(
        reservations_path,
        {
            "event": "OPEN",
            "reservation_id": rid,
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "stage_id": stage_id,
            "planned_est_cu": round(float(planned_est_cu), 6),
            "contingency_reallocation_cu": round(float(contingency_reallocation_cu), 6),
            "max_session_minutes": round(float(max_session_minutes), 4),
            "colab_cu_remaining_before": (
                None if colab_cu_remaining_before is None else round(float(colab_cu_remaining_before), 6)
            ),
        },
    )
    return rid


def close_cu_reservation(
    reservations_path: Path,
    *,
    reservation_id: str,
    actual_est_cu: float,
    ledger_cumulative_cu: float,
    event: str = "CLOSED",
    note: str = "",
    colab_cu_remaining_before: Optional[float] = None,
    colab_cu_remaining_after: Optional[float] = None,
    colab_cu_delta: Optional[float] = None,
    expected_cu_from_rate: Optional[float] = None,
    measured_cu_per_hour: Optional[float] = None,
    rate_discrepancy_ratio: Optional[float] = None,
    colab_discrepancy_ratio: Optional[float] = None,
    reconciliation_status: str = "VERIFIED",
    discrepancy_reasons: Optional[List[str]] = None,
    provisional_logged_cu: Optional[float] = None,
) -> None:
    """Append a CLOSED, RECONCILED, TIMED_OUT, ABORTED, or RECONCILE_REQUIRED record."""
    record: Dict[str, Any] = {
        "event": event,
        "reservation_id": reservation_id,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "actual_est_cu": round(float(actual_est_cu), 6),
        "ledger_cumulative_cu": round(float(ledger_cumulative_cu), 6),
        "colab_cu_remaining_before": (
            None if colab_cu_remaining_before is None else round(float(colab_cu_remaining_before), 6)
        ),
        "colab_cu_remaining_after": (
            None if colab_cu_remaining_after is None else round(float(colab_cu_remaining_after), 6)
        ),
        "colab_cu_delta": None if colab_cu_delta is None else round(float(colab_cu_delta), 6),
        "expected_cu_from_rate": (
            None if expected_cu_from_rate is None else round(float(expected_cu_from_rate), 6)
        ),
        "measured_cu_per_hour": (
            None if measured_cu_per_hour is None else round(float(measured_cu_per_hour), 4)
        ),
        "rate_discrepancy_ratio": (
            None if rate_discrepancy_ratio is None else round(float(rate_discrepancy_ratio), 6)
        ),
        "colab_discrepancy_ratio": (
            None if colab_discrepancy_ratio is None else round(float(colab_discrepancy_ratio), 6)
        ),
        "reconciliation_status": reconciliation_status,
        "discrepancy_reasons": list(discrepancy_reasons or []),
        "note": note,
    }
    if provisional_logged_cu is not None:
        record["provisional_logged_cu"] = round(float(provisional_logged_cu), 6)
    _append_jsonl(reservations_path, record)


def reconcile_cu_reservation(
    *,
    reservations_path: Path,
    ledger_path: Path,
    reservation_id: str,
    phase: str,
    gpu: str,
    minutes: float,
    measured_est_cu: float,
    note: str = "manual_colab_delta_reconciliation",
    colab_cu_remaining_before: Optional[float] = None,
    colab_cu_remaining_after: Optional[float] = None,
) -> Dict[str, Any]:
    """Reconcile an unresolved reservation (OPEN/TIMED_OUT/ABORTED/RECONCILE_REQUIRED) without double-counting."""
    orphans = {o["reservation_id"]: o for o in list_open_reservations(reservations_path)}
    if reservation_id not in orphans:
        raise ValueError(f"Reservation {reservation_id!r} is not currently unresolved in {reservations_path}.")
    orphan = orphans[reservation_id]
    already_logged = float(orphan.get("provisional_logged_cu", 0.0))
    before_bal = (
        colab_cu_remaining_before
        if colab_cu_remaining_before is not None
        else orphan.get("colab_cu_remaining_before")
    )
    colab_delta: Optional[float] = None
    measured_rate: Optional[float] = None
    if before_bal is not None and colab_cu_remaining_after is not None:
        colab_delta = round(float(before_bal) - float(colab_cu_remaining_after), 6)
        if minutes > 0.0:
            measured_rate = round(colab_delta / (minutes / 60.0), 4)

    delta_to_append = round(float(measured_est_cu) - already_logged, 6)
    if already_logged > 0.0:
        if delta_to_append > 1e-9:
            payload = json.dumps(
                {
                    "reservation_id": reservation_id,
                    "phase": f"{phase}_delta",
                    "gpu": gpu,
                    "minutes": minutes,
                    "measured_est_cu": measured_est_cu,
                    "already_logged_cu": already_logged,
                    "delta_cu": delta_to_append,
                    "note": note,
                },
                sort_keys=True,
            ).encode("utf-8")
            updated = append_cu_ledger(
                ledger_path=ledger_path,
                phase=f"{phase}_delta",
                gpu=gpu,
                minutes=minutes,
                est_cu=delta_to_append,
                artifact_payload=payload,
            )
        else:
            updated = enforce_cu_budget(ledger_path, planned_est_cu=0.0)
            if delta_to_append < -1e-9:
                note = f"{note} (provisional_overestimate={abs(delta_to_append):.6f} CU; ledger immutable)"
    else:
        payload = json.dumps(
            {
                "reservation_id": reservation_id,
                "phase": phase,
                "gpu": gpu,
                "minutes": minutes,
                "measured_est_cu": measured_est_cu,
                "note": note,
            },
            sort_keys=True,
        ).encode("utf-8")
        updated = append_cu_ledger(
            ledger_path=ledger_path,
            phase=phase,
            gpu=gpu,
            minutes=minutes,
            est_cu=measured_est_cu,
            artifact_payload=payload,
        )

    close_cu_reservation(
        reservations_path,
        reservation_id=reservation_id,
        actual_est_cu=measured_est_cu,
        ledger_cumulative_cu=float(updated["cumulative_cu"]),
        event="RECONCILED",
        note=note,
        colab_cu_remaining_before=before_bal,
        colab_cu_remaining_after=colab_cu_remaining_after,
        colab_cu_delta=colab_delta,
        measured_cu_per_hour=measured_rate,
        reconciliation_status="RECONCILED",
    )
    return updated


def evaluate_p3_1_calibration_and_rederive(
    cfg: Dict[str, Any],
    calibration_metrics: Dict[str, Any],
    *,
    current_cumulative_cu: float,
    p3_1_actual_cu: float,
    p3_2_sessions: int = 4,
    p3_3_sessions: int = 2,
    p3_4_sessions: int = 1,
) -> Dict[str, Any]:
    """Codify P3-1 telemetry validation, budget re-derivation (1.25x trigger), and 4-step reduction plan (G-2)."""
    budget_lock = cfg["cu_budget_lock"]
    cal_req = budget_lock["p3_1_calibration_requirements"]
    required_outputs = list(cal_req["required_outputs"])
    missing_outputs = [k for k in required_outputs if k not in calibration_metrics]
    if missing_outputs:
        raise CUStageBudgetError(f"P3_1_MISSING_REQUIRED_OUTPUTS: {missing_outputs}")

    measured_rate = float(calibration_metrics["measured_cu_per_hour"])
    if measured_rate <= 0.0:
        raise CUStageBudgetError(f"measured_cu_per_hour must be > 0, got {measured_rate}.")

    raw_by_k = calibration_metrics["cu_per_4450w_pass_by_K"]
    if not isinstance(raw_by_k, dict):
        raise CUStageBudgetError("cu_per_4450w_pass_by_K must be a dict keyed by K in {64, 32, 16, 8}.")
    cu_by_k: Dict[int, float] = {}
    for k in (64, 32, 16, 8):
        val = raw_by_k.get(k, raw_by_k.get(str(k)))
        if val is None or float(val) <= 0.0:
            raise CUStageBudgetError(f"Missing or non-positive cu_per_4450w_pass_by_K for K={k}.")
        cu_by_k[k] = float(val)

    bs_diff = float(calibration_metrics["batch_size_16_vs_32_max_abs_diff"])
    bs_tol = float(cfg["p3_runner_contract"]["gpu_determinism"]["batch_size_parity_max_abs_diff"])
    bs_parity_ok = bs_diff <= bs_tol

    vm_ovh = float(cfg["p3_runner_contract"].get("vm_boot_overhead_cu_per_session", 0.15))
    # Exact pass decomposition by K derived from exp_matrix.yaml:
    # P3-2 (50): K64=2, K32=16, K16=16, K8=16
    p3_2_cu = 2 * cu_by_k[64] + 16 * (cu_by_k[32] + cu_by_k[16] + cu_by_k[8]) + p3_2_sessions * vm_ovh
    # P3-3 (26): K64=5, K32=7, K16=7, K8=7
    p3_3_cu = 5 * cu_by_k[64] + 7 * (cu_by_k[32] + cu_by_k[16] + cu_by_k[8]) + p3_3_sessions * vm_ovh
    # P3-4 (10): K64=1, K32=3, K16=3, K8=3
    p3_4_cu = 1 * cu_by_k[64] + 3 * (cu_by_k[32] + cu_by_k[16] + cu_by_k[8]) + p3_4_sessions * vm_ovh

    reprojected_active_total_cu = float(p3_1_actual_cu) + p3_2_cu + p3_3_cu + p3_4_cu
    planned_active_total_cu = float(budget_lock["planned_active_total_cu"])
    total_p3_ceiling_cu = float(budget_lock["total_p3_ceiling_cu"])
    multiplier = float(cal_req["rederive_trigger_multiplier"])

    trigger_1_25x = (
        reprojected_active_total_cu > planned_active_total_cu * multiplier
        or reprojected_active_total_cu > total_p3_ceiling_cu
    )

    step_savings_cu: Dict[str, float] = {
        "drop_p3_4_optional_task4_replication": p3_4_cu,
        "drop_standard_1005_post_dropout_car_k": 2 * (cu_by_k[32] + cu_by_k[16] + cu_by_k[8]),
        "reduce_random_seeds_5_to_3": 4 * (cu_by_k[32] + cu_by_k[16] + cu_by_k[8]),
        "shrink_pre_dropout_car_64_leak_ablation_to_motor_drop_only": cu_by_k[32] + cu_by_k[16] + cu_by_k[8],
    }

    applied_reductions: List[str] = []
    cu_saved_total = 0.0
    passes_saved_total = 0
    adjusted_active_cu = reprojected_active_total_cu

    if trigger_1_25x:
        ordered_steps = sorted(budget_lock["reduction_priority_order"], key=lambda s: int(s["rank"]))
        for step in ordered_steps:
            if adjusted_active_cu <= total_p3_ceiling_cu + 1e-9:
                break
            sid = str(step["step_id"])
            saved = float(step_savings_cu.get(sid, float(step["est_cu_saved"])))
            applied_reductions.append(sid)
            cu_saved_total += saved
            passes_saved_total += int(step["passes_saved"])
            adjusted_active_cu = max(0.0, adjusted_active_cu - saved)

    reprojected_post_p3_4_cumulative_cu = float(current_cumulative_cu) + reprojected_active_total_cu
    adjusted_cumulative_cu = float(current_cumulative_cu) + adjusted_active_cu

    return {
        "measured_cu_per_hour": round(measured_rate, 6),
        "cu_per_4450w_pass_by_K": {str(k): round(v, 6) for k, v in cu_by_k.items()},
        "batch_size_16_vs_32_max_abs_diff": bs_diff,
        "batch_size_parity_ok": bs_parity_ok,
        "reprojected_stages_cu": {
            "p3_1_actual": round(float(p3_1_actual_cu), 6),
            "p3_2_core_fsaverage_extraction": round(p3_2_cu, 6),
            "p3_3_montage_template_and_diagnostics": round(p3_3_cu, 6),
            "p3_4_optional_task4_replication": round(p3_4_cu, 6),
        },
        "planned_active_total_cu": round(planned_active_total_cu, 6),
        "reprojected_active_total_cu": round(reprojected_active_total_cu, 6),
        "reprojected_post_p3_4_cumulative_cu": round(reprojected_post_p3_4_cumulative_cu, 6),
        "rederive_trigger_multiplier": multiplier,
        "rederive_triggered_1_25x": trigger_1_25x,
        "applied_reductions": applied_reductions,
        "passes_saved": passes_saved_total,
        "cu_saved": round(cu_saved_total, 6),
        "adjusted_active_total_cu": round(adjusted_active_cu, 6),
        "adjusted_cumulative_cu": round(adjusted_cumulative_cu, 6),
        "fits_within_p3_ceiling": adjusted_active_cu <= total_p3_ceiling_cu + 1e-9,
    }


def evaluate_p3_4_unlock_gate(
    cfg: Dict[str, Any],
    *,
    reprojected_post_p3_4_cumulative_cu: float,
    remaining_contingency_reserve_cu: float,
    task4_cond1_audit_passed: bool,
) -> Dict[str, Any]:
    """Evaluate all three P3-4 unlock gate conditions from exp_matrix.yaml::cu_budget_lock.p3_4_unlock_gate (G-2)."""
    gate = cfg["cu_budget_lock"]["p3_4_unlock_gate"]
    max_cum = float(gate["max_reprojected_post_p3_4_cumulative_cu"])
    min_reserve = float(gate["min_remaining_contingency_reserve_cu"])
    req_audit = bool(gate["require_task4_cond1_audit_and_sharding"])

    reasons: List[str] = []
    if float(reprojected_post_p3_4_cumulative_cu) > max_cum + 1e-9:
        reasons.append(
            f"reprojected_post_p3_4_cumulative_cu={reprojected_post_p3_4_cumulative_cu:.6f} > {max_cum:.6f}"
        )
    if float(remaining_contingency_reserve_cu) < min_reserve - 1e-9:
        reasons.append(
            f"remaining_contingency_reserve_cu={remaining_contingency_reserve_cu:.6f} < {min_reserve:.6f}"
        )
    if req_audit and not bool(task4_cond1_audit_passed):
        reasons.append("task4_cond1_audit_and_sharding_not_passed")

    return {
        "unlocked": len(reasons) == 0,
        "reasons": reasons,
        "max_reprojected_post_p3_4_cumulative_cu": max_cum,
        "min_remaining_contingency_reserve_cu": min_reserve,
        "require_task4_cond1_audit_and_sharding": req_audit,
    }


def assert_p3_4_unlock_gate(
    cfg: Dict[str, Any],
    *,
    reprojected_post_p3_4_cumulative_cu: float,
    remaining_contingency_reserve_cu: float,
    task4_cond1_audit_passed: bool,
) -> Dict[str, Any]:
    """Raise P34GateLockedError if any P3-4 unlock gate condition fails."""
    res = evaluate_p3_4_unlock_gate(
        cfg,
        reprojected_post_p3_4_cumulative_cu=reprojected_post_p3_4_cumulative_cu,
        remaining_contingency_reserve_cu=remaining_contingency_reserve_cu,
        task4_cond1_audit_passed=task4_cond1_audit_passed,
    )
    if not res["unlocked"]:
        raise P34GateLockedError(f"P3_4_GATE_LOCKED: {'; '.join(res['reasons'])}")
    return res


def validate_single_shard_entry(
    entry: Dict[str, Any],
    *,
    expected_clean_windows: int,
    excluded_subjects: Set[str],
    project_root: Path = PROJECT_ROOT,
    require_all_false_bad: bool = True,
) -> Dict[str, Any]:
    """Validate one shard manifest entry with live on-disk SHA-256 recomputation and window/exclusion checks (G-3)."""
    sid = str(entry.get("shard_id", "")).strip()
    if not sid:
        raise ShardManifestError("SHARD_ID_MISSING")

    subject = str(entry.get("subject", sid.split("_")[0])).strip()
    if subject in excluded_subjects or any(sid.startswith(f"{ex}_") for ex in excluded_subjects):
        raise ShardManifestError(f"EXCLUDED_SUBJECT_PRESENT_IN_MANIFEST: {sid} ({subject})")

    declared_sha = str(entry.get("sha256", "")).strip()
    if not HEX64_RE.match(declared_sha):
        raise ShardManifestError(f"SHARD_SHA256_INVALID for {sid}: {declared_sha!r}")

    raw_path = str(entry.get("path", "")).strip()
    if not raw_path:
        raise ShardManifestError(f"SHARD_PATH_MISSING for {sid}")
    p = Path(raw_path)
    resolved = p if p.is_absolute() else (project_root / p)
    if not resolved.is_file():
        raise ShardManifestError(f"SHARD_FILE_MISSING for {sid}: {resolved}")

    recomputed_sha = compute_file_sha256(resolved)
    if recomputed_sha.lower() != declared_sha.lower():
        raise ShardManifestError(
            f"SHARD_SHA256_MISMATCH for {sid}: manifest={declared_sha}, recomputed={recomputed_sha}"
        )

    wins = int(entry.get("clean_windows", -1))
    if wins != int(expected_clean_windows):
        raise ShardManifestError(
            f"SHARD_WINDOWS_MISMATCH for {sid}: observed={wins}, expected={expected_clean_windows}"
        )

    if require_all_false_bad:
        if entry.get("bad_channel_mask_all_false") is not True:
            raise ShardManifestError(
                f"BAD_CHANNEL_MASK_NON_FALSE for {sid}: bad_channel_mask_all_false != True."
            )
        raw_mask = entry.get("bad_channel_mask")
        if raw_mask is not None and any(bool(v) for v in raw_mask):
            raise ShardManifestError(
                f"BAD_CHANNEL_MASK_NON_FALSE for {sid}: found True entry in bad_channel_mask "
                "(policy=fail_fast_no_interpolation)."
            )

    return {
        "shard_id": sid,
        "subject": subject,
        "clean_windows": wins,
        "recomputed_sha256": recomputed_sha,
    }


def validate_shard_manifest(
    manifest_path: Path,
    cfg: Dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
    subject_folds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Enforce pre-GPU shard manifest completeness with live SHA-256 recomputation, 318 IDs, and per_subject_counts (G-3)."""
    if not manifest_path.is_file():
        raise ShardManifestError(f"SHARD_MANIFEST_MISSING: {manifest_path} does not exist.")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    contract = cfg["p3_runner_contract"]
    cohort_cfg = cfg["cohort_and_exclusions"]
    expected_count = int(contract["expected_shard_count"])
    expected_windows = int(contract["expected_clean_windows"])
    require_all_false_bad = bool(contract.get("require_all_bad_channel_masks_false", True))
    excluded_subjects = set(cohort_cfg["excluded_subjects"])
    primary_runs = [int(r) for r in cohort_cfg["primary_runs"]]

    folds_file = (
        subject_folds_path
        if subject_folds_path is not None
        else (project_root / cfg["evaluation"]["split_protocol"]["split_file"])
    )
    if not folds_file.is_file():
        raise ShardManifestError(f"SUBJECT_FOLDS_MISSING: {folds_file} does not exist.")
    folds_data = json.loads(folds_file.read_text(encoding="utf-8"))
    per_subject_counts: Dict[str, Dict[str, Any]] = folds_data["per_subject_counts"]

    expected_windows_by_id: Dict[str, int] = {}
    expected_total_by_subject: Dict[str, int] = {}
    for sub, info in per_subject_counts.items():
        if sub in excluded_subjects:
            raise ShardManifestError(f"EXCLUDED_SUBJECT_IN_FOLDS_FILE: {sub}")
        expected_total_by_subject[sub] = int(info["total"])
        runs_map = info["runs"]
        for r in primary_runs:
            run_info = runs_map.get(str(r))
            if run_info is None:
                raise ShardManifestError(f"MISSING_RUN_IN_PER_SUBJECT_COUNTS: {sub} run-{r}")
            expected_windows_by_id[f"{sub}_run-{r}"] = int(run_info["total"])

    if len(expected_windows_by_id) != expected_count:
        raise ShardManifestError(
            f"EXPECTED_ID_SET_SIZE_MISMATCH: derived {len(expected_windows_by_id)} != {expected_count}"
        )

    shards = data.get("shards")
    if not isinstance(shards, list):
        raise ShardManifestError("SHARD_MANIFEST_INVALID: 'shards' must be a list.")
    if len(shards) != expected_count:
        raise ShardManifestError(
            f"SHARD_COUNT_MISMATCH: manifest has {len(shards)} shards, expected exactly {expected_count}."
        )

    total_windows = 0
    seen_ids: Set[str] = set()
    observed_by_subject: Dict[str, int] = {}
    for idx, entry in enumerate(shards):
        sid = str(entry.get("shard_id", "")).strip()
        if not sid or sid in seen_ids:
            raise ShardManifestError(f"SHARD_ID_INVALID_OR_DUPLICATE at index {idx}: {sid!r}")
        subject_prefix = str(entry.get("subject", sid.split("_")[0])).strip()
        if subject_prefix in excluded_subjects or any(sid.startswith(f"{ex}_") for ex in excluded_subjects):
            raise ShardManifestError(f"EXCLUDED_SUBJECT_PRESENT_IN_MANIFEST: {sid}")
        if sid not in expected_windows_by_id:
            raise ShardManifestError(f"UNEXPECTED_SHARD_ID: {sid!r} not in expected 318 primary IDs.")
        seen_ids.add(sid)

        validated = validate_single_shard_entry(
            entry,
            expected_clean_windows=expected_windows_by_id[sid],
            excluded_subjects=excluded_subjects,
            project_root=project_root,
            require_all_false_bad=require_all_false_bad,
        )
        total_windows += validated["clean_windows"]
        observed_by_subject[validated["subject"]] = (
            observed_by_subject.get(validated["subject"], 0) + validated["clean_windows"]
        )

    missing_ids = sorted(set(expected_windows_by_id.keys()) - seen_ids)
    if missing_ids:
        raise ShardManifestError(f"MISSING_EXPECTED_SHARD_IDS ({len(missing_ids)}): {missing_ids[:10]}")

    for sub, exp_total in expected_total_by_subject.items():
        obs_total = observed_by_subject.get(sub, 0)
        if obs_total != exp_total:
            raise ShardManifestError(
                f"PER_SUBJECT_WINDOW_MISMATCH for {sub}: observed={obs_total}, expected={exp_total}"
            )

    if total_windows != expected_windows:
        raise ShardManifestError(
            f"SHARD_TOTAL_WINDOWS_MISMATCH: summed {total_windows}, expected exactly {expected_windows}."
        )

    return {
        "manifest_path": str(manifest_path),
        "shard_count": len(shards),
        "total_clean_windows": total_windows,
        "all_bad_channel_masks_false": require_all_false_bad,
        "sha256_recomputed": True,
        "per_subject_counts_verified": True,
        "excluded_subjects_absent": True,
    }


def validate_smoke_single_shard_manifest(
    manifest_path: Path,
    cfg: Dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
    subject_folds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate the first shard entry in manifest strictly for P3-1 1-batch smoke calibration.

    Called ONLY when `stage_id == SMOKE_ALLOWED_STAGE_ID` and `is_1batch_smoke=True`.
    All other runs continue to require full 318-shard `validate_shard_manifest`.
    """
    if not manifest_path.is_file():
        raise ShardManifestError(f"SHARD_MANIFEST_MISSING: {manifest_path} does not exist.")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = data.get("shards")
    if not isinstance(shards, list) or len(shards) == 0:
        raise ShardManifestError("SHARD_MANIFEST_EMPTY: at least 1 valid shard entry is required for P3-1 smoke.")

    contract = cfg["p3_runner_contract"]
    cohort_cfg = cfg["cohort_and_exclusions"]
    require_all_false_bad = bool(contract.get("require_all_bad_channel_masks_false", True))
    excluded_subjects = set(cohort_cfg["excluded_subjects"])
    primary_runs = [int(r) for r in cohort_cfg["primary_runs"]]

    folds_file = (
        subject_folds_path
        if subject_folds_path is not None
        else (project_root / cfg["evaluation"]["split_protocol"]["split_file"])
    )
    if not folds_file.is_file():
        raise ShardManifestError(f"SUBJECT_FOLDS_MISSING: {folds_file} does not exist.")
    folds_data = json.loads(folds_file.read_text(encoding="utf-8"))
    per_subject_counts: Dict[str, Dict[str, Any]] = folds_data["per_subject_counts"]

    entry = shards[0]
    sid = str(entry.get("shard_id", "")).strip()
    if not sid:
        raise ShardManifestError("SHARD_ID_MISSING")
    subject = str(entry.get("subject", sid.split("_")[0])).strip()
    if subject in excluded_subjects or any(sid.startswith(f"{ex}_") for ex in excluded_subjects):
        raise ShardManifestError(f"EXCLUDED_SUBJECT_PRESENT_IN_MANIFEST: {sid} ({subject})")

    if subject not in per_subject_counts:
        raise ShardManifestError(f"UNEXPECTED_SHARD_SUBJECT: {subject!r} not in per_subject_counts.")
    expected_windows_by_id: Dict[str, int] = {}
    for r in primary_runs:
        run_info = per_subject_counts[subject]["runs"].get(str(r))
        if run_info is not None:
            expected_windows_by_id[f"{subject}_run-{r}"] = int(run_info["total"])
    if sid not in expected_windows_by_id:
        raise ShardManifestError(f"UNEXPECTED_SHARD_ID: {sid!r} not in expected primary runs for {subject}.")

    validated = validate_single_shard_entry(
        entry,
        expected_clean_windows=expected_windows_by_id[sid],
        excluded_subjects=excluded_subjects,
        project_root=project_root,
        require_all_false_bad=require_all_false_bad,
    )
    return {
        "validation_mode": "single_shard_smoke",
        "manifest_path": str(manifest_path),
        "shard_count": 1,
        "shard_id": validated["shard_id"],
        "subject": validated["subject"],
        "total_clean_windows": validated["clean_windows"],
        "all_bad_channel_masks_false": require_all_false_bad,
        "sha256_recomputed": True,
        "excluded_subjects_absent": True,
        "recomputed_sha256": validated["recomputed_sha256"],
    }


def _scan_source_for_direct_cu_violations(source: str, file_label: str) -> List[Dict[str, Any]]:
    tree = ast.parse(source, filename=file_label)
    aliased_forbidden: Dict[str, str] = {}
    violations: List[Dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_DIRECT_CU_SYMBOLS:
                    local_name = alias.asname or alias.name
                    aliased_forbidden[local_name] = alias.name
                    violations.append(
                        {
                            "file": file_label,
                            "line": getattr(node, "lineno", 0),
                            "kind": "forbidden_import",
                            "symbol": alias.name,
                            "local_name": local_name,
                        }
                    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in FORBIDDEN_DIRECT_CU_SYMBOLS or func.id in aliased_forbidden:
                violations.append(
                    {
                        "file": file_label,
                        "line": getattr(node, "lineno", 0),
                        "kind": "direct_or_aliased_call",
                        "symbol": aliased_forbidden.get(func.id, func.id),
                    }
                )
            elif func.id == "getattr" and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, str):
                    if arg1.value in FORBIDDEN_DIRECT_CU_SYMBOLS:
                        violations.append(
                            {
                                "file": file_label,
                                "line": getattr(node, "lineno", 0),
                                "kind": "getattr_bypass",
                                "symbol": arg1.value,
                            }
                        )
        elif isinstance(func, ast.Attribute):
            if func.attr in FORBIDDEN_DIRECT_CU_SYMBOLS:
                violations.append(
                    {
                        "file": file_label,
                        "line": getattr(node, "lineno", 0),
                        "kind": "attribute_call",
                        "symbol": func.attr,
                    }
                )
    return violations


def find_direct_cu_guard_violations(
    root_dir: Path = PROJECT_ROOT,
    *,
    allowed_files: Optional[Set[Path]] = None,
    extra_sources: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Scan all repo *.py (src/, scripts/, notebooks/, etc.) for direct/aliased CU guard or ledger bypasses (G-1)."""
    allowed = (
        {p.resolve() for p in allowed_files}
        if allowed_files is not None
        else {
            (root_dir / "src" / "smoke_test_l4.py").resolve(),
            (root_dir / "src" / "p3_runner_common.py").resolve(),
        }
    )
    skip_dirs = {".venv", "tests", "data", "__pycache__", ".git"}
    violations: List[Dict[str, Any]] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            py_file = Path(dirpath) / fname
            if py_file.resolve() in allowed:
                continue
            rel = str(py_file.resolve().relative_to(root_dir.resolve()))
            violations.extend(
                _scan_source_for_direct_cu_violations(
                    py_file.read_text(encoding="utf-8"),
                    file_label=rel,
                )
            )

    if extra_sources:
        for label, src in extra_sources.items():
            violations.extend(_scan_source_for_direct_cu_violations(src, file_label=label))

    return violations


def _assert_no_cuda_in_dry_run() -> None:
    """Mask CUDA_VISIBLE_DEVICES='' and fail closed if torch.cuda.is_available() still reports True (G-1)."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore
            except Exception:
                torch_mod = None
        if torch_mod is not None and hasattr(torch_mod, "cuda") and bool(torch_mod.cuda.is_available()):
            raise DryRunGPUAccessError(
                "DRY_RUN_CUDA_AVAILABLE: torch.cuda.is_available() is True despite CUDA_VISIBLE_DEVICES=''."
            )
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev


def run_gpu_stage(
    stage_id: str,
    planned_est_cu: float,
    stage_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    config_path: Path = DEFAULT_CONFIG_PATH,
    ledger_path: Path = DEFAULT_LEDGER,
    reservations_path: Path = DEFAULT_RESERVATIONS_PATH,
    shard_manifest_path: Path = DEFAULT_SHARD_MANIFEST_PATH,
    repro_only: bool = False,
    contingency_reallocation_cu: float = 0.0,
    cu_rate_per_hour: float = DEFAULT_L4_CU_PER_HOUR,
    dry_run: bool = False,
    is_1batch_smoke: bool = False,
    active_sessions: Optional[int] = None,
    colab_cu_remaining_before: Optional[float] = None,
    progress_timeout_seconds: Optional[float] = None,
    watchdog_poll_interval_seconds: float = 0.5,
    hard_exit_on_timeout: bool = False,
    watchdog_exit_fn: Optional[Callable[[int], None]] = None,
    p3_4_gate_inputs: Optional[Dict[str, Any]] = None,
    project_root: Path = PROJECT_ROOT,
    subject_folds_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mandatory P3 GPU stage entrypoint enforcing HOLD, shard, reservation, stage/smoke/contingency caps,
    Colab balance reconciliation, P3-4 gate, CU stop-work/hard-cap, and active watchdog guards.

    Intentionally exposes NO `allow_hold_override` parameter (M-7 contract lock).
    """
    # 1. Load config with allow_hold_override=False unconditionally
    cfg = load_experiment_config(config_path, allow_hold_override=False, verify_manifests=True)
    contract = cfg["p3_runner_contract"]
    budget_lock = cfg["cu_budget_lock"]

    # 2. Enforce stage ID, smoke 0.1 CU cap, cumulative 1.5 CU contingency reserve, per-stage cap & VM floor
    stage_caps: Dict[str, float] = budget_lock["planned_active_stages_cu"]
    if stage_id not in stage_caps:
        raise CUStageBudgetError(
            f"UNKNOWN_STAGE_ID: {stage_id!r} not in planned_active_stages_cu {sorted(stage_caps)}."
        )
    stage_cap = float(stage_caps[stage_id])
    contingency_cap = float(budget_lock["contingency_reserve_cu"])

    if is_1batch_smoke:
        smoke_max = float(budget_lock["p3_1_calibration_requirements"]["l4_1batch_smoke_max_cu"])
        if stage_id != SMOKE_ALLOWED_STAGE_ID:
            raise CUStageBudgetError(
                f"SMOKE_STAGE_RESTRICTED: is_1batch_smoke=True is only allowed on {SMOKE_ALLOWED_STAGE_ID!r}, got {stage_id!r}."
            )
        if contingency_reallocation_cu > 0.0:
            raise CUStageBudgetError("SMOKE_CONTINGENCY_PROHIBITED: contingency_reallocation_cu must be 0.0 for smoke.")
        if planned_est_cu <= 0.0 or planned_est_cu > smoke_max + 1e-9:
            raise CUStageBudgetError(
                f"SMOKE_BUDGET_EXCEEDED: planned_est_cu={planned_est_cu:.6f} outside (0, {smoke_max:.6f}]."
            )

    if contingency_reallocation_cu < 0.0:
        raise CUStageBudgetError(f"INVALID_CONTINGENCY_REALLOCATION: {contingency_reallocation_cu:.6f} < 0.")

    used_contingency = compute_cumulative_contingency_used(reservations_path)
    if used_contingency + contingency_reallocation_cu > contingency_cap + 1e-9:
        raise CUStageBudgetError(
            f"CONTINGENCY_RESERVE_EXHAUSTED: cumulative_used={used_contingency:.6f} + "
            f"requested={contingency_reallocation_cu:.6f} > contingency_reserve_cu={contingency_cap:.6f}."
        )

    stage_history = compute_cumulative_stage_cu(reservations_path, stage_id)
    effective_stage_cap = stage_cap + stage_history["allocated_contingency_cu"] + contingency_reallocation_cu
    if planned_est_cu < 0.0 or (stage_history["spent_cu"] + planned_est_cu) > effective_stage_cap + 1e-9:
        raise CUStageBudgetError(
            f"STAGE_BUDGET_EXCEEDED for {stage_id}: spent={stage_history['spent_cu']:.6f} + "
            f"planned={planned_est_cu:.6f} > effective_cap={effective_stage_cap:.6f} "
            f"(stage_cap={stage_cap:.6f} + stage_contingency={stage_history['allocated_contingency_cu'] + contingency_reallocation_cu:.6f})."
        )

    vm_floor = float(contract.get("vm_boot_overhead_cu_per_session", 0.15))
    if (
        not is_1batch_smoke
        and stage_cap > 0.0
        and contract.get("include_vm_boot_overhead_in_planned_cu", True)
        and planned_est_cu < vm_floor - 1e-9
    ):
        raise CUStageBudgetError(
            f"VM_BOOT_OVERHEAD_EXCLUDED for {stage_id}: planned_est_cu={planned_est_cu:.6f} < "
            f"vm_boot_overhead_cu_per_session={vm_floor:.6f}."
        )

    # 3. Enforce P3-4 unlock gate unconditionally whenever stage_id == p3_4_optional_task4_replication (G-2)
    p3_4_gate_result: Optional[Dict[str, Any]] = None
    if stage_id == P3_4_STAGE_ID:
        if not p3_4_gate_inputs:
            raise P34GateLockedError(
                "P3_4_GATE_LOCKED: p3_4_gate_inputs required (reprojected_post_p3_4_cumulative_cu, "
                "remaining_contingency_reserve_cu, task4_cond1_audit_passed)."
            )
        p3_4_gate_result = assert_p3_4_unlock_gate(
            cfg,
            reprojected_post_p3_4_cumulative_cu=float(p3_4_gate_inputs["reprojected_post_p3_4_cumulative_cu"]),
            remaining_contingency_reserve_cu=float(p3_4_gate_inputs["remaining_contingency_reserve_cu"]),
            task4_cond1_audit_passed=bool(p3_4_gate_inputs["task4_cond1_audit_passed"]),
        )

    # 4. Refuse to proceed if any unresolved reservation exists or session guards fail (BOTH real and dry_run)
    assert_no_orphan_reservations(reservations_path)
    session_guard_summary: Optional[Dict[str, Any]] = None
    if stage_cap > 0.0:
        session_guard_summary = assert_session_guards(
            reservations_path,
            max_concurrent_sessions=int(
                contract.get("max_concurrent_sessions", DEFAULT_MAX_CONCURRENT_SESSIONS)
            ),
            max_session_stops=int(
                contract.get("max_session_stops", DEFAULT_MAX_SESSION_STOPS)
            ),
            active_sessions=active_sessions,
        )

    # 5. Enforce shard manifest completeness with live SHA-256 recomputation (enforced on BOTH real and dry_run).
    #    Strictly scoped single-shard exception ONLY for P3-1 `is_1batch_smoke=True`.
    shard_summary: Optional[Dict[str, Any]] = None
    if stage_cap > 0.0 and contract.get("require_shard_manifest_sha256", True):
        if is_1batch_smoke and stage_id == SMOKE_ALLOWED_STAGE_ID:
            shard_summary = validate_smoke_single_shard_manifest(
                shard_manifest_path,
                cfg,
                project_root=project_root,
                subject_folds_path=subject_folds_path,
            )
        else:
            shard_summary = validate_shard_manifest(
                shard_manifest_path,
                cfg,
                project_root=project_root,
                subject_folds_path=subject_folds_path,
            )

    # 6. Enforce 14.0 CU stop-work and 16.0 CU hard cap by RAISING exceptions (enforced on BOTH real and dry_run!)
    budget_before = enforce_cu_budget(ledger_path, planned_est_cu=planned_est_cu)
    if budget_before["halt_gpu"]:
        raise CUHardCapError(
            f"CU_HARD_CAP_REACHED: projected_cu={budget_before['projected_cu']:.6f} >= {CU_HARD_CAP:.1f} CU."
        )
    if budget_before["freeze_new_ablations"] and not repro_only:
        raise CUStopWorkError(
            f"CU_STOP_WORK_TRIGGERED: projected_cu={budget_before['projected_cu']:.6f} >= {CU_STOP_WORK:.1f} CU. "
            "New ablations are frozen; pass repro_only=True only for minimal reproduction/figures."
        )

    hard_cap_min = float(contract.get("max_session_minutes_hard_cap", 180.0))
    max_session_minutes = (
        hard_cap_min
        if planned_est_cu == 0.0
        else compute_max_session_minutes(
            planned_est_cu, cu_rate_per_hour=cu_rate_per_hour, hard_cap_minutes=hard_cap_min
        )
    )

    # 7. dry_run=True contract: assert no CUDA, skip stage_fn, never mutate ledger or reservations (G-1)
    if dry_run:
        _assert_no_cuda_in_dry_run()
        return {
            "stage_id": stage_id,
            "repro_only": repro_only,
            "dry_run": True,
            "reservation_id": None,
            "max_session_minutes": round(max_session_minutes, 4),
            "budget_before": budget_before,
            "budget_after": enforce_cu_budget(ledger_path, planned_est_cu=0.0),
            "shard_summary": shard_summary,
            "session_guard": session_guard_summary,
            "p3_4_gate_result": p3_4_gate_result,
            "reconciliation_status": "DRY_RUN_NO_LEDGER_WRITE",
            "stage_result": {
                "skipped": True,
                "reason": "dry_run_no_stage_execution",
            },
        }

    # 8. Open reservation BEFORE invoking stage_fn and launch self-propelled watchdog
    reservation_id: Optional[str] = None
    if stage_cap > 0.0:
        reservation_id = open_cu_reservation(
            reservations_path,
            stage_id=stage_id,
            planned_est_cu=planned_est_cu,
            max_session_minutes=max_session_minutes,
            contingency_reallocation_cu=contingency_reallocation_cu,
            colab_cu_remaining_before=colab_cu_remaining_before,
        )

    interrupt_lock = threading.Lock()
    interrupt_recorded = {"done": False}
    watchdog_holder: Dict[str, SessionWatchdog] = {}

    def _record_interruption(event_name: str, error_type: str, error_message: str) -> None:
        if stage_cap <= 0.0 or reservation_id is None:
            return
        with interrupt_lock:
            if interrupt_recorded["done"]:
                return
            interrupt_recorded["done"] = True
        wd = watchdog_holder.get("wd")
        elapsed_min = wd.elapsed_minutes() if wd is not None else 0.0
        est_elapsed_cu = round(max(0.0, (elapsed_min / 60.0) * cu_rate_per_hour), 6)
        last_hb = wd.progress_log[-1] if (wd is not None and wd.progress_log) else None
        provisional_logged = 0.0
        cur_budget = enforce_cu_budget(ledger_path, planned_est_cu=0.0)
        if cur_budget["cumulative_cu"] + est_elapsed_cu < CU_HARD_CAP:
            payload = json.dumps(
                {
                    "reservation_id": reservation_id,
                    "stage_id": stage_id,
                    "event": event_name,
                    "elapsed_minutes": round(elapsed_min, 6),
                    "est_elapsed_cu": est_elapsed_cu,
                    "error_type": error_type,
                    "last_heartbeat": last_hb,
                },
                sort_keys=True,
            ).encode("utf-8")
            cur_budget = append_cu_ledger(
                ledger_path=ledger_path,
                phase=f"{stage_id}_{event_name.lower()}",
                gpu=str(contract.get("default_gpu", "L4")),
                minutes=elapsed_min,
                est_cu=est_elapsed_cu,
                artifact_payload=payload,
            )
            provisional_logged = est_elapsed_cu
        close_cu_reservation(
            reservations_path,
            reservation_id=reservation_id,
            actual_est_cu=est_elapsed_cu,
            ledger_cumulative_cu=float(cur_budget["cumulative_cu"]),
            event=event_name,
            note=f"{error_type}: {error_message}; last_heartbeat={last_hb}",
            colab_cu_remaining_before=colab_cu_remaining_before,
            expected_cu_from_rate=est_elapsed_cu,
            reconciliation_status="RECONCILE_REQUIRED",
            discrepancy_reasons=[event_name.lower()],
            provisional_logged_cu=provisional_logged,
        )

    watchdog = SessionWatchdog(
        max_session_minutes=max_session_minutes,
        progress_timeout_seconds=progress_timeout_seconds,
        poll_interval_seconds=watchdog_poll_interval_seconds,
        on_timeout=lambda info: _record_interruption(
            "TIMED_OUT",
            "SessionWatchdogTimeoutError",
            str(info.get("reason", "watchdog_timeout")),
        ),
        hard_exit_on_timeout=hard_exit_on_timeout,
        exit_fn=watchdog_exit_fn,
    )
    watchdog_holder["wd"] = watchdog

    ctx: Dict[str, Any] = {
        "config": cfg,
        "stage_id": stage_id,
        "planned_est_cu": planned_est_cu,
        "repro_only": repro_only,
        "dry_run": False,
        "watchdog": watchdog,
        "max_session_minutes": max_session_minutes,
        "reservation_id": reservation_id,
        "budget_before": budget_before,
        "shard_summary": shard_summary,
        "p3_4_gate_result": p3_4_gate_result,
    }

    watchdog.start()
    try:
        stage_result = stage_fn(ctx)
        watchdog.check()
    except BaseException as exc:
        ev_name = "TIMED_OUT" if (isinstance(exc, SessionWatchdogTimeoutError) or watchdog.timed_out) else "ABORTED"
        _record_interruption(ev_name, type(exc).__name__, str(exc))
        raise
    finally:
        watchdog.stop()

    # 9. Atomically append to cu_ledger.csv and reconcile est_cu against minutes*rate & Colab balance (G-2)
    reconciliation_status = "NO_GPU_STAGE"
    if stage_cap > 0.0:
        actual_minutes = float(stage_result["minutes"])
        actual_est_cu = float(stage_result["est_cu"])
        gpu_name = str(stage_result["gpu"])
        artifact_payload = stage_result["artifact_payload"]
        if isinstance(artifact_payload, str):
            artifact_payload = artifact_payload.encode("utf-8")

        colab_after_raw = stage_result.get("colab_cu_remaining_after")
        colab_after = None if colab_after_raw is None else float(colab_after_raw)
        expected_from_rate = (actual_minutes / 60.0) * cu_rate_per_hour
        rate_disc = (
            abs(actual_est_cu - expected_from_rate) / max(expected_from_rate, 1e-9)
            if expected_from_rate > 0.0
            else (0.0 if actual_est_cu == 0.0 else 1.0)
        )

        colab_delta: Optional[float] = None
        measured_rate: Optional[float] = None
        colab_disc: Optional[float] = None
        discrepancy_reasons: List[str] = []

        if rate_disc > CU_DISCREPANCY_TOLERANCE:
            discrepancy_reasons.append(f"rate_discrepancy_{rate_disc:.3f}_gt_{CU_DISCREPANCY_TOLERANCE:.2f}")

        if colab_cu_remaining_before is not None and colab_after is not None:
            colab_delta = round(float(colab_cu_remaining_before) - colab_after, 6)
            if actual_minutes > 0.0:
                measured_rate = round(colab_delta / (actual_minutes / 60.0), 4)
            if colab_delta < -1e-9:
                colab_disc = 1.0
                discrepancy_reasons.append(f"negative_colab_cu_delta_{colab_delta:.6f}")
            else:
                colab_disc = (
                    abs(actual_est_cu - colab_delta) / max(colab_delta, 1e-9)
                    if colab_delta > 0.0
                    else (0.0 if actual_est_cu == 0.0 else 1.0)
                )
                if colab_disc > CU_DISCREPANCY_TOLERANCE:
                    discrepancy_reasons.append(
                        f"colab_balance_discrepancy_{colab_disc:.3f}_gt_{CU_DISCREPANCY_TOLERANCE:.2f}"
                    )

        budget_after = append_cu_ledger(
            ledger_path=ledger_path,
            phase=stage_id,
            gpu=gpu_name,
            minutes=actual_minutes,
            est_cu=actual_est_cu,
            artifact_payload=artifact_payload,
        )

        if discrepancy_reasons:
            reconciliation_status = "RECONCILE_REQUIRED"
            close_event = "RECONCILE_REQUIRED"
            provisional_logged = actual_est_cu
        else:
            reconciliation_status = "VERIFIED" if colab_delta is not None else "VERIFIED_RATE_ONLY"
            close_event = "CLOSED"
            provisional_logged = None

        if reservation_id is not None:
            close_cu_reservation(
                reservations_path,
                reservation_id=reservation_id,
                actual_est_cu=actual_est_cu,
                ledger_cumulative_cu=float(budget_after["cumulative_cu"]),
                event=close_event,
                note=f"stage={stage_id}, gpu={gpu_name}, minutes={actual_minutes:.4f}",
                colab_cu_remaining_before=colab_cu_remaining_before,
                colab_cu_remaining_after=colab_after,
                colab_cu_delta=colab_delta,
                expected_cu_from_rate=expected_from_rate,
                measured_cu_per_hour=measured_rate,
                rate_discrepancy_ratio=rate_disc,
                colab_discrepancy_ratio=colab_disc,
                reconciliation_status=reconciliation_status,
                discrepancy_reasons=discrepancy_reasons,
                provisional_logged_cu=provisional_logged,
            )
    else:
        budget_after = enforce_cu_budget(ledger_path, planned_est_cu=0.0)

    return {
        "stage_id": stage_id,
        "repro_only": repro_only,
        "dry_run": False,
        "reservation_id": reservation_id,
        "max_session_minutes": round(max_session_minutes, 4),
        "budget_before": budget_before,
        "budget_after": budget_after,
        "shard_summary": shard_summary,
        "session_guard": session_guard_summary,
        "p3_4_gate_result": p3_4_gate_result,
        "reconciliation_status": reconciliation_status,
        "stage_result": stage_result,
    }
