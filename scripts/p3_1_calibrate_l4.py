#!/usr/bin/env python3
"""P3-1 Colab CLI L4 calibration runner (single-shard 1-batch smoke, <= 0.10 CU).

Enforces AGENTS.md, configs/exp_matrix.yaml, and src/p3_runner_common.py:
- Uses `run_gpu_stage` exclusively (zero direct `enforce_cu_budget`/`append_cu_ledger` calls).
- `--dry-run` validates guards, single-shard manifest (SHA-256, window count, bad mask),
  and guarantees zero writes to `runs/cu_ledger.csv` or `runs/cu_reservations.jsonl`.
- `--execute` provisions a Colab L4 session, measures live CU/hr, VRAM, latency across
  K={64,32,16,8}, and bs=16 vs bs=32 parity on `sub-001_run-4.npz`, tears down the VM
  unconditionally, reconciles Colab balance if discrepancy > 25%, and writes
  `runs/p3_1_calibration.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ubm_adapter import (  # noqa: E402
    BidEvent,
    preprocess_continuous_and_slice,
    to_ubm_encoder_inputs,
)
from src.p3_runner_common import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_LEDGER,
    DEFAULT_RESERVATIONS_PATH,
    DEFAULT_SHARD_MANIFEST_PATH,
    evaluate_p3_1_calibration_and_rederive,
    get_cu_budget_status,
    list_open_reservations,
    reconcile_cu_reservation,
    run_gpu_stage,
)

COLAB_BIN = os.environ.get("COLAB_BIN", shutil.which("colab") or "colab")
DEFAULT_OUTPUT_JSON = Path("runs/p3_1_calibration.json")
STAGE_ID = "p3_1_subcohort_calibration"
CHANNEL_COUNTS = (64, 32, 16, 8)
WINDOWS_PER_FULL_PASS = 4450.0


def _run_colab(args: List[str], *, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_BIN, *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


def parse_colab_usage(text: str) -> Dict[str, Any]:
    bal_m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", text, re.IGNORECASE)
    rate_m = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)\s*/hr", text, re.IGNORECASE)
    assign_m = re.search(r"Active assignments:\s*([0-9]+)", text, re.IGNORECASE)
    if not bal_m or not rate_m:
        raise ValueError(f"Failed to parse colab usage output:\n{text}")
    return {
        "balance_cu": float(bal_m.group(1)),
        "usage_rate_cu_per_hour": float(rate_m.group(1)),
        "active_assignments": int(assign_m.group(1)) if assign_m else 0,
        "raw": text.strip(),
    }


def query_colab_usage() -> Dict[str, Any]:
    proc = _run_colab(["usage"], timeout=60, check=True)
    return parse_colab_usage(proc.stdout + "\n" + proc.stderr)


def _prepare_calibration_bundle(shard_path: Path, out_npz: Path, seed: int = 42) -> Dict[str, Any]:
    """Preprocess sub-001_run-4.npz on local CPU (0 CU) for fast, deterministic L4 benchmarking."""
    with np.load(shard_path, allow_pickle=False) as z:
        cont_200 = z["continuous_200hz"].astype(np.float32)
        coords_m = z["coords_m"].astype(np.float32)
        ch_names = [str(c) for c in z["channel_names"].tolist()]
        bad_mask = [bool(v) for v in z["bad_channel_mask"].tolist()]
        events_raw = json.loads(str(z["events_json"].item()))

    events = [BidEvent(**e) for e in events_raw]

    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}
    for k in CHANNEL_COUNTS:
        adapted = preprocess_continuous_and_slice(
            continuous_200hz=cont_200,
            channel_names=ch_names,
            coords_m=coords_m,
            events=events,
            target_channels=int(k),
            dropout_mode="motor_cortex_keep",
            seed=seed,
            reference_scheme="native_ref",
            bad_channel_mask=bad_mask,
            exclude_foreign_task_intrusion=True,
        )
        inputs = to_ubm_encoder_inputs(adapted, apply_ubm_preprocess=False, as_torch=False)
        x_np = inputs["x"].astype(np.float32)
        pos_np = inputs["channel_positions"].astype(np.float32)
        arrays[f"x_{k}"] = x_np
        arrays[f"pos_{k}"] = pos_np
        meta[str(k)] = {"n_windows": int(x_np.shape[0]), "shape": list(x_np.shape)}

    np.savez_compressed(out_npz, **arrays)
    return meta


REMOTE_CALIBRATE_SCRIPT = r"""
import importlib.util
import json
import subprocess
import sys
import time
import numpy as np

def ensure_ubm():
    if importlib.util.find_spec("universal_brain") is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "universal-brain"])

t_total0 = time.perf_counter()
ensure_ubm()

import torch
from universal_brain import load_encoder

assert torch.cuda.is_available(), "CUDA is not available on Colab session!"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram_total_mb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2)

t_load0 = time.perf_counter()
encoder = load_encoder("base", device="eeg", progress=False).to(device=device, dtype=torch.float32)
encoder.eval()
load_seconds = time.perf_counter() - t_load0

data = np.load("/content/p3_1_cal_bundle.npz", allow_pickle=False)
by_k = {}

for k in (64, 32, 16, 8):
    x_np = data[f"x_{k}"]
    pos_np = data[f"pos_{k}"]
    n_win = int(x_np.shape[0])
    x_t = torch.from_numpy(x_np).to(device=device, dtype=torch.float32)
    pos_t = torch.from_numpy(pos_np).to(device=device, dtype=torch.float32)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = encoder(x=x_t, channel_positions=pos_t)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    n_repeats = 5
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_repeats):
            tokens = encoder(x=x_t, channel_positions=pos_t)
    torch.cuda.synchronize(device)
    elapsed_fwd = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    ms_per_win = (elapsed_fwd / (n_repeats * n_win)) * 1000.0
    by_k[str(k)] = {
        "batch_size": n_win,
        "forward_ms_per_window": round(ms_per_win, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "tokens_finite": bool(torch.isfinite(tokens).all().item()),
        "tokens_shape": list(tokens.shape),
    }

# Batch size 16 vs 32 parity check at K=64 (tiled from the 14 clean windows)
x64 = data["x_64"]
p64 = data["pos_64"]
idx32 = np.arange(32) % x64.shape[0]
x32_np = x64[idx32]
p32_np = p64[idx32]

x32_t = torch.from_numpy(x32_np).to(device=device, dtype=torch.float32)
p32_t = torch.from_numpy(p32_np).to(device=device, dtype=torch.float32)
with torch.no_grad():
    out_32 = encoder(x=x32_t, channel_positions=p32_t)
    out_16_a = encoder(x=x32_t[:16], channel_positions=p32_t[:16])
    out_16_b = encoder(x=x32_t[16:], channel_positions=p32_t[16:])
    out_16 = torch.cat([out_16_a, out_16_b], dim=0)
    bs_max_abs_diff = float((out_32 - out_16).abs().max().item())
    peak_vram_bs32_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
torch.cuda.synchronize(device)

total_seconds = time.perf_counter() - t_total0
print("CAL_RESULT_JSON:" + json.dumps({
    "gpu_name": gpu_name,
    "vram_total_mb": vram_total_mb,
    "model_load_seconds": round(load_seconds, 3),
    "remote_elapsed_seconds": round(total_seconds, 3),
    "by_K": by_k,
    "batch_size_16_vs_32_max_abs_diff": bs_max_abs_diff,
    "peak_vram_bs32_k64_mb": round(peak_vram_bs32_mb, 2),
}))
"""


def _extract_cal_json(stdout_text: str) -> Dict[str, Any]:
    for line in stdout_text.splitlines():
        if "CAL_RESULT_JSON:" in line:
            payload = line.split("CAL_RESULT_JSON:", 1)[1].strip()
            return json.loads(payload)
    raise RuntimeError(f"Missing CAL_RESULT_JSON marker in Colab output:\n{stdout_text[-1500:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="P3-1 Colab CLI L4 single-shard calibration")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Verify guards and single-shard manifest only")
    mode.add_argument("--execute", action="store_true", help="Run real L4 calibration (<= 0.10 CU)")
    parser.add_argument("--planned-est-cu", type=float, default=0.09)
    parser.add_argument("--shard", type=Path, default=Path("runs/shards/sub-001_run-4.npz"))
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    if args.dry_run:
        res = run_gpu_stage(
            STAGE_ID,
            args.planned_est_cu,
            lambda ctx: {"skipped": True},
            config_path=DEFAULT_CONFIG_PATH,
            ledger_path=DEFAULT_LEDGER,
            reservations_path=DEFAULT_RESERVATIONS_PATH,
            shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
            dry_run=True,
            is_1batch_smoke=True,
            project_root=PROJECT_ROOT,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    usage_before = query_colab_usage()
    session_name = f"ubm_p3_1_cal_{uuid.uuid4().hex[:6]}"
    cal_holder: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as outer_td:
        bundle_path = Path(outer_td) / "p3_1_cal_bundle.npz"
        remote_py = Path(outer_td) / "p3_1_remote_cal.py"
        bundle_meta = _prepare_calibration_bundle(PROJECT_ROOT / args.shard, bundle_path, seed=42)
        remote_py.write_text(REMOTE_CALIBRATE_SCRIPT, encoding="utf-8")

        def stage_fn(ctx: Dict[str, Any]) -> Dict[str, Any]:
            wd = ctx["watchdog"]
            t_session0 = time.perf_counter()
            session_created = False
            usage_live: Optional[Dict[str, Any]] = None
            remote_metrics: Optional[Dict[str, Any]] = None

            try:
                _run_colab(["new", "-s", session_name, "--gpu", "L4"], timeout=180, check=True)
                session_created = True
                wd.heartbeat("l4_session_created")

                usage_live = query_colab_usage()
                wd.heartbeat(f"live_rate={usage_live['usage_rate_cu_per_hour']}")

                _run_colab(["upload", "-s", session_name, str(bundle_path), "/content/p3_1_cal_bundle.npz"], timeout=120, check=True)
                wd.heartbeat("bundle_uploaded")

                exec_proc = _run_colab(
                    ["exec", "-s", session_name, "--file", str(remote_py), "--timeout", "240"],
                    timeout=260,
                    check=True,
                )
                remote_metrics = _extract_cal_json(exec_proc.stdout + "\n" + exec_proc.stderr)
                wd.heartbeat("remote_benchmark_done")
            finally:
                if session_created:
                    try:
                        _run_colab(["stop", "-s", session_name], timeout=120, check=False)
                    except Exception:
                        pass

            elapsed_sec = time.perf_counter() - t_session0
            elapsed_min = elapsed_sec / 60.0
            usage_after = query_colab_usage()
            colab_delta = round(usage_before["balance_cu"] - usage_after["balance_cu"], 6)
            live_rate = float(usage_live["usage_rate_cu_per_hour"]) if usage_live else 0.0

            if live_rate > 0.0:
                measured_cu_per_hour = live_rate
                est_cu = round((elapsed_min / 60.0) * live_rate, 6)
                rate_source = "colab_usage_live_rate"
            elif colab_delta > 0.0 and elapsed_min > 0.0:
                measured_cu_per_hour = round(colab_delta / (elapsed_min / 60.0), 4)
                est_cu = round(colab_delta, 6)
                rate_source = "colab_balance_delta"
            else:
                measured_cu_per_hour = 1.70
                est_cu = round((elapsed_min / 60.0) * measured_cu_per_hour, 6)
                rate_source = "fallback_default_1_70"

            cal_holder.update(
                {
                    "usage_before": usage_before,
                    "usage_live": usage_live,
                    "usage_after": usage_after,
                    "colab_delta_cu": colab_delta,
                    "rate_source": rate_source,
                    "measured_cu_per_hour": measured_cu_per_hour,
                    "elapsed_seconds": round(elapsed_sec, 3),
                    "elapsed_minutes": round(elapsed_min, 4),
                    "est_cu": est_cu,
                    "bundle_meta": bundle_meta,
                    "remote_metrics": remote_metrics,
                    "session_name": session_name,
                }
            )

            payload = json.dumps(cal_holder, indent=2, ensure_ascii=False).encode("utf-8")
            return {
                "gpu": str(remote_metrics["gpu_name"]) if remote_metrics else "L4",
                "minutes": round(elapsed_min, 4),
                "est_cu": est_cu,
                "artifact_payload": payload,
                "colab_cu_remaining_after": usage_after["balance_cu"],
            }

        run_result = run_gpu_stage(
            STAGE_ID,
            args.planned_est_cu,
            stage_fn,
            config_path=DEFAULT_CONFIG_PATH,
            ledger_path=DEFAULT_LEDGER,
            reservations_path=DEFAULT_RESERVATIONS_PATH,
            shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
            dry_run=False,
            is_1batch_smoke=True,
            cu_rate_per_hour=1.70,
            colab_cu_remaining_before=usage_before["balance_cu"],
            project_root=PROJECT_ROOT,
        )

    # Reconcile reservation if run_gpu_stage flagged >25% discrepancy (e.g. balance rounding or live rate != 1.70)
    reconciled_ledger = None
    orphans = list_open_reservations(DEFAULT_RESERVATIONS_PATH)
    for o in orphans:
        if o["reservation_id"] == run_result["reservation_id"]:
            reconciled_ledger = reconcile_cu_reservation(
                reservations_path=DEFAULT_RESERVATIONS_PATH,
                ledger_path=DEFAULT_LEDGER,
                reservation_id=o["reservation_id"],
                phase=STAGE_ID,
                gpu=str(run_result["stage_result"]["gpu"]),
                minutes=float(cal_holder["elapsed_minutes"]),
                measured_est_cu=float(cal_holder["est_cu"]),
                note=f"p3_1_auto_reconcile:{cal_holder['rate_source']}",
                colab_cu_remaining_before=usage_before["balance_cu"],
                colab_cu_remaining_after=cal_holder["usage_after"]["balance_cu"],
            )

    current_budget = reconciled_ledger or get_cu_budget_status(DEFAULT_LEDGER, planned_est_cu=0.0)
    measured_rate = float(cal_holder["measured_cu_per_hour"])
    remote_by_k = cal_holder["remote_metrics"]["by_K"]
    cu_per_pass_by_k: Dict[str, float] = {}
    for k in CHANNEL_COUNTS:
        ms_per_win = float(remote_by_k[str(k)]["forward_ms_per_window"])
        pass_hours = (ms_per_win * WINDOWS_PER_FULL_PASS) / (1000.0 * 3600.0)
        cu_per_pass_by_k[str(k)] = round(pass_hours * measured_rate, 6)

    calibration_metrics = {
        "measured_cu_per_hour": measured_rate,
        "cu_per_4450w_pass_by_K": cu_per_pass_by_k,
        "batch_size_16_vs_32_max_abs_diff": float(cal_holder["remote_metrics"]["batch_size_16_vs_32_max_abs_diff"]),
    }

    rederive = evaluate_p3_1_calibration_and_rederive(
        cfg=__import__("src.config_loader", fromlist=["load_experiment_config"]).load_experiment_config(
            DEFAULT_CONFIG_PATH, allow_hold_override=False, verify_manifests=True
        ),
        calibration_metrics=calibration_metrics,
        current_cumulative_cu=float(current_budget["cumulative_cu"]),
        p3_1_actual_cu=float(cal_holder["est_cu"]),
    )

    output = {
        "stage_id": STAGE_ID,
        "reservation_id": run_result["reservation_id"],
        "initial_reconciliation_status": run_result["reconciliation_status"],
        "final_reconciled": bool(reconciled_ledger is not None),
        "remaining_open_reservations": len(list_open_reservations(DEFAULT_RESERVATIONS_PATH)),
        "budget_after": current_budget,
        "telemetry": cal_holder,
        "calibration_metrics": calibration_metrics,
        "rederivation": rederive,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
