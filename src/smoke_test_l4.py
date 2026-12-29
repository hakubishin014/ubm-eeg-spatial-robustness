"""Colab GPU 1-batch smoke test runner with strict CU guards, continuous preprocessing,
official `load_processor` parity check, and channel-permutation equivariance verification.

Round 3 upgrades (VAL-1, ROI-1, ROI-3):
- Uses continuous-recording preprocessing (`preprocess_continuous_and_slice`) from `.npz`
  shards (`continuous_200hz` + `events_json`) and true MNI305 `fsaverage_1005.tsv` coordinates.
- Evaluates both full-window (16 patches) and sustained-MI (`time_patch_indices=(1..7)`)
  token aggregations.
- Enforces `projected_cu >= 14.0` stop-work trigger unless `--repro-only` is explicitly set.
- Rejects `cumulative_cu >= 16.0` inside `append_cu_ledger` itself and forbids
  `--no-append-ledger` bypass on real GPU runs.
- Supports `--verify-official-parity` to benchmark parity against official
  `universal_brain.load_processor("base", device="eeg")` and verify channel-permutation
  equivariance of `per_channel_mean` on GPU.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.provenance_checker import (  # noqa: E402
    map_channels_to_fsaverage_mni305_m,
    normalize_channel_name,
    validate_mni305_coordinates,
)
from src.data.ubm_adapter import (  # noqa: E402
    BLOCKED_HYPOTHESES,
    BidEvent,
    STANDARD_64_CHANNELS_1010,
    SUSTAINED_MI_TIME_PATCH_INDICES,
    TARGET_SFREQ_HZ,
    UBM_TIME_PATCHES_PER_WINDOW,
    WINDOW_SECONDS,
    aggregate_ubm_tokens,
    preprocess_continuous_and_slice,
    resample_polyphase,
    to_ubm_encoder_inputs,
)

CU_HARD_CAP = 16.0
CU_STOP_WORK = 14.0
DEFAULT_LEDGER = Path("runs/cu_ledger.csv")
DEFAULT_L4_CU_PER_HOUR = 1.70
LEDGER_COLUMNS = ["date", "phase", "gpu", "minutes", "est_cu", "cumulative_cu", "artifact_hash"]


def set_deterministic_seed(seed: int) -> None:
    """Fix deterministic seeds across stdlib, numpy, and optional torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def enforce_cu_budget(ledger_path: Path, planned_est_cu: float = 0.0) -> Dict[str, Any]:
    """Validate CU ledger integrity (sum(est_cu) == cumulative_cu) and budget thresholds."""
    if not ledger_path.exists():
        raise FileNotFoundError(f"CU ledger not found: {ledger_path}")
    if planned_est_cu < 0.0:
        raise ValueError(f"planned_est_cu must be >= 0, got {planned_est_cu}.")

    running_sum = 0.0
    last_cumulative = 0.0
    row_count = 0
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != LEDGER_COLUMNS:
            raise ValueError(
                f"CU ledger columns mismatch: expected {LEDGER_COLUMNS}, got {reader.fieldnames}."
            )
        for idx, row in enumerate(reader, start=2):
            row_count += 1
            est = float(row["est_cu"])
            cum = float(row["cumulative_cu"])
            if est < 0.0 or cum < 0.0:
                raise ValueError(f"Negative CU value at {ledger_path}:{idx}: est={est}, cum={cum}.")
            running_sum += est
            if not math.isclose(running_sum, cum, abs_tol=1e-4):
                raise ValueError(
                    f"CU_LEDGER_INTEGRITY_ERROR at {ledger_path}:{idx}: "
                    f"sum(est_cu)={running_sum:.6f} != cumulative_cu={cum:.6f}."
                )
            if cum < last_cumulative - 1e-9:
                raise ValueError(
                    f"CU_LEDGER_NON_MONOTONIC at {ledger_path}:{idx}: {cum} < {last_cumulative}."
                )
            last_cumulative = cum

    projected_cu = running_sum + planned_est_cu
    return {
        "ledger_path": str(ledger_path),
        "rows": row_count,
        "sum_est_cu": round(running_sum, 6),
        "cumulative_cu": round(last_cumulative, 6),
        "projected_cu": round(projected_cu, 6),
        "stop_work_threshold": CU_STOP_WORK,
        "hard_cap": CU_HARD_CAP,
        "freeze_new_ablations": projected_cu >= CU_STOP_WORK,
        "halt_gpu": projected_cu >= CU_HARD_CAP,
    }


def append_cu_ledger(
    ledger_path: Path,
    *,
    phase: str,
    gpu: str,
    minutes: float,
    est_cu: float,
    artifact_payload: bytes,
    date_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically append a validated run record to runs/cu_ledger.csv; rejects >= 16.0 CU."""
    if minutes < 0.0 or est_cu < 0.0:
        raise ValueError(f"minutes ({minutes}) and est_cu ({est_cu}) must be >= 0.")

    pre = enforce_cu_budget(ledger_path, planned_est_cu=est_cu)
    new_cum = round(float(pre["cumulative_cu"]) + float(est_cu), 6)
    if new_cum >= CU_HARD_CAP:
        raise RuntimeError(
            f"CU_HARD_CAP_EXCEEDED: appending est_cu={est_cu:.6f} would reach "
            f"cumulative_cu={new_cum:.6f} >= {CU_HARD_CAP:.1f} CU."
        )

    artifact_hash = hashlib.sha256(artifact_payload).hexdigest()[:16]
    row_date = date_str or _dt.date.today().isoformat()

    existing_rows: List[List[str]] = []
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for r in reader:
            if r:
                existing_rows.append(r)

    new_row = [
        row_date,
        phase,
        gpu,
        f"{minutes:.4f}",
        f"{est_cu:.6f}",
        f"{new_cum:.6f}",
        artifact_hash,
    ]
    existing_rows.append(new_row)

    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cu_ledger_", suffix=".tmp", dir=str(ledger_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as tmp_f:
            writer = csv.writer(tmp_f)
            writer.writerows(existing_rows)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_name, ledger_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return enforce_cu_budget(ledger_path)


def _make_synthetic_continuous_recording(
    seed: int,
    duration_s: float = 30.0,
    src_sfreq: float = 160.0,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[bool], List[BidEvent]]:
    """Generate a synthetic continuous 64-ch EEG recording with true fsaverage MNI305 coords."""
    rng = np.random.default_rng(seed)
    n_samples_raw = int(round(src_sfreq * duration_s))
    t = np.arange(n_samples_raw, dtype=np.float64) / src_sfreq
    raw = np.zeros((64, n_samples_raw), dtype=np.float64)
    for ch in range(64):
        freq = 10.0 + (ch % 5) * 3.0
        phase = rng.uniform(0.0, 2.0 * np.pi)
        raw[ch] = np.sin(2.0 * np.pi * freq * t + phase) + rng.normal(0.0, 0.05, size=n_samples_raw)

    cont_200 = resample_polyphase(raw, src_sfreq=src_sfreq, target_sfreq=TARGET_SFREQ_HZ)
    coords_m = map_channels_to_fsaverage_mni305_m(STANDARD_64_CHANNELS_1010).astype(np.float32)
    events = [
        BidEvent(0.0, 4.2, "TASK2T0", "T0"),
        BidEvent(4.2, 4.1, "TASK2T1", "T1"),
        BidEvent(8.3, 4.2, "TASK2T0", "T0"),
        BidEvent(12.5, 4.1, "TASK2T2", "T2"),
        BidEvent(16.6, 4.2, "TASK2T0", "T0"),
        BidEvent(20.8, 4.1, "TASK2T1", "T1"),
        BidEvent(24.9, 5.1, "TASK2T0", "T0"),
    ]
    return cont_200, list(STANDARD_64_CHANNELS_1010), coords_m, [False] * 64, events


def _load_continuous_from_shard(
    shard_path: Path,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[bool], List[BidEvent], Dict[str, Any]]:
    npz = np.load(shard_path, allow_pickle=False)
    cont_200 = npz["continuous_200hz"].astype(np.float32)
    coords_m = npz["coords_m"].astype(np.float32)
    ch_names = [str(c) for c in npz["channel_names"].tolist()]
    bad_mask = [bool(b) for b in npz["bad_channel_mask"].tolist()]
    events_raw = json.loads(str(npz["events_json"].item()))
    events = [BidEvent(**e) for e in events_raw]
    meta = json.loads(str(npz["metadata_json"].item()))
    validate_mni305_coordinates(ch_names, coords_m)
    return cont_200, ch_names, coords_m, bad_mask, events, meta


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(fa, fb) / denom)


def _run_official_parity_and_equivariance(
    *,
    encoder: Any,
    model_size: str,
    device: Any,
    raw_recording: Optional[Path],
    adapted_64_batch: List[Any],
    inputs_64_np: Dict[str, np.ndarray],
    seed: int,
) -> Dict[str, Any]:
    """Run official `load_processor` parity audit & channel-permutation equivariance on GPU."""
    import torch  # type: ignore

    report: Dict[str, Any] = {}

    # 1. Channel-permutation equivariance on 64-ch encoder forward pass
    x_orig = torch.from_numpy(inputs_64_np["x"]).to(device)
    pos_orig = torch.from_numpy(inputs_64_np["channel_positions"]).to(device)
    ch_names = list(adapted_64_batch[0].channel_names)
    rng = np.random.default_rng(seed + 100)
    perm = rng.permutation(len(ch_names))
    inv_perm = np.argsort(perm)
    perm_names = [ch_names[i] for i in perm]

    x_perm = x_orig[:, perm, :].contiguous()
    pos_perm = pos_orig[:, perm, :].contiguous()

    with torch.no_grad():
        tok_orig = encoder(x=x_orig, channel_positions=pos_orig)
        tok_perm = encoder(x=x_perm, channel_positions=pos_perm)

    agg_orig = aggregate_ubm_tokens(
        tok_orig,
        channel_names=ch_names,
        anchor_channels=["C3", "C4", "Cz"],
        time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
    )
    agg_perm = aggregate_ubm_tokens(
        tok_perm,
        channel_names=perm_names,
        anchor_channels=["C3", "C4", "Cz"],
        time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
    )
    unperm_ch_mean = agg_perm["per_channel_mean"][:, inv_perm, :]
    unperm_sel_mean = agg_perm["time_selected_per_channel_mean"][:, inv_perm, :]
    max_abs_diff = float(np.max(np.abs(agg_orig["per_channel_mean"] - unperm_ch_mean)))
    sel_max_abs_diff = float(np.max(np.abs(agg_orig["time_selected_per_channel_mean"] - unperm_sel_mean)))
    report["permutation_equivariance"] = {
        "n_channels": len(ch_names),
        "per_channel_mean_max_abs_diff": round(max_abs_diff, 6),
        "per_channel_mean_cosine_sim": round(_cosine_sim(agg_orig["per_channel_mean"], unperm_ch_mean), 6),
        "sustained_mi_per_channel_max_abs_diff": round(sel_max_abs_diff, 6),
        "sustained_mi_per_channel_cosine_sim": round(
            _cosine_sim(agg_orig["time_selected_per_channel_mean"], unperm_sel_mean), 6
        ),
        "passed": max_abs_diff < 1e-3 and sel_max_abs_diff < 1e-3,
    }

    # 2. Official universal_brain.load_processor("base", device="eeg") parity check
    if raw_recording is not None and raw_recording.exists():
        import mne
        from universal_brain import load_processor  # type: ignore

        with mne.utils.use_log_level("ERROR"):
            if raw_recording.suffix == ".set":
                raw = mne.io.read_raw_eeglab(raw_recording, preload=True, verbose=False)
            else:
                raw = mne.io.read_raw_edf(raw_recording, preload=True, verbose=False)
            rename_map = {c: normalize_channel_name(c) for c in raw.ch_names}
            raw.rename_channels(rename_map)
            # Attach standard 10-05 montage so NeuralSet ChannelPositions can transform head -> MNI
            montage = mne.channels.make_standard_montage("standard_1005")
            raw.set_montage(montage, match_case=False, on_missing="raise")

        starts = [float(w.event_metadata["window_start_s"]) for w in adapted_64_batch]
        processor = load_processor(model_size, device="eeg")
        inputs_off = processor(raw, starts=starts, duration=WINDOW_SECONDS)

        x_off_np = inputs_off["x"].detach().cpu().numpy()
        pos_off_np = inputs_off["channel_positions"].detach().cpu().numpy()
        x_ad_np = inputs_64_np["x"]
        pos_ad_np = inputs_64_np["channel_positions"]

        # Signal correlation across all (window, channel) pairs
        corrs = []
        for b in range(x_ad_np.shape[0]):
            for c in range(x_ad_np.shape[1]):
                r_val = np.corrcoef(x_ad_np[b, c], x_off_np[b, c])[0, 1]
                if np.isfinite(r_val):
                    corrs.append(float(r_val))
        coord_l2_diffs = np.linalg.norm(pos_ad_np[0] - pos_off_np[0], axis=-1)

        with torch.no_grad():
            tok_off = encoder(
                x=inputs_off["x"].to(device),
                channel_positions=inputs_off["channel_positions"].to(device),
            )
            # Also run encoder with adapter's x + official positions to decouple signal vs coord delta
            tok_ad_x_off_pos = encoder(
                x=x_orig,
                channel_positions=inputs_off["channel_positions"].to(device),
            )

        agg_off = aggregate_ubm_tokens(
            tok_off,
            channel_names=ch_names,
            anchor_channels=["C3", "C4", "Cz"],
            time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
        )
        agg_mix = aggregate_ubm_tokens(
            tok_ad_x_off_pos,
            channel_names=ch_names,
            anchor_channels=["C3", "C4", "Cz"],
            time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
        )
        report["official_processor_parity"] = {
            "raw_recording": str(raw_recording),
            "starts_s": starts,
            "official_x_shape": list(x_off_np.shape),
            "official_pos_shape": list(pos_off_np.shape),
            "signal_pearson_r_mean": round(float(np.mean(corrs)), 5),
            "signal_pearson_r_min": round(float(np.min(corrs)), 5),
            "coord_l2_diff_m_mean": round(float(np.mean(coord_l2_diffs)), 5),
            "coord_l2_diff_m_max": round(float(np.max(coord_l2_diffs)), 5),
            "official_pos_norm_range_m": [
                round(float(np.linalg.norm(pos_off_np[0], axis=-1).min()), 5),
                round(float(np.linalg.norm(pos_off_np[0], axis=-1).max()), 5),
            ],
            "adapter_pos_norm_range_m": [
                round(float(np.linalg.norm(pos_ad_np[0], axis=-1).min()), 5),
                round(float(np.linalg.norm(pos_ad_np[0], axis=-1).max()), 5),
            ],
            "token_global_mean_cosine_sim": round(
                _cosine_sim(agg_orig["global_mean"], agg_off["global_mean"]), 5
            ),
            "token_per_channel_cosine_sim": round(
                _cosine_sim(agg_orig["per_channel_mean"], agg_off["per_channel_mean"]), 5
            ),
            "token_sustained_mi_anchor_cosine_sim": round(
                _cosine_sim(agg_orig["time_selected_anchor_mean"], agg_off["time_selected_anchor_mean"]), 5
            ),
            "signal_only_token_global_cosine_sim": round(
                _cosine_sim(agg_mix["global_mean"], agg_off["global_mean"]), 5
            ),
        }
    else:
        report["official_processor_parity"] = {"skipped": True, "reason": "raw_recording not provided"}

    return report


def run_smoke_test(
    *,
    dry_run: bool,
    seed: int,
    output_dir: Path,
    ledger_path: Path = DEFAULT_LEDGER,
    shard_path: Optional[Path] = None,
    raw_recording: Optional[Path] = None,
    channel_counts: Sequence[int] = (64, 32, 16, 8),
    dropout_mode: str = "motor_cortex_keep",
    reference_scheme: str = "native_ref",
    batch_size: int = 2,
    model_size: str = "base",
    planned_est_cu: float = 0.03,
    cu_rate_per_hour: float = DEFAULT_L4_CU_PER_HOUR,
    append_ledger: bool = True,
    repro_only: bool = False,
    verify_official_parity: bool = False,
) -> Dict[str, Any]:
    """Execute 1-batch multi-channel-count smoke test with strict 14.0/16.0 CU guards."""
    t_start = time.perf_counter()
    set_deterministic_seed(seed)

    # Strict ROI-1 / ROI-3 guards before touching GPU
    if not dry_run and not append_ledger:
        raise ValueError(
            "LEDGER_BYPASS_FORBIDDEN: --no-append-ledger is prohibited for real GPU execution."
        )

    budget = enforce_cu_budget(ledger_path, planned_est_cu=0.0 if dry_run else planned_est_cu)
    if not dry_run and budget["halt_gpu"]:
        raise RuntimeError(
            f"CU_HARD_CAP_REACHED: projected={budget['projected_cu']:.4f} >= {CU_HARD_CAP:.1f} CU."
        )
    if not dry_run and budget["freeze_new_ablations"] and not repro_only:
        raise RuntimeError(
            f"CU_STOP_WORK_TRIGGERED: projected={budget['projected_cu']:.4f} >= {CU_STOP_WORK:.1f} CU. "
            "New ablations are frozen; pass --repro-only only for minimal reproduction/figures."
        )

    shard_meta: Dict[str, Any] = {}
    if shard_path is not None:
        cont_200, ch_names, coords_m, bad_mask, events, shard_meta = _load_continuous_from_shard(shard_path)
    else:
        cont_200, ch_names, coords_m, bad_mask, events = _make_synthetic_continuous_recording(seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"checkpoint_seed{seed}.json"

    # Continuous-recording preprocessing -> 8 s event-aligned slicing on CPU (VAL-1)
    prepared: List[Tuple[int, List[Any], Dict[str, Any]]] = []
    for k in channel_counts:
        adapted_all = preprocess_continuous_and_slice(
            continuous_200hz=cont_200,
            channel_names=ch_names,
            coords_m=coords_m,
            events=events,
            target_channels=int(k),
            dropout_mode=dropout_mode,
            seed=seed,
            reference_scheme=reference_scheme,
            bad_channel_mask=bad_mask,
            exclude_foreign_task_intrusion=True,
        )
        adapted_batch = adapted_all[:batch_size]
        if not adapted_batch:
            raise ValueError(f"No clean event-aligned windows available for k={k}.")
        inputs_np = to_ubm_encoder_inputs(adapted_batch, apply_ubm_preprocess=False, as_torch=False)
        prepared.append((int(k), adapted_batch, inputs_np))

    condition_reports: List[Dict[str, Any]] = []

    if dry_run:
        for k, adapted_batch, inputs_np in prepared:
            x_np = inputs_np["x"]
            pos_np = inputs_np["channel_positions"]
            sig_hash = hashlib.sha256(np.round(x_np[:, :, :16], 4).tobytes()).hexdigest()[:16]
            condition_reports.append(
                {
                    "target_channels": k,
                    "kept_channels": adapted_batch[0].channel_names,
                    "input_x_shape": list(x_np.shape),
                    "channel_positions_shape": list(pos_np.shape),
                    "is_ubm_preprocessed_continuous": all(w.is_ubm_preprocessed for w in adapted_batch),
                    "metadata_hash": adapted_batch[0].metadata_hash,
                    "signal_head_hash": sig_hash,
                    "x_abs_max": round(float(np.max(np.abs(x_np))), 5),
                    "forward_ms_per_window": None,
                    "peak_vram_mb": 0.0,
                }
            )
        elapsed = time.perf_counter() - t_start
        result: Dict[str, Any] = {
            "mode": "dry_run_cpu",
            "gpu": "none",
            "model_size": model_size,
            "seed": seed,
            "batch_size": len(prepared[0][1]),
            "dropout_mode": dropout_mode,
            "reference_scheme": reference_scheme,
            "shard_path": str(shard_path) if shard_path else "synthetic_fsaverage_mni305",
            "shard_metadata": shard_meta,
            "conditions": condition_reports,
            "elapsed_seconds": round(elapsed, 6),
            "est_cu": 0.0,
            "budget_status": budget,
            "remaining_holds": [
                hid for hid, info in BLOCKED_HYPOTHESES.items() if info["status"] == "BLOCKED_BY_MANUAL_PDF"
            ],
            "checkpoint_path": str(checkpoint_path),
        }
        payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        checkpoint_path.write_text(payload, encoding="utf-8")
        (output_dir / "smoke_summary.json").write_text(payload, encoding="utf-8")
        return result

    # Real GPU execution path
    try:
        import torch  # type: ignore
        from universal_brain import load_encoder  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Real GPU smoke test requires 'torch' and 'universal_brain'."
        ) from exc

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    t_load0 = time.perf_counter()
    encoder = load_encoder(model_size, device="eeg", progress=False).to(device)
    encoder.eval()
    load_seconds = time.perf_counter() - t_load0

    anchor_set = ["C3", "C4", "Cz"] if dropout_mode == "motor_cortex_keep" else ["Oz", "O1", "O2"]

    for k, adapted_batch, inputs_np in prepared:
        x_t = torch.from_numpy(inputs_np["x"]).to(device)
        pos_t = torch.from_numpy(inputs_np["channel_positions"]).to(device)

        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        with torch.no_grad():
            _ = encoder(x=x_t, channel_positions=pos_t)
        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        n_repeats = 3
        t_fwd0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_repeats):
                tokens = encoder(x=x_t, channel_positions=pos_t)
        if use_cuda:
            torch.cuda.synchronize(device)
        fwd_total_s = time.perf_counter() - t_fwd0
        ms_per_window = (fwd_total_s / (n_repeats * x_t.shape[0])) * 1000.0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2) if use_cuda else 0.0
        )

        agg = aggregate_ubm_tokens(
            tokens,
            channel_names=adapted_batch[0].channel_names,
            anchor_channels=anchor_set,
            n_time_patches=UBM_TIME_PATCHES_PER_WINDOW,
            time_patch_indices=SUSTAINED_MI_TIME_PATCH_INDICES,
        )
        condition_reports.append(
            {
                "target_channels": k,
                "kept_channels": adapted_batch[0].channel_names if k <= 16 else f"{k}_channels",
                "input_x_shape": list(x_t.shape),
                "channel_positions_shape": list(pos_t.shape),
                "output_tokens_shape": list(tokens.shape),
                "global_mean_shape": list(agg["global_mean"].shape),
                "per_channel_mean_shape": list(agg["per_channel_mean"].shape),
                "anchor_channels_used": agg["anchor_channels_used"],
                "anchor_mean_shape": list(agg["anchor_mean"].shape) if agg["anchor_mean"] is not None else None,
                "time_patch_indices_used": agg["time_patch_indices_used"],
                "time_selected_anchor_mean_shape": (
                    list(agg["time_selected_anchor_mean"].shape)
                    if agg["time_selected_anchor_mean"] is not None
                    else None
                ),
                "tokens_finite": bool(torch.isfinite(tokens).all().item()),
                "forward_ms_per_window": round(ms_per_window, 3),
                "peak_vram_mb": round(peak_vram_mb, 2),
                "metadata_hash": adapted_batch[0].metadata_hash,
            }
        )

    parity_report: Dict[str, Any] = {}
    if verify_official_parity:
        entry_64 = next((item for item in prepared if item[0] == 64), prepared[0])
        parity_report = _run_official_parity_and_equivariance(
            encoder=encoder,
            model_size=model_size,
            device=device,
            raw_recording=raw_recording,
            adapted_64_batch=entry_64[1],
            inputs_64_np=entry_64[2],
            seed=seed,
        )

    elapsed = time.perf_counter() - t_start
    minutes = elapsed / 60.0
    est_cu = round((minutes / 60.0) * cu_rate_per_hour, 6) if use_cuda else 0.0

    result = {
        "mode": "real_gpu_forward" if use_cuda else "real_cpu_forward",
        "gpu": gpu_name,
        "model_size": model_size,
        "seed": seed,
        "batch_size": len(prepared[0][1]),
        "dropout_mode": dropout_mode,
        "reference_scheme": reference_scheme,
        "repro_only": repro_only,
        "shard_path": str(shard_path) if shard_path else "synthetic_fsaverage_mni305",
        "model_load_seconds": round(load_seconds, 3),
        "elapsed_seconds": round(elapsed, 3),
        "elapsed_minutes": round(minutes, 4),
        "cu_rate_per_hour": cu_rate_per_hour,
        "est_cu": est_cu,
        "conditions": condition_reports,
        "parity_and_equivariance": parity_report,
        "remaining_holds": [
            hid for hid, info in BLOCKED_HYPOTHESES.items() if info["status"] == "BLOCKED_BY_MANUAL_PDF"
        ],
        "checkpoint_path": str(checkpoint_path),
    }

    payload_bytes = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if use_cuda:
        updated_budget = append_cu_ledger(
            ledger_path=ledger_path,
            phase="P1_round3_parity" if verify_official_parity else "P1",
            gpu=gpu_name,
            minutes=minutes,
            est_cu=est_cu,
            artifact_payload=payload_bytes,
        )
        result["budget_status"] = updated_budget
    else:
        result["budget_status"] = enforce_cu_budget(ledger_path)

    final_payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    checkpoint_path.write_text(final_payload, encoding="utf-8")
    (output_dir / "smoke_summary.json").write_text(final_payload, encoding="utf-8")
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="UBM GPU 1-batch smoke test & official parity runner")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard", type=Path, default=None)
    parser.add_argument("--raw-recording", type=Path, default=None)
    parser.add_argument("--channel-counts", type=int, nargs="+", default=[64, 32, 16, 8])
    parser.add_argument(
        "--dropout-mode",
        type=str,
        default="motor_cortex_keep",
        choices=["uniform", "random", "motor_cortex_drop", "motor_cortex_keep"],
    )
    parser.add_argument(
        "--reference-scheme",
        type=str,
        default="native_ref",
        choices=["native_ref", "post_dropout_car_k"],
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--model-size", type=str, default="base", choices=["xtiny", "tiny", "small", "base"])
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/smoke_round3"))
    parser.add_argument("--cu-rate-per-hour", type=float, default=DEFAULT_L4_CU_PER_HOUR)
    parser.add_argument("--repro-only", action="store_true", help="Required to run when projected_cu >= 14.0")
    parser.add_argument("--verify-official-parity", action="store_true")
    parser.add_argument("--no-append-ledger", action="store_true", help="Allowed ONLY with --dry-run")
    args = parser.parse_args(argv)

    result = run_smoke_test(
        dry_run=args.dry_run,
        seed=args.seed,
        output_dir=args.output_dir,
        ledger_path=args.ledger,
        shard_path=args.shard,
        raw_recording=args.raw_recording,
        channel_counts=args.channel_counts,
        dropout_mode=args.dropout_mode,
        reference_scheme=args.reference_scheme,
        batch_size=args.batch_size,
        model_size=args.model_size,
        cu_rate_per_hour=args.cu_rate_per_hour,
        append_ledger=not args.no_append_ledger,
        repro_only=args.repro_only,
        verify_official_parity=args.verify_official_parity,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
