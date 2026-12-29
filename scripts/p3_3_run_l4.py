#!/usr/bin/env python3
"""P3-3 Colab CLI L4 batch runner (Montage template sensitivity & diagnostics, 26 saved passes + 2 transient pc64 warmup passes).

Strictly enforces AGENTS.md, configs/exp_matrix.yaml, reviews/p4_claim_audit.md,
and src/p3_runner_common.py:
- Invokes `run_gpu_stage("p3_3_montage_template_and_diagnostics", ...)` exclusively
  (no direct `enforce_cu_budget` or `append_cu_ledger` calls).
- Contingency-adjusted reservation: `planned_est_cu = 4.65 CU` with
  `contingency_reallocation_cu = 1.35 CU` (effective stage cap 4.65 CU; Watchdog ~102.2 min
  at 2.73 CU/hr; projected_cu ~9.34 CU <= 14.0 CU stop-work).
- Runs Step (0) fresh-VM transient 2-pass `fsaverage_1005` K=64 (`native_ref`, `car_64`)
  warmup into `/content/ref_64ch/` (NOT saved/re-downloaded as an output pass) and verifies
  deterministic parity (`max_abs_diff <= 1e-4`) against P3-2's saved `global_mean` and
  `time_selected_global_mean`.
- Executes the 26 saved output passes in priority order across 4 logical chunks:
  - D (3 passes): `fsaverage_1005`, `native_ref`, `coord_shuffled_3d`, K=64, seeds [701, 702, 703]
  - C (6 passes): `fsaverage_1005`, `pre_dropout_car_64` (CONF-1 leak), `motor_cortex_drop` & `uniform`, K={32,16,8}
  - A (10 passes): `standard_1005`, `native_ref`, shared K=64 FIRST, then `uniform`, `motor_cortex_keep`, `motor_cortex_drop` x K={32,16,8}
  - B (7 passes): `standard_1005`, `post_dropout_car_k`, shared K=64 FIRST, then `uniform`, `motor_cortex_keep` x K={32,16,8}
- Caches preprocessed continuous 64ch waveforms (`native_ref` and `car_64`) in VM RAM
  to avoid redundant CPU bandpass/notch filtering across passes.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.p3_2_run_l4 import (  # noqa: E402
    CHANNEL_SETS_MANIFEST,
    DEFAULT_L4_RATE,
    DIRECT_BUNDLE_PATH,
    EXPECTED_SHARDS,
    EXPECTED_WINDOWS,
    MAX_PART_SIZE_MB,
    MIN_PART_SIZE_MB,
    OPENNEURO_S3_BASE,
    REMOTE_DIRECT_INGEST_SCRIPT,
    TRANSFER_PART_BYTES,
    _atomic_copy_file,
    _atomic_write_bytes,
    _extract_json_marker,
    _run_colab,
    build_direct_ingest_bundle,
    build_parts_from_file,
    query_colab_usage,
)
from src.config_loader import load_experiment_config  # noqa: E402
from src.data.shard_builder import compute_file_sha256  # noqa: E402
from src.p3_runner_common import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_LEDGER,
    DEFAULT_RESERVATIONS_PATH,
    DEFAULT_SHARD_MANIFEST_PATH,
    get_cu_budget_status,
    list_open_reservations,
    reconcile_cu_reservation,
    run_gpu_stage,
)

STAGE_ID = "p3_3_montage_template_and_diagnostics"
EMBEDDINGS_ROOT = Path("runs/p3_3_embeddings")
CHECKPOINT_MANIFEST_PATH = EMBEDDINGS_ROOT / "checkpoint_manifest.json"
WARMUP_PARITY_PATH = EMBEDDINGS_ROOT / "warmup_parity.json"
WORK_DIR = Path("runs/p3_3_work")
P3_2_NATIVE_64_NPZ = Path(
    "runs/p3_2_embeddings/C1/fsaverage_1005__native_ref__uniform__k64__seednone/all_shards.npz"
)
P3_2_CAR_64_NPZ = Path(
    "runs/p3_2_embeddings/C1/fsaverage_1005__post_dropout_car_k__uniform__k64__seednone/all_shards.npz"
)

CHUNK_ORDER = ("D", "C", "A", "B")
EXPECTED_OUTPUT_PASSES = 26
EXPECTED_K_HISTOGRAM = {64: 5, 32: 7, 16: 7, 8: 7}
PARITY_MAX_ABS_DIFF_TOL = 1e-4

# Base stage cap = 3.30 CU; 1.35 CU (res_620d059e42e7) + 0.15 CU (res_641a9590e826) already allocated = 4.80 CU cap.
# Prior reconciled spend for P3-3 = 0.23 + 0.13 = 0.36 CU -> 0.36 + 4.42 = 4.78 <= 4.80 CU; Watchdog ~97.1 min.
CONTINGENCY_REALLOCATION_CU = 0.0
SINGLE_SESSION_PLANNED_CU = 4.42


def condition_key(template: str, ref: str, mode: str, k: int, seed: Optional[int]) -> str:
    seed_str = "none" if seed is None else str(seed)
    return f"{template}__{ref}__{mode}__k{k}__seed{seed_str}"


def build_warmup_specs(manifest_path: Path = CHANNEL_SETS_MANIFEST) -> List[Dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ch_order: List[str] = list(manifest["channel_order"])
    kept_64 = list(range(len(ch_order)))
    return [
        {
            "condition_key": condition_key("fsaverage_1005", ref, "uniform", 64, None),
            "template": "fsaverage_1005",
            "reference_scheme": ref,
            "mode": "uniform",
            "target_channels": 64,
            "seed": None,
            "kept_indices": kept_64,
            "channel_names": ch_order,
            "anchor_channels": ["Cz"],
        }
        for ref in ("native_ref", "post_dropout_car_k")
    ]


def build_p3_3_chunks(manifest_path: Path = CHANNEL_SETS_MANIFEST) -> Dict[str, List[Dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ch_order: List[str] = list(manifest["channel_order"])
    idx_map: Dict[Tuple[str, int, Optional[int]], List[int]] = {}
    for entry in manifest["entries"]:
        key = (str(entry["mode"]), int(entry["target_channels"]), entry["seed"])
        idx_map[key] = [int(i) for i in entry["kept_indices"]]

    def _spec(
        chunk_id: str,
        template: str,
        ref: str,
        mode: str,
        k: int,
        seed: Optional[int],
    ) -> Dict[str, Any]:
        if mode == "coord_shuffled_3d":
            kept = list(range(len(ch_order)))
            anchors = ["Cz"]
        else:
            kept = idx_map[(mode, k, seed)]
            if mode == "uniform":
                anchors = ["Cz"]
            elif mode == "motor_cortex_keep":
                anchors = ["C3", "C4", "Cz"]
            elif mode == "motor_cortex_drop":
                anchors = ["O1", "O2", "Oz"]
            else:
                raise ValueError(f"Unsupported mode: {mode}")
        return {
            "chunk_id": chunk_id,
            "condition_key": condition_key(template, ref, mode, k, seed),
            "template": template,
            "reference_scheme": ref,
            "mode": mode,
            "target_channels": int(k),
            "seed": seed,
            "kept_indices": kept,
            "channel_names": [ch_order[i] for i in kept],
            "anchor_channels": anchors,
        }

    # Priority order per reviews/p4_claim_audit.md §4.3:
    # (1) D: coord_shuffled_3d (3 passes, fsaverage_1005, K=64, seeds 701/702/703)
    d_specs = [
        _spec("D", "fsaverage_1005", "native_ref", "coord_shuffled_3d", 64, seed)
        for seed in (701, 702, 703)
    ]

    # (2) C: pre_dropout_car_64 (6 passes, fsaverage_1005, motor_cortex_drop & uniform, K=32/16/8)
    c_specs: List[Dict[str, Any]] = []
    for mode in ("motor_cortex_drop", "uniform"):
        for k in (32, 16, 8):
            c_specs.append(_spec("C", "fsaverage_1005", "pre_dropout_car_64", mode, k, None))

    # (3) A: standard_1005 native_ref (10 passes: shared K=64 FIRST, then 9 reduced-K)
    a_specs: List[Dict[str, Any]] = [_spec("A", "standard_1005", "native_ref", "uniform", 64, None)]
    for mode in ("uniform", "motor_cortex_keep", "motor_cortex_drop"):
        for k in (32, 16, 8):
            a_specs.append(_spec("A", "standard_1005", "native_ref", mode, k, None))

    # (4) B: standard_1005 post_dropout_car_k (7 passes: shared K=64 FIRST, then 6 reduced-K)
    b_specs: List[Dict[str, Any]] = [
        _spec("B", "standard_1005", "post_dropout_car_k", "uniform", 64, None)
    ]
    for mode in ("uniform", "motor_cortex_keep"):
        for k in (32, 16, 8):
            b_specs.append(_spec("B", "standard_1005", "post_dropout_car_k", mode, k, None))

    chunks = {"D": d_specs, "C": c_specs, "A": a_specs, "B": b_specs}
    all_specs = [s for cid in CHUNK_ORDER for s in chunks[cid]]
    if len(all_specs) != EXPECTED_OUTPUT_PASSES:
        raise ValueError(f"Expected {EXPECTED_OUTPUT_PASSES} P3-3 passes, got {len(all_specs)}")
    k_hist = {64: 0, 32: 0, 16: 0, 8: 0}
    for s in all_specs:
        k_hist[int(s["target_channels"])] += 1
    if k_hist != EXPECTED_K_HISTOGRAM:
        raise ValueError(f"Expected K histogram {EXPECTED_K_HISTOGRAM}, got {k_hist}")
    return chunks


def load_checkpoint_manifest() -> Dict[str, Any]:
    if not CHECKPOINT_MANIFEST_PATH.exists():
        return {
            "stage_id": STAGE_ID,
            "expected_passes": EXPECTED_OUTPUT_PASSES,
            "expected_k_histogram": {str(k): v for k, v in EXPECTED_K_HISTOGRAM.items()},
            "expected_shards_per_pass": EXPECTED_SHARDS,
            "expected_windows_per_pass": EXPECTED_WINDOWS,
            "warmup_parity": None,
            "conditions": {},
        }
    return json.loads(CHECKPOINT_MANIFEST_PATH.read_text(encoding="utf-8"))


def save_checkpoint_manifest(manifest: Dict[str, Any]) -> None:
    manifest["updated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _atomic_write_bytes(
        CHECKPOINT_MANIFEST_PATH,
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )


def is_condition_complete(ck_manifest: Dict[str, Any], cond_key: str) -> bool:
    rec = ck_manifest.get("conditions", {}).get(cond_key)
    if not rec:
        return False
    npz_path = PROJECT_ROOT / str(rec.get("file_path", ""))
    if not npz_path.exists():
        return False
    if int(rec.get("completed_shards", 0)) != EXPECTED_SHARDS:
        return False
    if int(rec.get("total_windows", 0)) != EXPECTED_WINDOWS:
        return False
    if not bool(rec.get("tokens_finite", False)):
        return False
    return compute_file_sha256(npz_path) == str(rec.get("sha256", ""))


def build_p3_2_ref_parity_tar(out_tar: Path) -> Dict[str, Any]:
    """Package P3-2 64ch native_ref and car_64 global_mean / time_selected_global_mean for VM parity check."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    refs = {
        "native_ref": PROJECT_ROOT / P3_2_NATIVE_64_NPZ,
        "post_dropout_car_k": PROJECT_ROOT / P3_2_CAR_64_NPZ,
    }
    meta: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        with tarfile.open(out_tar, "w") as tf:
            for ref_name, src_npz in refs.items():
                if not src_npz.is_file():
                    raise FileNotFoundError(f"Missing P3-2 64ch baseline: {src_npz}")
                with np.load(src_npz, allow_pickle=False) as z:
                    gm_full = z["global_mean"].astype(np.float32)
                    gm_sust = z["time_selected_global_mean"].astype(np.float32)
                sub_npz = td_p / f"p3_2_{ref_name}_gm64.npz"
                np.savez(sub_npz, global_mean=gm_full, time_selected_global_mean=gm_sust)
                tf.add(sub_npz, arcname=sub_npz.name)
                meta[ref_name] = {
                    "source_path": str(src_npz.relative_to(PROJECT_ROOT)),
                    "source_sha256": compute_file_sha256(src_npz),
                    "gm_shape": list(gm_full.shape),
                }
    return {
        "tar_path": str(out_tar),
        "tar_sha256": compute_file_sha256(out_tar),
        "tar_bytes": out_tar.stat().st_size,
        "refs": meta,
    }


REMOTE_WARMUP_SCRIPT = r"""
import hashlib
import json
import tarfile
import time
from pathlib import Path
import mne
import numpy as np
from scipy import signal
import torch
from universal_brain import load_encoder, load_processor

t0 = time.perf_counter()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)

meta = json.loads(Path("/content/p3_3_warmup_meta.json").read_text(encoding="utf-8"))
shard_ids = meta["shard_ids"]
batch_size = int(meta.get("batch_size", 32))
parity_tol = float(meta.get("parity_tol", 1e-4))
warmup_specs = meta["warmup_specs"]
part_names = meta["parity_part_names"]
part_sha256s = meta["parity_part_sha256s"]
expected_tar_sha = meta["parity_tar_sha256"]
sustained_idx = [1, 2, 3, 4, 5, 6, 7]
sfreq = 200.0
window_samples = 1600
n_time_patches = 16
bandpass_hz = (0.1, 75.0)
notch_hz = (50.0, 60.0)
clip_val = 20.0

# Reassemble P3-2 parity reference tar (uploaded directly to /content/)
parts_dir = Path("/content")
tar_path = Path("/content/p3_2_parity_gm64.tar")
h = hashlib.sha256()
with tar_path.open("wb") as fout:
    for nm in part_names:
        data = (parts_dir / nm).read_bytes()
        got_psha = hashlib.sha256(data).hexdigest()
        if got_psha != part_sha256s[nm]:
            raise RuntimeError(f"PARITY_PART_SHA_MISMATCH({nm})")
        h.update(data)
        fout.write(data)
if h.hexdigest() != expected_tar_sha:
    raise RuntimeError(f"PARITY_TAR_SHA_MISMATCH: expected={expected_tar_sha} actual={h.hexdigest()}")
parity_dir = Path("/content/p3_2_parity_gm64")
parity_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_path, "r") as tf:
    tf.extractall(parity_dir)
tar_path.unlink(missing_ok=True)
for nm in part_names:
    (parts_dir / nm).unlink(missing_ok=True)

# Load encoder
t_load0 = time.perf_counter()
encoder = load_encoder("base", device="eeg", progress=False).to(device=device, dtype=torch.float32)
encoder.eval()
model_load_sec = time.perf_counter() - t_load0

# Compute standard_1005 coordinates via official load_processor("base", device="eeg") (matches P1 Round 3)
ch_order = list(warmup_specs[0]["channel_names"])
with mne.utils.use_log_level("ERROR"):
    info = mne.create_info(ch_names=ch_order, sfreq=sfreq, ch_types="eeg")
    n_dummy = int(40.0 * sfreq)  # >= 33.0 s required by neuralset 0.1 Hz FIR highpass
    t_dummy = np.linspace(0.0, n_dummy / sfreq, n_dummy, endpoint=False, dtype=np.float64)
    dummy_sig = 1e-5 * np.sin(2.0 * np.pi * 10.0 * t_dummy)[None, :] * np.ones((len(ch_order), 1), dtype=np.float64)
    dummy_raw = mne.io.RawArray(dummy_sig, info, verbose=False)
    montage = mne.channels.make_standard_montage("standard_1005")
    dummy_raw.set_montage(montage, match_case=False, on_missing="raise")
processor = load_processor("base", device="eeg")
proc_out = processor(dummy_raw, starts=[0.0], duration=8.0)
std_coords_m = proc_out["channel_positions"][0].detach().cpu().numpy().astype(np.float32)
if std_coords_m.shape != (64, 3) or not np.isfinite(std_coords_m).all():
    raise RuntimeError(f"Invalid standard_1005 coords shape/finiteness: {std_coords_m.shape}")

# Verify coords against first shard fsaverage_1005 coords
shards_dir = Path("/content/shards_extracted")
with np.load(shards_dir / f"{shard_ids[0]}.npz", allow_pickle=False) as z0:
    fs_coords_m = z0["coords_m"].astype(np.float32)
coord_l2_diffs = np.linalg.norm(fs_coords_m - std_coords_m, axis=-1)
coord_mean_diff = float(coord_l2_diffs.mean())
coord_max_diff = float(coord_l2_diffs.max())
if not (0.005 <= coord_mean_diff <= 0.025):
    raise RuntimeError(f"Unexpected standard_1005 vs fsaverage_1005 coord diff mean={coord_mean_diff:.6f} m")
np.save(Path("/content/standard_1005_coords_m.npy"), std_coords_m)

nyq = 0.5 * sfreq
sos_bp = signal.butter(4, [bandpass_hz[0] / nyq, bandpass_hz[1] / nyq], btype="bandpass", output="sos")
notch_ba = [signal.iirnotch(f0 / nyq, Q=30.0) for f0 in notch_hz if 0.0 < f0 < nyq]

def preprocess_ubm(arr_2d):
    x = np.asarray(arr_2d, dtype=np.float64)
    filt = signal.sosfiltfilt(sos_bp, x, axis=-1)
    for b, a in notch_ba:
        filt = signal.filtfilt(b, a, filt, axis=-1)
    med = np.median(filt, axis=-1, keepdims=True)
    q75 = np.percentile(filt, 75, axis=-1, keepdims=True)
    q25 = np.percentile(filt, 25, axis=-1, keepdims=True)
    iqr = q75 - q25
    scale = np.where(iqr > 1e-12, iqr, 1.0)
    return np.clip((filt - med) / scale, -clip_val, clip_val).astype(np.float32, copy=False)

def slice_clean_windows(pre_cont, events_raw):
    target_set = {"T1", "T2"}
    total_samples = pre_cont.shape[-1]
    out = []
    for i, ev in enumerate(events_raw):
        label = str(ev["canonical_label"])
        if label not in target_set:
            continue
        onset_s = float(ev["onset_s"])
        start = int(round(onset_s * sfreq))
        stop = start + window_samples
        if start < 0 or stop > total_samples:
            continue
        win_end_s = onset_s + 8.0
        intruded = False
        for j, other in enumerate(events_raw):
            if j == i:
                continue
            ol = str(other["canonical_label"])
            if ol not in target_set:
                continue
            os_ = float(other["onset_s"])
            if onset_s < os_ < win_end_s:
                intruded = True
                break
        if intruded:
            continue
        out.append((pre_cont[:, start:stop], label, onset_s))
    return out

def cos_sim_flat(a, b):
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    den = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / den) if den > 1e-12 else 0.0

ref_dir = Path("/content/ref_64ch")
ref_dir.mkdir(parents=True, exist_ok=True)
parity_results = {}

for spec in warmup_specs:
    tw0 = time.perf_counter()
    ref = spec["reference_scheme"]
    x_list = []
    pos_list = []
    for sid in shard_ids:
        with np.load(shards_dir / f"{sid}.npz", allow_pickle=False) as z:
            cont = z["continuous_200hz"].astype(np.float32)
            coords = z["coords_m"].astype(np.float32)
            bad_mask = [bool(v) for v in z["bad_channel_mask"].tolist()]
            if any(bad_mask):
                raise RuntimeError(f"Non-false bad_channel_mask in {sid}")
            events_raw = json.loads(str(z["events_json"].item()))
        if ref == "post_dropout_car_k":
            cont = cont - cont.mean(axis=0, keepdims=True)
        pre_cont = preprocess_ubm(cont)
        for w_arr, _, _ in slice_clean_windows(pre_cont, events_raw):
            x_list.append(w_arr)
            pos_list.append(coords)

    n_win = len(x_list)
    if n_win != 4450:
        raise RuntimeError(f"warmup {ref}: expected 4450 windows, got {n_win}")
    x_all = np.stack(x_list, axis=0).astype(np.float32)
    pos_all = np.stack(pos_list, axis=0).astype(np.float32)

    g_full = np.empty((n_win, 768), dtype=np.float32)
    g_sust = np.empty((n_win, 768), dtype=np.float32)
    pc_full = np.empty((n_win, 64, 768), dtype=np.float32)
    pc_sust = np.empty((n_win, 64, 768), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_win, batch_size):
            end = min(start + batch_size, n_win)
            xb = torch.from_numpy(x_all[start:end]).to(device=device, dtype=torch.float32)
            pb = torch.from_numpy(pos_all[start:end]).to(device=device, dtype=torch.float32)
            tok = encoder(x=xb, channel_positions=pb)
            bs = end - start
            reshaped = tok.view(bs, 64, n_time_patches, 768)
            g_full[start:end] = tok.mean(dim=1).cpu().numpy()
            t_sub = reshaped[:, :, sustained_idx, :]
            g_sust[start:end] = t_sub.mean(dim=(1, 2)).cpu().numpy()
            pc_full[start:end] = reshaped.mean(dim=2).cpu().numpy()
            pc_sust[start:end] = t_sub.mean(dim=2).cpu().numpy()

    torch.cuda.synchronize(device)
    np.savez(ref_dir / f"fsaverage_1005_{ref}_pc64.npz", pc_full=pc_full, pc_sust=pc_sust)

    with np.load(parity_dir / f"p3_2_{ref}_gm64.npz", allow_pickle=False) as zp:
        p32_gm_full = zp["global_mean"].astype(np.float32)
        p32_gm_sust = zp["time_selected_global_mean"].astype(np.float32)

    full_max_diff = float(np.max(np.abs(g_full - p32_gm_full)))
    sust_max_diff = float(np.max(np.abs(g_sust - p32_gm_sust)))
    full_cos = cos_sim_flat(g_full, p32_gm_full)
    sust_cos = cos_sim_flat(g_sust, p32_gm_sust)
    passed = (full_max_diff <= parity_tol) and (sust_max_diff <= parity_tol)
    parity_results[ref] = {
        "global_mean_max_abs_diff": round(full_max_diff, 8),
        "time_selected_global_mean_max_abs_diff": round(sust_max_diff, 8),
        "global_mean_cosine_sim": round(full_cos, 8),
        "time_selected_global_mean_cosine_sim": round(sust_cos, 8),
        "tolerance": parity_tol,
        "passed": passed,
        "elapsed_seconds": round(time.perf_counter() - tw0, 2),
    }
    print(f"WARMUP:{ref}:full_diff={full_max_diff:.2e}:sust_diff={sust_max_diff:.2e}:pass={passed}", flush=True)
    if not passed:
        raise RuntimeError(
            f"WARMUP_PARITY_FAILED({ref}): full_max_diff={full_max_diff}, sust_max_diff={sust_max_diff}, tol={parity_tol}"
        )

print("WARMUP_RESULT_JSON:" + json.dumps({
    "gpu_name": gpu_name,
    "model_load_seconds": round(model_load_sec, 3),
    "standard_1005_coord_l2_diff_m_mean": round(coord_mean_diff, 6),
    "standard_1005_coord_l2_diff_m_max": round(coord_max_diff, 6),
    "parity": parity_results,
    "all_passed": all(v["passed"] for v in parity_results.values()),
    "elapsed_seconds": round(time.perf_counter() - t0, 3),
}), flush=True)
"""


REMOTE_RUN_CHUNK_SCRIPT = r"""
import hashlib
import json
import tarfile
import time
from pathlib import Path
import numpy as np
from scipy import signal
import torch
from universal_brain import load_encoder

t_total0 = time.perf_counter()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)

meta = json.loads(Path("/content/p3_3_chunk_meta.json").read_text(encoding="utf-8"))
chunk_id = meta["chunk_id"]
conditions = meta["conditions"]
shard_ids = meta["shard_ids"]
batch_size = int(meta.get("batch_size", 32))
part_bytes = int(meta.get("part_bytes", 6 * 1024 * 1024))
sustained_idx = [1, 2, 3, 4, 5, 6, 7]
sfreq = 200.0
window_samples = 1600
n_time_patches = 16
bandpass_hz = (0.1, 75.0)
notch_hz = (50.0, 60.0)
clip_val = 20.0

t_load0 = time.perf_counter()
encoder = load_encoder("base", device="eeg", progress=False).to(device=device, dtype=torch.float32)
encoder.eval()
model_load_sec = time.perf_counter() - t_load0

nyq = 0.5 * sfreq
sos_bp = signal.butter(4, [bandpass_hz[0] / nyq, bandpass_hz[1] / nyq], btype="bandpass", output="sos")
notch_ba = [signal.iirnotch(f0 / nyq, Q=30.0) for f0 in notch_hz if 0.0 < f0 < nyq]

def preprocess_ubm(arr_2d):
    x = np.asarray(arr_2d, dtype=np.float64)
    filt = signal.sosfiltfilt(sos_bp, x, axis=-1)
    for b, a in notch_ba:
        filt = signal.filtfilt(b, a, filt, axis=-1)
    med = np.median(filt, axis=-1, keepdims=True)
    q75 = np.percentile(filt, 75, axis=-1, keepdims=True)
    q25 = np.percentile(filt, 25, axis=-1, keepdims=True)
    iqr = q75 - q25
    scale = np.where(iqr > 1e-12, iqr, 1.0)
    return np.clip((filt - med) / scale, -clip_val, clip_val).astype(np.float32, copy=False)

def slice_clean_windows(pre_cont, events_raw):
    target_set = {"T1", "T2"}
    total_samples = pre_cont.shape[-1]
    out = []
    for i, ev in enumerate(events_raw):
        label = str(ev["canonical_label"])
        if label not in target_set:
            continue
        onset_s = float(ev["onset_s"])
        start = int(round(onset_s * sfreq))
        stop = start + window_samples
        if start < 0 or stop > total_samples:
            continue
        win_end_s = onset_s + 8.0
        intruded = False
        for j, other in enumerate(events_raw):
            if j == i:
                continue
            ol = str(other["canonical_label"])
            if ol not in target_set:
                continue
            os_ = float(other["onset_s"])
            if onset_s < os_ < win_end_s:
                intruded = True
                break
        if intruded:
            continue
        out.append((pre_cont[:, start:stop], label, onset_s))
    return out

def per_ch_cosine(a_np, b_np):
    a = np.asarray(a_np, dtype=np.float32)
    b = np.asarray(b_np, dtype=np.float32)
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.where(den > 1e-12, num / den, 0.0).astype(np.float32)

shards_dir = Path("/content/shards_extracted")
std_coords_m = np.load(Path("/content/standard_1005_coords_m.npy")).astype(np.float32)

shards_cache = []
for sid in shard_ids:
    with np.load(shards_dir / f"{sid}.npz", allow_pickle=False) as z:
        cont = z["continuous_200hz"].astype(np.float32)
        fs_coords = z["coords_m"].astype(np.float32)
        bad_mask = [bool(v) for v in z["bad_channel_mask"].tolist()]
        if any(bad_mask):
            raise RuntimeError(f"Non-false bad_channel_mask in {sid}")
        events_raw = json.loads(str(z["events_json"].item()))
    sub = sid.split("_run-")[0]
    run_n = int(sid.split("_run-")[1])
    # Cache both raw continuous and 64ch-CAR continuous for fast reuse
    shards_cache.append((sid, sub, run_n, cont, fs_coords, events_raw))

# Precompute preprocessed 64ch waveforms once when needed inside this chunk
pre_cache = {}
def get_preprocessed_full(mode_key):
    if mode_key in pre_cache:
        return pre_cache[mode_key]
    items = []
    for sid, sub, run_n, cont, fs_coords, events_raw in shards_cache:
        arr = cont - cont.mean(axis=0, keepdims=True) if mode_key == "car64" else cont
        items.append(preprocess_ubm(arr))
    pre_cache[mode_key] = items
    return items

ref_dir = Path("/content/ref_64ch")
out_dir = Path("/content/p3_3_out") / chunk_id
out_dir.mkdir(parents=True, exist_ok=True)

def load_ref64(template, ref_name):
    with np.load(ref_dir / f"{template}_{ref_name}_pc64.npz", allow_pickle=False) as z:
        return z["pc_full"], z["pc_sust"]

cond_summaries = []
for ci, cond in enumerate(conditions):
    tc0 = time.perf_counter()
    ckey = cond["condition_key"]
    template = cond["template"]
    ref = cond["reference_scheme"]
    mode = cond["mode"]
    seed = cond["seed"]
    kept = [int(i) for i in cond["kept_indices"]]
    ch_names_k = list(cond["channel_names"])
    anchors = list(cond["anchor_channels"])
    k = int(cond["target_channels"])
    name_to_idx = {nm: idx for idx, nm in enumerate(ch_names_k)}
    a_idx = [name_to_idx[a] for a in anchors if a in name_to_idx]
    a_used = [a for a in anchors if a in name_to_idx]

    perm = None
    if mode == "coord_shuffled_3d":
        perm = np.random.default_rng(int(seed)).permutation(64)

    use_pre_native = (ref == "native_ref" and k == 64)
    use_pre_car64 = (ref == "pre_dropout_car_64")
    pre_full_list = None
    if use_pre_native:
        pre_full_list = get_preprocessed_full("native")
    elif use_pre_car64:
        pre_full_list = get_preprocessed_full("car64")

    x_list = []
    pos_list = []
    w_shard_ids = []
    w_subjects = []
    w_runs = []
    w_labels = []
    w_onsets = []
    w_counts = []

    for si, (sid, sub, run_n, cont, fs_coords, events_raw) in enumerate(shards_cache):
        if pre_full_list is not None:
            pre_cont = pre_full_list[si][kept]
        else:
            sub_cont = cont[kept]
            if ref == "post_dropout_car_k":
                sub_cont = sub_cont - sub_cont.mean(axis=0, keepdims=True)
            pre_cont = preprocess_ubm(sub_cont)
        wins = slice_clean_windows(pre_cont, events_raw)
        base_coords = std_coords_m if template == "standard_1005" else fs_coords
        pos_k = base_coords[kept].astype(np.float32)
        if perm is not None:
            pos_k = pos_k[perm]
        w_counts.append(len(wins))
        for w_arr, w_lab, w_ons in wins:
            x_list.append(w_arr)
            pos_list.append(pos_k)
            w_shard_ids.append(sid)
            w_subjects.append(sub)
            w_runs.append(run_n)
            w_labels.append(w_lab)
            w_onsets.append(w_ons)

    n_win = len(x_list)
    if n_win != 4450:
        raise RuntimeError(f"{ckey}: expected 4450 windows, got {n_win}")

    x_all = np.stack(x_list, axis=0).astype(np.float32)
    pos_all = np.stack(pos_list, axis=0).astype(np.float32)

    g_full = np.empty((n_win, 768), dtype=np.float32)
    g_sust = np.empty((n_win, 768), dtype=np.float32)
    a_full = np.empty((n_win, 768), dtype=np.float32) if a_idx else np.empty((0, 768), dtype=np.float32)
    a_sust = np.empty((n_win, 768), dtype=np.float32) if a_idx else np.empty((0, 768), dtype=np.float32)
    pc_full = np.empty((n_win, k, 768), dtype=np.float32)
    pc_sust = np.empty((n_win, k, 768), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_win, batch_size):
            end = min(start + batch_size, n_win)
            xb = torch.from_numpy(x_all[start:end]).to(device=device, dtype=torch.float32)
            pb = torch.from_numpy(pos_all[start:end]).to(device=device, dtype=torch.float32)
            tok = encoder(x=xb, channel_positions=pb)
            bs = end - start
            reshaped = tok.view(bs, k, n_time_patches, 768)
            g_full[start:end] = tok.mean(dim=1).cpu().numpy()
            t_sub = reshaped[:, :, sustained_idx, :]
            g_sust[start:end] = t_sub.mean(dim=(1, 2)).cpu().numpy()
            if a_idx:
                a_full[start:end] = reshaped[:, a_idx, :, :].mean(dim=(1, 2)).cpu().numpy()
                a_sust[start:end] = t_sub[:, a_idx, :, :].mean(dim=(1, 2)).cpu().numpy()
            pc_full[start:end] = reshaped.mean(dim=2).cpu().numpy()
            pc_sust[start:end] = t_sub.mean(dim=2).cpu().numpy()

    torch.cuda.synchronize(device)
    if k == 64 and template == "standard_1005":
        np.savez(ref_dir / f"{template}_{ref}_pc64.npz", pc_full=pc_full, pc_sust=pc_sust)

    # Reference selection for per-channel surviving token cosine similarity
    if ref == "pre_dropout_car_64":
        ref_same_full, ref_same_sust = load_ref64("fsaverage_1005", "post_dropout_car_k")
        ref_nat_full, ref_nat_sust = load_ref64("fsaverage_1005", "native_ref")
    elif template == "standard_1005" and ref == "native_ref":
        ref_same_full, ref_same_sust = load_ref64("standard_1005", "native_ref")
        ref_nat_full, ref_nat_sust = load_ref64("fsaverage_1005", "native_ref")
    elif template == "standard_1005" and ref == "post_dropout_car_k":
        ref_same_full, ref_same_sust = load_ref64("standard_1005", "post_dropout_car_k")
        ref_nat_full, ref_nat_sust = load_ref64("standard_1005", "native_ref")
    else:
        # Block D: coord_shuffled_3d (fsaverage_1005 native_ref)
        ref_same_full, ref_same_sust = load_ref64("fsaverage_1005", "native_ref")
        ref_nat_full, ref_nat_sust = ref_same_full, ref_same_sust

    pc_cos_full_same = per_ch_cosine(pc_full, ref_same_full[:, kept, :])
    pc_cos_sust_same = per_ch_cosine(pc_sust, ref_same_sust[:, kept, :])
    pc_cos_full_nat = per_ch_cosine(pc_full, ref_nat_full[:, kept, :])
    pc_cos_sust_nat = per_ch_cosine(pc_sust, ref_nat_sust[:, kept, :])

    tokens_finite = bool(
        np.isfinite(g_full).all()
        and np.isfinite(g_sust).all()
        and (np.isfinite(a_full).all() if a_idx else True)
        and (np.isfinite(a_sust).all() if a_idx else True)
        and np.isfinite(pc_cos_full_same).all()
        and np.isfinite(pc_cos_sust_same).all()
        and np.isfinite(pc_cos_full_nat).all()
        and np.isfinite(pc_cos_sust_nat).all()
    )
    if not tokens_finite:
        raise RuntimeError(f"{ckey}: non-finite values detected!")

    extra_arrays = {}
    if perm is not None:
        extra_arrays["coord_perm_indices"] = np.asarray(perm, dtype=np.int32)

    out_npz = out_dir / f"{ckey}.npz"
    np.savez(
        out_npz,
        global_mean=g_full,
        time_selected_global_mean=g_sust,
        anchor_mean=a_full,
        time_selected_anchor_mean=a_sust,
        per_channel_cos_full_vs_same_ref_64ch=pc_cos_full_same,
        per_channel_cos_sust_vs_same_ref_64ch=pc_cos_sust_same,
        per_channel_cos_full_vs_native_64ch=pc_cos_full_nat,
        per_channel_cos_sust_vs_native_64ch=pc_cos_sust_nat,
        anchor_channels_used=np.asarray(a_used, dtype=str),
        kept_indices=np.asarray(kept, dtype=np.int32),
        channel_names=np.asarray(ch_names_k, dtype=str),
        shard_ids=np.asarray(w_shard_ids, dtype=str),
        subject_ids=np.asarray(w_subjects, dtype=str),
        runs=np.asarray(w_runs, dtype=np.int32),
        labels=np.asarray(w_labels, dtype=str),
        onsets_s=np.asarray(w_onsets, dtype=np.float64),
        window_counts=np.asarray(w_counts, dtype=np.int32),
        **extra_arrays,
    )
    cond_sec = round(time.perf_counter() - tc0, 2)
    cond_summaries.append({
        "condition_key": ckey,
        "target_channels": k,
        "total_windows": n_win,
        "tokens_finite": tokens_finite,
        "anchor_channels_used": a_used,
        "elapsed_seconds": cond_sec,
        "file_bytes": out_npz.stat().st_size,
        "global_mean_shape": list(g_sust.shape),
        "per_channel_cos_shape": list(pc_cos_sust_same.shape),
    })
    print(f"PROGRESS:{chunk_id}:{ci+1}/{len(conditions)}:{ckey}:{cond_sec}s:{out_npz.stat().st_size}", flush=True)

tar_out = Path(f"/content/p3_3_out_{chunk_id}.tar")
with tarfile.open(tar_out, "w") as tf:
    for cond in conditions:
        ckey = cond["condition_key"]
        tf.add(out_dir / f"{ckey}.npz", arcname=f"{ckey}.npz")

out_parts_dir = Path(f"/content/p3_3_out_parts_{chunk_id}")
out_parts_dir.mkdir(parents=True, exist_ok=True)
h = hashlib.sha256()
part_names = []
part_sizes = {}
part_sha256s = {}
with tar_out.open("rb") as f:
    idx = 0
    while True:
        buf = f.read(part_bytes)
        if not buf:
            break
        h.update(buf)
        nm = f"{chunk_id}.tar.part_{idx:03d}"
        (out_parts_dir / nm).write_bytes(buf)
        part_names.append(nm)
        part_sizes[nm] = len(buf)
        part_sha256s[nm] = hashlib.sha256(buf).hexdigest()
        idx += 1
tar_sha = h.hexdigest()

print("CHUNK_RESULT_JSON:" + json.dumps({
    "chunk_id": chunk_id,
    "gpu_name": gpu_name,
    "model_load_seconds": round(model_load_sec, 3),
    "remote_elapsed_seconds": round(time.perf_counter() - t_total0, 3),
    "tar_out_bytes": tar_out.stat().st_size,
    "tar_out_sha256": tar_sha,
    "part_names": part_names,
    "part_sizes": part_sizes,
    "part_sha256s": part_sha256s,
    "conditions": cond_summaries,
}), flush=True)
"""


def _commit_chunk_outputs(
    chunk_id: str,
    pending: List[Dict[str, Any]],
    tar_local: Path,
    remote_summary: Dict[str, Any],
    reservation_id: str,
) -> None:
    actual_sha = compute_file_sha256(tar_local)
    if actual_sha != str(remote_summary["tar_out_sha256"]):
        raise RuntimeError(
            f"{chunk_id} download SHA mismatch: expected={remote_summary['tar_out_sha256']} actual={actual_sha}"
        )
    remote_by_key = {c["condition_key"]: c for c in remote_summary["conditions"]}
    with tempfile.TemporaryDirectory() as ex_td:
        ex_dir = Path(ex_td)
        with tarfile.open(tar_local, "r") as tf:
            tf.extractall(ex_dir)
        ck_manifest = load_checkpoint_manifest()
        for cond in pending:
            ckey = cond["condition_key"]
            src_npz = ex_dir / f"{ckey}.npz"
            if not src_npz.exists():
                raise RuntimeError(f"Missing extracted file for {ckey}")
            dst_npz = EMBEDDINGS_ROOT / chunk_id / ckey / "all_shards.npz"
            _atomic_copy_file(src_npz, dst_npz)
            sha = compute_file_sha256(dst_npz)
            rsum = remote_by_key[ckey]
            ck_manifest.setdefault("conditions", {})[ckey] = {
                "chunk_id": chunk_id,
                "condition_key": ckey,
                "template": cond["template"],
                "reference_scheme": cond["reference_scheme"],
                "mode": cond["mode"],
                "target_channels": cond["target_channels"],
                "seed": cond["seed"],
                "file_path": str(dst_npz),
                "sha256": sha,
                "file_bytes": dst_npz.stat().st_size,
                "completed_shards": EXPECTED_SHARDS,
                "total_windows": int(rsum["total_windows"]),
                "tokens_finite": bool(rsum["tokens_finite"]),
                "anchor_channels_used": list(rsum["anchor_channels_used"]),
                "global_mean_shape": list(rsum["global_mean_shape"]),
                "per_channel_cos_shape": list(rsum["per_channel_cos_shape"]),
                "cu_reservation_id": reservation_id,
            }
            save_checkpoint_manifest(ck_manifest)


def run_all_single_session(
    chunks: Dict[str, List[Dict[str, Any]]],
    warmup_specs: List[Dict[str, Any]],
    *,
    batch_size: int,
    part_bytes: int = TRANSFER_PART_BYTES,
) -> Dict[str, Any]:
    ck_manifest = load_checkpoint_manifest()
    pending_by_chunk: Dict[str, List[Dict[str, Any]]] = {
        cid: [c for c in chunks[cid] if not is_condition_complete(ck_manifest, c["condition_key"])]
        for cid in CHUNK_ORDER
    }
    if not any(pending_by_chunk.values()):
        return {
            "skipped_already_complete": True,
            "completed_conditions": len(ck_manifest.get("conditions", {})),
        }

    # Build or reuse direct ingest bundle (exact same SHA-256 verified OpenNeuro S3 list as P3-2)
    bundle_path, shard_ids, bundle_sha = build_direct_ingest_bundle(
        shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
        output_path=WORK_DIR / "direct_ingest_bundle.json.gz",
    )
    # Build P3-2 64ch parity reference tar & split into 6 MB parts
    parity_tar = WORK_DIR / "p3_2_parity_gm64.tar"
    parity_parts_dir = WORK_DIR / "parity_parts"
    parity_info = build_p3_2_ref_parity_tar(parity_tar)
    parity_parts_meta = build_parts_from_file(
        parity_tar,
        parity_parts_dir,
        prefix="parity.part_",
        part_bytes=part_bytes,
    )

    usage_before = query_colab_usage()
    if int(usage_before["active_assignments"]) >= 1:
        raise RuntimeError(f"Active Colab assignments={usage_before['active_assignments']} >= 1")

    session_name = f"ubm_p3_3_all_{uuid.uuid4().hex[:6]}"
    holder: Dict[str, Any] = {
        "chunk_summaries": {},
        "ingest_mode": "direct",
        "part_bytes": int(part_bytes),
        "parity_info": parity_info,
    }

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        setup_meta_path = td_path / "p3_2_setup.json"
        setup_py_path = td_path / "p3_2_setup.py"
        warmup_meta_path = td_path / "p3_3_warmup_meta.json"
        warmup_py_path = td_path / "p3_3_warmup.py"
        chunk_py_path = td_path / "p3_3_chunk.py"

        setup_meta_path.write_text(
            json.dumps({"ingest_mode": "direct", "bundle_sha256": bundle_sha}),
            encoding="utf-8",
        )
        setup_py_path.write_text(REMOTE_DIRECT_INGEST_SCRIPT, encoding="utf-8")
        warmup_meta_path.write_text(
            json.dumps(
                {
                    "shard_ids": shard_ids,
                    "batch_size": batch_size,
                    "parity_tol": PARITY_MAX_ABS_DIFF_TOL,
                    "warmup_specs": warmup_specs,
                    "parity_part_names": parity_parts_meta["part_names"],
                    "parity_part_sha256s": parity_parts_meta["part_sha256s"],
                    "parity_tar_sha256": parity_parts_meta["tar_sha256"],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        warmup_py_path.write_text(REMOTE_WARMUP_SCRIPT, encoding="utf-8")
        chunk_py_path.write_text(REMOTE_RUN_CHUNK_SCRIPT, encoding="utf-8")

        def stage_fn(ctx: Dict[str, Any]) -> Dict[str, Any]:
            wd = ctx["watchdog"]
            res_id = str(ctx["reservation_id"])
            t0 = time.perf_counter()
            session_created = False
            usage_live: Optional[Dict[str, Any]] = None
            gpu_name = "L4"

            try:
                _run_colab(["new", "-s", session_name, "--gpu", "L4"], timeout=300, check=True, retries=3, retry_delay=15.0)
                session_created = True
                wd.heartbeat("l4_created")

                usage_live = query_colab_usage()
                wd.heartbeat(f"live_rate={usage_live['usage_rate_cu_per_hour']}")

                # Upload setup metadata & direct ingest bundle
                _run_colab(
                    ["upload", "-s", session_name, str(setup_meta_path), "/content/p3_2_setup.json"],
                    timeout=120,
                    check=True,
                    retries=5,
                )
                _run_colab(
                    ["upload", "-s", session_name, str(bundle_path), "/content/p3_2_direct_bundle.json.gz"],
                    timeout=180,
                    check=True,
                    retries=5,
                )
                wd.heartbeat("direct_bundle_uploaded")

                setup_proc = _run_colab(
                    ["exec", "-s", session_name, "--file", str(setup_py_path), "--timeout", "900"],
                    timeout=960,
                    check=True,
                    retries=2,
                )
                setup_sum = _extract_json_marker(setup_proc.stdout + "\n" + setup_proc.stderr, "SETUP_RESULT_JSON:")
                holder["setup_summary"] = setup_sum
                gpu_name = str(setup_sum["gpu_name"])
                wd.heartbeat(f"direct_ingest_verified:{setup_sum['verified_raw_sha256_count']}/{EXPECTED_SHARDS}")

                # Upload P3-2 64ch parity reference parts directly to /content/ & run Step (0) transient warmup
                for pname in parity_parts_meta["part_names"]:
                    _run_colab(
                        ["upload", "-s", session_name, str(parity_parts_dir / pname), f"/content/{pname}"],
                        timeout=180,
                        check=True,
                        retries=6,
                        retry_delay=2.5,
                    )
                _run_colab(
                    ["upload", "-s", session_name, str(warmup_meta_path), "/content/p3_3_warmup_meta.json"],
                    timeout=120,
                    check=True,
                    retries=5,
                )
                wd.heartbeat("warmup_inputs_uploaded")

                warmup_proc = _run_colab(
                    ["exec", "-s", session_name, "--file", str(warmup_py_path), "--timeout", "900"],
                    timeout=960,
                    check=True,
                    retries=1,
                )
                warmup_sum = _extract_json_marker(warmup_proc.stdout + "\n" + warmup_proc.stderr, "WARMUP_RESULT_JSON:")
                holder["warmup_summary"] = warmup_sum
                _atomic_write_bytes(
                    WARMUP_PARITY_PATH,
                    (json.dumps(warmup_sum, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
                )
                ck = load_checkpoint_manifest()
                ck["warmup_parity"] = warmup_sum
                save_checkpoint_manifest(ck)
                wd.heartbeat(f"warmup_parity_pass:{warmup_sum['all_passed']}")

                # Run priority chunks: D -> C -> A -> B
                dl_root = WORK_DIR / "download_parts"
                for cid in CHUNK_ORDER:
                    pending = pending_by_chunk[cid]
                    if not pending:
                        continue
                    cmeta_path = td_path / f"p3_3_meta_{cid}.json"
                    cmeta_path.write_text(
                        json.dumps(
                            {
                                "chunk_id": cid,
                                "conditions": pending,
                                "shard_ids": shard_ids,
                                "batch_size": batch_size,
                                "part_bytes": int(part_bytes),
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                    _run_colab(
                        ["upload", "-s", session_name, str(cmeta_path), "/content/p3_3_chunk_meta.json"],
                        timeout=120,
                        check=True,
                        retries=5,
                    )
                    exec_proc = _run_colab(
                        ["exec", "-s", session_name, "--file", str(chunk_py_path), "--timeout", "1800"],
                        timeout=1860,
                        check=True,
                        retries=1,
                    )
                    csum = _extract_json_marker(exec_proc.stdout + "\n" + exec_proc.stderr, "CHUNK_RESULT_JSON:")
                    gpu_name = str(csum["gpu_name"])
                    holder["chunk_summaries"][cid] = csum
                    wd.heartbeat(f"{cid}:remote_done")

                    dl_dir = dl_root / cid
                    dl_dir.mkdir(parents=True, exist_ok=True)
                    part_shas = csum.get("part_sha256s", {})
                    part_sizes = csum.get("part_sizes", {})
                    tar_local = td_path / f"p3_3_out_{cid}.tar"
                    with tar_local.open("wb") as fout:
                        for pidx, pname in enumerate(csum["part_names"]):
                            plocal = dl_dir / pname
                            exp_psha = part_shas.get(pname)
                            exp_psize = part_sizes.get(pname)
                            need_dl = True
                            if plocal.exists() and exp_psha and exp_psize is not None:
                                if plocal.stat().st_size == int(exp_psize) and compute_file_sha256(plocal) == str(exp_psha):
                                    need_dl = False
                            if need_dl:
                                _run_colab(
                                    ["download", "-s", session_name, f"/content/p3_3_out_parts_{cid}/{pname}", str(plocal)],
                                    timeout=240,
                                    check=True,
                                    retries=6,
                                    retry_delay=2.5,
                                )
                                if exp_psha and compute_file_sha256(plocal) != str(exp_psha):
                                    plocal.unlink(missing_ok=True)
                                    raise RuntimeError(f"{cid} download part SHA mismatch: {pname}")
                            fout.write(plocal.read_bytes())
                            if (pidx + 1) % 5 == 0 or pidx + 1 == len(csum["part_names"]):
                                wd.heartbeat(f"{cid}:download:{pidx+1}/{len(csum['part_names'])}")

                    _commit_chunk_outputs(cid, pending, tar_local, csum, res_id)
                    tar_local.unlink(missing_ok=True)
                    for pname in csum["part_names"]:
                        (dl_dir / pname).unlink(missing_ok=True)
                    wd.heartbeat(f"{cid}:committed")
            finally:
                if session_created:
                    try:
                        _run_colab(["stop", "-s", session_name], timeout=120, check=False, retries=2)
                    except Exception:
                        pass

            elapsed_sec = time.perf_counter() - t0
            elapsed_min = elapsed_sec / 60.0
            usage_after = query_colab_usage()
            live_rate = float(usage_live["usage_rate_cu_per_hour"]) if usage_live else 0.0
            colab_delta = round(usage_before["balance_cu"] - usage_after["balance_cu"], 6)
            if live_rate > 0.0:
                used_rate = live_rate
                est_cu = round((elapsed_min / 60.0) * live_rate, 6)
                rate_source = "colab_usage_live_rate"
            elif colab_delta > 0.0:
                used_rate = round(colab_delta / max(elapsed_min / 60.0, 1e-9), 4)
                est_cu = colab_delta
                rate_source = "colab_balance_delta"
            else:
                used_rate = DEFAULT_L4_RATE
                est_cu = round((elapsed_min / 60.0) * DEFAULT_L4_RATE, 6)
                rate_source = "default_l4_rate_2_73"

            holder.update(
                {
                    "session_name": session_name,
                    "usage_before": usage_before,
                    "usage_live": usage_live,
                    "usage_after": usage_after,
                    "colab_delta_cu": colab_delta,
                    "used_rate": used_rate,
                    "rate_source": rate_source,
                    "elapsed_seconds": round(elapsed_sec, 3),
                    "elapsed_minutes": round(elapsed_min, 4),
                    "est_cu": est_cu,
                    "gpu_name": gpu_name,
                }
            )
            payload = json.dumps(holder, indent=2, ensure_ascii=False).encode("utf-8")
            return {
                "gpu": gpu_name,
                "minutes": round(elapsed_min, 4),
                "est_cu": est_cu,
                "artifact_payload": payload,
                "colab_cu_remaining_after": usage_after["balance_cu"],
            }

        run_result = run_gpu_stage(
            STAGE_ID,
            SINGLE_SESSION_PLANNED_CU,
            stage_fn,
            config_path=DEFAULT_CONFIG_PATH,
            ledger_path=DEFAULT_LEDGER,
            reservations_path=DEFAULT_RESERVATIONS_PATH,
            shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
            contingency_reallocation_cu=CONTINGENCY_REALLOCATION_CU,
            dry_run=False,
            is_1batch_smoke=False,
            cu_rate_per_hour=DEFAULT_L4_RATE,
            colab_cu_remaining_before=usage_before["balance_cu"],
            project_root=PROJECT_ROOT,
        )

    reconciled = False
    for o in list_open_reservations(DEFAULT_RESERVATIONS_PATH):
        if o["reservation_id"] == run_result["reservation_id"]:
            reconcile_cu_reservation(
                reservations_path=DEFAULT_RESERVATIONS_PATH,
                ledger_path=DEFAULT_LEDGER,
                reservation_id=o["reservation_id"],
                phase=f"{STAGE_ID}_single_session",
                gpu=str(run_result["stage_result"]["gpu"]),
                minutes=float(holder["elapsed_minutes"]),
                measured_est_cu=float(holder["est_cu"]),
                note=f"p3_3_auto_reconcile:{holder['rate_source']}",
                colab_cu_remaining_before=usage_before["balance_cu"],
                colab_cu_remaining_after=holder["usage_after"]["balance_cu"],
            )
            reconciled = True

    open_after = list_open_reservations(DEFAULT_RESERVATIONS_PATH)
    budget_after = get_cu_budget_status(DEFAULT_LEDGER, planned_est_cu=0.0)
    return {
        "mode": "single_session_d_c_a_b",
        "reservation_id": run_result["reservation_id"],
        "initial_reconciliation_status": run_result["reconciliation_status"],
        "auto_reconciled": reconciled,
        "unresolved_reservations_after": len(open_after),
        "elapsed_minutes": holder["elapsed_minutes"],
        "est_cu": holder["est_cu"],
        "rate_source": holder["rate_source"],
        "colab_delta_cu": holder["colab_delta_cu"],
        "warmup_summary": holder.get("warmup_summary"),
        "budget_after": budget_after,
        "completed_conditions": len(load_checkpoint_manifest().get("conditions", {})),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="P3-3 Colab CLI L4 montage template & diagnostics batch runner (26 saved + 2 warmup passes)"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--part-size-mb",
        type=int,
        default=TRANSFER_PART_BYTES // (1024 * 1024),
        help=f"Chunk size in MB for parity upload and output download ({MIN_PART_SIZE_MB}-{MAX_PART_SIZE_MB})",
    )
    args = parser.parse_args()
    if not (MIN_PART_SIZE_MB <= args.part_size_mb <= MAX_PART_SIZE_MB):
        raise ValueError(
            f"--part-size-mb must be in [{MIN_PART_SIZE_MB}, {MAX_PART_SIZE_MB}], got {args.part_size_mb}"
        )
    part_bytes = int(args.part_size_mb) * 1024 * 1024

    _ = load_experiment_config(DEFAULT_CONFIG_PATH, allow_hold_override=False, verify_manifests=True)
    chunks = build_p3_3_chunks(PROJECT_ROOT / CHANNEL_SETS_MANIFEST)
    warmup_specs = build_warmup_specs(PROJECT_ROOT / CHANNEL_SETS_MANIFEST)

    if args.dry_run:
        res = run_gpu_stage(
            STAGE_ID,
            SINGLE_SESSION_PLANNED_CU,
            lambda ctx: {"skipped": True},
            config_path=DEFAULT_CONFIG_PATH,
            ledger_path=DEFAULT_LEDGER,
            reservations_path=DEFAULT_RESERVATIONS_PATH,
            shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
            contingency_reallocation_cu=CONTINGENCY_REALLOCATION_CU,
            dry_run=True,
            is_1batch_smoke=False,
            cu_rate_per_hour=DEFAULT_L4_RATE,
            project_root=PROJECT_ROOT,
        )
        all_specs = [s for cid in CHUNK_ORDER for s in chunks[cid]]
        k_hist = {str(k): sum(1 for s in all_specs if int(s["target_channels"]) == k) for k in (64, 32, 16, 8)}
        res["p3_3_plan"] = {
            "planned_est_cu": SINGLE_SESSION_PLANNED_CU,
            "contingency_reallocation_cu": CONTINGENCY_REALLOCATION_CU,
            "cu_rate_per_hour": DEFAULT_L4_RATE,
            "ingest_mode": "direct",
            "s3_base_url": OPENNEURO_S3_BASE,
            "part_size_mb": args.part_size_mb,
            "warmup_transient_passes": len(warmup_specs),
            "warmup_condition_keys": [w["condition_key"] for w in warmup_specs],
            "saved_output_passes": len(all_specs),
            "output_k_histogram": k_hist,
            "chunk_order": list(CHUNK_ORDER),
            "chunk_counts": {cid: len(chunks[cid]) for cid in CHUNK_ORDER},
        }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    res = run_all_single_session(
        chunks,
        warmup_specs,
        batch_size=args.batch_size,
        part_bytes=part_bytes,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
