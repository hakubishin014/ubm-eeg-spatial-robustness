#!/usr/bin/env python3
"""P3-2 Colab CLI L4 production batch runner (Core fsaverage_1005, 50 passes).

Strictly enforces AGENTS.md, configs/exp_matrix.yaml, runs/p3_2_execution_plan.md,
and src/p3_runner_common.py:
- Invokes `run_gpu_stage("p3_2_core_fsaverage_extraction", ...)` exclusively
  (no direct `enforce_cu_budget` or `append_cu_ledger` calls).
- Prioritizes direct Colab L4 fetch & sharding of `ds004362` target runs from OpenNeuro
  public S3 with strict pre-inference raw `.set` SHA-256 verification (default
  `--ingest-mode direct`).
- Provides a hardened fallback (`--ingest-mode upload`) using 4–8 MB (default 6 MB)
  part splitting, remote completed-part skipping, fresh subprocess/TLS client per
  retry, jittered exponential backoff, and per-part + full-tar SHA-256 verification.
- Runs all 4 logical chunks (C1..C4, 50 passes total) sequentially inside a single
  L4 VM session (saving VM boot overhead and preserving the remaining stop budget)
  while downloading and atomically checkpointing each chunk immediately after completion.
- Keeps 64ch `native_ref` and `post_dropout_car_k` per-channel embeddings in VM RAM/disk
  to compute exact `per_channel_surviving_token_cosine_vs_64ch` on GPU without
  transferring 14 GB of raw per-channel tensors.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import os
import shutil
import random
import re
import subprocess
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

COLAB_BIN = os.environ.get("COLAB_BIN", shutil.which("colab") or "colab")
STAGE_ID = "p3_2_core_fsaverage_extraction"
TEMPLATE = "fsaverage_1005"
CHANNEL_SETS_MANIFEST = Path("configs/channel_sets_manifest.json")
EMBEDDINGS_ROOT = Path("runs/p3_2_embeddings")
CHECKPOINT_MANIFEST_PATH = EMBEDDINGS_ROOT / "checkpoint_manifest.json"
WORK_DIR = Path("runs/p3_2_work")
SHARDS_TAR_PATH = WORK_DIR / "p3_2_shards.tar"
SHARDS_PARTS_DIR = WORK_DIR / "shards_parts"
DIRECT_BUNDLE_PATH = WORK_DIR / "direct_ingest_bundle.json.gz"
DOWNLOAD_PARTS_DIR = WORK_DIR / "download_parts"
OPENNEURO_S3_BASE = "https://s3.amazonaws.com/openneuro.org/ds004362"
EXPECTED_SHARDS = 318
EXPECTED_WINDOWS = 4450
DEFAULT_L4_RATE = 2.73
MIN_PART_SIZE_MB = 4
MAX_PART_SIZE_MB = 8
TRANSFER_PART_BYTES = 6 * 1024 * 1024  # 6 MB raw (~8 MB base64 JSON, avoids SSLEOFError on Jupyter PUT/GET)

SINGLE_SESSION_PLANNED_CU = 3.34  # ~73.4 min watchdog @ 2.73 CU/hr (stage cap 4.60 CU; prior spend 1.253798 CU; ~36-42 min expected w/ direct S3 ingest)


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 2.0,
    cap: float = 30.0,
    rng: Optional[random.Random] = None,
) -> float:
    """Jittered exponential backoff delay in seconds."""
    exp = min(cap, base_delay * (2 ** max(0, attempt - 1)))
    jitter_fn = rng.uniform if rng is not None else random.uniform
    return round(jitter_fn(0.5, 1.5) * exp, 3)


def build_s3_url(subject: str, run: int, base_url: str = OPENNEURO_S3_BASE) -> str:
    """Construct OpenNeuro public S3 URL for a ds004362 subject/run .set file."""
    base = base_url.rstrip("/")
    return f"{base}/{subject}/eeg/{subject}_task-motion_run-{int(run)}_eeg.set"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)


def _atomic_copy_file(src: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    with src.open("rb") as fin, tmp.open("wb") as fout:
        while True:
            buf = fin.read(8 * 1024 * 1024)
            if not buf:
                break
            fout.write(buf)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, target)


def _run_colab(
    args: List[str],
    *,
    timeout: int = 300,
    check: bool = True,
    retries: int = 1,
    retry_delay: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    """Run Colab CLI in a fresh subprocess per attempt with jittered exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(
                [COLAB_BIN, *args],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 or not check:
                return proc
            err_tail = (proc.stderr or "")[-600:]
            out_tail = (proc.stdout or "")[-400:]
            last_exc = RuntimeError(
                f"colab {' '.join(args[:4])} failed (rc={proc.returncode}, attempt={attempt}/{retries}): "
                f"stderr={err_tail!r} stdout={out_tail!r}"
            )
        except Exception as exc:
            last_exc = exc
        if attempt < retries:
            time.sleep(compute_backoff_delay(attempt, base_delay=retry_delay, cap=30.0))
    assert last_exc is not None
    raise last_exc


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
    proc = _run_colab(["usage"], timeout=60, check=True, retries=3)
    return parse_colab_usage(proc.stdout + "\n" + proc.stderr)


def condition_key(template: str, ref: str, mode: str, k: int, seed: Optional[int]) -> str:
    seed_str = "none" if seed is None else str(seed)
    return f"{template}__{ref}__{mode}__k{k}__seed{seed_str}"


def build_p3_2_chunks(manifest_path: Path = CHANNEL_SETS_MANIFEST) -> Dict[str, List[Dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ch_order: List[str] = list(manifest["channel_order"])
    idx_map: Dict[Tuple[str, int, Optional[int]], List[int]] = {}
    for entry in manifest["entries"]:
        key = (str(entry["mode"]), int(entry["target_channels"]), entry["seed"])
        idx_map[key] = [int(i) for i in entry["kept_indices"]]

    def _spec(chunk_id: str, ref: str, mode: str, k: int, seed: Optional[int]) -> Dict[str, Any]:
        kept = idx_map[(mode, k, seed)]
        kept_names = [ch_order[i] for i in kept]
        if mode == "uniform":
            anchors = ["Cz"]
        elif mode == "motor_cortex_keep":
            anchors = ["C3", "C4", "Cz"]
        elif mode == "motor_cortex_drop":
            anchors = ["O1", "O2", "Oz"]
        elif mode == "random":
            k8_kept = idx_map[("random", 8, seed)]
            anchors = [ch_order[i] for i in k8_kept]
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        return {
            "chunk_id": chunk_id,
            "condition_key": condition_key(TEMPLATE, ref, mode, k, seed),
            "template": TEMPLATE,
            "reference_scheme": ref,
            "mode": mode,
            "target_channels": k,
            "seed": seed,
            "kept_indices": kept,
            "channel_names": kept_names,
            "anchor_channels": anchors,
        }

    refs = ("native_ref", "post_dropout_car_k")
    c1: List[Dict[str, Any]] = []
    for ref in refs:
        c1.append(_spec("C1", ref, "uniform", 64, None))
    for k in (32, 16, 8):
        for ref in refs:
            c1.append(_spec("C1", ref, "uniform", k, None))

    c2: List[Dict[str, Any]] = []
    for mode in ("motor_cortex_keep", "motor_cortex_drop"):
        for k in (32, 16, 8):
            for ref in refs:
                c2.append(_spec("C2", ref, mode, k, None))

    c3: List[Dict[str, Any]] = []
    for seed in (101, 202, 303):
        for k in (32, 16, 8):
            for ref in refs:
                c3.append(_spec("C3", ref, "random", k, seed))

    c4: List[Dict[str, Any]] = []
    for seed in (404, 505):
        for k in (32, 16, 8):
            for ref in refs:
                c4.append(_spec("C4", ref, "random", k, seed))

    chunks = {"C1": c1, "C2": c2, "C3": c3, "C4": c4}
    total = sum(len(v) for v in chunks.values())
    if total != 50:
        raise ValueError(f"Expected 50 passes across C1..C4, got {total}")
    return chunks


def load_checkpoint_manifest() -> Dict[str, Any]:
    if not CHECKPOINT_MANIFEST_PATH.exists():
        return {
            "stage_id": STAGE_ID,
            "template": TEMPLATE,
            "expected_passes": 50,
            "expected_shards_per_pass": EXPECTED_SHARDS,
            "expected_windows_per_pass": EXPECTED_WINDOWS,
            "conditions": {},
        }
    return json.loads(CHECKPOINT_MANIFEST_PATH.read_text(encoding="utf-8"))


def save_checkpoint_manifest(manifest: Dict[str, Any]) -> None:
    manifest["updated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _atomic_write_bytes(
        CHECKPOINT_MANIFEST_PATH,
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )


def build_parts_from_file(
    src_path: Path,
    parts_dir: Path,
    *,
    prefix: str = "shards.part_",
    part_bytes: int = TRANSFER_PART_BYTES,
) -> Dict[str, Any]:
    """Split src_path into fixed-size parts and record per-part + full-file SHA-256."""
    if part_bytes <= 0:
        raise ValueError(f"part_bytes must be positive, got {part_bytes}")
    parts_dir.mkdir(parents=True, exist_ok=True)
    for old in parts_dir.glob(f"{prefix}*"):
        old.unlink()
    full_h = hashlib.sha256()
    part_names: List[str] = []
    part_sizes: Dict[str, int] = {}
    part_sha256s: Dict[str, str] = {}
    with src_path.open("rb") as f:
        idx = 0
        while True:
            chunk = f.read(part_bytes)
            if not chunk:
                break
            name = f"{prefix}{idx:03d}"
            (parts_dir / name).write_bytes(chunk)
            full_h.update(chunk)
            part_names.append(name)
            part_sizes[name] = len(chunk)
            part_sha256s[name] = hashlib.sha256(chunk).hexdigest()
            idx += 1
    meta = {
        "tar_sha256": full_h.hexdigest(),
        "part_bytes": int(part_bytes),
        "part_names": part_names,
        "part_sizes": part_sizes,
        "part_sha256s": part_sha256s,
    }
    (parts_dir / "parts_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    return meta


def compute_upload_resume_skip(
    expected_meta: Dict[str, Any],
    remote_inventory: Dict[str, Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Return (skipped_part_names, pending_part_names) matching size and SHA-256."""
    skipped: List[str] = []
    pending: List[str] = []
    exp_sizes = expected_meta.get("part_sizes", {})
    exp_shas = expected_meta.get("part_sha256s", {})
    for name in expected_meta.get("part_names", []):
        info = remote_inventory.get(name)
        if (
            info is not None
            and int(info.get("size", -1)) == int(exp_sizes.get(name, -2))
            and str(info.get("sha256", "")) == str(exp_shas.get(name, "__missing__"))
        ):
            skipped.append(name)
        else:
            pending.append(name)
    return skipped, pending


def ensure_shards_tar_and_parts(
    shard_manifest_path: Path = DEFAULT_SHARD_MANIFEST_PATH,
    *,
    part_bytes: int = TRANSFER_PART_BYTES,
) -> Tuple[List[Path], List[str], Dict[str, Any]]:
    manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    entries = sorted(manifest["shards"], key=lambda s: str(s["shard_id"]))
    if len(entries) != EXPECTED_SHARDS:
        raise ValueError(f"Expected {EXPECTED_SHARDS} shards in manifest, got {len(entries)}")
    rel_paths = [str(e.get("path") or e["relative_path"]) for e in entries]
    shard_ids = [str(e["shard_id"]) for e in entries]

    if not SHARDS_TAR_PATH.exists():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        tmp_tar = SHARDS_TAR_PATH.with_name(f".{SHARDS_TAR_PATH.name}.{os.getpid()}.tmp")
        with tarfile.open(tmp_tar, "w") as tf:
            for rel in rel_paths:
                abs_p = PROJECT_ROOT / rel
                tf.add(abs_p, arcname=Path(rel).name)
        os.replace(tmp_tar, SHARDS_TAR_PATH)

    tar_sha = compute_file_sha256(SHARDS_TAR_PATH)
    SHARDS_PARTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_parts_file = SHARDS_PARTS_DIR / "parts_meta.json"
    if meta_parts_file.exists():
        mp = json.loads(meta_parts_file.read_text(encoding="utf-8"))
        if (
            mp.get("tar_sha256") == tar_sha
            and int(mp.get("part_bytes", -1)) == int(part_bytes)
            and "part_sha256s" in mp
            and "part_sizes" in mp
        ):
            parts = [SHARDS_PARTS_DIR / name for name in mp["part_names"]]
            if all(p.exists() for p in parts):
                return parts, shard_ids, mp

    mp = build_parts_from_file(
        SHARDS_TAR_PATH,
        SHARDS_PARTS_DIR,
        prefix="shards.part_",
        part_bytes=part_bytes,
    )
    return [SHARDS_PARTS_DIR / n for n in mp["part_names"]], shard_ids, mp


def build_direct_ingest_bundle(
    shard_manifest_path: Path = DEFAULT_SHARD_MANIFEST_PATH,
    output_path: Path = DIRECT_BUNDLE_PATH,
    *,
    project_root: Path = PROJECT_ROOT,
) -> Tuple[Path, List[str], str]:
    """Build compact gzipped JSON metadata bundle (expected raw SHA-256, coords, events) for direct S3 fetch."""
    manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
    entries = sorted(manifest["shards"], key=lambda s: str(s["shard_id"]))
    if len(entries) != EXPECTED_SHARDS:
        raise ValueError(f"Expected {EXPECTED_SHARDS} shards in manifest, got {len(entries)}")

    coords_catalog: Dict[str, List[List[float]]] = {}
    shards_meta: List[Dict[str, Any]] = []
    shard_ids: List[str] = []

    for e in entries:
        sid = str(e["shard_id"])
        sub = str(e["subject"])
        run = int(e["run"])
        raw_rel = str(e["source_raw_path"])
        raw_abs = project_root / raw_rel
        if not raw_abs.is_file():
            raise FileNotFoundError(f"Missing local raw waveform for SHA-256 verification: {raw_abs}")
        raw_sha = compute_file_sha256(raw_abs)

        shard_rel = str(e.get("path") or e["relative_path"])
        shard_abs = project_root / shard_rel
        with np.load(shard_abs, allow_pickle=False) as z:
            coords_m = z["coords_m"].astype(np.float32)
            ch_names = [str(c) for c in z["channel_names"].tolist()]
            bad_mask = [bool(v) for v in z["bad_channel_mask"].tolist()]
            events_raw = json.loads(str(z["events_json"].item()))
            if any(bad_mask):
                raise RuntimeError(f"Non-false bad_channel_mask in {sid}")

        coords_key = hashlib.sha256(coords_m.tobytes()).hexdigest()[:16]
        if coords_key not in coords_catalog:
            coords_catalog[coords_key] = [[float(v) for v in row] for row in coords_m.tolist()]

        shard_ids.append(sid)
        shards_meta.append(
            {
                "shard_id": sid,
                "subject": sub,
                "run": run,
                "s3_url": build_s3_url(sub, run),
                "raw_sha256": raw_sha,
                "src_sfreq_hz": float(e["src_sfreq_hz"]),
                "expected_clean_windows": int(e["clean_windows"]),
                "channel_names": ch_names,
                "bad_channel_mask": bad_mask,
                "coords_key": coords_key,
                "events_raw": events_raw,
            }
        )

    bundle = {
        "schema_version": "1.0.0",
        "dataset_id": "ds004362",
        "s3_base_url": OPENNEURO_S3_BASE,
        "expected_shards": EXPECTED_SHARDS,
        "expected_clean_windows": EXPECTED_WINDOWS,
        "coords_catalog": coords_catalog,
        "shards": shards_meta,
    }
    raw_bytes = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)
    os.replace(tmp, output_path)
    bundle_sha = compute_file_sha256(output_path)
    return output_path, shard_ids, bundle_sha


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


REMOTE_DIRECT_INGEST_SCRIPT = r"""
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
import urllib.request
from fractions import Fraction
from pathlib import Path

t0 = time.perf_counter()
setup_meta = json.loads(Path("/content/p3_2_setup.json").read_text(encoding="utf-8"))
bundle_path = Path("/content/p3_2_direct_bundle.json.gz")
expected_bundle_sha = setup_meta["bundle_sha256"]
actual_bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
if actual_bundle_sha != expected_bundle_sha:
    raise RuntimeError(f"BUNDLE_SHA_MISMATCH: expected={expected_bundle_sha} actual={actual_bundle_sha}")

bundle = json.loads(gzip.decompress(bundle_path.read_bytes()).decode("utf-8"))
entries = bundle["shards"]
coords_catalog = bundle["coords_catalog"]
expected_shards = int(bundle["expected_shards"])
if len(entries) != expected_shards:
    raise RuntimeError(f"Expected {expected_shards} bundle entries, got {len(entries)}")

raw_dir = Path("/content/raw_set_tmp")
raw_dir.mkdir(parents=True, exist_ok=True)
shards_dir = Path("/content/shards_extracted")
shards_dir.mkdir(parents=True, exist_ok=True)

def _download_and_verify(entry):
    sid = entry["shard_id"]
    url = entry["s3_url"]
    exp_sha = entry["raw_sha256"]
    dest = raw_dir / f"{sid}.set"
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == exp_sha:
        return sid, dest, True
    last_err = None
    for attempt in range(1, 6):
        try:
            req = urllib.request.Request(url, headers={"Connection": "close", "User-Agent": "ubm-p3-2/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != exp_sha:
                raise RuntimeError(f"RAW_SHA_MISMATCH({sid}): expected={exp_sha} actual={got_sha}")
            dest.write_bytes(data)
            return sid, dest, False
        except Exception as exc:
            last_err = exc
            if attempt < 5:
                delay = min(30.0, 1.5 * (2 ** (attempt - 1))) * random.uniform(0.5, 1.5)
                time.sleep(delay)
    raise RuntimeError(f"DOWNLOAD_FAILED({sid}): {last_err}")

t_dl0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    futures = [ex.submit(_download_and_verify, e) for e in entries]
    verified_count = 0
    for fut in concurrent.futures.as_completed(futures):
        fut.result()
        verified_count += 1
        if verified_count % 50 == 0 or verified_count == expected_shards:
            print(f"DIRECT_DL:{verified_count}/{expected_shards}", flush=True)
dl_sec = time.perf_counter() - t_dl0

pkgs_to_install = []
if importlib.util.find_spec("mne") is None:
    pkgs_to_install.append("mne")
if importlib.util.find_spec("universal_brain") is None:
    pkgs_to_install.append("universal-brain")
if pkgs_to_install:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs_to_install])

import mne
import numpy as np
from scipy import signal
import torch

def _resample_polyphase(data, src_sfreq, target_sfreq=200.0):
    arr = np.asarray(data, dtype=np.float64)
    if math.isclose(src_sfreq, target_sfreq, rel_tol=1e-9):
        return arr.astype(np.float32, copy=True)
    ratio = Fraction(int(round(target_sfreq * 1000)), int(round(src_sfreq * 1000))).limit_denominator(10000)
    resampled = signal.resample_poly(arr, up=ratio.numerator, down=ratio.denominator, axis=-1)
    expected_len = int(round(arr.shape[1] * (target_sfreq / src_sfreq)))
    if resampled.shape[1] > expected_len:
        resampled = resampled[:, :expected_len]
    elif resampled.shape[1] < expected_len:
        resampled = np.pad(resampled, ((0, 0), (0, expected_len - resampled.shape[1])), mode="edge")
    return resampled.astype(np.float32, copy=False)

t_sh0 = time.perf_counter()
with mne.utils.use_log_level("ERROR"):
    for idx, entry in enumerate(entries, start=1):
        sid = entry["shard_id"]
        set_path = raw_dir / f"{sid}.set"
        got_sha = hashlib.sha256(set_path.read_bytes()).hexdigest()
        if got_sha != entry["raw_sha256"]:
            raise RuntimeError(f"PRE_SHARD_SHA_MISMATCH({sid}): expected={entry['raw_sha256']} actual={got_sha}")
        bad_mask = [bool(v) for v in entry["bad_channel_mask"]]
        if any(bad_mask):
            raise RuntimeError(f"Non-false bad_channel_mask in {sid}")

        raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose=False)
        src_sfreq = float(raw.info["sfreq"])
        if not math.isclose(src_sfreq, float(entry["src_sfreq_hz"]), rel_tol=1e-6):
            raise RuntimeError(f"SFREQ_MISMATCH({sid}): expected={entry['src_sfreq_hz']} actual={src_sfreq}")
        raw_data = raw.get_data()
        continuous_200hz = _resample_polyphase(raw_data, src_sfreq=src_sfreq, target_sfreq=200.0)
        coords_m = np.asarray(coords_catalog[entry["coords_key"]], dtype=np.float32)
        out_npz = shards_dir / f"{sid}.npz"
        np.savez(
            out_npz,
            continuous_200hz=continuous_200hz,
            coords_m=coords_m,
            channel_names=np.asarray(entry["channel_names"]),
            bad_channel_mask=np.asarray(bad_mask, dtype=bool),
            events_json=np.asarray(json.dumps(entry["events_raw"], ensure_ascii=False)),
        )
        set_path.unlink(missing_ok=True)
        if idx % 50 == 0 or idx == expected_shards:
            print(f"DIRECT_SHARD:{idx}/{expected_shards}", flush=True)
sh_sec = time.perf_counter() - t_sh0

n_npz = len(list(shards_dir.glob("*.npz")))
if n_npz != expected_shards:
    raise RuntimeError(f"Expected {expected_shards} built npz shards, got {n_npz}")

bundle_path.unlink(missing_ok=True)
assert torch.cuda.is_available(), "CUDA not available!"
gpu_name = torch.cuda.get_device_name(0)
print("SETUP_RESULT_JSON:" + json.dumps({
    "ingest_mode": "direct",
    "gpu_name": gpu_name,
    "verified_raw_sha256_count": verified_count,
    "extracted_shards": n_npz,
    "bundle_sha256": actual_bundle_sha,
    "download_seconds": round(dl_sec, 3),
    "shard_seconds": round(sh_sec, 3),
    "elapsed_seconds": round(time.perf_counter() - t0, 3),
}), flush=True)
"""


REMOTE_INVENTORY_SCRIPT = r"""
import hashlib
import json
from pathlib import Path

parts_dir = Path("/content/shards_parts")
parts_dir.mkdir(parents=True, exist_ok=True)
inv = {}
for p in sorted(parts_dir.glob("shards.part_*")):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            h.update(buf)
    inv[p.name] = {"size": p.stat().st_size, "sha256": h.hexdigest()}
print("INVENTORY_JSON:" + json.dumps(inv), flush=True)
"""


REMOTE_SETUP_SCRIPT = r"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

t0 = time.perf_counter()
meta = json.loads(Path("/content/p3_2_setup.json").read_text(encoding="utf-8"))
part_names = meta["part_names"]
part_sha256s = meta.get("part_sha256s", {})
expected_sha = meta["tar_sha256"]

parts_dir = Path("/content/shards_parts")
tar_path = Path("/content/p3_2_shards.tar")
h = hashlib.sha256()
with tar_path.open("wb") as fout:
    for nm in part_names:
        data = (parts_dir / nm).read_bytes()
        exp_psha = part_sha256s.get(nm)
        if exp_psha is not None:
            got_psha = hashlib.sha256(data).hexdigest()
            if got_psha != exp_psha:
                raise RuntimeError(f"PART_SHA_MISMATCH({nm}): expected={exp_psha} actual={got_psha}")
        h.update(data)
        fout.write(data)
actual_sha = h.hexdigest()
if actual_sha != expected_sha:
    raise RuntimeError(f"TAR_SHA_MISMATCH: expected={expected_sha} actual={actual_sha}")

shards_dir = Path("/content/shards_extracted")
shards_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_path, "r") as tf:
    tf.extractall(shards_dir)
n_npz = len(list(shards_dir.glob("*.npz")))
if n_npz != 318:
    raise RuntimeError(f"Expected 318 extracted npz, got {n_npz}")

# Remove tar and parts to keep disk clean
tar_path.unlink(missing_ok=True)
for nm in part_names:
    (parts_dir / nm).unlink(missing_ok=True)

if importlib.util.find_spec("universal_brain") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "universal-brain"])

import torch
assert torch.cuda.is_available(), "CUDA not available!"
gpu_name = torch.cuda.get_device_name(0)
print("SETUP_RESULT_JSON:" + json.dumps({
    "ingest_mode": "upload",
    "gpu_name": gpu_name,
    "extracted_shards": n_npz,
    "tar_sha256": actual_sha,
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

meta = json.loads(Path("/content/p3_2_chunk_meta.json").read_text(encoding="utf-8"))
chunk_id = meta["chunk_id"]
conditions = meta["conditions"]
shard_ids = meta["shard_ids"]
batch_size = int(meta.get("batch_size", 32))
part_bytes = int(meta.get("part_bytes", 16 * 1024 * 1024))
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
    # a_np, b_np: (N, K, D) float32/float16 -> (N, K) float32
    a = np.asarray(a_np, dtype=np.float32)
    b = np.asarray(b_np, dtype=np.float32)
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.where(den > 1e-12, num / den, 0.0).astype(np.float32)

shards_dir = Path("/content/shards_extracted")
shards_cache = []
for sid in shard_ids:
    p = shards_dir / f"{sid}.npz"
    with np.load(p, allow_pickle=False) as z:
        cont = z["continuous_200hz"].astype(np.float32)
        coords = z["coords_m"].astype(np.float32)
        ch_names = [str(c) for c in z["channel_names"].tolist()]
        bad_mask = [bool(v) for v in z["bad_channel_mask"].tolist()]
        if any(bad_mask):
            raise RuntimeError(f"Non-false bad_channel_mask in {sid}")
        events_raw = json.loads(str(z["events_json"].item()))
    sub = sid.split("_run-")[0]
    run_n = int(sid.split("_run-")[1])
    shards_cache.append((sid, sub, run_n, cont, coords, ch_names, events_raw))

ref_dir = Path("/content/ref_64ch")
ref_dir.mkdir(parents=True, exist_ok=True)
out_dir = Path("/content/p3_2_out") / chunk_id
out_dir.mkdir(parents=True, exist_ok=True)

def load_ref64(ref_name):
    with np.load(ref_dir / f"{ref_name}_pc64.npz", allow_pickle=False) as z:
        return z["pc_full"], z["pc_sust"]

cond_summaries = []
for ci, cond in enumerate(conditions):
    tc0 = time.perf_counter()
    ckey = cond["condition_key"]
    ref = cond["reference_scheme"]
    kept = [int(i) for i in cond["kept_indices"]]
    ch_names_k = list(cond["channel_names"])
    anchors = list(cond["anchor_channels"])
    k = int(cond["target_channels"])
    name_to_idx = {nm: idx for idx, nm in enumerate(ch_names_k)}
    a_idx = [name_to_idx[a] for a in anchors if a in name_to_idx]
    a_used = [a for a in anchors if a in name_to_idx]

    x_list = []
    pos_list = []
    w_shard_ids = []
    w_subjects = []
    w_runs = []
    w_labels = []
    w_onsets = []
    w_counts = []

    for sid, sub, run_n, cont, coords, ch_names, events_raw in shards_cache:
        sub_cont = cont[kept]
        if ref == "post_dropout_car_k":
            sub_cont = sub_cont - sub_cont.mean(axis=0, keepdims=True)
        pre_cont = preprocess_ubm(sub_cont)
        wins = slice_clean_windows(pre_cont, events_raw)
        pos_k = coords[kept].astype(np.float32)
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
    if k == 64:
        np.savez(ref_dir / f"{ref}_pc64.npz", pc_full=pc_full, pc_sust=pc_sust)

    ref_same_full, ref_same_sust = load_ref64(ref)
    ref_nat_full, ref_nat_sust = load_ref64("native_ref")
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

tar_out = Path(f"/content/p3_2_out_{chunk_id}.tar")
with tarfile.open(tar_out, "w") as tf:
    for cond in conditions:
        ckey = cond["condition_key"]
        tf.add(out_dir / f"{ckey}.npz", arcname=f"{ckey}.npz")

# Split output tar into configured part_bytes (default 6 MB) for safe base64 download
out_parts_dir = Path(f"/content/p3_2_out_parts_{chunk_id}")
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


def _extract_json_marker(stdout_text: str, marker: str) -> Dict[str, Any]:
    for line in stdout_text.splitlines():
        if marker in line:
            return json.loads(line.split(marker, 1)[1].strip())
    raise RuntimeError(f"Missing {marker} in Colab output:\n{stdout_text[-2000:]}")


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
    *,
    batch_size: int,
    ingest_mode: str = "direct",
    part_bytes: int = TRANSFER_PART_BYTES,
) -> Dict[str, Any]:
    if ingest_mode not in ("direct", "upload"):
        raise ValueError(f"Unsupported ingest_mode={ingest_mode!r}; expected 'direct' or 'upload'")
    ck_manifest = load_checkpoint_manifest()
    pending_by_chunk: Dict[str, List[Dict[str, Any]]] = {}
    for cid in ("C1", "C2", "C3", "C4"):
        pending_by_chunk[cid] = [c for c in chunks[cid] if not is_condition_complete(ck_manifest, c["condition_key"])]

    if not any(pending_by_chunk.values()):
        return {"skipped_already_complete": True, "completed_conditions": len(ck_manifest.get("conditions", {}))}

    if ingest_mode == "direct":
        bundle_path, shard_ids, bundle_sha = build_direct_ingest_bundle()
        parts: List[Path] = []
        parts_meta: Dict[str, Any] = {}
    else:
        bundle_path = DIRECT_BUNDLE_PATH
        bundle_sha = ""
        parts, shard_ids, parts_meta = ensure_shards_tar_and_parts(part_bytes=part_bytes)

    usage_before = query_colab_usage()
    if int(usage_before["active_assignments"]) >= 1:
        raise RuntimeError(f"Active Colab assignments={usage_before['active_assignments']} >= 1")

    session_name = f"ubm_p3_2_all_{uuid.uuid4().hex[:6]}"
    holder: Dict[str, Any] = {"chunk_summaries": {}, "ingest_mode": ingest_mode, "part_bytes": int(part_bytes)}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        setup_meta_path = td_path / "p3_2_setup.json"
        setup_py_path = td_path / "p3_2_setup.py"
        inv_py_path = td_path / "p3_2_inv.py"
        chunk_py_path = td_path / "p3_2_chunk.py"

        if ingest_mode == "direct":
            setup_meta_path.write_text(
                json.dumps({"ingest_mode": "direct", "bundle_sha256": bundle_sha}),
                encoding="utf-8",
            )
            setup_py_path.write_text(REMOTE_DIRECT_INGEST_SCRIPT, encoding="utf-8")
        else:
            setup_meta_path.write_text(
                json.dumps(
                    {
                        "ingest_mode": "upload",
                        "part_names": parts_meta["part_names"],
                        "part_sha256s": parts_meta["part_sha256s"],
                        "tar_sha256": parts_meta["tar_sha256"],
                    }
                ),
                encoding="utf-8",
            )
            setup_py_path.write_text(REMOTE_SETUP_SCRIPT, encoding="utf-8")
            inv_py_path.write_text(REMOTE_INVENTORY_SCRIPT, encoding="utf-8")
        chunk_py_path.write_text(REMOTE_RUN_CHUNK_SCRIPT, encoding="utf-8")

        def stage_fn(ctx: Dict[str, Any]) -> Dict[str, Any]:
            wd = ctx["watchdog"]
            res_id = str(ctx["reservation_id"])
            t0 = time.perf_counter()
            session_created = False
            usage_live: Optional[Dict[str, Any]] = None
            gpu_name = "L4"

            try:
                _run_colab(["new", "-s", session_name, "--gpu", "L4"], timeout=180, check=True, retries=2)
                session_created = True
                wd.heartbeat("l4_created")

                usage_live = query_colab_usage()
                wd.heartbeat(f"live_rate={usage_live['usage_rate_cu_per_hour']}")

                _run_colab(
                    ["upload", "-s", session_name, str(setup_meta_path), "/content/p3_2_setup.json"],
                    timeout=120,
                    check=True,
                    retries=5,
                )

                if ingest_mode == "direct":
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
                else:
                    # Query remote inventory to skip already-completed parts matching size & SHA-256
                    inv_proc = _run_colab(
                        ["exec", "-s", session_name, "--file", str(inv_py_path), "--timeout", "120"],
                        timeout=150,
                        check=True,
                        retries=3,
                    )
                    remote_inv = _extract_json_marker(inv_proc.stdout + "\n" + inv_proc.stderr, "INVENTORY_JSON:")
                    skipped, pending_names = compute_upload_resume_skip(parts_meta, remote_inv)
                    wd.heartbeat(f"upload_resume:skip={len(skipped)},pending={len(pending_names)}")
                    part_map = {p.name: p for p in parts}
                    for idx, pname in enumerate(pending_names, start=1):
                        part_p = part_map[pname]
                        _run_colab(
                            ["upload", "-s", session_name, str(part_p), f"/content/shards_parts/{pname}"],
                            timeout=180,
                            check=True,
                            retries=6,
                            retry_delay=2.5,
                        )
                        if idx % 10 == 0 or idx == len(pending_names):
                            wd.heartbeat(f"upload_parts:{idx}/{len(pending_names)}")

                    setup_proc = _run_colab(
                        ["exec", "-s", session_name, "--file", str(setup_py_path), "--timeout", "420"],
                        timeout=450,
                        check=True,
                        retries=2,
                    )
                    setup_sum = _extract_json_marker(setup_proc.stdout + "\n" + setup_proc.stderr, "SETUP_RESULT_JSON:")
                    holder["setup_summary"] = setup_sum
                    gpu_name = str(setup_sum["gpu_name"])
                    wd.heartbeat("upload_setup_and_ubm_installed")

                for cid in ("C1", "C2", "C3", "C4"):
                    pending = pending_by_chunk[cid]
                    if not pending:
                        continue
                    cmeta_path = td_path / f"p3_2_meta_{cid}.json"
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
                        ["upload", "-s", session_name, str(cmeta_path), "/content/p3_2_chunk_meta.json"],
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

                    dl_dir = DOWNLOAD_PARTS_DIR / cid
                    dl_dir.mkdir(parents=True, exist_ok=True)
                    part_shas = csum.get("part_sha256s", {})
                    part_sizes = csum.get("part_sizes", {})
                    tar_local = td_path / f"p3_2_out_{cid}.tar"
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
                                    ["download", "-s", session_name, f"/content/p3_2_out_parts_{cid}/{pname}", str(plocal)],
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
                rate_source = "canonical_1_70"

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
                note=f"p3_2_auto_reconcile:{holder['rate_source']}",
                colab_cu_remaining_before=usage_before["balance_cu"],
                colab_cu_remaining_after=holder["usage_after"]["balance_cu"],
            )
            reconciled = True

    budget_after = get_cu_budget_status(DEFAULT_LEDGER, planned_est_cu=0.0)
    return {
        "mode": "single_session_c1_to_c4",
        "reservation_id": run_result["reservation_id"],
        "initial_reconciliation_status": run_result["reconciliation_status"],
        "auto_reconciled": reconciled,
        "elapsed_minutes": holder["elapsed_minutes"],
        "est_cu": holder["est_cu"],
        "rate_source": holder["rate_source"],
        "colab_delta_cu": holder["colab_delta_cu"],
        "budget_after": budget_after,
        "completed_conditions": len(load_checkpoint_manifest().get("conditions", {})),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="P3-2 Colab CLI L4 core fsaverage_1005 batch runner")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--ingest-mode",
        choices=("direct", "upload"),
        default="direct",
        help="direct: fetch ds004362 from OpenNeuro S3 inside L4 with SHA-256 verification; upload: 4-8 MB resumable upload fallback",
    )
    parser.add_argument(
        "--part-size-mb",
        type=int,
        default=TRANSFER_PART_BYTES // (1024 * 1024),
        help=f"Chunk size in MB for upload fallback and output download ({MIN_PART_SIZE_MB}-{MAX_PART_SIZE_MB})",
    )
    args = parser.parse_args()
    if not (MIN_PART_SIZE_MB <= args.part_size_mb <= MAX_PART_SIZE_MB):
        raise ValueError(f"--part-size-mb must be in [{MIN_PART_SIZE_MB}, {MAX_PART_SIZE_MB}], got {args.part_size_mb}")
    part_bytes = int(args.part_size_mb) * 1024 * 1024

    _ = load_experiment_config(DEFAULT_CONFIG_PATH, allow_hold_override=False, verify_manifests=True)
    chunks = build_p3_2_chunks(PROJECT_ROOT / CHANNEL_SETS_MANIFEST)

    if args.dry_run:
        res = run_gpu_stage(
            STAGE_ID,
            SINGLE_SESSION_PLANNED_CU,
            lambda ctx: {"skipped": True},
            config_path=DEFAULT_CONFIG_PATH,
            ledger_path=DEFAULT_LEDGER,
            reservations_path=DEFAULT_RESERVATIONS_PATH,
            shard_manifest_path=DEFAULT_SHARD_MANIFEST_PATH,
            dry_run=True,
            is_1batch_smoke=False,
            cu_rate_per_hour=DEFAULT_L4_RATE,
            project_root=PROJECT_ROOT,
        )
        res["ingest_config"] = {
            "ingest_mode": args.ingest_mode,
            "part_size_mb": args.part_size_mb,
            "part_bytes": part_bytes,
            "s3_base_url": OPENNEURO_S3_BASE,
            "total_passes": sum(len(v) for v in chunks.values()),
        }
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    res = run_all_single_session(
        chunks,
        batch_size=args.batch_size,
        ingest_mode=args.ingest_mode,
        part_bytes=part_bytes,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
