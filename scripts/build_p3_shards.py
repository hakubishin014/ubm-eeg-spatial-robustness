"""P3-0 0-CU CPU sharding, shard_manifest generation, and 318-run verification.

Strict compliance with AGENTS.md & configs/exp_matrix.yaml:
- CPU-only (0.0 CU). Never touches GPU and never modifies `runs/cu_ledger.csv`.
- Loads `configs/exp_matrix.yaml` via `src/config_loader.py` (no HOLD override).
- Enumerates all 318 expected primary runs (`primary_n106_w4450`, excluding
  sub-088, sub-092, sub-100) and tags each run with sensitivity cohort flags
  including `in_loo_sub089_n105` (N=105, 315 runs, 4,408 clean windows).
- Builds shards via `src/data/shard_builder.py::build_subject_run_shard` for all
  locally placed raw waveforms (`.set` / `.edf`).
- Recomputes file SHA-256, clean window counts, and all-False `bad_channel_mask`
  to produce:
    - `runs/shards/shard_manifest.json`
    - `runs/shards/shard_verification_318.json`
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_experiment_config  # noqa: E402
from src.data.shard_builder import (  # noqa: E402
    build_subject_run_shard,
    compute_file_sha256,
    generate_shard_manifest,
    inspect_shard_npz,
)
from src.data.ubm_adapter import (  # noqa: E402
    WINDOW_SECONDS,
    parse_events_tsv,
)

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "ds004362"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "exp_matrix.yaml"
DEFAULT_SHARDS_DIR = PROJECT_ROOT / "runs" / "shards"
DEFAULT_LEDGER_PATH = PROJECT_ROOT / "runs" / "cu_ledger.csv"


def read_ledger_cumulative_cu(ledger_path: Path) -> float:
    last_cum = 0.0
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            last_cum = float(row["cumulative_cu"])
    return round(last_cum, 6)


def _count_expected_clean_windows(
    dataset_dir: Path,
    subject: str,
    run: int,
    *,
    target_labels: Sequence[str],
    exclude_foreign_task_intrusion: bool,
) -> Dict[str, Any]:
    eeg_dir = dataset_dir / subject / "eeg"
    prefix = f"{subject}_task-motion_run-{run}"
    ev_path = eeg_dir / f"{prefix}_events.tsv"
    ej_path = eeg_dir / f"{prefix}_eeg.json"
    if not ev_path.is_file() or not ej_path.is_file():
        raise FileNotFoundError(f"Missing BIDS sidecar for {prefix}: {ev_path} / {ej_path}")

    ej = json.loads(ej_path.read_text(encoding="utf-8"))
    dur_s = float(ej["RecordingDuration"])
    events = parse_events_tsv(ev_path, recording_duration_s=dur_s)
    target_set = {lbl.upper() for lbl in target_labels}

    t1 = 0
    t2 = 0
    excluded_foreign = 0
    for i, ev in enumerate(events):
        if ev.canonical_label not in target_set:
            continue
        if ev.onset_s < 0.0 or (ev.onset_s + WINDOW_SECONDS) > dur_s + 1e-6:
            continue
        end_s = ev.onset_s + WINDOW_SECONDS
        foreign = [
            e
            for j, e in enumerate(events)
            if j != i
            and e.canonical_label in ("T1", "T2")
            and e.onset_s < end_s
            and (e.onset_s + e.duration_s) > ev.onset_s
        ]
        if exclude_foreign_task_intrusion and foreign:
            excluded_foreign += 1
            continue
        if ev.canonical_label == "T1":
            t1 += 1
        elif ev.canonical_label == "T2":
            t2 += 1

    return {
        "recording_duration_s": dur_s,
        "expected_t1_windows": t1,
        "expected_t2_windows": t2,
        "expected_clean_windows": t1 + t2,
        "excluded_foreign_intrusion_windows": excluded_foreign,
    }


def _find_raw_waveform(dataset_dir: Path, subject: str, run: int) -> Path | None:
    eeg_dir = dataset_dir / subject / "eeg"
    prefix = f"{subject}_task-motion_run-{run}"
    set_path = eeg_dir / f"{prefix}_eeg.set"
    if set_path.is_file():
        return set_path
    edf_path = eeg_dir / f"{prefix}_eeg.edf"
    if edf_path.is_file():
        return edf_path
    return None


def enumerate_expected_primary_runs(dataset_dir: Path, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    cohort_cfg = cfg["cohort_and_exclusions"]
    excluded_primary = set(cohort_cfg["excluded_subjects"])
    primary_runs = [int(r) for r in cohort_cfg["primary_runs"]]
    target_labels = list(cohort_cfg["target_labels"])
    exclude_foreign = bool(cohort_cfg.get("exclude_foreign_task_intrusion", True))

    sens = cohort_cfg["sensitivity_cohorts"]["cohorts"]
    loo089_ex_subs = set(sens["loo_sub089_n105_w4408"]["excluded_subjects"])
    loo104r8_ex_runs = set(sens["loo_sub104run8_n106_w4438"]["excluded_subject_runs"])
    looboth_ex_subs = set(sens["loo_both_n105_w4396"]["excluded_subjects"])
    looboth_ex_runs = set(sens["loo_both_n105_w4396"]["excluded_subject_runs"])

    subjects = sorted(
        p.name for p in dataset_dir.iterdir() if p.is_dir() and p.name.startswith("sub-")
    )
    primary_subjects = [s for s in subjects if s not in excluded_primary]

    expected: List[Dict[str, Any]] = []
    for sub in primary_subjects:
        for run in primary_runs:
            shard_id = f"{sub}_run-{run}"
            raw_path = _find_raw_waveform(dataset_dir, sub, run)
            win_info = _count_expected_clean_windows(
                dataset_dir,
                sub,
                run,
                target_labels=target_labels,
                exclude_foreign_task_intrusion=exclude_foreign,
            )
            membership = {
                "in_primary_n106": True,
                "in_loo_sub089_n105": sub not in loo089_ex_subs,
                "in_loo_sub104run8_n106": shard_id not in loo104r8_ex_runs,
                "in_loo_both_n105": (sub not in looboth_ex_subs) and (shard_id not in looboth_ex_runs),
            }
            expected.append(
                {
                    "shard_id": shard_id,
                    "subject": sub,
                    "run": run,
                    "raw_waveform_present": raw_path is not None,
                    "raw_waveform_path": str(raw_path.relative_to(PROJECT_ROOT)) if raw_path is not None else None,
                    "cohort_membership": membership,
                    **win_info,
                }
            )
    return expected


def _resolve_shard_path(raw_path_str: str, project_root: Path) -> Path:
    p = Path(raw_path_str)
    return p if p.is_absolute() else (project_root / p)


def verify_shards_against_expected(
    expected_runs: Sequence[Dict[str, Any]],
    manifest: Dict[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_ids: List[str] = []
    for entry in manifest.get("shards", []):
        sid = str(entry.get("shard_id", ""))
        if sid in by_id:
            duplicate_ids.append(sid)
        by_id[sid] = entry

    matched: List[Dict[str, Any]] = []
    mismatched: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []

    for exp in expected_runs:
        sid = exp["shard_id"]
        if sid not in by_id:
            missing.append(
                {
                    "shard_id": sid,
                    "subject": exp["subject"],
                    "run": exp["run"],
                    "expected_clean_windows": exp["expected_clean_windows"],
                    "in_loo_sub089_n105": exp["cohort_membership"]["in_loo_sub089_n105"],
                    "reason": "MISSING_RAW_WAVEFORM" if not exp.get("raw_waveform_present", False) else "SHARD_NOT_BUILT",
                }
            )
            continue

        entry = by_id[sid]
        issues: List[str] = []
        shard_path = _resolve_shard_path(str(entry["path"]), project_root)
        recomputed_sha: str | None = None
        if not shard_path.is_file():
            issues.append("shard_file_missing")
        else:
            recomputed_sha = compute_file_sha256(shard_path)
            if recomputed_sha != entry.get("sha256"):
                issues.append("sha256_mismatch")

        obs_wins = int(entry.get("clean_windows", -1))
        exp_wins = int(exp["expected_clean_windows"])
        if obs_wins != exp_wins:
            issues.append("clean_windows_mismatch")

        if entry.get("bad_channel_mask_all_false") is not True:
            issues.append("bad_channel_mask_non_false")

        record = {
            "shard_id": sid,
            "subject": exp["subject"],
            "run": exp["run"],
            "expected_clean_windows": exp_wins,
            "observed_clean_windows": obs_wins,
            "manifest_sha256": entry.get("sha256"),
            "recomputed_sha256": recomputed_sha,
            "in_loo_sub089_n105": exp["cohort_membership"]["in_loo_sub089_n105"],
        }
        if issues:
            record["issues"] = issues
            mismatched.append(record)
        else:
            matched.append(record)

    expected_id_set = {e["shard_id"] for e in expected_runs}
    unexpected_ids = sorted(set(by_id.keys()) - expected_id_set)

    n105_expected = [e for e in expected_runs if e["cohort_membership"]["in_loo_sub089_n105"]]
    n105_matched = [r for r in matched if r["in_loo_sub089_n105"]]
    n105_mismatched = [r for r in mismatched if r["in_loo_sub089_n105"]]
    n105_missing = [r for r in missing if r["in_loo_sub089_n105"]]

    return {
        "schema_version": "1.1.0",
        "cu_cost": 0.0,
        "expected_count": len(expected_runs),
        "expected_clean_windows": sum(int(e["expected_clean_windows"]) for e in expected_runs),
        "matched_count": len(matched),
        "mismatched_count": len(mismatched),
        "missing_count": len(missing),
        "duplicate_manifest_ids": duplicate_ids,
        "unexpected_manifest_ids": unexpected_ids,
        "loo_sub089_n105_summary": {
            "expected_count": len(n105_expected),
            "expected_clean_windows": sum(int(e["expected_clean_windows"]) for e in n105_expected),
            "matched_count": len(n105_matched),
            "mismatched_count": len(n105_mismatched),
            "missing_count": len(n105_missing),
        },
        "matched": matched,
        "mismatched": mismatched,
        "missing_ids": [m["shard_id"] for m in missing],
        "missing": missing,
    }


def run_p3_0_sharding(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    config_path: Path = DEFAULT_CONFIG_PATH,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    rebuild: bool = False,
) -> Dict[str, Any]:
    cfg = load_experiment_config(config_path, allow_hold_override=False, verify_manifests=True)
    expected_runs = enumerate_expected_primary_runs(dataset_dir, cfg)
    target_labels = list(cfg["cohort_and_exclusions"]["target_labels"])
    primary_runs = [int(r) for r in cfg["cohort_and_exclusions"]["primary_runs"]]

    shards_dir.mkdir(parents=True, exist_ok=True)

    for exp in expected_runs:
        sid = exp["shard_id"]
        out_path = shards_dir / f"{sid}.npz"
        if exp["raw_waveform_present"] and (rebuild or not out_path.is_file()):
            build_subject_run_shard(
                dataset_dir=dataset_dir,
                subject=exp["subject"],
                run=exp["run"],
                output_path=out_path,
                allowed_runs=primary_runs,
            )

    manifest_path = shards_dir / "shard_manifest.json"
    verification_path = shards_dir / "shard_verification_318.json"
    ledger_cum_cu = read_ledger_cumulative_cu(ledger_path)

    manifest = generate_shard_manifest(
        shards_dir=shards_dir,
        cfg=cfg,
        expected_runs=expected_runs,
        project_root=PROJECT_ROOT,
        ledger_cumulative_cu=ledger_cum_cu,
        output_manifest_path=manifest_path,
    )

    verification = verify_shards_against_expected(expected_runs, manifest, project_root=PROJECT_ROOT)
    verification["cu_ledger_cumulative_cu"] = ledger_cum_cu
    verification["manifest_path"] = str(manifest_path.relative_to(PROJECT_ROOT))
    verification_path.write_text(
        json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return {
        "manifest_path": str(manifest_path),
        "verification_path": str(verification_path),
        "matched_count": verification["matched_count"],
        "mismatched_count": verification["mismatched_count"],
        "missing_count": verification["missing_count"],
        "loo_sub089_n105_summary": verification["loo_sub089_n105_summary"],
        "cu_ledger_cumulative_cu": ledger_cum_cu,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="P3-0 0-CU CPU sharding & 318-run verification.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--shards-dir", type=Path, default=DEFAULT_SHARDS_DIR)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild existing .npz shards.")
    args = parser.parse_args()

    summary = run_p3_0_sharding(
        dataset_dir=args.dataset_dir,
        config_path=args.config_path,
        shards_dir=args.shards_dir,
        ledger_path=args.ledger_path,
        rebuild=args.rebuild,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
