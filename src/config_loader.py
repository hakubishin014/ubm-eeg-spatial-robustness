"""P2/P3 experiment configuration loader & CLI entry hook enforcing manual PDF HOLD gates.

P2 Round 2 upgrades (M-4, M-5, M-7):
- Allowlist validation for all top-level HOLD/gated boolean flags (`UnknownHoldFlagError`
  on unknown or typo'd flags such as `use_luo_2021_typo` or `luo_style_*`).
- Validates `hold_gated_conditions` flag-to-HOLD mapping and invokes fail-closed
  `enforce_manual_pdf_gate` on all declared `hold_dependencies` and truthy gated flags.
- Enforces `p3_runner_contract.allow_hold_override == false` by raising `PermissionError`
  if any caller attempts `allow_hold_override=True`, and removes `--allow-hold-override`
  from the CLI entrypoint.
- Verifies SHA-256 integrity (and live channel recomputation parity) for frozen
  `configs/channel_sets_manifest.json` and `runs/splits/subject_folds_seed42.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.provenance_checker import map_channels_to_fsaverage_mni305_m  # noqa: E402
from src.data.ubm_adapter import (  # noqa: E402
    BLOCKED_HYPOTHESES,
    STANDARD_64_CHANNELS_1010,
    enforce_manual_pdf_gate,
    select_channel_indices,
)

KNOWN_GATED_FLAG_TO_HOLD: Dict[str, str] = {
    "assume_bci2000_hardware_filter": "HOLD-2",
    "assume_bci2000_hardware_reference": "HOLD-2",
    "compare_classical_mi_baselines": "HOLD-3",
    "use_luo2021_dropout_protocol": "HOLD-3",
}

_GATED_FLAG_PREFIXES = ("use_", "compare_", "assume_", "enable_", "allow_")
_GATED_FLAG_KEYWORDS = ("luo", "bci2000", "hold_override")
_NON_FLAG_HOLD_KEYS = frozenset({"hold_dependencies", "hold_gated_conditions", "luo2021_unlock_policy"})


class UnknownHoldFlagError(ValueError):
    """Raised when an unrecognized or typo'd top-level gated flag is detected (fail-closed)."""


def _canonical_sha256(payload: Dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_config_file(config_path: Path) -> Dict[str, Any]:
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to load .yaml/.yml experiment configs.") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Experiment config must be a mapping, got {type(data).__name__}.")
    return data


def _resolve_repo_path(rel_or_abs: str, config_path: Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    candidate_root = PROJECT_ROOT / p
    if candidate_root.exists():
        return candidate_root
    return config_path.resolve().parent / p


def _validate_gated_flags(cfg: Dict[str, Any]) -> List[str]:
    """Validate top-level gated flag allowlist and return HOLD IDs triggered by truthy flags."""
    declared_map = cfg.get("hold_gated_conditions")
    active_map: Dict[str, str] = dict(KNOWN_GATED_FLAG_TO_HOLD)
    if declared_map is not None:
        if not isinstance(declared_map, dict):
            raise ValueError("hold_gated_conditions must be a mapping of flag_name -> HOLD_ID.")
        for flag_name, hold_id in declared_map.items():
            if flag_name not in KNOWN_GATED_FLAG_TO_HOLD:
                raise UnknownHoldFlagError(
                    f"UNKNOWN_GATED_CONDITION: {flag_name!r} is not in allowlist "
                    f"{sorted(KNOWN_GATED_FLAG_TO_HOLD)}."
                )
            if hold_id not in BLOCKED_HYPOTHESES:
                raise ValueError(f"Unknown HOLD ID {hold_id!r} for flag {flag_name!r}.")
            if hold_id != KNOWN_GATED_FLAG_TO_HOLD[flag_name]:
                raise ValueError(
                    f"HOLD_MAPPING_MISMATCH: {flag_name!r} mapped to {hold_id!r}, "
                    f"expected {KNOWN_GATED_FLAG_TO_HOLD[flag_name]!r}."
                )

    for key in cfg.keys():
        if key in _NON_FLAG_HOLD_KEYS:
            continue
        lower = str(key).lower()
        looks_gated = lower.startswith(_GATED_FLAG_PREFIXES) or any(
            kw in lower for kw in _GATED_FLAG_KEYWORDS
        )
        if looks_gated and key not in active_map:
            raise UnknownHoldFlagError(
                f"UNKNOWN_OR_TYPO_GATED_FLAG: top-level key {key!r} is not an allowlisted "
                f"HOLD-gated flag ({sorted(active_map)})."
            )

    triggered: List[str] = []
    for flag_name, hold_id in active_map.items():
        val = cfg.get(flag_name, False)
        if not isinstance(val, bool):
            raise ValueError(f"Gated flag {flag_name!r} must be a boolean, got {type(val).__name__}.")
        if val:
            triggered.append(hold_id)
    return triggered


def verify_channel_sets_manifest(cfg: Dict[str, Any], config_path: Path) -> None:
    """Verify frozen channel_sets_manifest.json SHA-256 and recomputation parity."""
    m_cfg = cfg.get("dropout_modes_manifest")
    if not isinstance(m_cfg, dict):
        return
    manifest_path = _resolve_repo_path(str(m_cfg["path"]), config_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen channel sets manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = str(m_cfg["manifest_sha256"])
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    recomputed_sha = _canonical_sha256(body)
    if recomputed_sha != manifest.get("manifest_sha256") or recomputed_sha != expected_sha:
        raise ValueError(
            f"CHANNEL_MANIFEST_SHA256_MISMATCH: expected={expected_sha}, "
            f"file_declared={manifest.get('manifest_sha256')}, computed={recomputed_sha}."
        )
    if m_cfg.get("verify_recomputation_on_load", True):
        coords_m = map_channels_to_fsaverage_mni305_m(STANDARD_64_CHANNELS_1010)
        for entry in manifest["entries"]:
            seed = 42 if entry["seed"] is None else int(entry["seed"])
            recomputed = select_channel_indices(
                STANDARD_64_CHANNELS_1010,
                target_channels=int(entry["target_channels"]),
                mode=str(entry["mode"]),
                coords_m=coords_m,
                seed=seed,
            )
            if recomputed != entry["kept_indices"]:
                raise ValueError(
                    f"CHANNEL_MANIFEST_DRIFT for mode={entry['mode']} K={entry['target_channels']} "
                    f"seed={entry['seed']}: recomputed {recomputed} != frozen {entry['kept_indices']}."
                )


def verify_subject_folds_manifest(cfg: Dict[str, Any], config_path: Path) -> None:
    """Verify frozen subject_folds_seed42.json SHA-256."""
    split_cfg = cfg.get("evaluation", {}).get("split_protocol", {})
    if not isinstance(split_cfg, dict) or "split_file" not in split_cfg or "split_sha256" not in split_cfg:
        return
    split_path = _resolve_repo_path(str(split_cfg["split_file"]), config_path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Frozen subject folds file missing: {split_path}")
    split_obj = json.loads(split_path.read_text(encoding="utf-8"))
    body = {k: v for k, v in split_obj.items() if k != "split_sha256"}
    recomputed_sha = _canonical_sha256(body)
    expected_sha = str(split_cfg["split_sha256"])
    if recomputed_sha != split_obj.get("split_sha256") or recomputed_sha != expected_sha:
        raise ValueError(
            f"SUBJECT_FOLDS_SHA256_MISMATCH: expected={expected_sha}, "
            f"file_declared={split_obj.get('split_sha256')}, computed={recomputed_sha}."
        )


def load_experiment_config(
    config_path: Path,
    *,
    allow_hold_override: bool = False,
    verify_manifests: bool = True,
) -> Dict[str, Any]:
    """Load P2/P3 config, enforce allowlist + fail-closed HOLD gates, and verify manifests."""
    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    cfg = _parse_config_file(config_path)

    # Seal allow_hold_override when locked by p3_runner_contract (M-7 fix)
    contract = cfg.get("p3_runner_contract")
    if allow_hold_override and isinstance(contract, dict) and contract.get("allow_hold_override") is False:
        raise PermissionError(
            "HOLD_OVERRIDE_FORBIDDEN_BY_CONTRACT: p3_runner_contract.allow_hold_override is false."
        )

    holds_to_check: List[str] = list(cfg.get("hold_dependencies", []))
    holds_to_check.extend(_validate_gated_flags(cfg))

    for hold_id in sorted(set(holds_to_check)):
        enforce_manual_pdf_gate(hold_id, allow_override=allow_hold_override)

    if verify_manifests:
        verify_channel_sets_manifest(cfg, config_path)
        verify_subject_folds_manifest(cfg, config_path)

    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate P2/P3 experiment config, HOLD gates, and frozen manifests (override disabled)"
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config, allow_hold_override=False, verify_manifests=True)
    print(json.dumps({"status": "OK", "config_path": str(args.config), "keys": sorted(cfg.keys())}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
