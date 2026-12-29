#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Expected executable Python at $PYTHON_BIN" >&2
  ls -la "$PYTHON_BIN" >&2 || true
  exit 2
fi

echo "=== Preflight: verifying .venv Python and required packages ==="
"$PYTHON_BIN" -c "
import sys, importlib
print('executable:', sys.executable)
print('version:', sys.version.split()[0])
required = ['numpy', 'yaml', 'scipy', 'mne']
missing = []
for mod in required:
    try:
        m = importlib.import_module(mod)
        print(f'  {mod}: {getattr(m, \"__version__\", \"OK\")}')
    except Exception as exc:
        missing.append((mod, str(exc)))
if missing:
    raise SystemExit(f'MISSING_REQUIRED_PACKAGES: {missing}')
"

echo "=== Running full unittest suite (no silent skips) ==="
exec "$PYTHON_BIN" -m unittest discover -s tests -p "test_*.py" -v
