#!/usr/bin/env bash
# One-click offline CPU unit tests (no GPU or MuJoCo rollout required).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="python3"
fi

echo "[tests] Running offline CPU test suite with: $PY"
exec "$PY" -m pytest -v tests/ "$@"
