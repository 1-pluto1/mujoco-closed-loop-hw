#!/usr/bin/env bash
# One-click environment setup & self-check for MuJoCo Closed-Loop Manipulation HW.
# Usage:
#   bash scripts/setup_env.sh               # create .venv & install requirements.txt + self-check
#   bash scripts/setup_env.sh --with-libero # also clone & install LIBERO into third_party/LIBERO
#   bash scripts/setup_env.sh --check-only  # run environment diagnostics without installing

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CHECK_ONLY=0
WITH_LIBERO=0
for arg in "$@"; do
  case "$arg" in
    --check-only) CHECK_ONLY=1 ;;
    --with-libero) WITH_LIBERO=1 ;;
    -h|--help)
      echo "Usage: bash scripts/setup_env.sh [--with-libero] [--check-only]"
      exit 0
      ;;
    *)
      echo "[setup] Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

PYTHON_SYS="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"

if [[ "$CHECK_ONLY" -eq 0 ]]; then
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "[setup] Creating virtual environment at $VENV_DIR using $PYTHON_SYS ..."
    "$PYTHON_SYS" -m venv "$VENV_DIR"
  fi
  echo "[setup] Installing Python dependencies from requirements.txt ..."
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$REPO_ROOT/requirements.txt"

  if [[ "$WITH_LIBERO" -eq 1 ]]; then
    LIBERO_DIR="$REPO_ROOT/third_party/LIBERO"
    if [[ ! -d "$LIBERO_DIR" ]]; then
      echo "[setup] Cloning LIBERO into $LIBERO_DIR ..."
      mkdir -p "$REPO_ROOT/third_party"
      git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
    fi
    echo "[setup] Installing LIBERO editable (--no-deps) ..."
    "$VENV_DIR/bin/pip" install -e "$LIBERO_DIR" --no-deps
  fi
fi

PY="$PYTHON_SYS"
if [[ -x "$VENV_DIR/bin/python" ]]; then
  PY="$VENV_DIR/bin/python"
fi

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

echo "=== Environment Self-Check ($PY) ==="
"$PY" - <<'PYEOF'
import importlib.util
import os
import sys

print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
for pkg in ("numpy", "PIL", "imageio", "imageio_ffmpeg", "mujoco", "robosuite", "torch", "bddl", "libero", "pytest"):
    ok = importlib.util.find_spec(pkg) is not None
    print(f"  {pkg:<15}: {'OK' if ok else 'MISSING'}")

has_key = any(os.environ.get(k) for k in ("VLM_API_KEY", "DEEPSEEK_LOW_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"))
print(f"VLM API Key  : {'SET' if has_key else 'NOT SET (copy .env.example -> .env)'}")
print(f"LIBERO_ROOT  : {os.environ.get('LIBERO_ROOT', '(auto-detect)')}")
print(f"MUJOCO_GL    : {os.environ.get('MUJOCO_GL', '(auto-detect)')}")
PYEOF

if [[ ! -f "$REPO_ROOT/.env" ]]; then
  echo "[setup] Tip: copy .env.example to .env and fill in DEEPSEEK_LOW_API_KEY (or VLM_API_KEY)."
fi
