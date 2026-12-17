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
    LIBERO_REPO="${LIBERO_REPO:-https://github.com/Lifelong-Robot-Learning/LIBERO.git}"
    LIBERO_REF="${LIBERO_REF:-8f1084e3132a39270c3a13ebe37270a43ece2a01}"
    if [[ ! -e "$LIBERO_DIR" ]]; then
      echo "[setup] Cloning pinned LIBERO ($LIBERO_REF) into $LIBERO_DIR ..."
      mkdir -p "$REPO_ROOT/third_party"
      git init "$LIBERO_DIR"
      git -C "$LIBERO_DIR" remote add origin "$LIBERO_REPO"
      git -C "$LIBERO_DIR" fetch --depth 1 origin "$LIBERO_REF"
      git -C "$LIBERO_DIR" checkout --detach FETCH_HEAD
    else
      if [[ ! -d "$LIBERO_DIR/.git" ]]; then
        echo "[setup] Error: $LIBERO_DIR exists without .git (incomplete clone). Remove it and re-run." >&2
        exit 1
      fi
      if [[ -n "$(git -C "$LIBERO_DIR" status --porcelain)" ]]; then
        echo "[setup] Error: $LIBERO_DIR has uncommitted changes; refusing to overwrite." >&2
        exit 1
      fi
      CUR_REV="$(git -C "$LIBERO_DIR" rev-parse HEAD 2>/dev/null || true)"
      if [[ "$CUR_REV" != "$LIBERO_REF" ]]; then
        echo "[setup] Updating $LIBERO_DIR ($CUR_REV -> $LIBERO_REF) ..."
        git -C "$LIBERO_DIR" remote set-url origin "$LIBERO_REPO" 2>/dev/null || git -C "$LIBERO_DIR" remote add origin "$LIBERO_REPO"
        git -C "$LIBERO_DIR" fetch --depth 1 origin "$LIBERO_REF"
        git -C "$LIBERO_DIR" checkout --detach FETCH_HEAD
      fi
    fi
    echo "[setup] Installing LIBERO editable (--no-deps) at $(git -C "$LIBERO_DIR" rev-parse --short HEAD) ..."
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
try:
    import subprocess
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    print(f"Repo Git Rev : {rev}")
except Exception:
    pass
PYEOF

if [[ ! -f "$REPO_ROOT/.env" ]]; then
  echo "[setup] Tip: copy .env.example to .env and fill in DEEPSEEK_LOW_API_KEY (or VLM_API_KEY)."
fi
