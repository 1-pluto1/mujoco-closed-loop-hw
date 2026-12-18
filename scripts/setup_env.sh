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
CHECK_ONLY="$CHECK_ONLY" WITH_LIBERO="$WITH_LIBERO" "$PY" - <<'PYEOF'
import importlib
import os
import subprocess
import sys
from pathlib import Path

repo_root = Path.cwd()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

check_only = os.environ.get("CHECK_ONLY") == "1"
with_libero = os.environ.get("WITH_LIBERO") == "1"

print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
required_pkgs = ("numpy", "PIL", "imageio", "imageio_ffmpeg", "mujoco", "robosuite", "torch", "bddl", "pytest")
missing_required = []
for pkg in required_pkgs:
    try:
        importlib.import_module(pkg)
        print(f"  {pkg:<15}: OK")
    except Exception as exc:
        missing_required.append(pkg)
        print(f"  {pkg:<15}: MISSING/ERROR ({type(exc).__name__}: {exc})")

libero_ok = False
try:
    importlib.import_module("libero")
    libero_ok = True
    print(f"  {'libero':<15}: OK")
except Exception as exc:
    hint = "run with --with-libero or set LIBERO_ROOT"
    print(f"  {'libero':<15}: MISSING ({hint}; {type(exc).__name__})")

from control.vlm_client import VLMConfig, is_placeholder_api_key

cfg = VLMConfig.from_env()
if not cfg.api_key:
    if os.environ.get("VLM_BASE_URL"):
        key_status = f"NOT SET (custom VLM_BASE_URL={cfg.base_url} requires explicit VLM_API_KEY)"
    elif os.environ.get("DEEPSEEK_BASE_URL"):
        key_status = f"NOT SET (DEEPSEEK_BASE_URL={cfg.base_url} requires DEEPSEEK_LOW_API_KEY / DEEPSEEK_API_KEY / VLM_API_KEY)"
    else:
        key_status = "NOT SET (copy .env.example -> .env)"
elif is_placeholder_api_key(cfg.api_key):
    key_status = "PLACEHOLDER (edit .env and replace example key before running)"
else:
    key_status = f"SET (endpoint={cfg.base_url}, model={cfg.model})"

print(f"VLM API Key  : {key_status}")
print(f"LIBERO_ROOT  : {os.environ.get('LIBERO_ROOT', '(auto-detect)')}")
print(f"MUJOCO_GL    : {os.environ.get('MUJOCO_GL', '(auto-detect)')}")
try:
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    print(f"Repo Git Rev : {rev}")
except Exception:
    pass

if missing_required:
    print(f"[setup] ERROR: Missing/broken required packages: {', '.join(missing_required)}", file=sys.stderr)
    sys.exit(1)
if (with_libero or check_only) and not libero_ok:
    print("[setup] ERROR: LIBERO is not importable. Run `bash scripts/setup_env.sh --with-libero` or set LIBERO_ROOT.", file=sys.stderr)
    sys.exit(1)
PYEOF

if [[ ! -f "$REPO_ROOT/.env" ]]; then
  echo "[setup] Tip: copy .env.example to .env and fill in DEEPSEEK_LOW_API_KEY (or VLM_API_KEY / OPENAI_API_KEY)."
fi
