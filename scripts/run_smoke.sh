#!/usr/bin/env bash
# One-click 1-episode closed-loop recovery smoke test (with video & keyframes).
# Usage:
#   bash scripts/run_smoke.sh                 # run 1-episode missed-grasp recovery demo
#   bash scripts/run_smoke.sh --dry-run       # print resolved command without running MuJoCo
#   TASK_ID=5 bash scripts/run_smoke.sh --wrist-servo

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("$arg")
  fi
done

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/.venv/bin/python"
else
  PY="python3"
fi

if [[ -z "${MUJOCO_GL:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    export MUJOCO_GL=egl
    export PYOPENGL_PLATFORM=egl
  else
    export MUJOCO_GL=osmesa
    export PYOPENGL_PLATFORM=osmesa
  fi
fi

TASK_ID="${TASK_ID:-5}"
CAMERA_SIZE="${CAMERA_SIZE:-384}"
OFFSET_X="${OFFSET_X:-0.055}"
OFFSET_Y="${OFFSET_Y:-0.0}"
EXP_ID="${EXP_ID:-smoke_libero_t${TASK_ID}_closed_recovery}"

CMD=(
  "$PY" "$REPO_ROOT/eval/run_15_episodes.py"
  --backend libero
  --suite libero_object
  --task-id "$TASK_ID"
  --episodes 1
  --mode closed_loop
  --camera-mode both
  --camera-size "$CAMERA_SIZE"
  --shuffle-objects
  --first-grasp-offset "$OFFSET_X" "$OFFSET_Y"
  --record-video
  --save-keyframes
  --exp-id "$EXP_ID"
)
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

CASE_CMD=(
  "$PY" "$REPO_ROOT/eval/extract_failure_cases.py"
  --exp-dir "logs/$EXP_ID"
)

echo "[smoke] MUJOCO_GL=$MUJOCO_GL | PY=$PY | EXP_ID=$EXP_ID"
echo "[smoke] Command: ${CMD[*]}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[smoke] Post-check: ${CASE_CMD[*]}"
  exit 0
fi

"${CMD[@]}"
"${CASE_CMD[@]}"
echo "[smoke] Done -> logs/$EXP_ID/summary.md | videos/${EXP_ID}_ep01_seed0.mp4"
