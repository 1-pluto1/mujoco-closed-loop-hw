#!/usr/bin/env bash
# One-click end-to-end reproduction:
#   1. Run 15-episode ablation & stress-test suite (G1~G4, optional G5) with object shuffling
#   2. Automatically extract recovery/failure timelines & keyframe paths for every group
#   3. Compile a 2-3 minute annotated H.264 demo video under videos/
#
# Usage:
#   bash scripts/run_all.sh                    # full G1~G4 x 15 episodes + 2-3 min demo video
#   bash scripts/run_all.sh --dry-run          # print resolved commands without running MuJoCo
#   INCLUDE_WRIST_SERVO=1 bash scripts/run_all.sh
#   ABLATION_GROUPS="G1 G2" EPISODES=5 bash scripts/run_all.sh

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
EPISODES="${EPISODES:-15}"
CAMERA_SIZE="${CAMERA_SIZE:-384}"
RECORD_FIRST_N="${RECORD_FIRST_N:-3}"
OFFSET_X="${OFFSET_X:-0.055}"
GRASP_NOISE_STD="${GRASP_NOISE_STD:-0.0}"
INCLUDE_WRIST_SERVO="${INCLUDE_WRIST_SERVO:-0}"
ABLATION_GROUPS="${ABLATION_GROUPS:-}"
RESUME="${RESUME:-0}"
DEMO_OUT="${DEMO_OUT:-videos/demo_final_2_3min.mp4}"

ABLATION_CMD=(
  "$PY" "$REPO_ROOT/eval/run_ablation.py"
  --backend libero
  --suite libero_object
  --task-id "$TASK_ID"
  --episodes "$EPISODES"
  --camera-size "$CAMERA_SIZE"
  --record-first-n "$RECORD_FIRST_N"
  --offset-x "$OFFSET_X"
  --grasp-noise-std "$GRASP_NOISE_STD"
  --shuffle-objects
)
if [[ "$INCLUDE_WRIST_SERVO" == "1" ]]; then
  ABLATION_CMD+=(--include-wrist-servo)
fi
if [[ "$RESUME" == "1" ]]; then
  ABLATION_CMD+=(--resume)
fi
if [[ -n "$ABLATION_GROUPS" ]]; then
  # shellcheck disable=SC2206
  GROUP_ARR=($ABLATION_GROUPS)
  ABLATION_CMD+=(--groups "${GROUP_ARR[@]}")
fi
if [[ "${#EXTRA_ARGS[@]}" -gt 0 ]]; then
  ABLATION_CMD+=("${EXTRA_ARGS[@]}")
fi

VIDEO_CMD=(
  "$PY" "$REPO_ROOT/eval/build_demo_video.py"
  --auto
  --strict-duration
  --output "$DEMO_OUT"
)

echo "[run_all] MUJOCO_GL=$MUJOCO_GL | PY=$PY | task=libero_object/$TASK_ID | episodes=$EPISODES"
echo "[run_all] Step 1 (Ablations): ${ABLATION_CMD[*]}"
echo "[run_all] Step 2 (Demo MP4) : ${VIDEO_CMD[*]}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

"${ABLATION_CMD[@]}"
"${VIDEO_CMD[@]}"
echo "[run_all] Complete!"
echo "  Comparison table : logs/ablation_libero_libero_object_t${TASK_ID}_comparison.md"
echo "  2-3 min demo MP4 : $DEMO_OUT"
