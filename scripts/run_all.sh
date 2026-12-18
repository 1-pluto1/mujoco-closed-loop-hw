#!/usr/bin/env bash
# One-click end-to-end reproduction:
#   1. Run 15-episode ablation & stress-test suite (G1~G5 by default) with object shuffling
#   2. Automatically extract recovery/failure timelines & keyframe paths for every group
#   3. Compile a 2-3 minute annotated H.264 demo video under videos/ (preserving tracked videos/demo.mp4)
#
# Usage:
#   bash scripts/run_all.sh                    # full G1~G5 x 15 episodes + 5-chapter videos/demo_reproduced.mp4
#   bash scripts/run_all.sh --dry-run          # print resolved commands without running MuJoCo
#   RESUME=1 bash scripts/run_all.sh           # resume completed logs/ (metrics-only if raw MP4s absent)
#   INCLUDE_WRIST_SERVO=0 RECORD_FIRST_N=3 bash scripts/run_all.sh
#   ABLATION_GROUPS="G1 G2" EPISODES=5 bash scripts/run_all.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("$arg")
  fi
done

if [[ "$DRY_RUN" -eq 0 && -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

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
RECORD_FIRST_N="${RECORD_FIRST_N:-15}"
OFFSET_X="${OFFSET_X:-0.055}"
GRASP_NOISE_STD="${GRASP_NOISE_STD:-0.0}"
INCLUDE_WRIST_SERVO="${INCLUDE_WRIST_SERVO:-1}"
ABLATION_GROUPS="${ABLATION_GROUPS:-}"
RESUME="${RESUME:-0}"
SKIP_VIDEO="${SKIP_VIDEO:-0}"
DEMO_MANIFEST="${DEMO_MANIFEST:-}"
# Write reproduced demo to a separate filename so tracked videos/demo.mp4 is never overwritten by default.
DEMO_OUT="${DEMO_OUT:-videos/demo_reproduced.mp4}"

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

VIDEO_PREFIX="ablation_libero_libero_object_t${TASK_ID}_"
if [[ -n "$DEMO_MANIFEST" ]]; then
  VIDEO_CMD=(
    "$PY" "$REPO_ROOT/eval/build_demo_video.py"
    --manifest "$DEMO_MANIFEST"
    --strict-duration
    --output "$DEMO_OUT"
  )
elif [[ "$TASK_ID" == "5" && -z "$ABLATION_GROUPS" && "$INCLUDE_WRIST_SERVO" == "1" && "$RECORD_FIRST_N" -ge 9 && -f "$REPO_ROOT/eval/demo_manifest.json" ]]; then
  VIDEO_CMD=(
    "$PY" "$REPO_ROOT/eval/build_demo_video.py"
    --manifest "$REPO_ROOT/eval/demo_manifest.json"
    --strict-duration
    --output "$DEMO_OUT"
  )
else
  VIDEO_CMD=(
    "$PY" "$REPO_ROOT/eval/build_demo_video.py"
    --auto
    --video-prefix "$VIDEO_PREFIX"
    --strict-duration
    --output "$DEMO_OUT"
  )
  shopt -s nullglob
  TASK_LOG_DIRS=("logs/${VIDEO_PREFIX}"*/)
  shopt -u nullglob
  if [[ "${#TASK_LOG_DIRS[@]}" -gt 0 ]]; then
    VIDEO_CMD+=(--results-dirs "${TASK_LOG_DIRS[@]}")
  fi
fi

_manifest_clips_exist() {
  local manifest_path="$1"
  "$PY" -c 'import json, pathlib, sys; m = json.load(open(sys.argv[1], encoding="utf-8")); r = pathlib.Path(sys.argv[2]); sys.exit(0 if all((pathlib.Path(c["video"]) if pathlib.Path(c["video"]).is_absolute() else r / c["video"]).is_file() for c in m.get("clips", [])) else 1)' "$manifest_path" "$REPO_ROOT"
}

echo "[run_all] MUJOCO_GL=$MUJOCO_GL | PY=$PY | task=libero_object/$TASK_ID | episodes=$EPISODES"
echo "[run_all] Step 1 (Ablations): ${ABLATION_CMD[*]}"
if [[ "$SKIP_VIDEO" == "1" ]]; then
  echo "[run_all] Step 2 (Demo MP4) : skipped (SKIP_VIDEO=1; tracked videos/demo.mp4 preserved)"
elif [[ "$DRY_RUN" -eq 1 && "$RESUME" == "1" ]]; then
  shopt -s nullglob
  DRY_RAW_CLIPS=("videos/${VIDEO_PREFIX}"*.mp4)
  shopt -u nullglob
  if [[ -n "$DEMO_MANIFEST" ]] && ! _manifest_clips_exist "$DEMO_MANIFEST"; then
    echo "[run_all] Step 2 (Demo MP4) : metrics-only resume (manifest raw MP4s absent; will preserve tracked videos/demo.mp4)"
  elif [[ -z "$DEMO_MANIFEST" && "${#DRY_RAW_CLIPS[@]}" -eq 0 ]]; then
    echo "[run_all] Step 2 (Demo MP4) : metrics-only resume (raw ablation MP4s absent; will preserve tracked videos/demo.mp4)"
  else
    echo "[run_all] Step 2 (Demo MP4) : ${VIDEO_CMD[*]}"
  fi
else
  echo "[run_all] Step 2 (Demo MP4) : ${VIDEO_CMD[*]}"
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi

"${ABLATION_CMD[@]}"

if [[ "$SKIP_VIDEO" == "1" ]]; then
  echo "[run_all] Complete (video step skipped; tracked videos/demo.mp4 preserved)!"
  echo "  Comparison table : logs/ablation_libero_libero_object_t${TASK_ID}_comparison.md"
  exit 0
fi

# Refresh scoped results_dirs now that Step 1 has populated logs/
if [[ -z "$DEMO_MANIFEST" ]]; then
  shopt -s nullglob
  TASK_LOG_DIRS=("logs/${VIDEO_PREFIX}"*/)
  RAW_CLIPS=("videos/${VIDEO_PREFIX}"*.mp4)
  shopt -u nullglob
  # If full Task 5 G1..G5 run produced all 5 curated storyboard clips, prefer eval/demo_manifest.json.
  if [[ "$TASK_ID" == "5" && -z "$ABLATION_GROUPS" && "$INCLUDE_WRIST_SERVO" == "1" && "$RECORD_FIRST_N" -ge 9 && -f "$REPO_ROOT/eval/demo_manifest.json" ]] && _manifest_clips_exist "$REPO_ROOT/eval/demo_manifest.json"; then
    VIDEO_CMD=(
      "$PY" "$REPO_ROOT/eval/build_demo_video.py"
      --manifest "$REPO_ROOT/eval/demo_manifest.json"
      --strict-duration
      --output "$DEMO_OUT"
    )
  else
    if [[ "$RESUME" == "1" && "${#RAW_CLIPS[@]}" -eq 0 ]]; then
      echo "[run_all] RESUME=1 reused committed logs/ (raw ablation MP4s are gitignored); preserving tracked videos/demo.mp4."
      echo "[run_all] To re-record raw videos and recompile the 5-chapter demo, run:"
      echo "  bash scripts/run_all.sh"
      echo "[run_all] Complete (metrics & case analyses refreshed)!"
      echo "  Comparison table : logs/ablation_libero_libero_object_t${TASK_ID}_comparison.md"
      echo "  Tracked demo MP4 : videos/demo.mp4"
      exit 0
    fi
    VIDEO_CMD=(
      "$PY" "$REPO_ROOT/eval/build_demo_video.py"
      --auto
      --video-prefix "$VIDEO_PREFIX"
      --strict-duration
      --output "$DEMO_OUT"
    )
    if [[ "${#TASK_LOG_DIRS[@]}" -gt 0 ]]; then
      VIDEO_CMD+=(--results-dirs "${TASK_LOG_DIRS[@]}")
    fi
  fi
else
  if [[ "$RESUME" == "1" ]] && ! _manifest_clips_exist "$DEMO_MANIFEST"; then
    echo "[run_all] RESUME=1 reused committed logs/ (manifest raw MP4s are absent/gitignored); preserving tracked videos/demo.mp4."
    echo "[run_all] Complete (metrics & case analyses refreshed)!"
    echo "  Comparison table : logs/ablation_libero_libero_object_t${TASK_ID}_comparison.md"
    echo "  Tracked demo MP4 : videos/demo.mp4"
    exit 0
  fi
fi

"${VIDEO_CMD[@]}"
echo "[run_all] Complete!"
echo "  Comparison table : logs/ablation_libero_libero_object_t${TASK_ID}_comparison.md"
echo "  Reproduced MP4   : $DEMO_OUT"
echo "  Tracked demo MP4 : videos/demo.mp4"
