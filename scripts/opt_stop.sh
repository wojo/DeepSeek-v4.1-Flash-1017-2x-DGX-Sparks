#!/usr/bin/env bash
# Gracefully stop opt_loop.sh after the current round finishes.
#
# Usage:
#   ./scripts/opt_stop.sh           # Arm graceful stop after current round finishes
#   ./scripts/opt_stop.sh --cancel  # Cancel a pending graceful stop
#   ./scripts/opt_stop.sh --status  # Check loop & stop status
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
  ROOT_DIR="$(dirname "$SCRIPT_DIR")"
else
  ROOT_DIR="$SCRIPT_DIR"
fi
cd "$ROOT_DIR"
mkdir -p logs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"
WATCHER_PID_FILE="logs/.opt_stop_watcher.pid"
LOOP_SCRIPT="$(readlink -f "${SCRIPT_DIR}/opt_loop.sh")"

find_loop_pids() {
  pgrep -f "opt_loop\.sh" 2>/dev/null | while read -r pid; do
    [[ "$pid" == "$$" ]] && continue
    local comm cwd
    comm="$(ps -o comm= -p "$pid" 2>/dev/null | tr -d " ")" || continue
    [[ "$comm" == "bash" ]] || continue
    cwd="$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)"
    [[ -z "$cwd" || "$cwd" == "$ROOT_DIR" ]] && echo "$pid"
  done || true
}

proc_start_epoch() {
  local pid="$1"
  local lstart
  lstart="$(ps -o lstart= -p "$pid" 2>/dev/null)" || return 1
  date -d "$lstart" +%s 2>/dev/null
}

is_legacy_loop() {
  local pid="$1"
  local p_epoch s_epoch
  [[ -f "$LOOP_SCRIPT" ]] || return 1
  p_epoch="$(proc_start_epoch "$pid")" || return 1
  s_epoch="$(stat -c %Y "$LOOP_SCRIPT")"
  (( p_epoch < s_epoch ))
}

MODE="arm"
case "${1:-}" in
  ""|--arm) MODE="arm" ;;
  --cancel) MODE="cancel" ;;
  --status) MODE="status" ;;
  -h|--help)
    sed -n "2,8p" "$0" | sed "s/^# \{0,1\}//"
    exit 0
    ;;
  *)
    echo "Unknown option: $1 (use --status, --cancel, or --help)" >&2
    exit 1
    ;;
esac

mapfile -t LOOP_PIDS < <(find_loop_pids)

if [[ "$MODE" == "status" ]]; then
  if (( ${#LOOP_PIDS[@]} == 0 )); then
    echo "opt_loop.sh: not running"
  else
    for pid in "${LOOP_PIDS[@]}"; do
      stat_str="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d " ")"
      kids="$(pgrep -P "$pid" 2>/dev/null | tr "\n" " " || true)"
      legacy=""
      is_legacy_loop "$pid" && legacy=" (started before stop-sentinel update)"
      echo "opt_loop.sh: running (PID ${pid}, STAT=${stat_str}, children=[${kids% }])${legacy}"
    done
  fi
  if [[ -f "$STOP_FILE" ]]; then
    echo "Graceful stop: ARMED (${STOP_FILE})"
  else
    echo "Graceful stop: not armed"
  fi
  if [[ -f "$WATCHER_PID_FILE" ]]; then
    wpid="$(cat "$WATCHER_PID_FILE" 2>/dev/null || true)"
    if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
      echo "Legacy watcher: running (PID ${wpid})"
    fi
  fi
  exit 0
fi

if [[ "$MODE" == "cancel" ]]; then
  rm -f "$STOP_FILE"
  if [[ -f "$WATCHER_PID_FILE" ]]; then
    wpid="$(cat "$WATCHER_PID_FILE" 2>/dev/null || true)"
    if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
      kill "$wpid" 2>/dev/null || true
      echo "Stopped legacy watcher (PID ${wpid})."
    fi
    rm -f "$WATCHER_PID_FILE"
  fi
  for pid in "${LOOP_PIDS[@]}"; do
    stat_str="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d " ")"
    if [[ "$stat_str" == T* ]]; then
      kill -CONT "$pid" 2>/dev/null || true
      echo "Resumed paused opt_loop.sh (PID ${pid})."
    fi
  done
  echo "Graceful stop cancelled."
  exit 0
fi

# MODE == arm
if (( ${#LOOP_PIDS[@]} == 0 )); then
  echo "No running opt_loop.sh found in ${ROOT_DIR}."
  exit 0
fi

touch "$STOP_FILE"
echo "Armed graceful stop (${STOP_FILE})."

for pid in "${LOOP_PIDS[@]}"; do
  if is_legacy_loop "$pid"; then
    if [[ -f "$WATCHER_PID_FILE" ]]; then
      wpid="$(cat "$WATCHER_PID_FILE" 2>/dev/null || true)"
      if [[ -n "$wpid" ]] && kill -0 "$wpid" 2>/dev/null; then
        echo "Legacy watcher already active (PID ${wpid}) for opt_loop.sh (PID ${pid})."
        continue
      fi
    fi

    mapfile -t KIDS < <(pgrep -P "$pid" 2>/dev/null || true)
    if (( ${#KIDS[@]} == 0 )); then
      kill -TERM "$pid" 2>/dev/null || true
      rm -f "$STOP_FILE"
      echo "opt_loop.sh (PID ${pid}) had no active child; stopped immediately."
      continue
    fi

    kill -STOP "$pid"
    setsid bash -c '
      loop_pid="$1"; stop_file="$2"; wpid_file="$3"; shift 3
      kids=("$@")
      while true; do
        alive=0
        for c in "${kids[@]}"; do
          st="$(ps -o stat= -p "$c" 2>/dev/null | tr -d " " || true)"
          if [[ -n "$st" && "$st" != Z* ]]; then
            alive=1
            break
          fi
        done
        (( alive == 0 )) && break
        sleep 2
      done
      sleep 1
      echo "[$(date "+%F %T")] Current round finished; gracefully stopped opt_loop.sh (PID ${loop_pid})." >> logs/opt_loop.out
      kill -KILL "$loop_pid" 2>/dev/null || true
      rm -f "$stop_file" "$wpid_file"
    ' _ "$pid" "$STOP_FILE" "$WATCHER_PID_FILE" "${KIDS[@]}" >/dev/null 2>&1 < /dev/null &
    wpid=$!
    echo "$wpid" > "$WATCHER_PID_FILE"
    echo "opt_loop.sh (PID ${pid}) will stop right after current round finishes (children: ${KIDS[*]}, watcher PID: ${wpid})."
  else
    echo "opt_loop.sh (PID ${pid}) will exit cleanly after the current round finishes."
  fi
done
