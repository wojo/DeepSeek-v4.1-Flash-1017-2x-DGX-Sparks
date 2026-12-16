#!/usr/bin/env bash
# Serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) on two DGX Sparks with upstream TensorFold (ashhart/TensorFold):
#   - Rank 0 (this Spark): tensorfold-dsv41 serve /model ... (OpenAI/Anthropic API on PORT)
#   - Rank 1 (WORKER):     tf-dsv41 follow /model /assets
# Usage: ./start.sh [restart] [extra tensorfold-dsv41 serve args]
#   DRY_RUN=1 ./start.sh       # print both docker commands without starting anything
#   FOREGROUND=1 ./start.sh    # stay attached to rank 0 logs (for systemd)
#   PREPARE=0 ./start.sh       # skip automatic scripts/prepare.sh check
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh
source ./scripts/nodes.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-2400}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
for v in CONTEXT POOL_TOKENS PARALLEL MAX_TOKENS; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, not ${!v}"
done
(( CONTEXT <= 1048576 )) || die "CONTEXT is at most 1048576, not $CONTEXT"
(( PARALLEL <= 16 )) || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(low|medium|high|xhigh|max)$ ]] || die "REASONING_EFFORT must be low, medium, high, xhigh or max"
[[ "$SPARK_ATTIC" =~ ^(auto|0|1)$ ]] || die "SPARK_ATTIC must be auto, 0, or 1, not $SPARK_ATTIC"
[[ "$SPARK_ATTIC_MIB" == auto || ( "$SPARK_ATTIC_MIB" =~ ^[1-9][0-9]*$ && $(( SPARK_ATTIC_MIB % 2 )) -eq 0 ) ]] || \
  die "SPARK_ATTIC_MIB must be auto or a positive even integer (multiple of 2 MiB), not $SPARK_ATTIC_MIB"
[[ "$SPARK_ATTIC_MAX_MIB" =~ ^[1-9][0-9]*$ ]] || die "SPARK_ATTIC_MAX_MIB must be a positive integer, not $SPARK_ATTIC_MAX_MIB"
nccl_extra_collect
check_workers
need_workers

# Rank 0 command
SERVE=(tensorfold-dsv41 serve /model --host "$HOST" --port "$PORT" --name "$SERVED_NAME"
       --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS")
[[ "$THINKING" != 0 ]] || SERVE+=(--no-thinking)
[[ "$DRAFTS" != 0 ]] || SERVE+=(--no-drafts)
[[ -z "$REASONING_EFFORT" ]] || SERVE+=(--reasoning-effort "$REASONING_EFFORT")
[[ "$API_KEY" != 1 ]] || SERVE+=(--api-key-file "$API_KEY_IN_CONTAINER")
SERVE+=("$@")

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  TensorFold (ashhart/TensorFold @ %s) · %s%s\n' "$M" "${TF_REF:0:8}" "$SERVED_NAME" "$R"
printf '%s  %s · 2 x DGX Spark · %s slots · %s ctx / %s pool · EXL3 mul1 · port %s%s\n\n' \
  "$D" "$MODEL_NAME" "$PARALLEL" "$CONTEXT" "$POOL_TOKENS" "$PORT" "$R"

STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

command -v docker >/dev/null || die "docker is not installed"
mkdir -p "$STATE_DIR" "$LOG_DIR" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
exec 8>"$STATE_DIR/start.lock"
flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
(( DRY )) && log "DRY_RUN=1: printing docker commands; nothing is stopped, started or prepared"

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"
running_here()   { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
running_worker() { [[ "$(worker "$1" docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
exists_here()    { docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }
exists_worker()  { worker "$1" docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; }

if (( ! DRY )) && [[ "$MODE" == start ]] && running_here && running_worker 1; then
  state=$(prepared_state) || die "cannot compute prepared_state"
  [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || \
    die "requested configuration differs from running server; run ./start.sh restart"
  log "$CONTAINER_NAME is already running on both Sparks (port $PORT). Use ./start.sh restart or ./stop.sh."
  exit 0
fi

# ---------------------------------------------------------------- 1. setup
step 1 "Setup: image, mul1 weights, packed Engram shards, and Triton AOT assets"
need_prepare=0
case "${PREPARE:-auto}" in
  1) need_prepare=1 ;;
  0) ;;
  *) state=$(prepared_state) || die "cannot compute prepared_state"
     [[ "$state" == "$(cat "$PREPARED_MARKER" 2>/dev/null)" ]] || need_prepare=1 ;;
esac
if (( need_prepare )); then
  if (( DRY )); then
    log "DRY_RUN: scripts/prepare.sh would run now"
  else
    if running_here || running_worker 1; then
      log "Stopping running server before preparation"
      ./stop.sh
    fi
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE, $MODEL_NAME, packed Engram shards, and assets"
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || (( DRY )) || die "image $IMAGE missing"

# ---------------------------------------------------------------- 2. checks
step 2 "Checks: link, previous server, port, memory"
detect_links
log "Link: rendezvous $MASTER_ADDR:$MASTER_PORT"
for r in 0 1; do
  log "  rank $r ($( (( r == 0 )) && echo this node || worker_host "$r")): RoCE ${NODE_HCAS[r]} (GID ${NODE_GID[r]})"
done

if (( ! DRY )); then
  if exists_here || exists_worker 1; then ./stop.sh; fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  worker 1 "docker rm -f '$CONTAINER_NAME' >/dev/null 2>&1; true"
  if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"
  fi
  if (( MIN_AVAIL_GIB > 0 )); then
    await_memory || true
    here_gb=$HERE_GB
    if awk -v a="$here_gb" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $here_gb GiB memory available here, $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
    g=$WORKER_GB
    if awk -v a="$g" -v m="$MIN_AVAIL_GIB" 'BEGIN {exit !(a < m)}'; then
      die "only $g GiB memory available on $(worker_host 1), $MIN_AVAIL_GIB GiB needed (MIN_AVAIL_GIB=0 skips this check)"
    fi
  fi
  memguard_start
fi

# ---------------------------------------------------------------- 3. launch
foreground() {
  local watch w code
  trap './stop.sh; exit 130' INT TERM
  ( exec 8>&-
    while sleep 30; do
      running_here || exit 0
      worker 1 true 2>/dev/null || continue
      running_worker 1 && continue
      warn "rank 1 on $(worker_host 1) exited: stopping rank 0"
      docker stop -t "${STOP_TIMEOUT:-30}" "$CONTAINER_NAME" >/dev/null 2>&1
      exit 1
    done ) &
  watch=$!
  docker logs -f "$CONTAINER_NAME" || true
  kill "$watch" 2>/dev/null || true
  w=0; wait "$watch" || w=$?
  code=$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)
  [[ "$w" != 1 || "$code" != 0 ]] || code=1
  worker 1 "docker stop -t ${STOP_TIMEOUT:-30} '$CONTAINER_NAME'" >/dev/null 2>&1 || true
  exit "$code"
}

if [[ "${VISION:-1}" == 1 && "${VISION_ON_WORKER:-0}" == 1 ]]; then
  if [[ -n "$VISION_ADDR" ]]; then
    VISION_BIND="${VISION_HOST:-${VISION_ADDR%:*}}"
  else
    VISION_BIND="${VISION_HOST:-${LINK_WORKER_ADDR[1]:-$FABRIC_PEER}}"
    [[ -n "$VISION_BIND" ]] || die "VISION_ON_WORKER=1 requires FABRIC_PEER or a detected CX7 worker IP (or set VISION_ADDR)"
    VISION_ADDR="$VISION_BIND:$VISION_PORT"
  fi
else
  VISION_BIND="${VISION_HOST:-127.0.0.1}"
  VISION_ADDR="${VISION_ADDR:-$VISION_BIND:$VISION_PORT}"
fi

dsv41_engine_env ENGINE_ENV
MASTER_IP="${LINK_HEAD_ADDR[1]:-$MASTER_ADDR}"
ENGINE_ENV+=("TF_TP_MASTER=$MASTER_IP" "TF_TP_PORT=$MASTER_PORT" "TF_TP_DEVICE=0")
envs() { local x; for x in "$@"; do printf -- '-e %q ' "$x"; done; }

RUN_ARGS="--init --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 --cap-add IPC_LOCK --device /dev/infiniband"
[[ -z "$LOG_MAX_SIZE" ]] || RUN_ARGS+=" --log-driver json-file --log-opt max-size=$LOG_MAX_SIZE --log-opt max-file=$LOG_MAX_FILE"

SECCOMP_LOCAL="$PWD/scripts/seccomp-io-uring.json"
SECCOMP_WORKER="\$HOME/.local/state/dsv41-tensorfold/seccomp-io-uring.json"
SECCOMP_ARG_LOCAL=""
SECCOMP_ARG_WORKER=""
if [[ "${SECCOMP_IO_URING:-1}" == 1 && -s "$SECCOMP_LOCAL" ]]; then
  SECCOMP_ARG_LOCAL="--security-opt seccomp=$SECCOMP_LOCAL"
  SECCOMP_ARG_WORKER="--security-opt seccomp=$SECCOMP_WORKER"
  if (( ! DRY )); then
    worker 1 "mkdir -p \$HOME/.local/state/dsv41-tensorfold"
    scp -q "$SECCOMP_LOCAL" "$(worker_host 1):.local/state/dsv41-tensorfold/seccomp-io-uring.json"
  fi
fi

AUTH=()
if [[ "$API_KEY" == 1 ]]; then
  if (( DRY )); then log "DRY_RUN: API_KEY=1 would read $API_KEY_FILE"
  else api_key_ensure; AUTH=(-H "@$(api_header_file)"); fi
fi

# Multi-host TP bootstrap requires a shared rank secret file (mode 600) on every rank
RANK_SECRET_FILE="$STATE_DIR/rank-secret"
WORKER_RANK_SECRET_FILE="\$HOME/.local/state/dsv41-tensorfold/rank-secret"
if (( ! DRY )); then
  if [[ ! -s "$RANK_SECRET_FILE" ]]; then
    ( umask 077; head -c 32 /dev/urandom | base64 > "$RANK_SECRET_FILE" )
    chmod 600 "$RANK_SECRET_FILE"
  fi
  worker 1 "mkdir -p \$HOME/.local/state/dsv41-tensorfold && chmod 700 \$HOME/.local/state/dsv41-tensorfold"
  scp -q "$RANK_SECRET_FILE" "$(worker_host 1):.local/state/dsv41-tensorfold/rank-secret"
  worker 1 "chmod 600 $WORKER_RANK_SECRET_FILE"
fi
ENGINE_ENV+=("TF_RANK_SECRET_FILE=/run/secrets/rank-secret")

# ---------------------------------------------------------------- spark-attic (GB10 display carveout)
ATTIC_ACTIVE=(0 0)
ATTIC_MIB=(0 0)
ATTIC_SOCK_DIR="$(dirname "$SPARK_ATTIC_SOCKET")"
ATTIC_SOCK_NAME="$(basename "$SPARK_ATTIC_SOCKET")"

attic_probe_cmd() {
  python3 - "$SPARK_ATTIC_SOCKET" "$SPARK_ATTIC_KEY_FILE" "$SPARK_ATTIC_STATUS_FILE" \
    "$SPARK_ATTIC_MIB" "$SPARK_ATTIC_MAX_MIB" "$SPARK_ATTIC" "$DRY" <<'PY'
import json, os, stat, sys, time
sock, key, st_path, req_mib, max_mib, mode, dry = sys.argv[1:8]
max_mib = int(max_mib)
dry = (dry == "1")
try:
    s = os.stat(sock)
    if not stat.S_ISSOCK(s.st_mode):
        print("missing"); sys.exit(0)
except OSError:
    print("missing"); sys.exit(0)
if not os.path.exists(key):
    print("missing_key"); sys.exit(0)

def check_once():
    if not os.path.exists(st_path):
        if req_mib != "auto":
            return f"ok {int(req_mib)} ? ?"
        if mode == "1":
            return f"ok {min(1792, max_mib) // 2 * 2} ? ?"
        return "no_status"
    try:
        with open(st_path) as f:
            d = json.load(f)
    except Exception as e:
        return f"bad_status:{e}"
    every_s = int(d.get("every_s") or 10)
    updated = d.get("updated")
    if isinstance(updated, (int, float)) and updated > 0:
        age = time.time() - updated
        if age > max(60, every_s * 4):
            return f"stale:{int(age)}s"
    state = str(d.get("state") or "")
    if state != "ready":
        why = str(d.get("why") or "").replace(" ", "_")
        return f"not_ready:{state}:{why}" if why else f"not_ready:{state}"
    size_mib = int(d.get("size_mib") or 0)
    largest = int(d.get("largest_mib") or d.get("free_mib") or 0)
    lent = int(d.get("lent_mib") or 0)
    draining = int(d.get("draining_mib") or 0)
    ver = str(d.get("version") or "?")
    avail = (largest // 2) * 2
    if avail < 2 and (lent > 0 or draining > 0):
        if dry:
            avail = (size_mib // 2) * 2
        else:
            return "wait_reclaim"
    if req_mib == "auto":
        mib = (min(avail, max_mib) // 2) * 2
    else:
        want = int(req_mib)
        if want > avail:
            return f"insufficient:want={want}MiB,avail={avail}MiB"
        mib = want
    if mib < 2:
        return f"empty:size={size_mib}MiB"
    return f"ok {mib} {size_mib} {ver}"

deadline = time.time() + (0 if dry else 12)
while True:
    res = check_once()
    if res != "wait_reclaim" or time.time() >= deadline:
        if res == "wait_reclaim":
            res = "busy:slices_still_lent"
        print(res)
        break
    time.sleep(1)
PY
}

if [[ "$SPARK_ATTIC" != 0 ]]; then
  for r in 0 1; do
    if (( r == 0 )); then
      _ahost="this node"
      _ares=$(attic_probe_cmd 2>/dev/null) || _ares="probe_error"
    else
      _ahost="$(worker_host 1)"
      _ares=$(worker 1 "$(declare -f attic_probe_cmd); SPARK_ATTIC_SOCKET=$(printf '%q' "$SPARK_ATTIC_SOCKET") SPARK_ATTIC_KEY_FILE=$(printf '%q' "$SPARK_ATTIC_KEY_FILE") SPARK_ATTIC_STATUS_FILE=$(printf '%q' "$SPARK_ATTIC_STATUS_FILE") SPARK_ATTIC_MIB=$(printf '%q' "$SPARK_ATTIC_MIB") SPARK_ATTIC_MAX_MIB=$(printf '%q' "$SPARK_ATTIC_MAX_MIB") SPARK_ATTIC=$(printf '%q' "$SPARK_ATTIC") DRY=$(printf '%q' "$DRY") attic_probe_cmd" 2>/dev/null) || _ares="probe_error"
    fi
    read -r _astatus _amib _asize _aver <<< "$_ares"
    if [[ "$_astatus" == ok ]]; then
      ATTIC_ACTIVE[r]=1
      ATTIC_MIB[r]="$_amib"
      log "spark-attic: rank $r ($_ahost): borrowing ${_amib} MiB display carveout (atticd ${_aver}, ${_asize} MiB pool)"
    elif [[ "$SPARK_ATTIC" == 1 ]]; then
      die "SPARK_ATTIC=1 required on rank $r ($_ahost), probe returned: $_ares (see https://github.com/bertholomus/spark-attic or set SPARK_ATTIC=auto/0)"
    elif [[ "$_astatus" != missing ]]; then
      warn "spark-attic: rank $r ($_ahost) skipped ($_ares); using ordinary device memory"
    fi
  done
  unset _ahost _ares _astatus _amib _asize _aver
fi

step 3 "Launch: container $CONTAINER_NAME, rank 1 on $(worker_host 1), then rank 0 here"

if [[ "${VISION:-1}" == 1 ]]; then
  if [[ "${VISION_ON_WORKER:-0}" == 1 ]]; then
    if (( DRY )); then
      log "[dry-run] vision sidecar $VISION_CONTAINER on $(worker_host 1) ($VISION_BIND:$VISION_PORT, max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS)"
    else
      docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      worker 1 "docker rm -f '$VISION_CONTAINER' >/dev/null 2>&1; mkdir -p \$HOME/.cache/dsv41-tensorfold/vision"
      tar -C "$PWD/tools/vision" -cf - . | worker 1 "tar -C \$HOME/.cache/dsv41-tensorfold/vision -xf -"
      log "Vision sidecar: $VISION_CONTAINER on $(worker_host 1) ($VISION_BIND:$VISION_PORT, up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows)"
      worker 1 "docker run -d --name '$VISION_CONTAINER' --init --gpus all --network host --memory=6g \
        -e VISION_PRELOAD=1 \
        -v '$WORKER_MODEL_DIR:/model:ro' \
        -v \"\$HOME/.cache/dsv41-tensorfold/vision:/vision:ro\" \
        --entrypoint python3 \
        '$IMAGE' /vision/vision_encoder.py \
          --model /model --host '$VISION_BIND' --port '$VISION_PORT' \
          --max-images '$VISION_MAX_IMAGES' --max-rows '$VISION_MAX_ROWS' >/dev/null" \
        || die "could not start vision sidecar on $(worker_host 1)"
      for _ in $(seq 1 "$VISION_WAIT"); do
        worker 1 "ss -ltn 'sport = :$VISION_PORT' 2>/dev/null | grep -q LISTEN" && break
        sleep 1
      done
      worker 1 "ss -ltn 'sport = :$VISION_PORT' 2>/dev/null | grep -q LISTEN" \
        || die "vision sidecar failed to listen on $(worker_host 1) $VISION_BIND:$VISION_PORT (check: ssh $(worker_host 1) docker logs $VISION_CONTAINER)"
    fi
  else
    if (( DRY )); then
      log "[dry-run] vision sidecar $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (max_images=$VISION_MAX_IMAGES, max_rows=$VISION_MAX_ROWS)"
    else
      docker rm -f "$VISION_CONTAINER" >/dev/null 2>&1 || true
      worker 1 "docker rm -f '$VISION_CONTAINER' >/dev/null 2>&1; true" 2>/dev/null || true
      log "Vision sidecar: $VISION_CONTAINER on $VISION_BIND:$VISION_PORT (up to $VISION_MAX_IMAGES images/frames, $VISION_MAX_ROWS max rows)"
      docker run -d --name "$VISION_CONTAINER" --init --gpus all --network host --memory=6g \
        -e VISION_PRELOAD=1 \
        -v "$MODEL_DIR:/model:ro" \
        -v "$PWD/tools/vision:/vision:ro" \
        --entrypoint python3 \
        "$IMAGE" /vision/vision_encoder.py \
          --model /model --host "$VISION_BIND" --port "$VISION_PORT" \
          --max-images "$VISION_MAX_IMAGES" --max-rows "$VISION_MAX_ROWS" >/dev/null
      for _ in $(seq 1 "$VISION_WAIT"); do
        ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN && break
        sleep 1
      done
      ss -ltn "sport = :$VISION_PORT" 2>/dev/null | grep -q LISTEN || die "vision sidecar failed to listen on $VISION_BIND:$VISION_PORT (check: docker logs $VISION_CONTAINER)"
    fi
  fi
fi

ATTIC_VOL_R1=""
ATTIC_ENV_R1=()
if (( ATTIC_ACTIVE[1] == 1 )); then
  ATTIC_VOL_R1="-v $(printf '%q' "$ATTIC_SOCK_DIR"):/run/spark-attic -v $(printf '%q' "$SPARK_ATTIC_KEY_FILE"):/etc/spark-attic/key:ro"
  ATTIC_ENV_R1=(
    "TF_CUDA_CARVEOUT=1"
    "TF_CUDA_CARVEOUT_SOURCE=daemon"
    "TF_CUDA_CARVEOUT_SOCKET=/run/spark-attic/$ATTIC_SOCK_NAME"
    "TF_CUDA_CARVEOUT_KEY_FILE=/etc/spark-attic/key"
    "TF_CUDA_CARVEOUT_MIB=${ATTIC_MIB[1]}"
  )
fi

cmd1="tf-dsv41 follow /model /assets"
remote="mkdir -p $WORKER_PREPARED_DIR $WORKER_SESSIONS_DIR $WORKER_RUNTIME_CACHE_DIR && \
  docker run -d --name $CONTAINER_NAME $RUN_ARGS $SECCOMP_ARG_WORKER \
    -v $WORKER_MODEL_DIR:/model:ro \
    -v $WORKER_ENGRAM_DIR:/engram:ro \
    -v $WORKER_ASSETS_DIR:/assets:ro \
    -v $WORKER_RANK_SECRET_FILE:/run/secrets/rank-secret:ro \
    -v $WORKER_PREPARED_DIR:/prepared \
    -v $WORKER_SESSIONS_DIR:/sessions \
    -v $WORKER_RUNTIME_CACHE_DIR:/cache \
    ${ATTIC_VOL_R1} \
    $(envs "${ENGINE_ENV[@]}" "${ATTIC_ENV_R1[@]}" "TF_TP_RANK=1" "TF_TP_ROCE_HCA=${NODE_HCAS[1]}") \
    $(rank_nccl_env 1) \
    $IMAGE $cmd1"

if (( DRY )); then
  printf '[dry-run] rank 1 on %s:\n  %s\n' "$(worker_host 1)" "$remote"
else
  log "Rank 1 on $(worker_host 1): $cmd1"
  worker 1 "$remote" >/dev/null || die "could not start rank 1 on $(worker_host 1)"
fi

here=(docker run -d --name "$CONTAINER_NAME" $RUN_ARGS $SECCOMP_ARG_LOCAL
      -v "$MODEL_DIR:/model:ro"
      -v "$HEAD_ENGRAM_DIR:/engram:ro"
      -v "$ASSETS_DIR:/assets:ro"
      -v "$RANK_SECRET_FILE:/run/secrets/rank-secret:ro"
      -v "$PREPARED_DIR:/prepared"
      -v "$SESSIONS_DIR:/sessions"
      -v "$RUNTIME_CACHE_DIR:/cache")
if [[ "$API_KEY" == 1 ]]; then here+=(-v "$API_KEY_FILE:$API_KEY_IN_CONTAINER:ro"); fi
ATTIC_ENV_R0=()
if (( ATTIC_ACTIVE[0] == 1 )); then
  here+=(-v "$ATTIC_SOCK_DIR:/run/spark-attic" -v "$SPARK_ATTIC_KEY_FILE:/etc/spark-attic/key:ro")
  ATTIC_ENV_R0=(
    "TF_CUDA_CARVEOUT=1"
    "TF_CUDA_CARVEOUT_SOURCE=daemon"
    "TF_CUDA_CARVEOUT_SOCKET=/run/spark-attic/$ATTIC_SOCK_NAME"
    "TF_CUDA_CARVEOUT_KEY_FILE=/etc/spark-attic/key"
    "TF_CUDA_CARVEOUT_MIB=${ATTIC_MIB[0]}"
  )
fi
for x in "${ENGINE_ENV[@]}" "${ATTIC_ENV_R0[@]}" "TF_TP_RANK=0" "TF_TP_ROCE_HCA=${NODE_HCAS[0]}"; do here+=(-e "$x"); done
rank_nccl_args 0
here+=("${NCCL_ARGS[@]}" "$IMAGE" "${SERVE[@]}")

if (( DRY )); then
  printf '[dry-run] rank 0 here:\n  %s\n' "$(printf '%q ' "${here[@]}")"
  exit 0
fi
log "Rank 0 here: ${SERVE[*]}"
"${here[@]}" >/dev/null
[[ "${FOREGROUND:-0}" != 1 ]] || foreground

# ---------------------------------------------------------------- 4. load
step 4 "Loading: ~99 GiB of EXL3 mul1 weights per Spark, Engram tables, and KV pool"
docker logs -f "$CONTAINER_NAME" 2>&1 | sed -u "s/^/  ${D}│${R} /" &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
fail() {
  kill $LOGS_PID 2>/dev/null || true
  printf '%s── rank 1 (%s): last log lines ──%s\n' "$D" "$(worker_host 1)" "$R"
  worker 1 docker logs --tail 25 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
until curl -sf --max-time 5 "${AUTH[@]}" "$URL/v1/models" >/dev/null 2>&1; do
  running_here || fail "rank 0 exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  running_worker 1 || fail "rank 1 on $(worker_host 1) exited before the server was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s (WAIT_TIMEOUT)"
  sleep 5
done
kill $LOGS_PID 2>/dev/null || true
log "Server answered after $((SECONDS - start))s"

# ---------------------------------------------------------------- 5. smoke test
step 5 "Smoke test: one chat completion through both ranks"
if smoke=$(curl -s --max-time 300 "${AUTH[@]}" "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
             -d "{\"model\": \"$SERVED_NAME\", \"max_tokens\": 16, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Reply with the number only.\"}]}" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); c = r["choices"][0]["message"].get("content") or ""; assert c.strip(); print(repr(c.strip()[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the ranks are still running"
fi

if awk -v g="$MEMGUARD_GIB" 'BEGIN {exit !(g > 0)}'; then
  mem_here=$(mem_available_gib)
  mem_there=$(worker 1 "awk '/^MemAvailable:/ {printf \"%.1f\", \$2 / 1048576}' /proc/meminfo" 2>/dev/null || echo "?")
  log "Memory after load: ${mem_here} GiB available here, ${mem_there} GiB on $(worker_host 1) (memguard floor: $MEMGUARD_GIB GiB)"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED_NAME" "$PORT" "$R"
_attic_line=""
if (( ATTIC_ACTIVE[0] == 1 || ATTIC_ACTIVE[1] == 1 )); then
  _attic_line=$'\n'"    Attic    rank 0: $( (( ATTIC_ACTIVE[0] == 1 )) && echo "${ATTIC_MIB[0]} MiB" || echo off ) · rank 1: $( (( ATTIC_ACTIVE[1] == 1 )) && echo "${ATTIC_MIB[1]} MiB" || echo off ) (spark-attic)"
fi
cat <<EOF
    API      http://${IP:-<spark-address>}:$PORT/v1   (model: $SERVED_NAME)
    Engine   ashhart/TensorFold @ ${TF_REF:0:12} (dsv41-serve)
    Weights  $MODEL_DIR (EXL3 mul1)
    Window   $CONTEXT tokens · $PARALLEL slots · pool $POOL_TOKENS · drafts $( [[ "$DRAFTS" == 1 ]] && echo on || echo off)${_attic_line}
    Logs     docker logs -f $CONTAINER_NAME   (rank 1: ssh $(worker_host 1) docker logs -f $CONTAINER_NAME)
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
