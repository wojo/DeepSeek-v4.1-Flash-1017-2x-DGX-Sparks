# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`
#   2. scripts/local.sh (this setup's own values, above all WORKER and MODEL_DIR; sourced as bash), then ./.env
#   3. the defaults below
_cfg_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -f "$_cfg_root/scripts/local.sh" ]]; then
  declare -A _cfg_env=()
  while IFS= read -r _n; do _cfg_env[$_n]=${!_n}; done < <(compgen -e)
  source "$_cfg_root/scripts/local.sh"
  for _n in "${!_cfg_env[@]}"; do [[ "${!_n-}" == "${_cfg_env[$_n]}" ]] || export "$_n=${_cfg_env[$_n]}"; done
  unset _cfg_env
fi
if [[ -f "$_cfg_root/.env" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < "$_cfg_root/.env"
fi
unset _n _line _key _value

# ---------------------------------------------------------------- the two Sparks
TP=2
WORKER="${WORKER:-}"; FABRIC_PEER="${FABRIC_PEER:-}"
MASTER_PORT="${MASTER_PORT:-29571}"
MASTER_ADDR="${MASTER_ADDR:-}"
SOCKET_IFNAME="${SOCKET_IFNAME:-}"

# ---------------------------------------------------------------- weights & Engram
# DERISKED=0: Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw (default)
# DERISKED=1: Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw
DERISKED="${DERISKED:-0}"
if [[ "$DERISKED" == 1 ]]; then
  MODEL_REPO="${MODEL_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw}"
  SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214-DERISKED}"
elif [[ "$DERISKED" == 0 ]]; then
  MODEL_REPO="${MODEL_REPO:-Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw}"
  SERVED_NAME="${SERVED_NAME:-DeepSeek-V4.1-Flash-1214}"
else
  printf '[config.sh] ERROR: DERISKED must be 0 or 1 (got: %s)\n' "$DERISKED" >&2
  exit 1
fi
if [[ "$DERISKED" == 1 && "$MODEL_DIR" == "$HOME/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw" ]]; then
  printf '[config.sh] ERROR: DERISKED=1 cannot reuse the regular MODEL_DIR (%s); remove MODEL_DIR from scripts/local.sh or set a separate path.\n' "$MODEL_DIR" >&2
  exit 1
fi
WORKER_MODEL_DIR="${WORKER_MODEL_DIR:-$MODEL_DIR}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL_DIR")}"

# External Engram tables (layers 1 & 14) from the base release, packed per rank via tf-dsv41-engram-pack.
ENGRAM_ID="${ENGRAM_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
_erev=""; [[ "$ENGRAM_ID" == deepseek-ai/DeepSeek-V4.1-Flash-1214 ]] && _erev=1589ebaad349c28fa53ee02584ff0b48c1728522
ENGRAM_REVISION="${ENGRAM_REVISION-$_erev}"
ENGRAM_SHARDS="${ENGRAM_SHARDS:-model-00047-of-00048.safetensors model-00048-of-00048.safetensors}"
declare -A ENGRAM_SHARD_SIZE=([model-00047-of-00048.safetensors]=101535150936 [model-00048-of-00048.safetensors]=101537926640)

# ---------------------------------------------------------------- upstream TensorFold engine
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-83b5b7f186570f74066f31454b43f499d54a8628}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
ZIG_MIRRORS="${ZIG_MIRRORS-https://zig.linus.dev/zig}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"

# Build-only reference tools for Triton AOT cubins (aot/) and RoPE tables (rope.bin)
REF_TF_REV="${REF_TF_REV:-c4646171139ee8a3c38103eaa1699dad226ec12b}"
REF_RECIPE_REPO="${REF_RECIPE_REPO:-https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git}"
REF_RECIPE_REV="${REF_RECIPE_REV:-c2ff5c723979b258dd40dbbc8177d19b2911ee45}"
REF_PATCHES_REV="${REF_PATCHES_REV:-391d677b300d9b53e64f4265a261c0b329ea58e0}"

image_hash() {
  ( cd "$_cfg_root" || exit 1
    cat zig/patches-upstream/*.patch 2>/dev/null
    cat zig/Dockerfile
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE"
  ) | sha256sum | cut -c1-12
}
TAG_BASE="dsv41-mul1-tp2"
IMAGE="${IMAGE:-tensorfold-dsv41:$TAG_BASE-$(image_hash)}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-1017-exl3-tf}"

# ---------------------------------------------------------------- serving
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
CONTEXT="${CONTEXT:-1048576}"
POOL_TOKENS="${POOL_TOKENS:-1572864}"
PARALLEL="${PARALLEL:-4}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
DRAFTS="${DRAFTS:-1}"
COMM_BACKEND="${COMM_BACKEND:-roce}"
GRAPHS="${GRAPHS:-1}"
KV_SPLIT="${KV_SPLIT:-0}"
KV_SPLIT_COMPACT="${KV_SPLIT_COMPACT:-1}"
KV_SPLIT_DEDUP="${KV_SPLIT_DEDUP:-1}"
KV_SPLIT_EARLY="${KV_SPLIT_EARLY:-1}"
KV_SPLIT_HISTORY="${KV_SPLIT_HISTORY:-1}"
FORMS_INPLACE="${FORMS_INPLACE:-1}"
EXPERT_TOPP="${EXPERT_TOPP-0.85}"
IMAGES_MODE="${IMAGES_MODE:-native}"
GRAMMAR="${GRAMMAR:-1}"
SESSIONS="${SESSIONS:-1}"
SESSION_SLOTS="${SESSION_SLOTS:-1}"
SESSION_RAM_MIB="${SESSION_RAM_MIB:-256}"
SESSION_DISK_GIB="${SESSION_DISK_GIB:-64}"
PREFILL_PIECES="${PREFILL_PIECES:-1}"
PREFILL_DECODE_ROWS="${PREFILL_DECODE_ROWS:-512}"
SSE_PACE="${SSE_PACE:-1}"
ENGRAM_GATE="${ENGRAM_GATE:-1}"
ENGRAM_WARM="${ENGRAM_WARM:-1}"
ENGRAM_REAP_BATCH="${ENGRAM_REAP_BATCH:-1}"
ENGRAM_CACHE="${ENGRAM_CACHE:-524288}"
L2PF="${L2PF:-1}"
L2PF_MB="${L2PF_MB:-12}"
L2PF_O_MB="${L2PF_O_MB:-16}"
L2PF_F_MB="${L2PF_F_MB:-11}"
L2PF_X_MB="${L2PF_X_MB:-16}"
L2PF_HEAD_MB="${L2PF_HEAD_MB:-16}"
L2PF_DELAY_US="${L2PF_DELAY_US:-}"
L2PF_ENGRAM_LATE="${L2PF_ENGRAM_LATE:-1}"
ENGRAM_WKV_SHARD="${ENGRAM_WKV_SHARD:-1}"
L2PF_PACE_GBPS="${L2PF_PACE_GBPS:-150}"
L2PF_SITE_MASK="${L2PF_SITE_MASK:-}"
L2PF_O_NO_IX="${L2PF_O_NO_IX:-}"
L2PF_F2="${L2PF_F2:-1}"
ATTN_SPLIT_P2="${ATTN_SPLIT_P2:-1}"
DENSE_GB10="${DENSE_GB10:-1}"
MHC_SITE_ROWS="${MHC_SITE_ROWS:-512}"
DSPARK_WIDTH="${DSPARK_WIDTH:-5}"
DSPARK_NARROW="${DSPARK_NARROW:-3}"
MARKOV_FULL="${MARKOV_FULL:-2}"
DRAFT_ALPHA="${DRAFT_ALPHA:-}"
DRAFT_BETA="${DRAFT_BETA:-}"
DRAFT_TOPP="${DRAFT_TOPP:-}"
PF_DENSE_FP8="${PF_DENSE_FP8:-1}"
EXACT_MC="${EXACT_MC:-}"
PREFETCH_AHEAD="${PREFETCH_AHEAD:-1}"
R1="${R1:-1}"
OWN_PREFILL="${OWN_PREFILL:-1}"
PREFILL_MODE="${PREFILL_MODE:-replay}"
PF_DENSE="${PF_DENSE:-fused}"
GM_V2="${GM_V2:-1}"
GM_V3="${GM_V3:-1}"
PF_OVERLAP="${PF_OVERLAP:-0}"
PF_OVERLAP_SITE="${PF_OVERLAP_SITE:-0}"
PF_4K="${PF_4K:-0}"
PF_WS_SHARE="${PF_WS_SHARE:-0}"
GM_GU2="${GM_GU2:-0}"
INDEX_BUDGET_MIB="${INDEX_BUDGET_MIB:-64}"
INDEX_BOUND="${INDEX_BOUND:-1}"
SHORT_IDX_SKIP="${SHORT_IDX_SKIP:-1}"
STREAM_RB="${STREAM_RB:-2}"
KV_NORM_STORE="${KV_NORM_STORE:-1}"
KV_SKIP_CLEAN_SYNC="${KV_SKIP_CLEAN_SYNC:-1}"
ROUTER_GROUP_ROT="${ROUTER_GROUP_ROT:-1}"
X3LD_EPI="${X3LD_EPI:-1}"
ATTN_SPLIT_ROWS="${ATTN_SPLIT_ROWS:-}"
ATTN_SPLIT_SWA_ROWS="${ATTN_SPLIT_SWA_ROWS:-}"
DRAFT_ATTN_SPLIT_ROWS="${DRAFT_ATTN_SPLIT_ROWS:-}"
MHC_PFDEC="${MHC_PFDEC:-0}"
COEF_LATE="${COEF_LATE:-0}"
LIN2="${LIN2:-1}"
LIN2_CLUSTER="${LIN2_CLUSTER:-0}"
ROUND_GRAPH="${ROUND_GRAPH:-1}"
ROUND_GRAPH_HEAD="${ROUND_GRAPH_HEAD:-}"
CALIB="${CALIB:-zig}"
DEPTH_JOINT="${DEPTH_JOINT:-2}"
DEPTH_HOST_MS="${DEPTH_HOST_MS:-0.5}"
DEPTH_FAIR="${DEPTH_FAIR:-0.0}"
ROCE_CHUNKED_KB="${ROCE_CHUNKED_KB:-0}"
SAMPLED_CAL="${SAMPLED_CAL:-1}"
SAMP_BATCH="${SAMP_BATCH:-1}"
DRAFT_BATCH_PROJ="${DRAFT_BATCH_PROJ:-1}"
if [[ -z "${DRAFT_CHAIN+x}" ]]; then
  if (( PARALLEL <= 1 )); then DRAFT_CHAIN=0; else DRAFT_CHAIN=1; fi
fi
if [[ -z "${DRAFT_CHAIN_CUDA+x}" ]]; then
  if (( PARALLEL <= 1 )); then DRAFT_CHAIN_CUDA=0; else DRAFT_CHAIN_CUDA=1; fi
fi
MARGIN_CAL="${MARGIN_CAL:-1}"
NUCLEUS="${NUCLEUS:-64}"
DRAFT_OVERLAP="${DRAFT_OVERLAP:-1}"
DRAFT_CAPTURE="${DRAFT_CAPTURE:-1}"
SPEC_NUCLEUS="${SPEC_NUCLEUS:-1}"
if [[ -z "${ADAPT_BYPASS+x}" ]]; then
  if [[ -z "$EXPERT_TOPP" ]]; then ADAPT_BYPASS=4; else ADAPT_BYPASS=0; fi
fi
DRAFT_TEMP_SCALE="${DRAFT_TEMP_SCALE:-}"
DRAFT_TEMP_ADAPT="${DRAFT_TEMP_ADAPT:-0}"
HYBRID_SPARK="${HYBRID_SPARK:-0}"
MARKOV_FP8="${MARKOV_FP8:-1}"
COPY_DRAFTER="${COPY_DRAFTER:-1}"
COPY_FIRST="${COPY_FIRST:-1}"
LOOKUP="${LOOKUP:-1}"
LOOKUP_MIN="${LOOKUP_MIN:-4}"
PREDICTION="${PREDICTION:-1}"
PREDICTION_MAX="${PREDICTION_MAX:-65536}"
VISION="${VISION:-1}"
VISION_ON_WORKER="${VISION_ON_WORKER:-0}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_ADDR="${VISION_ADDR:-}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-50}"
VISION_MAX_ROWS="${VISION_MAX_ROWS:-40000}"
VISION_CONTAINER="${VISION_CONTAINER:-dsv41-vision}"
VISION_WAIT="${VISION_WAIT:-300}"
SECCOMP_IO_URING="${SECCOMP_IO_URING:-1}"
# spark-attic (https://github.com/bertholomus/spark-attic): lend unused GB10 display carveout to KV pool.
#   auto : enable per rank where atticd is ready with free carveout memory (default)
#   1    : require spark-attic on both ranks (fail fast if atticd is unavailable)
#   0    : disable display carveout
SPARK_ATTIC="${SPARK_ATTIC:-auto}"
SPARK_ATTIC_SOCKET="${SPARK_ATTIC_SOCKET:-/run/spark-attic/attic.sock}"
SPARK_ATTIC_KEY_FILE="${SPARK_ATTIC_KEY_FILE:-/etc/spark-attic/key}"
SPARK_ATTIC_STATUS_FILE="${SPARK_ATTIC_STATUS_FILE:-/run/spark-attic/status.json}"
SPARK_ATTIC_MIB="${SPARK_ATTIC_MIB:-auto}"
SPARK_ATTIC_MAX_MIB="${SPARK_ATTIC_MAX_MIB:-2044}"
FLOOR_GIB="${FLOOR_GIB:-3.5}"
FLOOR_HARD_GIB="${FLOOR_HARD_GIB:-2.0}"
SERVE_DIP_GIB="${SERVE_DIP_GIB:-2.0}"
PLAN_TIMEOUT="${PLAN_TIMEOUT:-1800}"
STALL_EXIT_S="${STALL_EXIT_S:-300}"

# ---------------------------------------------------------------- files & directories
HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
NFS_PATH="${NFS_PATH:-$HF_CACHE}"
NFS_SERVER="${NFS_SERVER:-}"
NFS_VOLUME="${NFS_VOLUME:-dsv41-1017-exl3-hf}"
HEAD_NFS_SERVER="${HEAD_NFS_SERVER:-}"
HEAD_NFS_VOLUME="${HEAD_NFS_VOLUME:-dsv41-hf-head}"

CACHE_ROOT="${CACHE_ROOT:-$HOME/.cache/dsv41-tensorfold}"
HEAD_ENGRAM_DIR="${HEAD_ENGRAM_DIR:-$CACHE_ROOT/engram-${ENGRAM_REVISION:0:8}-r0}"
WORKER_ENGRAM_DIR="${WORKER_ENGRAM_DIR:-\$HOME/.cache/dsv41-tensorfold/engram-${ENGRAM_REVISION:0:8}-r1}"
ASSETS_DIR="${ASSETS_DIR:-$CACHE_ROOT/assets-${MODEL_NAME}-ctx${CONTEXT}}"
WORKER_ASSETS_DIR="${WORKER_ASSETS_DIR:-\$HOME/.cache/dsv41-tensorfold/assets-${MODEL_NAME}-ctx${CONTEXT}}"
PREPARED_DIR="${PREPARED_DIR:-$CACHE_ROOT/prepared-${MODEL_NAME}}"
WORKER_PREPARED_DIR="${WORKER_PREPARED_DIR:-\$HOME/.cache/dsv41-tensorfold/prepared-${MODEL_NAME}}"
SESSIONS_DIR="${SESSIONS_DIR:-$CACHE_ROOT/sessions-${MODEL_NAME}}"
WORKER_SESSIONS_DIR="${WORKER_SESSIONS_DIR:-\$HOME/.cache/dsv41-tensorfold/sessions-${MODEL_NAME}}"
RUNTIME_CACHE_DIR="${RUNTIME_CACHE_DIR:-$CACHE_ROOT/cache-${MODEL_NAME}}"
WORKER_RUNTIME_CACHE_DIR="${WORKER_RUNTIME_CACHE_DIR:-\$HOME/.cache/dsv41-tensorfold/cache-${MODEL_NAME}}"

STATE_DIR="${STATE_DIR:-$HOME/.local/state/dsv41-tensorfold}"
LOG_DIR="${LOG_DIR:-$CACHE_ROOT/logs}"
LOG_KEEP="${LOG_KEEP:-10}"
LOG_MAX_SIZE="${LOG_MAX_SIZE-100m}"
LOG_MAX_FILE="${LOG_MAX_FILE:-3}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# ---------------------------------------------------------------- memory guards
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-110}"
MIN_AVAIL_WAIT_S="${MIN_AVAIL_WAIT_S:-120}"
MEMGUARD_GIB="${MEMGUARD_GIB:-2.0}"
MEMGUARD_HOLD_S="${MEMGUARD_HOLD_S:-4}"
MEMGUARD_HARD_GIB="${MEMGUARD_HARD_GIB:-1}"

# Shared engine env vars passed to both ranks AND to `tf-dsv41-assets aot-needs` so AOT matches serving 1:1.
dsv41_engine_env() {
  local -n _out=$1
  _out=(
    "TF_EXPERIMENTAL=deepseek"
    "TF_TP_WORLD=$TP"
    "TF_COMM_BACKEND=$COMM_BACKEND"
    "TF_DSV41_ASSETS=/assets"
    "TF_DSV41_ENGRAM_DIR=/engram"
    "TF_DSV41_PREPARED=/prepared"
    "TF_DSV41_PREPARED_WRITE=1"
    "TF_DSV41_CONTEXT=$CONTEXT"
    "TF_DSV41_POOL_TOKENS=$POOL_TOKENS"
    "TF_DSV41_SLOTS=$PARALLEL"
    "TF_DSV41_DRAFTS=$DRAFTS"
    "TF_DSV41_SLOT_DRAFTS=$DRAFTS"
    "TF_DSV41_SPEC_DRAFT=$DRAFTS"
    "TF_DSV41_DRAFT_GRAPHS=$DRAFTS"
    "TF_DSV41_GRAPHS=$GRAPHS"
    "TF_DSV41_R1=$R1"
    "TF_DSV41_OWN_PREFILL=$OWN_PREFILL"
    "TF_DSV41_SAMPLING=1"
    "TF_DSV41_KV_SPLIT=$KV_SPLIT"
    "TF_DSV41_KV_SPLIT_COMPACT=$KV_SPLIT_COMPACT"
    "TF_DSV41_KV_SPLIT_DEDUP=$KV_SPLIT_DEDUP"
    "TF_DSV41_KV_SPLIT_EARLY=$KV_SPLIT_EARLY"
    "TF_DSV41_KV_SPLIT_HISTORY=$KV_SPLIT_HISTORY"
    "TF_DSV41_FORMS_INPLACE=$FORMS_INPLACE"
    "TF_DSV41_FLOAT_LINEAR=1"
    "TF_DSV41_IMAGES=$IMAGES_MODE"
    "TF_DSV41_BIAS_VL=1"
    "TF_DSV41_GRAMMAR=$GRAMMAR"
    "TENSORFOLD_TOOL_GRAMMAR=0"
    "TF_DSV41_SESSIONS=$SESSIONS"
    "TF_DSV41_SESSION_SLOTS=$SESSION_SLOTS"
    "TF_DSV41_SESSION_RAM_MIB=$SESSION_RAM_MIB"
    "TF_DSV41_SESSION_DISK=/sessions"
    "TF_DSV41_SESSION_DISK_GIB=$SESSION_DISK_GIB"
    "TF_DSV41_SESSION_DISK_MIN=1024"
    "TF_DSV41_PREFILL_PIECES=$PREFILL_PIECES"
    "TF_DSV41_PREFILL_DECODE_ROWS=$PREFILL_DECODE_ROWS"
    "TF_SSE_PACE=$SSE_PACE"
    "TF_DSV41_ENGRAM_GATE=$ENGRAM_GATE"
    "TF_DSV41_ENGRAM_WARM=$ENGRAM_WARM"
    "TF_DSV41_ENGRAM_REAP_BATCH=$ENGRAM_REAP_BATCH"
    "TF_DSV41_ENGRAM_CACHE=$ENGRAM_CACHE"
    "TF_DSV41_L2PF=$L2PF"
    "TF_DSV41_L2PF_MB=$L2PF_MB"
    "TF_DSV41_L2PF_PACE_GBPS=$L2PF_PACE_GBPS"
    "TF_DSV41_PREFETCH_AHEAD=$PREFETCH_AHEAD"
    "TF_DSV41_PREFILL=$PREFILL_MODE"
    "TF_DSV41_PF_DENSE=$PF_DENSE"
    "TF_DSV41_GM_V2=$GM_V2"
    "TF_DSV41_GM_V3=$GM_V3"
    "TF_DSV41_PF_OVERLAP=$PF_OVERLAP"
    "TF_DSV41_PF_OVERLAP_SITE=$PF_OVERLAP_SITE"
    "TF_DSV41_INDEX_BUDGET_MIB=$INDEX_BUDGET_MIB"
    "TF_DSV41_INDEX_BOUND=$INDEX_BOUND"
    "TF_DSV41_SHORT_IDX_SKIP=$SHORT_IDX_SKIP"
    "TF_DSV41_STREAM_RB=$STREAM_RB"
    "TF_DSV41_KV_NORM_STORE=$KV_NORM_STORE"
    "TF_DSV41_KV_SKIP_CLEAN_SYNC=$KV_SKIP_CLEAN_SYNC"
    "TF_DSV41_ROUTER_GROUP_ROT=$ROUTER_GROUP_ROT"
    "TF_DSV41_X3LD_EPI=$X3LD_EPI"
    "TF_DSV41_MHC_PFDEC=$MHC_PFDEC"
    "TF_DSV41_COEF_LATE=$COEF_LATE"
    "TF_DSV41_LIN2=$LIN2"
    "TF_DSV41_LIN2_CLUSTER=$LIN2_CLUSTER"
    "TF_DSV41_ROUND_GRAPH=$ROUND_GRAPH"
    "TF_DSV41_CALIB=$CALIB"
    "TF_DSV41_CALIB_DIR=/cache/calib"
    "TF_DSV41_SAMPLED_CAL=$SAMPLED_CAL"
    "TF_DSV41_SAMP_BATCH=$SAMP_BATCH"
    "TF_DSV41_DRAFT_BATCH_PROJ=$DRAFT_BATCH_PROJ"
    "TF_DSV41_DRAFT_CHAIN=$DRAFT_CHAIN"
    "TF_DSV41_DRAFT_OVERLAP=$DRAFT_OVERLAP"
    "TF_DSV41_SPEC_NUCLEUS=$SPEC_NUCLEUS"
    "TF_DSV41_DRAFT_TEMP_ADAPT=$DRAFT_TEMP_ADAPT"
    "TF_DSV41_HYBRID_SPARK=$HYBRID_SPARK"
    "TF_DSV41_MARKOV_FP8=$MARKOV_FP8"
    "TF_DSV41_COPY_DRAFTER=$COPY_DRAFTER"
    "TF_DSV41_COPY_FIRST=$COPY_FIRST"
    "TF_DSV41_LOOKUP=$LOOKUP"
    "TF_DSV41_LOOKUP_MIN=$LOOKUP_MIN"
    "TF_DSV41_PREDICTION=$PREDICTION"
    "TF_DSV41_PREDICTION_MAX=$PREDICTION_MAX"
    "TF_DSV41_ROWS_CAP=64"
    "TF_DSV41_BRANCHES=1"
    "TF_DSV41_BRANCHES_PRIO=side"
    "TF_DSV41_MHC_DEFER=1"
    "TF_DSV41_GREEDY_GPU=1"
    "TF_DSV41_SCHEMA_PROMPT=1"
    "TF_DSV41_FLOOR_GIB=$FLOOR_GIB"
    "TF_DSV41_FLOOR_HARD_GIB=$FLOOR_HARD_GIB"
  )
  [[ -z "${SERVE_DIP_GIB:-${TF_DSV41_SERVE_DIP_GIB:-}}" ]] || _out+=("TF_DSV41_SERVE_DIP_GIB=${SERVE_DIP_GIB:-$TF_DSV41_SERVE_DIP_GIB}")
  [[ -z "${GRAPH_FLOOR_GIB:-${TF_DSV41_GRAPH_FLOOR_GIB:-}}" ]] || _out+=("TF_DSV41_GRAPH_FLOOR_GIB=${GRAPH_FLOOR_GIB:-$TF_DSV41_GRAPH_FLOOR_GIB}")
  [[ -z "${GRAPHS_MAX:-${TF_DSV41_GRAPHS_MAX:-}}" ]] || _out+=("TF_DSV41_GRAPHS_MAX=${GRAPHS_MAX:-$TF_DSV41_GRAPHS_MAX}")
  _out+=(
    "TF_DSV41_STALL_EXIT_S=$STALL_EXIT_S"
    "TF_TP_MAILBOX_MAX_KB=1024"
    "TF_TP_PLAN_LINK=rdma"
    "TF_TP_PLAN_PIN=auto"
    "TF_TP_PLAN_TIMEOUT=$PLAN_TIMEOUT"
    "TF_TP_ROCE_FAST=1"
    "TF_TP_ROCE_POLLERS=1"
    "TF_TP_ROCE_STAGGER_NS=150"
    "TF_TP_KERNEL_IMAGE=/opt/tensorfold/share/tp_mailbox.fatbin"
    "TF_DRAIN_S=20"
    "TF_SSE_KEEPALIVE_S=15"
    "NCCL_CUMEM_ENABLE=0"
    "NCCL_CUMEM_HOST_ENABLE=0"
    "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
  )
  [[ "$VISION" != "1" ]] || _out+=(
    "TF_DSV41_VISION_ADDR=${VISION_ADDR:-127.0.0.1:$VISION_PORT}"
    "TF_DSV41_VISION_MAX_IMAGES=$VISION_MAX_IMAGES"
    "TF_DSV41_VISION_MAX_ROWS=$VISION_MAX_ROWS"
  )
  [[ -z "$EXPERT_TOPP" ]] || _out+=("TF_DSV41_EXPERT_TOPP=$EXPERT_TOPP")
  [[ -z "$DRAFT_TEMP_SCALE" ]] || _out+=("TF_DSV41_DRAFT_TEMP_SCALE=$DRAFT_TEMP_SCALE")
  [[ "$PF_4K" != "1" ]] || _out+=("TF_DSV41_PF_4K=1" "TF_DSV41_PF_4K_MEMORY_OK=1")
  [[ "$PF_WS_SHARE" != "1" ]] || _out+=("TF_DSV41_PF_WS_SHARE=1")
  [[ "$GM_GU2" != "1" ]] || _out+=("TF_DSV41_GM_GU2=1")
  [[ -z "$ROUND_GRAPH_HEAD" ]] || _out+=("TF_DSV41_ROUND_GRAPH_HEAD=$ROUND_GRAPH_HEAD")
  [[ -z "$DEPTH_JOINT" ]] || _out+=("TF_DSV41_DEPTH_JOINT=$DEPTH_JOINT")
  [[ -z "$DEPTH_HOST_MS" ]] || _out+=("TF_DSV41_DEPTH_HOST_MS=$DEPTH_HOST_MS")
  [[ -z "$DEPTH_FAIR" ]] || _out+=("TF_DSV41_DEPTH_FAIR=$DEPTH_FAIR")
  [[ "$ROCE_CHUNKED_KB" == "0" || -z "$ROCE_CHUNKED_KB" ]] || _out+=("TF_TP_ROCE_CHUNKED_KB=$ROCE_CHUNKED_KB")
  [[ -z "$ATTN_SPLIT_ROWS" ]] || _out+=("TF_DSV41_ATTN_SPLIT_ROWS=$ATTN_SPLIT_ROWS")
  [[ -z "$ATTN_SPLIT_SWA_ROWS" ]] || _out+=("TF_DSV41_ATTN_SPLIT_SWA_ROWS=$ATTN_SPLIT_SWA_ROWS")
  [[ -z "$DRAFT_ATTN_SPLIT_ROWS" ]] || _out+=("TF_DSV41_DRAFT_ATTN_SPLIT_ROWS=$DRAFT_ATTN_SPLIT_ROWS")
  [[ -z "$DRAFT_CHAIN_CUDA" ]] || _out+=("TF_DSV41_DRAFT_CHAIN_CUDA=$DRAFT_CHAIN_CUDA")
  [[ -z "$MARGIN_CAL" ]] || _out+=("TF_DSV41_MARGIN_CAL=$MARGIN_CAL")
  [[ -z "$NUCLEUS" ]] || _out+=("TF_DSV41_NUCLEUS=$NUCLEUS")
  [[ -z "${DRAFT_PLAIN_STREAMS:-}" ]] || _out+=("TF_DSV41_DRAFT_PLAIN_STREAMS=$DRAFT_PLAIN_STREAMS")
  [[ -z "${DRAFT_CAPTURE:-}" ]] || _out+=("TF_DSV41_DRAFT_CAPTURE=$DRAFT_CAPTURE")
  [[ -z "${ADAPT_BYPASS:-}" ]] || _out+=("TF_DSV41_ADAPT_BYPASS=$ADAPT_BYPASS")
  [[ -z "${TF_DSV41_DIAG:-}" ]] || _out+=("TF_DSV41_DIAG=$TF_DSV41_DIAG")
  [[ -z "${TF_DSV41_WIN_PROF:-}" ]] || _out+=("TF_DSV41_WIN_PROF=$TF_DSV41_WIN_PROF")
  [[ -z "${TF_DSV41_PHASES:-}" ]] || _out+=("TF_DSV41_PHASES=$TF_DSV41_PHASES")
  [[ -z "${TF_DSV41_PROMPT_PROF:-}" ]] || _out+=("TF_DSV41_PROMPT_PROF=$TF_DSV41_PROMPT_PROF")
  [[ -z "$L2PF_SITE_MASK" ]] || _out+=("TF_DSV41_L2PF_SITE_MASK=$L2PF_SITE_MASK")
  [[ -z "$L2PF_O_NO_IX" ]] || _out+=("TF_DSV41_L2PF_O_NO_IX=$L2PF_O_NO_IX")
  [[ -z "$L2PF_F2" ]] || _out+=("TF_DSV41_L2PF_F2=$L2PF_F2")
  [[ -z "$L2PF_O_MB" ]] || _out+=("TF_DSV41_L2PF_O_MB=$L2PF_O_MB")
  [[ -z "$L2PF_F_MB" ]] || _out+=("TF_DSV41_L2PF_F_MB=$L2PF_F_MB")
  [[ -z "$L2PF_X_MB" ]] || _out+=("TF_DSV41_L2PF_X_MB=$L2PF_X_MB")
  [[ -z "$L2PF_HEAD_MB" ]] || _out+=("TF_DSV41_L2PF_HEAD_MB=$L2PF_HEAD_MB")
  [[ -z "$L2PF_DELAY_US" ]] || _out+=("TF_DSV41_L2PF_DELAY_US=$L2PF_DELAY_US")
  [[ -z "$L2PF_ENGRAM_LATE" ]] || _out+=("TF_DSV41_L2PF_ENGRAM_LATE=$L2PF_ENGRAM_LATE")
  [[ -z "$ENGRAM_WKV_SHARD" ]] || _out+=("TF_DSV41_ENGRAM_WKV_SHARD=$ENGRAM_WKV_SHARD")
  [[ -z "${PF_TBO:-}" ]] || _out+=("TF_DSV41_PF_TBO=$PF_TBO")
  [[ -z "$ATTN_SPLIT_P2" ]] || _out+=("TF_DSV41_ATTN_SPLIT_P2=$ATTN_SPLIT_P2")
  [[ -z "$DENSE_GB10" ]] || _out+=("TF_DSV41_DENSE_GB10=$DENSE_GB10")
  [[ -z "${DENSE_GB10_MTP:-}" ]] || _out+=("TF_DSV41_DENSE_GB10_MTP=$DENSE_GB10_MTP")
  [[ -z "${DENSE_PDL:-}" ]] || _out+=("TF_DSV41_DENSE_PDL=$DENSE_PDL")
  [[ -z "$MHC_SITE_ROWS" ]] || _out+=("TF_DSV41_MHC_SITE_ROWS=$MHC_SITE_ROWS")
  [[ -z "$DSPARK_WIDTH" ]] || _out+=("TF_DSV41_DSPARK_WIDTH=$DSPARK_WIDTH")
  [[ -z "${DSPARK_NARROW:-}" ]] || _out+=("TF_DSV41_DSPARK_NARROW=$DSPARK_NARROW")
  [[ -z "$DRAFT_ALPHA" ]] || _out+=("TF_DSV41_DRAFT_ALPHA=$DRAFT_ALPHA")
  [[ -z "$DRAFT_BETA" ]] || _out+=("TF_DSV41_DRAFT_BETA=$DRAFT_BETA")
  [[ -z "$DRAFT_TOPP" ]] || _out+=("TF_DSV41_DRAFT_TOPP=$DRAFT_TOPP")
  [[ -z "$PF_DENSE_FP8" ]] || _out+=("TF_DSV41_PF_DENSE_FP8=$PF_DENSE_FP8")
  [[ -z "$EXACT_MC" ]] || _out+=("TF_DSV41_EXACT_MC=$EXACT_MC")
  [[ -z "${DEPTH:-}" ]] || _out+=("TF_DSV41_DEPTH=$DEPTH")
  [[ -z "${DRAFT_DEPTH:-}" ]] || _out+=("TF_DSV41_DRAFT_DEPTH=$DRAFT_DEPTH")
  [[ -z "${DRAFT_SKIP:-}" ]] || _out+=("TF_DSV41_DRAFT_SKIP=$DRAFT_SKIP")
  [[ -z "${CODE_ACCEPT:-}" ]] || _out+=("TF_DSV41_CODE_ACCEPT=$CODE_ACCEPT")
  [[ -z "${TF_DSV41_PROFILE:-}" ]] || _out+=("TF_DSV41_PROFILE=$TF_DSV41_PROFILE")
  [[ -z "${TF_DSV41_ACCEPT_LOG:-}" ]] || _out+=("TF_DSV41_ACCEPT_LOG=$TF_DSV41_ACCEPT_LOG")
  [[ -z "${ATTN_PO_DISCARD:-${TF_DSV41_ATTN_PO_DISCARD:-}}" ]] || _out+=("TF_DSV41_ATTN_PO_DISCARD=${ATTN_PO_DISCARD:-$TF_DSV41_ATTN_PO_DISCARD}")
  [[ -z "${ATTN_SWA_DIRECT:-${TF_DSV41_ATTN_SWA_DIRECT:-}}" ]] || _out+=("TF_DSV41_ATTN_SWA_DIRECT=${ATTN_SWA_DIRECT:-$TF_DSV41_ATTN_SWA_DIRECT}")
  [[ -z "${ATTN_FUSE_WOA:-${TF_DSV41_ATTN_FUSE_WOA:-}}" ]] || _out+=("TF_DSV41_ATTN_FUSE_WOA=${ATTN_FUSE_WOA:-$TF_DSV41_ATTN_FUSE_WOA}")
  [[ -z "${L2PF_X_REORDER:-${TF_DSV41_L2PF_X_REORDER:-}}" ]] || _out+=("TF_DSV41_L2PF_X_REORDER=${L2PF_X_REORDER:-$TF_DSV41_L2PF_X_REORDER}")
  [[ -z "${EMC:-${TF_DSV41_EMC:-}}" ]] && _out+=("TF_DSV41_EMC=0") || _out+=("TF_DSV41_EMC=${EMC:-$TF_DSV41_EMC}")
  [[ -z "${MARKOV_RESCUE:-${TF_DSV41_MARKOV_RESCUE:-}}" ]] || _out+=("TF_DSV41_MARKOV_RESCUE=${MARKOV_RESCUE:-$TF_DSV41_MARKOV_RESCUE}")
  [[ -z "${MARKOV_ANCHOR:-${TF_DSV41_MARKOV_ANCHOR:-}}" ]] || _out+=("TF_DSV41_MARKOV_ANCHOR=${MARKOV_ANCHOR:-$TF_DSV41_MARKOV_ANCHOR}")
  [[ -z "${MARKOV_PARTS:-${TF_DSV41_MARKOV_PARTS:-}}" ]] || _out+=("TF_DSV41_MARKOV_PARTS=${MARKOV_PARTS:-$TF_DSV41_MARKOV_PARTS}")
  [[ -z "${MARKOV_TAIL:-${TF_DSV41_MARKOV_TAIL:-}}" ]] || _out+=("TF_DSV41_MARKOV_TAIL=${MARKOV_TAIL:-$TF_DSV41_MARKOV_TAIL}")
  [[ -z "${MARKOV_FULL:-${TF_DSV41_MARKOV_FULL:-}}" ]] || _out+=("TF_DSV41_MARKOV_FULL=${MARKOV_FULL:-$TF_DSV41_MARKOV_FULL}")
  [[ -z "${DSPARK_W2:-${TF_DSV41_DSPARK_W2:-}}" ]] && _out+=("TF_DSV41_DSPARK_W2=0") || _out+=("TF_DSV41_DSPARK_W2=${DSPARK_W2:-$TF_DSV41_DSPARK_W2}")
  [[ -z "${DSPARK_W1:-${TF_DSV41_DSPARK_W1:-}}" ]] || _out+=("TF_DSV41_DSPARK_W1=${DSPARK_W1:-$TF_DSV41_DSPARK_W1}")
  [[ -z "${DSPARK_FORCE_W:-${TF_DSV41_DSPARK_FORCE_W:-}}" ]] || _out+=("TF_DSV41_DSPARK_FORCE_W=${DSPARK_FORCE_W:-$TF_DSV41_DSPARK_FORCE_W}")
  [[ -z "${DSPARK_EMIT_J:-${TF_DSV41_DSPARK_EMIT_J:-}}" ]] || _out+=("TF_DSV41_DSPARK_EMIT_J=${DSPARK_EMIT_J:-$TF_DSV41_DSPARK_EMIT_J}")
  [[ -z "${DS_L2PF_MASK:-${TF_DSV41_DS_L2PF_MASK:-}}" ]] && _out+=("TF_DSV41_DS_L2PF_MASK=15") || _out+=("TF_DSV41_DS_L2PF_MASK=${DS_L2PF_MASK:-$TF_DSV41_DS_L2PF_MASK}")
  [[ -z "${DS_EXPERT_TOPP:-${TF_DSV41_DS_EXPERT_TOPP:-}}" ]] || _out+=("TF_DSV41_DS_EXPERT_TOPP=${DS_EXPERT_TOPP:-$TF_DSV41_DS_EXPERT_TOPP}")
  [[ -z "${DS_EXPERT_TOPP_MODE:-${TF_DSV41_DS_EXPERT_TOPP_MODE:-}}" ]] || _out+=("TF_DSV41_DS_EXPERT_TOPP_MODE=${DS_EXPERT_TOPP_MODE:-$TF_DSV41_DS_EXPERT_TOPP_MODE}")
  [[ -z "${DS_DRAFT_NUC:-${TF_DSV41_DS_DRAFT_NUC:-}}" ]] && _out+=("TF_DSV41_DS_DRAFT_NUC=1") || _out+=("TF_DSV41_DS_DRAFT_NUC=${DS_DRAFT_NUC:-$TF_DSV41_DS_DRAFT_NUC}")
  [[ -z "${DS_COMPACT:-${TF_DSV41_DS_COMPACT:-}}" ]] && _out+=("TF_DSV41_DS_COMPACT=1") || _out+=("TF_DSV41_DS_COMPACT=${DS_COMPACT:-$TF_DSV41_DS_COMPACT}")
  [[ -z "${ENGRAM_KEEPALIVE_MS:-${TF_DSV41_ENGRAM_KEEPALIVE_MS:-}}" ]] && _out+=("TF_DSV41_ENGRAM_KEEPALIVE_MS=25") || _out+=("TF_DSV41_ENGRAM_KEEPALIVE_MS=${ENGRAM_KEEPALIVE_MS:-$TF_DSV41_ENGRAM_KEEPALIVE_MS}")
  [[ -z "${BUCKET_VERIFY:-${TF_DSV41_BUCKET_VERIFY:-}}" ]] && _out+=("TF_DSV41_BUCKET_VERIFY=1") || _out+=("TF_DSV41_BUCKET_VERIFY=${BUCKET_VERIFY:-$TF_DSV41_BUCKET_VERIFY}")
  [[ -z "${MHC_PROJ_DEFER:-${TF_DSV41_MHC_PROJ_DEFER:-}}" ]] && _out+=("TF_DSV41_MHC_PROJ_DEFER=14") || _out+=("TF_DSV41_MHC_PROJ_DEFER=${MHC_PROJ_DEFER:-$TF_DSV41_MHC_PROJ_DEFER}")
  [[ -z "${MHC_PROJ_MIN_ROWS:-${TF_DSV41_MHC_PROJ_MIN_ROWS:-}}" ]] && _out+=("TF_DSV41_MHC_PROJ_MIN_ROWS=6") || _out+=("TF_DSV41_MHC_PROJ_MIN_ROWS=${MHC_PROJ_MIN_ROWS:-$TF_DSV41_MHC_PROJ_MIN_ROWS}")
  [[ -z "${MHC_PROJ_SPIN:-${TF_DSV41_MHC_PROJ_SPIN:-}}" ]] || _out+=("TF_DSV41_MHC_PROJ_SPIN=${MHC_PROJ_SPIN:-$TF_DSV41_MHC_PROJ_SPIN}")
  [[ -z "${NUC_COMPACT:-${TF_DSV41_NUC_COMPACT:-}}" ]] || _out+=("TF_DSV41_NUC_COMPACT=${NUC_COMPACT:-$TF_DSV41_NUC_COMPACT}")
  [[ -z "${DS_NUC_GAMMA:-${TF_DSV41_DS_NUC_GAMMA:-}}" ]] && _out+=("TF_DSV41_DS_NUC_GAMMA=0.5") || _out+=("TF_DSV41_DS_NUC_GAMMA=${DS_NUC_GAMMA:-$TF_DSV41_DS_NUC_GAMMA}")
  [[ -z "${DRAFT_ALPHA_TAIL:-${TF_DSV41_DRAFT_ALPHA_TAIL:-}}" ]] || _out+=("TF_DSV41_DRAFT_ALPHA_TAIL=${DRAFT_ALPHA_TAIL:-$TF_DSV41_DRAFT_ALPHA_TAIL}")
  [[ -z "${DRAFT_BETA_TAIL:-${TF_DSV41_DRAFT_BETA_TAIL:-}}" ]] || _out+=("TF_DSV41_DRAFT_BETA_TAIL=${DRAFT_BETA_TAIL:-$TF_DSV41_DRAFT_BETA_TAIL}")
  [[ -z "${ROCE_CPU:-${TF_TP_ROCE_CPU:-}}" ]] || _out+=("TF_TP_ROCE_CPU=${ROCE_CPU:-$TF_TP_ROCE_CPU}")
  [[ -z "${ROCE_BLOCKS:-${TF_TP_ROCE_BLOCKS:-}}" ]] || _out+=("TF_TP_ROCE_BLOCKS=${ROCE_BLOCKS:-$TF_TP_ROCE_BLOCKS}")
}

# Compatibility stubs for stop.sh (formerly scripts/port.sh)
port_stop_timeout() { echo "${STOP_TIMEOUT:-30}"; }
spill_fix_target() { :; }
spill_fix_owner() { :; }
spill_fix_container() { :; }

# Colours only on a terminal.
_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

[[ -z "${HF_TOKEN:-}" ]] || export HF_TOKEN
hub_dir()         { echo "$HF_CACHE/hub/models--${1//\//--}"; }
engram_cache_dir() { hub_dir "$ENGRAM_ID"; }
engram_rev()      { local rev=$ENGRAM_REVISION; [[ -n "$rev" ]] || rev=$(cat "$(engram_cache_dir)/refs/main" 2>/dev/null); echo "$rev"; }

model_fingerprint() {
  if [[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
    sha256sum "$MODEL_DIR/config.json" "$MODEL_DIR/model.safetensors.index.json" | sha256sum | cut -c1-16
  else
    echo "missing"
  fi
}

PREPARED_MARKER="$STATE_DIR/prepared"
prepared_state() {
  local f
  f=("engine=ashhart/TensorFold@${TF_REF:0:12}"
     "image=$(image_ident "$IMAGE")"
     "model=$MODEL_DIR@$(model_fingerprint)"
     "wmodel=$WORKER_MODEL_DIR"
     "engram=$ENGRAM_ID@$(engram_rev)"
     "henrgam=$HEAD_ENGRAM_DIR"
     "wengram=$WORKER_ENGRAM_DIR"
     "assets=$ASSETS_DIR"
     "context=$CONTEXT"
     "pool=$POOL_TOKENS"
     "kv_split=$KV_SPLIT"
     "parallel=$PARALLEL"
     "drafts=$DRAFTS"
     "w=$(worker_host 1)")
  (export LC_ALL=C; printf '%q ' "${f[@]}"; echo)
}
write_prepared_marker() {
  local state
  state=$(prepared_state) || return 1
  printf '%s\n' "$state" > "$PREPARED_MARKER.new" && mv -f "$PREPARED_MARKER.new" "$PREPARED_MARKER"
}

# ---------------------------------------------------------------- API key
API_KEY="${API_KEY:-0}"
API_KEY_FILE="${API_KEY_FILE:-$STATE_DIR/api-key}"
API_KEY_IN_CONTAINER=/run/secrets/tensorfold-api-key
api_key_ensure() {
  [[ -e "$API_KEY_FILE" ]] && { [[ "$(stat -c %a "$API_KEY_FILE")" =~ ^[0-7]00$ ]] || chmod 600 "$API_KEY_FILE"; return 0; }
  mkdir -p "$(dirname "$API_KEY_FILE")"
  ( umask 077; python3 -c 'import secrets; print("sk-tf-" + secrets.token_urlsafe(32))' > "$API_KEY_FILE" ) || die "could not write $API_KEY_FILE"
  log "Generated an API key in $API_KEY_FILE (mode 600); clients send it as Authorization: Bearer \$(cat $API_KEY_FILE)"
}
api_header_file() {
  local h="$STATE_DIR/curl-auth-header"
  ( umask 077; printf 'Authorization: Bearer %s\n' "$(head -n 1 "$API_KEY_FILE" | sed 's/^[^:]*: *//')" > "$h" ) && echo "$h"
}
