#!/usr/bin/env bash
# Prepare two DGX Sparks to serve DeepSeek-V4.1-Flash-1214 (EXL3 mul1) with upstream TensorFold (ashhart/TensorFold):
#   1. Preflight: docker, GPU, ssh to WORKER, CX7 link detection
#   2. Engine image (zig/Dockerfile: tensorfold-dsv41, tf-dsv41, tf-dsv41-token-map, tf-dsv41-assets,
#      tf-dsv41-engram-pack, libtfgrammar.so, tp_mailbox.fatbin) built locally and synced to WORKER
#   3. Local EXL3 (mul1) weights at MODEL_DIR verified and synced to WORKER_MODEL_DIR over CX7
#   4. External Engram shards (47 & 48 of deepseek-ai/DeepSeek-V4.1-Flash-1214) downloaded and packed per rank
#      (engram-l{1,14}-r0of2.bin here, engram-l{1,14}-r1of2.bin on WORKER)
#   5. Runtime assets (engram-token-map.bin, rope.bin, sigs.json, aot/ sm_121 Triton cubins) generated and synced
#   6. Prepared marker written
# Safe to re-run: every step skips work that is already done. Pass --rebuild to force Docker image rebuild.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh
source ./scripts/nodes.sh

REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

# ---------------------------------------------------------------- 1. preflight
mkdir -p "$STATE_DIR" "$CACHE_ROOT" "$HF_CACHE/hub" "$PREPARED_DIR" "$SESSIONS_DIR" "$RUNTIME_CACHE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks on both Sparks"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
nvidia-smi -L >/dev/null 2>&1 || warn "nvidia-smi failed on this node: is the NVIDIA driver working?"
check_workers
need_worker 1
worker 1 'docker info >/dev/null 2>&1' || die "$(worker_host 1) cannot talk to its docker daemon"
worker 1 'nvidia-smi -L >/dev/null 2>&1' || warn "nvidia-smi failed on $(worker_host 1)"
detect_links
log "Link: this node $HEAD_ADDR ($HEAD_DEV, RoCE $HEAD_HCAS) <-> $(worker_host 1) $WORKER_ADDR ($WORKER_DEV, RoCE $WORKER_HCAS)"

# ---------------------------------------------------------------- 2. engine image
hash=$(image_hash)
built=$(docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null || true)
if [[ $REBUILD -eq 1 || "$built" != "$hash" ]]; then
  docker image inspect "$BASE_IMAGE" >/dev/null 2>&1 || { log "Pulling $BASE_IMAGE"; docker pull "$BASE_IMAGE" >/dev/null; }
  log "Building $IMAGE from $TF_REPO @ ${TF_REF:0:12} (Zig $ZIG_VERSION, sm_121)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  cp zig/Dockerfile "$ctx/Dockerfile"
  mkdir -p "$ctx/patches-upstream"
  cp -r zig/patches-upstream/. "$ctx/patches-upstream/" 2>/dev/null || true
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  docker build "${nocache[@]}" -t "$IMAGE" -f "$ctx/Dockerfile" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" \
    --build-arg TF_REF="$TF_REF" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" \
    --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
    --build-arg IMAGE_HASH="$hash" \
    "$ctx"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built (hash $hash; --rebuild forces it)"
fi

ident=$(image_ident "$IMAGE")
if [[ "$(worker_image_ident 1 "$IMAGE")" != "$ident" ]]; then
  log "Copying $IMAGE to $(worker_host 1) (docker save | docker load)"
  docker save "$IMAGE" | worker 1 docker load >/dev/null
  [[ "$(worker_image_ident 1 "$IMAGE")" == "$ident" ]] || die "$(worker_host 1)'s $IMAGE differs from this Spark's"
fi
log "Image $IMAGE identical on both Sparks"

# ---------------------------------------------------------------- 3. local weights (mul1 EXL3) + sync to worker
[[ -d "$MODEL_DIR" ]] || die "MODEL_DIR does not exist: $MODEL_DIR
  Download the EXL3 checkpoint first, e.g.:
    hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw --local-dir \"$MODEL_DIR\"
  Or set MODEL_DIR in scripts/local.sh to your existing checkpoint path."
for f in config.json tokenizer.json model.safetensors.index.json; do
  [[ -s "$MODEL_DIR/$f" ]] || die "MODEL_DIR $MODEL_DIR is missing $f"
done
python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))
q = c.get("quantization_config") or {}
qm, cb = q.get("quant_method"), q.get("codebook")
assert qm == "exl3", f"expected exl3, got {qm}"
assert cb == "mul1", f"expected mul1 codebook, got {cb}"
ver, ab = q.get("version"), q.get("avg_bits")
print(f"Verified EXL3 mul1 checkpoint (version={ver}, avg_bits={ab})")
' "$MODEL_DIR/config.json"

log "Syncing $MODEL_DIR to $(worker_host 1):$WORKER_MODEL_DIR"
worker 1 "mkdir -p '$WORKER_MODEL_DIR'"
rsync -a --delete --info=progress2 "$MODEL_DIR/" "$(worker_host 1):$WORKER_MODEL_DIR/"

# ---------------------------------------------------------------- 4. external Engram shards (packed per rank)
have_r0=0
[[ -s "$HEAD_ENGRAM_DIR/engram-l1-r0of2.bin" && -s "$HEAD_ENGRAM_DIR/engram-l14-r0of2.bin" ]] && have_r0=1
have_r1=0
if worker 1 "test -s $WORKER_ENGRAM_DIR/engram-l1-r1of2.bin && test -s $WORKER_ENGRAM_DIR/engram-l14-r1of2.bin"; then
  have_r1=1
fi

if [[ $have_r0 -eq 0 || $have_r1 -eq 0 ]]; then
  command -v hf >/dev/null || die "the Hugging Face CLI ('hf') is not installed: pip install -U huggingface_hub"
  shards=($ENGRAM_SHARDS)
  inc=(--include model.safetensors.index.json --include config.json)
  for f in "${shards[@]}"; do inc+=(--include "$f"); done
  log "Downloading Engram shards (${ENGRAM_SHARDS// /, }) from $ENGRAM_ID @ ${ENGRAM_REVISION:0:8} (~203 GB; resumes)"
  if ! hf download "$ENGRAM_ID" ${ENGRAM_REVISION:+--revision "$ENGRAM_REVISION"} --cache-dir "$HF_CACHE/hub" "${inc[@]}" >/dev/null; then
    [[ -n "$ENGRAM_REVISION" ]] || die "$ENGRAM_ID: download failed"
    warn "$ENGRAM_ID: could not reach Hugging Face; checking files already here"
  fi
  ESNAP="$(engram_cache_dir)/snapshots/$(engram_rev)"
  for f in model.safetensors.index.json config.json "${shards[@]}"; do
    [[ -s "$ESNAP/$f" ]] || die "$ENGRAM_ID: $ESNAP/$f is missing"
  done
  for f in "${shards[@]}"; do
    [[ -n "${ENGRAM_SHARD_SIZE[$f]:-}" ]] || continue
    actual=$(stat -L -c %s "$ESNAP/$f")
    [[ "$actual" == "${ENGRAM_SHARD_SIZE[$f]}" ]] || \
      die "$f is $actual bytes, not ${ENGRAM_SHARD_SIZE[$f]}: remove $ESNAP and retry"
  done

  # Resolve snapshot path inside HF_CACHE so symlinks to ../../blobs resolve inside the container
  ESNAP_REL="${ESNAP#"$HF_CACHE"/}"
  if [[ $have_r0 -eq 0 ]]; then
    mkdir -p "$HEAD_ENGRAM_DIR"
    log "Packing rank 0 Engram shards into $HEAD_ENGRAM_DIR (~94 GiB)"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$HF_CACHE:/hf:ro" -v "$HEAD_ENGRAM_DIR:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack "/hf/$ESNAP_REL" /out --rank 0 --world 2
  fi

  if [[ $have_r1 -eq 0 ]]; then
    R1_STAGE="$CACHE_ROOT/engram-r1-stage"
    mkdir -p "$R1_STAGE"
    log "Packing rank 1 Engram shards (~94 GiB) and transferring to $(worker_host 1)"
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$HF_CACHE:/hf:ro" -v "$R1_STAGE:/out" \
      "$IMAGE" tf-dsv41-engram-pack pack "/hf/$ESNAP_REL" /out --rank 1 --world 2
    W_ENGRAM_RESOLVED=$(worker 1 "mkdir -p $WORKER_ENGRAM_DIR && eval echo $WORKER_ENGRAM_DIR")
    rsync -a --info=progress2 "$R1_STAGE/" "$(worker_host 1):$W_ENGRAM_RESOLVED/"
    rm -rf "$R1_STAGE"
  fi
else
  log "Packed Engram shards already present on both Sparks"
fi

# ---------------------------------------------------------------- 5. runtime assets (token map, rope.bin, Triton AOT)
./scripts/generate_assets.sh
W_ASSETS_RESOLVED=$(worker 1 "mkdir -p $WORKER_ASSETS_DIR $WORKER_PREPARED_DIR $WORKER_SESSIONS_DIR $WORKER_RUNTIME_CACHE_DIR && eval echo $WORKER_ASSETS_DIR")
log "Syncing runtime assets to $(worker_host 1):$W_ASSETS_RESOLVED"
rsync -a --delete "$ASSETS_DIR/" "$(worker_host 1):$W_ASSETS_RESOLVED/"

# ---------------------------------------------------------------- 6. prepared marker
write_prepared_marker
log "Preparation complete!"
