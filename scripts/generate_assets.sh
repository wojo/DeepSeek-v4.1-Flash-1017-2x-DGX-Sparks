#!/usr/bin/env bash
# Generate DeepSeek-V4.1 CUDA runtime assets into ASSETS_DIR:
#   - engram-token-map.bin (via tf-dsv41-token-map in $IMAGE)
#   - rope.bin             (via dsv41_rope_tables.py in $IMAGE, CONTEXT + 2048 rows)
#   - sigs.json & aot/     (Triton AOT cubins for sm_121, enumerated by tf-dsv41-assets aot-needs for both ranks)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

mkdir -p "$ASSETS_DIR/aot" "$STATE_DIR"
REF_DIR="$CACHE_ROOT/triton-ref-${REF_TF_REV:0:8}"
TOOLS_DIR="$CACHE_ROOT/triton-tools-${REF_RECIPE_REV:0:8}"

# 1. Native Engram token map (no GPU)
if [[ ! -s "$ASSETS_DIR/engram-token-map.bin" ]]; then
  log "Generating engram-token-map.bin from $MODEL_DIR"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$MODEL_DIR:/model:ro" -v "$ASSETS_DIR:/assets" \
    "$IMAGE" tf-dsv41-token-map \
      --tokenizer /model/tokenizer.json \
      --config /model/config.json \
      --output /assets/engram-token-map.bin
fi

# 2. Fetch build-only Python reference tree + Triton AOT generator scripts (cached under $CACHE_ROOT)
if [[ ! -f "$REF_DIR/src/tensorfold/families/deepseek_v41/cuda/rope.py" ]]; then
  log "Fetching build-only Python reference tree (TensorFold ${REF_TF_REV:0:8} + 3 reference patches)"
  rm -rf "$REF_DIR.tmp" && mkdir -p "$REF_DIR.tmp"
  git init -q "$REF_DIR.tmp"
  git -C "$REF_DIR.tmp" remote add origin "$TF_REPO"
  git -C "$REF_DIR.tmp" fetch -q --depth 1 origin "$REF_TF_REV"
  git -C "$REF_DIR.tmp" checkout -q --detach FETCH_HEAD
  mkdir -p "$REF_DIR.tmp/.rec"
  git init -q "$REF_DIR.tmp/.rec"
  git -C "$REF_DIR.tmp/.rec" fetch -q --no-tags --depth 1 "$REF_RECIPE_REPO" "$REF_PATCHES_REV"
  mkdir -p "$REF_DIR.tmp/.patches"
  git -C "$REF_DIR.tmp/.rec" archive "$REF_PATCHES_REV" patches | tar -x -C "$REF_DIR.tmp/.patches"
  for p in 0001-spark-stack-060.patch 0002-deepseek-v41-family.patch 0003-dsv41-literal-added-tokens.patch; do
    git -C "$REF_DIR.tmp" apply --whitespace=nowarn "$REF_DIR.tmp/.patches/patches/$p"
  done
  rm -rf "$REF_DIR.tmp/.rec" "$REF_DIR.tmp/.patches"
  mv "$REF_DIR.tmp" "$REF_DIR"
fi

if [[ ! -f "$TOOLS_DIR/triton_fill.py" || ! -f "$TOOLS_DIR/dsv41_rope_tables.py" ]]; then
  log "Fetching Triton AOT & RoPE generator scripts (${REF_RECIPE_REV:0:8})"
  rm -rf "$TOOLS_DIR.tmp" && mkdir -p "$TOOLS_DIR.tmp/.gitrec"
  git init -q "$TOOLS_DIR.tmp/.gitrec"
  git -C "$TOOLS_DIR.tmp/.gitrec" fetch -q --no-tags --depth 1 "$REF_RECIPE_REPO" "$REF_RECIPE_REV"
  git -C "$TOOLS_DIR.tmp/.gitrec" archive "$REF_RECIPE_REV" engine/zig/tools/zig | \
    tar -x --strip-components=4 -C "$TOOLS_DIR.tmp"
  rm -rf "$TOOLS_DIR.tmp/.gitrec"
  mv "$TOOLS_DIR.tmp" "$TOOLS_DIR"
fi

# 3. RoPE tables (CONTEXT + 2048 rows)
ROPE_ROWS=$(( CONTEXT + 2048 ))
WANT_ROPE_BYTES=$(( 16 + 2 * ROPE_ROWS * 64 * 4 ))
if [[ ! -s "$ASSETS_DIR/rope.bin" || "$(stat -c %s "$ASSETS_DIR/rope.bin" 2>/dev/null || echo 0)" != "$WANT_ROPE_BYTES" ]]; then
  log "Generating rope.bin ($ROPE_ROWS rows for CONTEXT=$CONTEXT)"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -e PYTHONPATH=/ref/src -e HOME=/tmp \
    -v "$MODEL_DIR:/model:ro" -v "$ASSETS_DIR:/assets" -v "$REF_DIR:/ref:ro" -v "$TOOLS_DIR:/tools:ro" \
    "$IMAGE" python3 /tools/dsv41_rope_tables.py --config /model/config.json --rows "$ROPE_ROWS" --out /assets/rope.bin
fi

# 4. Triton kernel signatures (sigs.json)
if [[ ! -s "$ASSETS_DIR/sigs.json" ]]; then
  log "Generating Triton kernel signatures (sigs.json)"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton-cache \
    -v "$ASSETS_DIR:/assets" -v "$REF_DIR:/ref:ro" -v "$TOOLS_DIR:/tools:ro" \
    "$IMAGE" python3 /tools/triton_fill.py sigs --py /ref/src --out /assets/sigs.json
fi

# 5. Enumerate AOT needs for BOTH rank 0 and rank 1 under the exact serving environment, then compile missing cubins
dsv41_engine_env AOT_ENV
ENV_FLAGS=()
for kv in "${AOT_ENV[@]}"; do ENV_FLAGS+=(-e "$kv"); done

for r in 0 1; do
  log "Enumerating Triton AOT needs for rank $r (CONTEXT=$CONTEXT, POOL_TOKENS=$POOL_TOKENS, SLOTS=$PARALLEL, DRAFTS=$DRAFTS)"
  docker run --rm --network none --user "$(id -u):$(id -g)" \
    "${ENV_FLAGS[@]}" -e "TF_TP_RANK=$r" \
    -v "$ASSETS_DIR:/assets" \
    "$IMAGE" tf-dsv41-assets aot-needs /assets/sigs.json "/assets/needs-r${r}.json"

  log "Compiling missing sm_121 Triton AOT cubins for rank $r"
  docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton-cache \
    -v "$ASSETS_DIR:/assets" -v "$REF_DIR:/ref:ro" -v "$TOOLS_DIR:/tools:ro" \
    "$IMAGE" python3 /tools/triton_fill.py compile \
      --py /ref/src \
      --needs "/assets/needs-r${r}.json" \
      --options /tools/dsv41_triton_options.json \
      --arch 121 \
      --have /assets/aot \
      --out /assets/aot
done

[[ -s "$ASSETS_DIR/engram-token-map.bin" && -s "$ASSETS_DIR/rope.bin" && -s "$ASSETS_DIR/aot/aot.json" ]] || \
  die "Asset generation incomplete in $ASSETS_DIR"
log "Assets ready in $ASSETS_DIR ($(du -sh "$ASSETS_DIR" | cut -f1))"
