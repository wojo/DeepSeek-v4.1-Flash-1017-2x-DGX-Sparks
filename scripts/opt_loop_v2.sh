#!/usr/bin/env bash
# opt_loop_v2.sh — Decode-focused unattended optimization loop (v2).
#
# Focus:
#   #1 PRIMARY   : Non-greedy PROSE decode tok/s at temperature=1.0 (C=1, C=2/C=4, long-context)
#   #2 SECONDARY : Non-greedy CODE decode tok/s at temperature=1.0 (C=1, C=2/C=4, long-context)
#   GUARD ONLY   : Prefill & greedy/parity (no prefill optimization; regression/correctness checks only)
#
# Chains handoff_v<N-1>.md -> handoff_v<N>.md and runs a multi-turn Codex CLI consultation
# every CODEX_EVERY rounds (default: 3).
#
# Usage:
#   ./scripts/opt_loop_v2.sh                         # 10 rounds starting from next handoff
#   NUM_ROUNDS=8 EFFORT=high ./scripts/opt_loop_v2.sh
#   CODEX_MODEL="gpt-6.3-astra" CODEX_EVERY=3 CODEX_TURNS=3 ./scripts/opt_loop_v2.sh
#   tmux new -s opt-v2 'NUM_ROUNDS=8 EFFORT=high ./scripts/opt_loop_v2.sh'
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
if [[ "$(basename "$SCRIPT_DIR")" == "scripts" ]]; then
  ROOT_DIR="$(dirname "$SCRIPT_DIR")"
else
  ROOT_DIR="$SCRIPT_DIR"
fi
cd "$ROOT_DIR"
mkdir -p logs docs

STOP_FILE="${STOP_FILE:-logs/.opt_stop}"
check_stop() {
  if [[ -f "$STOP_FILE" ]]; then
    echo "[$(date '+%F %T')] Stop requested via ${STOP_FILE}; exiting gracefully."
    rm -f "$STOP_FILE"
    exit 0
  fi
}

# Default START_ROUND to (highest existing handoff_v*.md number + 1)
if [[ -z "${START_ROUND:-}" ]]; then
  latest_num=0
  for f in handoff_v*.md; do
    [[ -f "$f" ]] || continue
    n="${f#handoff_v}"
    n="${n%.md}"
    if [[ "$n" =~ ^[0-9]+$ ]] && (( n > latest_num )); then
      latest_num=$n
    fi
  done
  START_ROUND=$((latest_num + 1))
fi

NUM_ROUNDS="${NUM_ROUNDS:-10}"
END_ROUND=$((START_ROUND + NUM_ROUNDS - 1))
PRINT_TIMEOUT="${PRINT_TIMEOUT:-0s}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-}"
REPORT_PREFIX="${REPORT_PREFIX:-docs/neon}"
EXTRA_NOTE="${EXTRA_NOTE:-}"
PROMPT_FILE="${PROMPT_FILE:-}"

CODEX_EVERY="${CODEX_EVERY:-3}"
CODEX_MODEL="${CODEX_MODEL:-gpt-6.3-astra}"
CODEX_TURNS="${CODEX_TURNS:-3}"

if (( CODEX_EVERY > 0 )) && ! command -v codex >/dev/null 2>&1; then
  echo "WARN: 'codex' CLI not found in PATH. Install Codex CLI (or add it to PATH) before round ${CODEX_EVERY}, or set CODEX_EVERY=0 to disable." >&2
fi

AGY_FLAGS=(
  --dangerously-skip-permissions
  --print-timeout "$PRINT_TIMEOUT"
)
[[ -n "$MODEL" ]]  && AGY_FLAGS+=(--model "$MODEL")
[[ -n "$EFFORT" ]] && AGY_FLAGS+=(--effort "$EFFORT")

PENDING_CONSULT=""

for (( idx=1; idx<=NUM_ROUNDS; idx++ )); do
  check_stop
  r=$((START_ROUND + idx - 1))
  PREV_HANDOFF="handoff_v$((r - 1)).md"
  if [[ ! -f "$PREV_HANDOFF" ]]; then
    PREV_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
  fi

  NEXT_HANDOFF="handoff_v${r}.md"
  REPORT="${REPORT_PREFIX}_${r}.md"
  LOG="logs/opt_round_${r}.log"

  CONSULT_NOTE=""
  if [[ -n "$PENDING_CONSULT" && -f "$PENDING_CONSULT" ]]; then
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent Codex CLI brainstorm) and prioritize the strongest verified decode ideas from it alongside your own findings."
  fi

  if [[ -n "$PREV_HANDOFF" && -f "$PREV_HANDOFF" ]]; then
    START_CTX="Read ${PREV_HANDOFF}, then your objective is to find and implement ways to maximize **DECODE tokens/sec** (specifically non-greedy prose at \`temperature=1.0\` first, then code decode)."
  else
    START_CTX="Explore the repository (starting with README.md if present), then your objective is to find and implement ways to maximize **DECODE tokens/sec** (specifically non-greedy prose at \`temperature=1.0\` first, then code decode)."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting v2 Decode Round ${idx}/${NUM_ROUNDS} (v${r})"
  echo "  Input handoff : ${PREV_HANDOFF:-<none (round 1)>}"
  [[ -n "$PENDING_CONSULT" ]] && echo "  Codex notes   : ${PENDING_CONSULT}"
  echo "  Report output : ${REPORT}"
  echo "  Next handoff  : ${NEXT_HANDOFF}"
  echo "  Log file      : ${LOG}"
  echo "============================================================"

  if [[ -n "$PROMPT_FILE" && -f "$PROMPT_FILE" ]]; then
    PROMPT="$(cat "$PROMPT_FILE")

Input handoff: ${PREV_HANDOFF:-none}
${CONSULT_NOTE}
${EXTRA_NOTE}
Write your report in ${REPORT}.
After the job is complete end to end, write the recent decode improvements in ${NEXT_HANDOFF}, what worked, what didnt."
  else
    PROMPT=$(cat <<P_EOF
${START_CTX}
${CONSULT_NOTE}
${EXTRA_NOTE}

## Optimization Priority (STRICT — Decode-Only Focus)

1. **PRIMARY TARGET — Non-greedy PROSE decode tok/s at \`temperature=1.0\`** (both default serving \`T=1.0, top_p=0.99\` and pure \`T=1.0, top_p=1.0\`, at **C=1**, realistic concurrency **C=2 / C=4**, and **long-context @8K–32K**).
2. **SECONDARY TARGET — Non-greedy CODE decode tok/s at \`temperature=1.0\`** (C=1, C=2/C=4, long-context).
3. **DO NOT SPEND ROUND BUDGET ON PREFILL:** Prefill is already in a good place. Do NOT implement prefill-only optimizations. Only run a quick prefill regression guard to verify decode changes do not regress prefill.
4. **GREEDY / PARITY IS A SANITY CHECK ONLY:** Never trade away \`T=1.0\` non-greedy prose speed to chase greedy/parity numbers. Use greedy/parity strictly for determinism & correctness verification.

## Where to Look for High-Impact \`T=1.0\` Decode Gains

Explore the repository autonomously across the entire decode stack and do not assume existing design decisions are optimal. High-leverage areas for \`T=1.0\` non-greedy prose decode include (examples, not a checklist):

- **Speculative / draft-model / MTP efficiency under high-entropy \`T=1.0\` prose:**
  - Lower acceptance on \`T=1.0\` prose means wasted draft steps and oversized verify widths (\`w=5..9\`) hurt disproportionately. Investigate adaptive draft depth / dynamic confidence pruning / cost-model calibration specifically for \`T=1.0\` prose acceptance regimes.
  - Draft model forward latency (\`S1..S4\`), draft KV-cache/attention/Q4/Q8 kernels, and overlapping draft work with target/comm/sampling.
  - Non-greedy stochastic verification & rejection sampling path: fused softmax / top-p / \`T=1.0\` sampling kernels, eliminating any full-vocab NCCL/host fallbacks, and minimizing CPU/GPU sync bubbles between draft, verify, and sampler.
- **Per-step target decode latency floor (\`w1..w4\`, \`sh2..sh16\`):**
  - Small-M GEMV / MoE / EXL3 / Q8 / Q4 bandwidth efficiency, expert routing & dispatch overhead, shared+routed expert overlap, and register/occupancy tuning.
  - TP communication latency (RoCE / NVLink all-reduce / reduce-scatter per layer): fusing residual/norm/quant into comm, cutting barriers/syncs, and overlapping comm with compute.
  - CUDA graph coverage, kernel-launch / Zig host scheduling overhead, and long-context decode KV-cache attention bandwidth.
- **Upstream ideas:** Inspect relevant upstream projects (vLLM, FlashInfer, SGLang, ExLlamaV3, Eagle/DSpark/MTP papers & CUDA kernels) when useful and adapt applicable ideas.

## Measurement & Statistical Rigor (Critical for \`T=1.0\`)

Because \`temperature=1.0\` sampling has natural acceptance variance:
- Always benchmark **non-greedy prose at \`T=1.0\`** (default \`T=1.0, top_p=0.99\` AND \`T=1.0, top_p=1.0\`) across **multiple seeds / repeated trials (at least 3–5 runs)** at C=1, C=2, C=4, and long-context, reporting mean/median tok/s AND acceptance rate.
- Also report **acceptance-invariant step latencies** (\`w1..w9\`, \`sh2..sh36\`, \`draft S1..S4\`, sampling/sync overhead) so real latency wins are cleanly separated from RNG acceptance luck.
- Make \`T=1.0\` non-greedy prose decode the **headline table** in ${REPORT} and ${NEXT_HANDOFF}.

Preserve correctness, model quality (exact lossless sampling distribution at \`T=1.0\` — never distort the target distribution to fake acceptance!), stability, supported context length, and practical KV-cache capacity.

Write your report in ${REPORT}.

Then, start working towards that plan unattended. This all needs to happen fast.

After the job is complete end to end, write the recent decode improvements in ${NEXT_HANDOFF}, what worked, what didnt.
P_EOF
)
  fi

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished v2 Decode Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
  if (( rc != 0 )); then
    echo "[$(date '+%F %T')] Round v${r} exited non-zero (${rc}); stopping loop." >&2
    exit "$rc"
  fi

  check_stop

  PENDING_CONSULT=""

  # After every CODEX_EVERY rounds (except after the final round), consult Codex CLI back-and-forth
  if (( CODEX_EVERY > 0 && idx % CODEX_EVERY == 0 && idx < NUM_ROUNDS )); then
    LATEST_HANDOFF="$NEXT_HANDOFF"
    [[ -f "$LATEST_HANDOFF" ]] || LATEST_HANDOFF="$(ls -1v handoff_v*.md 2>/dev/null | tail -n 1 || true)"
    CONSULT_OUT="docs/codex_consult_v${r}.md"
    CONSULT_LOG="logs/codex_consult_v${r}.log"

    echo "============================================================"
    echo "[$(date '+%F %T')] Running Codex CLI consultation after round ${idx} (v${r})"
    echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns)"
    echo "  Input handoff : ${LATEST_HANDOFF:-<none>}"
    echo "  Output notes  : ${CONSULT_OUT}"
    echo "============================================================"

    CONSULT_PROMPT=$(cat <<C_EOF
You are doing a deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) after completing v2 decode optimization round v${r}.

Read ${LATEST_HANDOFF:-README.md} and ${REPORT} first so you know every optimization already tried, current decode bottlenecks, and what failed.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL}\` (run \`codex exec --help\` first if needed to verify exact flags; use \`codex exec resume --last\` or pass prior context for follow-up turns):
- **Turn 1:** Send Codex a concise technical summary of the architecture, current **decode** benchmark numbers (especially \`T=1.0\` non-greedy prose & code, step latencies \`w1..w9\` / \`sh2..sh36\` / \`draft S1..S4\`), decode bottlenecks, and failed attempts from ${LATEST_HANDOFF:-README.md}. Ask for 5-8 concrete, non-obvious **decode-only** optimization ideas (CUDA / Zig / small-M MoE & GEMV / speculative & draft scheduling / lossless \`T=1.0\` rejection sampling / TP comm latency / CUDA graphs / long-context decode attention) — strictly prioritizing **non-greedy prose decode at \`temperature=1.0\`** first and code decode second. Explicitly tell Codex **NOT** to propose prefill optimizations.
- **Turns 2..${CODEX_TURNS}:** Inspect the actual files in this repo to fact-check Codex's suggestions (register/SMEM limits, data layouts, TP constraints, exact lossless \`T=1.0\` sampling math, hardware limits), push back on anything infeasible or already done, share specific code snippets or constraints back with Codex, and iterate until you converge on the sharpest, highest-ROI decode implementation ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked decode recommendations (with exact file paths, technical rationale, risks, and expected \`T=1.0\` prose/code decode impact) into ${CONSULT_OUT}.
C_EOF
)

    set +e
    agy -p "$CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$CONSULT_LOG"
    crc=${PIPESTATUS[0]}
    set -e

    if (( crc == 0 )) && [[ -f "$CONSULT_OUT" ]]; then
      PENDING_CONSULT="$CONSULT_OUT"
      echo "[$(date '+%F %T')] Codex consultation saved to ${CONSULT_OUT}; will feed into round v$((r + 1))."
    else
      echo "[$(date '+%F %T')] WARN: Codex consultation failed (exit ${crc}); continuing to next round without it." >&2
    fi
  fi
done

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} v2 decode rounds (${START_ROUND}..${END_ROUND}) complete."
