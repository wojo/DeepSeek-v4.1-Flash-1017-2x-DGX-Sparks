#!/usr/bin/env bash
# Run sequential unattended optimization rounds with agy, chaining handoff_v<N-1>.md -> handoff_v<N>.md.
# After every CODEX_EVERY (default: 3) rounds, runs a multi-turn back-and-forth consultation
# between agy and Codex CLI (default model: gpt-6.3-astra) and feeds the resulting ideas into the next round.
#
# Usage:
#   ./scripts/opt_loop.sh                          # 10 rounds starting from next handoff
#   EFFORT=high ./scripts/opt_loop.sh
#   NUM_ROUNDS=6 EFFORT=high ./scripts/opt_loop.sh
#   CODEX_MODEL="gpt-6.3-astra" CODEX_EVERY=3 CODEX_TURNS=3 ./scripts/opt_loop.sh
#   OBJECTIVE="improve decode and prefill tokens/sec in TP4" ./scripts/opt_loop.sh
#   PROMPT_FILE=prompts/opt.txt ./scripts/opt_loop.sh
#   tmux new -s opt-loop 'EFFORT=high ./scripts/opt_loop.sh'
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
OBJECTIVE="${OBJECTIVE:-improve **decode tokens/sec and prefill tokens/sec**}"
EXTRA_NOTE="${EXTRA_NOTE:-}"
PROMPT_FILE="${PROMPT_FILE:-}"
if [[ -n "$PROMPT_FILE" && ! -f "$PROMPT_FILE" ]]; then
  echo "ERROR: PROMPT_FILE '${PROMPT_FILE}' does not exist." >&2
  exit 1
fi

CODEX_EVERY="${CODEX_EVERY:-3}"
CODEX_MODEL="${CODEX_MODEL:-gpt-6.3-astra}"
CODEX_EFFORT="${CODEX_EFFORT:-high}"
CODEX_TURNS="${CODEX_TURNS:-3}"
CODEX_BEFORE_FIRST="${CODEX_BEFORE_FIRST:-$( (( CODEX_EVERY == 1 )) && echo 1 || echo 0 )}"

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

# Optional pre-round-1 consultation so Codex CLI is involved in round 1 too (default when CODEX_EVERY=1)
if (( CODEX_EVERY > 0 && CODEX_BEFORE_FIRST == 1 )); then
  INIT_CONSULT_OUT="docs/codex_consult_v$((START_ROUND - 1)).md"
  INIT_CONSULT_LOG="logs/codex_consult_v$((START_ROUND - 1)).log"
  echo "============================================================"
  echo "[$(date '+%F %T')] Running initial Codex CLI consultation before Round 1 (v${START_ROUND})"
  echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns)"
  echo "  Output notes  : ${INIT_CONSULT_OUT}"
  echo "============================================================"
  INIT_CONSULT_PROMPT=$(cat <<C0_EOF
You are doing an initial deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) before optimization round v${START_ROUND}.

Explore this repository (especially zig/Dockerfile, zig/patches-upstream/, scripts/config.sh, start.sh, and the live server config) so you know the exact architecture (upstream ashhart/TensorFold dsv41-serve on 2x DGX Spark TP2 with EXL3-v2-2.9bpw mul1 weights).

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL} -c model_reasoning_effort="${CODEX_EFFORT}"\` (use \`codex exec resume --last\` or pass prior context for follow-up turns):
- **Turn 1:** Send Codex a concise technical summary of the current setup, engine knobs, and architecture, and ask for 5-8 concrete, highest-ROI CUDA / Zig / Triton / runtime-knob / speculative-decoding / MoE / attention / communication optimization ideas targeting **non-greedy prose decode tok/s at \`temperature=1.0\`** (C=1, C=2, C=3, C=4, both \`top_p=1.0\` and \`top_p=0.95\`, strictly unbiased) and **prefill tok/s**.
- **Turns 2..${CODEX_TURNS}:** Fact-check Codex's suggestions against the actual repo & engine constraints, push back on anything infeasible or already enabled, and converge on the sharpest, highest-ROI ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, technical rationale, risks, and expected impact) into ${INIT_CONSULT_OUT}.
C0_EOF
)
  set +e
  agy -p "$INIT_CONSULT_PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$INIT_CONSULT_LOG"
  crc0=${PIPESTATUS[0]}
  set -e
  if (( crc0 == 0 )) && [[ -f "$INIT_CONSULT_OUT" ]]; then
    PENDING_CONSULT="$INIT_CONSULT_OUT"
    echo "[$(date '+%F %T')] Initial Codex consultation saved to ${INIT_CONSULT_OUT}; will feed into round v${START_ROUND}."
  else
    echo "[$(date '+%F %T')] WARN: Initial Codex consultation failed (exit ${crc0}); continuing to round v${START_ROUND}." >&2
  fi
fi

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
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent Codex CLI brainstorm) and prioritize the strongest verified ideas from it alongside your own findings."
  fi

  if [[ -n "$PREV_HANDOFF" && -f "$PREV_HANDOFF" ]]; then
    START_CTX="Read ${PREV_HANDOFF}, then your objective is to find and implement ways to ${OBJECTIVE}."
  else
    START_CTX="Explore the repository (starting with README.md if present), then your objective is to find and implement ways to ${OBJECTIVE}."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting Round ${idx}/${NUM_ROUNDS} (v${r})"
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
After the job is complete end to end, write the recent improvements in ${NEXT_HANDOFF}, what worked, what didnt."
  else
    PROMPT=$(cat <<P_EOF
${START_CTX}
${CONSULT_NOTE}
${EXTRA_NOTE}

Your goal is to find and implement ways to ${OBJECTIVE} on this repo.

Explore the repository autonomously. Understand the existing implementation, architecture, optimizations, hardware assumptions, and relevant upstream dependencies, then identify the highest-potential opportunities for further performance improvement.

Do not constrain yourself to any predetermined optimization strategy or specific files. Look across the entire inference stack and make whatever code changes appear most promising.

You may investigate and analyze areas such as CUDA kernels, memory movement, quantization, MoE execution, attention, speculative decoding, tensor parallelism, communication, CUDA graphs, scheduling, synchronization, batching, kernel launches, CPU overhead, or algorithmic design—but treat these only as examples, not a checklist.

Also inspect relevant upstream projects such as vLLM, FlashInfer, ExLlamaV3, and related CUDA implementations when useful, and adapt applicable ideas if they can improve this repository.

Prioritize improvements to:

* **non-greedy prose decode tok/s at \`temperature=1.0\`** (PRIMARY target — C=1, C=2, C=3, and C=4, both \`top_p=1.0\` and \`top_p=0.95\`, including strictly unbiased speculative/MTP acceptance and sampling path efficiency at \`T=1.0\`; do NOT optimize for greedy prose at the expense of \`T=1.0\` non-greedy prose, and treat greedy prose/parity only as a determinism & correctness sanity check)
* realistic non-greedy code decode tok/s (\`T=1.0\` / \`T=0.7\`)
* long-context non-greedy decode tok/s (\`T=1.0\` / \`T=0.7\`)
* prefill tok/s
* throughput at useful concurrency levels (C=1..C=4 at \`T=1.0\`)

Always benchmark and report **non-greedy prose at \`temperature=1.0\`** (C=1, C=2, C=3, C=4, both \`top_p=1.0\` and \`top_p=0.95\`, across multiple seeds/runs to control sampling variance) as the headline decode metric in ${REPORT} and ${NEXT_HANDOFF}.

Preserve correctness, model quality, stability, supported context length, and practical KV-cache capacity.

Do not assume existing design decisions are optimal.

Write your report in ${REPORT}

Then, start working towards that plan unattended. This all needs to happen fast.

After the job is complete end to end, write the recent speed/decode improvements in ${NEXT_HANDOFF}, what worked, what didnt.
P_EOF
)
  fi

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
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
You are doing a deep technical brainstorming & critique session with Codex CLI (model: ${CODEX_MODEL}) after completing optimization round v${r}.

Read ${LATEST_HANDOFF:-README.md} and ${REPORT} first so you know every optimization already tried, current bottlenecks, and what failed.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL} -c model_reasoning_effort="${CODEX_EFFORT}"\` (run \`codex exec --help\` first if needed to verify exact flags; use \`codex exec resume --last\` or pass prior context for follow-up turns):
- **Turn 1:** Send Codex a concise technical summary of the architecture, current benchmark numbers, bottlenecks, and failed attempts from ${LATEST_HANDOFF:-README.md}, and ask for 5-8 concrete, non-obvious CUDA / Zig / attention / MoE / MTP / speculative / sampling / scheduling optimization ideas — specifically prioritizing **non-greedy prose decode tok/s at \`temperature=1.0\`** (C=1, C=2, C=3, C=4 concurrency, both \`top_p=1.0\` and \`top_p=0.95\`, strictly unbiased) rather than greedy prose.
- **Turns 2..${CODEX_TURNS}:** Inspect the actual files in this repo to fact-check Codex's suggestions (register/SMEM limits, data layouts, TP constraints, hardware limits), push back on anything infeasible or already done, share specific code snippets or constraints back with Codex, and iterate until you converge on the sharpest, highest-ROI implementation ideas.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked recommendations (with exact file paths, technical rationale, risks, and expected impact) into ${CONSULT_OUT}.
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

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} rounds (${START_ROUND}..${END_ROUND}) complete."
