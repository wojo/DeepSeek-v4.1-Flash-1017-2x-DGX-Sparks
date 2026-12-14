#!/usr/bin/env bash
# opt_loop_v3.sh — Algorithmic & Architectural Breakthroughs ONLY (v3).
#
# Use this after kernel micro-tuning has hit the hardware DRAM/compute roof.
# Bans small kernel micro-tweaks and prefill work; forces each round to take
# ONE bold algorithmic or structural bet targeting >= +3% real T=1.0 prose decode gain.
#
# Focus:
#   #1 PRIMARY   : Non-greedy PROSE decode tok/s at temperature=1.0 (C=1, C=2/C=4, long-context)
#   #2 SECONDARY : Non-greedy CODE decode tok/s at temperature=1.0 (C=1, C=2/C=4, long-context)
#   BANNED       : Prefill optimization, sub-2% kernel/register micro-tweaks, noisy parameter nudges
#   GATE         : Strict >= +3% ceiling & clean revert if a big bet fails
#
# Usage:
#   ./scripts/opt_loop_v3.sh                          # 6 rounds starting from next handoff
#   NUM_ROUNDS=6 EFFORT=high ./scripts/opt_loop_v3.sh
#   CODEX_MODEL="gpt-6.3-astra" CODEX_EVERY=2 CODEX_TURNS=3 ./scripts/opt_loop_v3.sh
#   tmux new -s opt-v3 'NUM_ROUNDS=6 EFFORT=high ./scripts/opt_loop_v3.sh'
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

NUM_ROUNDS="${NUM_ROUNDS:-6}"
END_ROUND=$((START_ROUND + NUM_ROUNDS - 1))
PRINT_TIMEOUT="${PRINT_TIMEOUT:-0s}"
MODEL="${MODEL:-}"
EFFORT="${EFFORT:-}"
REPORT_PREFIX="${REPORT_PREFIX:-docs/neon}"
EXTRA_NOTE="${EXTRA_NOTE:-}"
PROMPT_FILE="${PROMPT_FILE:-}"

CODEX_EVERY="${CODEX_EVERY:-2}"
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
    CONSULT_NOTE="Also read ${PENDING_CONSULT} (ideas from the recent Codex CLI brainstorm) and prioritize the boldest verified architectural/algorithmic bets from it alongside your own."
  fi

  if [[ -n "$PREV_HANDOFF" && -f "$PREV_HANDOFF" ]]; then
    START_CTX="Read ${PREV_HANDOFF}, then your objective is to land a **BREAKTHROUGH algorithmic or architectural improvement** to **non-greedy \`temperature=1.0\` PROSE decode tok/s** (and secondarily \`T=1.0\` CODE decode)."
  else
    START_CTX="Explore the repository (starting with README.md if present), then your objective is to land a **BREAKTHROUGH algorithmic or architectural improvement** to **non-greedy \`temperature=1.0\` PROSE decode tok/s** (and secondarily \`T=1.0\` CODE decode)."
  fi

  echo "============================================================"
  echo "[$(date '+%F %T')] Starting v3 Breakthrough Round ${idx}/${NUM_ROUNDS} (v${r})"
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
After the job is complete end to end, write the results in ${NEXT_HANDOFF}, what worked, what didnt."
  else
    PROMPT=$(cat <<P_EOF
${START_CTX}
${CONSULT_NOTE}
${EXTRA_NOTE}

## Mandate — BREAKTHROUGH Algorithmic & Structural Gains ONLY (NO Micro-Tuning)

Previous rounds have already pushed the per-step DRAM/compute kernels close to the hardware physical roof. Incremental 0.5–1.5% tweaks are **NOT** worth shipping anymore.

### STRICT RULES
1. **PRIMARY TARGET:** Non-greedy **PROSE** decode tok/s at \`temperature=1.0\` (\`T=1.0, top_p=0.99\` and \`T=1.0, top_p=1.0\`) across **C=1**, **C=2 / C=4**, and **long-context @8K–32K**.
2. **SECONDARY TARGET:** Non-greedy **CODE** decode tok/s at \`temperature=1.0\`.
3. **HARD BANS — DO NOT DO THESE:**
   - **NO prefill work** (quick regression guard only).
   - **NO greedy/parity optimization** (determinism & correctness sanity check only).
   - **NO kernel micro-tuning** on GEMV/Q8/Q4/EXL3/attention kernels already at >= 90% of hardware DRAM/compute roof.
   - **NO noisy scalar/threshold parameter nudges** expecting 0.5–1% gains.
4. **ONE BOLD BET PER ROUND (Ceiling >= +3%):**
   Before writing production code, calculate the **theoretical speedup ceiling** from live profiling or token-level acceptance telemetry. **Reject any idea whose ceiling is < +3%** and pivot to a higher-ceiling design.

## High-Ceiling Breakthrough Frontiers to Explore

Think like a systems + algorithms researcher. Do not assume the current speculative decoding algorithm, tree structure, expert placement, or execution pipeline is optimal. High-leverage frontiers include:

1. **Multiplying Committed Tokens per Step (\`E[committed]\`) Under Flat \`T=1.0\` Prose Distributions** *(highest ceiling — scales tok/s linearly past the DRAM bandwidth roof!)*:
   - **Exact lossless multi-sibling tree rejection sampling** (SpecInfer / Sequoia / Eagle-2 style residual sampling \`max(0, p - q)\` across *all* verified siblings at a node instead of naive independent rejection — 100% lossless target distribution, strictly higher \`T=1.0\` acceptance!).
   - **Better \`T=1.0\` tree topology & draft generation:** Temperature-aware / stochastic drafting, deeper/wider multi-branch expansion (e.g. 2nd/3rd-level sibling chains, dynamic probability-mass trees using draft/Markov/MTP probabilities), or **draft + prompt/n-gram/suffix hybrid trees** for long-context and multi-turn prose/code.
   - **Draft-model quality/alignment without extra cost:** Check if any subtle draft-vs-target mismatch (temperature scaling, top-p alignment, KV/RoPE/norm/confidence calibration, or draft-tree pruning) is leaving 5–15% acceptance on the table.
2. **Eliminating Structural Bottlenecks (>= 10% of Step Time):**
   - **EP / TP Straggler & Load-Imbalance Elimination:** Profile per-rank MoE expert load imbalance and comm wait tails (\`red_f\`, \`ev_join\`, all-reduce stalls). Investigate **load-time / offline hot-expert permutation across EP ranks** (zero accuracy change, \`0 B\` extra VRAM — directly shrinks max-rank straggler latency!), hot-expert replication if VRAM permits, or asynchronous/pipelined comm overlap.
   - **Major Pipeline / Graph / Execution Redesign:** Fusing entire multi-op stages, overlapping draft/verify/sampling/comm across layers or micro-batches, or removing major structural stalls revealed by hardware timestamps.
3. **Cross-Pollination from Frontier Papers & Upstream Engines:**
   - Draw concrete algorithmic ideas from Eagle-2/3, Sequoia, SpecInfer, Medusa, DeepSeek-V3 MTP, SGLang, vLLM, and FlashInfer, and adapt them cleanly to this codebase.

## Verification & Clean-Revert Discipline

- **100% Lossless Distribution Guarantee:** Never distort the \`T=1.0\` target sampling distribution to fake acceptance. Prove/test exactness on unit tests + sanity parity.
- **Statistical Rigor:** Benchmark \`T=1.0\` non-greedy prose across **5+ seeds (short) / 3+ seeds (long-ctx)** at C=1, C=2, C=4, and long-context, AND report **committed tokens/round (\`E[committed]\`)** + **acceptance-invariant step latencies**.
- **Clean Revert Rule:** If your bold bet fails to deliver a clear, repeatable win (or regresses another bucket without a strong net win), **REVERT it cleanly** — do NOT ship added complexity for noise. Document the exact quantitative reason it failed in ${NEXT_HANDOFF} so the next round immediately attacks a different frontier.

Write your full analysis, ceiling calculation, and plan in ${REPORT}.

Then execute end to end unattended. Move fast and verify rigorously.

After the round is complete, write the results in ${NEXT_HANDOFF} (headline \`T=1.0\` prose table, \`E[committed]\`, step latencies, what worked, what was cleanly reverted, and the top 2–3 remaining >= +3% breakthrough bets).
P_EOF
)
  fi

  set +e
  agy -p "$PROMPT" "${AGY_FLAGS[@]}" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  set -e

  echo "[$(date '+%F %T')] Finished v3 Breakthrough Round ${idx}/${NUM_ROUNDS} (v${r}, exit code: ${rc})."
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
    echo "[$(date '+%F %T')] Running Codex CLI Breakthrough Consultation after round ${idx} (v${r})"
    echo "  Model         : ${CODEX_MODEL} (${CODEX_TURNS} back-and-forth turns)"
    echo "  Input handoff : ${LATEST_HANDOFF:-<none>}"
    echo "  Output notes  : ${CONSULT_OUT}"
    echo "============================================================"

    CONSULT_PROMPT=$(cat <<C_EOF
You are doing a deep algorithmic & architectural brainstorming session with Codex CLI (model: ${CODEX_MODEL}) after completing v3 breakthrough round v${r}.

Read ${LATEST_HANDOFF:-README.md} and ${REPORT} first so you know every optimization already tried, the per-stage decode latency breakdown, \`E[committed]\` under \`T=1.0\` prose, and what was already rejected.

Then conduct a **${CODEX_TURNS}-turn back-and-forth dialogue** with Codex CLI using \`codex exec -m ${CODEX_MODEL}\` (run \`codex exec --help\` first if needed to verify exact flags; use \`codex exec resume --last\` or pass prior context for follow-up turns):
- **Turn 1:** Send Codex a concise summary of the architecture, current \`T=1.0\` prose decode numbers, \`E[committed]\`, per-stage decode breakdown, and retired ideas from ${LATEST_HANDOFF:-README.md}. Explicitly tell Codex: **DRAM kernels are already at ~95% of physical bandwidth — DO NOT propose prefill work or sub-2% kernel micro-tweaks.** Ask for **4–6 bold algorithmic or structural breakthroughs** with a **>= +4% theoretical ceiling** on \`T=1.0\` non-greedy prose decode (e.g., lossless multi-sibling tree rejection sampling, Eagle-2/Sequoia-style \`T=1.0\` probability-mass trees, temperature-aware drafting, EP load-balanced expert permutation to slash straggler tails, or major pipeline/comm redesigns).
- **Turns 2..${CODEX_TURNS}:** Inspect the actual files in this repo to fact-check Codex's suggestions (exact lossless \`T=1.0\` sampling math, memory/VRAM limits, TP/EP constraints, real telemetry), kill anything with < +3% ceiling or already tried, share exact code/numbers back with Codex, and converge on the top 2–3 highest-ceiling implementable bets.

Do NOT modify any code or restart the server during this consultation step.
Write the final distilled, ranked breakthrough recommendations (with exact file paths, ceiling math, lossless proof sketch, risks, and expected \`T=1.0\` prose decode gain) into ${CONSULT_OUT}.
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

echo "[$(date '+%F %T')] All ${NUM_ROUNDS} v3 breakthrough rounds (${START_ROUND}..${END_ROUND}) complete."
