#!/usr/bin/env bash
# Display the latest optimization loop status and benchmark tables from handoff_v*.md.
# Works when placed in either <repo>/scripts/ or <repo>/ root.
#
# Usage:
#   ./scripts/opt_latest_numbers.sh           # status + latest tables + completed rounds
#   ./scripts/opt_latest_numbers.sh --live    # also show last 15 lines of the active tmux session
#   watch -n 15 ./scripts/opt_latest_numbers.sh
#
# Optional env vars:
#   TMUX_SESSION  - tmux session name to inspect (default: auto-detect opt-loop / *-opt)
#   PORT          - server health port (default: parsed from scripts/config.sh or 8888)
#   MAX_TABLES    - max markdown tables to display from latest handoff (default: 2)
set -euo pipefail

SCRIPT_DIR="$(dirname -- "$(readlink -f "$0")")"
if [[ "$(basename -- "$SCRIPT_DIR")" == "scripts" ]]; then
  REPO_ROOT="$(dirname -- "$SCRIPT_DIR")"
else
  REPO_ROOT="$SCRIPT_DIR"
fi
cd -- "$REPO_ROOT"

SHOW_LIVE=0
[[ "${1:-}" == "--live" || "${1:-}" == "-l" ]] && SHOW_LIVE=1

# Resolve PORT from env, scripts/config.sh, or fallback 8888
if [[ -z "${PORT:-}" && -f scripts/config.sh ]]; then
  PORT=$(grep -E '^PORT=' scripts/config.sh 2>/dev/null | head -n 1 | sed -E 's/.*:-([0-9]+).*/\1/; s/^PORT="?([0-9]+)"?.*/\1/' || true)
fi
PORT="${PORT:-8888}"
MAX_TABLES="${MAX_TABLES:-2}"

python3 - "$SHOW_LIVE" "$PORT" "$MAX_TABLES" "${TMUX_SESSION:-}" <<'PY'
import glob, os, re, subprocess, sys, datetime, json, urllib.request

show_live = sys.argv[1] == "1"
port = sys.argv[2]
max_tables = int(sys.argv[3])
tmux_hint = sys.argv[4]
repo_name = os.path.basename(os.getcwd())

def run(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""

def round_num(path):
    m = re.search(r"handoff_v(\d+)\.md$", path)
    return int(m.group(1)) if m else -1

handoffs = sorted(glob.glob("handoff_v*.md"), key=round_num)
patches = sorted(glob.glob("patches/engine/*.patch") or glob.glob("patches/*.patch"))

# Detect tmux session running opt_loop.sh
tmux_sessions = [ln.split(":", 1)[0] for ln in run(["tmux", "ls"]).splitlines() if ":" in ln]
active_session = None
if tmux_hint and tmux_hint in tmux_sessions:
    active_session = tmux_hint
else:
    for cand in tmux_sessions:
        if cand == "opt-loop" or cand.endswith("-opt") or "opt" in cand:
            active_session = cand
            break

in_progress = "not running"
if active_session:
    pane = run(["tmux", "capture-pane", "-pt", active_session, "-S", "-120"])
    starts = re.findall(r"Starting Round (\d+/\d+) \(v(\d+)\)", pane)
    finishes = re.findall(r"Finished Round (\d+/\d+) \(v(\d+), exit code: (\d+)\)", pane)
    if starts:
        sr, sv = starts[-1]
        if finishes and finishes[-1][1] == sv:
            in_progress = f"finished Round {sr} (v{sv}, exit {finishes[-1][2]}) [tmux: {active_session}]"
        else:
            in_progress = f"RUNNING Round {sr} (v{sv}) [tmux: {active_session}]"
    elif "PRE-LOOP GATE" in pane:
        in_progress = f"RUNNING Pre-Loop Gate [tmux: {active_session}]"
    else:
        in_progress = f"active [tmux: {active_session}]"

# Live server health check (optional)
server_status = "down / restarting"
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
        h = json.loads(r.read())
        live = h.get("live", {})
        server_status = (
            f"UP ({h.get('model', '?')}, max_batch={h.get('max_batch_size', '?')}, "
            f"conn={live.get('connections', 0)}, dec={live.get('decode_tokens_per_second', 0):.1f} t/s)"
        )
except Exception:
    pass

latest_h = handoffs[-1] if handoffs else None
latest_mtime = (
    datetime.datetime.fromtimestamp(os.path.getmtime(latest_h)).strftime("%Y-%m-%d %H:%M:%S")
    if latest_h else "none"
)

print("=" * 88)
print(f"  {repo_name.upper()} OPTIMIZATION STATUS   ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})")
print("=" * 88)
print(f"  Loop                 : {in_progress}")
print(f"  Server (:{port:<5s})      : {server_status}")
print(f"  Completed handoffs   : {len(handoffs)} (latest: {latest_h or 'none'} @ {latest_mtime})")
if patches:
    print(f"  Patches              : {len(patches)} (latest: {os.path.basename(patches[-1])})")
print()

if not latest_h:
    print("No handoff_v*.md files found yet.")
    sys.exit(0)

text = open(latest_h, encoding="utf-8", errors="replace").read()
lines = text.splitlines()

def strip_md(s):
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    return s.strip()

tables = []
cur_heading = ""
i = 0
while i < len(lines):
    ln = lines[i].strip()
    if ln.startswith("#"):
        cur_heading = ln.lstrip("#").strip()
    if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            raw = lines[i].strip()
            if not re.match(r"^\|[\s:\-|]+\|$", raw):
                cells = [strip_md(c) for c in raw.strip("|").split("|")]
                rows.append(cells)
            i += 1
        if len(rows) >= 2:
            tables.append((cur_heading, rows))
        continue
    i += 1

def print_table(title, rows):
    print(f"--- {title} ({latest_h}) ---")
    ncols = max(len(r) for r in rows)
    norm = [r + [""] * (ncols - len(r)) for r in rows]
    for r in norm:
        for j in range(ncols):
            if len(r[j]) > 55:
                r[j] = r[j][:52] + "..."
    widths = [max(len(r[j]) for r in norm) for j in range(ncols)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(sep)
    for idx, r in enumerate(norm):
        print("| " + " | ".join(r[j].ljust(widths[j]) for j in range(ncols)) + " |")
        if idx == 0:
            print(sep)
    print(sep)
    print()

shown = 0
for heading, rows in tables:
    print_table(heading or f"Table {shown + 1}", rows)
    shown += 1
    if shown >= max_tables:
        break

if shown == 0:
    print(f"--- {latest_h} (top 35 lines) ---")
    for ln in lines[:35]:
        print(" ", ln)
    print()

print("--- Completed Rounds ---")
for h in handoffs:
    rn = round_num(h)
    ts = datetime.datetime.fromtimestamp(os.path.getmtime(h)).strftime("%H:%M:%S")
    first_line = open(h, encoding="utf-8", errors="replace").readline().strip().lstrip("# ").strip()
    print(f"  v{rn:<2d}  [{ts}]  {h:<16s}  {first_line[:68]}")

if show_live and active_session:
    print(f"\n--- Live tmux {active_session} (last 15 lines) ---")
    pane = run(["tmux", "capture-pane", "-pt", active_session, "-S", "-15"])
    for ln in pane.splitlines():
        if ln.strip():
            print(" ", ln)
PY
