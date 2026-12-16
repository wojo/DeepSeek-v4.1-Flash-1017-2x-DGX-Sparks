#!/usr/bin/env python3
"""Client-side SSE smoothness benchmark for DeepSeek-V4.1-Flash on 2x DGX Sparks.

Measures per-stream P50 / P95 / P99 / max inter-delta gaps (ms) and stall counts (>100, >200, >500 ms)
using unbuffered line-by-line HTTP SSE reading across:
  - steady_c2:      2 concurrent streaming chats
  - steady_c4:      4 concurrent streaming chats
  - interrupted_c2: 2 active streaming chats interrupted by 20K cold prompt + 3x 3.5K cold prompts
  - interrupted_c3: 3 active streaming chats interrupted by 20K cold prompt + 3x 3.5K cold prompts
  - tool_stream:    long tool-call streaming (verifies incremental argument streaming & low latency)

Usage:
  python3 tools/smoothness.py [--url http://127.0.0.1:8888] [--suite all] [--json out.json]
"""
import argparse
import concurrent.futures as cf
import http.client
import json
import os
import random
import socket
import sys
import time
import urllib.parse

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from client import API_URL, WORDS, _api_key  # noqa: E402


def make_prose(target_tokens: int, seed: int, salt: str) -> str:
    rng = random.Random(f"{salt}:{seed}:{target_tokens}")
    # ~1.22 tokens per word in DeepSeek tokenizer on WORDS
    target_words = max(16, int(target_tokens / 1.22))
    out = [f"[run={salt} id={seed}]"]
    while len(out) < target_words:
        n = rng.randint(8, 16)
        s = [rng.choice(WORDS) for _ in range(n)]
        s[-1] += "."
        out.extend(s)
    return " ".join(out)


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = (len(s) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def stream_chat(base_url: str, body: dict, timeout: float = 300.0) -> dict:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = (parsed.path.rstrip("/") + "/v1/chat/completions")
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    key = _api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    t_start = time.perf_counter()
    timestamps: list[float] = []
    tool_timestamps: list[float] = []
    content_deltas = 0
    reasoning_deltas = 0
    tool_deltas = 0
    finish_reason = None
    usage = None
    error = None

    try:
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            error = f"HTTP {resp.status}: {resp.read(300).decode(errors='replace')}"
            return {"error": error, "elapsed_s": time.perf_counter() - t_start}

        # Read raw chunks/lines immediately without waiting for buffer fill
        while True:
            raw = resp.fp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            now = time.perf_counter()
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "error" in ev:
                error = str(ev["error"])
                break
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            has_visible = False
            if delta.get("content"):
                content_deltas += 1
                has_visible = True
            if delta.get("reasoning_content"):
                reasoning_deltas += 1
                has_visible = True
            if delta.get("tool_calls"):
                tool_deltas += 1
                tool_timestamps.append(now)
                has_visible = True
            if has_visible:
                timestamps.append(now)
    except Exception as exc:
        error = str(exc)
    finally:
        conn.close()

    t_end = time.perf_counter()
    gaps_ms = [(timestamps[i] - timestamps[i - 1]) * 1000.0 for i in range(1, len(timestamps))]
    tool_gaps_ms = [(tool_timestamps[i] - tool_timestamps[i - 1]) * 1000.0 for i in range(1, len(tool_timestamps))]
    ttft_ms = (timestamps[0] - t_start) * 1000.0 if timestamps else 0.0
    decode_s = (timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
    comp_toks = (usage or {}).get("completion_tokens") or len(timestamps)
    prompt_toks = (usage or {}).get("prompt_tokens") or 0
    return {
        "error": error,
        "finish_reason": finish_reason,
        "elapsed_s": t_end - t_start,
        "ttft_ms": ttft_ms,
        "decode_s": decode_s,
        "deltas": len(timestamps),
        "content_deltas": content_deltas,
        "reasoning_deltas": reasoning_deltas,
        "tool_deltas": tool_deltas,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "tok_s": (comp_toks / decode_s) if decode_s > 0 else 0.0,
        "gaps_ms": gaps_ms,
        "tool_gaps_ms": tool_gaps_ms,
        "p50_ms": percentile(gaps_ms, 50),
        "p95_ms": percentile(gaps_ms, 95),
        "p99_ms": percentile(gaps_ms, 99),
        "max_ms": max(gaps_ms) if gaps_ms else 0.0,
        "gt100": sum(1 for g in gaps_ms if g > 100.0),
        "gt200": sum(1 for g in gaps_ms if g > 200.0),
        "gt500": sum(1 for g in gaps_ms if g > 500.0),
    }


def summarize(name: str, streams: list[dict], wall_s: float, disruptors: list[dict] | None = None) -> dict:
    all_gaps = [g for s in streams for g in s.get("gaps_ms", [])]
    errs = [s["error"] for s in streams if s.get("error")]
    if disruptors:
        errs += [d["error"] for d in disruptors if d.get("error")]
    tot_toks = sum(s.get("completion_tokens", 0) for s in streams)
    max_decode = max((s.get("decode_s", 0.0) for s in streams), default=0.0)
    res = {
        "name": name,
        "streams": len(streams),
        "errors": len(errs),
        "error_samples": errs[:3],
        "deltas": sum(s.get("deltas", 0) for s in streams),
        "tokens": tot_toks,
        "agg_tok_s": (tot_toks / max_decode) if max_decode > 0 else 0.0,
        "p50_ms": percentile(all_gaps, 50),
        "p95_ms": percentile(all_gaps, 95),
        "p99_ms": percentile(all_gaps, 99),
        "max_ms": max(all_gaps) if all_gaps else 0.0,
        "gt100": sum(1 for g in all_gaps if g > 100.0),
        "gt200": sum(1 for g in all_gaps if g > 200.0),
        "gt500": sum(1 for g in all_gaps if g > 500.0),
        "avg_ttft_ms": sum(s.get("ttft_ms", 0.0) for s in streams) / max(1, len(streams)),
        "wall_s": wall_s,
    }
    if disruptors:
        res["disruptors"] = [
            {
                "prompt_tokens": d.get("prompt_tokens", 0),
                "ttft_ms": round(d.get("ttft_ms", 0.0), 1),
                "error": d.get("error"),
            }
            for d in disruptors
        ]
    return res


def chat_body(model: str, prompt: str, max_tokens: int, seed: int, thinking: bool = False, tools: list | None = None) -> dict:
    b = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "seed": seed,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": [{"role": "user", "content": prompt}],
    }
    if tools:
        b["tools"] = tools
        b["tool_choice"] = "required"
    return b


def run_steady(url: str, model: str, n: int, salt: str) -> dict:
    prompts = [
        f"[salt={salt}:s{i}] Write a detailed, step-by-step technical guide explaining how "
        f"{['TCP congestion control', 'RDMA RoCEv2 flow control', 'CUDA graph capture', 'distributed consensus'][i % 4]} "
        f"works in practice, with concrete numbered sections."
        for i in range(n)
    ]
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(stream_chat, url, chat_body(model, p, 240, 100 + i, thinking=False)) for i, p in enumerate(prompts)]
        out = [f.result() for f in futs]
    return summarize(f"steady_c{n}", out, time.perf_counter() - t0)


def run_interrupted(url: str, model: str, n_decoders: int, salt: str) -> dict:
    dec_prompts = [
        f"[salt={salt}:d{i}] Write a thorough, well-structured essay covering the history, architecture, and "
        f"performance trade-offs of {['modern GPU memory hierarchies', 'NVMe storage queues', 'Linux io_uring', 'speculative decoding'][i % 4]}. "
        f"Use at least 5 detailed paragraphs."
        for i in range(n_decoders)
    ]
    p20k = make_prose(20000, 900 + n_decoders, salt) + "\n\nSummarize the main theme in one short sentence."
    p3k5 = [
        make_prose(3500, 910 + n_decoders * 10 + j, salt) + "\n\nGive a 10-word summary."
        for j in range(3)
    ]

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=n_decoders + 4) as ex:
        dec_futs = [
            ex.submit(stream_chat, url, chat_body(model, p, 420, 200 + i, thinking=False))
            for i, p in enumerate(dec_prompts)
        ]
        # Let decoders establish steady streaming before prefills arrive
        time.sleep(1.0)
        dis_futs = [ex.submit(stream_chat, url, chat_body(model, p20k, 24, 300, thinking=False))]
        for j, p in enumerate(p3k5):
            time.sleep(0.35)
            dis_futs.append(ex.submit(stream_chat, url, chat_body(model, p, 24, 301 + j, thinking=False)))
        dec_out = [f.result() for f in dec_futs]
        dis_out = [f.result() for f in dis_futs]
    return summarize(f"interrupted_c{n_decoders}", dec_out, time.perf_counter() - t0, dis_out)


def run_tool_stream(url: str, model: str, salt: str) -> dict:
    tools = [{
        "type": "function",
        "function": {
            "name": "write_report",
            "description": "Write a structured engineering report with title and detailed markdown body.",
            "parameters": {
                "type": "object",
                "required": ["title", "body"],
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
            },
        },
    }]
    prompt = (
        f"[salt={salt}:tool] Call write_report with a title and a detailed 200-word markdown body "
        f"explaining RDMA RoCEv2 flow control and GPU direct networking."
    )
    t0 = time.perf_counter()
    b = chat_body(model, prompt, 380, 400, thinking=False)
    b["tools"] = tools
    r = stream_chat(url, b)
    res = summarize("tool_stream", [r], time.perf_counter() - t0)
    tg = r.get("tool_gaps_ms", [])
    res["tool_deltas"] = r.get("tool_deltas", 0)
    res["tool_p50_ms"] = percentile(tg, 50)
    res["tool_p99_ms"] = percentile(tg, 99)
    res["tool_max_ms"] = max(tg) if tg else 0.0
    res["finish_reason"] = r.get("finish_reason")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=API_URL)
    ap.add_argument("--model", default=os.environ.get("MODEL", "DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--suite", default="steady_c2,steady_c4,interrupted_c2,interrupted_c3,tool_stream")
    ap.add_argument("--salt", default=f"sm{int(time.time()) % 100000}")
    ap.add_argument("--json", dest="out_json", help="write full JSON summary")
    args = ap.parse_args()

    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    runners = {
        "steady_c2": lambda: run_steady(args.url, args.model, 2, args.salt),
        "steady_c4": lambda: run_steady(args.url, args.model, 4, args.salt),
        "interrupted_c2": lambda: run_interrupted(args.url, args.model, 2, args.salt),
        "interrupted_c3": lambda: run_interrupted(args.url, args.model, 3, args.salt),
        "tool_stream": lambda: run_tool_stream(args.url, args.model, args.salt),
    }

    results = []
    print(f"Smoothness benchmark -> {args.url} (model={args.model}, salt={args.salt})", flush=True)
    print(f"{'Suite':<16} {'Streams':>7} {'Agg tok/s':>9} {'P50 ms':>7} {'P95 ms':>7} {'P99 ms':>7} {'Max ms':>8} {'>100':>5} {'>200':>5} {'>500':>5} {'Err':>4}", flush=True)
    print("-" * 96, flush=True)
    for name in suites:
        if name not in runners:
            sys.exit(f"unknown suite: {name}")
        r = runners[name]()
        results.append(r)
        print(
            f"{r['name']:<16} {r['streams']:>7} {r['agg_tok_s']:>9.1f} "
            f"{r['p50_ms']:>7.1f} {r['p95_ms']:>7.1f} {r['p99_ms']:>7.1f} {r['max_ms']:>8.1f} "
            f"{r['gt100']:>5} {r['gt200']:>5} {r['gt500']:>5} {r['errors']:>4}",
            flush=True,
        )
        if name == "tool_stream":
            print(
                f"  tool_stream details: tool_deltas={r['tool_deltas']} finish={r['finish_reason']} "
                f"tool_p50={r['tool_p50_ms']:.1f}ms tool_p99={r['tool_p99_ms']:.1f}ms tool_max={r['tool_max_ms']:.1f}ms",
                flush=True,
            )
        if r.get("disruptors"):
            ds = ", ".join(f"{d['prompt_tokens']}tok/{d['ttft_ms']:.0f}ms" for d in r["disruptors"])
            print(f"  disruptors: {ds}", flush=True)
        if r["errors"]:
            print(f"  ERRORS: {r['error_samples']}", flush=True)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"url": args.url, "model": args.model, "salt": args.salt, "results": results}, f, indent=2)
    return 1 if any(r["errors"] for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
