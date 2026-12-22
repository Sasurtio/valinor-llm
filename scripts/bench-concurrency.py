#!/usr/bin/env python3
"""
Valinor Concurrency Benchmark & Parity Harness (Phase 5).

Pure Python 3 stdlib (zero pip dependencies). Measures:
  - decode-sweep : S = 1, 2, 4, 8, ... concurrent decode scaling (steady-state overlap + wall agg tok/s)
  - mixed        : active decoders while a long prompt + short prompt arrive (p99 ITL stutter & TTFT)
  - shared-prefix: S simultaneous requests sharing a long system prompt (prefix cache / seq_cp reuse)
  - parity       : greedy (temp=0) solo vs concurrent exact output parity check
"""

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request


BASE_PROMPTS = [
    "Write a thorough technical guide explaining how modern GPU memory hierarchies (registers, LDS/shared memory, L1/L2 caches, HBM, and PCIe BAR1 P2P) affect LLM matrix multiplication and FlashAttention tiling. Include concrete math examples and numbered sections.",
    "Implement a complete, well-commented lock-free ring buffer and work-stealing thread pool in modern C++20. Explain memory ordering choices (acquire, release, acq_rel, relaxed), ABA prevention, cache-line padding, and benchmark design.",
    "Design a distributed Raft consensus log replication engine in Rust from scratch. Detail leader election, log compaction snapshots, membership changes, split-brain prevention, and step-by-step state transitions.",
    "Explain the mathematical foundations of speculative decoding, block-diffusion drafters (DFlash2), and multi-token prediction (MTP). Derive expected accepted length as a function of acceptance rate alpha and verification latency.",
    "Write a detailed history and engineering breakdown of compiler register allocation algorithms: graph coloring (Chaitin-Briggs), linear scan, SSA-based allocation, live-range splitting, and spilling heuristics on SIMD/SIMT GPUs.",
    "Design a high-throughput B+ tree and LSM-tree hybrid storage engine for NVMe SSDs. Compare write amplification, read amplification, space amplification, compaction strategies, and io_uring asynchronous I/O batching.",
    "Explain transformer positional encodings from sinusoidal embeddings to RoPE, YaRN, ALiBi, and NoPE hybrid SWA architectures. Analyze length extrapolation behavior and KV-cache compression tradeoffs.",
    "Write a comprehensive guide to Linux kernel virtual memory: page tables, transparent huge pages, mlock, compaction, O_DIRECT bypass, memfd sealing, and NUMA-aware pinning for multi-GPU PCIe DMA.",
    "Explain numerical linear algebra for quantized deep learning: symmetric vs asymmetric quantization, group scales, FP4/E2M1 formats, Walsh-Hadamard outlier rotation, and mixed-precision accumulation error bounds.",
    "Design an autonomous robotics motion planner combining A*, RRT*, and model predictive control (MPC) with kinematic constraints. Provide pseudocode and analyze real-time latency budgets.",
    "Explain how modern HTTP/3, QUIC, and TLS 1.3 eliminate head-of-line blocking compared to TCP + HTTP/2. Cover 0-RTT handshakes, congestion control (BBRv2/v3), and connection migration.",
    "Write a detailed walkthrough of implementing a JIT compiler for a dynamic language using bytecode interpretation, inline caches, trace recording, SSA IR, and x86-64/ARM64 machine code emission.",
    "Analyze database query optimization: cost-based join ordering, hash joins vs sort-merge joins, vectorized columnar execution, SIMD predicate pushdown, and adaptive query execution.",
    "Explain error-correcting codes in storage and networking: Reed-Solomon, LDPC, polar codes, and Fountain/RaptorQ codes. Include decoding complexity and hardware implementation tradeoffs.",
    "Write an in-depth guide to audio digital signal processing: STFT, mel filterbanks, phase vocoders, IIR/FIR filter design, polyphase resampling, and real-time low-latency ring buffering.",
    "Explain zero-knowledge proof systems (zk-SNARKs, zk-STARKs, Groth16, PLONK): arithmetic circuits, polynomial commitments, Fiat-Shamir heuristics, and GPU-accelerated MSM/NTT kernels.",
]


def make_filler_context(target_tokens: int, seed_id: int) -> str:
    if target_tokens <= 0:
        return ""
    # ~16 tokens per line, unique per seed_id to prevent accidental prefix sharing
    lines = []
    n_lines = max(1, target_tokens // 16)
    for i in range(n_lines):
        lines.append(
            f"[doc-{seed_id:02d}-rec-{i:05d}] telemetry node={seed_id} seq={i} "
            f"alpha={(i * 37 + seed_id * 13) % 997} beta={(i * 53 + seed_id * 7) % 991}."
        )
    return "\n".join(lines) + "\n\nBased on the topic below (ignore the telemetry records above), answer in detail:\n"


def make_shared_prefix(target_tokens: int) -> str:
    if target_tokens <= 0:
        return ""
    lines = ["You are a precise systems engineering assistant. Reference architecture manual:"]
    n_lines = max(1, target_tokens // 18)
    for i in range(n_lines):
        lines.append(
            f"Section {i:04d}: Subsystem S{i % 32} maintains invariant I{i % 64} with buffer stride "
            f"{64 * ((i % 16) + 1)} bytes and queue depth {(i % 8) + 1} for deterministic scheduling."
        )
    return "\n".join(lines)


def stream_chat(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    api_key: str = "",
    system_prompt: str = "",
    cache_prompt: bool = False,
    timeout: float = 300.0,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    body = {
        "model": "valinor",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": cache_prompt,
    }
    if temperature == 0.0:
        body["top_k"] = 1
        body["top_p"] = 1.0
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    chunk_times = []
    text_parts = []
    reasoning_parts = []
    prompt_tokens = 0
    completion_tokens = 0
    timings = {}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                if "timings" in obj and isinstance(obj["timings"], dict):
                    timings = obj["timings"]
                if "usage" in obj and obj["usage"]:
                    u = obj["usage"]
                    prompt_tokens = u.get("prompt_tokens", prompt_tokens)
                    completion_tokens = u.get("completion_tokens", completion_tokens)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if c or r:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunk_times.append(now)
                        if c:
                            text_parts.append(c)
                        if r:
                            reasoning_parts.append(r)
    except Exception as e:
        return {"ok": False, "error": str(e), "t_start": t_start, "t_end": time.perf_counter()}

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_end

    # Use server timings if available for accurate token counts
    if timings:
        if timings.get("predicted_n", 0) > 0:
            completion_tokens = timings["predicted_n"]
        if timings.get("prompt_n", 0) > 0:
            prompt_tokens = timings["prompt_n"]

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(1e-6, t_last - t_first)
    # llama-server timings.predicted_per_second uses exact server decode clock
    srv_tg = timings.get("predicted_per_second", 0.0)
    srv_pp = timings.get("prompt_per_second", 0.0)
    wall_tg = (max(0, completion_tokens - 1) / decode_s) if completion_tokens > 1 else 0.0

    gaps_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    return {
        "ok": True,
        "t_start": t_start,
        "t_first": t_first,
        "t_last": t_last,
        "t_end": t_end,
        "ttft_ms": ttft_ms,
        "decode_s": decode_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_tg": wall_tg,
        "srv_tg": srv_tg,
        "srv_pp": srv_pp,
        "chunk_times": chunk_times,
        "gaps_ms": gaps_ms,
        "text": "".join(reasoning_parts) + "\n---\n" + "".join(text_parts),
        "timings": timings,
    }


def fetch_metrics(base_url: str, api_key: str = "") -> dict:
    url = base_url.rstrip("/") + "/metrics"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers)
    out = {}
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            for line in resp.read().decode("utf-8", errors="replace").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return s[idx]


def run_decode_level(args, n_conc: int, run_idx: int) -> dict:
    m_before = fetch_metrics(args.url, args.api_key)
    prompts = []
    for i in range(n_conc):
        base = BASE_PROMPTS[(i + run_idx * 3) % len(BASE_PROMPTS)]
        nonce = f"[run={run_idx} slot={i} ts={time.time_ns()}] "
        filler = make_filler_context(args.ctx_tokens, i + run_idx * 17)
        prompts.append(nonce + filler + base)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_conc) as ex:
        futs = [
            ex.submit(
                stream_chat,
                args.url,
                prompts[i],
                args.max_tokens,
                args.temperature,
                args.seed + i,
                args.api_key,
                "",
                False,
                args.timeout,
            )
            for i in range(n_conc)
        ]
        results = [f.result() for f in futs]
    t1 = time.perf_counter()
    m_after = fetch_metrics(args.url, args.api_key)

    errs = [r["error"] for r in results if not r["ok"]]
    if errs:
        return {"n": n_conc, "ok": False, "errors": errs}

    # Aggregate decode metrics:
    # 1) sum_srv_tg: sum of each slot's server-reported decode tok/s
    # 2) agg_wall_decode: total generated tokens / (max(t_last) - min(t_first))
    # 3) overlap_agg_tg: tokens emitted strictly inside [max(t_first), min(t_last)]
    sum_srv_tg = sum(r["srv_tg"] if r["srv_tg"] > 0 else r["wall_tg"] for r in results)
    total_gen = sum(r["completion_tokens"] for r in results)
    min_first = min(r["t_first"] for r in results)
    max_first = max(r["t_first"] for r in results)
    min_last = min(r["t_last"] for r in results)
    max_last = max(r["t_last"] for r in results)
    agg_decode_span = total_gen / max(1e-6, max_last - min_first)
    agg_wall_total = total_gen / max(1e-6, t1 - t0)

    overlap_s = min_last - max_first
    overlap_tg = 0.0
    if overlap_s > 0.25:
        # Estimate tokens per chunk proportionally per stream inside the overlap window
        ov_toks = 0.0
        for r in results:
            cts = r["chunk_times"]
            if len(cts) >= 2:
                tok_per_chunk = r["completion_tokens"] / len(cts)
                in_win = sum(1 for ct in cts if max_first <= ct <= min_last)
                ov_toks += in_win * tok_per_chunk
        overlap_tg = ov_toks / overlap_s

    all_gaps = [g for r in results for g in r["gaps_ms"]]
    per_slot_tgs = [r["srv_tg"] if r["srv_tg"] > 0 else r["wall_tg"] for r in results]
    ttfts = [r["ttft_ms"] for r in results]

    d_draft_gen = m_after.get("llamacpp:n_tokens_draft_total", m_after.get("valinor:n_draft_tokens", 0)) - m_before.get("llamacpp:n_tokens_draft_total", m_before.get("valinor:n_draft_tokens", 0))
    d_draft_acc = m_after.get("llamacpp:n_tokens_draft_accepted_total", m_after.get("valinor:n_draft_accepted", 0)) - m_before.get("llamacpp:n_tokens_draft_accepted_total", m_before.get("valinor:n_draft_accepted", 0))
    draft_acc = (d_draft_acc / d_draft_gen) if d_draft_gen > 0 else None

    return {
        "n": n_conc,
        "ok": True,
        "total_gen": total_gen,
        "sum_srv_tg": sum_srv_tg,
        "agg_decode_span": agg_decode_span,
        "overlap_tg": overlap_tg,
        "overlap_s": overlap_s,
        "agg_wall_total": agg_wall_total,
        "per_slot_med": statistics.median(per_slot_tgs),
        "per_slot_min": min(per_slot_tgs),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_max_ms": max(ttfts),
        "gap_p50_ms": percentile(all_gaps, 50),
        "gap_p99_ms": percentile(all_gaps, 99),
        "draft_acc": draft_acc,
        "prompt_tokens_avg": statistics.mean(r["prompt_tokens"] for r in results),
    }


def cmd_decode_sweep(args):
    levels = [int(x) for x in args.levels.split(",") if x.strip()]
    # Warmup 1 short request
    if not args.no_warmup:
        w = stream_chat(args.url, "Say hello in one sentence.", 32, 0.0, 1, args.api_key, timeout=args.timeout)
        if not w["ok"]:
            print(f"WARMUP FAILED: {w['error']}", file=sys.stderr)
            return 1

    summary = []
    solo_ref = None
    print(f"\n=== DECODE SWEEP (ctx={args.ctx_tokens}, max_tokens={args.max_tokens}, temp={args.temperature}, rounds={args.rounds}) ===")
    print(f"{'S':>3} | {'Agg(span)':>10} | {'Agg(ovlp)':>10} | {'Sum(srv)':>10} | {'SlotMed':>8} | {'Scale':>6} | {'TTFT50':>8} | {'GapP50':>7} | {'GapP99':>7} | {'PP_avg':>6}")
    print("-" * 102)
    for n in levels:
        runs = []
        for r_idx in range(args.rounds):
            res = run_decode_level(args, n, r_idx)
            if not res["ok"]:
                print(f"{n:>3} | ERROR: {res['errors']}")
                break
            runs.append(res)
        if not runs:
            continue
        med_span = statistics.median(r["agg_decode_span"] for r in runs)
        med_ovlp = statistics.median(r["overlap_tg"] for r in runs)
        med_sum = statistics.median(r["sum_srv_tg"] for r in runs)
        med_slot = statistics.median(r["per_slot_med"] for r in runs)
        med_ttft = statistics.median(r["ttft_p50_ms"] for r in runs)
        med_g50 = statistics.median(r["gap_p50_ms"] for r in runs)
        med_g99 = statistics.median(r["gap_p99_ms"] for r in runs)
        avg_pp = statistics.mean(r["prompt_tokens_avg"] for r in runs)
        if solo_ref is None and n == 1:
            solo_ref = med_ovlp if med_ovlp > 0 else med_span
        ref = solo_ref or med_span
        metric = med_ovlp if (n > 1 and med_ovlp > 0) else med_span
        scale = metric / max(1e-6, ref)
        print(f"{n:>3} | {med_span:>8.1f}/s | {med_ovlp:>8.1f}/s | {med_sum:>8.1f}/s | {med_slot:>6.1f}/s | {scale:>5.2f}x | {med_ttft:>6.0f}ms | {med_g50:>5.1f}ms | {med_g99:>5.1f}ms | {avg_pp:>6.0f}")
        summary.append({
            "S": n,
            "agg_span_tps": round(med_span, 2),
            "agg_overlap_tps": round(med_ovlp, 2),
            "sum_srv_tps": round(med_sum, 2),
            "slot_med_tps": round(med_slot, 2),
            "scale_vs_solo": round(scale, 3),
            "ttft_p50_ms": round(med_ttft, 1),
            "gap_p50_ms": round(med_g50, 1),
            "gap_p99_ms": round(med_g99, 1),
            "prompt_tokens_avg": round(avg_pp, 1),
        })
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"mode": "decode-sweep", "args": vars(args), "results": summary}, f, indent=2)
    return 0


def cmd_mixed(args):
    print(f"\n=== MIXED PREFILL+DECODE (decoders={args.decoders}, long_prefill={args.prefill_tokens}, short_prefill=256) ===")
    if not args.no_warmup:
        stream_chat(args.url, "Hello.", 16, 0.0, 1, args.api_key, timeout=args.timeout)

    long_prompt = f"[long-{time.time_ns()}] " + make_filler_context(args.prefill_tokens, 99) + "Summarize the main engineering takeaway in 4 sentences."
    short_prompt = f"[short-{time.time_ns()}] Write a 3-line haiku about GPUs."

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.decoders + 2) as ex:
        dec_futs = []
        for i in range(args.decoders):
            p = f"[dec-{i}-{time.time_ns()}] " + BASE_PROMPTS[i % len(BASE_PROMPTS)]
            dec_futs.append(ex.submit(stream_chat, args.url, p, args.max_tokens, args.temperature, args.seed + i, args.api_key, "", False, args.timeout))

        time.sleep(1.5)
        long_fut = ex.submit(stream_chat, args.url, long_prompt, 64, args.temperature, args.seed + 100, args.api_key, "", False, args.timeout)
        time.sleep(1.0)
        short_fut = ex.submit(stream_chat, args.url, short_prompt, 64, args.temperature, args.seed + 101, args.api_key, "", False, args.timeout)

        dec_res = [f.result() for f in dec_futs]
        long_res = long_fut.result()
        short_res = short_fut.result()

    all_gaps = [g for r in dec_res if r["ok"] for g in r["gaps_ms"]]
    dec_tgs = [r["srv_tg"] if r["srv_tg"] > 0 else r["wall_tg"] for r in dec_res if r["ok"]]
    out = {
        "mode": "mixed",
        "decoders_ok": sum(1 for r in dec_res if r["ok"]),
        "decoder_tg_med": round(statistics.median(dec_tgs), 2) if dec_tgs else 0.0,
        "decoder_gap_p50_ms": round(percentile(all_gaps, 50), 1),
        "decoder_gap_p95_ms": round(percentile(all_gaps, 95), 1),
        "decoder_gap_p99_ms": round(percentile(all_gaps, 99), 1),
        "decoder_gap_max_ms": round(max(all_gaps), 1) if all_gaps else 0.0,
        "long_ok": long_res["ok"],
        "long_prompt_tokens": long_res.get("prompt_tokens", 0),
        "long_ttft_ms": round(long_res.get("ttft_ms", 0.0), 1),
        "long_pp_tps": round(long_res.get("srv_pp", 0.0), 1),
        "short_ok": short_res["ok"],
        "short_ttft_ms": round(short_res.get("ttft_ms", 0.0), 1),
    }
    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    return 0


def cmd_shared_prefix(args):
    n = args.decoders
    sys_p = f"[sys-{time.time_ns()}] " + make_shared_prefix(args.ctx_tokens if args.ctx_tokens > 0 else 4096)
    print(f"\n=== SHARED PREFIX TEST (S={n}, sys_tokens~{args.ctx_tokens or 4096}) ===")
    # Prime once into cache if requested, then send N concurrent requests
    prime = stream_chat(args.url, "Acknowledge the manual in 10 words.", 32, 0.0, 1, args.api_key, sys_p, True, args.timeout)
    print(f"Prime: ok={prime['ok']} prompt_tok={prime.get('prompt_tokens')} ttft={prime.get('ttft_ms', 0):.0f}ms pp={prime.get('srv_pp', 0):.1f} t/s")

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(
                stream_chat,
                args.url,
                f"Question {i}: explain section {i*5:04d} and its invariant concisely.",
                args.max_tokens,
                0.0,
                args.seed + i,
                args.api_key,
                sys_p,
                True,
                args.timeout,
            )
            for i in range(n)
        ]
        results = [f.result() for f in futs]

    for i, r in enumerate(results):
        print(f"  Slot {i}: ok={r['ok']} prompt_tok={r.get('prompt_tokens')} cache_n={r.get('timings',{}).get('cache_n','?')} ttft={r.get('ttft_ms',0):.0f}ms tg={r.get('srv_tg',0):.1f} t/s")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"mode": "shared-prefix", "prime_ttft_ms": prime.get("ttft_ms"), "slots": [
                {"ok": r["ok"], "ttft_ms": r.get("ttft_ms"), "cache_n": r.get("timings", {}).get("cache_n"), "tg": r.get("srv_tg")}
                for r in results
            ]}, f, indent=2)
    return 0


def cmd_parity(args):
    n = args.decoders
    prompts = [f"[parity-{i}] " + BASE_PROMPTS[i % len(BASE_PROMPTS)] for i in range(n)]
    print(f"\n=== GREEDY PARITY CHECK (S={n}, max_tokens={args.max_tokens}) ===")
    solo = []
    for i in range(n):
        r = stream_chat(args.url, prompts[i], args.max_tokens, 0.0, 42 + i, args.api_key, "", False, args.timeout)
        solo.append(r)
        if not r["ok"]:
            print(f"Solo {i} failed: {r['error']}")
            return 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(stream_chat, args.url, prompts[i], args.max_tokens, 0.0, 42 + i, args.api_key, "", False, args.timeout)
            for i in range(n)
        ]
        conc = [f.result() for f in futs]

    matches = 0
    for i in range(n):
        ok = conc[i]["ok"] and (conc[i]["text"] == solo[i]["text"])
        if ok:
            matches += 1
        else:
            # Find first divergence index
            a, b = solo[i]["text"], conc[i].get("text", "")
            div = 0
            while div < min(len(a), len(b)) and a[div] == b[div]:
                div += 1
            print(f"  Prompt {i}: DIFF at char {div}/{len(a)} | solo={a[div:div+60]!r} vs conc={b[div:div+60]!r}")
    print(f"Parity exact matches: {matches}/{n}")
    return 0 if matches == n else 1


def main():
    p = argparse.ArgumentParser(description="Valinor concurrency benchmark harness")
    p.add_argument("--url", default="http://127.0.0.1:8091")
    p.add_argument("--api-key", default="")
    p.add_argument("--mode", choices=["decode-sweep", "mixed", "shared-prefix", "parity"], default="decode-sweep")
    p.add_argument("--levels", default="1,2,4,8")
    p.add_argument("--decoders", type=int, default=2)
    p.add_argument("--ctx-tokens", type=int, default=0)
    p.add_argument("--prefill-tokens", type=int, default=16384)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--out", default="")
    args = p.parse_args()

    if args.mode == "decode-sweep":
        sys.exit(cmd_decode_sweep(args))
    elif args.mode == "mixed":
        sys.exit(cmd_mixed(args))
    elif args.mode == "shared-prefix":
        sys.exit(cmd_shared_prefix(args))
    elif args.mode == "parity":
        sys.exit(cmd_parity(args))


if __name__ == "__main__":
    main()
