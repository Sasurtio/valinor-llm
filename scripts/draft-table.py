#!/usr/bin/env python3
"""Compute optimal speculative draft depths from Avalon-TP server logs or JSON telemetry.

Reads lines emitted by LLAMA_SPEC_TIMING=1 / llama-server draft statistics and tabulates
expected tok/s by draft depth d using measured verify cost T(d), draft cost t_d, and
survival curve P(accept >= k).
"""
import argparse, json, math, re, sys


def load_stats(path):
    draft_n = 0
    draft_acc = 0
    verify_ms = []
    draft_ms = []
    hist = {}
    re_spec = re.compile(r"draft(?:ed)?[=:]\s*(\d+).*?accept(?:ed)?[=:]\s*(\d+)", re.I)
    re_step = re.compile(r"step\s+([\d.]+)\s*ms.*?draft\s+([\d.]+)\s*ms", re.I)
    re_len = re.compile(r"acc_len[=:]\s*(\d+)", re.I)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if path.endswith(".json"):
        obj = json.loads(text)
        entries = obj if isinstance(obj, list) else [obj]
        for e in entries:
            t = e.get("timings", e)
            draft_n += int(t.get("draft_n", e.get("speculative_drafts", 0)) or 0)
            draft_acc += int(t.get("draft_n_accepted", e.get("speculative_accepted", 0)) or 0)
            if "predicted_ms" in t and t.get("predicted_n"):
                verify_ms.append(float(t["predicted_ms"]) / max(1, float(t["predicted_n"])))
        return draft_n, draft_acc, verify_ms, draft_ms, hist
    for line in text.splitlines():
        m = re_spec.search(line)
        if m:
            draft_n += int(m.group(1))
            draft_acc += int(m.group(2))
        m2 = re_step.search(line)
        if m2:
            verify_ms.append(float(m2.group(1)))
            draft_ms.append(float(m2.group(2)))
        m3 = re_len.search(line)
        if m3:
            k = int(m3.group(1))
            hist[k] = hist.get(k, 0) + 1
    return draft_n, draft_acc, verify_ms, draft_ms, hist


def main():
    ap = argparse.ArgumentParser(description="Tabulate optimal speculative draft depth.")
    ap.add_argument("input", nargs="?", help="Server log or JSON file (optional with --alpha)")
    ap.add_argument("--alpha", type=float, default=None, help="Override per-token acceptance probability")
    ap.add_argument("--verify-ms", type=float, default=8.5, help="Baseline target verify step time (ms)")
    ap.add_argument("--verify-slope-ms", type=float, default=0.35, help="Incremental verify time per extra draft token (ms)")
    ap.add_argument("--draft-ms", type=float, default=0.9, help="Draft step cost (ms)")
    ap.add_argument("--max-d", type=int, default=8, help="Max draft depth to evaluate")
    args = ap.parse_args()

    alpha = args.alpha
    t_ver = args.verify_ms
    t_drf = args.draft_ms
    if args.input:
        dn, da, vms, dms, hist = load_stats(args.input)
        if alpha is None and dn > 0:
            alpha = da / dn
        if vms:
            t_ver = sum(vms) / len(vms)
        if dms:
            t_drf = sum(dms) / len(dms)
        print(f"Loaded {args.input}: drafts={dn} accepted={da} alpha={(alpha or 0):.4f} verify={t_ver:.2f}ms draft={t_drf:.2f}ms")
        if hist:
            print(f"Acceptance histogram: {dict(sorted(hist.items()))}")

    if alpha is None:
        alpha = 0.72
    alpha = max(0.0, min(0.9999, alpha))

    print(f"\nModel: alpha={alpha:.4f}, T_verify(d)={t_ver:.2f} + {args.verify_slope_ms:.2f}*d ms, T_draft={t_drf:.2f} ms")
    print(f"{'d':>3s} {'E[tok/rnd]':>11s} {'T_rnd(ms)':>10s} {'tok/s':>9s} {'eff':>7s}")
    print("-" * 46)
    best = (0.0, 0)
    for d in range(0, args.max_d + 1):
        # Geometric expected tokens emitted per round: 1 + sum_{k=1..d} alpha^k
        etok = 1.0 + sum(alpha ** k for k in range(1, d + 1))
        trnd = t_ver + d * args.verify_slope_ms + (t_drf if d > 0 else 0.0)
        tps = 1000.0 * etok / trnd
        eff = etok / (d + 1)
        mark = ""
        if tps > best[0]:
            best = (tps, d)
            mark = "  *"
        print(f"{d:3d} {etok:11.3f} {trnd:10.2f} {tps:9.1f} {eff:7.3f}{mark}")
    print(f"\nOptimal depth: d={best[1]} ({best[0]:.1f} t/s)")


if __name__ == "__main__":
    main()
