"""rel_analyze.py <run dir> [--window-s 600] -- summarize a reliability run.

sessions.jsonl: per time window (by session end): sessions by mode, errors, frame delivery (normal sessions:
recv / sent), lag p50 / p99 percentiles, first-audio; list of distinct errors.
res.txt: per process (comm + pid), RSS / fds / threads at start (after warm-up = first window), mid and end, with growth;
device and host memory.
"""
import collections
import json
import sys

import numpy as np


def main():
    d = sys.argv[1]
    win = float(sys.argv[sys.argv.index("--window-s") + 1]) if "--window-s" in sys.argv else 600.0
    sub = sys.argv[sys.argv.index("--sub") + 1] if "--sub" in sys.argv else "cl"
    recs = [json.loads(l) for l in open(f"{d}/{sub}/sessions.jsonl") if l.strip()]
    if not recs:
        print("no sessions"); return
    t0 = min(r["t0"] for r in recs)
    errs = collections.Counter()
    by = collections.defaultdict(list)
    for r in recs:
        by[int((r["t1"] - t0) // win)].append(r)
        if r.get("err"):
            errs[r["err"][:120]] += 1
        if r.get("server_error"):
            errs["server: " + r["server_error"][:110]] += 1
    print(f"sessions {len(recs)}  modes {dict(collections.Counter(r['mode'] for r in recs))}  errors {sum(errs.values())}")
    print(f"{'window':>8} {'n':>4} {'err':>4} {'deliv%':>7} {'short':>5} {'lag50':>6} {'lag99 p50':>9} {'lag99 max':>9} {'first_s p99':>11}")
    for k in sorted(by):
        rs = by[k]; nr = [r for r in rs if r["mode"] == "normal" and r["sent"] > 0]
        sent = sum(r["sent"] for r in nr); recv = sum(r["recv"] for r in nr)
        short = sum(1 for r in nr if r["recv"] < r["sent"] - 2)
        l50 = [r["lag_p50_ms"] for r in nr if "lag_p50_ms" in r]; l99 = [r["lag_p99_ms"] for r in nr if "lag_p99_ms" in r]
        fa = [r["first_audio_s"] for r in nr if "first_audio_s" in r]
        print(f"{int(k * win):>7}s {len(rs):>4} {sum(1 for r in rs if r.get('err')):>4} "
              f"{100 * recv / max(1, sent):>6.2f}% {short:>5} {np.median(l50) if l50 else 0:>6.0f} "
              f"{np.median(l99) if l99 else 0:>9.0f} {max(l99) if l99 else 0:>9.0f} {np.quantile(fa, .99) if fa else 0:>11.2f}")
    if errs:
        print("errors:")
        for e, n in errs.most_common(12):
            print(f"  {n:>5}  {e}")
    try:
        rows = [l.split() for l in open(f"{d}/res.txt")]
    except FileNotFoundError:
        return
    P = collections.defaultdict(list); D = []
    for p in rows:
        if len(p) >= 7 and p[1] == "P":
            P[(p[3], p[2])].append((int(p[0]), int(p[4]), int(p[5]), int(p[6])))
        elif len(p) >= 5 and p[1] == "D":
            D.append((int(p[0]), int(p[2]), int(p[3]), int(p[4])))
    print(f"\n{'process':<34} {'samples':>7} {'RSS MB start/mid/end':>24} {'growth':>7} {'fds s/e':>9} {'thr s/e':>9}")
    for (comm, pid), v in sorted(P.items(), key=lambda kv: -kv[1][-1][1]):
        if len(v) < 4:
            continue
        a = v[max(1, len(v) // 10)]; m = v[len(v) // 2]; e = v[-1]
        g = 100 * (e[1] - a[1]) / max(1, a[1])
        print(f"{comm[:24] + ' ' + pid:<34} {len(v):>7} {a[1] / 1024:>7.0f}/{m[1] / 1024:>7.0f}/{e[1] / 1024:>7.0f} {g:>6.1f}% "
              f"{a[2]:>4}/{e[2]:<4} {a[3]:>4}/{e[3]:<4}")
    if D:
        a = D[max(1, len(D) // 10)]; e = D[-1]
        print(f"device mem GB start {a[1] / 2**30:.2f} end {e[1] / 2**30:.2f}; host used GB {a[2] / 2**30:.1f} -> {e[2] / 2**30:.1f}; "
              f"swap GB {a[3] / 2**30:.2f} -> {e[3] / 2**30:.2f}")


if __name__ == "__main__":
    main()
