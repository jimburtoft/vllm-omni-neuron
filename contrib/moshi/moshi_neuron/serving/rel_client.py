"""Reliability load generator for the Moshi / PersonaPlex duplex endpoint (`/v1/realtime?duplex=1`).

N concurrent *slots*; each slot runs sessions back to back until --duration-s has passed. Per session:
  - length: fixed (--session-s) or random uniform in [--min-s, --max-s];
  - mode (by probability): normal (stream, then close cleanly), abort (stream, then drop the socket without a session
    close: --p-abort), idle (connect, send nothing for the session length: --p-idle);
  - optional random think time between sessions (--gap-s max, uniform).
Audio input: the wav, looped; each session starts at a random offset (so sessions differ).

Every finished session appends one JSON line to <out>/sessions.jsonl: slot, index, mode, start/end wall time, frames
sent/received, lag p50/p99/max, first-audio, error (if any), plus text (truncated) for spot checks. Sessions whose
index is listed in --save-every-n (every N-th session per slot) also save wav + txt for WER checks.

  python -m moshi_neuron.serving.rel_client --wav ~/q240.wav --slots 84 --duration-s 7200 --session-s 600 \
      --stagger-s 1 --out ~/runs/soak84 --voice NATM1.pt --instructions "..."
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time

import numpy as np

from .duplex_client import load_wav

FRAME = 1920


async def one_session(args, slot, idx, pcm, rng, mode, length_s, out, save=False):
    from vllm_omni.clients.duplex import AudioFormat, DuplexClient, SessionConfig
    kw = {}
    if args.voice:
        kw["voice"] = args.voice
    if args.instructions:
        kw["instructions"] = args.instructions
    cfg = SessionConfig(input_audio=AudioFormat("pcm_f32le", 24000), output_audio=AudioFormat("pcm16", 24000), **kw)
    nfr = max(1, int(length_s / 0.08))
    off = 0 if args.offset0 else rng.randrange(0, max(1, len(pcm) // FRAME)) * FRAME
    rec = dict(slot=slot, idx=idx, mode=mode, length_s=length_s, t0=time.time(), sent=0, recv=0, err=None)
    audio, text, arrivals, sent = [], [], [], []
    t_start = None
    cl = None
    try:
        # aborted sessions must look like a vanished client: no auto-resume on the transport loss
        kw2 = {"reconnect": None} if mode == "abort" else {}
        cl = DuplexClient(args.url, model=args.model, config=cfg, handshake_timeout_s=args.handshake_s, **kw2)
        await cl.__aenter__()
        rec["t_conn"] = time.time() - rec["t0"]

        async def reader():
            async for ev in cl.events():
                if ev.type in ("response.output_audio.delta", "response.audio.delta"):
                    a = ev.audio
                    if a:
                        if save:
                            audio.append(np.frombuffer(a, dtype="<i2").astype(np.float32) / 32768.0)
                        arrivals.append((time.perf_counter() - t_start, len(a) // 2))
                    t = ev.raw.get("text")
                    if isinstance(t, str) and t:
                        text.append(t)
                elif ev.type in ("response.output_text.delta", "response.text.delta",
                                 "response.output_audio_transcript.delta", "response.audio_transcript.delta"):
                    t = ev.raw.get("delta") or ev.raw.get("text")
                    if isinstance(t, str) and t:
                        text.append(t)
                elif ev.type == "error":
                    rec["server_error"] = str(ev.raw)[:300]
        t_start = time.perf_counter()
        rt = asyncio.create_task(reader())
        if mode == "idle":
            await asyncio.sleep(length_s)
        else:
            for k in range(nfr):
                delay = t_start + k * 0.08 - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                sent.append(time.perf_counter() - t_start)
                j = (off + k * FRAME) % (len(pcm) - FRAME)
                await cl.append_audio(pcm[j:j + FRAME].astype("<f4").tobytes())
            rec["sent"] = nfr
            if mode != "abort":
                await asyncio.sleep(args.tail_s)
        if rt.done() and rt.exception() is not None:
            rec["err"] = f"reader: {type(rt.exception()).__name__}: {str(rt.exception())[:200]}"
        rt.cancel()
        if mode == "abort":
            # drop the transport without session.close (client crash / network loss)
            ws = getattr(cl, "_ws", None)
            if ws is not None:
                try:
                    tr = getattr(ws, "transport", None)
                    if tr is not None:
                        tr.abort()
                    else:
                        await ws.close()
                except Exception:  # noqa: BLE001
                    pass
            # the client object still owns a reader / heartbeat task; cancel them without a session close
            for tname in ("_reader_task", "_heartbeat_task"):
                t = getattr(cl, tname, None)
                if t is not None:
                    t.cancel()
            cl = None
    except Exception as e:  # noqa: BLE001
        rec["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        if cl is not None:
            try:
                await asyncio.wait_for(cl.__aexit__(None, None, None), timeout=30)
            except Exception as e:  # noqa: BLE001
                rec.setdefault("close_err", f"{type(e).__name__}: {str(e)[:200]}")
    rec["t1"] = time.time()
    rec["recv"] = len(arrivals)
    got = np.cumsum([n for _, n in arrivals]) // FRAME if arrivals else np.zeros(0, int)
    lag = [t - sent[min(int(g), len(sent) - 1)] for (t, _), g in zip(arrivals, got) if g >= 1 and sent]
    if lag:
        rec.update(lag_p50_ms=round(float(np.median(lag)) * 1e3, 1), lag_p99_ms=round(float(np.quantile(lag, .99)) * 1e3, 1),
                   lag_max_ms=round(float(np.max(lag)) * 1e3, 1))
    if arrivals:
        rec["first_audio_s"] = round(arrivals[0][0], 3)
    rec["text"] = "".join(text)[: args.text_chars]
    if save and audio:
        import soundfile as sf
        base = os.path.join(out, f"s{slot:03d}_{idx:04d}")
        sf.write(base + ".wav", np.concatenate(audio), 24000)
        with open(base + ".txt", "w") as f:
            f.write("".join(text) + "\n")
        rec["saved"] = base
    return rec


async def slot_loop(args, slot, pcm, out, fout, t_end):
    rng = random.Random(args.seed * 100003 + slot)
    await asyncio.sleep(slot * args.stagger_s)
    idx = 0
    while time.time() < t_end and (args.max_sessions <= 0 or idx < args.max_sessions):
        x = rng.random()
        mode = "abort" if x < args.p_abort else ("idle" if x < args.p_abort + args.p_idle else "normal")
        length = args.session_s if args.session_s > 0 else rng.uniform(args.min_s, args.max_s)
        length = min(length, max(1.0, t_end - time.time()))
        save = args.save_every_n > 0 and mode == "normal" and idx % args.save_every_n == 0
        rec = await one_session(args, slot, idx, pcm, rng, mode, length, out, save)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        idx += 1
        if args.gap_s > 0:
            await asyncio.sleep(rng.uniform(0, args.gap_s))


async def main_async(args):
    pcm = load_wav(os.path.expanduser(args.wav))
    os.makedirs(args.out, exist_ok=True)
    t_end = time.time() + args.duration_s + args.slots * args.stagger_s
    with open(os.path.join(args.out, "sessions.jsonl"), "a", buffering=1) as fout:
        await asyncio.gather(*[slot_loop(args, s, pcm, args.out, fout, t_end) for s in range(args.slots)])
    print("REL_CLIENT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime?duplex=1")
    ap.add_argument("--model", default="nvidia/personaplex-7b-v1")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--duration-s", type=float, default=600)
    ap.add_argument("--session-s", type=float, default=0, help="fixed session length; 0 = random in [min-s, max-s]")
    ap.add_argument("--min-s", type=float, default=5)
    ap.add_argument("--max-s", type=float, default=600)
    ap.add_argument("--gap-s", type=float, default=0)
    ap.add_argument("--p-abort", type=float, default=0)
    ap.add_argument("--p-idle", type=float, default=0)
    ap.add_argument("--stagger-s", type=float, default=1.0)
    ap.add_argument("--tail-s", type=float, default=2.0)
    ap.add_argument("--handshake-s", type=float, default=60)
    ap.add_argument("--save-every-n", type=int, default=0)
    ap.add_argument("--text-chars", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset0", action="store_true", help="every session starts at the beginning of the wav")
    ap.add_argument("--max-sessions", type=int, default=0, help="per slot; 0 = until --duration-s")
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="")
    ap.add_argument("--instructions", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
