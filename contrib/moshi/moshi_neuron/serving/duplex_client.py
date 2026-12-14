"""Duplex client for Moshi on vLLM-Omni: streams wav files to `/v1/realtime?duplex=1` in real time (80 ms chunks)
over N concurrent sessions, records the returned audio + text, and reports latency / real-time statistics.

  python -m moshi_neuron.serving.duplex_client --url ws://127.0.0.1:8000/v1/realtime?duplex=1 \
      --wav ~/goldens/clip_utt1.npy --sessions 1 --out out_duplex
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import numpy as np


def load_wav(p):
    if p.endswith(".npy"):
        return np.load(p).astype(np.float32)
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 24000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=24000)
    return x


def _lag_windows(arrivals, got, lag, w=20.0):
    ts = [t for (t, _), g in zip(arrivals, got) if g >= 1]
    out = []
    for k in range(int(max(ts) // w) + 1 if ts else 0):
        v = [l for t, l in zip(ts, lag) if k * w <= t < (k + 1) * w]
        out.append(round(float(np.median(v)) * 1e3) if v else None)
    return out


async def one_session(i, args, pcm, model):
    from vllm_omni.clients.duplex import AudioFormat, DuplexClient, SessionConfig
    kw = {}
    if getattr(args, "voice", None):
        kw["voice"] = args.voice
    if getattr(args, "instructions", None):
        kw["instructions"] = args.instructions
    cfg = SessionConfig(input_audio=AudioFormat("pcm_f32le", 24000), output_audio=AudioFormat("pcm16", 24000), **kw)
    audio, text, arrivals, sent = [], [], [], []
    trace = open(f"{args.trace}.client.{i}", "w", buffering=1) if args.trace else None
    t_start = None
    async with DuplexClient(args.url, model=model, config=cfg, handshake_timeout_s=600) as cl:
        async def reader():
            async for ev in cl.events():
                if ev.type in ("response.output_audio.delta", "response.audio.delta"):
                    a = ev.audio
                    if a:
                        audio.append(np.frombuffer(a, dtype="<i2").astype(np.float32) / 32768.0)
                        arrivals.append((time.perf_counter() - t_start, len(a) // 2))
                        if trace is not None:
                            trace.write(f"recv {i} {len(arrivals) - 1} {time.time():.6f}\n")
                    t = ev.raw.get("text")
                    if isinstance(t, str) and t:
                        text.append(t)
                elif ev.type in ("response.output_text.delta", "response.text.delta",
                                 "response.output_audio_transcript.delta", "response.audio_transcript.delta"):
                    t = ev.raw.get("delta") or ev.raw.get("text")
                    if isinstance(t, str) and t:
                        text.append(t)
        rt = asyncio.create_task(reader())
        t_start = time.perf_counter()
        # drift-free real-time pacing: frame k is sent at t_start + k * 80 ms
        nfr = len(pcm) // 1920
        for k in range(nfr):
            delay = t_start + k * 0.08 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            sent.append(time.perf_counter() - t_start)
            if trace is not None:
                trace.write(f"send {i} {k} {time.time():.6f}\n")
            await cl.append_audio(pcm[k * 1920:(k + 1) * 1920].astype("<f4").tobytes())
        await asyncio.sleep(args.tail_s)
        rt.cancel()
    wav = np.concatenate(audio) if audio else np.zeros(0, np.float32)
    dur_in = len(pcm) / 24000
    # per-frame response latency: output frame j (j-th 1920 samples) arrives after input frame j+1 was sent
    # (Moshi answers frame t at step t+1); latency = arrival - send time of the input frame that produced it
    got = np.cumsum([n for _, n in arrivals]) // 1920 if arrivals else np.zeros(0, int)
    lag = [t - sent[min(int(g), len(sent) - 1)] for (t, _), g in zip(arrivals, got) if g >= 1]
    late = [s - k * 0.08 for k, s in enumerate(sent)]  # client pacing check: how late each send was
    return dict(session=i, text="".join(text), out_s=len(wav) / 24000, in_s=dur_in, chunks=len(arrivals),
                first_audio_s=arrivals[0][0] if arrivals else None,
                lag_p50_ms=float(np.median(lag) * 1e3) if lag else None,
                lag_p99_ms=float(np.quantile(lag, 0.99) * 1e3) if lag else None,
                lag_max_ms=float(np.max(lag) * 1e3) if lag else None,
                send_late_p99_ms=float(np.quantile(late, 0.99) * 1e3) if late else None,
                # lag over the session: p50 per 20 s window of arrival time (where a backlog builds / drains)
                lag_by_20s=_lag_windows(arrivals, got, lag)), wav


async def main_async(args):
    pcm = load_wav(os.path.expanduser(args.wav))
    os.makedirs(args.out, exist_ok=True)
    async def delayed(i):
        # --stagger-s S: session i starts at i*S seconds (production-like arrivals instead of all at once)
        if args.stagger_s > 0:
            await asyncio.sleep(i * args.stagger_s)
        return await one_session(i, args, pcm, args.model)
    res = await asyncio.gather(*[delayed(i) for i in range(args.sessions)])
    import soundfile as sf
    summ = []
    for r, wav in res:
        sf.write(os.path.join(args.out, f"session{r['session']}.wav"), wav, 24000)
        with open(os.path.join(args.out, f"session{r['session']}.txt"), "w") as f:
            f.write(r["text"] + "\n")
        summ.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/v1/realtime?duplex=1")
    ap.add_argument("--model", default="kyutai/moshiko-pytorch-bf16")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--tail-s", type=float, default=2.0)
    ap.add_argument("--out", default="out_duplex")
    ap.add_argument("--trace", default="")
    ap.add_argument("--stagger-s", type=float, default=0.0)
    ap.add_argument("--voice", default="", help="PersonaPlex voice prompt, e.g. NATF2.pt")
    ap.add_argument("--instructions", default="", help="PersonaPlex persona / system prompt text")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
