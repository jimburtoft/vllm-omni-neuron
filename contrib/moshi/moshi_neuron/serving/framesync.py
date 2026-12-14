"""Frame-synchronous batching gate for Moshi stage 0 (MOSHI_FRAMESYNC=1).

vLLM's engine core runs a step as soon as any session's 80 ms frame is waiting, so sessions with different phase
land in different steps (several partial steps per tick; on Neuron each costs about a full step). This gate wraps
EngineCore.step in the stage-0 engine-core process and holds waiting frames until either every recently active
session has a frame ready or MOSHI_FS_PERIOD_MS (default 76) has passed since the previous gated step started,
i.e. about one step per tick that carries every session. Costs up to one tick of alignment latency.

Installed from `scripts/fs_site/sitecustomize.py` (on PYTHONPATH) in every process; it activates only in the engine
core whose worker is the Moshi stage-0 worker.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger("moshi.framesync")


def _patch(core_mod) -> bool:
    EC = core_mod.EngineCore
    if getattr(EC, "_moshi_fs", False):
        return False
    EC._moshi_fs = True
    orig = EC.step
    period = float(os.environ.get("MOSHI_FS_PERIOD_MS", "76")) / 1e3
    win = float(os.environ.get("MOSHI_FS_ACTIVE_S", "0.5"))
    dbg = os.environ.get("MOSHI_FS_DEBUG") == "1"

    def step(self):
        st = self.__dict__.get("_fs")
        if st is None:
            vc = getattr(self, "vllm_config", None)
            wc = str(getattr(getattr(vc, "parallel_config", None), "worker_cls", "") or "")
            st = self._fs = dict(on="ar_worker" in wc, seen={}, last=0.0, n=0, held=0)
            logger.warning("[MoshiFS] frame-sync gate %s (period %.0f ms, worker_cls %s, pid %d)",
                           "ON" if st["on"] else "off", period * 1e3, wc, os.getpid())
        if not st["on"]:
            return orig(self)
        from vllm.v1.request import RequestStatus as RS
        sched = self.scheduler
        ready = {rid for rid, r in sched.requests.items()
                 if r.status in (RS.WAITING, RS.RUNNING) and r.num_computed_tokens < r.num_tokens}
        if not ready:
            return orig(self)
        now = time.perf_counter()
        seen = st["seen"]
        for r in [r for r, t in seen.items() if now - t > win]:
            del seen[r]
        # MOSHI_FS_MIN_FRAC (default 1.0): fire as soon as this fraction of the recently active sessions has a
        # frame ready (stragglers ride the next tick) instead of waiting for all or the full period
        frac = float(os.environ.get("MOSHI_FS_MIN_FRAC", "1.0"))
        have = len(seen.keys() & ready)
        enough = (seen.keys() <= ready) or (frac < 1.0 and seen and have >= frac * len(seen))
        if not enough and now - st["last"] < period:
            st["held"] += 1
            # MOSHI_FS_HOLD_SLEEP_MS: yield the CPU while holding (the engine-core loop would otherwise spin through
            # held polls); never past the period deadline, so the step still fires on time
            hs = float(os.environ.get("MOSHI_FS_HOLD_SLEEP_MS", "0")) / 1e3
            if hs > 0:
                time.sleep(max(0.0, min(hs, st["last"] + period - now)))
            return {}, False
        st["last"] = now
        out = orig(self)
        for r in ready:
            seen[r] = now
        st["n"] += 1
        if dbg and st["n"] % 250 == 0:
            from collections import Counter
            logger.warning("[MoshiFS] %d steps, %d held polls, %d active, %d ready; statuses %s", st["n"], st["held"],
                           len(seen), len(ready), dict(Counter(str(r.status) for r in sched.requests.values())))
        return out

    EC.step = step
    return True


def install() -> bool:
    if os.environ.get("MOSHI_FRAMESYNC", "0") != "1":
        return False
    import vllm.v1.engine.core as core
    return _patch(core)


def _patch_compact(core_mod) -> bool:
    """Stage-0 engine core (our ar_worker only):
    MOSHI_COMPACT_SO=1 -- the duplex placeholder prompt grows by one token per 80 ms frame for the whole session and is
      shipped in full to every TP rank each step (pickle + 4 unpickles grow with session age; ~3-4 ms per step at 4 min,
      tens of ms on long calls). Our worker only reads len(prompt_token_ids) - num_computed_tokens, so send each new
      request a list of that length with num_computed_tokens 0 (new objects; the scheduler's Request is untouched).
    MOSHI_GC_FREEZE=1 -- gc.freeze() after warm-up and raise gen-2 threshold (vllm #65300 / #63306 rationale: gen-2
      passes over thousands of growing per-request lists)."""
    EC = core_mod.EngineCore
    if getattr(EC, "_moshi_compact", False):
        return False
    EC._moshi_compact = True
    o_step = EC.step
    st = dict(on=None, n=0, frozen=False)

    def step(self):
        if st["on"] is None:
            wc = str(getattr(self.vllm_config.parallel_config, "worker_cls", "") or "")
            st["on"] = "ar_worker" in wc
            if st["on"] and os.environ.get("MOSHI_COMPACT_SO", "0") == "1":
                sched = self.scheduler
                SC = type(sched)
                o_s = SC.schedule

                def schedule(self_s, *a, **k):
                    so = o_s(self_s, *a, **k)
                    reqs = getattr(so, "scheduled_new_reqs", None) or []
                    nsched = getattr(so, "num_scheduled_tokens", None) or {}
                    out = []
                    for nr in reqs:
                        pt = getattr(nr, "prompt_token_ids", None)
                        if isinstance(pt, list) and len(pt) > 8 and getattr(nr, "resumable", False):
                            import copy as _c
                            nr = _c.copy(nr)
                            # the worker counts a segment ready when computed + scheduled >= len(prompt); send exactly
                            # this step's scheduled tokens (num_computed_tokens here is the adapter's confirmed count,
                            # which lags, so len - num_computed would still carry the history)
                            n = int(nsched.get(nr.req_id, 1) or 1)
                            nr.prompt_token_ids = [0] * max(1, n)
                            nr.num_computed_tokens = 0
                            # block ids grow with the session too (one per block_size placeholder tokens); our worker
                            # has no paged KV and never reads them
                            bi = getattr(nr, "block_ids", None)
                            if isinstance(bi, tuple) and bi and isinstance(bi[0], list) and len(bi[0]) > 1:
                                nr.block_ids = tuple([] for _ in bi)
                            # prefill_token_ids (v2 runner only) / all_token_ids mirrors of the prompt
                            if isinstance(getattr(nr, "prefill_token_ids", None), list):
                                nr.prefill_token_ids = None
                        out.append(nr)
                    if os.environ.get("MOSHI_PCM_PACK", "0") == "1" and out:
                        # decode each duplex append's base64 pcm_f32le once here and ship one [n, 1920] float tensor
                        # (pickled out-of-band, zero-copy) instead of n base64 strings; the worker reads its row by
                        # index (ar_worker `_pcm_from_payload` with "pcm_row").
                        import base64 as _b64
                        import numpy as _np
                        import torch as _t
                        rows = []
                        new_out = []
                        for nr in out:
                            buf = getattr(nr, "model_intermediate_buffer", None)
                            d = buf.get("duplex") if isinstance(buf, dict) else None
                            pl = d.get("payload") if isinstance(d, dict) else None
                            x = None
                            if isinstance(pl, dict) and pl.get("format") == "pcm_f32le_raw" and isinstance(
                                    pl.get("audio"), (bytes, bytearray, memoryview)):
                                x = _np.frombuffer(pl["audio"], dtype="<f4")
                            elif isinstance(pl, dict) and pl.get("format") == "pcm_f32le" and isinstance(pl.get("audio"), str):
                                x = _np.frombuffer(_b64.b64decode(pl["audio"]), dtype="<f4")
                            if x is not None:
                                if x.size == 1920:
                                    import copy as _c
                                    nr = _c.copy(nr)
                                    nb = dict(buf)
                                    nd = dict(d)
                                    nd["payload"] = {"format": "pcm_row", "row": len(rows)}
                                    nb["duplex"] = nd
                                    nr.model_intermediate_buffer = nb
                                    rows.append(x)
                            new_out.append(nr)
                        out = new_out
                        so.moshi_pcm = _t.from_numpy(_np.stack(rows)) if rows else None
                    so.scheduled_new_reqs = out
                    if os.environ.get("MOSHI_SO_SIZE", "0") == "1":
                        st["k"] = st.get("k", 0) + 1
                        if st["k"] % 500 == 0:
                            import pickle as _p
                            sizes = {}
                            for nm in ("scheduled_new_reqs", "scheduled_cached_reqs", "num_scheduled_tokens",
                                       "finished_req_ids", "pending_input_registrations"):
                                try:
                                    sizes[nm] = len(_p.dumps(getattr(so, nm, None), protocol=5))
                                except Exception:  # noqa: BLE001
                                    sizes[nm] = -1
                            nr0 = out[0] if out else None
                            per = {}
                            if nr0 is not None:
                                for f in ("prompt_token_ids", "block_ids", "sampling_params", "additional_information",
                                          "model_intermediate_buffer", "mm_features"):
                                    try:
                                        per[f] = len(_p.dumps(getattr(nr0, f, None), protocol=5))
                                    except Exception:  # noqa: BLE001
                                        per[f] = -1
                            logger.warning("[MoshiSO] step %d sizes %s; one new req %s", st["k"], sizes, per)
                    return so
                SC.schedule = schedule
                logger.warning("[MoshiSO] compact SchedulerOutput on (%s.schedule; placeholder prompts / block ids "
                               "trimmed to the new segment)", SC.__name__)
        if st["on"] and os.environ.get("MOSHI_GC_FREEZE", "0") == "1" and not st["frozen"]:
            st["n"] += 1
            if st["n"] == 400:
                import gc
                gc.collect()
                gc.freeze()
                g0, g1, g2 = gc.get_threshold()
                gc.set_threshold(g0, g1, max(g2, 1000))
                st["frozen"] = True
                logger.warning("[MoshiSO] gc.freeze() after %d steps; thresholds %s", st["n"], gc.get_threshold())
        return o_step(self)
    EC.step = step
    return True


def install_import_hook():
    """Patch vllm.v1.engine.core as soon as it is imported (any process)."""
    import importlib.abc
    import importlib.util
    import sys

    if (os.environ.get("MOSHI_FRAMESYNC", "0") != "1" and not os.environ.get("MOSHI_PHASES")
            and os.environ.get("MOSHI_COMPACT_SO", "0") != "1" and os.environ.get("MOSHI_GC_FREEZE", "0") != "1"):
        return

    def _all(mod):
        if os.environ.get("MOSHI_FRAMESYNC", "0") == "1":
            _patch(mod)
        if os.environ.get("MOSHI_COMPACT_SO", "0") == "1" or os.environ.get("MOSHI_GC_FREEZE", "0") == "1":
            _patch_compact(mod)
        if os.environ.get("MOSHI_PHASES"):
            from .phases import install as _ph
            _ph()
    if "vllm.v1.engine.core" in sys.modules:
        _all(sys.modules["vllm.v1.engine.core"])
        return

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "vllm.v1.engine.core":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                orig_exec(module)
                try:
                    _all(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[MoshiFS] patch failed: {e}\n")
            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
