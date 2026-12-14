"""Moshi / PersonaPlex integration for vllm-omni 0.32 (unified full-duplex framework, DuplexModelPlugin).

0.32 moved the PersonaPlex serving adapter / runtime extension / data plane onto `PersonaPlexDuplexPlugin` and the
shared `CumulativeAudioTextDataPlane`, so the 0.29 monkeypatches in `backports.py` have no targets. Instead we
register our own pipeline (`moshi_neuron`) = the PersonaPlex pipeline with
  * stage 0's async-chunk processor -> `moshi_neuron.serving.processors.moshi_async_chunk` (text row),
  * `duplex_plugin` -> `MoshiDuplexPlugin`: PersonaPlex plugin + kyutai Moshi checkpoints (8-step depformer: no
    voice / persona prefill, as upstream PR #9319) + a data plane that reads stage 1's `meta.llm_output_text_utf8`,
and select it with `pipeline: moshi_neuron` in the deploy YAML (make_deploy). `apply()` registers the pipeline and
installs the remaining host-side fixes; it must run in every process (API server and its spawned API workers, stage
engine cores, workers): `scripts/fs_site/sitecustomize.py` calls it when MOSHI_OMNI032=1.
"""
from __future__ import annotations

import dataclasses
import os
import time

import logging

import torch

logger = logging.getLogger("moshi.backports032")

from .backports import _patch_text_channel, depformer_steps

PIPELINE_NAME = "moshi_neuron"


# ----------------------------------------------------------------------------------------------- data plane / plugin
_TEXT_OLD = os.environ.get("MOSHI_TEXT_OLD", "0") == "1"


def _decode_text(v):
    """uint8 tensor / list / bytes -> str. Called for every output of every session (12.5 Hz each): keep it to one
    buffer copy (no per-element tolist, no env lookups; Task 079 profile)."""
    if isinstance(v, (list, tuple)) and v:
        v = v[-1]
    if isinstance(v, torch.Tensor) and _TEXT_OLD:
        v = v.reshape(-1).to(torch.uint8).tolist()        # A/B baseline (MOSHI_TEXT_OLD=1)
    if isinstance(v, torch.Tensor):
        if v.numel() == 0:
            return ""
        if v.dtype != torch.uint8:
            v = v.to(torch.uint8)
        v = v.reshape(-1).numpy().tobytes()
    if isinstance(v, (list, bytes, bytearray)):
        try:
            return bytes(v).decode("utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            return ""
    return v if isinstance(v, str) else ""


def _make_classes():
    from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
    from vllm_omni.model_executor.common.duplex import data_plane as cdp
    from vllm_omni.model_executor.models.personaplex.duplex.data_plane import PersonaPlexDataPlaneSession
    from vllm_omni.model_executor.models.personaplex.duplex.plugin import PersonaPlexDuplexPlugin

    stock_text_value = cdp.text_value

    class MoshiDataPlane(PersonaPlexDataPlaneSession):
        # vllm-omni #9113 (DELTA final stage) when the installed data plane supports it; MOSHI_C2W_DELTA=0 reverts
        audio_output_is_delta = (hasattr(cdp.CumulativeAudioTextDataPlane, "audio_output_is_delta")
                                 and os.environ.get("MOSHI_C2W_DELTA", "1") == "1")

        """Text from `meta.llm_output_text_utf8` (stage 1's cumulative inner-monologue text, uint8 bytes); with
        MOSHI_TEXT_DELTA=1 stage 1 sends "\\x00" + only the new text and we rebuild the cumulative text here."""

        def _project_output(self, output, *, context):
            if os.environ.get("MOSHI_TEXT_O1", "1") == "1":
                return self._project_output_o1(output, context=context)
            o, _ = cdp.unwrap_request_output(output)
            rid = getattr(o, "request_id", None)
            acc = self.__dict__.setdefault("_moshi_text_acc", {})

            def text_value(multimodal, completion):
                t = stock_text_value(multimodal, completion)
                if not t and isinstance(multimodal, dict):
                    meta = multimodal.get("meta")
                    for v in (multimodal.get("meta.llm_output_text_utf8"),
                              meta.get("llm_output_text_utf8") if isinstance(meta, dict) else None):
                        t = _decode_text(v) if v is not None else ""
                        if t:
                            break
                if t.startswith("\x00"):
                    acc[rid] = acc.get(rid, "") + t[1:]
                    return acc[rid]
                if not t:
                    return acc.get(rid, "")
                return t

            # the module global is what CumulativeAudioTextDataPlane._project_output calls; swap it for this call
            # only (projection runs on the API event loop; no interleaving inside one synchronous call)
            cdp.text_value = text_value
            try:
                return super()._project_output(output, context=context)
            finally:
                cdp.text_value = stock_text_value

        def _project_output_o1(self, output, *, context):
            """MOSHI_TEXT_O1=1 (default): the stage-0 text arrives as "\\x00" + delta. The stock projection wants
            cumulative text: it keeps the whole transcript per request and computes the delta with startswith + slice
            over it, and the old path rebuilt the cumulative string by concatenation, both O(transcript) per 80 ms
            frame (Task 071: the orchestrator's per-frame cost grew over a 10-min session). Here the delta is passed
            through directly; the per-request cursor only remembers the transcript length."""
            o, completion = cdp.unwrap_request_output(output)
            rid = getattr(o, "request_id", None)
            if not isinstance(rid, str) or not rid:
                rid = None
            st = self._requests.setdefault(rid, cdp._RequestCursor()) if rid is not None else cdp._RequestCursor()
            mm = cdp.multimodal_output(o, completion)
            audio = cdp.audio_value(mm)
            if self.audio_output_is_delta:
                audio_delta = cdp._join_audio_chunks(audio)
                if not cdp.audio_sample_count(audio_delta):
                    audio_delta = None
            else:
                audio_delta = cdp.slice_audio_delta(audio, st.audio_samples)
                total = cdp.audio_sample_count(audio)
                if total is not None:
                    st.audio_samples = total
            if os.environ.get("MOSHI_TEXT_PROBE", "0") == "1":
                pr = self.__dict__.setdefault("_probe", [0, 0, 0])
                v0 = mm.get("meta.llm_output_text_utf8")
                pr[0] += 1
                pr[1] += int(v0.numel()) if isinstance(v0, torch.Tensor) else (len(v0) if isinstance(v0, (list, bytes)) else 0)
                pr[2] = max(pr[2], int(v0.numel()) if isinstance(v0, torch.Tensor) else 0)
                if pr[0] % 20000 == 0:
                    logger.warning("[MoshiText] %d outputs: text value mean %.1f / max %d elements (type %s)",
                                   pr[0], pr[1] / pr[0], pr[2], type(v0).__name__)
            t = stock_text_value(mm, completion)
            if not t:
                meta = mm.get("meta")
                for v in (mm.get("meta.llm_output_text_utf8"),
                          meta.get("llm_output_text_utf8") if isinstance(meta, dict) else None):
                    t = _decode_text(v) if v is not None else ""
                    if t:
                        break
            if t.startswith("\x00"):
                delta_text = t[1:]
            else:
                # cumulative text from another producer: fall back to the stock delta computation
                delta_text = cdp.text_delta(t, st.text)
                if t:
                    st.text = t
            rate = cdp.sample_rate_hz(mm, default=self.default_sample_rate_hz)
            encoded = self._encode_audio(audio_delta, rate, context.response_format, context.speed)
            if not encoded and not delta_text:
                return None
            n = cdp.audio_sample_count(audio_delta) or 0
            return {
                "supported": True,
                "stage_role": self.stage_role,
                "is_listen": False,
                "data_plane_request_id": rid,
                "text": delta_text,
                "audio_data": encoded or "",
                "audio_format": context.response_format,
                "sample_rate_hz": rate,
                "audio_duration_ms": round(n * 1000 / max(1, rate)),
                "end_of_turn": False,
                "uses_model_runner_scheduler": self.uses_model_runner_scheduler,
                "runner_kv_backed": self.runner_kv_backed,
                "runtime_impl": self.runtime_impl,
                "owned_runtime": self.owned_runtime,
            }

        def close_stream(self, request_id):
            self.__dict__.get("_moshi_text_acc", {}).pop(request_id, None)
            super().close_stream(request_id)

        def close_session(self, session_id, *, active_request_id=None):
            acc = self.__dict__.get("_moshi_text_acc", {})
            for rid in [r for r in acc if session_id in r]:
                acc.pop(rid, None)
            super().close_session(session_id, active_request_id=active_request_id)

    def _is_moshi(model_config) -> bool:
        p = getattr(model_config, "model", None)
        return isinstance(p, str) and depformer_steps(p) == 8

    def _reject(config):
        v, ins = getattr(config, "voice", None), getattr(config, "instructions", None)
        if isinstance(v, str) and v.strip():
            raise DuplexRuntimeConfigError("Moshi has no voice prompts; leave voice unset", code="voice_unsupported")
        if isinstance(ins, str) and ins.strip():
            raise DuplexRuntimeConfigError("Moshi takes no instructions; leave instructions unset",
                                           code="instructions_unsupported")

    def _check_prompt_fits(rc):
        """Our stage-0 worker prefills the voice + persona prompt in one graph of MOSHI_PP_PMAX frames (default 192).
        Reject a longer prompt at session setup with a clean protocol error (Task 075: a 2000-character persona
        = 479 frames raised inside the worker and took the whole server down)."""
        slots = rc.get("personaplex_prefill_slots") if isinstance(rc, dict) else None
        pmax = int(os.environ.get("MOSHI_PP_PMAX", "192"))
        if os.environ.get("MOSHI_PP_PREFILL", "0") == "1" and isinstance(slots, int) and slots > pmax:
            raise DuplexRuntimeConfigError(
                f"PersonaPlex voice + persona prompt is {slots} frames; this server accepts at most {pmax} "
                f"(shorten the instructions)", code="instructions_too_long")

    class MoshiDuplexPlugin(PersonaPlexDuplexPlugin):
        plugin_id = "moshi_neuron"

        def __init__(self, encode_audio):
            super().__init__(encode_audio)
            self.data_plane = MoshiDataPlane(encode_audio)

        def plan_append(self, **kw):
            """MOSHI_RAW_PCM=1: the parent validates + decodes the base64 append once (orchestrator process) and
            the payload carries the raw float32 bytes (msgpack bin) -- no base64 on the engine-core / worker side.
            The stock plan_append already decodes the frame to validate it; with MOSHI_RAW_PCM the decode result is
            reused (one decode per frame instead of two; Task 079)."""
            if os.environ.get("MOSHI_RAW_PCM", "0") != "1":
                return super().plan_append(**kw)
            from vllm_omni.model_executor.common.duplex import payload as _pl
            from vllm_omni.model_executor.models.personaplex.duplex import plugin as _pp
            seen = {}
            orig = _pp.decode_pcm_f32le_payload

            def _dec(payload, **k2):
                raw = orig(payload, **k2)
                seen["raw"] = raw
                return raw
            _pp.decode_pcm_f32le_payload = _dec
            try:
                plan = super().plan_append(**kw)
            finally:
                _pp.decode_pcm_f32le_payload = orig
            try:
                buf = plan.prompt.get("model_intermediate_buffer") if isinstance(plan.prompt, dict) else None
                d = buf.get("duplex") if isinstance(buf, dict) else None
                pl = d.get("payload") if isinstance(d, dict) else None
                if isinstance(pl, dict) and isinstance(pl.get("audio"), str):
                    raw = seen.get("raw")
                    if raw is None:
                        raw = _pl.decode_pcm_f32le_payload(pl, sample_rate_hz=24000, exact_samples=1920,
                                                           model="PersonaPlex", check_finite=False)
                    d["payload"] = {"format": "pcm_f32le_raw", "sample_rate_hz": 24000, "audio": bytes(raw)}
            except Exception as e:  # noqa: BLE001
                logger.warning("[moshi032] raw pcm append failed (%r); keeping base64", e)
            return plan

        def configure_sampling_params(self, *, runtime_config, defaults):
            # our worker samples on device (temperature / top-k from the deploy defaults); keep max_tokens=1 per frame
            if not defaults:
                return defaults
            from vllm.sampling_params import RequestOutputKind, SamplingParams
            configured = list(defaults)
            if isinstance(defaults[0], SamplingParams):
                s0 = defaults[0].clone()
                s0.max_tokens = 1
                if os.environ.get("MOSHI_SINGLE_STAGE", "0") == "1" and self.data_plane.audio_output_is_delta:
                    s0.output_kind = RequestOutputKind.DELTA   # stage 0 is the final audio stage: per-frame PCM deltas
                configured[0] = s0
            if self.data_plane.audio_output_is_delta and len(configured) > 1 and isinstance(configured[-1], SamplingParams):
                # vllm-omni #9113: the session-long final (Code2Wav) request streams DELTA output, so the output
                # processor does not re-concatenate the whole waveform every frame
                final = configured[-1].clone()
                final.output_kind = RequestOutputKind.DELTA
                configured[-1] = final
            return tuple(configured)

        async def prepare_runtime_config(self, config, *, model_config):
            if _is_moshi(model_config):
                self.validate_client_extra_body(config.extra_body)
                _reject(config)
                return {"personaplex_model_path": model_config.model, "personaplex_voice_prompt": None,
                        "personaplex_persona": None, "personaplex_prefill_slots": 0}
            rc = await super().prepare_runtime_config(config, model_config=model_config)
            _check_prompt_fits(rc)
            return rc

        def runtime_config_for_update(self, config, current):
            if "personaplex_voice_prompt" in current and current["personaplex_voice_prompt"] is None:
                self.validate_client_extra_body(config.extra_body)
                _reject(config)
                return dict(current)
            rc = super().runtime_config_for_update(config, current)
            _check_prompt_fits(rc)
            return rc

    return MoshiDataPlane, MoshiDuplexPlugin


_CLASSES = None


def __getattr__(name):  # lazy: vllm_omni is imported only when the plugin is resolved
    global _CLASSES
    if name in ("MoshiDataPlane", "MoshiDuplexPlugin"):
        if _CLASSES is None:
            _CLASSES = _make_classes()
        return _CLASSES[0] if name == "MoshiDataPlane" else _CLASSES[1]
    raise AttributeError(name)


# --------------------------------------------------------------------------------------------------- pipeline
def register_pipeline() -> bool:
    from vllm_omni.config import pipeline_registry as reg
    if PIPELINE_NAME in reg.OMNI_PIPELINES:
        return False
    from vllm_omni.model_executor.models.personaplex.pipeline import PERSONAPLEX_PIPELINE as p
    if os.environ.get("MOSHI_SINGLE_STAGE", "0") == "1":
        # one stage (vllm-omni #10301 Haru pattern): stage 0 decodes Mimi on its TP ranks (MOSHI_S0_DECODE=1) and is
        # the final audio stage -- no stage-1 engine core, no connector puts, no per-request hand-off
        s0 = dataclasses.replace(p.stages[0], final_output=True, final_output_type="audio", engine_output_type="audio",
                                 async_chunk_process_next_stage_input_func=None, custom_process_next_stage_input_func=None)
        mp = dataclasses.replace(p, model_type=PIPELINE_NAME, stages=(s0,),
                                 duplex_plugin="moshi_neuron.serving.backports032.MoshiDuplexPlugin")
        reg.OMNI_PIPELINES[PIPELINE_NAME] = mp
        return True
    s0 = dataclasses.replace(p.stages[0],
                             async_chunk_process_next_stage_input_func="moshi_neuron.serving.processors.moshi_async_chunk")
    mp = dataclasses.replace(p, model_type=PIPELINE_NAME, stages=(s0,) + tuple(p.stages[1:]),
                             duplex_plugin="moshi_neuron.serving.backports032.MoshiDuplexPlugin")
    reg.OMNI_PIPELINES[PIPELINE_NAME] = mp
    return True


# ------------------------------------------------------------------------------------------ host-side fixes
def _patch_fast_append() -> bool:
    """#9491 analog: enqueue the one-way append command on the caller's loop (no thread-pool hop per 80 ms frame);
    fall back to the stock executor path when the queue is full (backpressure)."""
    import queue

    from vllm_omni.engine.duplex.messages import DuplexSessionCommandMessage
    from vllm_omni.engine.duplex_omni_engine import DuplexOmniEngine
    if getattr(DuplexOmniEngine, "_moshi_fast_append", False):
        return False
    orig = DuplexOmniEngine.submit_command_async

    async def submit_command_async(self, session_id, command):
        if self.is_alive():
            try:
                self.request_queue.sync_q.put_nowait(DuplexSessionCommandMessage(session_id=session_id, command=command))
                return
            except queue.Full:
                pass
        await orig(self, session_id, command)

    DuplexOmniEngine.submit_command_async = submit_command_async
    DuplexOmniEngine._moshi_fast_append = True
    return True


def _patch_mark_coalesce() -> bool:
    """Coalesce the per-frame audio/text marks of a long open response: the stock session appends one mark per
    80 ms frame for the whole (session-long) response and sorts the list on every lookup. Keep one mark per text
    change (the mark that matters for text-at-audio-time lookups); identical text_chars only move audio_end_ms."""
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    if getattr(DuplexEngineSession, "_moshi_coalesce", False):
        return False
    orig = DuplexEngineSession.mark_audio_sent

    def mark_audio_sent(self, *a, **k):
        resp = getattr(self, "_response", None)
        marks = getattr(resp, "assistant_audio_text_marks", None) if resp is not None else None
        n0 = len(marks) if isinstance(marks, list) else None
        out = orig(self, *a, **k)
        if n0 is None:
            return out
        # coalesce every newly appended mark (the model channel attaches the frame's mark twice: once as text_chars
        # with duration_ms and once in audio_text_marks): a run of equal text_chars keeps only its first and its last
        # mark (interpolation between consecutive marks is unchanged), exact duplicates are dropped. Task 071: the
        # old one-mark-only check never fired, so the list grew ~1 mark per frame for the whole session.
        i = max(1, n0)
        while i < len(marks):
            m, p1 = marks[i], marks[i - 1]
            tc, te = getattr(m, "text_chars", None), getattr(m, "audio_end_ms", 0)
            if getattr(p1, "text_chars", None) == tc and getattr(p1, "audio_end_ms", 0) == te:
                del marks[i]                      # exact duplicate
                continue
            if i >= 2 and getattr(marks[i - 2], "text_chars", None) == getattr(p1, "text_chars", None) == tc \
                    and getattr(p1, "audio_end_ms", 0) <= te:
                del marks[i - 1]                  # interior of a flat run
                continue
            i += 1
        return out

    DuplexEngineSession.mark_audio_sent = mark_audio_sent
    DuplexEngineSession._moshi_coalesce = True
    return True


def _install_queue_probe() -> bool:
    """MOSHI_OQ_PROBE=<s> (API process): every <s> s log the queue depths along the output path: orchestrator ->
    session runner mailboxes (sum / max), session output buffers (DuplexOutputBuffer pending events / bytes), and the
    engine output queue. Shows where a growing output backlog sits."""
    import sys
    import threading
    import gc
    try:
        from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
        from vllm_omni.engine.duplex.delivery import DuplexOutputBuffer
    except Exception:  # noqa: BLE001
        return False
    if getattr(DuplexSessionRunner, "_moshi_probe", False):
        return False
    DuplexSessionRunner._moshi_probe = True
    period = float(os.environ.get("MOSHI_OQ_PROBE", "5"))
    runners, bufs = [], []
    oi = DuplexSessionRunner.__init__

    def ri(self, *a, **k):
        oi(self, *a, **k)
        runners.append(self)
    DuplexSessionRunner.__init__ = ri
    ob = DuplexOutputBuffer.__init__

    def bi(self, *a, **k):
        ob(self, *a, **k)
        bufs.append(self)
    DuplexOutputBuffer.__init__ = bi

    def run():
        while True:
            time.sleep(period)
            try:
                mb = [r._mailbox.qsize() for r in runners if not getattr(r, "_worker_stopped", False)]
                pend = [len(getattr(b, "_pending", ())) for b in bufs if not getattr(b, "_closed", False)]
                byts = [getattr(b, "_bytes", 0) for b in bufs if not getattr(b, "_closed", False)]
                sys.stderr.write(f"[MoshiQ] t={time.time():.1f} runners {len(mb)} mailbox sum {sum(mb)} max {max(mb or [0])} | "
                                 f"out-buffers {len(pend)} pending sum {sum(pend)} max {max(pend or [0])} bytes {sum(byts)}\n")
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"[MoshiQ] probe error {e!r}\n")
    threading.Thread(target=run, daemon=True, name="moshi-q").start()
    return True


def apply() -> list[str]:
    applied = []

    def _try(name, fn):
        try:
            if fn():
                applied.append(name)
        except Exception as e:  # noqa: BLE001 -- never break serving because of a backport
            applied.append(f"{name} failed: {e!r}")

    _try("pipeline:moshi_neuron", register_pipeline)
    _try("personaplex.processor:text-row", _patch_text_channel)
    if os.environ.get("MOSHI_FAST_APPEND", "0") == "1":
        # API process only (the duplex engine lives there); importing it from inside a stage process's pipeline
        # registry import is circular
        import sys as _sys
        if "vllm_omni.engine.stage_init_utils" not in _sys.modules or "vllm_omni.engine.duplex_omni_engine" in _sys.modules:
            _try("duplex_omni_engine:fast-append", _patch_fast_append)
    if os.environ.get("MOSHI_MARK_COALESCE", "0") == "1":
        _try("engine_session:mark-coalesce", _patch_mark_coalesce)
    # unchanged targets in 0.32 (see backports.py / phases.py)
    from . import phases
    for env, name, fn in (("MOSHI_CONS_FIX", "mm_outputs:amortized-audio-append", phases.install_consolidate_fix),
                          ("MOSHI_SNAP_FIX", "chunk_transfer_adapter:light-snapshot", phases.install_snapshot_fix)):
        if os.environ.get(env, "0") == "1":
            _try(name, fn)
    if os.environ.get("MOSHI_STAGE_EVENTS_CAP"):
        _try("metrics:stage-events-cap", phases.install_stage_events_cap)
    if os.environ.get("MOSHI_CUM_TOK_FIX", "1") == "1":
        _try("output_processor:cumulative-token-view", phases.install_cumulative_tokens_fix)
    if os.environ.get("MOSHI_SHM_PROBE", "0") == "1":
        from .audio_encoding_fast import install_shm_probe
        _try("shm_connector:os.access-probe", install_shm_probe)
    if os.environ.get("MOSHI_WS_NO_DEFLATE", "0") == "1":
        def _nd():
            import uvicorn.config as _uc
            if getattr(_uc.Config, "_moshi_nd", False):
                return False
            o = _uc.Config.__init__

            def _init(self, *a, **k):
                k["ws_per_message_deflate"] = False
                o(self, *a, **k)
            _uc.Config.__init__ = _init
            _uc.Config._moshi_nd = True
            return True
        _try("uvicorn:ws-no-deflate", _nd)
    if os.environ.get("MOSHI_OQ_PROBE"):
        _try("api:queue-depth-probe", _install_queue_probe)
    if os.environ.get("MOSHI_PHASES"):
        _try("engine_core:phase-timing", phases.install)
    if os.environ.get("MOSHI_FRAMESYNC", "0") == "1":
        from .framesync import install as _fs
        _try("engine_core:frame-sync-gate", _fs)
    return applied
