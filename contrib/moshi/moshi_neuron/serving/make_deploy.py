#!/usr/bin/env python3
"""Write a Neuron deploy YAML for Moshi from the installed vllm-omni `personaplex.yaml`.

env: MOSHI_B (sessions per stage-0 replica, default 1), MOSHI_DEV0 / MOSHI_DEV1 (cores, default 0 / 1),
     MOSHI_REP0 (stage-0 replicas; MOSHI_DEV0 must list one core each), MOSHI_WARMUP_FRAMES (default 0)."""
import os
import sys

import yaml
import vllm_omni

src = os.path.join(os.path.dirname(vllm_omni.__file__), "deploy", "personaplex.yaml")
d = yaml.safe_load(open(src))
B = int(os.environ.get("MOSHI_B", "1"))
r0 = int(os.environ.get("MOSHI_REP0", "1"))
d["model_runner"] = "v1"
d.pop("platforms", None)
_v = tuple(int(x) for x in getattr(vllm_omni, "__version__", "0.29").split(".")[:2] if x.isdigit())
OMNI032 = _v >= (0, 30)
if OMNI032:
    # vllm-omni >= 0.30: our pipeline + duplex plugin (moshi_neuron.serving.backports032, registered by
    # scripts/fs_site/sitecustomize.py with MOSHI_OMNI032=1 in every process)
    d["pipeline"] = "moshi_neuron"
# MOSHI_MAX_SESSIONS: admission limit below the row count (the server rejects session N+1 with
# duplex_session_capacity_exhausted instead of degrading every session); default = all rows
d["duplex_session"] = dict(d.get("duplex_session") or {}, max_sessions=int(os.environ.get("MOSHI_MAX_SESSIONS", str(B * r0))),
                           warmup_frames=int(os.environ.get("MOSHI_WARMUP_FRAMES", "0")))
cx = d["connectors"]["connector_of_shared_memory"]["extra"]
# every 80 ms frame goes to the decoder as soon as it exists (the 0.29 default buffers 5 frames = +320 ms latency)
cx.update(codec_chunk_frames=1, initial_codec_chunk_frames=1, codec_left_context_frames=0)
s0, s1 = d["stages"]
if OMNI032:
    for s in (s0, s1):
        s.pop("hf_overrides", None)          # CUDA-graph switches of the GPU PersonaPlex model
s0.update(worker_cls="moshi_neuron.serving.ar_worker.MoshiStage0Worker", async_scheduling=False, max_num_seqs=B,
          # Each 80 ms frame appends one token to the session's resumable stage-0 request, and vLLM stops a request at
          # max_model_len. The LM itself attends a 3000-frame ring (moshi's context), so the length here only caps the
          # session: 45000 = 1 hour. The Neuron worker owns its KV, so this costs no memory.
          max_model_len=int(os.environ.get("MOSHI_MAX_MODEL_LEN", "45000")),
          devices=os.environ.get("MOSHI_DEV0", "0"), enforce_eager=True)
s1.update(max_model_len=max(int(s1.get("max_model_len", 65536)), 8 * int(os.environ.get("MOSHI_MAX_MODEL_LEN", "45000"))),
          max_num_batched_tokens=max(int(s1.get("max_num_batched_tokens", 65536)),
                                     8 * int(os.environ.get("MOSHI_MAX_MODEL_LEN", "45000"))))
s1.update(worker_cls="moshi_neuron.serving.c2w_worker.MoshiCode2WavWorker", async_scheduling=False,
          max_num_seqs=int(os.environ.get("MOSHI_B1", str(B * r0))), devices=os.environ.get("MOSHI_DEV1", "1"),
          enforce_eager=True)
tp0 = int(os.environ.get("MOSHI_TP0", "1"))
if os.environ.get("MOSHI_S0_DECODE", "0") == "1":
    # stage 0 decodes Mimi on its own TP ranks; stage 1 is a CPU pass-through -> no core of its own
    s1["devices"] = s0["devices"].split(",")[0]
if tp0 > 1:
    # stage 0 tensor parallel over the listed cores (one rank per core): vllm-neuron NeuronWorker for the
    # distributed setup, Moshi runner on top
    s0.update(worker_cls="moshi_neuron.serving.ar_worker.MoshiStage0TPWorker", tensor_parallel_size=tp0)
for s in (s0, s1):
    s.pop("gpu_memory_utilization", None)
napi = int(os.environ.get("MOSHI_API_SERVERS", "1"))
if OMNI032 and napi > 1:
    # --api-server-count K (#8913): every session is pinned to one (stage-0, stage-1) replica group, group g belongs
    # to frontend g % K -> needs K groups, i.e. stage-1 replicas == stage-0 replicas (>= K)
    if r0 < napi:
        raise SystemExit(f"MOSHI_API_SERVERS={napi} needs MOSHI_REP0 >= {napi} (one replica group per frontend)")
    s1["num_replicas"] = r0
    s1["max_num_seqs"] = B
    d["duplex_session"].update(replica_policy="least_sessions", max_sessions_per_replica=B)
if r0 > 1:
    devs = [x for x in s0["devices"].split(",") if x.strip()]
    if len(devs) != r0 * tp0:
        raise SystemExit(f"MOSHI_DEV0 must list {r0 * tp0} cores for {r0} replicas x TP{tp0}")
    s0["num_replicas"] = r0
if os.environ.get("MOSHI_SINGLE_STAGE", "0") == "1":
    # stage 0 only (final audio stage; see backports032.register_pipeline)
    if os.environ.get("MOSHI_S0_DECODE", "0") != "1":
        raise SystemExit("MOSHI_SINGLE_STAGE=1 needs MOSHI_S0_DECODE=1 (stage 0 decodes Mimi)")
    d["stages"] = [s0]
    d["async_chunk"] = False
    d.pop("connectors", None)
    for k in ("output_connectors", "input_connectors"):
        s0.pop(k, None)
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/moshi_neuron.yaml"
yaml.safe_dump(d, open(out, "w"), sort_keys=False)
print(open(out).read())
