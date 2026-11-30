# Moshi (kyutai) on AWS Trainium2 with vLLM-Omni

[Moshi](https://github.com/kyutai-labs/moshi) is a full-duplex speech-to-speech model. It listens and speaks at the
same time, in 80 ms frames: a Mimi codec encodes the user's audio, a 7B temporal transformer (Helium) plus a small
depth transformer generate Moshi's text and audio tokens, and Mimi decodes them to 24 kHz speech.

This contrib serves `kyutai/moshiko-pytorch-bf16` (or `kyutai/moshika-pytorch-bf16`) and NVIDIA
`nvidia/personaplex-7b-v1` (same architecture, with voice + persona system prompt) on Trainium2 through
**vLLM-Omni's full-duplex realtime API** (`/v1/realtime?duplex=1`), using the PersonaPlex pipeline that ships in
vllm-omni 0.29 and two Neuron workers from this directory. It runs on the public SDK 2.33 DLAMI without upstream
source changes.

| Piece | Where it runs | What it is |
|---|---|---|
| Stage 0 | 1 NeuronCore | Mimi encoder + one fused per-frame graph (Helium step, 8-step depth transformer, on-device sampling) for B sessions |
| Stage 1 | 1 NeuronCore | Streaming Mimi decoder for B sessions |
| Duplex front end | host | vLLM-Omni realtime WebSocket server (unchanged) |

All streaming state (Mimi convolution buffers and transformer KV caches, the 3000-frame Helium KV) lives in
device memory per session row; only 1920 PCM samples and ~10 tokens cross the host boundary per frame.

## Results (one trn2.3xlarge, SDK 2.33)

**Highest capacity: PersonaPlex, TP4 throughput layout, packed FP8 KV cache** (`nvidia/personaplex-7b-v1`, voice
prompt + persona, 1500-frame attention window as in the PersonaPlex reference; sessions arriving 1 s apart; trn2.3xlarge,
12 vCPUs):

| Session length | Concurrent sessions | Every frame on time | Per-frame latency p50 / p99 |
|---|---|---|---|
| 4 minutes | 36 | yes | 36-47 / 248 ms |
| 4 minutes | **40** | yes | **56-64 / 112 ms** |
| 60 s | 44 | no (695 / 750 frames) | 2.4-3.1 s |

The Neuron side keeps up with more: stage 0 runs at the required frame rate for 44-48 sessions. Above 40 the limit
is the vLLM-Omni API server process on the host (one Python process for the WebSocket frontend and the
orchestrator), not the device.

**With upcoming vLLM-Omni** (unified duplex framework, its pending duplex CPU fixes, and the duplex orchestrator in
its own process) and the same Neuron workers, on a trn2.3xlarge, client on the same instance, API server and
orchestrator process each pinned to their own physical core (Neuron workers on the other four):

| PersonaPlex, 4-minute sessions | sessions | every frame on time | latency p50 / p99 |
|---|---|---|---|
| two-stage pipeline | 64 | yes (3 of 3) | 59-109 / 221-451 ms |
| single stage (the Neuron workers decode the audio and hand it straight to the realtime front end) | 72 | yes (3 of 3) | 53-114 / 106-777 ms |
| + `MOSHI_DEP_NKI_MINB=1 MOSHI_KV_BLOCK=12`, context buckets `768` | **80** | **yes (4 of 4)** | **54-97 / 123-515 ms** |
| same | 84 | 2 of 5 (the edge) | 55-72 / 518-988 ms on the clean runs |
| + `MOSHI_DEP_FUSED=1`, max batch 92 | **92** | **yes (2 of 2)** | **60-102 / 421-1417 ms** |
| same | 88 | yes (2 of 2 on a max-batch-88 server; clean on the 92 server) | 57-73 / 136-339 ms |
| + `MOSHI_DEFER_DEC=1`, max batch 96 | 96 | yes (2 of 2) | 132-144 / 289-429 ms **(audio +80 ms, see below)** |
| + `MOSHI_DEFER_DEC=1`, max batch 100 | **100** | **yes (2 of 2)** | **142-163 / 379-1343 ms (audio +80 ms, see below)** |
| same, BF16 KV cache instead of FP8 | 64 | yes (2 of 2) | 53-90 / 446-487 ms |
| BF16 KV cache + `MOSHI_DEP_FUSED=1` | **68** | yes (2 of 2) | 47-65 / 125-356 ms |

`MOSHI_DEP_NKI_MINB=1` runs the depth transformer with the NKI kernel. `MOSHI_KV_BLOCK=12` makes the KV-cache block
12 slots. At the 1536-slot window the attention kernel then keeps whole 12-position blocks; it no longer splits
32-slot blocks into 4-position pieces, so each KV read is 3x larger. Together they take about 7 ms off the model step at
full load.

> **Trade-off for the 96- and 100-session rows: one extra frame (80 ms) of audio latency.** `MOSHI_DEFER_DEC=1`
> decodes each frame's audio on the device while the host prepares the next step, and sends it with the next step.
> - Per-frame response latency p50 rises from ~60-100 ms to ~130-160 ms.
> - Text timing is unchanged, and speech quality is unchanged (Whisper WER median 0.105 at 96 sessions).
> - If the extra 80 ms matters for your use case, leave it off: **92 sessions** is the maximum without it.
> - Measured on the upcoming vLLM-Omni stack. On the released SDK 2.33 stack (vLLM-Omni 0.29 venv) the flags work but
>   do not raise the count, because the host API process is the limit there (re-measured 2026-11-30):
>   - 40 sessions pass with and without `MOSHI_DEFER_DEC` (p99 501 ms without / 215 ms with);
>   - 48 sessions fail either way.

`MOSHI_DEP_FUSED=1` runs the whole depth transformer of a frame in one NKI launch: all 8 codebook steps, each
step's output head, exact top-k sampling (k = 250, the 8-wide hardware top-k primitives) and the next code's
embedding (`moshi_neuron/kernels/depformer_fused_nki.py`). That removes 8 launches and the host-side glue between
them, ~5 ms per frame. Teacher-forced accuracy is unchanged (text 99.3 %, audio codes 97.8 %).

Quality at 84 sessions:
- Teacher-forced against the fp32 reference: text 99.3 %, audio codes 97.8 %.
- Whisper's transcript of the output speech vs the model's own text: WER 0.110 mean / 0.105 median (0.100 / 0.094 at
  88 sessions with the fused depth transformer).

**moshiko / moshika** (3000-frame window), served, audio streamed at real-time pace, 28.8 s conversation:

| Layout | Concurrent sessions | Every frame on time | First audio | Per-frame latency p50 / p99 |
|---|---|---|---|---|
| 1 server (cores 0+1), B=1 | 1 | yes | 175 ms | 93 / 96 ms |
| 1 server, B=4 | 4 | yes | 220-230 ms | 112-129 / 151-167 ms |
| 1 server, B=5 | 5 | yes | 242 ms | 135-147 / 176-186 ms |
| 2 servers (cores 0+1, 2+3), B=5 each | 10 | yes | 190-260 ms | 130-143 / <= 180 ms |
| **1 server, 3 stage-0 replicas (cores 0,2,3) B=5 + 1 decoder (core 1) -- latency layout** | **15** | yes | <= 480 ms | 83-118 / <= 193 ms |
| same, 1 / 3 sessions | 1 / 3 | yes | | **54 / 60** ; 72-74 / 105 ms |
| **TP4 over all cores, codec on the TP ranks -- throughput layout** | **24** | yes | <= 600 ms | 194-214 / 401-539 ms |
| same, 1 / 16 sessions | 1 / 16 | yes | | **44 / 83** ; 106-134 / 202 ms |

Per-frame latency is the time from sending an 80 ms input frame to receiving the 80 ms of Moshi audio it
produces; it does not grow over the session (also measured over 5-minute sessions). B=6 per server does not fit one core's HBM (7B weights + 6 x 1.6 GB KV).

The Helium attention runs on the fused nkilib decode kernel (`attention_block_tkg`: RMSNorm + QKV + RoPE +
attention + KV write + output projection in one kernel) over a block-paged ring KV cache with an in-kernel
sliding-window mask; the rest is plain PyTorch compiled by the Neuron compiler.

Output quality: greedy decoding reproduces the kyutai reference's text on our test clips; teacher-forced against
the fp32 reference, text predictions match 100% and audio-code predictions 99.5%; Whisper's transcript of the generated
speech matches Moshi's inner-monologue text.

Sessions can run past Moshi's 3000-frame (4 min) attention window: the KV caches are rings, and the server allows
sessions up to 1 hour (`MOSHI_MAX_MODEL_LEN`, frames). Note that Moshi itself tends to repeat or go quiet in very
long one-sided monologues; the kyutai reference does the same.

## Setup

```bash
# trn2.3xlarge, "Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.0"
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_29_0_0_2_0/bin/activate
git clone -b contrib/moshi https://github.com/jimburtoft/vllm-omni-neuron.git
export PYTHONPATH=$PWD/vllm-omni-neuron/contrib/moshi NEURON_SKIP_EFA_AFFINITY=1
```

Add swap before the first compile (`sudo fallocate -l 64G /swapfile && sudo chmod 600 /swapfile &&
sudo mkswap --force /swapfile && sudo swapon /swapfile`).

## Serve

```bash
MOSHI_B=5 python -m moshi_neuron.serving.make_deploy /tmp/moshi.yaml   # 5 sessions; stage 0 on core 0, stage 1 on core 1
MOSHI_NC_COUNT=4 python -m moshi_neuron.serving.serve_launcher serve kyutai/moshiko-pytorch-bf16 \
    --deploy-config /tmp/moshi.yaml --port 8000 --omni --init-timeout 3600 --stage-init-timeout 3600
```

The first start compiles the graphs (about 8 minutes); later starts load them from the compile cache.

### 15 sessions per instance

The Mimi decoder is light, so one decoder core can serve three language-model cores:

```bash
MOSHI_B=5 MOSHI_REP0=3 MOSHI_DEV0=0,2,3 MOSHI_DEV1=1 python -m moshi_neuron.serving.make_deploy /tmp/moshi15.yaml
MOSHI_MLP_XW=1 MOSHI_BUCKETS=1,2,3,4,5 MOSHI_DEC_BUCKETS=1,2,4,8,15 MOSHI_CTX_BUCKETS=512,1024,2048 MOSHI_NC_COUNT=4 python -m moshi_neuron.serving.serve_launcher serve kyutai/moshiko-pytorch-bf16 \
    --deploy-config /tmp/moshi15.yaml --port 8000 --omni --init-timeout 3600 --stage-init-timeout 3600
```

The first start compiles the three stage-0 replicas one after another (about 20 minutes); later starts use the cache.

### Throughput layout: 24 sessions per instance (tensor parallel over all 4 cores)

Helium sharded over the 4 NeuronCores (TP4, in-graph all-reduce); every rank runs the Mimi encoder for all sessions
and the Mimi decoder for its quarter of the sessions; stage 1 is a CPU pass-through:

```bash
MOSHI_B=24 MOSHI_TP0=4 MOSHI_DEV0=0,1,2,3 MOSHI_DEV1=0 MOSHI_S0_DECODE=1 MOSHI_MLP_XW=1 \
    python -m moshi_neuron.serving.make_deploy /tmp/moshi_tp4.yaml
MOSHI_S0_DECODE=1 MOSHI_MLP_XW=1 MOSHI_BUCKETS=1,2,4,8,16,24 MOSHI_CTX_BUCKETS=512,1024,2048 MOSHI_NC_COUNT=4 python -m moshi_neuron.serving.serve_launcher serve \
    kyutai/moshiko-pytorch-bf16 --deploy-config /tmp/moshi_tp4.yaml --port 8000 --omni --init-timeout 3600 --stage-init-timeout 3600
```

Measured: 24 concurrent sessions, every frame, latency p50 216-242 / p99 579 ms (stage-0 step 75 ms); 20 sessions:
p50 149-196 / p99 327 ms. Teacher-forced parity on 20 rows identical to one core. `MOSHI_B` must be a multiple of 4.
(LNC=1 / TP8 was measured too: faster on device, but host overhead of 8 workers on 12 vCPUs makes it serve fewer
sessions -- not recommended.)

**Context buckets** (`MOSHI_CTX_BUCKETS`): the attention kernel reads only as many KV blocks as the longest active
session has filled (young sessions are cheap; at a full 4-minute window it falls back to all 3072 slots).

**Batch buckets** (`MOSHI_BUCKETS`, `MOSHI_DEC_BUCKETS`): every graph is compiled for each listed batch size and a
step runs the smallest one that covers the active sessions, so the step time (and latency) scales with load instead
of always paying for the maximum batch. Each bucket adds a compile on first start (cached afterwards).

### PersonaPlex, 40 sessions per instance (TP4, packed FP8 KV)

`nvidia/personaplex-7b-v1` is gated on Hugging Face (request access first). Serve the local snapshot directory (the
voice prompts are resolved from its `voices.tgz`):

```bash
PP=$(python -c "from huggingface_hub import snapshot_download as s; print(s('nvidia/personaplex-7b-v1'))")
export PYTHONPATH=$PYTHONPATH:$PWD/vllm-omni-neuron/contrib/moshi/scripts/fs_site   # frame-sync gate + GC settings
export MOSHI_CONTEXT=1500 MOSHI_KV_SLOTS=1536 MOSHI_CTX_BUCKETS=512,1024 MOSHI_BUCKETS=24,32,40,48 \
  MOSHI_FP8_KV=1 MOSHI_FP8_PACKED=1 MOSHI_ENC_SHARD=1 MOSHI_DEP_RUN=8 \
  MOSHI_EMB_INPUTS=1 MOSHI_PP_PREFILL=1 \
  MOSHI_FRAMESYNC=1 MOSHI_FS_PERIOD_MS=60 MOSHI_WORKER_THREADS=1 MOSHI_GC_FULL=0 \
  MOSHI_FAST_APPEND=1 MOSHI_CONS_FIX=1 MOSHI_MARKS_FIX=1 MOSHI_WS_NO_DEFLATE=1 \
  MOSHI_STAGE_EVENTS_CAP=64 MOSHI_MARK_COALESCE=1 MOSHI_SNAP_FIX=1 \
  MOSHI_PCM_FAST=1 MOSHI_SHM_PROBE=1 MOSHI_API_TORCH_THREADS=4 \
  MOSHI_S0_DECODE=1 MOSHI_MLP_XW=1 MOSHI_NC_COUNT=4 \
  NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0 MOSHI_RESP_SLEEP_MS=0.5
MOSHI_B=48 MOSHI_TP0=4 MOSHI_DEV0=0,1,2,3 MOSHI_DEV1=0 python -m moshi_neuron.serving.make_deploy /tmp/pp_tp4.yaml
python -m moshi_neuron.serving.serve_launcher serve $PP --deploy-config /tmp/pp_tp4.yaml --port 8000 --omni \
    --init-timeout 10800 --stage-init-timeout 10800
```

What the main switches do:
- `MOSHI_FP8_KV=1 MOSHI_FP8_PACKED=1`: FP8 (e4m3) KV cache in the attention kernel's packed layout, which lets the
  kernel load K with a DMA transpose (attention -41% at 40 sessions vs unpacked FP8, bit-identical output).
  FP8 KV costs ~1.4 points of teacher-forced audio-code top-1 vs bf16 KV; text is unchanged.
- `MOSHI_PP_PREFILL=1`: the voice + persona prompt of a new session runs as one batched prefill (19 ms), so first
  audio arrives in 0.1-0.5 s and other sessions are not stalled.
- `MOSHI_FRAMESYNC=1 MOSHI_FS_PERIOD_MS=60`: stage 0 waits (up to 60 ms) until the sessions' next frames have
  arrived, so each step carries close to all active sessions instead of splitting a tick into partial batches.
- `MOSHI_DEP_RUN=8`: only the agent-stream depth-transformer steps run (PersonaPlex also predicts the user stream).
- `MOSHI_DEP_NKI_MINB=1`: the depth transformer runs as one NKI kernel per step (6 layers) instead of the compiled
  torch chain (~3.5 ms off the step at 72 sessions, accuracy unchanged).
- `MOSHI_DEP_FUSED=1` (with `MOSHI_DEP_NKI_MINB=1`): the whole depth transformer, its heads, top-k sampling and code
  embeddings in one NKI launch per frame. It needs the default multinomial sampler (`MOSHI_SAMPLER=multinomial`).
- `MOSHI_DEFER_DEC=1` (with `MOSHI_S0_DECODE=1`): the Mimi decode of step t is launched on the device and collected at
  the start of step t+1. The device then decodes during the ~12 ms per step it spent idle while the host ran the
  engine-core cycle.
  - **Trade-off: every audio frame reaches the client one step (80 ms) later.** Text timing is unchanged.
  - A session the scheduler skips for a step keeps its decoded frame until its next step.
- `MOSHI_KV_BLOCK=12` (with `MOSHI_CTX_BUCKETS=768`): the KV cache uses 12-slot blocks.
  - The attention kernel splits blocks until there are 128 per row. At the 1536-slot window, 32-slot blocks become
    4-position pieces, while 12-slot blocks stay whole. Each KV read is then 3x larger, and a BF16 KV cache keeps the
    kernel's DMA-transpose load.
  - Context buckets must be multiples of 384 and resize to an even block length, so 768 and 1536 work but 384 and
    1152 do not.
- `MOSHI_GC_FULL=0`: no automatic gen-2 garbage collection (its pauses grow to ~1 s over a 4-minute session).
- `NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0`: the Neuron runtime's per-worker completion threads stop
  busy-polling (~2.2 host cores saved on 12 vCPUs; device step unchanged).
- `MOSHI_RESP_SLEEP_MS=0.5`: the stage-0 engine core sleeps 0.5 ms per empty poll of the TP workers' response queue
  instead of spinning for the whole device step (~0.65 core).

For calls longer than about 2 minutes, keep the system prompt in context with pinning:
`MOSHI_PP_PIN=160 MOSHI_KV_SLOTS=2048 VLLM_NEURON_ATTN_MASK_TORCH=1` and no `MOSHI_CTX_BUCKETS`. This was measured
with unpacked FP8 at 32 sessions x 4 min (p99 352 ms); sessions stay in persona to the end.

The first start compiles every batch x context bucket graph (about 2 hours); later starts use the cache.

## Talk to it

```bash
python -m moshi_neuron.serving.duplex_client --wav my_question.wav --sessions 1 --out out/
```

The client also records Moshi's inner-monologue text (`out/session0.txt`), streamed as `text` deltas on
`response.output_audio.delta` events. The client streams the file in real time over `ws://127.0.0.1:8000/v1/realtime?duplex=1` (24 kHz float32 in,
16-bit PCM out) and writes Moshi's reply to `out/session0.wav`. Any client of the vLLM-Omni realtime duplex API
works (`vllm_omni.clients.duplex.DuplexClient`). Moshi takes no `voice` or `instructions`; for PersonaPlex pass
`--voice NATM1.pt --instructions "<persona text>"` (and `--stagger-s 0.5` to spread session arrivals in a load test).

## Standalone (no server)

```bash
python contrib/moshi/scripts/run_e2e.py --goldens <dir with clip_*.npy> --clips utt1 --B 1 --greedy
```

## Files

- `moshi_neuron/mimi.py`: streaming Mimi encoder/decoder graphs (state in device buffers, per-row reset/active).
- `moshi_neuron/lm.py`: Helium + depth transformer frame graph, on-device Gumbel top-k sampling, host delay ring.
- `moshi_neuron/engine.py`: stage-0 / decoder halves and the standalone engine.
- `moshi_neuron/serving/`: vLLM-Omni workers, deploy generator, launcher, duplex client, 0.29 backport
  (Moshi sessions open without the PersonaPlex voice/persona prefill, as upstream vllm-omni PR #9319 does on main).
- `tests/`: CPU and Neuron parity against the kyutai reference.

## License

Code: Apache-2.0 (this repo). Moshi / Mimi weights: CC-BY 4.0 (kyutai).
