---
myst:
  html_meta:
    description: "Model card for Omni-Reason-1 on AWS Trainium with the vLLM Omni Neuron plugin: video-to-video with source and reference conditioning, masked self-attention through attention_cte key bounds, TP4 on one Trainium2 chip, OpenAI /v1/videos serving."
    keywords: "Omni-Reason, Omni-Reason-1, LTX-2.3, video-to-video, TV2V, RV2V, diffusion, vLLM Omni, Neuron, Trainium, trn2"
    content_type: "model-card"
    date-modified: "2026-12-04"
---

# Omni-Reason-1 Model Card

## Introduction

[Omni-Reason-1](https://github.com/hokindeng/omni-reason) is a 13B video-to-video diffusion
transformer derived from LTX-2.3. It takes a source video and an instruction, with optional
reference images or videos, and returns a video answer (segmentation, tracking, restoration,
editing, view translation and other tasks). This plugin runs it with vLLM-Omni on AWS Trainium2.

The Neuron pipeline, `NeuronOmniReasonPipeline`, is a standalone port behind a thin pipeline (the
vLLM-Omni LTX-2 pipeline is audio-video and image-conditioned only). The DiT is built from
vLLM-Omni's LTX-2 layers: `LTX2Attention` (column / row parallel projections, the global Q/K
RMSNorm, the per-head gate) and `LTX2FeedForward`. Omni-Reason-1's additions are implemented on
top of them:

| Feature | Implementation |
|---|---|
| Packed conditioning `[ref \| source \| target]` | The reference packer (`omni_reason` package), shipped length buckets 1008 / 2704 / 3696 |
| Per-token timesteps (0 on conditions) | 9-row AdaLN from a per-token timestep embedding |
| Structural embedding (role, role position, alignment, modality) | Added after the patch projection |
| Condition-isolating self-attention mask | `attention_cte` with per-query key bounds (see [Attention](#attention)) |
| Text padding | 128 tiled learnable registers (cross-attention unmasked) |
| Video only | No audio stream |

**Compatible checkpoint:** [Omni-Reason/Omni-Reason-1](https://huggingface.co/Omni-Reason/Omni-Reason-1)
(release v1.0.0, diffusers component layout: `transformer/ vae/ text_encoder/ tokenizer/ connectors/
scheduler/ model_index.json`). The release is gated; request access from the authors.

## Supported features

| Feature | Status | Notes |
|---|---|---|
| TV2V (instruction + source video) | ✅ | `/v1/videos` `input_reference` upload, or `multi_modal_data["video"]` offline |
| RV2V (+ reference images / videos) | ✅ | `input_references` uploads; `extra_params={"num_sources": N}` marks the first N videos as sources |
| Shipped buckets 1008 / 2704 / 3696 tokens | ✅ | One DiT graph per bucket and per CFG branch |
| Tensor parallelism | ✅ | TP4 on one Trainium2 chip (4 NeuronCores, LNC=2) |
| CFG | ✅ | Sequential (conditioned + unconditioned pass each step) |
| CFG parallelism, context parallelism | ❌ | Not ported (the repository's own runner has both) |
| Prefix reuse (`--optimization fast`) | ❌ | Not ported to this pipeline yet |

## Attention

Omni-Reason-1 isolates the clean condition tokens from the noisy target with a boolean
self-attention mask: a condition row attends only the condition keys, a target row attends every
key. Each row is one contiguous key interval `[lo, hi)`, which is exactly what nkilib
`attention_cte` takes as `bound_min` / `bound_max`. The pipeline derives the intervals from the
packed mask on the host once per request (and refuses a mask whose rows are not single intervals);
the attention core runs:

| Attention | Path |
|---|---|
| Video self-attention (masked) | `attention_cte` with key bounds, fp32 softmax, Q padded to 128-row tiles |
| Text cross-attention (unmasked) | The plugin's `attention_cte` call |
| fp32, CPU mode, or no kernel | vLLM-Omni SDPA with the dense mask |

The dense mask stays on `AttentionMetadata.attn_mask`; the key bounds ride in
`AttentionMetadata.extra["kv_bounds"]`, so every non-kernel backend computes the same masked
attention.

## Testing without the release weights

The release is gated. To exercise the full path with real (non-random) weights, build the
pre-fine-tuning base model, LTX-2.3 22B, in the release layout. Its video stream maps 1:1 onto the
Omni-Reason DiT; the structural embedding is zero (its training init) and the text registers come
from LTX's connector:

```bash
python examples/omni_reason/build_inherited_components.py --src omni-reason --ltx ltx-2.3-22b-dev.safetensors \
  --gemma gemma-3-12b-it-qat-q4_0-unquantized --out base
OMNI_REASON_SRC=omni-reason/model python examples/omni_reason/ltx_to_omni_transformer.py \
  --ltx ltx-2.3-22b-dev.safetensors --out base/transformer
```

This base model produces coherent video, but it does not solve the tasks (the paper reports 2/170
task passes for LTX-2.3 Base); it mostly reproduces the source. Random transformer weights produce
abstract, kaleidoscope-like patterns -- that is expected and not a pipeline defect.

## Accuracy

Measured with a random-initialized 48-layer transformer in the release layout (the release
weights were not available), against the repository's reference `VideoDiT` in fp32 on the host:

| Check | Result |
|---|---|
| Port vs reference, CPU fp32, same weights (4 layers) | rel-L2 6e-7 (exact up to rounding) |
| Device fp32 (TP4) vs reference fp32, one forward | rel-L2 8.6e-5 |
| Device bf16 (TP4) vs reference fp32, 48 layers | cos 0.9706 / 0.9725 (cond / uncond) -- equal to CPU bf16 vs fp32 (0.9706 / 0.9725) |
| 50-step sampling, device fp32 vs reference fp32 (4 layers, 2704 tokens) | rel-L2 1.5e-5 |
| 50-step sampling, device bf16 vs reference fp32 (4 layers, 2704 tokens) | cos 0.9994 |
| `attention_cte` bounds vs dense-mask SDPA fp32 (8 heads, T = 1008 / 2704 / 3696) | rel-L2 0.0028 (bf16 SDPA: 0.0023) |

Random 0.02-std weights amplify bf16 noise far more than trained weights; validate task outputs
against the authors' reference outputs with the release weights.

## Performance

Trainium2, one chip (trn2.3xlarge), TP4, bf16, 50 steps, CFG 1.5, 256x448, random 48-layer
weights. Warm request; the first request at a new bucket compiles that bucket (~1.5 min).

| Request | Tokens | DiT sampling | End to end (`/v1/videos/sync`) | Repository PyTorch Native runner, same chip (sampling) |
|---|---|---|---|---|
| TV2V, 25 frames | 1,008 | 12.3 s | 23 s | 11.95 s |
| RV2V, 25 frames + reference image | 2,704 | 28.0 s | 42 s | 31.5 s (49 frames + reference) |
| TV2V, 97 frames | 3,696 | 38.8 s | 83 s | 45.9 s |

End to end includes the host Gemma-3 text encode (13 s on a cache miss; up to four instructions are
cached), the host VAE encode of the inputs and the host VAE decode (4 s at 25 frames, 26 s at 97).

## Install

The supported environment is the **Neuron DLAMI for SDK 2.34** (Ubuntu 24.04), which provides
vLLM 0.32.0, vLLM-Neuron 0.32.0.1.x, the compiler, NKI and `libtorch-neuronx-lite`. In its vLLM
environment:

```bash
git clone https://github.com/aws-neuron/vllm-omni-neuron.git && cd vllm-omni-neuron
python -m pip install --extra-index-url https://pip.repos.neuron.amazonaws.com .
# The Omni-Reason reference package (packer, scheduler, VAE, text connectors):
git clone https://github.com/hokindeng/omni-reason.git
python -m pip install --no-deps -e omni-reason/model   # or add omni-reason/model to PYTHONPATH
```

## Serve

```bash
export NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_BACKEND=neuron_native VLLM_NEURON_LIBTORCH_NEURONX_LITE=1 \
       VLLM_NEURON_DISABLE_GRAPH_CAPTURE_BACKEND=1
vllm serve /path/to/Omni-Reason-1 --omni --host 127.0.0.1 --port 8091 \
  --deploy-config examples/omni_reason/omni_reason_stage.yaml \
  --stage-init-timeout 3600 --init-timeout 3600
```

TV2V:

```bash
curl --fail-with-body -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=Highlight the visible robot in green." \
  -F "input_reference=@input.mp4" \
  -F "width=448" -F "height=256" -F "num_frames=25" \
  -F "num_inference_steps=50" -F "guidance_scale=1.5" -F "seed=42" -F "fps=24" \
  -o answer.mp4
```

RV2V (source video, then reference):

```bash
curl --fail-with-body -X POST http://localhost:8091/v1/videos/sync \
  -F "prompt=Colorize the input with the colors of the reference." \
  -F "input_references=@input.mp4" -F "input_references=@reference.png" \
  -F 'extra_params={"num_sources": 1}' \
  -F "width=448" -F "height=256" -F "num_frames=25" -F "num_inference_steps=50" -F "seed=42" \
  -o answer.mp4
```

Offline: `python examples/omni_reason/run.py --model /path/to/Omni-Reason-1 --source input.mp4`.

Request fields: `num_frames` is the answer length (8n+1); `width`/`height` the bucket (multiples
of 32); `extra_params` also takes the reference's windows `source_frames`, `reference_frames`,
`source_start`, `reference_start`. A request that packs more than 3,696 tokens is rejected, as in
the reference.

## Known limitations

- One request at a time per chip (`max_num_seqs: 1`), single chip (TP4). For more throughput, run
  one server per chip on disjoint `devices`.
- The text encoder and VAE run on the host of rank 0, as in the reference Trainium runner.
- `NEURON_LOGICAL_NC_CONFIG=2` only (the attention launch supports LNC=2).
- The plugin's caching precompile drops the guard on `record_kernel_choice` (a log hook); this is
  harmless.
