---
myst:
  html_meta:
    description: "Model card for Omni-Reason-1 on AWS Trainium with the vLLM Omni Neuron plugin: video-to-video with source and reference conditioning, masked self-attention through attention_cte key bounds, TP4 on one Trainium2 chip, OpenAI /v1/videos serving."
    keywords: "Omni-Reason, Omni-Reason-1, LTX-2.3, video-to-video, TV2V, RV2V, diffusion, vLLM Omni, Neuron, Trainium, trn2"
    content_type: "model-card"
    date-modified: "2026-12-06"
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
(release v1.0.0, public; diffusers component layout `transformer/ vae/ text_encoder/ tokenizer/ connectors/
scheduler/ model_index.json`). Tested at the runtime revision the repository pins,
`ad7ecffded453e2d09ede20fa0dc013bcf39ffd4`:

```bash
hf download Omni-Reason/Omni-Reason-1 --revision ad7ecffded453e2d09ede20fa0dc013bcf39ffd4 --local-dir Omni-Reason-1
```

## Supported features

| Feature | Status | Notes |
|---|---|---|
| TV2V (instruction + source video) | ✅ | `/v1/videos` `input_references` upload, or `multi_modal_data["video"]` offline |
| RV2V (+ reference images / videos) | ✅ | `input_references` uploads; `extra_params={"num_sources": N}` marks the first N videos as sources |
| Shipped buckets 1008 / 2704 / 3696 tokens | ✅ | One DiT graph per bucket and per CFG branch |
| Tensor parallelism | ✅ | TP4 per Trainium2 chip (4 NeuronCores, LNC=2) |
| CFG | ✅ | Sequential on one chip; CFG-parallel on two chips (`cfg_parallel_size: 2`) |
| Context parallelism | ❌ | Not ported (the repository's own runner has it for 4-16 chips) |
| Prefix reuse (`optimization: fast`) | ✅ opt-in | See Performance |
| Neuron text encoder and VAE | ✅ | Default; `text_device: host`, `video_vae: host` for the reference host path |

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

## Accuracy

Release weights, one Trainium2 chip, compared with the authors' own Trainium runner
(`model/Dockerfile.neuron` + `model/neuron.sh`, PyTorch Native, same chip and inputs, seed 42, 50 steps,
CFG 1.5) on the release's two examples:

| Case | Packed batch (tokens, positions, mask, text context) | Final latent | Decoded video |
|---|---|---|---|
| robot, 25 frames | bit-identical | cos 0.99994, rel-L2 1.1 % | PSNR 38.3 dB |
| colorization + reference image, 49 frames | bit-identical | cos 0.99992, rel-L2 1.2 % | PSNR 35.9 dB |
| robot, 97 frames | bit-identical | cos 0.99994, rel-L2 1.1 % | PSNR 37.8 dB |

The inputs to the DiT are bit-identical, so the remaining ~1 % comes from different bf16 kernels in the
50-step loop (NKI `attention_cte` and vLLM parallel linears here, compiler-lowered SDPA there). For
scale, the authors' CUDA answer for the robot example sits at 28.4 dB from the authors' Trainium answer and
28.3 dB from this pipeline's. Repeated requests are bit-identical.

Component checks (random weights): port vs the reference `VideoDiT` on the host in fp32, rel-L2 6e-7;
`attention_cte` with key bounds vs dense-mask SDPA (fp32), rel-L2 0.0028 at all three buckets.

## Performance

Release weights, bf16, 50 steps, CFG 1.5, 256x448, warm server (repeats bit-identical). The default
stage config (`omni_reason_stage.yaml`) runs everything on Neuron: the DiT (TP4), Gemma-3 (TP4 on the same
cores), and the video VAE (encode on the last rank, decode on rank 0); still-image references encode on the host.

| Request | Tokens | 1 chip (trn2.3xlarge) end to end | of which DiT sampling | 2 chips, CFG-parallel (`omni_reason_stage_cfg2.yaml`) |
|---|---|---|---|---|
| robot, 25 frames | 1,008 | **12.9 s** | 12.3 s | **8.2 s** |
| colorization + reference image, 49 frames | 2,704 | **30.9 s** | 28.1 s | **19.7 s** |
| robot, 97 frames | 3,696 | **42.6 s** | 38.8 s | **26.8 s** |

For reference, the authors' own Trainium runner on the same chip: sampling 12.06 / 31.5 / 45.9 s; end to end 18.7 s
(robot, 25 frames, published receipt). The host-VAE / host-text configuration of this pipeline: 19.8 / 47.4 / 78.6 s.

Startup: model load ~1.5 min, then the warm-up compiles the configured request shapes (~6-7 min for the three
shipped buckets; `warmup: ""` skips it, and then the first request of each shape compiles instead, ~2 min). The
Neuron compile cache makes later starts faster.

Opt-in levers (not default):

| `model_config` | Effect (1 chip) | Accuracy vs the authors' answers |
|---|---|---|
| `optimization: fast` (prefix reuse of the clean condition K/V in the unconditioned pass) | sampling -14 / -20 / -11 % | 49/97 frames unchanged; robot-25 drifts (30 dB) |
| `ffn: nki_fp8` (plugin hf_ffn kernel, fp8 weights) | sampling -14 / -6 / -5 % | -1.2 to -1.9 dB |
| `ffn: nki` (bf16 hf_ffn kernel) | -6 / +9 / +2 % | unchanged |

**Run-to-run variability of the robot example.** The 25-frame robot answer is not a numerically stable fixed
point: different seeds give visibly different but valid highlights (green-mask IoU between two seeds 0.74; up to 0.53
latent distance), and a 0.1 % change of the text context moves the answer by 2 % (1 % -> 13 %). The disagreement sits at
the robot parts that are cut by the frame edge (bottom-left arm, top gripper), which the instruction says not to
complete. Backend differences are smaller than this seed spread: this pipeline, its host-text variant and the authors'
CUDA output all overlap the authors' Trainium answer at mask IoU 0.92-0.95. Evaluate this task with several seeds and a
mask metric, not with PSNR against one reference. The 49- and 97-frame examples respond to perturbations at the
bf16 rounding floor only (0.6-0.7 %).

## Sending inputs

Send videos with `input_references` (not `input_reference`). `input_references` keeps every upload as
the original file, which the Omni-Reason loader resamples to 24 fps exactly as the reference does.
`input_reference` decodes a video upload into its first `num_frames` frames at the native rate, so a
non-24 fps source (the robot example is 15 fps) gets a different time window; the pipeline logs a
warning when that happens.

## Testing without the release weights

Random transformer weights produce abstract, kaleidoscope-like video; that is expected. For a coherent
pre-fine-tuning model, build LTX-2.3 22B in the release layout (`examples/omni_reason/build_inherited_components.py`
and `ltx_to_omni_transformer.py`). It does not solve the tasks (the paper reports 2/170 task passes for
LTX-2.3 Base).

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
  -F "input_references=@input.mp4" \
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
