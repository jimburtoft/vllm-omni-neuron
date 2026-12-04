# SPDX-License-Identifier: Apache-2.0
"""Omni-Reason-1 video-to-video on Neuron via the Omni entrypoint (one diffusion stage, TP4 on one chip).

usage:
  python run_omni_reason.py --model <dir> [--tp 4] [--frames 25] [--steps 50] [--parity]
      [--synthetic-text] [--no-vae] [--latent-source] [--ref] [--repeat 2]

<dir> holds the release component layout: model_index.json, transformer/, scheduler/ (+ vae/,
text_encoder/, tokenizer/, connectors/ for real requests). With --latent-source the source and
reference are random 128-channel latents (no VAE encode needed); --synthetic-text replaces Gemma.
"""
import argparse, json, os, sys, time

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tp", type=int, default=4)
p.add_argument("--frames", type=int, default=25)
p.add_argument("--height", type=int, default=256)
p.add_argument("--width", type=int, default=448)
p.add_argument("--steps", type=int, default=50)
p.add_argument("--cfg", type=float, default=1.5)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--repeat", type=int, default=1)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--parity", action="store_true")
p.add_argument("--sampling-parity", action="store_true")
p.add_argument("--synthetic-text", action="store_true")
p.add_argument("--no-vae", action="store_true")
p.add_argument("--latent-source", action="store_true")
p.add_argument("--ref", action="store_true")
p.add_argument("--source", nargs="*", default=[])
p.add_argument("--reference", nargs="*", default=[])
p.add_argument("--prompt", default="Highlight the moving object in white on a black background.")
p.add_argument("--out", default="results")
a = p.parse_args()

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("VLLM_NEURON_BACKEND", "neuron_native")
os.environ.setdefault("VLLM_NEURON_LIBTORCH_NEURONX_LITE", "1")
os.environ.setdefault("VLLM_NEURON_DISABLE_GRAPH_CAPTURE_BACKEND", "1")
os.environ.setdefault("NEURON_SKIP_EFA_AFFINITY", "1")
os.environ.setdefault("VLLM_ENGINE_ITERATION_TIMEOUT_S", "14400")
import vllm_omni_neuron.bootstrap  # noqa: F401,E402  must precede vllm imports
import torch  # noqa: E402
from vllm_omni.entrypoints.omni import Omni  # noqa: E402
from vllm_omni.inputs.data import OmniDiffusionSamplingParams  # noqa: E402


def main():
    model_config = {}
    if a.synthetic_text:
        model_config["text_encoder"] = "synthetic"
    if a.no_vae:
        model_config["vae"] = "none"
    omni = Omni(model=a.model, model_class_name="OmniReasonPipeline", tensor_parallel_size=a.tp,
                devices=",".join(str(i) for i in range(a.tp)), dtype=a.dtype,
                model_config=model_config, stage_init_timeout=7200, init_timeout=7200)

    if a.latent_source:
        g = torch.Generator().manual_seed(7)
        lf = (a.frames - 1) // 8 + 1
        # test hook: pre-encoded latents, wrapped so the request path passes them through untouched
        lat = lambda: {"omni_reason_latent": torch.randn(128, lf, a.height // 32, a.width // 32, generator=g).numpy()}
        sources = [lat()]
        references = [lat()] if a.ref else []
    else:
        sources, references = a.source, a.reference
    mm = {"video": sources}
    if references:
        mm["reference_video"] = references
    params = OmniDiffusionSamplingParams(height=a.height, width=a.width, num_frames=a.frames,
                                         num_inference_steps=a.steps, guidance_scale=a.cfg,
                                         guidance_scale_provided=True, seed=a.seed,
                                         extra_args=({"omni_reason_parity": True} if a.parity else {"omni_reason_sampling_parity": True} if a.sampling_parity else {}))
    os.makedirs(a.out, exist_ok=True)
    for i in range(a.repeat):
        t0 = time.perf_counter()
        res = omni.generate({"prompt": a.prompt, "multi_modal_data": mm}, params)
        dt = time.perf_counter() - t0
        out = res[0]
        payload = getattr(out, "images", None)
        if payload is None or (isinstance(payload, list) and not payload):
            payload = getattr(out, "multimodal_output", None)
        summary = dict(run=i, seconds=round(dt, 2), type=type(payload).__name__)
        if isinstance(payload, list) and payload:
            x = payload[0]
            summary["shape"] = list(getattr(x, "shape", []))
            if isinstance(x, dict):
                summary["value"] = x
            else:
                t = torch.as_tensor(x).float()
                summary.update(std=t.std().item(), finite=bool(torch.isfinite(t).all()))
                torch.save(t, os.path.join(a.out, f"out_f{a.frames}{'_ref' if a.ref else ''}_run{i}.pt"))
                if t.dim() == 5 and t.shape[-1] == 3 and i == 0:
                    import av
                    v = (t[0].clamp(0, 1) * 255).to(torch.uint8).numpy()
                    path = os.path.join(a.out, f"video_f{a.frames}{'_ref' if a.ref or a.reference else ''}.mp4")
                    with av.open(path, "w") as c:
                        st = c.add_stream("libx264", rate=24)
                        st.height, st.width, st.pix_fmt = v.shape[1], v.shape[2], "yuv420p"
                        for fr in v:
                            for pk in st.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                                c.mux(pk)
                        for pk in st.encode():
                            c.mux(pk)
                    summary["mp4"] = path
        elif isinstance(payload, dict):
            summary["value"] = {k: (v if not hasattr(v, "shape") else list(v.shape)) for k, v in payload.items()}
        print("RESULT", json.dumps(summary, default=str), flush=True)
    omni.close() if hasattr(omni, "close") else None


if __name__ == "__main__":
    main()
