# SPDX-License-Identifier: Apache-2.0
"""Neuron video VAE for Omni-Reason-1: the plugin's LTX-2 piecewise encoder / decoder on its own weights.

Omni-Reason-1's VAE is the LTX-2.3 video VAE architecture (``vae/config.json`` ``architecture``)
stored as a diffusers component (``encoder.*`` / ``decoder.*`` keys). The plugin's Neuron VAE
(``ltx2_video_vae`` + ``ltx2_neuron_vae``) reads an LTX-format single file (``vae.encoder.*``,
``vae.decoder.*``, ``vae.per_channel_statistics.*`` and the ``config`` metadata). ``ltx_format_vae``
writes that file once from the Omni-Reason component (a key rename, same tensors).

Decode matches the reference ``VideoVAE.decode``: temporal tiles of 48 frames with 24 overlap
(``tiling.TemporalTilingConfig``) -- at the shipped 25/49/97 frames the latent has 4/7/13 frames;
one tile holds 6 latent frames (48 pixel frames), so 25 and 49 frames decode as one piece and
97 frames as overlapping tiles. Here every tile is decoded on Neuron by the plugin's
``PiecewiseDecoder`` and blended with the reference's own trapezoid weights on the host
(the reference ``tiled_decode`` with ``forward`` swapped).

Encode: the plugin's ``PiecewiseEncoder`` on the whole clip (no spatial windows at 256x448:
8x14 latent), on rank 0's core.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def ltx_format_vae(component_dir: str | Path, cache_dir: str | Path) -> str:
    """``vae/`` (diffusers component) -> LTX-format safetensors for the plugin loader (cached)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    component_dir = Path(component_dir)
    cfg = json.loads((component_dir / "config.json").read_text())
    weights = component_dir / "diffusion_pytorch_model.safetensors"
    tag = hashlib.sha256(f"{weights.stat().st_size}:{weights.stat().st_mtime_ns}".encode()).hexdigest()[:16]
    out = Path(cache_dir) / f"omni_reason_vae_ltx_{tag}.safetensors"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sd = {}
    with safe_open(str(weights), framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k.startswith(("encoder.per_channel_statistics.", "decoder.per_channel_statistics.")):
                sd["vae." + k.split(".", 1)[1]] = t           # one shared copy under vae.
            elif k.startswith(("encoder.", "decoder.")):
                sd["vae." + k] = t
            else:
                raise ValueError(f"unexpected VAE key {k}")
    tmp = out.with_suffix(".tmp")
    save_file(sd, str(tmp), metadata={"config": json.dumps({"vae": cfg["architecture"]})})
    os.replace(tmp, out)
    logger.info("[OmniReason] wrote LTX-format VAE (%d tensors) to %s", len(sd), out)
    return str(out)


class NeuronVAE:
    """Encoder / decoder pair on one NeuronCore (rank 0's), compiled per input shape on first use."""

    def __init__(self, component_dir: str | Path, cache_dir: str | Path, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16):
        # The temporal tiles of the shipped lengths have 4-7 latent frames (4 shapes), and the
        # encoder sees 3 clip lengths + 1-frame images. The plugin sizes the dynamo cache for one
        # shape per piece; above the limit a piece runs eager, which fails on Neuron. Allow 8.
        import torch._dynamo as dynamo

        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 8 * 64)
        dynamo.config.accumulated_cache_size_limit = max(dynamo.config.accumulated_cache_size_limit, 16 * 64)
        self.path = ltx_format_vae(component_dir, cache_dir)
        self.device, self.dtype = device, dtype
        self._dec = self._enc = None

    def _decoder(self):
        if self._dec is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import PiecewiseDecoder
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoDecoder

            dec = LTX2VideoDecoder.from_safetensors(self.path, dtype=self.dtype, device="cpu")
            self._dec = PiecewiseDecoder(dec.to(self.device), get_compile_backend_name())
        return self._dec

    def _encoder(self):
        if self._enc is None:
            from vllm_neuron.envs import get_compile_backend_name

            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import _HEAD_DTYPE, PiecewiseEncoder
            from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import LTX2VideoEncoder

            enc = LTX2VideoEncoder.from_safetensors(self.path, dtype=self.dtype, device="cpu")
            enc.conv_in.to(_HEAD_DTYPE)            # as the plugin's image encoder (host cast)
            run = PiecewiseEncoder(enc.to(self.device), get_compile_backend_name())
            run.head = self._banded_head(enc, get_compile_backend_name())
            self._enc = run
        return self._enc

    #: Pixel frames per head band. The encoder head (patchify + a 3x3x3 conv, fp32) on a whole
    #: 97-frame 256x448 clip overflows the state buffer (NCC_IBIR229); 25 and 49 frames compile.
    HEAD_BAND = 25

    def _banded_head(self, enc, backend):
        """The head as compiled frame bands with a 2-frame causal halo (exact: one 3-tap causal
        time conv, so each output frame reads itself and the 2 frames before)."""
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_neuron_vae import VAE_COMPILER_ARGS
        from vllm_omni_neuron.diffusion.models.ltx2.ltx2_video_vae import patchify

        head_dtype = enc.conv_in.weight.dtype

        def head(s):
            return enc.conv_in(patchify(s, patch_size_hw=enc.patch_size, patch_size_t=1).to(head_dtype),
                               causal=True).to(s.dtype).contiguous()

        compiled = torch.compile(head, backend=backend, options={"model_name": "omni_reason_vae_enc_head",
                                                                 "compiler_args": VAE_COMPILER_ARGS})
        band, halo = self.HEAD_BAND, 2

        dev = self.device

        def run(x):
            # x is the host clip (bands are sliced on the host: Lite takes contiguous tensors only)
            f = x.shape[2]
            if f <= band:
                return compiled(x.contiguous().to(dev))
            outs = []
            for lo in range(0, f, band):
                hi = min(f, lo + band)
                a = max(0, lo - halo)
                y = compiled(x[:, :, a:hi].contiguous().to(dev)).cpu()
                outs.append(y[:, :, lo - a:])
            return torch.cat(outs, dim=2).contiguous().to(dev)

        return run

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """(B,3,F,H,W) [-1,1] host -> (B,128,F',H',W') normalized latent, fp32 host (== VideoVAE.encode)."""
        # The plugin's encoder takes the model dtype (its head conv runs fp32 internally and
        # returns the input dtype), as NeuronImageEncoder does.
        x = video.to(self.dtype).contiguous()               # host; the head uploads its bands
        return self._encoder()(x).cpu().float()

    def _decode_tile(self, lat: torch.Tensor, *_args, **_kw) -> torch.Tensor:
        # The tiler passes a strided time slice; Lite takes only contiguous host tensors.
        out = self._decoder()(lat.to(self.dtype).contiguous().to(self.device))
        return out.cpu().contiguous()

    @torch.no_grad()
    def decode(self, host_vae, latent: torch.Tensor) -> torch.Tensor:
        """(B,128,F',H',W') -> (B,3,F,H,W) fp32 host, with the reference temporal tiling.

        ``host_vae`` is the reference ``OmniReasonVAE`` (its decoder supplies the tile plan and the
        blend; only the per-tile ``forward`` runs here)."""
        from omni_reason._vendor.ltx.model.video_vae.tiling import TemporalTilingConfig, TilingConfig
        from omni_reason._vendor.reason.model.vae.video_vae import _TILE_FRAMES, _TILE_OVERLAP

        dec = host_vae.decoder
        cfg = TilingConfig(temporal_config=TemporalTilingConfig(tile_size_in_frames=_TILE_FRAMES,
                                                                tile_overlap_in_frames=_TILE_OVERLAP))
        orig = dec.forward
        dec.forward = self._decode_tile
        t0 = time.perf_counter()
        try:
            chunks = [c.cpu() for c in dec.tiled_decode(latent.to(torch.bfloat16).contiguous(), tiling_config=cfg)]
        finally:
            dec.forward = orig
        logger.info("[OmniReason] Neuron VAE decode %s: %.2fs", tuple(latent.shape), time.perf_counter() - t0)
        return torch.cat(chunks, dim=2).float()
