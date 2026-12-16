"""Moshi LM (Helium-7B temporal transformer + per-step-weight depformer) as one static per-frame graph.

  MoshiFrame(tokens [B,17] long, reset [B], active [B], gumbel_text [B,32000], gumbel_audio [B,8,2048],
             force_text [B], force_audio [B,8], use_force [B]) -> out tokens [B,9] (+ debug tensors)

Semantics follow kyutai `moshi.models.lm` (LMModel.forward_text / forward_depformer / LMGen.depformer_step):
  * input = text_emb(tok[:,0]) + sum_k emb[k](tok[:,1+k]), with token -1 giving an exact zero vector
  * 32 x [rms_norm_f32 -> MHA (interleaved RoPE, ring KV with `context` slots) -> residual -> rms_norm_f32 ->
    SiLU-gated FFN -> residual], out_norm, text_linear
  * text token sampled on device (Gumbel-max over top-k of logits/T; T <= 0 means greedy)
  * depformer: 8 steps, step k uses weight set k; the input is depformer_in[k](transformer_out) +
    (depformer_text_emb(text) if k == 0 else depformer_emb[k-1](audio_{k-1})); 6 layers, no positional
    embedding, causal over the steps of this frame; head linears[k]; audio sampled on device.
The delay / token-ring bookkeeping of LMGen runs on the host (`LMGenHost`), since it is a few integer ops per row.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import LMConfig
from .mimi import NEG, apply_rope_interleaved, ring_positions, rope_tables


def _fp8_rowwise(w, fmax):
    """w [out, in] -> (fp8 [out, in], scale [out] fp32) with per-output-row scale = amax / fmax."""
    sc = (w.float().abs().amax(1).clamp(min=1e-8) / fmax)
    q = (w.float() / sc[:, None]).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
    return q, sc


def _fp8_group(w, fmax, g):
    """w [out, in] -> (fp8 [out, in], scale [out, in/g] fp32): per-(row, input-group) scales."""
    o, i = w.shape
    wg = w.float().view(o, i // g, g)
    sc = wg.abs().amax(-1).clamp(min=1e-8) / fmax
    q = (wg / sc[..., None]).clamp(-fmax, fmax).to(torch.float8_e4m3fn).view(o, i)
    return q, sc


def lin8g(x, wq, sc, dtype, g):
    """y = x @ W^T with W = wq * sc per (row, group): dequantize on chip (cast + group scale), then matmul."""
    o, i = wq.shape
    w = (wq.to(dtype).view(o, i // g, g) * sc.to(dtype)[..., None]).view(o, i)
    return F.linear(x, w)


def _i8_group(w, g):
    """w [out, in] -> (int8 [out, in], scale [out, in/g] fp32), symmetric per (row, group)."""
    o, i = w.shape
    wg = w.float().view(o, i // g, g)
    sc = wg.abs().amax(-1).clamp(min=1e-8) / 127.0
    q = torch.round(wg / sc[..., None]).clamp(-127, 127).to(torch.int8).view(o, i)
    return q, sc


def lin8(x, wq, sc, dtype):
    """y = x @ (wq * sc)^T with the per-row scale applied to the output (weight-only FP8, dequant on chip).
    The bf16 view of the weight is a graph temporary; for B<=8 decode the compiler streams it tile by tile, but at
    load time the runtime reserves scratchpad for the largest such temporary."""
    return F.linear(x, wq.to(dtype)) * sc.to(dtype)


def rms_f32(x, alpha, eps):
    xf = x.float()
    var = eps + torch.mean(xf * xf, dim=-1, keepdim=True)
    return (xf * (alpha.float() * torch.rsqrt(var))).to(x.dtype)


def sample(logits, gumbel, temp: float, top_k: int):
    """logits [..., V] fp32. Gumbel-max sampling from softmax(logits/temp) restricted to the top-k (same
    distribution as moshi `sample_top_k`). temp <= 0 means greedy argmax.

    MOSHI_TOPK_BISECT=N (default 0 = exact torch.topk): find the k-th largest value by N steps of bisection on the
    value range instead of a sort (count(l >= mid) is one compare + reduce per step); the kept set is the top-k up to
    ties within (max-min)/2^N."""
    if temp <= 0:
        return torch.argmax(logits, dim=-1)
    if gumbel.shape[-1] == 1 and logits.shape[-1] > 1 and 0 < top_k < logits.shape[-1]:
        # multinomial over the top-k (exactly moshi's sample_top_k) by inverse CDF with ONE uniform u per row:
        # needs 1 random number per sampler instead of a full-vocab Gumbel field
        vals, idx = torch.topk(logits / temp, top_k, dim=-1)
        p = torch.softmax(vals.float(), dim=-1)
        c = torch.cumsum(p, dim=-1)
        j = (c < gumbel).sum(-1, keepdim=True).clamp(max=top_k - 1)
        return idx.gather(-1, j).squeeze(-1)
    l = logits / temp
    if 0 < top_k < l.shape[-1]:
        if _TOPK_BISECT > 0:
            hi = l.amax(-1, keepdim=True)
            lo = l.amin(-1, keepdim=True)
            for _ in range(_TOPK_BISECT):
                mid = 0.5 * (lo + hi)
                ge = (l >= mid).sum(-1, keepdim=True)
                big = ge >= top_k
                lo = torch.where(big, mid, lo)
                hi = torch.where(big, hi, mid)
            kth = lo
        else:
            kth = torch.topk(l, top_k, dim=-1).values[..., -1:]
        l = torch.where(l >= kth, l, torch.full_like(l, NEG))
    return torch.argmax(l + gumbel, dim=-1)


_TOPK_BISECT = int(os.environ.get("MOSHI_TOPK_BISECT", "0"))
_FASTPV = os.environ.get("MOSHI_DEP_NKI_FASTPV", "0") == "1"   # NKI depformer cache-key version follows the kernel variant


class MoshiLM(nn.Module):
    def __init__(self, path, B, cfg: LMConfig = LMConfig(), dtype=torch.bfloat16, context=None):
        super().__init__()
        self.cfg, self.B, self.dtype = cfg, B, dtype
        self.C = context or cfg.context
        f = safe_open(path, framework="pt")
        g = lambda k: f.get_tensor(k).to(dtype)
        P = lambda t: nn.Parameter(t.contiguous(), requires_grad=False)
        H, D, L = cfg.num_heads, cfg.head_dim, cfg.num_layers
        # Tensor parallelism (MOSHI_TP>1, one process per logical core, torch.distributed initialized by the caller):
        # Q/K/V heads, out_proj input rows and the MLP hidden dim are sharded; partial sums are all-reduced after
        # out_proj and after the MLP down projection (2 all-reduces per layer). Embeddings, norms, text head and the
        # depformer stay replicated (they are small or latency-bound).
        self.tp = int(os.environ.get("MOSHI_TP", "1"))
        self.tp_rank = 0
        if self.tp > 1:
            import torch.distributed as dist
            self.tp_rank = dist.get_rank() % self.tp
            assert H % self.tp == 0
        self.Hl = H // self.tp
        self.dep_shard = os.environ.get("MOSHI_DEP_SHARD", "1") == "1"

        # ---- input embeddings: one flat table [text (32001) | audio_0 (2049) | ... | audio_15 (2049)]
        tabs = [g("text_emb.weight")] + [g(f"emb.{k}.weight") for k in range(cfg.n_q)]
        # MOSHI_EMB_ZROW=1 (default): one zero row appended at index V; invalid tokens (< 0) index it, so the
        # frame embedding is a plain gather + sum. The `* valid` form lowers to ~2k serial row DMAs from B >= 56
        # (11 ms at B=56 vs 0.4 ms at B=52 on trn2, Task 046); the zero-row form stays ~0.5 ms.
        self.emb_zrow = os.environ.get("MOSHI_EMB_ZROW", "1") == "1"
        self.emb_V = sum(t.shape[0] for t in tabs)
        offs = [0]
        for t in tabs[:-1]:
            offs.append(offs[-1] + t.shape[0])
        self.register_buffer("emb_off", torch.tensor(offs).view(1, -1), persistent=False)
        if self.emb_zrow:
            tabs = tabs + [torch.zeros(1, tabs[0].shape[1], dtype=tabs[0].dtype)]
        self.emb = P(torch.cat(tabs, 0))

        self.layers = nn.ModuleList()
        # Interleaved RoPE == rotate-half RoPE after permuting each head's Q/K output rows from [r0,i0,r1,i1,...] to
        # [r0,r1,...,i0,i1,...]. q.k is invariant under the same permutation of q and k, so this is exact; V and
        # out_proj are untouched. MOSHI_ROPE=interleaved keeps the reference layout.
        self.rope_half = os.environ.get("MOSHI_ROPE", "half") == "half"
        perm = torch.cat([torch.arange(0, D, 2), torch.arange(1, D, 2)])
        hp = (torch.arange(H).view(H, 1) * D + perm.view(1, D)).reshape(-1)
        qkv_perm = torch.cat([hp, H * D + hp, 2 * H * D + torch.arange(H * D)])
        # MOSHI_KERNELS=1: nkilib fused decode (attention_block_tkg + mlp TKG) with a block KV ring; weights are
        # stored in the kernels' [in, out] layout and the per-layer KV is [B*NBLK, H, BLK, D].
        self.kernels = os.environ.get("MOSHI_KERNELS", "1") == "1" and not os.environ.get("VLLM_NEURON_CPU_MODE") == "1"
        if self.kernels:
            assert self.rope_half, "the fused kernel path needs MOSHI_ROPE=half"
            self.BLK = int(os.environ.get("MOSHI_KV_BLOCK", "32"))
            self.SCTX = int(os.environ.get("MOSHI_KV_SLOTS", "3072"))  # >= context + BLK, multiple of 128
            assert self.SCTX % self.BLK == 0 and self.SCTX % 128 == 0 and self.SCTX >= cfg.context + self.BLK
            self.NBLK = self.SCTX // self.BLK
            # MOSHI_PP_PIN=<max_pinned>: PersonaPlex pinned system prompt (reference PinnedRingKVCache): the row's
            # first NPB blocks hold the prompt frames 0..n-1 for the whole conversation; the remaining blocks are a
            # ring of the latest context - n frames. 0 = plain sliding window (moshiko / no prompt).
            self.pin_max = int(os.environ.get("MOSHI_PP_PIN", "0"))
            self.NPB = -(-self.pin_max // self.BLK) if self.pin_max else 0
            self.pin_slots = self.NPB * self.BLK
            if self.pin_max:
                assert self.SCTX - self.pin_slots >= cfg.context + self.BLK, \
                    "MOSHI_KV_SLOTS must cover pinned blocks + context + one block"
            # MOSHI_FP8_MLP=1: Helium MLP weights stored FP8 e4m3 with per-output-row scales (weight-only; activations
            # bf16; dequant scale applied to the matmul output). Halves 8.9 of the 15.4 GB of weights.
            self.fp8_mlp = os.environ.get("MOSHI_FP8_MLP", "0") == "1" or os.environ.get("MOSHI_W8", "") == "int8"
            self.fp8_max = float(os.environ.get("MOSHI_FP8_WMAX", "240"))
            self.fp8_group = int(os.environ.get("MOSHI_FP8_GROUP", "0"))   # 0 = per-row scales
            self.fp8_down = os.environ.get("MOSHI_FP8_DOWN", "1") == "1"
            # MOSHI_W8=int8: int8 weight-only MLP with per-(row, 128-group) scales (4x lower error than fp8 e4m3)
            self.w8_int = os.environ.get("MOSHI_W8", "fp8") == "int8"
            if self.w8_int:
                self.fp8_mlp = True
                self.fp8_group = self.fp8_group or 128
            # nkilib mlp TKG measured slower than the compiler's matmuls here (B=3: 93 ms with column tiling,
            # 60 ms without, vs 50 ms with torch); default to the torch MLP. MOSHI_TORCH_MLP=0 -> NF.mlp.
            self.torch_mlp = os.environ.get("MOSHI_TORCH_MLP", "1") == "1"
            self.mlp_xw = os.environ.get("MOSHI_MLP_XW", "0") == "1"   # x @ W form (A/B vs F.linear on W^T)
            # MOSHI_FP8_KV=1: FP8 (e4m3) KV cache. Per-layer quant scales: scale = FP8_MAX / amax(K or V), amax from
            # MOSHI_KV_SCALES (json {"k": [32], "v": [32]} of bf16 amax per layer) or a default amax.
            self.fp8_kv = os.environ.get("MOSHI_FP8_KV", "0") == "1"
            self.fp8_packed = self.fp8_kv and os.environ.get("MOSHI_FP8_PACKED", "0") == "1"
            # 0 = auto: split only odd B (see _attn_chunks); >0 = fixed chunk size
            self.attn_chunk = int(os.environ.get("MOSHI_ATTN_CHUNK", "0"))
            # MOSHI_FP8_FUSED_MASK=1: keep pos_ids on the FP8 path (fp8_fused_mask_allowed=True), so nkilib builds the
            # mask for its own head-folded batch; without it vllm-neuron pre-generates the mask for the unfolded
            # (B, heads) shape, which is laid out wrongly for odd B (see _attn_chunks). With it, one call for any B.
            # Correct for every B (same teacher-forced accuracy as the split). Opt-in: TP4 frame vs the odd-B split
            # B=17 -8 %, B=33 -3 %, B=71 +5 % (one 284-row-per-core call is slower than 70 + 1); serving buckets are even.
            self.fp8_fused_mask = self.fp8_kv and os.environ.get("MOSHI_FP8_FUSED_MASK", "0") == "1"
            if self.fp8_kv:
                import json
                fmax = float(os.environ.get("MOSHI_FP8_MAX", "240"))
                path = os.environ.get("MOSHI_KV_SCALES")
                am = json.load(open(path)) if path else {"k": [float(os.environ.get("MOSHI_K_AMAX", "24"))] * L,
                                                         "v": [float(os.environ.get("MOSHI_V_AMAX", "8"))] * L}
                self.kv_scales = [(fmax / max(am["k"][i], 1e-3), fmax / max(am["v"][i], 1e-3)) for i in range(L)]
            self.mlp_mode = os.environ.get("MOSHI_MLP_MODE", "nf")  # nf | direct
            self.mlp_ct = os.environ.get("MOSHI_MLP_CT", "1") == "1"
            if self.mlp_mode == "direct":
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
                from nkilib.core.mlp.mlp import mlp as nk_mlp
                from nkilib.core.utils.common_types import ActFnType
                from nkilib.core.utils.common_types import ComputationMode
                self._wmlp = wrap_nki(nk_mlp)
                self._act = ActFnType.SiLU
                self._mode = getattr(ComputationMode, os.environ.get("MOSHI_MLP_CMODE", "DECODE"))
        for i in range(L):
            p = f"transformer.layers.{i}."
            w = g(p + "self_attn.in_proj_weight")
            if self.rope_half:
                w = w[qkv_perm]
            win, wout = g(p + "gating.linear_in.weight"), g(p + "gating.linear_out.weight")
            if self.kernels and self.fp8_mlp:
                I = win.shape[0] // 2
                G = self.fp8_group
                if self.w8_int:
                    quant = lambda t: _i8_group(t, G or 128)
                else:
                    quant = (lambda t: _fp8_group(t, self.fp8_max, G)) if G else (lambda t: _fp8_rowwise(t, self.fp8_max))
                gq, gs = quant(win[:I])
                uq, us = quant(win[I:])
                extra = dict(dq=P(quant(wout)[0]), ds=P(quant(wout)[1])) if self.fp8_down else dict(wd=P(wout))
                self.layers.append(nn.ParameterDict(dict(
                    n1=P(g(p + "norm1.alpha").view(1, -1)), n2=P(g(p + "norm2.alpha").view(1, -1)),
                    wqkv=P(w.t()), wo=P(g(p + "self_attn.out_proj.weight").t()),
                    gq=P(gq), gs=P(gs), uq=P(uq), us=P(us), **extra)))
                kv = torch.zeros(B * self.NBLK, H, self.BLK, D, dtype=dtype)
                self.register_buffer(f"k{i}", kv, persistent=False)
                self.register_buffer(f"v{i}", kv.clone(), persistent=False)
                continue
            if self.kernels:
                I = win.shape[0] // 2
                wo_ = g(p + "self_attn.out_proj.weight")                     # [dim, H*D]
                wg_, wu_ = win[:I], win[I:]
                if self.tp > 1:
                    r, tp, Hl = self.tp_rank, self.tp, self.Hl
                    hs = slice(r * Hl * D, (r + 1) * Hl * D)
                    w = torch.cat([w[:H * D][hs], w[H * D:2 * H * D][hs], w[2 * H * D:][hs]])
                    wo_ = wo_[:, hs]
                    Il = I // tp
                    wg_, wu_ = wg_[r * Il:(r + 1) * Il], wu_[r * Il:(r + 1) * Il]
                    wout = wout[:, r * Il:(r + 1) * Il]
                self.layers.append(nn.ParameterDict(dict(
                    n1=P(g(p + "norm1.alpha").view(1, -1)), n2=P(g(p + "norm2.alpha").view(1, -1)),
                    wqkv=P(w.t()), wo=P(wo_.t()),
                    wg=P(wg_.t()), wu=P(wu_.t()), wd=P(wout.t()))))
                kvdt = torch.float8_e4m3fn if self.fp8_kv else dtype
                Hk = self.Hl
                # MOSHI_FP8_PACKED=1 (FP8 KV only): K in the kernel's swizzled packed layout [blocks, H, BLK/2, D, 2]
                # (two adjacent positions interleaved) -> the decode kernel loads K with DMA transpose instead of the
                # PE-transpose + PSUM->SBUF copy path (profile: ~25 ms of ~42 ms attention at TP1 B=10)
                if self.fp8_kv and self.fp8_packed:
                    self.register_buffer(f"k{i}", torch.zeros(B * self.NBLK, Hk, self.BLK // 2, D, 2, dtype=kvdt),
                                         persistent=False)
                else:
                    self.register_buffer(f"k{i}", torch.zeros(B * self.NBLK, Hk, self.BLK, D, dtype=kvdt),
                                         persistent=False)
                self.register_buffer(f"v{i}", torch.zeros(B * self.NBLK, Hk, self.BLK, D, dtype=kvdt), persistent=False)
                if self.fp8_kv:
                    # kernel quantizes with x * scale and dequantizes by folding 1/scale into softmax scale and W_out
                    ks, vs = self.kv_scales[i]
                    self.register_buffer(f"ks{i}", torch.full((1, 1), ks, dtype=dtype), persistent=False)
                    self.register_buffer(f"vs{i}", torch.full((1, 1), vs, dtype=dtype), persistent=False)
                    self.layers[-1]["wo"] = P((self.layers[-1]["wo"].float() / vs).to(dtype))
                continue
            self.layers.append(nn.ParameterDict(dict(
                n1=P(g(p + "norm1.alpha").view(-1)), n2=P(g(p + "norm2.alpha").view(-1)),
                wqkv=P(w), wo=P(g(p + "self_attn.out_proj.weight")),
                win=P(win), wout=P(wout))))
            self.register_buffer(f"k{i}", torch.zeros(B * H * self.C, D, dtype=dtype), persistent=False)
            self.register_buffer(f"v{i}", torch.zeros(B * H * self.C, D, dtype=dtype), persistent=False)
        self.out_norm = P(g("out_norm.alpha").view(-1))
        self.text_linear = P(g("text_linear.weight"))
        self.register_buffer("offset", torch.zeros(B, dtype=torch.long), persistent=False)
        # per-row pinned prompt length (0 = none); prompt keys stored un-rotated for the per-step re-rotation
        self.register_buffer("pin_n", torch.zeros(B, dtype=torch.long), persistent=False)
        if getattr(self, "pin_max", 0):
            for i in range(L):
                # un-rotated prompt keys in the KV pool's block layout [B, NPB, H, BLK, D] (whole-block writes)
                self.register_buffer(f"pk{i}", torch.zeros(B, self.NPB, self.Hl, self.BLK, D, dtype=dtype),
                                     persistent=False)
        self.register_buffer("hoff", torch.arange(H), persistent=False)

        # ---- depformer
        Q, dd = cfg.dep_q, cfg.dep_dim
        self.dep_in = P(torch.stack([g(f"depformer_in.{k}.weight") for k in range(Q)]))         # [8,1024,4096]
        self.dep_text_emb = P(g("depformer_text_emb.weight"))                                    # [32001,1024]
        self.dep_emb = P(torch.stack([g(f"depformer_emb.{k}.weight") for k in range(Q - 1)]))   # [7,2049,1024]
        self.dep_heads = P(torch.stack([g(f"linears.{k}.weight") for k in range(Q)]))           # [8,2048,1024]
        self.dep_layers = nn.ModuleList()
        for i in range(cfg.dep_layers):
            p = f"depformer.layers.{i}."
            self.dep_layers.append(nn.ParameterDict(dict(
                n1=P(g(p + "norm1.alpha").view(-1)), n2=P(g(p + "norm2.alpha").view(-1)),
                # PersonaPlex checkpoints hold 16 weight sets per depformer layer (8 agent + 8 user codebooks); the
                # agent half (sets 0..dep_q-1) is all the 8-codebook depformer needs (MOSHI_DEP_RUN semantics)
                wqkv=P(g(p + "self_attn.in_proj_weight").view(-1, 3 * dd, dd)[:Q]),
                wo=P(g(p + "self_attn.out_proj.weight").view(-1, dd, dd)[:Q]),
                win=P(torch.stack([g(p + f"gating.{k}.linear_in.weight") for k in range(Q)])),
                wout=P(torch.stack([g(p + f"gating.{k}.linear_out.weight") for k in range(Q)])))))
        self.onehot_emb = os.environ.get("MOSHI_ONEHOT_EMB", "0") == "1"
        # MOSHI_DEP_NKI_MINB=N: use the NKI depformer-step kernel (6 layers per launch) when the depformer batch >= N
        # (it costs ~0.75 ms/step at any B; the torch chain ~0.43 ms at B=1 rising to ~5 ms at B=24). 0 disables.
        self.dep_nki_minb = int(os.environ.get("MOSHI_DEP_NKI_MINB", "0"))
        if self.dep_nki_minb > 0 and not os.environ.get("VLLM_NEURON_CPU_MODE") == "1":
            NL = cfg.dep_layers
            # [step, layer, in, out] weights, transposed to [in, out] for the kernel
            st = lambda key: torch.stack([torch.stack([self.dep_layers[i][key][k].t() for i in range(NL)])
                                          for k in range(Q)]).contiguous()
            self.dn_wqkv = P(st("wqkv")); self.dn_wo = P(st("wo"))
            I = cfg.dep_hidden
            self.dn_wg = P(torch.stack([torch.stack([self.dep_layers[i]["win"][k][:I].t() for i in range(NL)])
                                        for k in range(Q)]).contiguous())
            self.dn_wu = P(torch.stack([torch.stack([self.dep_layers[i]["win"][k][I:].t() for i in range(NL)])
                                        for k in range(Q)]).contiguous())
            self.dn_wd = P(st("wout"))
            self.dn_n1 = P(torch.stack([self.dep_layers[i]["n1"].float() for i in range(NL)]))
            self.dn_n2 = P(torch.stack([self.dep_layers[i]["n2"].float() for i in range(NL)]))
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
            from .kernels.depformer_nki import depformer_step
            self._dep_k = wrap_nki(depformer_step)
            self._dep_grid = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
            # MOSHI_DEP_NKI_SPLIT=1: the two LNC2 cores split every depformer projection's columns (half the weights
            # each) instead of both running the full step.
            self._dep_split = 1 if (os.environ.get("MOSHI_DEP_NKI_SPLIT", "0") == "1" and self._dep_grid == 2) else 0
            # MOSHI_DEP_SPLIT=1 (LNC=2 only): the per-step depformer kernel split across the two physical cores of the
            # logical core by heads / residual columns / FFN columns (each core half the weights; bit-identical to
            # depformer_step). Per-step path only (MOSHI_DEP_FUSED=0).
            self._dep_rs = os.environ.get("MOSHI_DEP_SPLIT", "0") == "1" and self._dep_grid == 2
            if self._dep_rs:
                from .kernels.depformer_nki_lnc2 import depformer_step_rs
                self._dep_k = wrap_nki(depformer_step_rs)
                import sys
                sys.stderr.write(f"[MoshiLM] depformer kernel: depformer_step_rs (LNC=2 split), pid {os.getpid()}\n")
            # MOSHI_DEP_FUSED=1: all depformer steps + head + top-k sampling + code embedding in ONE NKI launch
            # (kernels/depformer_fused_nki.py). Needs the multinomial sampler (one uniform per row and step).
            self.dep_fused = os.environ.get("MOSHI_DEP_FUSED", "0") == "1"
            if self.dep_fused:
                from .kernels.depformer_fused_nki import depformer_all
                self._dep_all = wrap_nki(depformer_all)
                # MOSHI_DEP_FUSED_SPLIT=1 (LNC=2 only): the fused kernel with each step's 6 layers split across the two
                # physical cores (heads / residual / FFN columns, kernels/depformer_fused_lnc2.py); same codes
                self._dep_all_split = None
                if os.environ.get("MOSHI_DEP_FUSED_SPLIT", "0") == "1" and self._dep_grid == 2:
                    from .kernels.depformer_fused_lnc2 import depformer_all_split
                    self._dep_all_split = wrap_nki(depformer_all_split)
                    import sys
                    sys.stderr.write(f"[MoshiLM] depformer kernel: depformer_all_split (LNC=2 split), pid {os.getpid()}\n")
                # head / embedding layouts of the fused kernel, built here (not lazily inside the compiled frame: a
                # `hasattr` there becomes a Dynamo guard that a warm start's first call fails, so the first saved
                # precompile entry never matches and that graph is re-traced on every start -- Task 080)
                self.register_buffer("dn_headT", self.dep_heads.detach().transpose(1, 2).contiguous(),
                                     persistent=False)                                  # [Q, 1024, 2048] ([in, out])
                self.register_buffer("dn_embc", self.dep_emb.detach().contiguous(), persistent=False)  # [Q-1, 2048, 1024]
        self.dep_in_fused = os.environ.get("MOSHI_DEP_IN_FUSED", "1") == "1"

    # ---------------------------------------------------------------- temporal transformer
    @torch.no_grad()
    def embed_tokens(self, tokens):
        """tokens [N, K] (host) -> transformer input embeddings [N, dim] on CPU (same as the frame's first op)."""
        emb = self.emb.detach().to("cpu")
        off = self.emb_off.to("cpu")
        valid = (tokens >= 0).to(emb.dtype).unsqueeze(-1)
        return (torch.nn.functional.embedding(tokens.clamp(min=0) + off, emb) * valid).sum(1)

    def temporal(self, tokens, reset, active, ctx: int, emb_in=None, use_emb=None):
        """emb_in [B, dim] / use_emb [B] bool (optional): rows with use_emb consume emb_in as the transformer input
        instead of the token embedding sum (PersonaPlex voice prompt frames are stored as input embeddings)."""
        if self.kernels:
            return self.temporal_kernels(tokens, reset, active, ctx, emb_in, use_emb)
        cfg, B, H, D, C = self.cfg, self.B, self.cfg.num_heads, self.cfg.head_dim, self.C
        valid = (tokens >= 0).to(self.dtype).unsqueeze(-1)
        x = (F.embedding(tokens.clamp(min=0) + self.emb_off, self.emb) * valid).sum(1, keepdim=True)  # [B,1,dim]
        if emb_in is not None:
            x = torch.where(use_emb.view(B, 1, 1), emb_in.view(B, 1, -1).to(x.dtype), x)
        off = torch.where(reset, torch.zeros_like(self.offset), self.offset)
        cos, sin = rope_tables(off.view(B, 1), D, cfg.max_period)          # [B,1,1,D/2] fp32
        if self.rope_half:
            cos2 = torch.cat([cos, cos], -1)                                 # [B,1,1,D] fp32
            sin2 = torch.cat([-sin, sin], -1)
        pos_k = ring_positions(off, 1, C)[:, :ctx]
        delta = off.view(B, 1) - pos_k
        ok = (pos_k >= 0) & (delta >= 0) & (delta < cfg.context)
        mask = torch.where(ok, 0.0, NEG).to(torch.float32).view(B, 1, 1, ctx)
        abl = getattr(self, "_abl", "")  # profiling ablations only
        if "simplemask" in abl:
            mask = torch.where(torch.arange(ctx, device=x.device).view(1, ctx) <= off.view(B, 1), 0.0, NEG).float().view(B, 1, 1, ctx)
        widx = ((torch.arange(B, device=x.device).view(B, 1) * H + self.hoff.view(1, H)) * C
                + (off % C).view(B, 1)).reshape(-1)
        for i, l in enumerate(self.layers):
            h = rms_f32(x, l["n1"], cfg.eps)
            q, k, v = F.linear(h, l["wqkv"]).view(B, 1, 3, H, D).permute(2, 0, 3, 1, 4)  # [B,H,1,D]
            if "norope" in abl:
                pass
            elif self.rope_half:
                # x*cos + rotate_half(x)*sin, rotate_half(x) = [x2, x1] with the sign folded into sin2
                qf, kf = q.float(), k.float()
                q = (qf * cos2 + torch.cat([qf[..., D // 2:], qf[..., :D // 2]], -1) * sin2).to(q.dtype)
                k = (kf * cos2 + torch.cat([kf[..., D // 2:], kf[..., :D // 2]], -1) * sin2).to(k.dtype)
            else:
                q = apply_rope_interleaved(q, cos, sin)
                k = apply_rope_interleaved(k, cos, sin)
            kb, vb = getattr(self, f"k{i}"), getattr(self, f"v{i}")
            if getattr(self, "_calib", None) is not None:
                self._calib.append(torch.stack([k.float().abs().amax(), v.float().abs().amax()]))
            if not getattr(self, "_skip_write", False):  # profiling only
                kb.index_copy_(0, widx, k.reshape(-1, D))
                vb.index_copy_(0, widx, v.reshape(-1, D))
            K = kb.view(B, H, C, D)[:, :, :ctx]
            V = vb.view(B, H, C, D)[:, :, :ctx]
            if "noattn" in abl:
                o = q.transpose(1, 2).reshape(B, 1, H * D)
            else:
                sc = (q @ K.transpose(-1, -2)).float() * (D ** -0.5) + mask
                o = (torch.softmax(sc, -1).to(V.dtype) @ V).transpose(1, 2).reshape(B, 1, H * D)
            if "nomlp" in abl:
                x = x + o
                continue
            x = x + F.linear(o, l["wo"])
            h = rms_f32(x, l["n2"], cfg.eps)
            gu = F.linear(h, l["win"]).view(B, 1, 2, -1)
            x = x + F.linear(F.silu(gu[..., 0, :]) * gu[..., 1, :], l["wout"])
        self.offset.copy_(torch.where(active, off + 1, self.offset))
        tout = rms_f32(x, self.out_norm, cfg.eps)              # [B,1,dim]
        return tout, F.linear(tout, self.text_linear).float()[:, 0]  # [B,32000]

    def _attn_chunks(self, B, H):
        """Row ranges for the per-layer attention kernel calls. bf16 KV: one call. FP8 KV: one call with
        MOSHI_FP8_FUSED_MASK=1 (no pinned prompt); else fixed chunks if MOSHI_ATTN_CHUNK > 0, else one call for even B
        (or B*H <= 128) and (B-1) + 1 for odd B. (The B=1 / 256-slot-bucket trigger is outside our bucket set.)"""
        if not self.fp8_kv:
            return [(0, B)]
        if self.fp8_fused_mask and not self.pin_max:
            return [(0, B)]
        if self.attn_chunk > 0:
            return [(r0, min(B, r0 + self.attn_chunk)) for r0 in range(0, B, self.attn_chunk)]
        if B % 2 == 0 or B * H <= 128:
            return [(0, B)]
        return [(0, B - 1), (B - 1, B)]

    def temporal_kernels(self, tokens, reset, active, ctx=None, emb_in=None, use_emb=None):
        """Helium step on nkilib fused decode kernels.

        Ring KV in blocks: frame f lives in slot f mod SCTX (block (f mod SCTX) // BLK, offset f % BLK) of the row's
        NBLK blocks. Each step the row's block table is rotated so that the attended window (the last context-1
        frames) is contiguous in table order, starting at offset `ofs` < BLK; the kernel's in-kernel banded mask
        (pos_ids = end, swa_start_pos_ids = start) then selects exactly moshi's RingKVCache window. The kernel places
        the current token at the table's last slot (never part of the window since SCTX >= context + BLK) and writes
        its K/V to the physical slot of frame t. Inactive rows write to uint32_max (skipped)."""
        from nkilib.core.utils.common_types import NormType
        from vllm_neuron.functional.attention.attention_decode import attention_decode
        from vllm_neuron.functional.mlp import mlp as nf_mlp

        # B = rows in THIS call (batch bucket <= self.B): rows 0..B-1 of the shared KV pool / offsets
        cfg, B, H, D = self.cfg, tokens.shape[0], self.Hl, self.cfg.head_dim   # H = heads on this rank
        BLK, NBLK, SCTX, W = self.BLK, self.NBLK, self.SCTX, cfg.context - 1
        off_all = self.offset
        off_b = off_all[:B] if B < self.B else off_all
        if self.tp > 1:
            import torch.distributed as dist
            from torch.distributed._functional_collectives import all_reduce as _ar
            allr = lambda t: _ar(t, reduceOp="sum", group=dist.group.WORLD)
        else:
            allr = lambda t: t
        dev = tokens.device
        if self.emb_zrow:
            ids = torch.where(tokens >= 0, tokens + self.emb_off, torch.full_like(tokens, self.emb_V))
            x = F.embedding(ids, self.emb).sum(1)                                        # [B,dim]
        else:
            valid = (tokens >= 0).to(self.dtype).unsqueeze(-1)
            x = (F.embedding(tokens.clamp(min=0) + self.emb_off, self.emb) * valid).sum(1)  # [B,dim]
        if emb_in is not None:
            x = torch.where(use_emb.view(B, 1), emb_in.to(x.dtype), x)
        t = torch.where(reset, torch.zeros_like(off_b), off_b)                          # frames before this one
        rows = torch.arange(B, device=dev).view(B, 1)
        hh = torch.arange(H, device=dev).view(1, H, 1)
        pin_mask = None
        if self.pin_max:
            # Pinned system prompt (reference PinnedRingKVCache, capacity C = context, n = pinned frames): frames
            # f < n live in the row's first NPB blocks (slot f) for the whole conversation; frames f >= n in the ring
            # of the other blocks (slot NPB*BLK + (f - n) mod ring). The query at t attends the n pinned frames and the
            # ring frames [max(n, t + 1 - C + n), t). Table = [pinned blocks] + [ring blocks from the window start];
            # the mask is the union of two bands; the pinned keys are re-rotated by shift = max(0, t + 1 - C) every
            # step (below, per layer) so they sit right before the oldest ring frame, as the reference.
            C, PS = cfg.context, self.pin_slots
            ring = SCTX - PS
            n = torch.where(reset, torch.zeros_like(self.pin_n[:B]), self.pin_n[:B])
            s0 = torch.maximum(n, t + 1 - C + n)                                        # oldest ring frame
            rs = torch.remainder(s0 - n, ring)
            ofs = rs % BLK
            nwin = torch.clamp(t - s0, min=0)                                           # prior ring frames
            nb = NBLK
            nbw = nb - self.NPB
            jw = torch.arange(nbw, device=dev).view(1, nbw)
            wblocks = rows * NBLK + self.NPB + (rs.view(B, 1) // BLK + jw) % (ring // BLK)
            pblocks = rows * NBLK + torch.arange(self.NPB, device=dev).view(1, -1)
            blocks = torch.cat([pblocks.expand(B, -1), wblocks], 1)
            table = (blocks.view(B, 1, nb) * H + hh).to(torch.int32)
            win_lo = (PS + ofs).to(torch.float32)
            win_hi = (PS + ofs + nwin).to(torch.float32)
            pin_hi = torch.minimum(n, t).to(torch.float32)                              # during the prompt: < t
            wslot_f = torch.where(t < n, t, PS + torch.remainder(t - n, ring))
            wblk = rows.view(B) * NBLK + wslot_f // BLK
            wslot = wslot_f
            shift = torch.clamp(t + 1 - C, min=0)
            pin_mask = (pin_hi, win_lo, win_hi, n, shift)
            end = win_hi
        else:
            s0 = torch.clamp(t - W, min=0)                                              # oldest attended frame
            start_blk = (s0 % SCTX) // BLK
            ofs = s0 % BLK
            end = ofs + (t - s0)
            # Context bucket (ctx < SCTX slots): the window [ofs, end] of every row fits in the first nb table
            # entries (caller guarantees max(end) + 1 < ctx, i.e. ctx >= fill + BLK + 1); the kernel then reads only
            # nb blocks instead of NBLK. The current token goes to the bucket's last slot, never inside the window.
            nb = NBLK if (ctx is None or ctx >= SCTX) else ctx // BLK
            j = torch.arange(nb, device=dev).view(1, nb)
            blocks = rows * NBLK + (start_blk.view(B, 1) + j) % NBLK                    # [B,nb] pool block ids
            table = (blocks.view(B, 1, nb) * H + hh).to(torch.int32)                    # [B,H,nb] head-inner
            wslot = t % SCTX
            wblk = rows.view(B) * NBLK + wslot // BLK
        widx = ((wblk.view(B, 1) * H + hh.view(1, H)) * BLK + (wslot % BLK).view(B, 1))  # [B,H]
        # inactive rows: -1 in int32 == 0xFFFFFFFF as uint32 -> the kernel skips the write
        widx = torch.where(active.view(B, 1), widx.to(torch.int32), torch.full_like(widx, -1, dtype=torch.int32))
        widx = widx.view(B, H, 1).to(torch.uint32)
        pos_ids = end.view(B, 1).to(torch.float32)
        swa_start = ofs.view(B, 1).to(torch.float32)

        cos, sin = rope_tables(t.view(B, 1), D, cfg.max_period)                         # [B,1,1,D/2]
        cos = cos.view(B, 1, D // 2).permute(2, 0, 1).contiguous().to(self.dtype)       # [D/2,B,1]
        sin = sin.view(B, 1, D // 2).permute(2, 0, 1).contiguous().to(self.dtype)
        x = x.view(B, 1, -1)
        chunk_masks = {}
        if pin_mask is not None:
            from vllm_neuron.functional.attention.attention_decode_mask import gen_attention_decode_mask
            pin_hi, win_lo, win_hi, n_pin, shift = pin_mask
            for r0, r1 in self._attn_chunks(B, H):
                bc = r1 - r0
                kw_ = dict(bs=bc, q_head=self.Hq_local if hasattr(self, "Hq_local") else H, s_active=1,
                           s_prior=nb * BLK, block_len=BLK)
                m_pin = gen_attention_decode_mask(pos_ids=pin_hi[r0:r1].view(1, bc),
                                                  start_pos=torch.zeros(1, bc, device=dev), **kw_)
                m_win = gen_attention_decode_mask(pos_ids=win_hi[r0:r1].view(1, bc),
                                                  start_pos=win_lo[r0:r1].view(1, bc), **kw_)
                chunk_masks[(r0, r1)] = torch.maximum(m_pin, m_win)
            # rotation of the pinned keys by shift (rotate-half layout, fp32)
            pcos, psin = rope_tables(shift.view(B, 1), D, cfg.max_period)              # [B,1,1,D/2]
            pcos = pcos.view(B, 1, 1, D // 2)
            psin = psin.view(B, 1, 1, D // 2)
            pcos5 = pcos.view(B, 1, 1, 1, D // 2)
            psin5 = psin.view(B, 1, 1, 1, D // 2)
            pblk_ids = (rows * NBLK + torch.arange(self.NPB, device=dev).view(1, -1)).reshape(-1)   # [B*NPB]
        abl = getattr(self, "_abl", "")  # profiling ablations only
        for i, l in enumerate(self.layers):
            if pin_mask is not None and "norot" not in getattr(self, "_abl", ""):
                # re-rotate the pinned prompt keys by shift and write them back as whole KV blocks (index_copy on the
                # pool's leading block dim; slots >= n are never attended, so the whole pinned region is written)
                pk = getattr(self, f"pk{i}")[:B].float()                                # [B,NPB,H,BLK,D]
                a1, a2 = pk[..., :D // 2], pk[..., D // 2:]
                rot = torch.cat([a1 * pcos5 - a2 * psin5, a2 * pcos5 + a1 * psin5], -1)
                kb_ = getattr(self, f"k{i}")
                if self.fp8_kv:
                    rot = rot * self.kv_scales[i][0]
                rb = rot.to(kb_.dtype).view(B * self.NPB, H, BLK, D)
                if self.fp8_packed:   # [.., BLK, D] -> packed [.., BLK/2, D, 2]
                    rb = rb.view(B * self.NPB, H, BLK // 2, 2, D).transpose(-1, -2)
                kb_.index_copy_(0, pblk_ids, rb.contiguous())
            if "noattn" in abl:
                a = x
            else:
              # The kernel folds the KV heads into its batch (bs = B*heads). With FP8 KV vllm-neuron pre-generates
              # the mask for the unfolded (B, heads) shape; on LNC2 its block layout differs from the kernel's for
              # odd B with B*heads >= 128 (also B=1 at a 256-slot bucket), and every row is wrong. Split odd B into
              # (B-1) + 1, or MOSHI_FP8_FUSED_MASK=1. The KV pool and block tables are shared, so chunks are exact.
              parts = []
              for r0, r1 in self._attn_chunks(B, H):
                  parts.append(attention_decode(
                      X=x[r0:r1], X_hidden_dim_actual=cfg.dim, rmsnorm_X_enabled=True, rmsnorm_X_eps=cfg.eps,
                      rmsnorm_X_gamma=l["n1"], W_qkv=l["wqkv"], bias_qkv=None,
                      cos=cos[:, r0:r1].contiguous(), sin=sin[:, r0:r1].contiguous(), rope_contiguous_layout=True,
                      K_cache_transposed=False, active_blocks_table=table[r0:r1].contiguous(),
                      K_cache=getattr(self, f"k{i}"), V_cache=getattr(self, f"v{i}"),
                      softmax_scale=D ** -0.5 / (self.kv_scales[i][0] if self.fp8_kv else 1.0), sink=None,
                      **(dict(attention_mask=chunk_masks[(r0, r1)], pos_ids=None, swa_start_pos_ids=None)
                         if pin_mask is not None else
                         dict(pos_ids=pos_ids[r0:r1].contiguous(), swa_start_pos_ids=swa_start[r0:r1].contiguous())),
                      update_cache=True, kv_cache_update_idx=widx[r0:r1].contiguous(),
                      k_scale=getattr(self, f"ks{i}") if self.fp8_kv else None,
                      v_scale=getattr(self, f"vs{i}") if self.fp8_kv else None,
                      **(dict(fp8_packed=True) if self.fp8_packed else {}),
                      **(dict(fp8_fused_mask_allowed=True) if (self.fp8_fused_mask and pin_mask is None) else {}),
                      W_out=l["wo"], bias_out=None, transposed_out=False, out_in_sb=False))
              a = parts[0] if len(parts) == 1 else torch.cat([p.view(-1, cfg.dim) for p in parts], 0)
              a = allr(a)
            if "nomlp" in abl:
                x = x + a.view(B, 1, -1)
                continue
            if self.mlp_mode == "direct":
                xr = x.view(B, -1) + a.view(B, -1)
                m = self._wmlp[2](
                    hidden_tensor=xr.view(1, B, -1), gate_proj_weights_tensor=l["wg"], up_proj_weights_tensor=l["wu"],
                    down_proj_weights_tensor=l["wd"], normalization_weights_tensor=l["n2"],
                    normalization_type=NormType.RMS_NORM, eps=cfg.eps, activation_fn=self._act,
                    use_tkg_gate_up_proj_column_tiling=self.mlp_ct, use_tkg_down_proj_column_tiling=self.mlp_ct,
                    mode=self._mode)
                m = m[0] if isinstance(m, (tuple, list)) else m
                x = (xr + m.view(B, -1)).view(B, 1, -1)
            elif self.fp8_mlp:
                x = x + a.view(B, 1, -1)
                h = rms_f32(x, l["n2"].view(-1), cfg.eps)
                G = self.fp8_group
                L8 = (lambda z, q, sc: lin8g(z, q, sc, self.dtype, G)) if G else (lambda z, q, sc: lin8(z, q, sc, self.dtype))
                gt = L8(h, l["gq"], l["gs"])
                ut = L8(h, l["uq"], l["us"])
                mid = F.silu(gt) * ut
                x = x + (L8(mid, l["dq"], l["ds"]) if self.fp8_down else F.linear(mid, l["wd"]))
            elif self.torch_mlp:
                x = x + a.view(B, 1, -1)
                h = rms_f32(x, l["n2"].view(-1), cfg.eps)
                if self.mlp_xw:
                    m = (F.silu(h @ l["wg"]) * (h @ l["wu"])) @ l["wd"]
                else:
                    m = F.linear(F.silu(F.linear(h, l["wg"].t())) * F.linear(h, l["wu"].t()), l["wd"].t())
                x = x + allr(m)
            else:
                m, x = nf_mlp(a.view(B, -1), l["wg"], l["wu"], l["wd"], eps=cfg.eps, ln_w=l["n2"],
                              norm_type=NormType.RMS_NORM, fused_add_tensor=x.view(B, -1), store_fused_add_result=True)
                x = (x + m).view(B, 1, -1)
        new_off = torch.where(active, t + 1, off_b)
        if B < self.B:
            new_off = torch.cat([new_off, off_all[B:]])
        self.offset.copy_(new_off)
        tout = rms_f32(x, self.out_norm, cfg.eps)
        return tout, F.linear(tout, self.text_linear).float()[:, 0]

    def depformer_nki(self, tout, text, gumbel_audio, temp, top_k, force_audio=None, use_force=None):
        """Depformer with one NKI launch per step (6 layers); per-step K/V of earlier steps passed in [6,B,8,1024]."""
        cfg, B = self.cfg, tout.shape[0]
        Q, dd, NL = cfg.dep_q, cfg.dep_dim, cfg.dep_layers
        tout = tout[:, 0]
        din = F.linear(tout, self.dep_in.view(-1, self.dep_in.shape[-1])).view(B, Q, -1)
        prev = self._lookup(self.dep_text_emb, text)
        NS = max(Q, int(os.environ.get("MOSHI_DEP_STEPS", str(Q))))   # PersonaPlex perf proxy (see depformer())
        NS = min(NS, int(os.environ.get("MOSHI_DEP_RUN", str(NS))))
        if getattr(self, "dep_fused", False) and (gumbel_audio.shape[-1] == 1 or temp <= 0):
            tk = top_k                        # exact top-k (ceil(k/8) 8-wide rounds, surplus dropped)
            uu = gumbel_audio[:, :, 0].float() if gumbel_audio.shape[-1] == 1 else \
                torch.zeros(B, Q, device=tout.device)                               # [B, Q] uniforms (greedy: unused)
            if NS > Q:
                uu = torch.cat([uu, uu[:, :NS - Q]], 1)
            force = None
            if force_audio is not None and os.environ.get("MOSHI_DEP_FUSED_TF", "0") == "1":
                # validation only (teacher forcing): feed the forced codes into the next steps, return debug logits
                force = force_audio.to(torch.int32).contiguous()
            if self._dep_all_split is not None and force is None:
                res = self._dep_all_split[2](
                    din.transpose(0, 1).contiguous(), prev.to(self.dtype).contiguous(), uu[:, :NS].contiguous(),
                    self.dn_wqkv, self.dn_wo, self.dn_wg, self.dn_wu, self.dn_wd, self.dn_n1, self.dn_n2,
                    self.dn_headT, self.dn_embc, NS, Q, float(max(temp, 0.0)), int(tk), cfg.eps, 1)
            else:
                res = self._dep_all[self._dep_grid](
                    din.transpose(0, 1).contiguous(), prev.to(self.dtype).contiguous(), uu[:, :NS].contiguous(),
                    self.dn_wqkv, self.dn_wo, self.dn_wg, self.dn_wu, self.dn_wd, self.dn_n1, self.dn_n2,
                    self.dn_headT, self.dn_embc, NS, Q, float(max(temp, 0.0)), int(tk), cfg.eps, 3,
                    1 if force is not None else 0, force)
            if force is not None:
                codes, lgo = res
                return codes.long()[:, :Q], lgo.transpose(0, 1)[:, :Q].float()
            codes = res.long()
            out = codes[:, :Q]
            if NS > Q:
                extra = codes[:, Q:].sum(1)
                out = torch.cat([out[:, :-1], (out[:, -1] + (extra < 0).long()).view(B, 1)], 1)
            if force_audio is not None:
                # forced rows take the forced code; their depformer chain does not see it (serving forces audio only
                # during the prompt, which runs through the batched prefill)
                out = torch.where(use_force.view(B, 1), force_audio, out)
            return out, None
        kc = torch.zeros(NL, B, NS, dd, dtype=self.dtype, device=tout.device)
        vc = torch.zeros(NL, B, NS, dd, dtype=self.dtype, device=tout.device)
        codes, logits_all = [], []
        extra = None
        k = self._dep_k[self._dep_grid]
        # MOSHI_DEP_KV_STACK=1: keep this frame's per-step K/V as a list and pass the kernel a cache built only from
        # the steps so far (torch.stack of s_ tensors, [6, B, s_, 1024]) instead of rewriting the whole [6, B, NS, 1024]
        # cache twice per step with torch.cat; the kernel reads positions 0..s_-1 only.
        kv_stack = os.environ.get("MOSHI_DEP_KV_STACK", "0") == "1"
        ks_, vs_ = [], []
        for s_ in range(NS):
            s = s_ % Q
            x = (din[:, s] + prev).to(self.dtype).contiguous()
            if kv_stack:
                if s_ == 0:
                    kc_s, vc_s = kc[:, :, :1], vc[:, :, :1]
                else:
                    kc_s, vc_s = torch.stack(ks_, 2), torch.stack(vs_, 2)
            else:
                kc_s, vc_s = kc, vc
            if self._dep_rs:
                y, kn, vn = k(x, kc_s, vc_s, self.dn_wqkv[s], self.dn_wo[s], self.dn_wg[s], self.dn_wu[s],
                              self.dn_wd[s], self.dn_n1, self.dn_n2, s_, cfg.eps, 3)
            else:
                y, kn, vn = k(x, kc_s, vc_s, self.dn_wqkv[s], self.dn_wo[s], self.dn_wg[s], self.dn_wu[s],
                              self.dn_wd[s], self.dn_n1, self.dn_n2, s_, cfg.eps, 7 if _FASTPV else 4, self._dep_split)
            if s_ + 1 < NS:
                if kv_stack:
                    ks_.append(kn); vs_.append(vn)
                else:
                    kc = torch.cat([kc[:, :, :s_], kn.unsqueeze(2), kc[:, :, s_ + 1:]], 2)
                    vc = torch.cat([vc[:, :, :s_], vn.unsqueeze(2), vc[:, :, s_ + 1:]], 2)
            lg = F.linear(y, self.dep_heads[s]).float()
            c = sample(lg, gumbel_audio[:, s], temp, top_k)
            if s_ < Q:
                logits_all.append(lg)
                if force_audio is not None:
                    c = torch.where(use_force, force_audio[:, s], c)
                codes.append(c)
            else:
                extra = c if extra is None else extra + c
            if s_ + 1 < NS:
                prev = self._lookup(self.dep_emb[min(s, Q - 2)], c)
        if extra is not None:
            codes[-1] = codes[-1] + (extra < 0).to(codes[-1].dtype)
        return torch.stack(codes, 1), torch.stack(logits_all, 1)

    # ---------------------------------------------------------------- depformer
    def _lookup(self, table, idx):
        if self.onehot_emb:
            oh = (torch.arange(table.shape[0], device=idx.device).view(1, -1) == idx.view(-1, 1)).to(table.dtype)
            return oh @ table
        return F.embedding(idx, table)

    def depformer(self, tout, text, gumbel_audio, temp: float, top_k: int, force_audio=None, use_force=None):
        cfg, B = self.cfg, tout.shape[0]
        if 0 < self.dep_nki_minb <= B and hasattr(self, "_dep_k"):
            return self.depformer_nki(tout, text, gumbel_audio, temp, top_k, force_audio, use_force)
        Hd, Dd = cfg.dep_heads, cfg.dep_dim // cfg.dep_heads
        tout = tout[:, 0]                                      # [B,4096]
        ks, vs = [[] for _ in self.dep_layers], [[] for _ in self.dep_layers]
        prev = self._lookup(self.dep_text_emb, text)           # [B,1024]
        codes, logits_all = [], []
        if self.dep_in_fused:
            # all 8 per-step input projections read the same transformer output: one [8*1024, 4096] matmul
            din = F.linear(tout, self.dep_in.view(-1, self.dep_in.shape[-1])).view(B, cfg.dep_q, -1)
        # MOSHI_DEP_STEPS=16: PersonaPlex-shaped PERF PROXY (PersonaPlex dep_q=16: 8 agent + 8 user codebooks predicted,
        # only the first 8 vocoded; its loader copies weights 0..7 -> 8..15). Steps >= dep_q reuse weight set s % dep_q
        # and are discarded -- cost matches PersonaPlex, outputs beyond step dep_q are not meaningful.
        NS = max(cfg.dep_q, int(os.environ.get("MOSHI_DEP_STEPS", str(cfg.dep_q))))
        # MOSHI_DEP_RUN=N (<= NS): only the first N depformer steps are computed. For PersonaPlex (16 steps: 8 agent +
        # 8 user codebooks) N=8 skips the user-stream predictions -- at inference the user codes are always provided
        # by the encoder (the reference overwrites them via `provided`), so steps 8..15 only feed their own successors
        # and never reach any output. Steps 0..7 are unchanged (causal: step s attends to steps <= s).
        NS = min(NS, int(os.environ.get("MOSHI_DEP_RUN", str(NS))))
        extra = None
        for s_ in range(NS):
            s = s_ % cfg.dep_q
            x = ((din[:, s] if self.dep_in_fused else F.linear(tout, self.dep_in[s])) + prev).view(B, 1, -1)
            for i, l in enumerate(self.dep_layers):
                h = rms_f32(x, l["n1"], cfg.eps)
                q, k, v = F.linear(h, l["wqkv"][s]).view(B, 1, 3, Hd, Dd).permute(2, 0, 3, 1, 4)
                ks[i].append(k)
                vs[i].append(v)
                K = torch.cat(ks[i], 2) if s_ else k
                V = torch.cat(vs[i], 2) if s_ else v
                sc = (q @ K.transpose(-1, -2)).float() * (Dd ** -0.5)
                o = (torch.softmax(sc, -1).to(V.dtype) @ V).transpose(1, 2).reshape(B, 1, -1)
                x = x + F.linear(o, l["wo"][s])
                h = rms_f32(x, l["n2"], cfg.eps)
                gu = F.linear(h, l["win"][s]).view(B, 1, 2, -1)
                x = x + F.linear(F.silu(gu[..., 0, :]) * gu[..., 1, :], l["wout"][s])
            lg = F.linear(x[:, 0], self.dep_heads[s]).float()  # [B,2048]
            c = sample(lg, gumbel_audio[:, s], temp, top_k)
            if s_ >= cfg.dep_q:
                extra = c if extra is None else extra + c
            if s_ < cfg.dep_q:
                logits_all.append(lg)
                if force_audio is not None:
                    c = torch.where(use_force, force_audio[:, s], c)
                codes.append(c)
            if s_ + 1 < NS:
                prev = self._lookup(self.dep_emb[min(s, cfg.dep_q - 2)], c)
        if extra is not None:
            # keep the proxy steps live (codes >= 0, so this adds 0, but the compiler cannot prove it)
            codes[-1] = codes[-1] + (extra < 0).to(codes[-1].dtype)
        return torch.stack(codes, 1), torch.stack(logits_all, 1)


class MoshiEncFrame(nn.Module):
    """Mimi encode + LM frame in ONE graph (MOSHI_FUSE_ENC=1): removes the encoder d2h, the host round trip and a
    launch per step. User codebook 0 has acoustic delay 0, so the frame consumes this step's freshly encoded cb0;
    cb1..7 (delay 1) come from the previous step's codes, which the host ring already holds. The host passes the
    token frame built from last step's state with a mask `use_cb0` marking rows whose user-cb0 slot (column 9) must
    be replaced by the code encoded here; the fresh codes are returned so the host ring stays authoritative."""

    def __init__(self, enc, frame):
        super().__init__()
        self.enc, self.frame = enc, frame

    def forward(self, pcm, mreset, tokens, use_cb0, reset, active, gt, ga, ft, fa, uf):
        codes = self.enc(pcm, mreset, active)                       # [B,8]
        tok = tokens.clone()
        tok[:, 9] = torch.where(use_cb0, codes[:, 0], tokens[:, 9])
        out = self.frame(tok, reset, active, gt, ga, ft, fa, uf)
        return out, codes


class MoshiFrame(nn.Module):
    """The compiled unit: one 80 ms LM step for all B rows. Static config: ctx bucket, sampling, debug outputs."""

    def __init__(self, lm: MoshiLM, ctx: int, temp_text=0.7, top_k_text=25, temp=0.8, top_k=250, debug=False):
        super().__init__()
        self.lm, self.ctx, self.debug = lm, ctx, debug
        self.tt, self.kt, self.ta, self.ka = float(temp_text), int(top_k_text), float(temp), int(top_k)

    def forward(self, tokens, reset, active, gumbel_text, gumbel_audio, force_text, force_audio, use_force,
                emb_in=None, use_emb=None):
        tout, tl = self.lm.temporal(tokens, reset, active, self.ctx, emb_in, use_emb)
        text = sample(tl, gumbel_text, self.tt, self.kt)
        text = torch.where(use_force, force_text, text)
        lm = self.lm
        B = tout.shape[0]
        if lm.tp > 1 and lm.dep_shard and B % lm.tp == 0 and B >= lm.tp and not self.debug:
            # row-shard the latency-bound depformer chain across TP ranks (rows r*B/tp .. (r+1)*B/tp), then
            # all-gather the sampled codes inside the graph. The text token is computed identically on every rank.
            import torch.distributed as dist
            from torch.distributed._functional_collectives import all_gather_tensor
            bl = B // lm.tp
            r0 = lm.tp_rank * bl
            sl = slice(r0, r0 + bl)
            a_l, _ = lm.depformer(tout[sl], text[sl], gumbel_audio[sl], self.ta, self.ka,
                                  force_audio[sl], use_force[sl])
            audio = all_gather_tensor(a_l.contiguous(), gather_dim=0, group=dist.group.WORLD)
            al = None
        else:
            audio, al = lm.depformer(tout, text, gumbel_audio, self.ta, self.ka, force_audio, use_force)
        out = torch.cat([text.view(-1, 1), audio], 1)
        if self.debug:
            return out, tl, al, tout[:, 0].float()
        return out


class LMGenHost:
    """Host port of moshi `LMGen._step` bookkeeping (token ring with delays) for B rows.

    step(user_codes [B,8]) -> input tokens [B,17] for the device frame; then commit(out [B,9]) -> output frame
    [B,9] in the de-delayed layout the Mimi decoder consumes, or None while offset <= max_delay."""

    def __init__(self, B, cfg: LMConfig = LMConfig()):
        self.B, self.cfg = B, cfg
        self.K = cfg.num_codebooks
        self.delays = torch.tensor(cfg.delays, dtype=torch.long)
        self.max_delay = int(self.delays.max())
        self.CT = self.max_delay + 2
        self.initial = torch.tensor([cfg.text_card] + [cfg.card] * cfg.n_q, dtype=torch.long)
        self.cache = torch.full((B, self.K, self.CT), -2, dtype=torch.long)
        self.offsets = torch.zeros(B, dtype=torch.long)

    def reset(self, rows):
        m = torch.zeros(self.B, dtype=torch.bool)
        m[list(rows)] = True
        self.cache = torch.where(m.view(-1, 1, 1), torch.full_like(self.cache, -2), self.cache)
        self.offsets = torch.where(m, torch.zeros_like(self.offsets), self.offsets)

    def inputs(self, user_codes, active=None, dry=False):
        """dry=True: compute the input frame without writing user_codes into the ring (fused-encoder path, where
        user cb0 comes from the device and cb1..7 at this step were written by the previous step)."""
        cfg, B, CT = self.cfg, self.B, self.CT
        active = torch.ones(B, dtype=torch.bool) if active is None else active
        d_user = self.delays[cfg.dep_q + 1:]
        wp = (self.offsets.view(B, 1) + d_user.view(1, -1)) % CT                  # [B,8]
        if dry:
            is_init = (self.offsets.view(B, 1) <= self.delays.view(1, -1)) | ~active.view(B, 1)
            pos = (self.offsets % CT).view(B, 1, 1).expand(B, self.K, 1)
            inp = self.cache.gather(2, pos).squeeze(-1)
            return torch.where(is_init, self.initial.view(1, -1), inp)
        self.cache = self.cache.clone()
        sub = self.cache[:, cfg.dep_q + 1:]                                        # view [B,8,CT]
        old = sub.gather(2, wp.unsqueeze(-1)).squeeze(-1)
        sub.scatter_(2, wp.unsqueeze(-1), torch.where(active.view(B, 1), user_codes.long(), old).unsqueeze(-1))
        is_init = (self.offsets.view(B, 1) <= self.delays.view(1, -1)) | ~active.view(B, 1)
        pos = (self.offsets % CT).view(B, 1, 1).expand(B, self.K, 1)
        inp = self.cache.gather(2, pos).squeeze(-1)
        return torch.where(is_init, self.initial.view(1, -1), inp)

    def commit(self, out, active=None):
        cfg, B, CT = self.cfg, self.B, self.CT
        active = torch.ones(B, dtype=torch.bool) if active is None else active
        self.offsets = torch.where(active, self.offsets + 1, self.offsets)
        pos = (self.offsets % CT).view(B, 1, 1)
        self.cache = self.cache.clone()
        gen = self.cache[:, :cfg.dep_q + 1]
        old = gen.gather(2, pos.expand(B, cfg.dep_q + 1, 1)).squeeze(-1)
        gen.scatter_(2, pos.expand(B, cfg.dep_q + 1, 1),
                     torch.where(active.view(B, 1), out.long(), old).unsqueeze(-1))
        gd = self.delays[:cfg.dep_q + 1]
        idx = (self.offsets.view(B, 1) - self.max_delay + gd.view(1, -1)) % CT
        res = self.cache.gather(2, idx.unsqueeze(-1)).squeeze(-1)                 # [B,9]
        ready = (self.offsets > self.max_delay) & active
        return res, ready


class MoshiPrefill(nn.Module):
    """Batched prompt prefill for ONE row (PersonaPlex system prompt): runs the P_MAX-step prompt (input embeddings
    [P_MAX, dim], valid count n) through the 32 Helium layers in one pass -- causal attention among the prompt
    frames only (the row is fresh) -- and writes each frame's K/V into the row's KV ring blocks at slots 0..n-1
    exactly where the decode kernel would have written them (frame f -> slot f % SCTX). Text head / depformer are
    skipped (all prompt outputs are forced). Same math as stepping the prompt through MoshiFrame (bf16 rounding of
    the attention partial sums differs). Kernel KV layout only (MOSHI_KERNELS=1), bf16 or FP8 KV, TP-aware."""

    def __init__(self, lm: "MoshiLM", p_max: int):
        super().__init__()
        self.lm, self.p_max = lm, int(p_max)

    def forward(self, emb, n, row):
        lm, cfg = self.lm, self.lm.cfg
        H, D, P = lm.Hl, cfg.head_dim, self.p_max
        BLK, NBLK = lm.BLK, lm.NBLK
        dev = emb.device
        if lm.tp > 1:
            import torch.distributed as dist
            from torch.distributed._functional_collectives import all_reduce as _ar
            allr = lambda t: _ar(t, reduceOp="sum", group=dist.group.WORLD)
        else:
            allr = lambda t: t
        pos = torch.arange(P, device=dev)
        valid = pos < n                                                     # [P]
        x = emb.to(lm.dtype).view(1, P, -1)
        cos, sin = rope_tables(pos.view(1, P), D, cfg.max_period)           # [1,1,P,D/2]
        cos2 = torch.cat([cos, cos], -1)
        sin2 = torch.cat([-sin, sin], -1)
        causal = (pos.view(P, 1) >= pos.view(1, P)) & valid.view(1, P)
        mask = torch.where(causal, 0.0, NEG).float().view(1, 1, P, P)
        # destination slots of frame f in the row's pool blocks (head-inner [blocks*H + h, BLK, D] layout)
        blk = row * NBLK + pos // BLK                                        # [P]
        off_in = pos % BLK
        for i, l in enumerate(lm.layers):
            h = rms_f32(x, l["n1"].view(-1), cfg.eps)
            qkv = h @ l["wqkv"]                                              # [1,P,3*H*D] (kernel layout [in,out])
            q, k, v = qkv.view(1, P, 3, H, D).permute(2, 0, 3, 1, 4)         # [1,H,P,D]
            qf, kf = q.float(), k.float()
            q = (qf * cos2 + torch.cat([qf[..., D // 2:], qf[..., :D // 2]], -1) * sin2).to(q.dtype)
            k = (kf * cos2 + torch.cat([kf[..., D // 2:], kf[..., :D // 2]], -1) * sin2).to(k.dtype)
            sc = (q @ k.transpose(-1, -2)).float() * (D ** -0.5) + mask
            o = (torch.softmax(sc, -1).to(v.dtype) @ v).transpose(1, 2).reshape(1, P, H * D)
            kb, vb = getattr(lm, f"k{i}"), getattr(lm, f"v{i}")
            kw, vw = k[0].transpose(0, 1), v[0].transpose(0, 1)              # [P,H,D]
            if lm.fp8_kv:
                ks, vs = lm.kv_scales[i]
                kw = (kw.float() * ks).to(kb.dtype)
                vw = (vw.float() * vs).to(vb.dtype)
            else:
                kw, vw = kw.to(kb.dtype), vw.to(vb.dtype)
            # write only valid frames: invalid ones go to their (unused) slot too but are masked/overwritten later;
            # to keep the ring clean they are written with the slot's current content
            # buffer [B*NBLK, H, BLK, D]: frame f of this row -> [row*NBLK + f//BLK, h, f%BLK]
            hh = torch.arange(H, device=dev).view(1, H).expand(P, H)
            bb = blk.view(P, 1).expand(P, H)
            oo = off_in.view(P, 1).expand(P, H)
            m3 = valid.view(P, 1, 1)
            if lm.pin_max:
                pk = getattr(lm, f"pk{i}")                                     # [B,NPB,H,BLK,D]
                PSl = lm.pin_slots
                kk = k[0]                                                       # [H,P,D] rotated at 0..P-1
                kk = kk[:, :PSl] if P >= PSl else torch.cat([kk, torch.zeros(H, PSl - P, D, dtype=kk.dtype, device=dev)], 1)
                kk = torch.where((torch.arange(PSl, device=dev) < n).view(1, PSl, 1), kk, torch.zeros_like(kk))
                blk5 = kk.view(H, lm.NPB, BLK, D).transpose(0, 1).to(pk.dtype)  # [NPB,H,BLK,D]
                ri = (row.view(1) if torch.is_tensor(row) else torch.tensor([int(row)], device=dev))
                pk.index_copy_(0, ri, blk5.unsqueeze(0))
            if lm.fp8_packed:
                # packed K [blocks, H, BLK/2, D, 2]: the prompt frames 0..P-1 of the (fresh) row fill pairs from
                # slot 0, so write whole pairs (P_MAX even): pair j = frames (2j, 2j+1); frames >= n zeroed (never
                # attended: outside the mask)
                kz = torch.where(m3, kw, torch.zeros_like(kw))                  # [P,H,D]
                pairs = kz.view(P // 2, 2, H, D).permute(0, 2, 3, 1)             # [P/2,H,D,2]
                pb = blk.view(P // 2, 2)[:, 0].view(-1, 1).expand(P // 2, H)
                po = (off_in.view(P // 2, 2)[:, 0] // 2).view(-1, 1).expand(P // 2, H)
                ph = torch.arange(H, device=dev).view(1, H).expand(P // 2, H)
                kb.index_put_((pb, ph, po), pairs)
            else:
                kb.index_put_((bb, hh, oo), torch.where(m3, kw, kb[bb, hh, oo]))
            vb.index_put_((bb, hh, oo), torch.where(m3, vw, vb[bb, hh, oo]))
            wo = l["wo"]
            if lm.fp8_kv:
                wo = (wo.float() * lm.kv_scales[i][1]).to(wo.dtype)          # undo the folded 1/vs (V not scaled here)
            a = allr(o @ wo)
            x = x + a
            h2 = rms_f32(x, l["n2"].view(-1), cfg.eps)
            if lm.mlp_xw:
                m = (F.silu(h2 @ l["wg"]) * (h2 @ l["wu"])) @ l["wd"]
            else:
                m = F.linear(F.silu(F.linear(h2, l["wg"].t())) * F.linear(h2, l["wu"].t()), l["wd"].t())
            x = x + allr(m)
        return x[0, 0, :1].float()   # tiny output (keeps the graph live)
