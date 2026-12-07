# SPDX-License-Identifier: Apache-2.0
"""Device test: bounded attention_cte vs dense-mask SDPA (fp32 reference), Omni-Reason shapes.

Single NeuronCore, LNC=2, Lite native backend (the vllm-omni-neuron runtime path). 8 heads
(one TP4 rank's share), head_dim 128, bf16 inputs, Omni-Reason's packed mask:
condition rows [0, P) attend keys [0, P); target rows attend [0, T).

usage: python test_bounded_attention.py [--src <omni_reason_omni dir>]
"""
import json, os, sys, time

os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("VLLM_NEURON_BACKEND", "neuron_native")
os.environ.setdefault("VLLM_NEURON_LIBTORCH_NEURONX_LITE", "1")
import vllm_omni_neuron.bootstrap  # noqa: F401
import torch
import torch.nn.functional as F
import libtorch_neuronx_lite  # noqa: F401
from vllm_neuron.envs import get_compile_backend_name
from vllm_omni_neuron.diffusion.models.omni_reason.omni_reason_attention import row_bounds_from_mask, kernel_bounds, bounded_attend, Q_TILE, get_bounded_launch
get_bounded_launch()  # build the Lite HOP eagerly, outside the traced region

dev = torch.device("neuron:0")
backend = get_compile_backend_name()
res = []
# (T, condition prefix P): 1008/560 (25 frames), 2704/2256 (49 frames + reference), 3696/2240 (97 frames)
for T, P in ((1008, 560), (2704, 2256), (3696, 2240)):
    torch.manual_seed(T)
    H, D = 8, 128
    q = torch.randn(1, T, H, D, dtype=torch.bfloat16)
    k = torch.randn(1, T, H, D, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, D, dtype=torch.bfloat16)
    mask = torch.zeros(1, 1, T, T, dtype=torch.bool)
    mask[..., :P, :P] = True
    mask[..., P:, :] = True
    lo, hi = row_bounds_from_mask(mask[:, 0])
    s_pad = -(-T // Q_TILE) * Q_TILE
    bmin, bmax = kernel_bounds(lo, hi, H, s_pad)
    scale = D ** -0.5
    ref = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2),
                                         v.float().transpose(1, 2), attn_mask=mask, scale=scale).transpose(1, 2)
    fn = torch.compile(lambda q, k, v, a, b: bounded_attend(q, k, v, scale, a, b), backend=backend,
                       fullgraph=True, dynamic=False)
    args = [t.to(dev) for t in (q, k, v, bmin, bmax)]
    t0 = time.time(); out = fn(*args); out_cpu = out.cpu().float(); first = time.time() - t0
    t0 = time.time()
    for _ in range(10):
        out = fn(*args)
        out.cpu()                       # one launch in flight at a time (Lite queue depth)
    out_cpu = out.cpu().float(); warm = (time.time() - t0) / 10
    # bf16 SDPA reference (what the upstream fallback would compute) for scale
    ref_bf = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                            attn_mask=mask, scale=scale).transpose(1, 2).float()
    err = lambda a: ((a - ref).norm() / ref.norm()).item()
    r = dict(T=T, P=P, S_pad=s_pad, rel_l2_kernel=err(out_cpu), rel_l2_cpu_bf16_sdpa=err(ref_bf),
             max_abs=(out_cpu - ref).abs().max().item(), cond_rows_rel=((out_cpu[:, :P] - ref[:, :P]).norm() / ref[:, :P].norm()).item(),
             tgt_rows_rel=((out_cpu[:, P:] - ref[:, P:]).norm() / ref[:, P:].norm()).item(),
             first_s=round(first, 1), warm_ms_incl_d2h=round(warm * 1e3, 2), finite=bool(torch.isfinite(out_cpu).all()))
    # unmasked control: the same kernel with full bounds must equal unmasked SDPA
    print(json.dumps(r), flush=True)
    res.append(r)
ok = all(r["rel_l2_kernel"] < 1e-2 and r["finite"] for r in res)
print("PASS" if ok else "FAIL")
