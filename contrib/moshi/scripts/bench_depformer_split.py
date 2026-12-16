"""Hardware: the whole 8-step depformer chain per frame for B rows, three variants:
  fused   -- depformer_all (one NKI launch, MOSHI_DEP_FUSED=1, the published default)
  perstep -- depformer_step per step + torch glue (MOSHI_DEP_NKI_MINB=1)
  split   -- depformer_step_rs per step + torch glue (MOSHI_DEP_SPLIT=1, LNC=2 core-pair split)
Also checks depformer_step_rs vs depformer_step on one step (y / k / v identity).
usage: python bench_depformer_split.py [B=21] [NS=8]"""
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moshi_neuron.serving.common import compile_fn, neuron_runtime_env, torch_device  # noqa: E402


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 21
    NS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    neuron_runtime_env(); dev = torch_device(); cf = compile_fn()
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
    from moshi_neuron.kernels.depformer_nki import D, FF, L, depformer_step
    from moshi_neuron.kernels.depformer_nki_lnc2 import depformer_step_rs
    from moshi_neuron.kernels.depformer_fused_nki import CARD, depformer_all
    from moshi_neuron.kernels.depformer_fused_lnc2 import depformer_all_split
    from moshi_neuron.lm import sample
    Q, TEMP, TOPK = 8, 0.8, 250
    g = torch.Generator().manual_seed(0)
    r = lambda *sh, sc=0.02: (torch.randn(*sh, generator=g) * sc).to(torch.bfloat16)
    din = r(Q, B, D, sc=1.0); prev0 = r(B, D, sc=1.0)
    uu = torch.rand(B, NS, generator=g)
    wqkvT, woT = r(Q, L, D, 3 * D), r(Q, L, D, D)
    wgT, wuT, wdT = r(Q, L, D, FF), r(Q, L, D, FF), r(Q, L, FF, D)
    n1 = 1 + 0.1 * torch.randn(L, D, generator=g); n2 = 1 + 0.1 * torch.randn(L, D, generator=g)
    headT = r(Q, D, CARD, sc=0.05); emb = r(Q - 1, CARD + 1, D, sc=1.0)
    grid = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
    kstep, krs, kall = wrap_nki(depformer_step), wrap_nki(depformer_step_rs), wrap_nki(depformer_all)
    kfs = wrap_nki(depformer_all_split)
    tens = [t.to(dev) for t in (din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb)]

    class Fused(nn.Module):
        def forward(self, din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb):
            return kall[grid](din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb, NS, Q, TEMP, TOPK, 1e-8, 3)

    class FusedSplit(nn.Module):
        def forward(self, din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb):
            return kfs[grid](din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb, NS, Q, TEMP, TOPK, 1e-8, 1)

    def make_perstep(split):
        class PerStep(nn.Module):
            def forward(self, din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb):
                kc = torch.zeros(L, B, NS, D, dtype=torch.bfloat16, device=din.device)
                vc = torch.zeros(L, B, NS, D, dtype=torch.bfloat16, device=din.device)
                prev = prev0
                codes = []
                for s_ in range(NS):
                    s = s_ % Q
                    x = (din[s].float() + prev.float()).to(torch.bfloat16).contiguous()
                    if split:
                        y, kn, vn = krs[grid](x, kc, vc, wqkvT[s], woT[s], wgT[s], wuT[s], wdT[s], n1, n2, s_, 1e-8, 3)
                    else:
                        y, kn, vn = kstep[grid](x, kc, vc, wqkvT[s], woT[s], wgT[s], wuT[s], wdT[s], n1, n2, s_, 1e-8,
                                                4, 0)
                    if s_ + 1 < NS:
                        kc = torch.cat([kc[:, :, :s_], kn.unsqueeze(2), kc[:, :, s_ + 1:]], 2)
                        vc = torch.cat([vc[:, :, :s_], vn.unsqueeze(2), vc[:, :, s_ + 1:]], 2)
                    lg = (y @ headT[s]).float()
                    c = sample(lg, uu[:, s_:s_ + 1], TEMP, TOPK)
                    codes.append(c)
                    if s_ + 1 < NS:
                        prev = F.embedding(c, emb[min(s, Q - 2)])
                return torch.stack(codes, 1)
        return PerStep()

    class OneStep(nn.Module):
        def __init__(self, split):
            super().__init__(); self.split = split

        def forward(self, x, kc, vc, a, b, c, d, e, n1, n2):
            if self.split:
                return krs[grid](x, kc, vc, a, b, c, d, e, n1, n2, 5, 1e-8, 3)
            return kstep[grid](x, kc, vc, a, b, c, d, e, n1, n2, 5, 1e-8, 4, 0)

    res = {}
    with torch.inference_mode():
        # one-step identity check, s = 5
        x1 = r(B, D, sc=1.0).to(dev); kc1 = r(L, B, NS, D, sc=1.0).to(dev); vc1 = r(L, B, NS, D, sc=1.0).to(dev)
        a1 = [t[3].to(dev) for t in (wqkvT, woT, wgT, wuT, wdT)]
        o0 = [o.cpu().float() for o in cf(OneStep(0))(x1, kc1, vc1, *a1, tens[8], tens[9])]
        o1 = [o.cpu().float() for o in cf(OneStep(1))(x1, kc1, vc1, *a1, tens[8], tens[9])]
        for nm, p, q in zip(("y", "k", "v"), o0, o1):
            print(f"one step s=5 B={B}: {nm} max|diff| {float((p - q).abs().max()):.3e} "
                  f"rel {float((p - q).norm() / p.norm()):.2e} bitwise {bool(torch.equal(p, q))}", flush=True)
        arms = [("fused", Fused()), ("fusedsplit", FusedSplit())] + ([] if os.environ.get("ONLY_FUSED") else [("perstep", make_perstep(0)), ("split", make_perstep(1))])
        for name, m in arms:
            fn = cf(m)
            for _ in range(3):
                out = fn(*tens); out.cpu()
            ts = []
            for rep in range(3):
                t0 = time.perf_counter()
                for _ in range(50):
                    out = fn(*tens)
                out.cpu()
                ts.append((time.perf_counter() - t0) / 50 * 1e3)
            res[name] = (sorted(ts)[1], out.cpu().long())
            print(f"  {name}: {' / '.join(f'{t:.3f}' for t in ts)} ms per frame", flush=True)
    print(f"B={B} NS={NS}: " + " | ".join(f"{k} {v[0]:.3f}" for k, v in res.items()) + " ms (median of 3x50)", flush=True)
    print(f"  fused vs fusedsplit codes equal {float((res['fused'][1] == res['fusedsplit'][1]).float().mean()) * 100:.1f} %",
          flush=True)
    if "split" in res:
        print(f"  per-step vs split codes equal {float((res['perstep'][1] == res['split'][1]).float().mean()) * 100:.1f} %",
              flush=True)


if __name__ == "__main__":
    main()
