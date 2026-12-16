"""Simulator test: depformer_all_split (LNC2 core-pair split of the fused depformer) vs depformer_all, same random
inputs. Expect identical codes. usage: B=4 NS=3 python tests/test_depformer_fused_split_sim.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import nki  # noqa: E402

from moshi_neuron.kernels.depformer_fused_nki import CARD, depformer_all  # noqa: E402
from moshi_neuron.kernels.depformer_fused_lnc2 import depformer_all_split  # noqa: E402
from moshi_neuron.kernels.depformer_nki import D, FF, L  # noqa: E402


def main():
    import ml_dtypes
    rng = np.random.default_rng(0)
    B, ns, q = int(os.environ.get("B", "4")), int(os.environ.get("NS", "3")), 8
    temp, topk, eps = float(os.environ.get("TEMP", "0.8")), 250, 1e-8
    bf = lambda x: x.astype(ml_dtypes.bfloat16)
    r = lambda *sh, sc=0.02: bf(rng.standard_normal(sh).astype(np.float32) * sc)
    din = r(q, B, D, sc=1.0); prev0 = r(B, D, sc=1.0)
    uu = rng.uniform(0.0, 1.0, (B, ns)).astype(np.float32)
    wqkvT, woT = r(q, L, D, 3 * D), r(q, L, D, D)
    wgT, wuT, wdT = r(q, L, D, FF), r(q, L, D, FF), r(q, L, FF, D)
    n1 = (1 + 0.1 * rng.standard_normal((L, D))).astype(np.float32)
    n2 = (1 + 0.1 * rng.standard_normal((L, D))).astype(np.float32)
    headT = r(q, D, CARD, sc=0.05); emb = r(q - 1, CARD + 1, D, sc=1.0)
    a = (din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb, ns, q, temp, topk, eps)
    c0 = np.asarray(nki.simulate(depformer_all[2])(*a, 3)).astype(np.int64)
    c1 = np.asarray(nki.simulate(depformer_all_split[2])(*a, 1)).astype(np.int64)
    print("fused     ", c0.tolist())
    print("fusedsplit", c1.tolist())
    print(f"B={B} NS={ns} temp={temp}: codes equal {float((c0 == c1).mean()) * 100:.1f} %")


if __name__ == "__main__":
    main()
