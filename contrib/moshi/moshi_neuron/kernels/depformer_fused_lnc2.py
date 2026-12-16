"""NKI kernel: the fused all-steps Moshi depformer (depformer_fused_nki.depformer_all) with each step's 6 layers split
across the two physical cores of an LNC=2 logical core, as in depformer_nki_lnc2.depformer_step_rs.

Per layer, core p (nl.program_id(0)) owns heads p*8..p*8+7 (its Q/K/V columns, its half of this frame's K/V, kept in
SBUF across the steps), model-dim columns [p*512, p*512+512) (Wo / Wd outputs and its half of the fp32 residual) and
FFN columns [p*1408, p*1408+1408). Three SBUF-to-SBUF sendrecv swaps per layer (residual halves before each RMSNorm,
the attention output before Wo, silu(g)*u before Wd), as in depformer_step_rs.
After the 6 layers the residual halves are swapped once more, so both cores hold the full step output and run the
step head, the top-k sample and the next code's embedding redundantly (same inputs, same results), then keep their own
half of the next step's input. Program 0 writes the codes.

Same interface and math as depformer_all; matmuls accumulate the same K chunks in the same order per output column,
so the result is expected to be bitwise equal to depformer_all. Launch with grid 2 at LNC=2 only (MOSHI_DEP_FUSED_SPLIT=1).
"""
from __future__ import annotations

import nki
import nki.isa as nisa
import nki.language as nl

from .depformer_nki import D, DC, HD, L, P, QMAX, _rms_T, _transpose_to_T
from .depformer_fused_nki import CARD, _embed, _head_logits, _sample_topk
from .depformer_nki_lnc2 import DCL, DL, FCL, FL, NHL, NPRG, FC, _blocks, _proj_cols, _swap, _transpose_into


def _norm_swap(dstT, xr_l, w_hbm_l, B, eps, p, q):
    """dstT [128, DC, B] bf16 = rms_norm(full row) * w from this core's residual half xr_l [B, DL] (fp32)."""
    xT = nl.ndarray((P, DC, B), dtype=nl.float32, buffer=nl.sbuf)
    _transpose_into(xT, xr_l, B, DCL, p * DCL)
    _swap(xT.reshape((P, DC * B)), p * DCL * B, q * DCL * B, DCL * B, q, 4)
    w = nl.ndarray((P, DC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=w_hbm_l.reshape((DC, P)).rearrange(("c", "p"), ("p", "c")))
    _rms_T(dstT, xT, w, B, eps)


def _layers_split(xr, kc_sb, vc_sb, s, wqkvT, woT, wgT, wuT, wdT, n1, n2, eps, B, wset, p, q):
    """6 layers of step s on this core's residual half xr [B, DL] fp32 (in place). kc_sb / vc_sb [B, L, QMAX, DL] bf16
    hold this core's heads' K/V of steps < s; this step's are written at position s."""
    c0 = p * DL
    for l in range(L):
        hT = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _norm_swap(hT, xr, n1[l], B, eps, p, q)
        qkv = nl.ndarray((B, 3 * DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(qkv, hT, wqkvT[wset], l, B, 3 * D, [(c0, DL, 0), (D + c0, DL, DL), (2 * D + c0, DL, 2 * DL)])
        nisa.tensor_copy(dst=kc_sb[:, l, s, :], src=qkv[:, DL:2 * DL])
        nisa.tensor_copy(dst=vc_sb[:, l, s, :], src=qkv[:, 2 * DL:3 * DL])
        npos = s + 1
        kf = nl.ndarray((B, QMAX, DL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kf[:, 0:npos, :], src=kc_sb[:, l, 0:npos, :])
        prods = nl.ndarray((B, QMAX, DL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prods[:, 0:npos, :], data1=kf[:, 0:npos, :],
                           data2=qkv[:, 0:DL].reshape((B, 1, DL)).broadcast(1, npos), op=nl.multiply)
        sc = nl.ndarray((B, QMAX, NHL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sc[:, 0:npos, :], data=prods[:, 0:npos, :].reshape((B, npos, NHL, HD)), op=nl.add,
                           axis=(3,))
        scT = nl.ndarray((B, NHL, QMAX), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(npos):
            nisa.tensor_copy(dst=scT[:, :, j], src=sc[:, j, :])
        mx = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, data=scT[:, :, 0:npos], op=nl.maximum, axis=(2,))
        ex = nl.ndarray((B, NHL, QMAX), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(npos):
            dj = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dj, data1=scT[:, :, j], data2=mx, op=nl.subtract)
            nisa.activation(dst=ex[:, :, j], op=nl.exp, data=dj, scale=HD ** -0.5)
        den = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=den, data=ex[:, :, 0:npos], op=nl.add, axis=(2,))
        nisa.reciprocal(dst=den, data=den)
        att = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=att, value=0.0)
        vf = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(npos):
            pj = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pj, data1=ex[:, :, j], data2=den, op=nl.multiply)
            nisa.tensor_copy(dst=vf, src=vc_sb[:, l, j, :])
            tj = nl.ndarray((B, NHL, HD), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=tj, data1=vf.reshape((B, NHL, HD)), data2=pj.reshape((B, NHL, 1)).broadcast(2, HD),
                               op=nl.multiply)
            nisa.tensor_tensor(dst=att, data1=att, data2=tj.reshape((B, DL)), op=nl.add)
        attT = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_into(attT, att, B, DCL, p * DCL)
        _swap(attT.reshape((P, DC * B)), p * DCL * B, q * DCL * B, DCL * B, q, 2)
        o = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(o, attT, woT[wset], l, B, D, [(c0, DL, 0)])
        nisa.tensor_tensor(dst=xr, data1=xr, data2=o, op=nl.add)
        h2T = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _norm_swap(h2T, xr, n2[l], B, eps, p, q)
        g = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        u = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(g, h2T, wgT[wset], l, B, wgT.shape[-1], _blocks(p * FL, FL))
        _proj_cols(u, h2T, wuT[wset], l, B, wuT.shape[-1], _blocks(p * FL, FL))
        sg = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.silu, data=g)
        nisa.tensor_tensor(dst=sg, data1=sg, data2=u, op=nl.multiply)
        sgT = nl.ndarray((P, FC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_into(sgT, sg, B, FCL, p * FCL)
        _swap(sgT.reshape((P, FC * B)), p * FCL * B, q * FCL * B, FCL * B, q, 2)
        dn = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(dn, sgT, wdT[wset], l, B, D, [(c0, DL, 0)])
        nisa.tensor_tensor(dst=xr, data1=xr, data2=dn, op=nl.add)


@nki.jit
def depformer_all_split(din, prev0, uu, wqkvT, woT, wgT, wuT, wdT, n1, n2, headT, emb, ns, q, temp, topk, eps, ver=1):
    """depformer_all with the per-step layers split over the LNC2 core pair. Returns codes [B, ns] int32."""
    B = din.shape[1]
    p = nl.program_id(0)
    assert nl.num_programs(0) == NPRG, "launch with grid [2] at LNC=2"
    pq = 1 - p
    c0 = p * DL
    codes = nl.ndarray((B, ns), dtype=nl.int32, buffer=nl.shared_hbm)
    kc_sb = nl.ndarray((B, L, QMAX, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
    vc_sb = nl.ndarray((B, L, QMAX, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
    u_sb = nl.ndarray((B, ns), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=u_sb, src=uu)
    prev = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)               # full row (both cores)
    pb = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=pb, src=prev0)
    nisa.tensor_copy(dst=prev, src=pb)
    codes_f = nl.ndarray((B, ns), dtype=nl.float32, buffer=nl.sbuf)
    for s in range(ns):
        ws = s % q
        xr = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)           # this core's residual half
        db = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=db, src=din[ws][0:B, c0:c0 + DL])
        nisa.tensor_copy(dst=xr, src=db)
        nisa.tensor_tensor(dst=xr, data1=xr, data2=prev[:, c0:c0 + DL], op=nl.add)
        xb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xb, src=xr)
        nisa.tensor_copy(dst=xr, src=xb)
        _layers_split(xr, kc_sb, vc_sb, s, wqkvT, woT, wgT, wuT, wdT, n1, n2, eps, B, ws, p, pq)
        # full step output on both cores: swap the transposed residual halves (as before an RMSNorm)
        yT32 = nl.ndarray((P, DC, B), dtype=nl.float32, buffer=nl.sbuf)
        _transpose_into(yT32, xr, B, DCL, p * DCL)
        _swap(yT32.reshape((P, DC * B)), p * DCL * B, pq * DCL * B, DCL * B, pq, 4)
        yT = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=yT, src=yT32)
        lg = nl.ndarray((B, CARD), dtype=nl.float32, buffer=nl.sbuf)
        _head_logits(lg, yT, headT, ws, B)
        if temp > 0:
            _sample_topk(codes_f[:, s:s + 1], lg, u_sb[:, s:s + 1], B, temp, topk)
        else:
            m8 = nl.ndarray((B, 8), dtype=nl.float32, buffer=nl.sbuf)
            nisa.max8(dst=m8, src=lg)
            i8 = nl.ndarray((B, 8), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.nc_find_index8(dst=i8, data=lg, vals=m8)
            nisa.tensor_copy(dst=codes_f[:, s:s + 1], src=i8[:, 0:1])
        if s + 1 < ns:
            _embed(prev, codes_f[:, s:s + 1], emb, min(ws, q - 2), B)
    if p == 0:
        ci = nl.ndarray((B, ns), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ci, src=codes_f)
        nisa.dma_copy(dst=codes, src=ci)
    return codes
