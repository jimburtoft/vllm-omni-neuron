"""NKI kernel: one Moshi depformer step (6 layers) split across the two physical cores of an LNC=2 logical core.

Same interface, math and results (bit-identical) as depformer_nki.depformer_step, which runs the whole step on both
cores of the logical core. Here core p (nl.program_id(0)) owns:
  * heads p*8 .. p*8+7: its Q/K/V weight columns, the attention for those heads, its half of k_new / v_new;
  * model-dim columns [p*512, p*512+512): its Wo / Wd output columns and its half of the fp32 residual stream;
  * FFN columns [p*1408, p*1408+1408): its Wg / Wu columns and silu(g) * u.
Each core therefore loads half the weights. Per layer the cores swap, SBUF to SBUF over nisa.sendrecv (GpSimd path):
  1. the transposed residual halves (fp32) before each RMSNorm, so both cores run the unchanged RMSNorm on the full row
     (twice per layer);
  2. the transposed attention output (bf16) before Wo;
  3. the transposed silu(g) * u (bf16) before Wd.
Measured standalone (repro_lnc2/cmp.py, B = 6 / 20 / 21 rows per rank): 7.76 / 8.32 / 8.40 ms per 8-step frame vs
9.80 / 10.00 / 10.11 ms for depformer_step, outputs bit-identical. Launch with grid 2 at LNC=2 only
(MOSHI_DEP_SPLIT=1, lm.py).
"""
from __future__ import annotations

import nki.isa as nisa
import nki.language as nl

from .depformer_nki import D, DC, FC, FF, HD, L, NMAX, P, QMAX, _rms_T

NPRG = 2
DL = D // NPRG              # 512 model-dim columns (8 heads) per core
NHL = DL // HD              # 8 heads per core
FL = FF // NPRG             # 1408 FFN columns per core
DCL = DL // P               # 4 transposed chunks of the model dim per core
FCL = FL // P               # 11 transposed chunks of the FFN dim per core
GPSIMD_BF16_BYTES = 512     # sendrecv gpsimd_dma limit per partition for 16-bit types


def _proj_cols(out_sb, hT, w_hbm, layer, B, n_out, ranges):
    """out_sb[:, o0:o0+nn] (fp32) = h @ W[:, w0:w0+nn] for (w0, nn, o0) in ranges; one DMA per block, all blocks'
    DMAs issued before the matmuls (as _proj)."""
    kin = hT.shape[1]
    wv = w_hbm[layer].reshape((kin, P, n_out)).rearrange(("c", "p", "n"), ("p", "c", "n"))
    wts = []
    for w0, nn, o0 in ranges:
        wt = nl.ndarray((P, kin, NMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt[:, :, 0:nn], src=wv[:, :, w0:w0 + nn])
        wts.append((wt, nn, o0))
    for wt, nn, o0 in wts:
        ps = nl.ndarray((B, NMAX), dtype=nl.float32, buffer=nl.psum)
        for c in range(kin):
            nisa.nc_matmul(dst=ps[:, 0:nn], stationary=hT[:, c, :], moving=wt[:, c, 0:nn])
        nisa.tensor_copy(dst=out_sb[:, o0:o0 + nn], src=ps[:, 0:nn])


def _blocks(w0, width, o0=0):
    """(w0, nn, o0) ranges of at most NMAX columns covering weight columns [w0, w0 + width)."""
    out, off = [], 0
    while off < width:
        nn = min(NMAX, width - off)
        out.append((w0 + off, nn, o0 + off))
        off += nn
    return out


def _transpose_into(dstT, src, B, nchunks, c_off):
    """src [B, nchunks*128] (fp32 SBUF) -> dstT[:, c_off + c, :] (bf16) via PE transposes."""
    for c in range(nchunks):
        tb = nl.ndarray((B, P), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tb, src=src[:, c * P:(c + 1) * P])
        tp = nl.ndarray((P, B), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=tb)
        nisa.tensor_copy(dst=dstT[:, c_off + c, :], src=tp)


GPSIMD_LIMIT = {2: 512, 4: 1024}      # sendrecv gpsimd_dma bytes per partition for 16-bit / 32-bit types


def _swap(buf, lo_mine, lo_peer, width, peer, elem_bytes):
    """Send buf[:, lo_mine:lo_mine+width] to the peer and receive its half into buf[:, lo_peer:lo_peer+width]."""
    fast = width * elem_bytes <= GPSIMD_LIMIT[elem_bytes]
    nisa.sendrecv(src=buf[:, lo_mine:lo_mine + width], dst=buf[:, lo_peer:lo_peer + width],
                  send_to_rank=peer, recv_from_rank=peer,
                  dma_engine=nisa.dma_engine.gpsimd_dma if fast else nisa.dma_engine.dma)


def _norm_full_exact(dstT, xr_l, w_hbm_l, B, eps, p, q):
    """dstT [128, DC, B] bf16 = rms_norm(full row) * w, computed on both cores from the swapped xT halves."""
    xT = nl.ndarray((P, DC, B), dtype=nl.float32, buffer=nl.sbuf)
    _transpose_into(xT, xr_l, B, DCL, p * DCL)
    _swap(xT.reshape((P, DC * B)), p * DCL * B, q * DCL * B, DCL * B, q, 4)
    w = nl.ndarray((P, DC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=w_hbm_l.reshape((DC, P)).rearrange(("c", "p"), ("p", "c")))
    _rms_T(dstT, xT, w, B, eps)


def _body(x, kc, vc, wqkvT, woT, wgT, wuT, wdT, n1, n2, s, eps, norm):
    B = x.shape[0]
    p = nl.program_id(0)
    assert nl.num_programs(0) == NPRG, "launch with grid [2] at LNC=2"
    q = 1 - p
    y = nl.ndarray((B, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    k_new = nl.ndarray((L, B, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    v_new = nl.ndarray((L, B, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    c0 = p * DL

    xr = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)                # this core's residual half
    xb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb, src=x[0:B, c0:c0 + DL])
    nisa.tensor_copy(dst=xr, src=xb)

    for l in range(L):
        # --- attention sub-block
        hT = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        norm(hT, xr, n1[l], B, eps, p, q)
        qkv = nl.ndarray((B, 3 * DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(qkv, hT, wqkvT, l, B, 3 * D, [(c0, DL, 0), (D + c0, DL, DL), (2 * D + c0, DL, 2 * DL)])
        kb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
        vb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kb, src=qkv[:, DL:2 * DL])
        nisa.tensor_copy(dst=vb, src=qkv[:, 2 * DL:3 * DL])
        nisa.dma_copy(dst=k_new[l, 0:B, c0:c0 + DL], src=kb)
        nisa.dma_copy(dst=v_new[l, 0:B, c0:c0 + DL], src=vb)
        npos = s + 1
        sc = nl.ndarray((B, NHL, QMAX), dtype=nl.float32, buffer=nl.sbuf)
        vall = nl.ndarray((B, QMAX, DL), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(npos):
            kj = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
            if j < s:
                kjb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
                vjb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=kjb, src=kc[l, 0:B, j, c0:c0 + DL])
                nisa.dma_copy(dst=vjb, src=vc[l, 0:B, j, c0:c0 + DL])
                nisa.tensor_copy(dst=kj, src=kjb)
                nisa.tensor_copy(dst=vall[:, j, :], src=vjb)
            else:
                nisa.tensor_copy(dst=kj, src=kb)
                nisa.tensor_copy(dst=vall[:, j, :], src=vb)
            prod = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=qkv[:, 0:DL], data2=kj, op=nl.multiply)
            nisa.tensor_reduce(dst=sc[:, :, j], data=prod.reshape((B, NHL, HD)), op=nl.add, axis=(2,))
        mx = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, data=sc[:, :, 0:npos], op=nl.maximum, axis=(2,))
        ex = nl.ndarray((B, NHL, QMAX), dtype=nl.float32, buffer=nl.sbuf)
        for j in range(npos):
            dj = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dj, data1=sc[:, :, j], data2=mx, op=nl.subtract)
            nisa.activation(dst=ex[:, :, j], op=nl.exp, data=dj, scale=HD ** -0.5)
        den = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=den, data=ex[:, :, 0:npos], op=nl.add, axis=(2,))
        nisa.reciprocal(dst=den, data=den)
        att = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=att, value=0.0)
        for j in range(npos):
            pj = nl.ndarray((B, NHL), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pj, data1=ex[:, :, j], data2=den, op=nl.multiply)
            tj = nl.ndarray((B, NHL, HD), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(NHL):
                nisa.tensor_scalar(dst=tj[:, h, :], data=vall[:, j, h * HD:(h + 1) * HD], op0=nl.multiply,
                                   operand0=pj[:, h:h + 1])
            nisa.tensor_tensor(dst=att, data1=att, data2=tj.reshape((B, DL)), op=nl.add)
        attT = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_into(attT, att, B, DCL, p * DCL)
        _swap(attT.reshape((P, DC * B)), p * DCL * B, q * DCL * B, DCL * B, q, 2)
        o = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(o, attT, woT, l, B, D, [(c0, DL, 0)])
        nisa.tensor_tensor(dst=xr, data1=xr, data2=o, op=nl.add)               # local residual half, no exchange

        # --- MLP sub-block
        h2T = nl.ndarray((P, DC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        norm(h2T, xr, n2[l], B, eps, p, q)
        g = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        u = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(g, h2T, wgT, l, B, FF, _blocks(p * FL, FL))
        _proj_cols(u, h2T, wuT, l, B, FF, _blocks(p * FL, FL))
        sg = nl.ndarray((B, FL), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.silu, data=g)
        nisa.tensor_tensor(dst=sg, data1=sg, data2=u, op=nl.multiply)
        sgT = nl.ndarray((P, FC, B), dtype=nl.bfloat16, buffer=nl.sbuf)
        _transpose_into(sgT, sg, B, FCL, p * FCL)
        _swap(sgT.reshape((P, FC * B)), p * FCL * B, q * FCL * B, FCL * B, q, 2)
        dn = nl.ndarray((B, DL), dtype=nl.float32, buffer=nl.sbuf)
        _proj_cols(dn, sgT, wdT, l, B, D, [(c0, DL, 0)])
        nisa.tensor_tensor(dst=xr, data1=xr, data2=dn, op=nl.add)

    yb = nl.ndarray((B, DL), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=yb, src=xr)
    nisa.dma_copy(dst=y[0:B, c0:c0 + DL], src=yb)
    return y, k_new, v_new


def depformer_step_rs(x, kc, vc, wqkvT, woT, wgT, wuT, wdT, n1, n2, s, eps, ver=3):
    # NKI caches on this top-level source + args only: bump the ver default when a helper changes
    return _body(x, kc, vc, wqkvT, woT, wgT, wuT, wdT, n1, n2, s, eps, _norm_full_exact)
