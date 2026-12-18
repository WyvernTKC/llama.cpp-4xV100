#!/usr/bin/env python3
"""GPTQ for the plain GGUF block types v100quant uses (Q4_1, Q5_0, Q8_0), on the GPU (torch), with each Hessian shrunk
toward its own diagonal so that a rarely used expert falls back toward imatrix rounding (lever Q2 in
v100quant-research-2026-12-05.md, section 3g: offline, H + (1024 / n) diag(H) beat imatrix rounding on every tensor kind).

Inputs
  - the float source and an arm llama-quantize made from it (the arm's types are kept: only Q4_1 / Q5_0 / Q8_0 tensors
    change)
  - the fold map (llama-fold-map): its glu groups name gate, up, down, the expert count and the activation, so the
    structure comes from the compute graph, not from tensor names
  - a calibration dump (llama-router-dump --rd-logits): x-L = the FFN input of layer L, z-L = its router logits; a token
    goes to the top-k experts of its logits (expert_used_count). Dense glu groups of the layer see every token.
  - the imatrix llama-quantize used: GPTQ picks every Q4_1 / Q5_0 block scale with ggml's own rule (make_qkx3_quants /
    make_qx_quants(32, 16), both weighted by imatrix * sqrt(sigma2 + x^2)), so with no error feedback it gives
    llama-quantize's blocks (`check` measures this)
Per glu group and expert: gate/up use H = X_e^T X_e over the expert's calibration tokens, down uses the float
act(gate x) * (up x) of those tokens. H += (dk / n) diag(H), dead columns get 1, damping 1% of the mean diagonal; GPTQ
runs in column order with lazy 128-column blocks, choosing each 32-column block's scales on the current (error-fed) row.
Calibration size is the main limit (Qwen4 r4, 12-15, `check --test-every 6` on layers 10 + 30, 32 experts; held-out
error vs the arm's blocks): routed gate/up Q4_1 -33% / -24% with 40 chunks of 2048 tokens (r4's stage, ~1.2-1.7k
tokens per expert), -42% / -36% with 137 chunks; the routed down -6% / -3% -> -13% / -12%; dk 4096 beats 1024 at 40
chunks (-34% vs -33%), dk 256 is worse. A better solver of the same objective (refine_cd) gains nothing.
Output: a copy of the arm with those tensors' blocks rewritten in place (same types, sizes, offsets; every other byte
copied). Experts without calibration tokens, or whose Cholesky fails, keep the arm's blocks.
Asymmetric calibration (--teacher-dump, --qep-alpha; QEP / GPTAQ): the arm's own inputs X carry the rounding error of
the layers before, so fitting W X misses what the reference computes. With X_t the same tokens' inputs in a reference
model's dump, min_Q ||X_t W^T - X Q^T|| has the unconstrained optimum W + W (X_t - X)^T X H^-1; each tensor moves by
alpha times that (H^-1 the shrunk, damped inverse GPTQ uses) before GPTQ rounds it. Experts take the arm's routing; the
down input of the reference is act(gate x_t) * (up x_t) with the float weights.
Routing weights (--route-weight): a routed expert's output enters the layer scaled by its routing weight, so its squared
error does too: each token counts with w^2 in that expert's Hessian (and cross term). w comes from the dumped logits by
the GGUF's expert_gating_func (softmax unless it says sigmoid) over the top-k, renormalized unless expert_weights_norm
is false.
Limits: the dump gives the router input, which is also the dense FFN input in the models seen so far (a group whose up
matmul reads another tensor would need a dump of that input); routing is top-k of the logits (no selection bias).

Runs on the CPU (numba kernels in ggml's float32 order + MKL for the Hessians, Cholesky and lazy-block updates); torch
on a GPU also works where the torch wheel has kernels for it (the cu128 wheels start at sm_75, so not on the V100).

  python gptq.py run   SRC FOLD_MAP DUMP IMATRIX --arm ARM=OUT [--arm ARM2=OUT2] [--dk 1024] [--device cpu]
  python gptq.py check SRC FOLD_MAP DUMP IMATRIX --arm ARM --layer 20 --calib-tokens 14336 [--experts 32] [--cd-sweeps 3]
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
sys.path.insert(0, str(HERE))
from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGMLQuantizationType as QT  # noqa: E402

QK = 32
LAZY = 128
DAMP = 0.01
CHOL_CHUNK = 16
BLOCK = {QT.Q4_1: np.dtype([("d", "<f2"), ("m", "<f2"), ("qs", "u1", 16)]),
         QT.Q5_0: np.dtype([("d", "<f2"), ("qh", "<u4"), ("qs", "u1", 16)]),
         QT.Q8_0: np.dtype([("d", "<f2"), ("qs", "i1", 32)])}
KIND = {QT.Q8_0: 0, QT.Q4_1: 1, QT.Q5_0: 2}     # the numba kernels' type switch
# make_qkx3_quants(32, 15, ..., rmin -0.9, rdelta 0.05, nstep 36): the trial inverse-scale numerators in float32 as ggml
NUMER = [float(np.float32(np.float32(-0.9) + np.float32(0.05) * np.float32(i)) + np.float32(15)) for i in range(37)]
# make_qx_quants(32, 16, ...): the trials' nmax + 0.1f * is (is = -9 .. 9 without 0) in float32 as ggml
QX5_NUM = np.array([np.float32(np.float32(16) + np.float32(np.float32(0.1) * np.float32(i))) for i in range(-9, 10) if i],
                   np.float32)
ACT = {"silu": torch.nn.functional.silu, "gelu": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
       "gelu_erf": torch.nn.functional.gelu, "gelu_quick": lambda x: x * torch.sigmoid(1.702 * x),
       "relu": torch.nn.functional.relu}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def f16(x):
    return x.to(torch.float16).to(torch.float32)


# ---------------------------------------------------------------------------------------------------------------------
# ggml block rules (torch, vectorized over leading dims)


def q4_1_search(x, w):
    """ggml make_qkx3_quants(32, 15, x, w, ...) over the last dim (32): (scale, min <= 0, L) in float32 like ggml"""
    nmax = 15.0
    mn = x.amin(-1).clamp(max=0)
    rng = x.amax(-1) - mn
    ok = rng > 0
    rng = torch.where(ok, rng, torch.ones_like(rng))
    sum_w, sum_x = w.sum(-1), (w * x).sum(-1)
    iscale = nmax / rng
    scale = 1 / iscale
    L = torch.clamp(torch.round(iscale[..., None] * (x - mn[..., None])), 0, nmax)
    best = (w * (scale[..., None] * L + mn[..., None] - x).square()).sum(-1)
    bs, bm = scale, mn
    for num in NUMER:
        # ggml takes each trial's inverse scale and offset from the best (scale, min) so far, not the first one
        v = (num / (x.amax(-1) - bm))[..., None] * (x - bm[..., None])
        la = torch.where(v > 0, torch.round(torch.clamp(v, max=nmax)), torch.zeros_like(v))
        wl = w * la
        sl, sl2, sxl = wl.sum(-1), (wl * la).sum(-1), (wl * x).sum(-1)
        D = sum_w * sl2 - sl * sl
        pos = D > 0
        Dd = torch.where(pos, D, torch.ones_like(D))
        ts = (sum_w * sxl - sum_x * sl) / Dd
        tm = (sl2 * sum_x - sl * sxl) / Dd
        fix = tm > 0
        tm = torch.where(fix, torch.zeros_like(tm), tm)
        ts = torch.where(fix, sxl / torch.where(pos, sl2, torch.ones_like(sl2)), ts)
        mad = (w * (ts[..., None] * la + tm[..., None] - x).square()).sum(-1)
        better = pos & (mad < best)
        best = torch.where(better, mad, best)
        bs, bm = torch.where(better, ts, bs), torch.where(better, tm, bm)
        L = torch.where(better[..., None], la, L)
    return (torch.where(ok, bs, torch.zeros_like(bs)), torch.where(ok, bm, mn),
            torch.where(ok[..., None], L, torch.zeros_like(L)))


def q4_1_weights(blk, imp, sigma2):
    """quantize_row_q4_1_impl's (and q5_0's) per-value weights: imatrix * sqrt(sigma2 + x^2), sigma2 = mean square of
    the whole row"""
    return imp * torch.sqrt(sigma2[..., None] + blk.square())


def q5_0_search(x, w):
    """ggml make_qx_quants(32, 16, x, L, 1, w) over the last dim (32): (scale, L - 16 in -16 .. 15), float32 like ggml.
    The scale has the sign of -max (the level -16 lands on the largest magnitude)."""
    ax = x.abs()
    mx = torch.gather(x, -1, ax.argmax(-1, keepdim=True)).squeeze(-1)     # first largest |x|, signed
    ok = ax.amax(-1) >= 1e-15
    safe = torch.where(ok, mx, torch.ones_like(mx))
    wx = w * x

    def trial(num):
        lv = torch.clamp(torch.round((-num / safe)[..., None] * x), -16, 15)
        return lv, (wx * lv).sum(-1), (w * lv * lv).sum(-1)

    L, slx, sl2 = trial(16.0)
    nz = sl2 != 0
    scale = torch.where(nz, slx / torch.where(nz, sl2, torch.ones_like(sl2)), torch.zeros_like(slx))
    best = scale * slx
    for num in QX5_NUM:
        lv, tlx, tl2 = trial(float(num))
        better = (tl2 > 0) & (tlx * tlx > best * tl2)
        ts = tlx / torch.where(tl2 > 0, tl2, torch.ones_like(tl2))
        L = torch.where(better[..., None], lv, L)
        scale = torch.where(better, ts, scale)
        best = torch.where(better, ts * tlx, best)
    return torch.where(ok, scale, torch.zeros_like(scale)), torch.where(ok[..., None], L, torch.full_like(L, -16))


def rtn(W, imp, qt):
    """what llama-quantize stores for rows W (E, R, K) f32 with imatrix imp (E, K): (q, d, m) like gptq()"""
    E, R, K = W.shape
    xb = W.reshape(E, R, K // QK, QK)
    if qt == QT.Q8_0:
        d = xb.abs().amax(-1) / 127
        inv = torch.where(d != 0, 1 / d, torch.zeros_like(d))
        v = xb * inv[..., None]
        q = torch.sign(v) * torch.floor(v.abs() + 0.5)              # roundf
        return q.reshape(E, R, K).to(torch.int16), f16(d), None
    sigma2 = W.square().sum(-1) / K
    wt = q4_1_weights(xb, imp.reshape(E, 1, K // QK, QK), sigma2[..., None])
    if qt == QT.Q5_0:
        sc, L = q5_0_search(xb, wt)
        return L.reshape(E, R, K).to(torch.int16), f16(sc), None
    sc, mn, L = q4_1_search(xb, wt)
    return L.reshape(E, R, K).to(torch.int16), f16(sc), f16(mn)


def dequant(q, d, m):
    E, R, K = q.shape
    v = q.reshape(E, R, K // QK, QK).float() * d[..., None]
    if m is not None:
        v = v + m[..., None]
    return v.reshape(E, R, K)


def pack(qt, q, d, m):
    """(q, d, m) -> numpy blocks (E, R, K / 32) of the GGUF type"""
    q = q.cpu().numpy()
    E, R, K = q.shape
    out = np.empty((E, R, K // QK), BLOCK[qt])
    out["d"] = d.cpu().numpy().astype(np.float16)
    qb = q.reshape(E, R, K // QK, QK)
    if qt == QT.Q4_1:
        out["m"] = m.cpu().numpy().astype(np.float16)
        qb = qb.astype(np.uint8)
        out["qs"] = qb[..., :16] | (qb[..., 16:] << 4)
    elif qt == QT.Q5_0:   # level L = q + 16 (0 .. 31): low nibbles as Q4_1, bit 4 of value j in bit j of qh
        lv = (qb + 16).astype(np.uint8)
        out["qs"] = (lv[..., :16] & 15) | ((lv[..., 16:] & 15) << 4)
        out["qh"] = (((lv >> 4) & 1).astype(np.uint32) << np.arange(QK, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    else:
        out["qs"] = qb.astype(np.int8)
    return out


def unpack(qt, blocks, dev):
    """numpy blocks (E, R, nb) -> (q int16, d, m) torch"""
    d = torch.from_numpy(blocks["d"].astype(np.float32)).to(dev)
    qs = blocks["qs"]
    if qt == QT.Q4_1:
        q = np.concatenate([qs & 15, qs >> 4], axis=-1)
        m = torch.from_numpy(blocks["m"].astype(np.float32)).to(dev)
    elif qt == QT.Q5_0:
        hi = (blocks["qh"][..., None] >> np.arange(QK, dtype=np.uint32)) & 1
        q = np.concatenate([qs & 15, qs >> 4], axis=-1).astype(np.int16) + (hi.astype(np.int16) << 4) - 16
        m = None
    else:
        q, m = qs, None
    E, R, nb = blocks.shape
    return torch.from_numpy(q.astype(np.int16).reshape(E, R, nb * QK)).to(dev), d, m


# ---------------------------------------------------------------------------------------------------------------------
# GPTQ


def damp_hessian(H, n, dk):
    """the matrix GPTQ minimizes over, float64 copy of H (E, K, K): + (dk / n) diag(H), dead diagonal -> 1,
    + DAMP * mean diag"""
    h = H.double().clone()
    dg = torch.diagonal(h, dim1=1, dim2=2)
    nn = n.double().clamp(min=1)
    dg += dg * (dk / nn)[:, None]
    dg.copy_(torch.where(dg <= 0, torch.ones_like(dg), dg))
    dg += DAMP * dg.mean(-1, keepdim=True)
    return h


def refine_cd(W, H, q, d, m, qt, sweeps):
    """coordinate descent on GPTQ's objective sum over rows of (w - v) H (w - v)^T, block scales fixed: each weight in
    turn takes the grid level nearest its 1-D optimum v_j + g_j / H_jj (g = (w - v) H), which never raises the
    objective. Rows are independent; columns go in lazy 128-column blocks like gptq(). W (E, R, K) float rows, H
    (E, K, K) float32 damped Hessian, (q, d, m) the start blocks; returns new levels q.
    Qwen4 r4, layers 10 and 30, 32 experts (`check --cd-sweeps 3`, 12-15): after GPTQ it lowers the calibration error
    of the routed gate/up by 3-4 more points but leaves their held-out error within 0.6 points of GPTQ's (Q4_1 / Q5_0):
    GPTQ is limited by the calibration tokens per expert (~1.9k for 2048 inputs), not by its solver."""
    E, R, K = W.shape
    lo, hi = {QT.Q4_1: (0, 15), QT.Q5_0: (-16, 15), QT.Q8_0: (-127, 127)}[qt]
    q = q.clone()
    df = d.repeat_interleave(QK, -1)
    mf = m.repeat_interleave(QK, -1) if m is not None else torch.zeros_like(df)
    live = df != 0
    sd = torch.where(live, df, torch.ones_like(df))
    hd = torch.diagonal(H, dim1=1, dim2=2)
    V = dequant(q, d, m)
    for _ in range(sweeps):
        G = torch.bmm(W - V, H)                  # fresh each sweep: no drift from the rank-1 updates
        for b0 in range(0, K, LAZY):
            b1 = min(b0 + LAZY, K)
            D = torch.zeros((E, R, b1 - b0), device=W.device)
            Gb = G[:, :, b0:b1].clone()
            for j in range(b0, b1):
                t = Gb[:, :, j - b0] / hd[:, None, j]
                qo = q[:, :, j].float()
                qn = torch.clamp(torch.round((V[:, :, j] + t - mf[:, :, j]) / sd[:, :, j]), lo, hi)
                qn = torch.where(live[:, :, j], qn, qo)
                dv = (qn - qo) * df[:, :, j]
                q[:, :, j] = qn.to(torch.int16)
                V[:, :, j] += dv
                D[:, :, j - b0] = dv
                if j + 1 < b1:
                    Gb[:, :, j + 1 - b0:] -= dv[:, :, None] * H[:, None, j, j + 1:b1]
            G -= torch.bmm(D, H[:, b0:b1, :])
    return q


def hinv_upper(H, n, dk):
    """per expert: H + (dk / n) diag(H), dead diagonal -> 1, + DAMP * mean diag; returns (U f32 with H^-1 = U^T U, ok)"""
    E = H.shape[0]
    U = torch.empty_like(H)
    ok = torch.ones(E, dtype=torch.bool, device=H.device)
    for c in range(0, E, CHOL_CHUNK):
        h = damp_hessian(H[c:c + CHOL_CHUNK], n[c:c + CHOL_CHUNK], dk)
        # J H J = L L^T (J reverses the order) gives H = R R^T with R = J L J upper, so H^-1 = U^T U with
        # U = R^-1 = J L^-1 J: one Cholesky and one triangular inverse instead of Cholesky, inverse, Cholesky
        L, i1 = torch.linalg.cholesky_ex(h.flip(-1, -2))
        eye = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device).expand_as(h)
        Uc = torch.linalg.solve_triangular(L, eye, upper=False).flip(-1, -2)
        U[c:c + CHOL_CHUNK] = Uc.float()
        ok[c:c + CHOL_CHUNK] = (i1 == 0) & torch.isfinite(Uc).flatten(1).all(1)
    return U, ok


def gptq(W, U, imp, qt):
    """W (E, R, K) f32 (overwritten), U (E, K, K) upper factor of the damped H^-1, imp (E, K) imatrix (Q4_1 / Q5_0
    scales). Columns in order; at each 32-column block the scales come from ggml's rule on the current row (done columns
    quantized, the rest error-fed). Returns (q int16 (E, R, K), d (E, R, K / 32), m or None)."""
    E, R, K = W.shape
    dev = W.device
    Q = torch.empty((E, R, K), dtype=torch.int16, device=dev)
    V = torch.empty_like(W)
    d = torch.empty((E, R, K // QK), device=dev)
    m = torch.empty_like(d) if qt == QT.Q4_1 else None
    diag = torch.diagonal(U, dim1=1, dim2=2)
    dd = mm = None
    for b0 in range(0, K, LAZY):
        b1 = min(b0 + LAZY, K)
        err = torch.empty((E, R, b1 - b0), device=dev)
        for j in range(b0, b1):
            if j % QK == 0:
                blk = W[:, :, j:j + QK]
                if qt == QT.Q4_1:
                    sigma2 = (V[:, :, :j].square().sum(-1) + W[:, :, j:].square().sum(-1)) / K
                    sc, mn, _ = q4_1_search(blk, q4_1_weights(blk, imp[:, None, j:j + QK], sigma2))
                    dd, mm = f16(sc), f16(mn)
                    m[:, :, j // QK] = mm
                elif qt == QT.Q5_0:
                    sigma2 = (V[:, :, :j].square().sum(-1) + W[:, :, j:].square().sum(-1)) / K
                    sc, _ = q5_0_search(blk, q4_1_weights(blk, imp[:, None, j:j + QK], sigma2))
                    dd = f16(sc)
                else:
                    dd = f16(blk.abs().amax(-1) / 127)
                d[:, :, j // QK] = dd
                safe = torch.where(dd != 0, dd, torch.ones_like(dd))
            w = W[:, :, j]
            if qt == QT.Q4_1:
                q = torch.where(dd != 0, torch.clamp(torch.round((w - mm) / safe), 0, 15), torch.zeros_like(w))
                v = dd * q + mm
            else:
                q = torch.clamp(torch.round(w / safe), -16, 15) if qt == QT.Q5_0 else \
                    torch.clamp(torch.round(w / safe), -127, 127)
                v = dd * q
            Q[:, :, j] = q.to(torch.int16)
            V[:, :, j] = v
            e = (w - v) / diag[:, j, None]
            if j + 1 < b1:
                W[:, :, j + 1:b1] -= e[:, :, None] * U[:, None, j, j + 1:b1]
            err[:, :, j - b0] = e
        if b1 < K:
            W[:, :, b1:] -= torch.bmm(err, U[:, b0:b1, b1:])
    return Q, d, m


# ---------------------------------------------------------------------------------------------------------------------
# CPU path (numba): ggml's float32 arithmetic in ggml's order, so with no error feedback the blocks are llama-quantize's
# bit for bit. The torch path above needs sm_75+ on a GPU (the cu128 wheels have no Volta kernels); this runs anywhere.

F32 = np.float32
MAGIC = F32(12582912.0)          # 1.5 * 2^23: ggml nearest_int
RMIN, RDELTA, NMAX4 = F32(-0.9), F32(0.05), F32(15.0)
F16_MIN_NORMAL = 6.103515625e-05


@nb.njit(inline="always")
def _ni(f):
    """ggml nearest_int (round half to even) of a float32"""
    return int(F32(F32(f + MAGIC) - MAGIC))


@nb.njit(inline="always")
def _rne64(v):
    return (v + 6755399441055744.0) - 6755399441055744.0


@nb.njit(inline="always")
def _f16r(x):
    """x rounded to the nearest float16 (ties to even, as F16C), back as float32"""
    a = abs(np.float64(x))
    if a == 0.0:
        return F32(0.0)
    if a < F16_MIN_NORMAL:
        r = _rne64(a * 16777216.0) / 16777216.0
    else:
        mt, ex = math.frexp(a)
        r = math.ldexp(_rne64(mt * 2048.0), ex - 11)
    return F32(r) if x > 0 else F32(-r)


@nb.njit
def _qkx3(x, w, L, La):
    """ggml make_qkx3_quants(32, 15, x, w, L, &min, Laux, -0.9, 0.05, 36, false): (scale, min) with L filled"""
    mn = x[0]
    mx = x[0]
    sum_w = w[0]
    sum_x = F32(sum_w * x[0])
    for i in range(1, 32):
        if x[i] < mn:
            mn = x[i]
        if x[i] > mx:
            mx = x[i]
        sum_w = F32(sum_w + w[i])
        sum_x = F32(sum_x + F32(w[i] * x[i]))
    if mn > 0:
        mn = F32(0.0)
    if mx <= mn:
        for i in range(32):
            L[i] = 0
        return F32(0.0), mn
    iscale = F32(NMAX4 / F32(mx - mn))
    scale = F32(F32(1.0) / iscale)
    best = F32(0.0)
    for i in range(32):
        li = min(15, max(0, _ni(F32(iscale * F32(x[i] - mn)))))
        L[i] = li
        diff = F32(F32(F32(scale * F32(li)) + mn) - x[i])
        best = F32(best + F32(w[i] * F32(diff * diff)))
    for st in range(37):
        iscale = F32(F32(F32(RMIN + F32(RDELTA * F32(st))) + NMAX4) / F32(mx - mn))
        sl = F32(0.0)
        sl2 = F32(0.0)
        sxl = F32(0.0)
        for i in range(32):
            v = F32(iscale * F32(x[i] - mn))
            li = _ni(min(v, NMAX4)) if v > 0 else 0
            La[i] = li
            fl = F32(li)
            wl = F32(w[i] * fl)
            sl = F32(sl + wl)
            sl2 = F32(sl2 + F32(wl * fl))
            sxl = F32(sxl + F32(wl * x[i]))
        D = F32(F32(sum_w * sl2) - F32(sl * sl))
        if D > 0:
            ts = F32(F32(F32(sum_w * sxl) - F32(sum_x * sl)) / D)
            tm = F32(F32(F32(sl2 * sum_x) - F32(sl * sxl)) / D)
            if tm > 0:
                tm = F32(0.0)
                ts = F32(sxl / sl2)
            mad = F32(0.0)
            for i in range(32):
                diff = F32(F32(F32(ts * F32(La[i])) + tm) - x[i])
                mad = F32(mad + F32(w[i] * F32(diff * diff)))
            if mad < best:
                for i in range(32):
                    L[i] = La[i]
                best = mad
                scale = ts
                mn = tm
    return scale, mn


@nb.njit
def _qx16(x, w, L):
    """ggml make_qx_quants(32, 16, x, L, 1, w) as quantize_row_q5_0_impl calls it: the scale, with L filled with the
    signed levels (ggml's L - 16, -16 .. 15)"""
    mx = F32(0.0)
    amax = F32(0.0)
    for i in range(32):
        ax = abs(x[i])
        if ax > amax:
            amax = ax
            mx = x[i]
    if amax < F32(1e-15):
        for i in range(32):
            L[i] = -16
        return F32(0.0)
    iscale = F32(F32(-16.0) / mx)
    sumlx = F32(0.0)
    suml2 = F32(0.0)
    for i in range(32):
        li = min(15, max(-16, _ni(F32(iscale * x[i]))))
        L[i] = li
        fl = F32(li)
        sumlx = F32(sumlx + F32(F32(w[i] * x[i]) * fl))
        suml2 = F32(suml2 + F32(F32(w[i] * fl) * fl))
    scale = F32(sumlx / suml2) if suml2 != 0 else F32(0.0)
    best = F32(scale * sumlx)
    for k in range(QX5_NUM.shape[0]):
        iscale = F32(-QX5_NUM[k] / mx)
        sumlx = F32(0.0)
        suml2 = F32(0.0)
        for i in range(32):
            fl = F32(min(15, max(-16, _ni(F32(iscale * x[i])))))
            sumlx = F32(sumlx + F32(F32(w[i] * x[i]) * fl))
            suml2 = F32(suml2 + F32(F32(w[i] * fl) * fl))
        if suml2 > 0 and F32(sumlx * sumlx) > F32(best * suml2):
            for i in range(32):
                L[i] = min(15, max(-16, _ni(F32(iscale * x[i]))))
            scale = F32(sumlx / suml2)
            best = F32(scale * sumlx)
    return scale


@nb.njit(parallel=True)
def _rtn_cpu(W, imp, kind, Q, D, M):
    """llama-quantize's blocks of W (E, R, K) f32 with imatrix imp (E, K): Q (E, R, K) int16, D / M (E, R, K/32);
    kind as KIND (0 Q8_0, 1 Q4_1, 2 Q5_0)"""
    E, R, K = W.shape
    for idx in nb.prange(E * R):
        e = idx // R
        r = idx - e * R
        w = W[e, r]
        xb = np.empty(32, np.float32)
        wb = np.empty(32, np.float32)
        L = np.empty(32, np.int32)
        La = np.empty(32, np.int32)
        s = F32(0.0)
        for t in range(K):
            s = F32(s + F32(w[t] * w[t]))
        sigma2 = F32(s / F32(K))
        for b in range(K // 32):
            j = b * 32
            if kind == 1:
                for t in range(32):
                    xb[t] = w[j + t]
                    wb[t] = F32(imp[e, j + t] * F32(math.sqrt(F32(sigma2 + F32(xb[t] * xb[t])))))
                sc, mn = _qkx3(xb, wb, L, La)
                D[e, r, b] = _f16r(sc)
                M[e, r, b] = _f16r(mn)
                for t in range(32):
                    Q[e, r, j + t] = L[t]
            elif kind == 2:
                for t in range(32):
                    xb[t] = w[j + t]
                    wb[t] = F32(imp[e, j + t] * F32(math.sqrt(F32(sigma2 + F32(xb[t] * xb[t])))))
                D[e, r, b] = _f16r(_qx16(xb, wb, L))
                M[e, r, b] = F32(0.0)
                for t in range(32):
                    Q[e, r, j + t] = L[t]
            else:
                amax = F32(0.0)
                for t in range(32):
                    amax = max(amax, abs(w[j + t]))
                d = F32(amax / F32(127.0))
                inv = F32(F32(1.0) / d) if d != 0 else F32(0.0)
                D[e, r, b] = _f16r(d)
                M[e, r, b] = F32(0.0)
                for t in range(32):
                    x0 = F32(w[j + t] * inv)
                    a0 = int(math.floor(abs(x0) + 0.5))      # roundf: half away from zero
                    Q[e, r, j + t] = a0 if x0 >= 0 else -a0


@nb.njit(parallel=True)
def _gptq_block(W, U, imp, kind, Q, D, M, done2, Err, b0, b1, TR):
    """columns b0 .. b1 of gptq() on the CPU (the lazy block): tiles of TR rows of one expert share each row of U; the
    scaled errors go to Err (E, R, b1 - b0) for the caller's rank update of the columns after b1. done2 (E, R) f64 keeps
    the sum of squares of the quantized values so far (Q4_1 / Q5_0 sigma2). kind as KIND."""
    E, R, K = W.shape
    nt = (R + TR - 1) // TR
    for idx in nb.prange(E * nt):
        e = idx // nt
        r0 = (idx - e * nt) * TR
        nr = min(TR, R - r0)
        xb = np.empty(32, np.float32)
        wb = np.empty(32, np.float32)
        L = np.empty(32, np.int32)
        La = np.empty(32, np.int32)
        dd = np.zeros(TR, np.float32)
        mm = np.zeros(TR, np.float32)
        for j in range(b0, b1):
            if j % 32 == 0:
                b = j // 32
                for rr in range(nr):
                    w = W[e, r0 + rr]
                    if kind != 0:
                        s = done2[e, r0 + rr]
                        for t in range(j, K):
                            s += np.float64(w[t]) * np.float64(w[t])
                        sigma2 = F32(s / K)
                        for t in range(32):
                            xb[t] = w[j + t]
                            wb[t] = F32(imp[e, j + t] * F32(math.sqrt(F32(sigma2 + F32(xb[t] * xb[t])))))
                        if kind == 1:
                            sc, mn = _qkx3(xb, wb, L, La)
                            dd[rr] = _f16r(sc)
                            mm[rr] = _f16r(mn)
                        else:
                            dd[rr] = _f16r(_qx16(xb, wb, L))
                            mm[rr] = F32(0.0)
                    else:
                        amax = F32(0.0)
                        for t in range(32):
                            amax = max(amax, abs(w[j + t]))
                        dd[rr] = _f16r(F32(amax / F32(127.0)))
                        mm[rr] = F32(0.0)
                    D[e, r0 + rr, b] = dd[rr]
                    M[e, r0 + rr, b] = mm[rr]
            ujj = U[e, j, j]
            urow = U[e, j]
            for rr in range(nr):
                w = W[e, r0 + rr]
                d = dd[rr]
                m = mm[rr]
                q = 0
                if d != 0:
                    f = F32((w[j] - m) / d)
                    f = min(F32(1e6), max(F32(-1e6), f))
                    if kind == 1:
                        q = min(15, max(0, _ni(f)))
                    elif kind == 2:
                        q = min(15, max(-16, _ni(f)))
                    else:
                        q = min(127, max(-127, _ni(f)))
                v = F32(F32(d * F32(q)) + m)
                Q[e, r0 + rr, j] = q
                done2[e, r0 + rr] += np.float64(v) * np.float64(v)
                err = F32(F32(w[j] - v) / ujj)
                Err[e, r0 + rr, j - b0] = err
                for t in range(j + 1, b1):
                    w[t] -= err * urow[t]


def _tile(E, R):
    return int(max(1, min(32, (E * R) // (4 * nb.get_num_threads()))))


def rtn_cpu(W, imp, qt):
    """rtn() bit-exact on the CPU: numpy / CPU torch in, torch (q, d, m) out"""
    W = np.ascontiguousarray(W.numpy() if isinstance(W, torch.Tensor) else W, dtype=np.float32)
    imp = np.ascontiguousarray(imp.numpy() if isinstance(imp, torch.Tensor) else imp, dtype=np.float32)
    E, R, K = W.shape
    Q = np.empty((E, R, K), np.int16)
    D = np.empty((E, R, K // QK), np.float32)
    M = np.empty_like(D)
    _rtn_cpu(W, imp, KIND[qt], Q, D, M)
    return torch.from_numpy(Q), torch.from_numpy(D), (torch.from_numpy(M) if qt == QT.Q4_1 else None)


def gptq_cpu(W, U, imp, qt):
    """gptq() on the CPU (numba): numpy / CPU torch inputs, W (f32, contiguous) overwritten; returns torch (q, d, m)"""
    W = W.numpy() if isinstance(W, torch.Tensor) else W
    U = np.ascontiguousarray(U.numpy() if isinstance(U, torch.Tensor) else U, dtype=np.float32)
    imp = np.ascontiguousarray(imp.numpy() if isinstance(imp, torch.Tensor) else imp, dtype=np.float32)
    assert W.dtype == np.float32 and W.flags.c_contiguous
    E, R, K = W.shape
    Q = np.empty((E, R, K), np.int16)
    D = np.empty((E, R, K // QK), np.float32)
    M = np.empty_like(D)
    done2 = np.zeros((E, R), np.float64)
    Wt, Ut = torch.from_numpy(W), torch.from_numpy(U)
    tr = _tile(E, R)
    for b0 in range(0, K, LAZY):
        b1 = min(b0 + LAZY, K)
        Err = np.empty((E, R, b1 - b0), np.float32)
        _gptq_block(W, U, imp, KIND[qt], Q, D, M, done2, Err, b0, b1, tr)
        if b1 < K:   # the block's errors reach the later columns through one batched matmul (MKL)
            Wt[:, :, b1:] -= torch.bmm(torch.from_numpy(Err), Ut[:, b0:b1, b1:])
    return torch.from_numpy(Q), torch.from_numpy(D), (torch.from_numpy(M) if qt == QT.Q4_1 else None)


# ---------------------------------------------------------------------------------------------------------------------
# model plumbing


def layer_of(name):
    mt = re.match(r"blk\.(\d+)\.", name)
    return int(mt.group(1)) if mt else None


def glu_groups(fold_map):
    """fold-map glu groups with a gate weight, by layer"""
    by = {}
    for g in json.loads(Path(fold_map).read_text())["glu"]:
        if not g.get("gate") or g.get("act") not in ACT:
            continue
        by.setdefault(layer_of(g["up"]), []).append(g)
    return by


def float_rows(t, r0, n, dev):
    """rows r0 .. r0+n of every expert of a float (F32 / F16 / BF16) reader tensor as (E, n, K) f32 torch"""
    a = np.asarray(t.data)
    a = np.ascontiguousarray((a[None] if a.ndim == 2 else a)[:, r0:r0 + n])
    if t.tensor_type == QT.BF16:        # the reader gives BF16 as raw bytes
        return torch.from_numpy(a).to(dev).view(torch.bfloat16).float()
    if t.tensor_type not in (QT.F16, QT.F32):
        raise ValueError(f"{t.name}: {t.tensor_type.name} is not a float type")
    return torch.from_numpy(a).to(dev).float()


def imatrix_imp(imat, name, E, K, dev):
    """what llama-quantize uses: in_sum2 / counts per expert, 1 where the count is 0 (or the entry is missing)"""
    e = imat.get(name)
    if e is None:
        return torch.ones((E, K), device=dev)
    s2 = np.asarray(e[0], dtype=np.float64).reshape(E, K)
    c = np.asarray(e[1], dtype=np.float64).reshape(-1)
    v = np.where(c[:, None] > 0, s2 / np.maximum(c, 1)[:, None], 1.0)
    return torch.from_numpy(v.astype(np.float32)).to(dev)


def load_imatrix(path):
    r = GGUFReader(path, "r")
    raw = {t.name: t for t in r.tensors}
    return {n[:-len(".in_sum2")]: (raw[n].data, raw[n[:-len(".in_sum2")] + ".counts"].data)
            for n in raw if n.endswith(".in_sum2")}


class Dump:
    def __init__(self, path):
        self.path = Path(path)
        meta = (self.path / "meta.txt").read_text().split()
        self.n_tok, self.n_embd, self.n_ctx = int(meta[0]), int(meta[1]), int(meta[3])

    def x(self, L, dev, rows=None):
        a = np.memmap(self.path / f"x-{L}.f32", np.float32, "r", shape=(self.n_tok, self.n_embd))
        return torch.from_numpy(np.ascontiguousarray(a if rows is None else a[rows])).to(dev)

    def logits(self, L, dev, rows=None):
        n_exp = os.path.getsize(self.path / f"z-{L}.f32") // (4 * self.n_tok)
        z = np.memmap(self.path / f"z-{L}.f32", np.float32, "r", shape=(self.n_tok, n_exp))
        return torch.from_numpy(np.ascontiguousarray(z if rows is None else z[rows])).to(dev), n_exp

    def topk(self, L, k, dev, rows=None):
        z, n_exp = self.logits(L, dev, rows)
        return torch.topk(z, k, dim=1).indices, n_exp

    def route(self, L, k, dev, gating, norm, rows=None):
        """(top-k ids (N, k), their routing weights (N, k), n_exp): gating 'softmax' or 'sigmoid' of the logits"""
        z, n_exp = self.logits(L, dev, rows)
        p = torch.sigmoid(z) if gating == "sigmoid" else torch.softmax(z, dim=1)
        w, ids = torch.topk(p, k, dim=1)
        if norm:
            w = w / w.sum(1, keepdim=True).clamp(min=1e-20)
        return ids, w, n_exp


def token_lists(ids, E, w=None):
    """routing ids (N, k) -> per expert sorted token indices; with w (N, k) also (indices, weights) per expert"""
    N, k = ids.shape
    flat = ids.reshape(-1)
    tok = torch.arange(N, device=ids.device).repeat_interleave(k)
    order = torch.argsort(flat, stable=True)
    cnt = torch.bincount(flat, minlength=E).tolist()
    toks = tok[order]
    ws = w.reshape(-1)[order] if w is not None else None
    out, wout, o = [], [], 0
    for c in cnt:
        out.append(toks[o:o + c])
        if ws is not None:
            wout.append(ws[o:o + c])
        o += c
    return (out, wout) if w is not None else out


def group_hessians(g, src, X, toks, dev, Xt=None, wts=None):
    """(Hx (E, K, K), Hh (E, F, F), n (E,), Wg, Wu, Cx, Ch) for a glu group; toks None = every token for every expert
    (dense). With Xt (the reference model's inputs of the same tokens) also the cross terms Cx = (Xt - X)^T X and
    Ch = (h_t - h)^T h of the asymmetric fit (else None). wts: per expert the routing weights of its tokens; each token
    then counts with w^2, and n is the effective token count (for the shrinkage)."""
    E = g["experts"] or 1
    F = g["n_ff"]
    Wg = float_rows(src[g["gate"]], g["gate_row0"], F, dev)
    Wu = float_rows(src[g["up"]], g["up_row0"], F, dev)
    act = ACT[g["act"]]
    K = X.shape[1]
    Hx = torch.zeros((E, K, K), device=dev)
    Hh = torch.zeros((E, F, F), device=dev)
    Cx = torch.zeros((E, K, K), device=dev) if Xt is not None else None
    Ch = torch.zeros((E, F, F), device=dev) if Xt is not None else None
    n = torch.zeros(E, device=dev)
    for e in range(E):
        Xe = X if toks is None else X[toks[e]]
        if Xe.shape[0] == 0:
            continue
        n[e] = Xe.shape[0]
        h = act(Xe @ Wg[e].T) * (Xe @ Wu[e].T)
        we = wts[e][:, None] if wts is not None else None
        if we is not None:   # the shrinkage counts effective tokens: (sum w^2)^2 / sum w^4 (Kish)
            w2 = we.square()
            n[e] = w2.sum().square() / w2.square().sum().clamp(min=1e-30)
        Xw, hw = (Xe * we, h * we) if we is not None else (Xe, h)
        Hx[e] = Xw.T @ Xw
        Hh[e] = hw.T @ hw
        if Xt is not None:
            Xte = Xt if toks is None else Xt[toks[e]]
            ht = act(Xte @ Wg[e].T) * (Xte @ Wu[e].T)
            dx, dh = Xte - Xe, ht - h
            if we is not None:
                dx, dh = dx * we, dh * we
            Cx[e] = dx.T @ Xw
            Ch[e] = dh.T @ hw
    return Hx, Hh, n, Wg, Wu, Cx, Ch


def qep_shift(W, C, U, alpha):
    """alpha * W C H^-1 with H^-1 = U^T U (the factor hinv_upper returns): the asymmetric-fit move of W (E, R, K)"""
    return alpha * torch.bmm(torch.bmm(torch.bmm(W, C), U.transpose(1, 2)), U)


def group_tensors(g):
    """(tensor name, input kind) for the group: gate/up read x, down reads h; a merged gate_up is one tensor"""
    out = [(g["up"], "x")]
    if g["gate"] != g["up"]:
        out.append((g["gate"], "x"))
    out.append((g["down"], "h"))
    return out


def arm_blocks(t, qt):
    a = np.array(t.data)
    a = a[None] if a.ndim == 2 else a
    return a.view(BLOCK[qt]).reshape(a.shape[0], a.shape[1], -1)


# ---------------------------------------------------------------------------------------------------------------------
# run: every glu group of every layer, written into copies of the arms


def wants_group(mode, g):
    """--groups: GPTQ on every glu group (all), on the dense ones only (dense: no experts, e.g. a shared expert), or on
    the routed ones only (routed)"""
    return mode == "all" or (mode == "dense") == (not g["experts"])


def eligible(cfg, g, qt):
    """a tensor of group g stored as qt gets GPTQ: a type GPTQ supports, in --types (all groups) and, in a routed group,
    in --routed-types"""
    name = qt.name.lower()
    return (qt in BLOCK and (not cfg["types"] or name in cfg["types"])
            and (not g["experts"] or not cfg["routed_types"] or name in cfg["routed_types"]))


def wants_down(mode, g):
    """--down: GPTQ on the down tensor of every glu group (all), of dense groups only (dense), or of none"""
    return mode == "all" or (mode == "dense" and not g["experts"])


def gptq_on(dev):
    """the GPTQ kernel for a device: numba on the CPU, torch on a GPU (sm_75+ for the current torch wheels)"""
    return gptq_cpu if dev.type == "cpu" else gptq


def worker(cfg, device, layers):
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(dev)
    run_gptq = gptq_on(dev)
    src = {t.name: t for t in GGUFReader(cfg["src"], "r").tensors}
    arms = [({t.name: t for t in GGUFReader(a, "r").tensors}, o) for a, o in cfg["arms"]]
    imat = load_imatrix(cfg["imatrix"])
    dump = Dump(cfg["dump"])
    tdump = Dump(cfg["teacher_dump"]) if cfg.get("teacher_dump") else None
    if tdump:
        assert (tdump.n_tok, tdump.n_embd) == (dump.n_tok, dump.n_embd), "teacher dump: other tokens or width"
    alpha = cfg.get("qep_alpha", 0.0) if tdump else 0.0
    groups = glu_groups(cfg["fold_map"])
    stats = []
    for L in layers:
        t0 = time.time()
        X = dump.x(L, dev)
        Xt = tdump.x(L, dev) if alpha else None
        th = tc = tq = 0.0
        for g in groups.get(L, []):
            todo = [(name, kind) for name, kind in group_tensors(g)
                    if wants_group(cfg["groups"], g) and (kind == "x" or wants_down(cfg["down"], g))
                    and any(eligible(cfg, g, arm[name].tensor_type) for arm, _ in arms)]
            if not todo:
                continue            # every tensor of this group keeps the arm's blocks: no Hessians needed
            E = g["experts"] or 1
            toks = wts = None
            t1 = time.time()
            if g["experts"] and cfg.get("route_weight"):
                ids, w, n_exp = dump.route(L, cfg["topk"], dev, cfg["gating"], cfg["weights_norm"])
                assert n_exp == E, (g["up"], n_exp, E)
                toks, wts = token_lists(ids, E, w)
            elif g["experts"]:
                ids, n_exp = dump.topk(L, cfg["topk"], dev)
                assert n_exp == E, (g["up"], n_exp, E)
                toks = token_lists(ids, E)
            Hx, Hh, n, _, _, Cx, Ch = group_hessians(g, src, X, toks, dev, Xt, wts)
            t2 = time.time()
            Ux, okx = hinv_upper(Hx, n, cfg["dk"])
            del Hx
            Uh, okh = hinv_upper(Hh, n, cfg["dk"])
            del Hh
            t3 = time.time()
            th, tc = th + t2 - t1, tc + t3 - t2
            for name, kind in todo:
                U, ok = (Ux, okx) if kind == "x" else (Uh, okh)
                C = Cx if kind == "x" else Ch
                use = (ok & (n > 0)).cpu().numpy()
                for arm, out in arms:
                    t = arm[name]
                    qt = t.tensor_type
                    if not eligible(cfg, g, qt):
                        continue    # not a GPTQ type, or not one --types / --routed-types allows: keeps its blocks
                    t4 = time.time()
                    W = float_rows(src[name], 0, src[name].data.shape[-2], dev)
                    K = W.shape[-1]
                    if C is not None:
                        okm = (ok & (n > 0)).to(W.dtype)[:, None, None]
                        W += okm * torch.nan_to_num(qep_shift(W, C, U, alpha))
                    q, d, m = run_gptq(W, U, imatrix_imp(imat, name, E, K, dev), qt)
                    tq += time.time() - t4
                    blocks = arm_blocks(t, qt)
                    new = pack(qt, q, d, m)
                    blocks[use] = new[use]
                    with open(out, "r+b") as f:
                        f.seek(int(t.data_offset))
                        f.write(blocks.tobytes())
                    stats.append({"tensor": name, "type": qt.name, "experts": int(E), "patched": int(use.sum()),
                                  "tokens_min": int(n.min()), "tokens_median": int(n.median())})
            del Ux, Uh, Cx, Ch
        del X, Xt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"{device}: layer {L} done ({time.time() - t0:.1f} s: hessians {th:.1f}, cholesky {tc:.1f}, gptq {tq:.1f})")
    return stats


def worker_entry(cfg, device, layers, q):
    try:
        q.put(("ok", worker(cfg, device, layers)))
    except BaseException as ex:  # noqa: BLE001
        import traceback
        q.put(("err", f"{device}: {ex!r}\n{traceback.format_exc()}"))


def cmd_run(a):
    r = GGUFReader(a.src, "r")
    arch = r.fields["general.architecture"].contents()
    topk = int(r.fields[f"{arch}.expert_used_count"].contents()) if f"{arch}.expert_used_count" in r.fields else 0
    arms = []
    for spec in a.arm:
        arm, out = spec.split("=", 1)
        tmp = out + ".tmp"
        log(f"copy {arm} -> {tmp}")
        shutil.copyfile(arm, tmp)
        arms.append((arm, tmp))
    gf = r.fields.get(f"{arch}.expert_gating_func")
    wn = r.fields.get(f"{arch}.expert_weights_norm")
    gating = "sigmoid" if gf is not None and int(gf.contents()) == 2 else "softmax"   # llama_expert_gating_func_type
    weights_norm = bool(wn.contents()) if wn is not None else True
    cfg = {"src": a.src, "fold_map": a.fold_map, "dump": a.dump, "imatrix": a.imatrix, "arms": arms, "topk": topk,
           "dk": a.dk, "down": a.down, "types": a.types, "groups": a.groups, "routed_types": a.routed_types,
           "teacher_dump": a.teacher_dump, "qep_alpha": a.qep_alpha, "route_weight": a.route_weight,
           "gating": gating, "weights_norm": weights_norm}
    if a.route_weight:
        log(f"routing weights: {gating} of the logits over the top {topk}" + (", renormalized" if weights_norm else ""))
    layers = sorted(glu_groups(a.fold_map))
    t0 = time.time()
    if a.device == "cpu":
        stats = worker(cfg, "cpu", layers)
    else:   # one process per GPU, layers interleaved
        import multiprocessing as mp
        devs = [d.strip() for d in a.device.split(",")]
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=worker_entry, args=(cfg, d, layers[i::len(devs)], q)) for i, d in enumerate(devs)]
        for p in procs:
            p.start()
        stats, errs = [], []
        for _ in procs:
            kind, v = q.get()
            (stats.extend if kind == "ok" else errs.append)(v)
        for p in procs:
            p.join()
        if errs:
            raise RuntimeError("\n".join(errs))
    for (arm, tmp), spec in zip(arms, a.arm):
        os.replace(tmp, spec.split("=", 1)[1])
    rep = {"seconds": round(time.time() - t0, 1), "dk": a.dk, "down": a.down, "types": a.types, "groups": a.groups,
           "routed_types": a.routed_types, "teacher_dump": a.teacher_dump, "qep_alpha": a.qep_alpha if a.teacher_dump else 0.0,
           "route_weight": a.route_weight, "tensors": stats}
    Path(a.report).write_text(json.dumps(rep, indent=1))
    full = sum(1 for x in stats if x["patched"] == x["experts"])
    log(f"{len(stats)} tensors rewritten ({full} with every expert) in {rep['seconds']} s -> {a.report}")


# ---------------------------------------------------------------------------------------------------------------------
# check: one layer, calibration on the first tokens, error on the rest


def cmd_check(a):
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    src = {t.name: t for t in GGUFReader(a.src, "r").tensors}
    r = GGUFReader(a.src, "r")
    arch = r.fields["general.architecture"].contents()
    topk = int(r.fields[f"{arch}.expert_used_count"].contents()) if f"{arch}.expert_used_count" in r.fields else 0
    arms = [{t.name: t for t in GGUFReader(x, "r").tensors} for x in a.arm]
    imat = load_imatrix(a.imatrix)
    dump = Dump(a.dump)
    if a.test_every:
        # held out: every test_every-th chunk over the whole text, the same set at any --calib-tokens; calibration:
        # calib_tokens / n_ctx of the other chunks, spread over the text
        nc = dump.n_ctx
        ch = np.arange(dump.n_tok // nc)
        held = ch % a.test_every == a.test_every - 1
        rest = ch[~held]
        n_cal = min(len(rest), max(1, a.calib_tokens // nc))
        cch = rest[np.unique(np.linspace(0, len(rest) - 1, n_cal).round().astype(int))]
        cal = (cch[:, None] * nc + np.arange(nc)).ravel()
        test = (ch[held][:, None] * nc + np.arange(nc)).ravel()
    else:
        cal = np.arange(a.calib_tokens)
        test = np.arange(a.calib_tokens, dump.n_tok)
    log(f"layer {a.layer}: calibration {len(cal)} tokens, held out {len(test)}, dk {a.dk:g}")
    Xc, Xt = dump.x(a.layer, dev, cal), dump.x(a.layer, dev, test)
    res = {}
    for g in glu_groups(a.fold_map)[a.layer]:
        E = g["experts"] or 1
        tc = tt = None
        sel = list(range(E))
        if g["experts"]:
            ids, _ = dump.topk(a.layer, topk, dev, cal)
            tc = token_lists(ids, E)
            ids, _ = dump.topk(a.layer, topk, dev, test)
            tt = token_lists(ids, E)
            if a.experts and a.experts < E:
                ranked = np.argsort([len(x) for x in tc], kind="stable")
                sel = sorted({int(ranked[i]) for i in np.linspace(0, E - 1, a.experts).round().astype(int)})
        Hx, Hh, n, Wg, Wu, _, _ = group_hessians(g, src, Xc, tc, dev)
        si = torch.tensor(sel, device=dev)
        n_med = float(n[si].float().median())
        log(f"{g.get('gate', 'group')}: {len(sel)} of {E} experts, calibration tokens per expert median {n_med:.0f}")
        Ux, okx = hinv_upper(Hx[si], n[si], a.dk)
        Uh, okh = hinv_upper(Hh[si], n[si], a.dk)
        if a.cd_sweeps:
            Hdx, Hdh = (damp_hessian(h[si], n[si], a.dk).float() for h in (Hx, Hh))
        del Hx, Hh
        act = ACT[g["act"]]
        for name, kind in group_tensors(g):
            U = Ux if kind == "x" else Uh
            W = float_rows(src[name], 0, src[name].data.shape[-2], dev)[si]
            K = W.shape[-1]
            imp = imatrix_imp(imat, name, E, K, dev)[si]
            for arm in arms:
                t = arm[name]
                qt = t.tensor_type
                if qt not in BLOCK:
                    continue
                ab = arm_blocks(t, qt)[sel]
                qa, da, ma = unpack(qt, ab, dev)
                qr, dr, mr = rtn_cpu(W.cpu(), imp.cpu(), qt) if dev.type == "cpu" else rtn(W, imp, qt)
                same = float((pack(qt, qr, dr, mr) == ab).mean())
                qg, dg, mg = gptq_on(dev)(W.clone(), U, imp, qt)
                qg, dg = qg.to(dev), dg.to(dev)
                mg = mg.to(dev) if mg is not None else None
                Vs = {"arm": dequant(qa, da, ma), "gptq": dequant(qg, dg, mg)}
                if a.cd_sweeps:
                    Hd = Hdx if kind == "x" else Hdh
                    Vs["gptq+cd"] = dequant(refine_cd(W, Hd, qg, dg, mg, qt, a.cd_sweeps), dg, mg)
                    Vs["arm+cd"] = dequant(refine_cd(W, Hd, qa, da, ma, qt, a.cd_sweeps), da, ma)
                # relative output error on the held-out tokens and (with --cd-sweeps) on the calibration tokens
                sets = [("test", Xt, tt)] + ([("calib", Xc, tc)] if a.cd_sweeps else [])
                err = {}
                for sname, X, toks in sets:
                    num, den = dict.fromkeys(Vs, 0.0), 0.0
                    for i, e in enumerate(sel):
                        Xe = X if toks is None else X[toks[e]]
                        if Xe.shape[0] == 0:
                            continue
                        if kind == "h":
                            Xe = act(Xe @ Wg[e].T) * (Xe @ Wu[e].T)
                        den += float((Xe @ W[i].T).double().square().sum())
                        for k, V in Vs.items():
                            num[k] += float((Xe @ (W[i] - V[i]).T).double().square().sum())
                    err[sname] = {k: v / den for k, v in num.items()}
                key = f"{name} {qt.name}"
                ht = err["test"]
                res[key] = {"rtn_equals_arm": same, "arm": ht["arm"], "gptq": ht["gptq"],
                            "change": ht["gptq"] / ht["arm"] - 1, "experts": len(sel),
                            "chol_ok": int((okx if kind == "x" else okh).sum()), "err": err,
                            "calib_tokens": len(cal), "tokens_per_expert_median": n_med, "dk": a.dk}
                extra = "".join(f", {k} {100 * (ht[k] / ht['arm'] - 1):+.1f}%" for k in Vs if k not in ("arm", "gptq"))
                if "calib" in err:
                    hc = err["calib"]
                    extra += " (calibration tokens: " + ", ".join(f"{k} {100 * (hc[k] / hc['arm'] - 1):+.1f}%"
                                                                  for k in Vs if k != "arm") + ")"
                log(f"{key}: llama-quantize blocks reproduced {100 * same:.2f}%, held-out err arm {ht['arm']:.3e}, "
                    f"gptq {100 * res[key]['change']:+.1f}%{extra}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        p = sp.add_parser(name)
        p.add_argument("src")
        p.add_argument("fold_map")
        p.add_argument("dump")
        p.add_argument("imatrix")
        p.add_argument("--arm", action="append", required=True,
                       help="run: ARM=OUT (repeatable); check: an arm file (repeatable)")
        p.add_argument("--dk", type=float, default=1024.0, help="diagonal shrinkage in pseudo-tokens")
    p = sp.choices["run"]
    p.add_argument("--device", default="cpu",
                   help="cpu (numba, one process) or a comma list of torch GPUs (cuda:0,cuda:1,..., sm_75 or newer)")
    p.add_argument("--report", default="gptq-report.json")
    p.add_argument("--down", choices=("all", "dense", "none"), default="all",
                   help="which glu groups' down tensors get GPTQ: all, dense groups only (no experts), or none; the "
                        "others keep the arm's blocks")
    p.add_argument("--types", type=lambda v: [x.strip().lower() for x in v.split(",") if x.strip()], default=[],
                   help="only tensors the arm stores in these types get GPTQ, e.g. q4_1 (default: every type GPTQ "
                        "supports); the others keep the arm's blocks")
    p.add_argument("--groups", choices=("all", "dense", "routed"), default="all",
                   help="which glu groups get GPTQ at all: every one, the dense ones only (no experts, e.g. a shared "
                        "expert) or the routed ones only; --down and --types still apply inside them")
    p.add_argument("--routed-types", type=lambda v: [x.strip().lower() for x in v.split(",") if x.strip()], default=[],
                   help="like --types, but only for routed groups (experts); dense groups are not filtered by it. "
                        "v100quant passes q4_1,q5_0: GPTQ helped Q4_1 and Q5_0 experts and hurt Q8_0 ones")
    p.add_argument("--teacher-dump",
                   help="router dump of a reference model (e.g. the all-high arm) over the same calibration chunks: "
                        "asymmetric fit toward its outputs (QEP / GPTAQ)")
    p.add_argument("--route-weight", action="store_true",
                   help="routed experts: weight each calibration token by its routing weight squared in the Hessian")
    p.add_argument("--qep-alpha", type=float, default=0.5,
                   help="share of the asymmetric-fit move applied before GPTQ (with --teacher-dump; 1 = the full "
                        "least-squares move, 0 = plain GPTQ)")
    p = sp.choices["check"]
    p.add_argument("--layer", type=int, required=True)
    p.add_argument("--calib-tokens", type=int, required=True)
    p.add_argument("--experts", type=int, default=0, help="test this many experts spread over usage (0 = all)")
    p.add_argument("--test-every", type=int, default=0,
                   help="hold out every Nth chunk of the dump (the same tokens at any --calib-tokens) and take the "
                        "calibration chunks spread over the others; 0 = calibration is the first --calib-tokens tokens "
                        "and the rest is held out")
    p.add_argument("--cd-sweeps", type=int, default=0,
                   help="also refine GPTQ's and the arm's levels by this many coordinate-descent sweeps on GPTQ's "
                        "objective (block scales fixed) and report them, plus the errors on the calibration tokens")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out")
    a = ap.parse_args()
    {"run": cmd_run, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
