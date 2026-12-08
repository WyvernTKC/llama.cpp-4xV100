#!/usr/bin/env python3
"""ara.py checks on the CPU (torch): the batched objective against heretic's per-module formula (dense W + B A, its row
norms, cdist + topk), padding invariance, and the batched L-BFGS against torch.optim.LBFGS on separable problems."""

import sys
from pathlib import Path

import torch
import torch.linalg as LA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ara  # noqa: E402

torch.manual_seed(0)
DT = torch.float64


def heretic_loss(W, xg, xb, A, B, p):
    """heretic modifiers/ara.py objective for one module (outputs from the float weight, like its good/bad_product)"""
    good, bad = xg @ W.T, xb @ W.T
    ng = good + (xg @ A.T) @ B.T
    nb = bad + (xb @ A.T) @ B.T
    if p["row_norms"]:
        s = LA.vector_norm(W, dim=1) / LA.vector_norm(W + B @ A, dim=1)
        ng, nb = ng * s, nb * s
    k = min(p["k"], len(xg), len(xb))

    def knn(a, b):
        return torch.cdist(a, b).topk(k, dim=1, largest=False).values.mean(1)
    pres = ((ng - good) ** 2).mean()
    steer = knn(nb, good).mean() - p["c"] * knn(nb, bad).mean()
    return p["w_pres"] * pres + p["w_steer"] * steer


def batched_fn(Ws, sets, p):
    E = len(sets)
    n_in = Ws.shape[2]
    Gm, Bm = max(len(g) for _, g in sets), max(len(b) for b, _ in sets)
    Xg, Xb = torch.zeros(E, Gm, n_in, dtype=DT), torch.zeros(E, Bm, n_in, dtype=DT)
    mg, mb, kE = torch.zeros(E, Gm, dtype=DT), torch.zeros(E, Bm, dtype=DT), torch.zeros(E, dtype=DT)
    for i, (xb, xg) in enumerate(sets):
        Xg[i, :len(xg)], mg[i, :len(xg)] = xg, 1
        Xb[i, :len(xb)], mb[i, :len(xb)] = xb, 1
        kE[i] = min(p["k"], len(xg), len(xb))
    return ara.make_objective(torch, Ws, Xg, mg, Xb, mb, kE, p)


def batched(Ws, sets, A, B, p):
    E = len(sets)
    n_in = Ws.shape[2]
    Gm, Bm = max(len(g) for _, g in sets), max(len(b) for b, _ in sets)
    Xg, Xb = torch.zeros(E, Gm, n_in, dtype=DT), torch.zeros(E, Bm, n_in, dtype=DT)
    mg, mb, kE = torch.zeros(E, Gm, dtype=DT), torch.zeros(E, Bm, dtype=DT), torch.zeros(E, dtype=DT)
    for i, (xb, xg) in enumerate(sets):
        Xg[i, :len(xg)], mg[i, :len(xg)] = xg, 1
        Xb[i, :len(xb)], mb[i, :len(xb)] = xb, 1
        kE[i] = min(p["k"], len(xg), len(xb))
    return ara.make_objective(torch, Ws, Xg, mg, Xb, mb, kE, p)(A, B)


def test_objective():
    n_out, n_in, r = 24, 16, 5
    for row_norms in (True, False):
        p = {"w_pres": 0.7, "w_steer": 0.3, "c": 0.8, "k": 4, "row_norms": row_norms}
        counts = [(7, 9), (3, 2), (12, 5)]   # (bad, good) per block; block 1 caps k at 2
        Ws = torch.randn(3, n_out, n_in, dtype=DT)
        sets = [(torch.randn(nb, n_in, dtype=DT), torch.randn(ng, n_in, dtype=DT)) for nb, ng in counts]
        A = torch.randn(3, r, n_in, dtype=DT) * 0.3
        B = torch.randn(3, n_out, r, dtype=DT) * 0.3
        got = batched(Ws, sets, A, B, p)
        ref = torch.stack([heretic_loss(Ws[i], sets[i][1], sets[i][0], A[i], B[i], p) for i in range(3)])
        err = float((got - ref).abs().max())
        sub = torch.tensor([2, 0])
        f = batched_fn(Ws, sets, p)
        err_sub = float((f(A[sub], B[sub], sub) - got[sub]).abs().max())
        assert err_sub < 1e-12, err_sub
        assert err < 1e-9, (row_norms, got, ref)
        print(f"objective row_norms={row_norms}: max |batched - heretic| {err:.2e}")


if __name__ == "__main__":
    test_objective()
    # LBFGS check with a per-block closure that shares the batched function's data
    E, n_out, n_in, r = 4, 12, 10, 3
    g = torch.Generator().manual_seed(1)
    T = torch.randn(E, n_out, n_in, dtype=DT, generator=g) * 0.2
    X = torch.randn(E, 30, n_in, dtype=DT, generator=g)
    scale = torch.tensor([1.0, 3.0, 0.3, 10.0], dtype=DT)

    def fun(A, B, idx=None):
        idx = torch.arange(E) if idx is None else idx
        D = B @ A - T[idx]
        return scale[idx] * ((X[idx] @ D.transpose(1, 2)) ** 2).mean((1, 2))

    def fun_one(a, b, e):
        D = b[0] @ a[0] - T[e]
        return scale[e] * ((X[e] @ D.T) ** 2).mean()

    A0 = torch.randn(E, r, n_in, dtype=DT, generator=g) * 0.3
    B0 = torch.zeros(E, n_out, r, dtype=DT)
    A, B, st = ara.lbfgs(torch, fun, A0, B0, iters=300, max_evals=900)
    got = fun(A, B)
    for e in range(E):
        a = A0[e:e + 1].clone().requires_grad_(True)
        b = B0[e:e + 1].clone().requires_grad_(True)
        opt = torch.optim.LBFGS([a, b], lr=1, max_iter=300, max_eval=900, history_size=10,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l_ = fun_one(a, b, e)
            l_.backward()
            return l_
        opt.step(closure)
        ref = float(fun_one(a, b, e))
        print(f"lbfgs block {e}: batched {float(got[e]):.3e} torch {ref:.3e} (start {float(st['loss0'][e]):.3e})")
        assert float(got[e]) <= 1e-6 * float(st["loss0"][e]) or float(got[e]) <= 1.5 * ref + 1e-12, e
    print(f"lbfgs: {st['iters']} iterations, {st['evals']} evaluations")
    # heretic's budget on an ARA-shaped problem: the batched fit must lower every block's loss
    p = {"w_pres": 0.5, "w_steer": 0.2, "c": 0.6, "k": 5, "row_norms": True}
    Ws = torch.randn(3, 32, 16, dtype=DT)
    sets = [(torch.randn(nb, 16, dtype=DT), torch.randn(ng, 16, dtype=DT)) for nb, ng in [(20, 25), (6, 4), (9, 30)]]
    Gm, Bm = 30, 20
    Xg, Xb = torch.zeros(3, Gm, 16, dtype=DT), torch.zeros(3, Bm, 16, dtype=DT)
    mg, mb, kE = torch.zeros(3, Gm, dtype=DT), torch.zeros(3, Bm, dtype=DT), torch.zeros(3, dtype=DT)
    for i, (xb, xg) in enumerate(sets):
        Xg[i, :len(xg)], mg[i, :len(xg)] = xg, 1
        Xb[i, :len(xb)], mb[i, :len(xb)] = xb, 1
        kE[i] = min(p["k"], len(xg), len(xb))
    f = ara.make_objective(torch, Ws, Xg, mg, Xb, mb, kE, p)
    gen = torch.Generator().manual_seed(0)
    A0 = ara.kaiming_a(torch, gen, (3, 8, 16)).to(DT)
    A, B, st = ara.lbfgs(torch, f, A0, torch.zeros(3, 32, 8, dtype=DT))
    print(f"ara-shaped: loss {st['loss0']} -> {st['loss']} in {st['iters']} iterations / {st['evals']} evaluations")
    assert (st["loss"] < st["loss0"]).all()
    print("ok")
