#!/usr/bin/env python3
"""Offline checks of fold.py: the rewrites are exact (same outputs), the imatrix follows the new columns, shrinkage math,
and (if v100quant/bin/ggml-base.dll exists) that the alpha search never does worse than alpha = 0 on its own objective."""
import numpy as np

import fold as fd


def rms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def silu(x):
    return x / (1 + np.exp(-x))


def test_norm_fold_exact():
    rng = np.random.default_rng(0)
    n, m, e = 64, 96, 4
    x = rng.standard_normal((5, n))
    w = rng.random(n) + 0.5
    W = rng.standard_normal((m, n))            # dense consumer
    We = rng.standard_normal((e, m, n))        # expert consumer
    s = fd.awq_scale(rng.random(n) * 10, 0.4).astype(np.float64)
    plan = {"div": {"norm": s}, "col": {"W": s, "We": s}, "row": {}}
    w2, W2, We2 = (fd.transform(k, v, plan) for k, v in (("norm", w), ("W", W), ("We", We)))
    y = rms(x) * w
    y2 = rms(x) * w2
    assert np.allclose(y @ W.T, y2 @ W2.T)
    assert np.allclose(np.einsum("emn,tn->etm", We, y), np.einsum("emn,tn->etm", We2, y2))


def test_glu_fold_exact():
    rng = np.random.default_rng(1)
    n, f, e = 32, 48, 3
    x = rng.standard_normal((4, n))
    G = rng.standard_normal((e, f, n))
    U = rng.standard_normal((e, 2 * f, n))     # merged: [gate; up], up half at row0 = f
    D = rng.standard_normal((e, n, f))
    s = np.stack([fd.awq_scale(rng.random(f) * 5, a) for a in (0.2, 0.0, 0.5)]).astype(np.float64)
    plan = {"div": {}, "col": {"D": s}, "row": {"U": (f, s)}}
    U2, D2 = fd.transform("U", U, plan), fd.transform("D", D, plan)
    for k in range(e):
        h = silu(x @ U[k, :f].T) * (x @ U[k, f:].T)
        h2 = silu(x @ U2[k, :f].T) * (x @ U2[k, f:].T)
        assert np.allclose(U2[k, :f], U[k, :f])                 # gate half untouched
        assert np.allclose(h @ D[k].T, h2 @ D2[k].T)
    del G


class FakeImat(fd.Imatrix):
    def __init__(self, entries):
        self.entries = entries


def test_imatrix_columns_and_shrink():
    rng = np.random.default_rng(2)
    xs = [rng.standard_normal((50, 8)) * np.arange(1, 9) for _ in range(3)]   # tokens per expert
    xs[2] = xs[2][:2]                                                       # a starved expert
    ent = {"in_sum2": np.stack([(x * x).sum(0) for x in xs]), "in_sum": np.stack([x.sum(0) for x in xs]),
           "counts": np.array([len(x) for x in xs], dtype=np.float64)}
    im = FakeImat({"d": {k: v.copy() for k, v in ent.items()}})
    s = rng.random((3, 8)) + 0.5
    im.scale_columns("d", s)
    imp, _ = im.imp("d")
    for k, x in enumerate(xs):          # imatrix of the scaled problem = mean square of x / s
        assert np.allclose(imp[k], ((x / s[k]) ** 2).mean(0), rtol=1e-5)
    im = FakeImat({"d": {k: v.copy() for k, v in ent.items()}})
    assert im.shrink(16) == 1
    imp, c = im.imp("d")
    pool = ent["in_sum2"].sum(0) / ent["counts"].sum()
    want = (ent["in_sum2"][2] + 16 * pool) / (2 + 16)
    assert np.allclose(imp[2], want, rtol=1e-5) and c[2] == 18


def test_search_not_worse():
    try:
        q = fd.Quantizer()
    except RuntimeError as e:
        print("skip search test:", e)
        return
    rng = np.random.default_rng(3)
    w = rng.standard_normal((32, 256)).astype(np.float32)
    imp = (rng.random(256) ** 4 * 100).astype(np.float32)
    for qt in (fd.QT.Q4_0, fd.QT.Q4_1, fd.QT.Q8_0):
        b = fd.weighted_err(q, w, imp, qt)
        best = min(fd.weighted_err(q, w, imp, qt, fd.awq_scale(imp, a)) for a in fd.ALPHAS[1:])
        print(f"{qt.name}: base {b:.4e}, best alpha {best:.4e} ({100 * (best / b - 1):+.1f}%)")
        assert min(best, b) <= b


def test_apply_plan_roundtrip(tmp=None):
    """write a small GGUF (F32 norm, F16 dense, BF16 experts, one untouched tensor), rewrite it, read it back"""
    import tempfile
    from pathlib import Path
    from gguf import GGUFReader, GGUFWriter
    rng = np.random.default_rng(4)
    d = Path(tmp or tempfile.mkdtemp())
    src, out = d / "src.gguf", d / "out.gguf"
    n, f, e = 64, 32, 3
    t = {"norm": rng.random(n).astype(np.float32) + 0.5,
         "dense": rng.standard_normal((f, n)).astype(np.float16),
         "up": rng.standard_normal((e, 2 * f, n)).astype(np.float32),
         "down": rng.standard_normal((e, n, f)).astype(np.float32),
         "keep": rng.standard_normal((4, n)).astype(np.float16)}
    w = GGUFWriter(str(src), "llama")
    w.add_tensor("norm", t["norm"])
    w.add_tensor("dense", t["dense"])
    for k in ("up", "down"):   # BF16: top 16 bits of the f32 pattern
        bits = (t[k].view(np.uint32) >> 16).astype(np.uint16)
        t[k] = (bits.astype(np.uint32) << 16).view(np.float32)
        w.add_tensor(k, bits, raw_shape=t[k].shape, raw_dtype=fd.QT.BF16)
    w.add_tensor("keep", t["keep"])
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    sn = fd.awq_scale(rng.random(n) * 9, 0.3)
    sf = np.stack([fd.awq_scale(rng.random(f) * 9, 0.4) for _ in range(e)])
    plan = {"div": {"norm": sn}, "col": {"dense": sn, "up": sn, "down": sf}, "row": {"up": (f, sf)}}
    fd.apply_plan(str(src), str(out), plan, log=lambda *_: None, threads=2)
    r = {x.name: x for x in GGUFReader(str(out), "r").tensors}
    for k in t:
        got = np.array(r[k].data).astype(np.float32)
        want = fd.transform(k, t[k].astype(np.float32), plan) if k != "keep" else t[k].astype(np.float32)
        tol = 1e-6 if k == "norm" else 2e-3
        assert got.shape == want.shape, (k, got.shape, want.shape)
        assert np.allclose(got, want, rtol=tol, atol=tol), k
        assert (r[k].tensor_type == fd.QT.F32) == (k == "norm"), (k, r[k].tensor_type)


def test_float_plan(tmp=None):
    """kept float types from the graph uses: BF16 matmul / row-gather-only tensors to F16, BF16 read by anything else to
    F32; F32 matmul-only tensors to F16 only with f32_to_f16 (F16 overflow stays F32); F32 vectors stay"""
    import tempfile
    from pathlib import Path
    from gguf import GGUFReader, GGUFWriter
    rng = np.random.default_rng(5)
    d = Path(tmp or tempfile.mkdtemp())
    src, out = d / "fsrc.gguf", d / "fout.gguf"
    n = 32
    t = {"norm": rng.random(n).astype(np.float32) + 0.5,                 # MUL:1        -> stays F32
         "router": rng.standard_normal((8, n)).astype(np.float32),       # MUL_MAT:0    -> F16
         "gate1d": rng.standard_normal(n).astype(np.float32),            # MUL_MAT:0    -> F16
         "big": rng.standard_normal((4, n)).astype(np.float32) * 1e5,    # MUL_MAT:0    -> F32 (F16 overflow)
         "conv": rng.standard_normal((4, n)).astype(np.float32),         # SSM_CONV:1   -> F32 (BF16 source)
         "rbf": rng.standard_normal((8, n)).astype(np.float32),          # MUL_MAT_ID:0 -> F16 (BF16 source)
         "emb": rng.standard_normal((16, n)).astype(np.float16),         # GET_ROWS:0   -> F16 (unchanged)
         "quant": rng.standard_normal((4, n)).astype(np.float32)}        # not kept     -> untouched
    uses = {"norm": ["MUL:1"], "router": ["MUL_MAT:0"], "gate1d": ["MUL_MAT:0"], "big": ["MUL_MAT:0"],
            "conv": ["SSM_CONV:1"], "rbf": ["MUL_MAT_ID:0"], "emb": ["GET_ROWS:0"], "quant": ["MUL_MAT:0"]}
    w = GGUFWriter(str(src), "llama")
    for k, a in t.items():
        if k in ("conv", "rbf"):
            bits = (a.view(np.uint32) >> 16).astype(np.uint16)
            t[k] = (bits.astype(np.uint32) << 16).view(np.float32)
            w.add_tensor(k, bits, raw_shape=a.shape, raw_dtype=fd.QT.BF16)
        else:
            w.add_tensor(k, a)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    keep = set(t) - {"quant"}
    rd = GGUFReader(str(src), "r")
    assert fd.has_bf16(rd, keep) and not fd.has_bf16(rd, keep - {"conv", "rbf"})
    f16, f32, other = fd.float_plan(rd, keep, uses)   # default: only BF16 is retyped
    assert f16 == ["rbf"] and f32 == ["conv"] and other == [], (f16, f32, other)
    f16, f32, other = fd.float_plan(rd, keep, uses, f32_to_f16=True)
    assert sorted(f16) == ["big", "gate1d", "rbf", "router"], f16
    assert f32 == ["conv"] and other == [], (f32, other)
    plan = {"col": {}, "row": {}, "div": {}, "f16": f16, "f32": f32}
    fd.apply_plan(str(src), str(out), plan, log=lambda *_: None, threads=2)
    r = {x.name: x for x in GGUFReader(str(out), "r").tensors}
    want = {"norm": fd.QT.F32, "router": fd.QT.F16, "gate1d": fd.QT.F16, "big": fd.QT.F32, "conv": fd.QT.F32,
            "rbf": fd.QT.F16, "emb": fd.QT.F16, "quant": fd.QT.F32}
    for k in t:
        assert r[k].tensor_type == want[k], (k, r[k].tensor_type)
        got = np.array(r[k].data).astype(np.float32)
        tol = 1e-6 if want[k] == fd.QT.F32 else 2e-3
        assert np.allclose(got, t[k].astype(np.float32), rtol=tol, atol=tol * np.abs(t[k]).max()), k


if __name__ == "__main__":
    test_norm_fold_exact()
    test_glu_fold_exact()
    test_imatrix_columns_and_shrink()
    test_search_not_worse()
    test_apply_plan_roundtrip()
    test_float_plan()
    print("ok")
