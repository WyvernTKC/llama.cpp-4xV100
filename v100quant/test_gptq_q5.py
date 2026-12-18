"""offline checks of the Q5_0 support in gptq.py and of --gptq-routed-types (run with a python that has torch + numba,
e.g. $V100QUANT_TORCH_PYTHON): make_qx_quants(32, 16) against a float32 port of ggml's C, pack/unpack against gguf-py's
reference dequantize, the torch rule against the numba one, both GPTQ kernels with no error feedback, and the stage's
routed-type filter on a tiny GGUF. The real-model check (the rule rebuilds llama-quantize's Q5_0 arm byte for byte) needs
a model and is in the 12-07 notes of v100quant-research-2026-12-05.md."""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
sys.path.insert(0, str(HERE))
try:
    import torch
    import gptq as G
except ImportError as e:   # torch / numba live in a separate venv on the V100 box
    print(f"skipped: {e} (run with $V100QUANT_TORCH_PYTHON)")
    sys.exit(0)
import v100quant as vq  # noqa: E402
from gguf import GGUFWriter  # noqa: E402
from gguf.constants import GGMLQuantizationType as QT  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

ok = True
F = np.float32


def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name + (f": {info}" if info else ""))
    ok &= bool(cond)


def ref_qx16(x, w):
    """ggml make_qx_quants(32, 16, x, L, 1, w), statement by statement in float32 (nearest_int = round half to even)"""
    mx, amax = F(0), F(0)
    for i in range(32):
        if abs(x[i]) > amax:
            amax, mx = abs(x[i]), x[i]
    if amax < F(1e-15):
        return F(0), [-16] * 32

    def levels(iscale):
        return [max(-16, min(15, int(np.rint(F(iscale * x[i]))))) for i in range(32)]

    def sums(lv):
        slx = sl2 = F(0)
        for i in range(32):
            slx = F(slx + F(F(w[i] * x[i]) * F(lv[i])))
            sl2 = F(sl2 + F(F(w[i] * F(lv[i])) * F(lv[i])))
        return slx, sl2

    L = levels(F(F(-16) / mx))
    slx, sl2 = sums(L)
    scale = F(slx / sl2) if sl2 != 0 else F(0)
    best = F(scale * slx)
    for k in range(-9, 10):
        if k == 0:
            continue
        lv = levels(F(-F(F(16) + F(F(0.1) * F(k))) / mx))
        slx, sl2 = sums(lv)
        if sl2 > 0 and F(slx * slx) > F(best * sl2):
            L, scale = lv, F(slx / sl2)
            best = F(scale * slx)
    return scale, L


rng = np.random.default_rng(7)
E, R, K = 2, 24, 256
W = rng.standard_normal((E, R, K)).astype(np.float32)
W[0, 0, :32] = 0                                   # an all-zero block
W[1, 3] *= rng.choice([1e-3, 1.0, 30.0], size=K)   # mixed magnitudes in one row
imp = rng.gamma(2.0, 1.0, (E, K)).astype(np.float32)

# 1. the numba rule == ggml's C (ported), block by block, with q5_0's weights imatrix * sqrt(sigma2 + x^2)
q, d, m = G.rtn_cpu(W, imp, QT.Q5_0)
bad = 0
for e in range(E):
    for r in range(R):
        x = W[e, r]
        s = F(0)
        for t in range(K):
            s = F(s + F(x[t] * x[t]))
        sigma2 = F(s / F(K))
        for b in range(K // 32):
            xb = x[b * 32:(b + 1) * 32]
            wb = np.array([F(imp[e, b * 32 + t] * F(np.sqrt(F(sigma2 + F(xb[t] * xb[t]))))) for t in range(32)], F)
            sc, L = ref_qx16(xb, wb)
            if F(np.float16(sc)) != d[e, r, b].item() or list(q[e, r, b * 32:(b + 1) * 32].numpy()) != L:
                bad += 1
check("numba make_qx_quants(32, 16) == ggml (float32 port)", bad == 0 and m is None, f"{bad} of {E * R * K // 32} blocks differ")
check("all-zero block: d 0, levels -16", d[0, 0, 0].item() == 0 and bool((q[0, 0, :32] == -16).all()))

# 2. pack / unpack round trip; dequant == gguf-py's reference dequantize of the packed bytes
blocks = G.pack(QT.Q5_0, q, d, None)
check("Q5_0 block is 22 bytes", blocks.dtype.itemsize == 22)
qu, du, mu = G.unpack(QT.Q5_0, blocks, torch.device("cpu"))
check("unpack(pack(q)) == q", bool((qu == q).all()) and bool((du == d).all()) and mu is None)
ref = dequantize(np.ascontiguousarray(blocks).view(np.uint8).reshape(E, R, -1), QT.Q5_0)
check("dequant == gguf-py dequantize", np.array_equal(ref.astype(np.float32), G.dequant(qu, du, None).numpy()))

# 3. the torch rule (GPU path code, here on the CPU) agrees with the numba rule up to float summation order
qt_, dt_, _ = G.rtn(torch.from_numpy(W), torch.from_numpy(imp), QT.Q5_0)
same = float((qt_ == q).float().mean())
check("torch rule ~= numba rule", same > 0.99, f"levels {same:.4f}")

# 4. GPTQ kernels with H^-1 = I (no feedback): ggml's scales on the current row, levels re-rounded at the f16 scale;
#    the result is RTN up to that re-rounding, never worse in mean squared error by more than float noise
U = torch.eye(K).expand(E, K, K).contiguous()
err_rtn = float((G.dequant(q, d, None) - torch.from_numpy(W)).square().mean())
for label, fn in (("numba", G.gptq_cpu), ("torch", G.gptq)):
    qg, dg, mg = fn(torch.from_numpy(W.copy()), U, torch.from_numpy(imp), QT.Q5_0)
    err = float((G.dequant(qg, dg, None) - torch.from_numpy(W)).square().mean())
    check(f"gptq {label}, H = I: levels in -16 .. 15, mse ~ RTN", int(qg.min()) >= -16 and int(qg.max()) <= 15
          and mg is None and err <= err_rtn * 1.01, f"mse {err:.5g} vs rtn {err_rtn:.5g}")

# 5. stage filter: --gptq-routed-types picks routed groups by their gate/up type; dense groups always count
tmp = Path(tempfile.mkdtemp())
path = tmp / "t.gguf"
wr = GGUFWriter(str(path), "qwen35moe")
for L, qt in ((0, QT.Q5_0), (1, QT.Q4_1), (2, QT.Q8_0)):
    nbytes = {QT.Q5_0: 22, QT.Q4_1: 20, QT.Q8_0: 34}[qt]
    for kind in ("gate", "up", "down"):
        wr.add_tensor(f"blk.{L}.ffn_{kind}_exps.weight", np.zeros((2, 1, nbytes), np.uint8), raw_dtype=qt)
    wr.add_tensor(f"blk.{L}.ffn_up_shexp.weight", np.zeros((1, 34), np.uint8), raw_dtype=QT.Q8_0)
wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
glu = [{"up": f"blk.{L}.ffn_up_exps.weight", "gate": f"blk.{L}.ffn_gate_exps.weight", "act": "silu", "experts": 2}
       for L in range(3)] + [{"up": "blk.0.ffn_up_shexp.weight", "gate": "blk.0.ffn_gate_shexp.weight", "act": "silu",
                              "experts": 0}]
fmap = {"glu": glu}


def layers(types_):
    routed, dense, _ = vq.gptq_targets(fmap, path, types_)
    return [int(g["up"].split(".")[1]) for g in routed], len(dense)


check("routed q4_1 -> layer 1", layers(["q4_1"]) == ([1], 1), layers(["q4_1"]))
d_routed, _, _ = vq.gptq_targets(fmap, path)
check("default (q4_1, q5_0) -> layers 0, 1, not the Q8_0 one", [int(g["up"].split(".")[1]) for g in d_routed] == [0, 1])
check("routed q5_0 -> layer 0", layers(["q5_0"]) == ([0], 1), layers(["q5_0"]))
check("routed q4_1,q5_0 -> layers 0, 1", layers(["q4_1", "q5_0"]) == ([0, 1], 1), layers(["q4_1", "q5_0"]))
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
