#!/usr/bin/env python3
"""Function-preserving rewrites of a float source before quantizing (zero decode cost), generic over architectures.

Fold map: llama-fold-map (tools/fold-map) records the compute graph of one short decode and lists
  norm groups  y = norm(x) * w [+ b] feeding only weight matmuls  -> w /= s, b /= s, every consumer's columns *= s
  glu groups   down(act(g) * up(x)) with a plain up matmul       -> up rows /= s, down columns *= s (per expert for MoE)
Anything the tool does not recognise (sandwich norms, q/k norms before RoPE, hyper-connection mixes, ...) is left alone.

Scales: s = imp^(alpha/2) (AWQ form; imp = imatrix mean square of the column), geometric mean 1, clamped to [1/16, 16].
alpha is searched per group (per expert for MoE glu groups) on the imatrix-weighted quantization error that ggml's own
quantizer optimises, on sampled rows, averaged over the quant types the tensor may get; alpha = 0 (no change) is always a
candidate. The imatrix is rewritten for the new columns (in_sum2 / s^2, in_sum / s), so it stays exact for the new source.
Offline (Ornith-1.5, 3 layers): down per expert Q4_0 -2.9..-9.5%, Q4_1 -1.6..-7.2%, Q8_0 -6..-16% weighted error;
gate/up through the FFN norm Q4_0 -1.8..-13.6%, Q4_1 -0.6..-3.3%. Q8_0 gains most because its quantizer ignores the imatrix.

Imatrix shrinkage: per-expert entries are pulled toward the pool of all experts of that tensor,
imp_e = (c_e imp_e + k imp_pool) / (c_e + k), so rarely routed experts (Qwen4: 0-8 calibration tokens of ~119x2048) do not
quantize against a handful of tokens, and zero-count experts get the pool instead of uniform importance.

ggml-base.dll: a CPU-only shared build of this tree, so the search uses the current quantizer:
  cmake -S . -B build-qlib -G "Visual Studio 17 2022" -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF
  cmake --build build-qlib --config Release --target ggml-base ; copy build-qlib/bin/Release/ggml-base.dll v100quant/bin/
"""
import concurrent.futures as cf
import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

FOLD_MAP = HERE / "bin" / "llama-fold-map.exe"
GGML_DLL = Path(os.environ.get("V100QUANT_GGML") or (HERE / "bin" / "ggml-base.dll"))
QTYPES = {"q4_0": QT.Q4_0, "q4_1": QT.Q4_1, "q8_0": QT.Q8_0, "q5_0": QT.Q5_0, "q5_1": QT.Q5_1, "iq4_nl": QT.IQ4_NL}
FLOAT_TYPES = {QT.F32, QT.F16, QT.BF16}
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
S_CLAMP = 16.0
F16_MAX = 65000.0


# ---------------------------------------------------------------------------------------------------------------------
# quantizer


class Quantizer:
    def __init__(self, dll=GGML_DLL):
        if not Path(dll).exists():
            raise RuntimeError(f"missing {dll} (CPU-only shared ggml-base, see fold.py docstring for the build)")
        os.add_dll_directory(str(Path(dll).parent))
        self.lib = ctypes.CDLL(str(dll), winmode=0)
        f = self.lib.ggml_quantize_chunk
        f.restype = ctypes.c_size_t
        f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                      ctypes.c_void_p]

    def roundtrip(self, w, imp, qt):
        """w (rows, n) -> quantized with imatrix row imp (n,) -> dequantized float32 (rows, n)"""
        w = np.ascontiguousarray(w, dtype=np.float32)
        rows, n = w.shape
        bs, ts = GGML_QUANT_SIZES[qt]
        out = np.empty(rows * (n // bs) * ts, dtype=np.uint8)
        imp = None if imp is None else np.ascontiguousarray(imp, dtype=np.float32)
        self.lib.ggml_quantize_chunk(int(qt), w.ctypes.data, out.ctypes.data, 0, rows, n,
                                     None if imp is None else imp.ctypes.data)
        return dequantize(out.reshape(rows, -1), qt).astype(np.float32).reshape(rows, n)


# ---------------------------------------------------------------------------------------------------------------------
# imatrix


class Imatrix:
    """entries: name -> {"in_sum2": (n_exp, n) f64, "counts": (n_exp,) f64, "in_sum": (n_exp, n) f64 or None}"""

    def __init__(self, path):
        self.path = str(path)
        self.reader = GGUFReader(self.path, "r")
        self.raw = {t.name: t for t in self.reader.tensors}
        self.entries = {}
        for name in self.raw:
            if not name.endswith(".in_sum2"):
                continue
            base = name[: -len(".in_sum2")]
            c = np.array(self.raw[base + ".counts"].data, dtype=np.float64).reshape(-1)
            e = {"in_sum2": np.array(self.raw[name].data, dtype=np.float64).reshape(c.size, -1), "counts": c, "in_sum": None}
            if base + ".in_sum" in self.raw:
                e["in_sum"] = np.array(self.raw[base + ".in_sum"].data, dtype=np.float64).reshape(c.size, -1)
            self.entries[base] = e

    def imp(self, name):
        """(n_exp, n) mean square per column and (n_exp,) counts, or (None, None)"""
        e = self.entries.get(name)
        if e is None:
            return None, None
        c = e["counts"]
        return (e["in_sum2"] / np.maximum(c, 1)[:, None]).astype(np.float32), c

    def pooled(self, names):
        """mean square per column over every token of every listed entry (all experts pooled)"""
        s2, c = None, 0.0
        for n in names:
            e = self.entries.get(n)
            if e is None:
                continue
            v = e["in_sum2"].sum(0)
            s2 = v if s2 is None else s2 + v
            c += e["counts"].sum()
        return None if s2 is None or c <= 0 else (s2 / c).astype(np.float32)

    def shrink(self, k):
        """per-expert entries toward their pool: in_sum2 += k * pool, counts += k (same for in_sum). Returns #entries."""
        n = 0
        for e in self.entries.values():
            c = e["counts"]
            if c.size < 2 or k <= 0:
                continue
            tot = max(c.sum(), 1.0)
            e["in_sum2"] = e["in_sum2"] + k * (e["in_sum2"].sum(0) / tot)[None, :]
            if e["in_sum"] is not None:
                e["in_sum"] = e["in_sum"] + k * (e["in_sum"].sum(0) / tot)[None, :]
            e["counts"] = c + k
            n += 1
        return n

    def scale_columns(self, name, s):
        """the input columns of tensor `name` were multiplied by s ((n,) shared or (n_exp, n) per expert)"""
        e = self.entries.get(name)
        if e is None:
            return
        s = np.asarray(s, dtype=np.float64)
        s = s[None, :] if s.ndim == 1 else s
        e["in_sum2"] = e["in_sum2"] / (s * s)
        if e["in_sum"] is not None:
            e["in_sum"] = e["in_sum"] / s

    def write(self, out):
        r = self.reader
        w = GGUFWriter(str(out), "imatrix", endianess=r.endianess)
        for f in r.fields.values():
            if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
                continue
            vt = f.types[0]
            w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
        for name, t in self.raw.items():
            base, _, suffix = name.rpartition(".")
            e = self.entries.get(base)
            if e is not None and suffix in ("in_sum2", "counts", "in_sum"):
                data = np.asarray(e[suffix], dtype=np.float32).reshape(np.array(t.data).shape)
            else:
                data = np.array(t.data)
            w.add_tensor(name, np.ascontiguousarray(data), raw_dtype=t.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()


# ---------------------------------------------------------------------------------------------------------------------
# scale search


def awq_scale(imp, alpha):
    imp = np.asarray(imp, dtype=np.float64)
    floor = max(float(imp.max()) * 1e-8, 1e-30)
    s = np.power(np.maximum(imp, floor), alpha / 2)
    s = s / np.exp(np.log(s).mean())
    return np.clip(s, 1 / S_CLAMP, S_CLAMP).astype(np.float32)


def as_f32(t):
    """reader tensor -> float32 numpy array in numpy order (n_exp, rows, cols) / (rows, cols) / (n,)"""
    a = np.array(t.data)
    if t.tensor_type == QT.F32:
        return a.astype(np.float32)
    return dequantize(a, t.tensor_type).astype(np.float32)


def tensor_rows(t, e, sel):
    """rows sel (sorted) of expert e (0 for a 2-D tensor) of a reader tensor as float32 (len(sel), n), read from the
    memmap without converting the rest"""
    d = t.data
    a = np.asarray((d[e] if d.ndim == 3 else d)[sel])
    if t.tensor_type == QT.F32:
        return a.astype(np.float32)
    return dequantize(a, t.tensor_type).astype(np.float32).reshape(len(sel), -1)


class Sample:
    """sampled rows of one weight: list of (expert index, rows (r, n) f32)"""

    def __init__(self, t, counts, rows, experts, rng):
        d = t.data
        self.n_exp = d.shape[0] if d.ndim == 3 else 1
        n_rows = d.shape[-2]
        self.size = int(t.n_elements)
        if self.n_exp > experts:
            p = np.maximum(np.asarray(counts if counts is not None else np.ones(self.n_exp), dtype=np.float64), 0) + 1e-9
            ex = np.sort(rng.choice(self.n_exp, experts, replace=False, p=p / p.sum()))
        else:
            ex = np.arange(self.n_exp)
        self.parts = []
        for e in ex:
            sel = np.sort(rng.choice(n_rows, min(rows, n_rows), replace=False))
            self.parts.append((int(e), np.ascontiguousarray(tensor_rows(t, int(e), sel))))


def weighted_err(q, w, imp, qt, s=None):
    """sum imp * (w - deq)^2 in the original space for columns scaled by s"""
    if s is None:
        d = q.roundtrip(w, imp, qt)
    else:
        d = q.roundtrip(w * s, imp / (s * s), qt) / s
    return float((((w - d) ** 2) * imp).sum())


def search_norm_group(q, g, reader_t, imat, types_of, rows, experts, rng):
    """one alpha for the shared column scale of a norm group; returns (alpha, s or None, gains per alpha)"""
    cons = [c for c in g["consumers"] if types_of(c)]
    imp_pool = imat.pooled(g["consumers"])
    if not cons or imp_pool is None:
        return 0.0, None, {}
    samples = []
    for c in cons:
        imp, cnt = imat.imp(c)
        smp = Sample(reader_t[c], cnt, rows, experts, rng)
        for e, w in smp.parts:
            ie = imp[e] if imp is not None and (cnt is None or cnt[e] > 0) else imp_pool
            for qt in types_of(c):
                samples.append((w, ie, qt, smp.size / max(len(smp.parts), 1)))
    base = [weighted_err(q, w, ie, qt) for w, ie, qt, _ in samples]
    score = {}
    for a in ALPHAS:
        if a == 0.0:
            score[a] = 1.0
            continue
        s = awq_scale(imp_pool, a)
        tot = wsum = 0.0
        for (w, ie, qt, wt), b in zip(samples, base):
            if b <= 0:
                continue
            tot += wt * weighted_err(q, w, ie, qt, s) / b
            wsum += wt
        score[a] = tot / wsum if wsum else 1.0
    best = min(score, key=score.get)
    return best, (awq_scale(imp_pool, best) if best > 0 else None), score


def search_glu_group(q, g, reader_t, imat, types_of, rows, rng):
    """alpha per expert (or one for a dense ffn) for the down columns; returns (alphas (n_exp,), s (n_exp, n_ff) or None)"""
    down = g["down"]
    types = types_of(down)
    imp, cnt = imat.imp(down)
    if not types or imp is None:
        return None, None
    t = reader_t[down]
    n_exp = t.data.shape[0] if t.data.ndim == 3 else 1
    n_rows, n_ff = t.data.shape[-2], imp.shape[-1]
    alphas = np.zeros(n_exp, dtype=np.float32)
    s_all = np.ones((n_exp, n_ff), dtype=np.float32)
    pool = imat.pooled([down])
    for e in range(n_exp):
        ie = imp[e] if (cnt is None or cnt[e] > 0) else pool
        sel = np.sort(rng.choice(n_rows, min(rows, n_rows), replace=False))
        w = np.ascontiguousarray(tensor_rows(t, e, sel))
        base = [weighted_err(q, w, ie, qt) for qt in types]
        best, best_v = 0.0, 1.0
        for al in ALPHAS[1:]:
            s = awq_scale(ie, al)
            v = np.mean([weighted_err(q, w, ie, qt, s) / b for qt, b in zip(types, base) if b > 0])
            if v < best_v:
                best, best_v = al, v
        alphas[e] = best
        if best > 0:
            s_all[e] = awq_scale(ie, best)
    return alphas, (s_all if alphas.any() else None)


# ---------------------------------------------------------------------------------------------------------------------
# rewrite


def run_fold_map(model, out, threads=32, log=print, run=None):
    cmd = [FOLD_MAP, "-m", model, "-dev", "none", "-ngl", "0", "-c", "64", "-b", "64", "-ub", "64", "-t", str(threads),
           "--fm-out", out]
    if run:
        run(cmd)
    else:
        import subprocess
        subprocess.run([str(c) for c in cmd], check=True, capture_output=True)
    d = json.loads(Path(out).read_text())
    log(f"fold map ({d['arch']}): {len(d['norm'])} norm groups, {len(d['glu'])} glu groups, {len(d['skipped'])} skipped")
    return d


class ImatView(Imatrix):
    """a picklable subset of an imatrix's entries (what one group's search reads, sent to a worker process)"""

    def __init__(self, entries):
        self.entries = entries


_W = {}


def _init_worker(src, dll):
    _W["t"] = {t.name: t for t in GGUFReader(src, "r").tensors}
    _W["q"] = Quantizer(dll)


def _search(job):
    """one group's search (in a worker process); seeded per group, so the result does not depend on the pool"""
    kind, g, types, entries, rows, experts, seed = job
    if kind == "skip":
        return g
    imat, types_of, rng = ImatView(entries), (lambda n: types.get(n, [])), np.random.default_rng(seed)
    if kind == "norm":
        return search_norm_group(_W["q"], g, _W["t"], imat, types_of, rows, experts, rng)
    return search_glu_group(_W["q"], g, _W["t"], imat, types_of, rows, rng)


def plan_scales(src, fmap, imat, types_of, threads=16, rows=64, experts=32, log=print, seed=0, processes=True):
    """search every group in `threads` worker processes (threads with processes=False, which the GIL holds to ~2.5
    cores); returns plan = {"col": {tensor: s}, "row": {tensor: (row0, s)}, "div": {tensor: s}}, report"""
    r = GGUFReader(src, "r")
    reader_t = {t.name: t for t in r.tensors}
    plan = {"col": {}, "row": {}, "div": {}}
    report = {"norm": [], "glu": []}

    def bad_type(names):
        return [n for n in names if n not in reader_t or reader_t[n].tensor_type not in FLOAT_TYPES]

    def job(kind, i, g):
        if kind == "norm":
            names = g["consumers"]
            if bad_type([g["norm"]] + ([g["bias"]] if g["bias"] else []) + g["consumers"]):
                return "skip", (0.0, None, {"skip": "non-float or missing tensor"}), None, None, 0, 0, 0
        else:
            names = [g["down"]]
            if bad_type([g["up"], g["down"]]):
                return "skip", (None, None), None, None, 0, 0, 0
        return (kind, g, {n: list(types_of(n)) for n in names}, {n: imat.entries[n] for n in names if n in imat.entries},
                rows, experts, seed + i if kind == "norm" else seed + 10_000 + i)

    jobs = [job("norm", i, g) for i, g in enumerate(fmap["norm"])] + [job("glu", i, g) for i, g in enumerate(fmap["glu"])]
    import time
    t0 = time.time()
    if processes:
        ex = cf.ProcessPoolExecutor(threads, initializer=_init_worker, initargs=(str(src), str(GGML_DLL)))
    else:
        _init_worker(src, GGML_DLL)
        ex = cf.ThreadPoolExecutor(threads)
    with ex:
        results = []
        for res in ex.map(_search, jobs):
            results.append(res)
            if len(results) % 20 == 0 or len(results) == len(jobs):
                log(f"  scale search {len(results)}/{len(jobs)} groups, {time.time() - t0:.0f} s")
        nn = len(fmap["norm"])
        for g, (a, s, score) in zip(fmap["norm"], results[:nn]):
            report["norm"].append({"norm": g["norm"], "alpha": a, "score": {str(k): round(v, 5) for k, v in score.items()}})
            if s is None:
                continue
            plan["div"][g["norm"]] = s
            if g["bias"]:
                plan["div"][g["bias"]] = s
            for c in g["consumers"]:
                plan["col"][c] = s
        for g, (alphas, s) in zip(fmap["glu"], results[nn:]):
            if alphas is None:
                report["glu"].append({"down": g["down"], "skip": True})
                continue
            report["glu"].append({"down": g["down"], "alpha_mean": float(alphas.mean()),
                                  "alpha_hist": {str(a): int((alphas == np.float32(a)).sum()) for a in ALPHAS}})
            if s is None:
                continue
            if g["experts"] == 0:
                s = s[0]
            if g["down"] in plan["col"]:
                raise RuntimeError(f"{g['down']}: columns scaled twice")
            plan["col"][g["down"]] = s
            plan["row"][g["up"]] = (int(g["up_row0"]), s)
    n_norm = sum(1 for x in report["norm"] if x["alpha"] > 0)
    n_glu = sum(1 for x in report["glu"] if x.get("alpha_mean", 0) > 0)
    log(f"scales: {n_norm}/{len(fmap['norm'])} norm groups and {n_glu}/{len(fmap['glu'])} glu groups changed")
    return plan, report


def save_plan(path, plan, report):
    """plan + report to one .npz (resume a prep stage without searching again)"""
    arrays, index = {}, {"col": {}, "row": {}, "div": {}, "report": report}
    for kind in ("col", "div"):
        for i, (name, s) in enumerate(plan[kind].items()):
            arrays[f"{kind}{i}"] = s
            index[kind][name] = f"{kind}{i}"
    for i, (name, (row0, s)) in enumerate(plan["row"].items()):
        arrays[f"row{i}"] = s
        index["row"][name] = [row0, f"row{i}"]
    np.savez(path, index=np.frombuffer(json.dumps(index).encode(), dtype=np.uint8), **arrays)


def load_plan(path):
    z = np.load(path)
    index = json.loads(bytes(z["index"]).decode())
    plan = {"col": {n: z[k] for n, k in index["col"].items()}, "div": {n: z[k] for n, k in index["div"].items()},
            "row": {n: (int(r0), z[k]) for n, (r0, k) in index["row"].items()}}
    return plan, index["report"]


def transform(name, a, plan):
    """apply the plan to one tensor (numpy order float32): columns = last axis, rows = second to last"""
    if name in plan["div"]:
        a = a / plan["div"][name].reshape((1,) * (a.ndim - 1) + (-1,))
    if name in plan["col"]:
        s = plan["col"][name]
        a = a * (s[:, None, :] if s.ndim == 2 else s)
    if name in plan["row"]:
        row0, s = plan["row"][name]
        n = s.shape[-1]
        a = a.copy()
        if s.ndim == 2:   # per expert: a (n_exp, rows, cols)
            a[:, row0:row0 + n, :] /= s[:, :, None]
        else:
            a[..., row0:row0 + n, :] /= s[:, None]
    return a


def raw_absmax(t):
    """max |w| of a float tensor without converting it: positive F16/BF16 bit patterns sort like unsigned ints"""
    a = np.array(t.data)
    if t.tensor_type == QT.F32:
        return float(np.abs(a).max())
    m = int((a.view(np.uint16) & 0x7FFF).max())
    if t.tensor_type == QT.F16:
        return float(np.array([m], dtype=np.uint16).view(np.float16)[0])
    return float(np.array([m << 16], dtype=np.uint32).view(np.float32)[0])


def scale_bound(name, plan):
    """largest factor the plan multiplies any element of `name` by"""
    f = 1.0
    if name in plan["div"]:
        f /= float(plan["div"][name].min())
    if name in plan["col"]:
        f *= float(plan["col"][name].max())
    if name in plan["row"]:
        f /= float(plan["row"][name][1].min())
    return f


F16_USES = {"MUL_MAT:0", "MUL_MAT_ID:0", "GET_ROWS:0"}   # weight operands that every backend takes in F16


def has_bf16(reader, keep):
    return any(t.name in keep and t.tensor_type == QT.BF16 for t in reader.tensors)


def float_plan(reader, keep, uses, f32_to_f16=False):
    """types of the tensors llama-quantize copies unchanged (`keep`). BF16 (not a type of our files) becomes F16 if every
    op that reads it (fold map "uses") is a matmul / row-gather weight operand (lossless: F16 has more mantissa bits;
    apply_plan keeps F32 where F16 would overflow), else F32. F32 ones of that kind become F16 only with `f32_to_f16`
    (lossy: Ornith routers measured KLD +5%, p99.9 +12..17%). Returns (f16 names, f32 names, other: names of non-float
    kept tensors, which this cannot fix)."""
    f16, f32, other = [], [], []
    for t in reader.tensors:
        if t.name not in keep:
            continue
        if t.tensor_type not in FLOAT_TYPES:
            other.append(f"{t.name} {t.tensor_type.name}")
            continue
        u = set(uses.get(t.name, []))
        if u and u <= F16_USES:
            if t.tensor_type == QT.BF16 or (t.tensor_type == QT.F32 and f32_to_f16):
                f16.append(t.name)
        elif t.tensor_type == QT.BF16:
            f32.append(t.name)
    return f16, f32, other


def apply_plan(src, out, plan, log=print, threads=4):
    """write `out`: planned tensors rewritten (F32 stays F32; F16/BF16 become F16, or F32 if they could overflow F16;
    names in plan["f16"] become F16 and in plan["f32"] F32, F16 overflow again going to F32), every other tensor
    byte-copied"""
    r = GGUFReader(src, "r")
    to16, to32 = set(plan.get("f16", ())), set(plan.get("f32", ()))
    touched = set(plan["div"]) | set(plan["col"]) | set(plan["row"]) | to16 | to32
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = GGUFWriter(str(out), arch, endianess=r.endianess)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    kinds = {}
    for t in r.tensors:   # pass 1: output dtypes; the exact max is only computed when the cheap bound could overflow F16
        if t.name not in touched:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            continue
        if t.tensor_type not in FLOAT_TYPES:
            raise RuntimeError(f"{t.name}: {t.tensor_type.name} source, the fold needs float tensors")
        f32 = (t.tensor_type == QT.F32 and t.name not in to16) or t.name in to32
        if not f32 and raw_absmax(t) * scale_bound(t.name, plan) > F16_MAX:
            f32 = float(np.abs(transform(t.name, as_f32(t), plan)).max()) > F16_MAX
        kinds[t.name] = np.float32 if f32 else np.float16
        shape = tuple(int(x) for x in reversed(t.shape))   # numpy order of the float tensor
        n = int(np.prod(shape))
        w.add_tensor_info(t.name, shape, np.dtype(kinds[t.name]), n * (4 if f32 else 2))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    def make(t):
        return np.ascontiguousarray(transform(t.name, as_f32(t), plan).astype(kinds[t.name]))

    with cf.ThreadPoolExecutor(threads) as ex:   # pass 2: transforms run ahead of the (sequential) writes
        futs = {}
        order = [t for t in r.tensors]
        nxt = 0
        for i, t in enumerate(order):
            while nxt < len(order) and nxt < i + threads:
                if order[nxt].name in kinds:
                    futs[nxt] = ex.submit(make, order[nxt])
                nxt += 1
            if t.name in kinds:
                a = futs.pop(i).result()
                if a.size != int(np.prod(t.shape)):
                    raise RuntimeError(f"{t.name}: rewritten size {a.size} != {int(np.prod(t.shape))}")
                w.write_tensor_data(a, tensor_endianess=r.endianess)
            else:
                w.write_tensor_data(t.data, tensor_endianess=r.endianess)
    w.close()
    log(f"wrote {out}: {len(kinds)} tensors rewritten ({sum(1 for k in kinds.values() if k is np.float32)} kept/promoted F32)")


def update_imatrix(imat, plan):
    for name, s in plan["col"].items():
        imat.scale_columns(name, s)
