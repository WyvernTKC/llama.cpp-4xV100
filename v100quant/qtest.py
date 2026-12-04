#!/usr/bin/env python3
"""Offline check of the exact block-scale search (GGML_QUANT_EXACT=1) on real weights.

  qtest.py make  --src hi.gguf --imatrix imatrix.gguf --out DIR [--tensors blk.20.ffn_down_exps.weight,...] [--rows 64]
  qtest.py run   --out DIR            quantize with llama.exe quantize to q4_0 and q4_1, old and exact, and compare

make: slices real tensors (dequantized from a Q8_0 source) into a small F32 GGUF; the imatrix stays valid because only the
output rows are cut. run: errors are measured against the F32 slice with the same importance the quantizer uses
(imatrix mean square per input column), plus plain MSE.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

LLAMA = HERE.parent / "build-v100" / "bin" / "Release" / "llama.exe"


def importance(imat, name, shape):
    """per input column mean square, shape (n_expert or 1, n_in) from the imatrix GGUF"""
    t = {x.name: x for x in imat.tensors}
    s = np.array(t[name + ".in_sum2"].data, dtype=np.float32)
    c = np.array(t[name + ".counts"].data, dtype=np.float32).reshape(-1, 1)
    return s.reshape(c.shape[0], -1) / np.maximum(c, 1)


def cmd_make(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = GGUFReader(a.src, "r")
    names = a.tensors.split(",")
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = GGUFWriter(str(out / "slice.gguf"), arch, endianess=r.endianess)
    for f in r.fields.values():   # the hyper-parameters: llama.exe quantize loads the model header
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    for n in names:
        t = next(x for x in r.tensors if x.name == n)
        f = dequantize(np.array(t.data), t.tensor_type).astype(np.float32)   # (..., rows, n_in)
        f = f[..., : a.rows, :] if f.ndim >= 2 else f
        print(n, t.tensor_type.name, f.shape)
        w.add_tensor(n, np.ascontiguousarray(f))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def quantize(src, imat, dst, ty, exact, threads=16):   # exact: 0 old, 1 exact search, 2 exact + imatrix-only weights
    env = dict(os.environ)
    env["GGML_QUANT_EXACT"] = str(int(exact))
    t0 = time.time()
    subprocess.run([str(LLAMA), "quantize", "--allow-requantize", "--pure", "--imatrix", str(imat), str(src), str(dst), ty, str(threads)],
                   env=env, check=True, capture_output=True)
    return time.time() - t0


def cmd_run(a):
    out = Path(a.out)
    ref = {t.name: np.array(t.data, dtype=np.float32) for t in GGUFReader(str(out / "slice.gguf"), "r").tensors}
    imat = GGUFReader(a.imatrix, "r")
    print(f"{'tensor':32s} {'type':5s} {'mode':6s} {'w-err (imatrix)':>16s} {'plain MSE':>12s}  quantize s")
    rows = []
    for ty in a.types.split(","):
        for exact in (0, 1, 2):
            dst = out / f"{ty}-m{exact}.gguf"
            sec = quantize(out / "slice.gguf", a.imatrix, dst, ty.upper(), exact)
            q = GGUFReader(str(dst), "r")
            for t in q.tensors:
                x = ref[t.name]
                y = dequantize(np.array(t.data), t.tensor_type).astype(np.float32).reshape(x.shape)
                imp = importance(imat, t.name, x.shape)                   # (n_exp, n_in)
                d2 = (x - y) ** 2
                if x.ndim == 3:
                    werr = float((d2 * imp[:, None, :]).sum() / (x * x * imp[:, None, :]).sum())
                else:
                    werr = float((d2 * imp[0]).sum() / (x * x * imp[0]).sum())
                rows.append((t.name, ty, f"m{exact}", werr, float(d2.mean()), sec))
                print(f"{t.name:32s} {ty:5s} {'m' + str(exact):6s} {werr:16.6e} {float(d2.mean()):12.4e}  {sec:6.1f}")
    print()
    for ty in a.types.split(","):
        for n in sorted({r[0] for r in rows}):
            o = next(r for r in rows if r[0] == n and r[1] == ty and r[2] == "m0")
            for mode in ("m1", "m2"):
                e = next(r for r in rows if r[0] == n and r[1] == ty and r[2] == mode)
                print(f"{n:32s} {ty:5s} {mode} weighted error {100 * (e[3] / o[3] - 1):+6.2f}%  plain MSE {100 * (e[4] / o[4] - 1):+6.2f}%")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--rows", type=int, default=64)
    m.add_argument("--tensors", default="blk.5.ffn_down_exps.weight,blk.20.ffn_down_exps.weight,blk.20.ffn_gate_exps.weight,"
                                        "blk.35.ffn_up_exps.weight")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--imatrix", required=True)
    r.add_argument("--types", default="q4_0,q4_1")
    a = ap.parse_args()
    {"make": cmd_make, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
