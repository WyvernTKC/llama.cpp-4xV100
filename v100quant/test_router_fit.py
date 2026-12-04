"""Synthetic check of router_fit.py: tiny GGUFs + fake dumps with a systematic activation shift the fit can undo."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
from gguf import GGUFWriter, GGUFReader  # noqa: E402

E, D, K, N_CTX, N_CHUNK = 32, 64, 4, 128, 20
rng = np.random.default_rng(0)
tmp = Path(tempfile.mkdtemp())


def make_gguf(path, w, g):
    wr = GGUFWriter(str(path), "qwen35moe")
    wr.add_uint32("qwen35moe.expert_used_count", K)
    wr.add_tensor("blk.0.ffn_gate_inp.weight", w.astype(np.float32))
    wr.add_tensor("blk.0.ffn_gate_inp_shexp.weight", g.astype(np.float32))
    wr.add_tensor("blk.0.other.weight", rng.standard_normal((8, 8)).astype(np.float32))
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()


def dump(d, x):
    d.mkdir()
    x.astype(np.float32).tofile(d / "x-0.f32")
    (d / "meta.txt").write_text(f"{len(x)} {D} {N_CHUNK} {N_CTX} 1\n")


wt = rng.standard_normal((E, D)) * 0.5
gt = rng.standard_normal(D) * 0.2
n = N_CTX * N_CHUNK
xt = rng.standard_normal((n, D))
shift = rng.standard_normal(D) * 0.6          # systematic drift of the student's activations
mix = np.eye(D) + 0.15 * rng.standard_normal((D, D)) / np.sqrt(D)   # plus a mild linear distortion
xq = xt @ mix + shift + 0.1 * rng.standard_normal((n, D))
make_gguf(tmp / "t.gguf", wt, gt)
make_gguf(tmp / "s.gguf", wt, gt)             # same routers: the student's only problem is its activations
dump(tmp / "dt", xt)
dump(tmp / "ds", xq)
base = [sys.executable, "-I", str(HERE / "router_fit.py")]
common = ["--teacher", str(tmp / "t.gguf"), "--student", str(tmp / "s.gguf"), "--teacher-dump", str(tmp / "dt"),
          "--student-dump", str(tmp / "ds"), "--threads", "4"]
print(subprocess.run(base + ["diag"] + common, capture_output=True, text=True).stdout)
r = subprocess.run(base + ["fit"] + common + ["--gate", "--out", str(tmp / "o.gguf"), "--report", str(tmp / "r.json"), "--iters", "200"],
                   capture_output=True, text=True)
print(r.stdout, r.stderr[-800:])
import json
res = json.loads((tmp / "r.json").read_text())["0"]
ok = res["taken"] and res["fit_val"]["kl"] < 0.7 * res["base_val"]["kl"] and res["fit_val"]["topk_overlap"] > res["base_val"]["topk_overlap"]
o = {t.name: np.array(t.data) for t in GGUFReader(str(tmp / "o.gguf"), "r").tensors}
s = {t.name: np.array(t.data) for t in GGUFReader(str(tmp / "s.gguf"), "r").tensors}
ok &= not np.array_equal(o["blk.0.ffn_gate_inp.weight"], s["blk.0.ffn_gate_inp.weight"])
ok &= np.array_equal(o["blk.0.other.weight"], s["blk.0.other.weight"])        # untouched tensor identical
print("gate:", res.get("gate"))
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
