#!/usr/bin/env python3
"""ARA (arbitrary-rank ablation; Weidmann 2026, heretic modifiers/ara.py) on a GGUF, as LoRA adapters for llama.cpp.

Per residual writer W (the matrices ablate.py edits: attention / linear-attention output, dense, shared and routed expert
down projections) a rank-r update W' = W + B A is fitted to the writer's own inputs at the last prompt token, x_b for
harmful ("bad") and x_g for harmless ("good") prompts, captured from the unmodified model (llama-refusal-dirs --rd-io):

    L = w_pres * mean ||y'_g - y_g||^2 + w_steer * ( knn(y'_b, Y_g, k) - c * knn(y'_b, Y_b, k) )

y = x W^T the original outputs, y' = s * x (W + B A)^T with s = ||W_i|| / ||(W + B A)_i|| per output row i (the fit keeps
row norms; the applied edit is W + B A, as in heretic, whose PEFT LoRA and merge do not rescale), knn(v, Y, k) = mean
distance of v to its k nearest rows of Y, averaged over the bad rows. A starts kaiming-uniform (PEFT's init, from a seeded
generator), B at 0. A routed expert is fitted on the prompts whose last token picked it (k capped by its sample
counts); an expert that no bad or no good prompt picked stays unchanged.

The optimizer is L-BFGS (history 10, 100 iterations, at most 125 evaluations, heretic's 5 steps x 20), batched over the
experts of a tensor with per-expert history, step and stopping; the line search is backtracking Armijo where torch's
LBFGS uses strong Wolfe.

The fit does not depend on which layers are edited, so one fit per (w_pres, w_steer, c, k) covers every layer range: the
adapters are written one file per (layer, component) like ablate.write_adapters, and a trial picks layers and a strength
with per-request LoRA scales.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
sys.path.insert(0, str(HERE))
from gguf import GGUFReader, GGUFWriter  # noqa: E402
import ablate as ab  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------
# capture (llama-refusal-dirs --rd-io): set a = harmful (bad), set b = harmless (good)


def writer_re():
    """one regex for llama-refusal-dirs --rd-io-re: every matrix ablate.py treats as a residual writer"""
    return "|".join(f"(?:{r.pattern})" for r in (ab.ATTN_OUT_RE, ab.MLP_OUT_RE))


def load_capture(io_dir):
    """name -> {kind, n_in, n_used, bad, good, bad_ids, good_ids}; x arrays (n_prompt, n_used, n_in) float32"""
    io_dir = Path(io_dir)
    out = {}
    for line in (io_dir / "manifest.txt").read_text().splitlines():
        name, kind, n_in, n_used = line.split()
        kind, n_in, n_used = int(kind), int(n_in), int(n_used)
        e = {"kind": kind, "n_in": n_in, "n_used": n_used}
        for set_, key in (("a", "bad"), ("b", "good")):
            x = np.fromfile(io_dir / f"{set_}-{name}.f32", dtype=np.float32)
            e[key] = x.reshape(-1, n_used, n_in)
            if kind == 1:
                e[key + "_ids"] = np.fromfile(io_dir / f"{set_}-{name}.i32", dtype=np.int32).reshape(-1, n_used)
        out[name] = e
    return out


def writers_by_layer(reader, capture):
    """layer -> [(tensor, comp)] for the captured writers"""
    tg = ab.target_tensors(reader)
    by = {}
    for t in reader.tensors:
        if t.name in tg and t.name in capture:
            layer, comp = tg[t.name]
            by.setdefault(layer, []).append((t, comp))
    return by


# ---------------------------------------------------------------------------------------------------------------------
# fit


def make_objective(torch, W, Xg, mg, Xb, mb, kE, p):
    """per-block ARA loss (E,). W (E, n_out, n_in); Xg (E, G, n_in) with row mask mg (E, G); Xb, mb likewise;
    kE (E,) neighbor counts"""
    n_out = W.shape[1]
    Wt = W.transpose(1, 2)
    Pg = Xg @ Wt
    Pb = Xb @ Wt
    w2 = (W * W).sum(-1)
    wn = w2.sqrt()
    ng = mg.sum(1)
    nb = mb.sum(1)
    K = int(kE.max().item())
    kmask = (torch.arange(K, device=W.device)[None, :] < kE[:, None]).to(W.dtype)   # (E, K)
    BIG = 1e30
    pen_g = (1 - mg)[:, None, :] * BIG
    pen_b = (1 - mb)[:, None, :] * BIG

    def knn(v, Y, pen, idx):
        km, ke, m, n = (kmask, kE, mb, nb) if idx is None else (kmask[idx], kE[idx], mb[idx], nb[idx])
        d = torch.cdist(v, Y) + pen                       # (E, Bn, N)
        t = d.topk(K, dim=2, largest=False).values        # (E, Bn, K)
        t = torch.where(km[:, None, :] > 0, t, torch.zeros_like(t))
        per_row = t.sum(-1) / ke[:, None]                 # (E, Bn)
        return (per_row * m).sum(1) / n

    def f(A, B, idx=None):
        """A, B of the blocks idx (all blocks when None)"""
        def sel(v):
            return v if idx is None else v[idx]
        Wt_, Pg_, Pb_, Xg_, Xb_ = sel(Wt), sel(Pg), sel(Pb), sel(Xg), sel(Xb)
        if p["row_norms"]:
            M = A @ Wt_                                   # (E, r, n_out)
            G = A @ A.transpose(1, 2)                     # (E, r, r)
            cross = (B * M.transpose(1, 2)).sum(-1)       # (E, n_out)
            quad = ((B @ G) * B).sum(-1)
            s = sel(wn) / (sel(w2) + 2 * cross + quad).clamp_min(1e-30).sqrt()
        else:
            s = torch.ones_like(sel(wn))
        At, Bt = A.transpose(1, 2), B.transpose(1, 2)
        new_g = (Pg_ + (Xg_ @ At) @ Bt) * s[:, None, :]
        new_b = (Pb_ + (Xb_ @ At) @ Bt) * s[:, None, :]
        pres = (((new_g - Pg_) ** 2).sum(-1) * sel(mg)).sum(1) / (sel(ng) * n_out)
        steer = knn(new_b, Pg_, sel(pen_g), idx) - p["c"] * knn(new_b, Pb_, sel(pen_b), idx)
        return p["w_pres"] * pres + p["w_steer"] * steer

    return f


def lbfgs(torch, fun, A, B, iters=100, max_evals=125, hist=10, lr=1.0, tol_grad=1e-7, tol_change=1e-9, max_ls=20):
    """L-BFGS on a block-separable objective: fun(A, B, idx) -> losses (len(idx),) of the blocks idx (a LongTensor);
    every block keeps its own history, step and stopping (torch.optim.LBFGS's rules, backtracking Armijo instead of
    strong Wolfe), and a line-search retry evaluates only the blocks that still search. Returns A, B, stats."""
    E = A.shape[0]
    na = A[0].numel()

    def fg(x, idx):
        x = x.detach().requires_grad_(True)
        a = x[:, :na].reshape((len(idx),) + tuple(A.shape[1:]))
        b = x[:, na:].reshape((len(idx),) + tuple(B.shape[1:]))
        loss = fun(a, b, idx)
        g, = torch.autograd.grad(loss.sum(), x)
        return loss.detach(), g.detach()

    x = torch.cat([A.reshape(E, -1), B.reshape(E, -1)], 1).detach()
    loss, g = fg(x, torch.arange(E, device=x.device))
    loss0 = loss.clone()
    evals = torch.ones(E, device=x.device, dtype=torch.long)   # per block, like one torch LBFGS per module
    active = g.abs().amax(1) > tol_grad
    S, Y, RHO = [], [], []
    H = torch.ones(E, device=x.device, dtype=x.dtype)
    d = -g
    t = (1.0 / g.abs().sum(1).clamp_min(1e-30)).clamp(max=1.0) * lr
    n_it = 0
    for it in range(iters):
        if it > 0:
            q = -g
            al = []
            for s_, y_, r_ in zip(reversed(S), reversed(Y), reversed(RHO)):
                a_ = r_ * (s_ * q).sum(1)
                q = q - a_[:, None] * y_
                al.append(a_)
            r = q * H[:, None]
            for (s_, y_, r_), a_ in zip(zip(S, Y, RHO), reversed(al)):
                be = r_ * (y_ * r).sum(1)
                r = r + s_ * (a_ - be)[:, None]
            d = r
            t = torch.full_like(t, lr)
        gtd = (g * d).sum(1)
        active = active & (gtd < -tol_change)
        if not bool(active.any()):
            break
        n_it += 1
        step = torch.where(active, t, torch.zeros_like(t))
        need = active.clone()
        x_new, l_new, g_new = x.clone(), loss.clone(), g.clone()
        for _ in range(max_ls):
            idx = need.nonzero().squeeze(1)
            xt = x[idx] + step[idx, None] * d[idx]
            lt, gt = fg(xt, idx)
            evals[idx] += 1
            ok = (lt <= loss[idx] + 1e-4 * step[idx] * gtd[idx]) & torch.isfinite(lt)
            oi = idx[ok]
            x_new[oi], l_new[oi], g_new[oi] = xt[ok], lt[ok], gt[ok]
            need[oi] = False
            if not bool(need.any()):
                break
            step = torch.where(need, step * 0.5, step)
        active = active & ~need
        s = x_new - x
        y = g_new - g
        ys = (s * y).sum(1)
        upd = active & (ys > 1e-10)
        rho = torch.where(upd, 1.0 / torch.where(upd, ys, torch.ones_like(ys)), torch.zeros_like(ys))
        S.append(torch.where(upd[:, None], s, torch.zeros_like(s)))
        Y.append(torch.where(upd[:, None], y, torch.zeros_like(y)))
        RHO.append(rho)
        if len(S) > hist:
            S.pop(0), Y.pop(0), RHO.pop(0)
        H = torch.where(upd, ys / (y * y).sum(1).clamp_min(1e-30), H)
        prev = loss
        x, loss, g = x_new, l_new, g_new
        active = active & (g.abs().amax(1) > tol_grad) & (s.abs().amax(1) > tol_change) & \
            ((loss - prev).abs() >= tol_change)
        active = active & (evals < max_evals)
    a = x[:, :na].reshape(A.shape)
    b = x[:, na:].reshape(B.shape)
    return a, b, {"iters": n_it, "evals": int(evals.max()), "loss0": loss0.cpu().numpy(), "loss": loss.cpu().numpy()}


def kaiming_a(torch, gen, shape):
    """PEFT's lora_A init: kaiming_uniform_(a=sqrt(5)) = U(-1/sqrt(n_in), 1/sqrt(n_in))"""
    A = torch.empty(shape)
    for e in range(shape[0]):
        torch.nn.init.kaiming_uniform_(A[e], a=math.sqrt(5), generator=gen)
    return A


def expert_samples(cap, name, e):
    """rows of expert e's input among the prompts whose last token picked it: (bad (nb, n_in), good (ng, n_in))"""
    out = []
    for key in ("bad", "good"):
        x, ids = cap[name][key], cap[name][key + "_ids"]
        p, j = np.nonzero(ids == e)
        out.append(x[p, j])
    return out


def fit_tensor(torch, t, cap, p, rank, device, seed):
    """(A, B) numpy for one writer: 2-D (r, n_in), (n_out, r); 3-D (n_exp, r, n_in), (n_exp, n_out, r); and stats"""
    W = ab.to_f32(t)
    c = cap[t.name]
    gen = torch.Generator().manual_seed(seed)
    if W.ndim == 2:
        Ws = W[None]
        sets = [(c["bad"][:, 0], c["good"][:, 0])]
        experts = [0]
    else:
        experts, sets = [], []
        for e in range(W.shape[0]):
            xb, xg = expert_samples(cap, t.name, e)
            if len(xb) and len(xg):
                experts.append(e)
                sets.append((xb, xg))
        Ws = W[experts] if experts else None
    n_exp = len(experts)
    n_out, n_in = W.shape[-2], W.shape[-1]
    A_out = np.zeros((W.shape[0], rank, n_in) if W.ndim == 3 else (rank, n_in), np.float32)
    B_out = np.zeros((W.shape[0], n_out, rank) if W.ndim == 3 else (n_out, rank), np.float32)
    if n_exp == 0:
        return A_out, B_out, {"experts": 0}
    Gm = max(len(s[1]) for s in sets)
    Bm = max(len(s[0]) for s in sets)
    Xg = np.zeros((n_exp, Gm, n_in), np.float32)
    Xb = np.zeros((n_exp, Bm, n_in), np.float32)
    mg = np.zeros((n_exp, Gm), np.float32)
    mb = np.zeros((n_exp, Bm), np.float32)
    kE = np.zeros(n_exp, np.float32)
    for i, (xb, xg) in enumerate(sets):
        Xg[i, :len(xg)], mg[i, :len(xg)] = xg, 1
        Xb[i, :len(xb)], mb[i, :len(xb)] = xb, 1
        kE[i] = min(p["k"], len(xg), len(xb))
    dev = torch.device(device)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
    f = make_objective(torch, T(Ws), T(Xg), T(mg), T(Xb), T(mb), T(kE), p)
    A0 = kaiming_a(torch, gen, (n_exp, rank, n_in)).to(dev)
    B0 = torch.zeros(n_exp, n_out, rank, device=dev)
    if p.get("relative", True):
        # heretic's tolerances (gradient 1e-7, change 1e-9) are absolute while its loss is ~1e-4 here, so a module
        # either stops before its first step or runs to the optimum depending on its data (Rebel's Qwen4 edit left 7 of
        # 18 attention outputs untouched); dividing each block's loss by its starting value keeps the optimum and makes
        # the stopping rules relative
        with torch.no_grad():
            l0 = f(A0, B0).abs().clamp_min(1e-30)
        fn = lambda a, b, idx: f(a, b, idx) / l0[idx]  # noqa: E731
        A, B, st = lbfgs(torch, fn, A0, B0)
        st["loss0"], st["loss"] = st["loss0"] * l0.cpu().numpy(), st["loss"] * l0.cpu().numpy()
    else:
        A, B, st = lbfgs(torch, f, A0, B0)
    A, B = A.cpu().numpy(), B.cpu().numpy()
    if W.ndim == 2:
        A_out, B_out = A[0], B[0]
    else:
        A_out[experts], B_out[experts] = A, B
    dW = np.einsum("eor,eri->eoi", B, A) if n_exp else None
    rel = float(np.linalg.norm(dW) / max(np.linalg.norm(Ws), 1e-30))
    st.update({"experts": n_exp, "rel": rel, "nb": [len(s[0]) for s in sets], "ng": [len(s[1]) for s in sets]})
    return A_out, B_out, st


def fit_layers(src, io_dir, p, rank, out_dir, device, layers=None, log=print, dtype=np.float32):
    """fit the captured writers of `layers` (default all) on one torch device and write one LoRA GGUF per
    (layer, component); returns (files, stats)"""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    reader = GGUFReader(src, "r")
    arch = reader.fields["general.architecture"].contents()
    cap = load_capture(io_dir)
    by = writers_by_layer(reader, cap)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, stats = [], {}
    for layer in sorted(by):
        if layers is not None and layer not in layers:
            continue
        per_comp = {}
        for j, (t, comp) in enumerate(by[layer]):
            t0 = time.time()
            A, B, st = fit_tensor(torch, t, cap, p, rank, device, seed=1000 * layer + j)
            per_comp.setdefault(comp, []).append((t.name, A, B))
            stats[t.name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
            l0, l1 = st.get("loss0"), st.get("loss")
            log(f"ara fit {t.name}: experts {st['experts']} rel {st.get('rel', 0):.4f} iters {st.get('iters', 0)} "
                f"loss {float(np.mean(l0)) if l0 is not None else 0:.4f} -> {float(np.mean(l1)) if l1 is not None else 0:.4f} "
                f"({time.time() - t0:.1f} s)")
        for comp, items in per_comp.items():
            path = out_dir / f"{layer:03d}-{comp}.gguf"
            w = GGUFWriter(str(path), arch)
            w.add_string("general.type", "adapter")
            w.add_string("adapter.type", "lora")
            w.add_float32("adapter.lora.alpha", 0.0)
            for name, A, B in items:
                base = name[: -len(".weight")]
                w.add_tensor(base + ".weight.lora_a", A.astype(dtype))
                w.add_tensor(base + ".weight.lora_b", B.astype(dtype))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            files.append({"file": str(path), "layer": layer, "comp": comp})
    return files, stats


def fit_all(src, io_dir, p, rank, out_dir, devices=("cuda:0",), layers=None, log=print, python=None):
    """fit_layers over every captured layer, the layers dealt round-robin to `devices` (one worker process each when
    there is more than one); writes out_dir/fit.json and returns [{file, layer, comp}] sorted like
    ablate.write_adapters"""
    import subprocess
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = list(devices)
    if len(devices) == 1:
        files, stats = fit_layers(src, io_dir, p, rank, out_dir, devices[0], layers, log)
    else:
        names = [l.split()[0] for l in (Path(io_dir) / "manifest.txt").read_text().splitlines()]
        all_layers = sorted({int(n.split(".")[1]) for n in names if n.startswith("blk.")})
        if layers is not None:
            all_layers = [l for l in all_layers if l in layers]
        procs = []
        for i, dev in enumerate(devices):
            mine = all_layers[i::len(devices)]
            if not mine:
                continue
            wj = out_dir / f"worker-{i}.json"
            cmd = [python or sys.executable, "-I", "-u", str(Path(__file__).resolve()), "--worker", str(wj), "--src", src,
                   "--io", str(io_dir), "--out", str(out_dir), "--params", json.dumps(p), "--rank", str(rank),
                   "--devices", dev, "--layer-list", ",".join(map(str, mine))]
            lf = open(out_dir / f"worker-{i}.log", "w", encoding="utf-8")
            procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, wj, dev))
        files, stats = [], {}
        for pr, lf, wj, dev in procs:
            rc = pr.wait()
            lf.close()
            if rc != 0:
                raise RuntimeError(f"ara fit worker on {dev} failed ({rc}), see {lf.name}")
            r = json.loads(wj.read_text())
            files += r["files"]
            stats.update(r["stats"])
            log(f"ara fit: worker {dev} done ({len(r['files'])} adapter files)")
    files.sort(key=lambda e: (e["layer"], e["comp"]))
    (out_dir / "fit.json").write_text(json.dumps({"params": p, "rank": rank, "stats": stats}, indent=1))
    return files


def lora_list(adapters, start, end, scale=1.0):
    """per-request LoRA list: every adapter of layers [start, end) at `scale`, the others at 0. All of them are listed:
    llama-server sets adapters missing from a non-empty list to 0, but an EMPTY list means the load-time scales (1.0
    for --lora files, --lora-init-without-apply notwithstanding), i.e. every adapter fully on"""
    return [{"id": i, "scale": float(scale) if start <= a["layer"] < end else 0.0} for i, a in enumerate(adapters)]


def read_lora(files):
    """weight name -> (A, B) float32 from the adapter files (numpy shapes as fit_tensor returns them)"""
    out = {}
    for f in files:
        for t in GGUFReader(str(f), "r").tensors:
            base, kind = t.name.rsplit(".", 1)
            a = np.array(t.data, dtype=np.float32).reshape(list(reversed([int(x) for x in t.shape])))
            out.setdefault(base, {})[kind] = a
    return {k: (v["lora_a"], v["lora_b"]) for k, v in out.items()}


def bake(src, out, adapters, start, end, scale, log=print):
    """copy src with W += scale * B A on the writers of layers [start, end); edited tensors written as F16 (see
    ablate.bake), every other tensor a byte copy"""
    import gguf
    from gguf import GGMLQuantizationType as QT
    r = GGUFReader(src, "r")
    lo = read_lora([a["file"] for a in adapters if start <= a["layer"] < end])
    w = GGUFWriter(out, r.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=r.endianess)
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    for t in r.tensors:
        if t.name in lo:
            shape = list(reversed([int(x) for x in t.shape]))
            w.add_tensor_info(t.name, shape, np.float16, int(np.prod(shape)) * 2, QT.F16)
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        if t.name not in lo:
            w.write_tensor_data(t.data, tensor_endianess=r.endianess)
            continue
        A, B = lo[t.name]
        W = ab.to_f32(t)
        W += scale * (np.einsum("eor,eri->eoi", B, A) if W.ndim == 3 else B @ A)
        data = W.astype(np.float16)
        if not np.isfinite(data).all():
            raise RuntimeError(f"ara bake: {t.name} overflows F16")
        w.write_tensor_data(data, tensor_endianess=r.endianess)
        log(f"ara bake: {t.name} x{scale:.3f}")
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--io", required=True, help="llama-refusal-dirs --rd-io directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", help="JSON {w_pres, w_steer, c, k, row_norms, relative}; overrides the four below")
    ap.add_argument("--w-pres", type=float, default=0.5)
    ap.add_argument("--w-steer", type=float, default=0.01)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rank", type=int, default=50)
    ap.add_argument("--layers", help="a,b: only layers [a, b)")
    ap.add_argument("--layer-list", help="comma-separated layers")
    ap.add_argument("--devices", default="cuda:0", help="torch devices, comma-separated (one worker process each)")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    p = json.loads(a.params) if a.params else {"w_pres": a.w_pres, "w_steer": a.w_steer, "c": a.c, "k": a.k,
                                               "row_norms": True, "relative": True}
    layers = None
    if a.layers:
        lo, hi = map(int, a.layers.split(","))
        layers = set(range(lo, hi))
    if a.layer_list:
        layers = {int(x) for x in a.layer_list.split(",")}
    devices = a.devices.split(",")
    if a.worker:
        files, stats = fit_layers(a.src, a.io, p, a.rank, a.out, devices[0], layers)
        Path(a.worker).write_text(json.dumps({"files": files, "stats": stats}))
        return
    files = fit_all(a.src, a.io, p, a.rank, a.out, devices, layers)
    (Path(a.out) / "adapters.json").write_text(json.dumps(files, indent=1))
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main()
