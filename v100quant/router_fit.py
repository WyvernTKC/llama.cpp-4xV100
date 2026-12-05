#!/usr/bin/env python3
"""Calibrate the F32 MoE routers of a quantized model against its high-precision teacher.

Inputs are dumps made by llama-router-dump (x-<layer>.f32 = the activations that multiply ffn_gate_inp) of the teacher
and of the student over the same tokens. For every layer the teacher's routing distribution softmax(Xt @ Wt^T) is the
target; the student's router W is fitted so that softmax(Xq @ W^T) matches it (KL), starting from the student's own
router, regularized towards the teacher's, with early stopping on held-out chunks. A layer is only changed when the
held-out KL and top-k agreement both improve. The shared-expert gate (ffn_gate_inp_shexp, one vector) gets the same
treatment on sigmoid(Xq @ w) vs sigmoid(Xt @ wt) when --gate is given. Only the float router tensors change (in their own
F32 / F16 type): no extra bytes, no kernel change.

  router_fit.py diag --teacher T.gguf --student S.gguf --teacher-dump DT --student-dump DS
  router_fit.py fit  --teacher T.gguf --student S.gguf --teacher-dump DT --student-dump DS --out S.router.gguf
"""

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gguf-py"))
from gguf import GGUFReader  # noqa: E402


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_meta(d):
    n, n_embd, n_chunk, n_ctx, n_layers = (int(v) for v in (Path(d) / "meta.txt").read_text().split())
    layers = sorted(int(re.match(r"x-(\d+)\.f32", p.name).group(1)) for p in Path(d).glob("x-*.f32"))
    return {"n": n, "n_embd": n_embd, "n_chunk": n_chunk, "n_ctx": n_ctx, "layers": layers}


def load_x(d, il, meta):
    return np.memmap(Path(d) / f"x-{il}.f32", dtype=np.float32, mode="r", shape=(meta["n"], meta["n_embd"]))


class Model:
    def __init__(self, path):
        self.r = GGUFReader(path, "r")
        self.arch = self.r.fields["general.architecture"].contents()
        self.t = {t.name: t for t in self.r.tensors}
        f = self.r.fields.get(f"{self.arch}.expert_used_count")
        self.k = int(f.contents()) if f else 8

    def get(self, name):
        t = self.t.get(name)
        return None if t is None else np.array(t.data, dtype=np.float32)   # router: [n_expert, n_embd]; shared gate [n_embd]


def route_metrics(torch, zq, zt, k):
    """routing agreement of student logits zq with teacher logits zt, rows = tokens"""
    lpt = torch.log_softmax(zt, -1)
    lpq = torch.log_softmax(zq, -1)
    kl = (lpt.exp() * (lpt - lpq)).sum(-1).mean().item()
    it, iq = zt.topk(k, -1).indices, zq.topk(k, -1).indices
    hit = (it.unsqueeze(-1) == iq.unsqueeze(-2)).any(-1).float().mean().item()            # |A n B| / k
    top1 = (zt.argmax(-1) == zq.argmax(-1)).float().mean().item()

    def wts(z, idx):   # renormalized top-k weights as a dense vector
        p = torch.softmax(z, -1)
        v = torch.zeros_like(p).scatter(-1, idx, p.gather(-1, idx))
        return v / v.sum(-1, keepdim=True)
    wl1 = (wts(zt, it) - wts(zq, iq)).abs().sum(-1).mean().item()
    return {"kl": kl, "topk_overlap": hit, "top1": top1, "weight_l1": wl1}


def fit_router(torch, xq, zt, w0, wt, k, split, iters, lam, dev):
    """minimize KL(teacher || student) on tokens [0, split), early stop on [split, N). returns (W, metrics before/after)"""
    xq = xq.to(dev)
    zt = zt.to(dev)
    w0, wt = w0.to(dev), wt.to(dev)
    tr, va = slice(0, split), slice(split, None)
    base_va = route_metrics(torch, xq[va] @ w0.T, zt[va], k)
    base_tr = route_metrics(torch, xq[tr] @ w0.T, zt[tr], k)
    w = w0.clone().requires_grad_(True)
    pt = torch.softmax(zt[tr], -1)
    lpt = torch.log_softmax(zt[tr], -1)
    norm = (wt ** 2).sum()
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=10, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lpq = torch.log_softmax(xq[tr] @ w.T, -1)
        loss = (pt * (lpt - lpq)).sum(-1).mean() + lam * ((w - wt) ** 2).sum() / norm
        loss.backward()
        return loss

    best, best_w, since = base_va["kl"], w0.clone(), 0
    for it in range(iters // 10):
        opt.step(closure)
        with torch.no_grad():
            m = route_metrics(torch, xq[va] @ w.T, zt[va], k)
        if m["kl"] < best:
            best, best_w, since = m["kl"], w.detach().clone(), 0
        else:
            since += 1
            if since >= 2:
                break
    after_va = route_metrics(torch, xq[va] @ best_w.T, zt[va], k)
    return best_w.cpu(), {"base_val": base_va, "base_train": base_tr, "fit_val": after_va, "steps": (it + 1) * 10}


def fit_gate(torch, xq, gt, w0, split, iters, dev):
    """shared-expert gate: sigmoid(x @ w), fit to the teacher's sigmoid output (MSE), early stop on held-out"""
    xq, gt, w0 = xq.to(dev), gt.to(dev), w0.to(dev)
    st = torch.sigmoid(gt)

    def mse(w, sl):
        return ((torch.sigmoid(xq[sl] @ w) - st[sl]) ** 2).mean().item()
    tr, va = slice(0, split), slice(split, None)
    base = mse(w0, va)
    w = w0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=10, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = ((torch.sigmoid(xq[tr] @ w) - st[tr]) ** 2).mean()
        loss.backward()
        return loss
    best, best_w, since = base, w0.clone(), 0
    for _ in range(iters // 10):
        opt.step(closure)
        m = mse(w.detach(), va)
        if m < best:
            best, best_w, since = m, w.detach().clone(), 0
        else:
            since += 1
            if since >= 2:
                break
    return best_w.cpu(), {"base_val_mse": base, "fit_val_mse": best}


def patch_f32(src, out, tensors):
    """copy src to out and overwrite the data of the named F32 / F16 tensors in place, in their own type (every other byte
    is identical)"""
    r = GGUFReader(src, "r")
    by = {t.name: t for t in r.tensors}
    shutil.copyfile(src, out)
    with open(out, "r+b") as f:
        for name, arr in tensors.items():
            t = by[name]
            if t.tensor_type.name not in ("F32", "F16") or tuple(arr.shape) != tuple(t.data.shape):
                raise RuntimeError(f"{name}: type {t.tensor_type.name} shape {t.data.shape} vs {arr.shape}")
            tensors[name] = arr = np.ascontiguousarray(arr, dtype=t.data.dtype)
            f.seek(int(t.data_offset))
            f.write(arr.tobytes())
    chk = GGUFReader(out, "r")
    cb = {t.name: t for t in chk.tensors}
    for name, arr in tensors.items():
        if not np.array_equal(np.array(cb[name].data, dtype=np.float32), arr.astype(np.float32)):
            raise RuntimeError(f"{name}: readback differs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["diag", "fit"])
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-dump", required=True)
    ap.add_argument("--student-dump", required=True)
    ap.add_argument("--out", help="patched student GGUF (fit)")
    ap.add_argument("--report", help="json with the per-layer metrics")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--iters", type=int, default=80, help="LBFGS iterations per layer (max)")
    ap.add_argument("--lam", type=float, default=1e-3, help="pull towards the teacher router, relative to its norm")
    ap.add_argument("--holdout", type=float, default=0.2, help="fraction of chunks held out")
    ap.add_argument("--min-gain", type=float, default=0.02, help="relative held-out KL drop required to take a layer")
    ap.add_argument("--layers", help="comma list, default all dumped")
    ap.add_argument("--gate", action="store_true",
                    help="also fit the shared-expert gates. Off by default: on test-ornith 4 gates 'improved' held-out sigmoid MSE by "
                         "3-5% (values ~1e-7) and the patched file got worse (KLD 0.01745 -> 0.01827, 99.9% 0.62 -> 0.82)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)

    mt, ms = read_meta(a.teacher_dump), read_meta(a.student_dump)
    if mt["n"] != ms["n"] or mt["n_embd"] != ms["n_embd"]:
        sys.exit(f"dumps differ: {mt} vs {ms}")
    layers = [int(v) for v in a.layers.split(",")] if a.layers else [l for l in mt["layers"] if l in ms["layers"]]
    T, S = Model(a.teacher), Model(a.student)
    split = int(round(mt["n_chunk"] * (1 - a.holdout))) * mt["n_ctx"]
    log(f"{len(layers)} layers, {mt['n']} tokens ({split} fit / {mt['n'] - split} held out), top-{T.k} routing, device {dev}")

    res, tensors = {}, {}
    for il in layers:
        wn, gn = f"blk.{il}.ffn_gate_inp.weight", f"blk.{il}.ffn_gate_inp_shexp.weight"
        wt, ws = T.get(wn), S.get(wn)
        if wt is None or ws is None:
            continue
        xt = torch.from_numpy(np.array(load_x(a.teacher_dump, il, mt)))
        xq = torch.from_numpy(np.array(load_x(a.student_dump, il, ms)))
        wt_t, ws_t = torch.from_numpy(wt), torch.from_numpy(ws)
        zt = (xt.to(dev) @ wt_t.to(dev).T)
        r = {}
        if a.mode == "diag":
            zq = xq.to(dev) @ ws_t.to(dev).T
            r["base_val"] = route_metrics(torch, zq[split:], zt[split:], T.k)
            r["base_train"] = route_metrics(torch, zq[:split], zt[:split], T.k)
            r["teacher_self"] = route_metrics(torch, xt.to(dev)[split:] @ ws_t.to(dev).T, zt[split:], T.k)   # router differs only
            m = r["base_val"]
        else:
            w, r = fit_router(torch, xq, zt, ws_t, wt_t, T.k, split, a.iters, a.lam, dev)
            m = r["base_val"]
            f = r["fit_val"]
            take = f["kl"] < (1 - a.min_gain) * m["kl"] and f["topk_overlap"] >= m["topk_overlap"]
            r["taken"] = bool(take)
            if take:
                tensors[wn] = w.numpy()
            g_t, g_s = T.get(gn), S.get(gn)
            if g_t is not None and g_s is not None and a.gate:
                gw, gr = fit_gate(torch, xq, xt.to(dev) @ torch.from_numpy(g_t).to(dev), torch.from_numpy(g_s), split, a.iters, dev)
                gr["taken"] = bool(gr["fit_val_mse"] < (1 - a.min_gain) * gr["base_val_mse"])
                r["gate"] = gr
                if gr["taken"]:
                    tensors[gn] = gw.numpy()
        res[il] = r
        msg = (f"L{il:2d} val: KL {m['kl']:.5f} top-{T.k} overlap {m['topk_overlap']:.4f} top1 {m['top1']:.4f} "
               f"weight L1 {m['weight_l1']:.4f}")
        if a.mode == "fit":
            msg += (f" -> KL {r['fit_val']['kl']:.5f} overlap {r['fit_val']['topk_overlap']:.4f} top1 {r['fit_val']['top1']:.4f} "
                    f"L1 {r['fit_val']['weight_l1']:.4f} {'TAKEN' if r['taken'] else 'kept'}")
        log(msg)
    if a.mode == "diag":
        kl = [r["base_val"]["kl"] for r in res.values()]
        ov = [r["base_val"]["topk_overlap"] for r in res.values()]
        log(f"mean over layers: KL {np.mean(kl):.5f}, top-{T.k} overlap {np.mean(ov):.4f}; worst layers by overlap: " +
            ", ".join(f"L{i} {res[i]['base_val']['topk_overlap']:.3f}" for i in sorted(res, key=lambda i: res[i]['base_val']['topk_overlap'])[:5]))
    else:
        log(f"{sum(1 for r in res.values() if r['taken'])} routers and {sum(1 for r in res.values() if r.get('gate', {}).get('taken'))} "
            f"gates changed of {len(res)} layers")
        if a.out and tensors:
            patch_f32(a.student, a.out, tensors)
            log(f"wrote {a.out}")
    if a.report:
        Path(a.report).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
