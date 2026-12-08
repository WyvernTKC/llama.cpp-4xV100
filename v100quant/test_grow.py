"""Offline checks of the progressive allocation logic (grow_pick) against fake KLD models. No GPU, no model files."""
import math
import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100quant as vq  # noqa: E402

LOW = "q4_1"
LOW_BPW = vq.BPW[LOW]
LAYERS = 40
UNITS = {}
for l in range(LAYERS):
    UNITS[f"{l}:down"] = {"layer": l, "kind": "down", "tensors": [], "n": 1_000_000}
    UNITS[f"{l}:gateup"] = {"layer": l, "kind": "gateup", "tensors": [], "n": 2_000_000}
ST = {"inspect": {"units": UNITS}}


def cands(band):
    out = []
    for kind in ("down", "gateup"):
        for i in range(0, LAYERS, band):
            out.append({"name": f"{kind}-L{i}-{i + band - 1}", "units": [f"{l}:{kind}" for l in range(i, i + band)]})
    return out


def weight(u):   # early layers matter most, down matters more per unit
    return (1.0 + 4.0 * math.exp(-UNITS[u]["layer"] / 6)) * (2.0 if u.endswith("down") else 1.0)


def make_model(kind):
    hi_k, lo_k = 0.0, 0.1
    total = sum(weight(u) for u in UNITS)

    def kld_of(high):
        low_w = sum(weight(u) for u in UNITS if u not in high)
        if kind == "saturating":   # sub-additive in the lowered weight
            x = 1 - math.exp(-3.0 * low_w / total)
            top = 1 - math.exp(-3.0)
            m = lo_k * x / top
        else:                       # additive
            m = lo_k * low_w / total
        return {"mean": m, "p999": 20 * m}
    return {"mean": hi_k, "p999": hi_k}, {"mean": lo_k, "p999": 20 * lo_k}, kld_of


def run(kind, band, max_gb, exact):
    hik, lok, kld_of = make_model(kind)
    calls = []

    def evaluate(accepted, c):
        calls.append(c["name"])
        return kld_of(set(accepted) | set(c["units"]))
    base = sum(u["n"] for u in UNITS.values()) * vq.BPW[LOW] / 8
    acc, hist = vq.grow_pick(UNITS, LOW, cands(band), base, hik, lok, max_gb * 1e9, evaluate, 0.0, exact)
    return acc, hist, len(calls), base


def size(acc, base):
    return base + sum(UNITS[u]["n"] for u in acc) * (vq.BPW[vq.HIGH] - vq.BPW[LOW]) / 8


def main():
    ok = True
    for kind in ("saturating", "additive"):
        base = sum(u["n"] for u in UNITS.values()) * vq.BPW[LOW] / 8
        cap = (base + 0.30 * (base * (vq.BPW[vq.HIGH] - vq.BPW[LOW]) / vq.BPW[LOW])) / 1e9   # room for ~30% of units
        a_lazy, h_lazy, n_lazy, _ = run(kind, 4, cap, False)
        a_ex, h_ex, n_ex, _ = run(kind, 4, cap, True)
        s = size(a_lazy, base)
        _, hk, kf = make_model(kind)
        # reference: the same measure for 2 alternatives at the same size: the best static order (additive truth) and random
        same = a_lazy == a_ex
        fits = s <= cap * 1e9
        print(f"{kind:10s} lazy {n_lazy:4d} probes, exact {n_ex:4d} probes, same set: {same}, units high {len(a_lazy)}, "
              f"size {s / 1e9:.3f}/{cap:.3f} GB, KLD {kf(a_lazy)['mean']:.5f}, steps {[h['name'] for h in h_lazy][:6]}...")
        ok &= fits and (same or kind == "additive")
        # singles reached the cap when bands no longer fit
        if kind == "saturating":
            ok &= len(a_lazy) >= 10
        # KLD must be monotone down along history
        ks = [h["kld"]["mean"] for h in h_lazy]
        ok &= all(x > y for x, y in zip(ks, ks[1:]))
    # gain <= 0 stops: constant KLD
    def flat(accepted, c):
        return {"mean": 0.05, "p999": 1.0}
    base = sum(u["n"] for u in UNITS.values()) * vq.BPW[LOW] / 8
    acc, hist = vq.grow_pick(UNITS, LOW, cands(4), base, {"mean": 0.0, "p999": 0.0}, {"mean": 0.05, "p999": 1.0}, 1e12, flat, 0.0, False)
    print("flat model: accepted", len(acc), "(expect 0)")
    ok &= len(acc) == 0
    # cap below the first band: only singles can be taken
    one = UNITS["0:down"]["n"] * (vq.BPW[vq.HIGH] - vq.BPW[LOW]) / 8
    hik, lok, kf = make_model("saturating")
    acc, hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, base + 2.5 * one,
                             lambda a, c: kf(set(a) | set(c["units"])), 0.0, False)
    print("tiny cap: accepted", sorted(acc), "size ok:", size(acc, base) <= base + 2.5 * one)
    ok &= size(acc, base) <= base + 2.5 * one and len(acc) >= 1
    # KLD target: stops at the first accepted mix at or below it, and takes nothing if all-low already meets it
    hik, lok, kf = make_model("saturating")
    ev = lambda a, c: kf(set(a) | set(c["units"]))
    full_acc, full_hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, 1e12, ev, 0.0, False)
    tgt = full_hist[2]["kld"]["mean"]
    acc, hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, 1e12, ev, 0.0, False, None, tgt)
    print("target", f"{tgt:.5f}", "steps", len(hist), "(expect 3), last", f"{hist[-1]['kld']['mean']:.5f}")
    ok &= len(hist) == 3 and hist[-1]["kld"]["mean"] <= tgt and all(h["kld"]["mean"] > tgt for h in hist[:-1])
    acc, hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, 1e12, ev, 0.0, False, None, lok["mean"])
    ok &= len(acc) == 0
    # --grow-min-gain-per-gb: the uncapped path cut before the first step whose gain per GB, as a median with the
    # previous window - 1 steps, is below the price; with a cap too, whichever comes first. Additive model: its gains per
    # GB fall along the path like Qwen4's (the saturating one's rise in the middle)
    hik, lok, kf = make_model("additive")
    ev = lambda a, c: kf(set(a) | set(c["units"]))
    _, full_hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, 1e12, ev, 0.0, False)
    pgs = [h["gain_per_gb"] for h in full_hist]
    ok &= all(abs(h["gain_per_gb"] - h["gain"] / (h["size"] - (full_hist[i - 1]["size"] if i else base)) * 1e9) < 1e-9
              for i, h in enumerate(full_hist))
    cuts = []
    for w in (1, 3):
        for t in (pgs[len(pgs) // 4], pgs[len(pgs) // 2], 0.5 * min(pgs)):
            want = next((i for i in range(len(pgs)) if float(np.median(pgs[max(0, i - w + 1):i + 1])) < t), len(pgs))
            _, hist = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, 1e12, ev, 0.0, False,
                                   min_gain_per_gb=t, gain_window=w)
            cuts.append(len(hist))
            ok &= hist == full_hist[:want]
    print("price stops (window 1, then 3):", cuts, "of", len(pgs), "steps")
    ok &= 0 < cuts[0] < cuts[1] < len(pgs) and cuts[2] == len(pgs) and cuts[5] == len(pgs)
    capped = base + 0.3 * (base * (vq.BPW[vq.HIGH] - LOW_BPW) / LOW_BPW)
    _, h_cap = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, capped, ev, 0.0, False)
    _, h_both = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, capped, ev, 0.0, False, min_gain_per_gb=0.5 * min(pgs))
    ok &= h_both == h_cap
    # default score = TV when all three measurements carry it, mean alone otherwise; --score mean,tv averages both;
    # p99.9 and chat are guards, not scored
    hi0, lo0, k0 = {"mean": 0.0, "p999": 0.0}, {"mean": 1.0, "p999": 1.0}, {"mean": 0.5, "p999": 0.9}
    g1 = vq.gap_score(dict(k0, tv=0.7, chat=0.8), dict(hi0, tv=0.0, chat=0.0), dict(lo0, tv=1.0, chat=1.0))
    g2 = vq.gap_score(dict(k0, tv=0.7, chat=0.8), hi0, dict(lo0, tv=1.0, chat=1.0))
    keep, vq.SCORE_KEYS = vq.SCORE_KEYS, ("mean", "tv")
    g3 = vq.gap_score(dict(k0, tv=0.7, chat=0.8), dict(hi0, tv=0.0, chat=0.0), dict(lo0, tv=1.0, chat=1.0))
    vq.SCORE_KEYS = keep
    print("gap with tv", g1, "(expect 0.7), without", g2, "(expect 0.5), mean,tv", g3, "(expect 0.6)")
    ok &= abs(g1 - 0.7) < 1e-12 and abs(g2 - 0.5) < 1e-12 and abs(g3 - 0.6) < 1e-12
    r = vq.guard_rises(dict(k0, chat=0.2), dict(k0, p999=1.5, chat=0.5), dict(hi0, chat=0.0), dict(lo0, chat=1.0))
    print("guard rises", r, "(expect p999 0.6, chat 0.3)")
    ok &= abs(r["p999"] - 0.6) < 1e-12 and abs(r["chat"] - 0.3) < 1e-12
    # saturating predictor: passes through the all-low arm, equals the plain sum for small sums
    f = {"c": 0.08}
    s_all = 0.08 * 0.0363 / (0.08 - 0.0363)   # sum whose saturated value is the all-low gap
    print("saturate", vq.saturate(s_all, f), "(expect 0.0363)", vq.saturate(1e-5, f), "(expect ~1e-5)")
    ok &= abs(vq.saturate(s_all, f) - 0.0363) < 1e-12 and abs(vq.saturate(1e-5, f) - 1e-5) < 1e-8
    # batched measuring (width > 1, as on several GPU groups): same picks, every batch fits, fewer rounds
    for kind in ("saturating", "additive"):
        hik, lok, kf = make_model(kind)
        cap = base + 0.3 * (base * (vq.BPW[vq.HIGH] - vq.BPW[LOW]) / vq.BPW[LOW])
        single = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, cap, lambda a, c: kf(set(a) | set(c["units"])), 0.0, False)
        rounds = []

        def many(a, cs):
            rounds.append(len(cs))
            return [kf(set(a) | set(c["units"])) for c in cs]
        wide = vq.grow_pick(UNITS, LOW, cands(4), base, hik, lok, cap, lambda a, c: many(a, [c])[0], 0.0, False,
                            width=lambda size: 4, evaluate_many=many)
        same = single[0] == wide[0] and [h["name"] for h in single[1]] == [h["name"] for h in wide[1]]
        print(f"width 4 ({kind}): same picks {same}, {len(rounds)} measuring rounds for {sum(rounds)} probes, max batch {max(rounds)}")
        ok &= same and max(rounds) <= 4
    # --grow-max-bands: at most N accepted, ranked by gain per band. Model where a gate/up band closes more of the gap
    # than a down band but costs twice the bytes: per GB picks down first, per band picks gate/up first
    def w2(u):
        return (1.0 + 4.0 * math.exp(-UNITS[u]["layer"] / 6)) * (1.5 if u.endswith("gateup") else 1.0)
    tot2 = sum(w2(u) for u in UNITS)
    kf2 = lambda high: {"mean": 0.1 * sum(w2(u) for u in UNITS if u not in high) / tot2, "p999": 1.0}
    ev2 = lambda a, c: kf2(set(a) | set(c["units"]))
    lo2 = {"mean": 0.1, "p999": 1.0}
    hi2 = {"mean": 0.0, "p999": 1.0}
    _, per_gb = vq.grow_pick(UNITS, LOW, cands(4), base, hi2, lo2, 1e12, ev2, 0.0, False, None, None, 3)
    _, per_bd = vq.grow_pick(UNITS, LOW, cands(4), base, hi2, lo2, 1e12, ev2, 0.0, False, None, None, 3, per_band=True)
    _, free = vq.grow_pick(UNITS, LOW, cands(4), base, hi2, lo2, 1e12, ev2, 0.0, False)
    print("max bands 3: per GB", [h["name"] for h in per_gb], "per band", [h["name"] for h in per_bd])
    ok &= len(per_gb) == 3 and len(per_bd) == 3 and len(free) > 3
    ok &= per_gb[0]["name"] == "down-L0-3" and per_bd[0]["name"] == "gateup-L0-3"
    ok &= [h["name"] for h in per_gb] == [h["name"] for h in free[:3]]
    ok &= per_bd[-1]["kld"]["mean"] < per_gb[-1]["kld"]["mean"]   # 3 slots: per band closes more of the gap
    # --indep-text: the score averages tv and i_tv; a comparison where one side lacks i_tv scores on tv alone
    keep, vq.SCORE_KEYS = vq.SCORE_KEYS, ("tv", "i_tv")
    h3, l3 = dict(hi0, tv=0.0, i_tv=0.0), dict(lo0, tv=1.0, i_tv=1.0)
    g4 = vq.gap_score(dict(k0, tv=0.7, i_tv=0.3), h3, l3)
    g5 = vq.gap_score(dict(k0, tv=0.7), h3, l3)
    sk = vq.score_keys(dict(k0, tv=0.7, i_tv=0.3), dict(k0, tv=0.6), h3, l3)
    print("indep score", g4, "(expect 0.5), without i_tv", g5, "(expect 0.7), joint keys", sk, "(expect ['tv'])")
    ok &= abs(g4 - 0.5) < 1e-12 and abs(g5 - 0.7) < 1e-12 and sk == ["tv"]
    # paired: the i_ arrays get their own block bootstrap, and adding them does not move the eval-text terms
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    try:
        rng = np.random.default_rng(1)
        arr = {}
        for name, shift in (("a", 0.0), ("b", 0.01)):
            arr[name] = {"kld": rng.gamma(0.5, 0.05, 1000) + shift, "tv": rng.uniform(0, 0.2, 1000) + shift,
                         "same": np.ones(1000, bool), "i_kld": rng.gamma(0.5, 0.03, 640) + 2 * shift,
                         "i_tv": rng.uniform(0, 0.1, 640) + 2 * shift, "i_same": np.ones(640, bool)}
        meas = {}
        for name, z in arr.items():
            for kind, cols in (("ind", z), ("plain", {c: v for c, v in z.items() if not c.startswith("i_")})):
                f = tmp / f"{name}-{kind}.npz"
                np.savez(f, **cols)
                meas[name, kind] = {"tok": str(f), **{c: float(v.mean()) for c, v in [("mean", z["kld"]), ("tv", z["tv"])]},
                                    **({"i_mean": float(z["i_kld"].mean()), "i_tv": float(z["i_tv"].mean())} if kind == "ind" else {})}
        hp, lp = dict(mean=0.0, tv=0.0, i_mean=0.0, i_tv=0.0), dict(mean=0.1, tv=0.2, i_mean=0.1, i_tv=0.2)
        pa = vq.paired(meas["a", "ind"], meas["b", "ind"], hp, lp, ("mean", "tv", "i_tv"))
        pb = vq.paired(meas["a", "plain"], meas["b", "plain"], hp, lp, ("mean", "tv", "i_tv"))
        print("paired with i_:", vq.paired_str(pa))
        print("paired without:", vq.paired_str(pb))
        ok &= pa["tv"] == pb["tv"] and pa["mean"] == pb["mean"] and "i_tv" in pa and "i_tv" not in pb
        ok &= abs(pa["score"][0] - (pa["tv"][0] + pa["i_tv"][0]) / 2) < 1e-12 and pa["i_tv"][2] < 0 and pb["score"] == pb["tv"]
        # an arm measured before per-token dumps and backfilled: i_ arrays only -> the i_ terms alone are compared
        f = tmp / "b-ionly.npz"
        np.savez(f, **{c: v for c, v in arr["b"].items() if c.startswith("i_")})
        pi = vq.paired(meas["a", "ind"], dict(meas["b", "ind"], tok=str(f)), hp, lp, ("mean", "tv", "i_tv"))
        print("paired vs i_-only:", vq.paired_str(pi))
        ok &= set(pi) == {"i_tv", "score"} and pi["i_tv"][0] == pa["i_tv"][0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        vq.SCORE_KEYS = keep
    # --mid: a middle type. Unit cost at mid = f * its cost at low. f 0.5 at 0.5 bpw (q5_0) beats every full raise per
    # byte, so the grow takes mid moves; lazy == exact on an additive model; the bytes follow the types; f 1 (useless) =
    # the binary picks
    MID = "q5_0"
    tot = sum(weight(u) for u in UNITS)

    def kf_mid(f):
        def kf(raised):
            return {"mean": 0.1 * sum(weight(u) * (f if raised.get(u) == MID else (0.0 if u in raised else 1.0))
                                      for u in UNITS) / tot, "p999": 1.0}
        return kf

    def ev_mid(kf):
        return lambda a, c: kf({**a, **{u: c.get("to", vq.HIGH) for u in c["units"]}})
    hm, lm = {"mean": 0.0, "p999": 1.0}, {"mean": 0.1, "p999": 1.0}
    cap = base + 0.3 * (base * (vq.BPW[vq.HIGH] - LOW_BPW) / LOW_BPW)
    kf = kf_mid(0.5)
    r_lazy, h_lazy = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, cap, ev_mid(kf), 0.0, False, mid=MID)
    r_ex, h_ex = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, 1e12, ev_mid(kf), 0.0, True, mid=MID)
    r_lz, h_lz = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, 1e12, ev_mid(kf), 0.0, False, mid=MID)
    r_bin, h_bin = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, cap, ev_mid(kf), 0.0, False)
    bytes_of = lambda r: base + sum(UNITS[u]["n"] * (vq.BPW[t] - LOW_BPW) for u, t in r.items()) / 8
    n_mid = sum(t == MID for t in r_lazy.values())
    seq = [(h["name"], h["to"]) for h in h_lazy]
    print(f"mid f 0.5: {n_mid} units at {MID}, {len(r_lazy) - n_mid} high, KLD {kf(r_lazy)['mean']:.5f} vs binary "
          f"{kf(r_bin)['mean']:.5f} at the same cap; uncapped lazy == exact {h_lz == h_ex}; "
          f"first {seq[:3]}")
    ok &= h_lz == h_ex and r_lz == r_ex and set(r_ex.values()) == {vq.HIGH} and len(r_ex) == len(UNITS)
    ok &= abs(h_lazy[-1]["size"] - bytes_of(r_lazy)) < 1 and h_lazy[-1]["size"] <= cap
    ok &= n_mid > 0 and kf(r_lazy)["mean"] < kf(r_bin)["mean"]
    ok &= any(h["to"] == vq.HIGH and any(u in {x for g in h_lazy[:i] for x in g["units"]} for u in h["units"])
              for i, h in enumerate(h_lazy))   # some units went low -> mid -> high
    ks = [h["kld"]["mean"] for h in h_lazy]
    ok &= all(x > y for x, y in zip(ks, ks[1:]))
    kf1 = kf_mid(1.0)
    r1, h1 = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, cap, ev_mid(kf1), 0.0, False, mid=MID)
    r0, h0 = vq.grow_pick(UNITS, LOW, cands(4), base, hm, lm, cap, ev_mid(kf1), 0.0, False)
    print("mid f 1.0: same picks as without --mid", [h["name"] for h in h1] == [h["name"] for h in h0],
          "types", sorted(set(r1.values())))
    ok &= [h["name"] for h in h1] == [h["name"] for h in h0] and set(r1.values()) <= {vq.HIGH}
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


main()
