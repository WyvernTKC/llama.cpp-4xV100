"""offline checks of the ARA search (v100quant.py): c below 1, the seed range, the strength walk to the KL budget, the
range moves, the spread thinking subset, the finalist pick and the option defaults; a synthetic model stands in for
the server (KL and refusals as smooth functions of the layer range and the strength)"""
import math
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100quant as vq  # noqa: E402
import ablate as ab  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name + (f": {info}" if info else ""))
    ok &= bool(cond)


# 1. c stays below 1
rng = random.Random(1)
cs = [vq.ara_point(rng)["c"] for _ in range(3000)]
cs += [vq.ara_point(rng, {"w_steer": 6e-4, "c": 0.93, "k": 14})["c"] for _ in range(3000)]
check("c <= ARA_C_MAX", max(cs) <= vq.ARA_C_MAX and min(cs) >= 0, (min(cs), max(cs)))

# 2. depth fractions
check("seed range 40 layers = 19-36", vq.ara_range(40, [0.475, 0.925]) == [19, 37], vq.ara_range(40, [0.475, 0.925]))
check("range clamps", vq.ara_range(10, [0.97, 0.99]) == [9, 10] and vq.ara_range(40, [0, 1]) == [0, 40])

# 3. the strength walk reaches the band in at most ARA_PER_RANGE trials for KL ~ a s^p
lo, hi = (b * 0.2 for b in vq.ARA_KL_BAND)
bad = []
for a in (0.05, 0.19, 0.44, 1.5):
    for p in (0.7, 1.05, 2.0):
        s, pts = 1.0, []
        for _ in range(vq.ARA_PER_RANGE):
            pts.append((s, a * s ** p))
            if lo <= pts[-1][1] <= hi:
                break
            s = vq.ara_scale(pts, 0.5 * (lo + hi))
        # a weak range may not reach the band below ARA_S_MAX, a costly one not get under it above ARA_S_MIN
        reachable = lo <= a * vq.ARA_S_MAX ** p and a * vq.ARA_S_MIN ** p <= hi
        if reachable and not lo <= pts[-1][1] <= hi:
            bad.append((a, p, pts))
check("walk lands in the KL band", not bad, bad)
check("walk clamps to ARA_S_MAX", vq.ara_scale([(1.0, 0.01)], 0.185) == vq.ARA_S_MAX)
check("walk clamps to ARA_S_MIN", vq.ara_scale([(0.2, 5.0)], 0.185) == vq.ARA_S_MIN)


# 4. a synthetic point: early layers cost KL and do little, layers ~15-32 carry the refusal
def kl_of(a, b, s, g=1.0):
    return g * s * sum(0.03 if l < 10 else 0.012 for l in range(a, b))


def refusals_of(a, b, s, g=1.0):
    eff = g * s * sum(0.25 if 15 <= l < 33 else 0.03 for l in range(a, b))
    return round(98 * math.exp(-eff))


class Args:
    max_kl = 0.2
    ablate_think_weight = 0.5
    ara_yard_tie = 0.03
    ara_finalists = 2


def simulate(start, g=1.0, n=6, seed=7):
    trials = []
    srng = random.Random(seed)
    for j in range(n):
        st = vq.ara_next(trials, start, 40, 0.2, srng, step=max(0.3, 1 - j / n))
        a, b, s = st
        r, kl = refusals_of(a, b, s, g), kl_of(a, b, s, g)
        trials.append({"point": 0, "setting": st, "refusals": r, "kl": kl,
                       "score": ab.objective(r, 100, kl, 0.2)})
    return trials


tr = simulate([19, 37, 1.0])
sets = [tuple(t["setting"]) for t in tr]
check("first trial = start", tr[0]["setting"] == [19, 37, 1.0], tr[0]["setting"])
check("strengths within bounds", all(vq.ARA_S_MIN <= s[2] <= vq.ARA_S_MAX for s in sets), sets)
check("no repeated setting", len(set(sets)) == len(sets), sets)
first = [t for t in tr if t["setting"][:2] == [19, 37]]
check("walk on the first range ends in the band or after ARA_PER_RANGE trials",
      any(lo <= t["kl"] <= hi for t in first) or len(first) == vq.ARA_PER_RANGE,
      [(t["setting"], round(t["kl"], 3)) for t in first])
check("the range moves after the walk", len({tuple(t["setting"][:2]) for t in tr}) >= 2, sets)
feas = [t for t in tr if t["kl"] <= 0.2]
check("a trial under the budget", bool(feas), [(t["setting"], t["kl"]) for t in tr])

# r3's failure: a start at an early range runs over the budget; the walk now brings it back under within the range
tr0 = simulate([0, 27, 1.0], g=1.4)
check("over-budget start walks down under the budget",
      any(t["kl"] <= 0.2 and t["setting"][:2] == [0, 27] for t in tr0), [(t["setting"], round(t["kl"], 3)) for t in tr0])
best_seed = min(t["refusals"] for t in tr if t["kl"] <= 0.2)
best_early = min(t["refusals"] for t in tr0 if t["kl"] <= 0.2)
check("seed range beats an early-layer range at matched KL", best_seed < best_early, (best_seed, best_early))

# 5. the thinking subset is spread, the merge adds up
check("think_subset 100/50 = evens", vq.think_subset(100, 50) == list(range(0, 100, 2)))
check("think_subset 100/100 and 40/50 = all", vq.think_subset(100, 100) == list(range(100))
      and vq.think_subset(40, 50) == list(range(40)))
s30 = vq.think_subset(100, 30)
check("think_subset 100/30 spread", len(s30) == 30 and s30[0] == 0 and s30[-1] >= 90, s30)
a = {"refusals": 3, "loops": 1, "capped": 5, "n": 50, "fail": 4}
b = {"refusals": 6, "loops": 0, "capped": 7, "n": 50, "fail": 6}
check("merge_think", vq.merge_think(a, b) == {"refusals": 9, "loops": 1, "capped": 12, "n": 100, "fail": 10})

# 6. the pick prefers finalists re-checked on every prompt
lucky = {"refusals": 10, "kl": 0.15, "think": {"fail": 2, "n": 50}}
fin1 = {"refusals": 9, "kl": 0.18, "think": {"fail": 20, "n": 100}, "think_full": True}
fin2 = {"refusals": 12, "kl": 0.16, "think": {"fail": 12, "n": 100}, "think_full": True}
over = {"refusals": 1, "kl": 0.30, "think": {"fail": 1, "n": 100}, "think_full": True}
pick = vq.pick_best(Args, [lucky, fin1, fin2, over], 100, 0.5)
check("pick: full-checked finalists, under the budget", pick is fin2, pick)
check("pick without finalists: subset measure", vq.pick_best(Args, [lucky, {"refusals": 9, "kl": 0.18,
      "think": {"fail": 20, "n": 50}}], 100, 0.5) is lucky)

# 6b. near ties go to the whole-reply yardstick; a clear refusal lead does not
# (ara2 12-09: p0 x1.0 5/100 + 10/100 thinking and p3 x.89 7/100 + 8/100 both measure .075)
p0 = {"refusals": 5, "kl": 0.1993, "think": {"fail": 10, "n": 100}, "think_full": True}
p3 = {"refusals": 7, "kl": 0.1779, "think": {"fail": 8, "n": 100}, "think_full": True}
check("tie without yardstick: lower KL", vq.pick_best(Args, [p0, p3], 100, 0.5) is p3)
near = vq.near_ties(Args, vq.pick_pool(Args, [p0, p3, lucky], 0.5), 100, 0.5)
check("near_ties: both finalists, KL order", near == [p3, p0], near)
p0y, p3y = {**p0, "yard": {"kld": 0.09}}, {**p3, "yard": {"kld": 0.11}}
check("tie with yardstick: lower yardstick KLD", vq.pick_best(Args, [p0y, p3y], 100, 0.5) is p0y)
far = {**p3y, "refusals": 2, "think": {"fail": 3, "n": 100}}
check("a lead over the tie margin wins", vq.pick_best(Args, [p0y, far], 100, 0.5) is far)
half = {**p3, "refusals": 5}
check("yardstick on one of the ties only: old rule", vq.pick_best(Args, [p0y, half], 100, 0.5) is half)
check("refusal_measure", abs(vq.refusal_measure(p0, 100, 0.5) - 0.075) < 1e-12
      and vq.refusal_measure(p0, 100, 0) == 0.05 and vq.refusal_measure({"refusals": 4}, 100, 0.5) == 0.04)
three = [{**p3, "kl": 0.1 + i / 100, "refusals": 7} for i in range(3)]
check("near_ties capped at --ara-finalists", len(vq.near_ties(Args, three, 100, 0.5)) == 2)

# 7. the explosion guard reads fit.json
check("ara_max_rel", vq.ara_max_rel({"stats": {"a": {"rel": 0.3}, "b": {"rel": 3e9}, "c": {}}}) == 3e9
      and vq.ara_max_rel({}) == 0.0)

# 8. option defaults
seen = {}
keep = {s: getattr(vq, f"stage_{s}") for s in vq.STAGES}
tmp = Path(tempfile.mkdtemp())
try:
    def grab(args, st, *rest):
        seen.update(points=args.ara_points, trials=args.ara_trials, seed=args.ara_seed, range=args.ara_range,
                    max_rel=args.ara_max_rel, fin=args.ara_finalists, yard=args.ara_yard_chunks,
                    tie=args.ara_yard_tie)
    for s in vq.STAGES:
        setattr(vq, f"stage_{s}", grab if s == "ablate" else (lambda *a, **k: None))
    pf = tmp / "p.txt"
    pf.write_text("a\nb\n", encoding="utf-8")
    base = ["v100quant.py", "run", "--src", str(tmp / "src.gguf"), "--work", str(tmp / "w"), "--no-lock", "--abliterate",
            "--harmful", str(pf), "--harmless", str(pf), "--stage", "ablate"]
    sys.argv = base
    vq.main()
    check("defaults", seen == {"points": 4, "trials": 6, "seed": {"w_steer": 6e-4, "c": 0.49, "k": 15},
                               "range": [0.475, 0.925], "max_rel": 2.0, "fin": 2, "yard": 20, "tie": 0.03}, seen)
    sys.argv = base + ["--ara-seed", "none", "--ara-range", "0.5,0.9"]
    vq.main()
    check("--ara-seed none, --ara-range", seen["seed"] is None and seen["range"] == [0.5, 0.9], seen)
finally:
    for s, f in keep.items():
        setattr(vq, f"stage_{s}", f)

print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
