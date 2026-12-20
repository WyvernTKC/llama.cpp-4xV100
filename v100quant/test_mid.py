"""offline checks of the --mid tier outside grow_pick (test_grow.py has those): the arm pick, sizes, speed interpolation,
the build assignment, the three-store splice, the same-size controls and the report. No GPU, no model files."""
import contextlib
import shutil
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100quant as vq  # noqa: E402

ok = True


def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name + (f": {info}" if info else ""))
    ok &= bool(cond)


UNITS = {}
for l in range(4):
    UNITS[f"{l}:down"] = {"layer": l, "kind": "down", "tensors": [f"blk.{l}.ffn_down_exps.weight"], "n": 1_000_000}
    UNITS[f"{l}:gateup"] = {"layer": l, "kind": "gateup", "n": 2_000_000,
                            "tensors": [f"blk.{l}.ffn_gate_exps.weight", f"blk.{l}.ffn_up_exps.weight"]}


def kld(m, tv, same=90.0):
    return {"mean": m, "tv": tv, "p999": 10 * m, "same_top": same}


def arm(m, tv, tg, pp, size):
    return {"kld": kld(m, tv), "bench": {"tg": tg, "pp": pp}, "size": size, "file": "x"}


tmp = Path(tempfile.mkdtemp())
try:
    st = vq.State(tmp)
    st.set("inspect", {"tier_a": ["token_embd.weight"], "tier_f": [], "keep": [], "units": UNITS, "n_a": 100_000, "n_f": 0,
                       "issues": []})
    res = {"hi": arm(0.03, 0.048, 100.0, 1000.0, 9e6), "q4_1": arm(0.066, 0.072, 110.0, 1100.0, 5e6),
           "q5_0": arm(0.048, 0.060, 108.5, 1050.0, 5.5e6)}

    # 1. the pick: within --mid-tol of the low arm's tg and better scored; not when slower, worse or switched off
    A = types.SimpleNamespace(mid="q5_0", mid_tol=2.0, mode="progressive", iq4nl=False)
    check("pick: q5_0 1.4% slower, better -> q5_0", vq.pick_mid(A, res, "q4_1") == "q5_0")
    slow = dict(res, q5_0=dict(res["q5_0"], bench={"tg": 107.0, "pp": 1050.0}))
    check("pick: 2.7% slower -> none", vq.pick_mid(A, slow, "q4_1") is None)
    worse = dict(res, q5_0=dict(res["q5_0"], kld=kld(0.07, 0.075)))
    check("pick: worse than the low arm -> none", vq.pick_mid(A, worse, "q4_1") is None)
    check("pick: --mid none -> none", vq.pick_mid(types.SimpleNamespace(mid="none", mid_tol=2.0), res, "q4_1") is None)
    check("arm tags: progressive + q5_0, additive without, --mid none without",
          vq.arm_tags(A) == ["hi", "q4_1", "q5_0"] and vq.arm_tags(types.SimpleNamespace(**{**vars(A), "mode": "additive"}))
          == ["hi", "q4_1"] and vq.arm_tags(types.SimpleNamespace(**{**vars(A), "mid": "none"})) == ["hi", "q4_1"])
    L = lambda **kw: vq.arm_tags(types.SimpleNamespace(**{**vars(A), **kw}))
    check("arm tags: --low q5_1 drops the narrower q5_0 mid and IQ4_NL",
          L(low="q5_1") == ["hi", "q5_1"] and L(low="q5_1", iq4nl=True) == ["hi", "q5_1"], L(low="q5_1", iq4nl=True))
    check("arm tags: --low q5_0 --mid q5_1 keeps the wider mid; q4_1 low keeps IQ4_NL",
          L(low="q5_0", mid="q5_1") == ["hi", "q5_0", "q5_1"] and L(iq4nl=True) == ["hi", "q4_1", "iq4_nl", "q5_0"])
    st.set("arms", {"arms": res, "low": "q4_1", "mid": "q5_0"})

    # 2. bytes, speed, assignment of a three-tier mix
    low_units = {"2:down", "2:gateup", "3:down", "3:gateup"}
    mid_units = {"1:down", "1:gateup"}
    n = lambda us: sum(UNITS[u]["n"] for u in us)
    want = (100_000 * 8.5 + n(low_units) * 5.0 + n(mid_units) * 5.5 + n({"0:down", "0:gateup"}) * 8.5) / 8
    got = vq.size_of(st, low_units, "q4_1", mid_units, "q5_0")
    check("size_of three tiers", abs(got - want) < 1e-6, (got, want))
    check("size_of binary unchanged", vq.size_of(st, low_units, "q4_1") == (100_000 * 8.5 + n(low_units) * 5.0 + n(set(UNITS) - low_units) * 8.5) / 8)
    p = vq.perf(st, low_units, mid_units)
    tot = n(UNITS)
    want_tg = 100.0 + n(low_units) / tot * 10.0 + n(mid_units) / tot * 8.5
    check("perf: tg interpolated over the three arms", abs(p["tg"] - want_tg) < 1e-9, (p["tg"], want_tg))
    check("perf: binary mix ignores the mid arm", abs(vq.perf(st, low_units)["tg"] - (100.0 + n(low_units) / tot * 10.0)) < 1e-9)
    a = vq.full_assign(st, low_units, "q4_1", mid_units, "q5_0")
    check("full_assign types", a["blk.1.ffn_up_exps.weight"] == "q5_0" and a["blk.3.ffn_down_exps.weight"] == "q4_1"
          and a["blk.0.ffn_gate_exps.weight"] == "q8_0" and a["token_embd.weight"] == "q8_0", a)
    stores = {t: {"main": f"{t}/m-00001.gguf", "split": {u: f"{t}/{u}.gguf" for u in UNITS}} for t in ("q4_1", "q8_0", "q5_0")}
    main, shards = vq.mix_types(stores["q4_1"], {"q8_0": stores["q8_0"], "q5_0": stores["q5_0"]},
                                {"0:down": "q8_0", "1:down": "q5_0", "1:gateup": "q5_0"})
    check("mix_types: low main, each unit from its type's store", main == "q4_1/m-00001.gguf"
          and shards == ["q8_0/0:down.gguf", "q5_0/1:down.gguf", "q5_0/1:gateup.gguf"], shards)

    # 3. controls spend the allocation's bytes over all-low on random units at Q8_0
    st.set("alloc", {"mode": "progressive", "low_units": sorted(low_units), "mid_units": sorted(mid_units), "mid": "q5_0",
                     "predicted": {**kld(0.04, 0.05), "tg": 101.0, "pp": 1000.0, "size": got}, "order": sorted(UNITS),
                     "frontier": [{"promoted": "all-low", "n": 0, **kld(0.066, 0.072), "tg": 110.0, "size": 5e6},
                                  {"promoted": "down-L1-1@q5_0", "n": 0, "n_mid": 1, **kld(0.05, 0.06), "tg": 109.0, "size": 5.1e6}],
                     "history": [], "probes": 3})
    picked = []
    saved = vq.stores, vq.measure_many, vq.GpuLock
    try:
        vq.stores = lambda args, st, tags: [stores[t if t != "hi" else "q8_0"] for t in tags]

        def fake_measure(args, st, env, items, done=None):
            for i, (m, tag) in enumerate(items):
                picked.append({Path(x).stem for x in m[1]})
                done(i, kld(0.045, 0.055))
        vq.measure_many = fake_measure
        vq.GpuLock = lambda *a, **k: contextlib.nullcontext()
        vq.stage_control(types.SimpleNamespace(control_n=3, no_lock=True, indep_text=None, mode="progressive"), st, {}, [], None)
    finally:
        vq.stores, vq.measure_many, vq.GpuLock = saved
    extra = got - vq.size_of(st, set(UNITS), "q4_1")
    per = (8.5 - 5.0) / 8
    spent = [n(s) * per for s in picked]
    check("control: random sets within the allocation's extra bytes", len(picked) == 3 and all(x <= extra + 1e-6 for x in spent),
          ([round(x) for x in spent], round(extra)))

    # 4. report: mid type line, unit lists, frontier column, control row
    out = tmp / "r"
    out.mkdir()
    st.set("build", {"file": "final.gguf", "size": got, "kld": kld(0.041, 0.051), "tg": 101.0, "pp": 1000.0, "tg_hi": 100.0,
                     "pp_hi": 1000.0})
    RA = types.SimpleNamespace(work=str(out), src="src.gguf", iq4nl_tol=2.0, mid_tol=2.0, guard_gap=0.05, max_slowdown=10.0,
                               ablate_tokens=150)
    vq.report(RA, st)
    txt = (out / "report.md").read_text(encoding="utf-8")
    check("report: mid type, both unit lists, frontier + mid column, control row",
          "Mid type: **q5_0**" in txt and "## Units at q5_0" in txt and "1:down" in txt.split("## Units at q5_0")[1].split("##")[0]
          and "units high + at q5_0" in txt and "| 0 + 1 |" in txt and "+ 2 at q5_0" in txt, txt[:1500])
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
