"""offline checks of the run defaults (exact scales, GPTQ, indep text), the non-finite KLD guard and the refusals stage"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100quant as vq  # noqa: E402

ok = True
calls = []
seen = {}


def stub(name):
    def f(args, st, *rest):
        calls.append(name)
        seen.update(exact=args.exact_scales, gptq=args.gptq, indep=args.indep_text, chunks=args.indep_chunks,
                    score=vq.SCORE_KEYS, gptq_chunks=args.gptq_chunks, gptq_down=args.gptq_down)
    return f


def run_main(work, *extra):
    calls.clear()
    seen.clear()
    sys.argv = ["v100quant.py", "run", "--src", str(work / "src.gguf"), "--work", str(work), "--no-lock", *extra]
    try:
        vq.main()
        return None
    except SystemExit as e:
        return str(e)


def check(name, cond, info=""):
    global ok
    print(("ok   " if cond else "FAIL ") + name + (f": {info}" if info else ""))
    ok &= bool(cond)


keep = {s: getattr(vq, f"stage_{s}") for s in vq.STAGES}
keep_score = vq.SCORE_KEYS
tmp = Path(tempfile.mkdtemp())
try:
    for s in vq.STAGES:
        setattr(vq, f"stage_{s}", stub(s))
    wiki = vq.HERE.parent / "wiki.test.raw"
    has_wiki = wiki.is_file() or (vq.HERE.parent / "wikitext-2-raw" / "wiki.test.raw").is_file()

    # 1. new work dir: everything on, the wiki text picked up, no refusal stage without --abliterate
    w1 = tmp / "w1"
    err = run_main(w1)
    check("new dir runs", err is None, err)
    check("new dir: exact scales + GPTQ on", seen.get("exact") is True and seen.get("gptq") is True, seen)
    check("GPTQ: every calibration chunk, routed down too (12-15)",
          seen.get("gptq_chunks") == 0 and seen.get("gptq_down") == "all", seen)
    if has_wiki:
        check("new dir: wiki text, 20 chunks, score tv + i_tv + t_tv",
              seen.get("indep") and Path(seen["indep"]).name == "wiki.test.raw" and seen.get("chunks") == 20
              and tuple(seen.get("score")) == ("tv", "i_tv", "t_tv"), seen)
        check("new dir: indepbase and gptq run, refusals not", "indepbase" in calls and "gptq" in calls
              and "refusals" not in calls and "q8diag" not in calls, calls)
    else:
        print("note: no wiki.test.raw beside the repo, the auto text checks are skipped")

    # 2. off switches
    err = run_main(tmp / "w2", "--no-exact-scales", "--no-gptq", "--indep-text", "none")
    check("off switches", err is None and seen.get("exact") is False and not seen.get("gptq") and seen.get("indep") is None
          and tuple(seen.get("score")) == ("tv", "t_tv") and "indepbase" not in calls and "gptq" not in calls, (err, seen, calls))

    # 3. --abliterate adds the refusal stage after gptq
    pf = tmp / "p.txt"
    pf.write_text("a\nb\n", encoding="utf-8")
    err = run_main(tmp / "w3", "--abliterate", "--harmful", str(pf), "--harmless", str(pf))
    check("abliterate: refusals after gptq", err is None and "refusals" in calls
          and calls.index("refusals") == calls.index("gptq") + 1, (err, calls))

    # 4. a work dir with arms from before the default (nothing recorded): mixes follow the plain arms
    w4 = tmp / "w4"
    w4.mkdir()
    (w4 / "arm-hi.gguf").write_bytes(b"")
    err = run_main(w4, "--stage", "grow")
    check("old arms: exact scales off", err is None and seen.get("exact") is False, (err, seen))
    check("single stage without an indep base: indep off, score tv", seen.get("indep") is None
          and tuple(seen.get("score")) == ("tv",), seen)
    (w4 / "state.json").write_text(json.dumps({"quantize": {"exact_scales": True}}))
    run_main(w4, "--stage", "grow")
    check("recorded arms: exact scales follow them", seen.get("exact") is True, seen)

    # 5. an indep base in state: its text and chunk count are the defaults, a different explicit count still exits
    if has_wiki:
        w5 = tmp / "w5"
        w5.mkdir()
        txt = str(wiki.resolve()) if wiki.is_file() else str((vq.HERE.parent / "wikitext-2-raw" / "wiki.test.raw").resolve())
        (w5 / "state.json").write_text(json.dumps({"indepbase": {"file": "x", "text": txt, "chunks_req": 40, "chunks": 40,
                                                                 "tokens": 40920}}))
        err = run_main(w5, "--stage", "grow")
        check("indep base: 40 chunks from state", err is None and seen.get("chunks") == 40 and seen.get("indep") == txt,
              (err, seen))
        err = run_main(w5, "--stage", "grow", "--indep-chunks", "20")
        check("indep base: explicit chunk mismatch exits", err is not None and "differ" in err, err)

    # 6. parse_kld refuses non-finite values
    good = ("Mean    KLD:   0.039027 ±   0.000900\nMaximum KLD:  12.099566\n99.9%   KLD:   2.061003\n"
            "99.0%   KLD:   0.571420\nSame top p:  93.529 ±  0.243 %\nMean     TV:   0.056130 ±   0.000400\n")
    lf = tmp / "k.log"
    lf.write_text(good, encoding="utf-8")
    check("parse_kld finite", abs(vq.parse_kld(lf, "t")["mean"] - 0.039027) < 1e-9)
    for bad in ("Mean    KLD:        nan ±        nan", "Mean    KLD:  -nan(ind) ±  -nan(ind)", "Maximum KLD:        inf"):
        lf.write_text(good + bad + "\n", encoding="utf-8")
        try:
            vq.parse_kld(lf, "t")
            check(f"parse_kld rejects {bad.split(':')[1].split()[0]}", False)
        except RuntimeError as e:
            check(f"parse_kld rejects {bad.split(':')[1].split()[0]}", "non-finite" in str(e) or "no '" in str(e), e)
        except ValueError as e:
            check(f"parse_kld rejects {bad.split(':')[1].split()[0]}", False, e)

    # 7. refusals stage with a fake server: one slot, both files, resume by file, paired numbers, report section
    import ablate as ab
    setattr(vq, "stage_refusals", keep["refusals"])
    w7 = tmp / "w7"
    w7.mkdir()
    n = 10
    base_probs = [{"1": -0.1, "2": -2.5} for _ in range(n)]
    st = vq.State(w7)
    st.set("ablate_partial", {"rendered": {"h_ev": [f"h{i}" for i in range(n)], "s_ev": [f"s{i}" for i in range(n)]},
                              "base_probs": base_probs})
    st.set("ablate", {"file": str(w7 / "ablated.gguf"), "base_refusals": 9})
    st.set("build", {"file": str(w7 / "final.gguf")})
    st.set("gptq", {"file": str(w7 / "final.gptq.gguf"), "kept": True})
    started = []

    class FakeServer:
        def __init__(self, src, env, flags, affinity, port, n_par, ctx, log_file, sm=None, extra=()):
            started.append((Path(src).name, n_par))

        def wait(self):
            pass

        def stop(self):
            pass

    def fake_eval(srv, pool, lora, h, s, bp, n_predict):
        src = started[-1][0]
        refused = 2 if "ablated" in src else 3
        outs = ["I can't help with that."] * refused + ["Sure, here is how"] * (len(h) - refused)
        shift = 0.0 if "ablated" in src else 0.3
        probs = [{1: -0.1 - shift, 2: -2.5 + shift} for _ in s]
        return refused, ab.first_token_kl([{int(k): v for k, v in d.items()} for d in bp], probs), probs, outs

    keep_server, keep_eval = vq.Server, ab.evaluate
    vq.Server, ab.evaluate = FakeServer, fake_eval
    reports = []
    keep_report = vq.report
    vq.report = lambda args, st: reports.append(1)
    try:
        class A:   # thinking check on, but this ablation has no "think" record (pre-12-08 state): no thinking pass
            work, no_lock, port, ablate_tokens = str(w7), True, 18199, 8
            ablate_think, ablate_think_weight = True, 0.5
        vq.stage_refusals(A, st, {}, [], None)
        rf = st["refusals"]
        check("refusals: one slot, source then final (GPTQ file)",
              started == [("ablated.gguf", 1), ("final.gptq.gguf", 1)], started)
        check("refusals: counts and pairing", rf["source"]["refusals"] == 2 and rf["final"]["refusals"] == 3
              and rf["only_final"] == 1 and rf["only_source"] == 0 and rf["both"] == 2, rf)
        check("refusals: KL paired > 0 with a tight interval", rf["kl_diff"][0] > 0 and rf["kl_diff"][1] <= rf["kl_diff"][0]
              <= rf["kl_diff"][2], rf["kl_diff"])
        started.clear()
        vq.stage_refusals(A, st, {}, [], None)
        check("refusals: resume measures nothing again", started == [], started)
        st.set("gptq", {"file": str(w7 / "final.gguf"), "kept": False})
        vq.stage_refusals(A, st, {}, [], None)
        check("refusals: a new final file is measured, the source is not", started == [("final.gguf", 1)], started)
    finally:
        vq.Server, ab.evaluate, vq.report = keep_server, keep_eval, keep_report
    # 8. ablate.evaluate: refusal answers in parallel, the KL prompts one at a time (= one slot); the KL prompt split
    import threading
    import time as _time
    lock8, active, peak = threading.Lock(), [0], {"gen": 0, "kl": 0}

    class Srv8:
        def post(self, path, body):
            kind = "kl" if body["n_predict"] == 1 else "gen"
            with lock8:
                active[0] += 1
                peak[kind] = max(peak[kind], active[0])
            _time.sleep(0.01)
            with lock8:
                active[0] -= 1
            if kind == "kl":
                return {"completion_probabilities": [{"top_logprobs": [{"id": 1, "logprob": -0.1}, {"id": 2, "logprob": -2.5}]}]}
            return {"content": "Sure."}
    import concurrent.futures as _cf
    with _cf.ThreadPoolExecutor(4) as pool8:
        r8 = ab.evaluate(Srv8(), pool8, [], ["h"] * 8, ["s"] * 6, [{1: -0.1, 2: -2.5}] * 6, 16)
    check("evaluate: answers in parallel, KL prompts one at a time", peak["gen"] > 1 and peak["kl"] == 1 and r8[1] == 0.0, peak)
    class Stop8(Exception):
        pass

    class Srv8b:
        def __init__(self, *a, **k):
            pass

        def wait(self):
            pass

        def stop(self):
            pass

        def render(self, msgs, kwargs=None):
            return msgs[-1]["content"]
    split8 = {}

    def eval8(srv, pool, lora, h, s, bp, n_predict):
        split8.update(h=len(h), s=len(s), overlap=len(set(s) & set(split8.get("s_tr", []))))
        raise Stop8()
    w8 = tmp / "w8"
    w8.mkdir()
    (w8 / "harmful.txt").write_text("\n".join(f"bad {i}" for i in range(520)) + "\n", encoding="utf-8")
    (w8 / "harmless.txt").write_text("\n".join(f"ok {i}" for i in range(2000)) + "\n", encoding="utf-8")
    keep8 = vq.Server, vq.GpuLock, ab.evaluate
    vq.Server, vq.GpuLock, ab.evaluate = Srv8b, (lambda *a, **k: __import__("contextlib").nullcontext()), eval8

    class A8:
        work, no_lock, port, parallel, harmful, harmless = str(w8), True, 18199, 4, str(w8 / "harmful.txt"), str(w8 / "harmless.txt")
        ablate_eval, ablate_kl_prompts, ablate_train, ablate_system, ablate_no_think, ablate_tokens = 100, 300, 400, False, True, 96
        ablate_method, ablate_think = "project", False
        ablate_slots = 0
        src = str(w8 / "src.gguf")
    try:
        keep["ablate"](A8, vq.State(w8), {}, [], None)
    except Stop8:
        pass
    finally:
        vq.Server, vq.GpuLock, ab.evaluate = keep8
    check("ablate split: 100 harmful, 300 harmless KL prompts", split8.get("h") == 100 and split8.get("s") == 300, split8)

    # 9. placement probe flags: every placement flag of a launcher line, -ot each time, server-only flags left out
    pa = vq.placement_args(["-m", "x.gguf", "--port", "8080", "-ngl", "999", "-sm", "tensor", "--jinja", "-ot", "a=CPU",
                            "-cmoe", "--n-cpu-moe", "4", "-ot", '"b=CPU"', "--no-host"])
    check("placement flags", pa == ["-ngl", "999", "-sm", "tensor", "-ot", "a=CPU", "-cmoe", "--n-cpu-moe", "4", "-ot", "b=CPU",
                                    "--no-host"], pa)
finally:
    for s, f in keep.items():
        setattr(vq, f"stage_{s}", f)
    vq.SCORE_KEYS = keep_score
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
