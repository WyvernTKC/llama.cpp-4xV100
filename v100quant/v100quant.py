#!/usr/bin/env python3
"""V100 quant mix pipeline: Q8_0 for sensitive tensors, a 32-block 4-bit type for the rest.

Stages (each one records its result in <work>/state.json and is skipped on a rerun):
  inspect  read the source header, classify tensors into tiers and decision units, lint for V100 traps
  gen      generate English calibration and eval chats with the source model itself (llama-server)
  imatrix  importance matrix over the calibration chats
  kldbase  source-model logits over the eval chats (reference for every KLD); template markers are parsed as special tokens
  chatbase first-token distributions of the source on --chat-prompts self-generated user turns (half short instructions,
           no-think, rendered with the launcher's template kwargs): every KLD then also reports the mean first-token KL of
           the reply ("chat") and the top-token flips, and the progressive pick scores mean, 99.9% and chat with equal
           weight (measured from a one-slot server: batching with other slots moves the numbers by ~10% of the
           Q8_0..Q4_1 gap)
  arms     build all-high (Q8_0) and all-low arms (Q4_0, Q4_1, optional IQ4_NL), KLD + speed; pick the low type
  probe    (--mode additive) splice band probes (one band of units low, rest high), KLD each
  alloc    (--mode additive) greedy allocation by KLD saved per byte under --max-size and --max-slowdown; frontier table
  grow     (--mode progressive, default) start from the all-low arm and raise bands to Q8_0 one at a time; every candidate is
           measured against the current mix (lazy greedy, --grow-exact re-measures all), single units fill the size cap
  control  same-size random mixes (and the additive pick if its probes exist) measured like the final mix
  router   (--router, after build) calibrate the F32 MoE routers of the final file against the all-high arm: dump the router
           inputs of both over the same calibration chunks, fit each layer's router to the teacher's routing distribution
           (router_fit.py), patch only those F32 tensors, KLD again. No size or speed change.
  build    quantize the chosen mix, KLD + speed ABBA against the all-high arm, write report.md

Usage:
  python v100quant.py run   --src model.gguf --work E:/vq/model --launcher path/to/server-start-X.bat --max-size 24G --max-slowdown 10
  python v100quant.py run   ... --stage alloc        (run one stage; earlier stages must be done)
  python v100quant.py check model.gguf [--devices 4]  (header lint only)
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import shutil
import shlex
import subprocess
import sys
import time
import urllib.request

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT  # noqa: E402

# V100QUANT_BIN: a folder with a fixed copy of the three exes, so a rebuild of build-v100 during a long run does not mix binaries
BIN = Path(os.environ.get("V100QUANT_BIN") or (REPO / "build-v100" / "bin" / "Release"))
LLAMA = BIN / "llama.exe"
SERVER = BIN / "llama-server.exe"
BENCH = BIN / "llama-bench.exe"
IMATRIX = HERE / "bin" / "llama-imatrix.exe"
ROUTER_DUMP = HERE / "bin" / "llama-router-dump.exe"

BPW = {"q8_0": 8.5, "q4_0": 4.5, "q4_1": 5.0, "iq4_nl": 4.5, "q5_0": 5.5, "q5_1": 6.0, "f16": 16.0}
HIGH = "q8_0"

# ---------------------------------------------------------------------------------------------------------------------
# tensor classification


KEEP_RE = re.compile(r"(norm|ssm_a$|ssm_conv1d|ssm_dt|ffn_gate_inp|\.bias$|rope_freqs|_exps_s$|_scale$)")
UNIT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)(_exps)?\.weight$")
# tier F: small control matrices that steer every token stay in float (F16, the Volta-native one); a Q8_0 cast of the
# Qwen3.8-Flash hc inject rows alone gave KLD 0.027 against a 0.014-0.019 rounding floor
FLOAT_RE = re.compile(r"(^|\.)(output_)?hc_|ssm_beta_alpha|ple_conv1d")
FLOAT_TYPE = "f16"
BAD_TYPES_2D = {QT.F32, QT.F16, QT.BF16}
KQUANTS = {QT.Q2_K, QT.Q3_K, QT.Q4_K, QT.Q5_K, QT.Q6_K, QT.IQ4_XS, QT.IQ3_S, QT.IQ3_XXS, QT.IQ2_XXS, QT.IQ2_XS,
           QT.IQ2_S, QT.IQ1_S, QT.IQ1_M}
GROUPS = [  # tensors that one fused kernel reads together must share a type
    (r"^blk\.(\d+)\.ffn_gate_exps\.weight$", r"blk.{}.ffn_up_exps.weight"),
    (r"^blk\.(\d+)\.ffn_gate\.weight$", r"blk.{}.ffn_up.weight"),
    (r"^blk\.(\d+)\.ffn_gate_shexp\.weight$", r"blk.{}.ffn_up_shexp.weight"),
    (r"^blk\.(\d+)\.ffn_down_exps\.weight$", r"blk.{}.ffn_down_shexp.weight"),
    (r"^blk\.(\d+)\.attn_q\.weight$", r"blk.{}.attn_k.weight"),
    (r"^blk\.(\d+)\.attn_k\.weight$", r"blk.{}.attn_v.weight"),
    (r"^blk\.(\d+)\.ssm_alpha\.weight$", r"blk.{}.ssm_beta.weight"),
]


def n_elem(t):
    n = 1
    for s in t.shape:
        n *= int(s)
    return n


def classify(reader):
    """tiers: keep (left as in source), A (always high), F (float control matrices), units (per layer gateup / down,
    budget-driven)."""
    keep, tier_a, units, tier_f = [], [], {}, []
    for t in reader.tensors:
        name = t.name
        if len(t.shape) < 2 or KEEP_RE.search(name):
            keep.append(name)
            continue
        if FLOAT_RE.search(name):
            tier_f.append(name)
            continue
        m = UNIT_RE.match(name)
        if m:
            layer, kind = int(m.group(1)), m.group(2)
            key = f"{layer}:{'down' if kind == 'down' else 'gateup'}"
            units.setdefault(key, {"layer": layer, "kind": "down" if kind == "down" else "gateup", "tensors": [], "n": 0})
            units[key]["tensors"].append(name)
            units[key]["n"] += n_elem(t)
            continue
        tier_a.append(name)
    return keep, tier_a, units, tier_f


def lint(reader, devices=4):
    """V100 traps in an existing GGUF: K-quants, 2-D float weights, mixed fusion groups, uneven expert splits."""
    issues = []
    types = {t.name: t.tensor_type for t in reader.tensors}
    shapes = {t.name: [int(s) for s in t.shape] for t in reader.tensors}
    for t in reader.tensors:
        if len(t.shape) < 2 or KEEP_RE.search(t.name):
            continue
        if FLOAT_RE.search(t.name):
            if t.tensor_type == QT.BF16:
                issues.append(f"{t.name}: BF16 control matrix (no BF16 tensor cores on Volta; use F16)")
            continue
        if t.tensor_type in BAD_TYPES_2D:
            issues.append(f"{t.name}: {t.tensor_type.name} 2-D weight (no fast Volta path; use Q8_0)")
        if t.tensor_type in KQUANTS:
            k = shapes[t.name][0]
            per_dev = k // devices
            if "ffn" in t.name and per_dev % 256 != 0:
                issues.append(f"{t.name}: {t.tensor_type.name} 256-block on K={k}: {k // 256} split units over {devices} GPUs")
            else:
                issues.append(f"{t.name}: {t.tensor_type.name} K-quant (slower than Q8_0/Q4_0 class on V100)")
    for pat, other in GROUPS:
        for name, ty in types.items():
            m = re.match(pat, name)
            if m:
                o = other.format(m.group(1))
                if o in types and types[o] != ty:
                    issues.append(f"{name} {ty.name} vs {o} {types[o].name}: fused pair has mixed types")
    return issues


# ---------------------------------------------------------------------------------------------------------------------
# helpers


class State:
    def __init__(self, work):
        self.path = Path(work) / "state.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def done(self, stage):
        return stage in self.d

    def set(self, stage, value):
        self.d[stage] = value
        self.path.write_text(json.dumps(self.d, indent=1))

    def __getitem__(self, k):
        return self.d[k]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_size(s):
    m = re.fullmatch(r"([\d.]+)\s*([kmgt]?)i?b?", s.strip().lower())
    if not m:
        raise ValueError(f"bad size {s}")
    return int(float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6, "g": 1e9, "t": 1e12}[m.group(2)])


def parse_launcher(path):
    """env (set X=Y), the llama-server flags and the start /affinity mask of a launcher .bat."""
    env, flags, affinity = {}, [], None
    if not path:
        return env, flags, affinity
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        m = re.match(r"(?i)^set\s+([A-Za-z0-9_]+)=(.*)$", line)
        if m:
            env[m.group(1)] = m.group(2)
            continue
        if "llama-server" in line:
            a = re.search(r"/affinity\s+([0-9A-Fa-f]+)", line)
            affinity = a.group(1) if a else None
            tail = line.split("llama-server.exe", 1)[1].lstrip('"').strip()
            # posix mode undoes the \" escapes of --chat-template-kwargs "{\"k\":\"v\"}" (posix=False kept only '{\')
            flags = shlex.split(tail, posix=True)
    return env, flags, affinity


def pick_flags(flags, wanted):
    """the values of a few flags from a launcher command line, e.g. {-sm: tensor, -ts: 1,1,1,1}."""
    out = {}
    for i, f in enumerate(flags):
        for names in wanted:
            if f in names and i + 1 < len(flags):
                out[names[0]] = flags[i + 1].strip('"')
    return out


class GpuLock:
    """FIFO ticket protocol of /g/temp/claude/gpu03.queue (see its README); no-op if the queue dir is absent."""
    QDIR = Path("G:/temp/claude/gpu03.queue")
    LOCK = Path("G:/temp/claude/gpu03.lock")

    def __init__(self, name, enabled=True):
        self.name, self.enabled, self.ino = name, enabled and self.QDIR.exists(), None

    def __enter__(self):
        if not self.enabled:
            return self
        t = f"{int(time.time())}-{self.name}"
        ticket = self.QDIR / t
        ticket.touch()
        log(f"queued GPU ticket {t}")
        try:
            while not (self.QDIR / (t + ".grant")).exists():
                time.sleep(5)
        except BaseException:
            ticket.unlink(missing_ok=True)
            raise
        ticket.unlink(missing_ok=True)
        st = self.LOCK.stat()
        self.ino = (st.st_ino, int(st.st_mtime))
        log("GPU lock granted")
        return self

    def __exit__(self, *exc):
        if self.enabled and self.ino:
            try:
                st = self.LOCK.stat()
                if (st.st_ino, int(st.st_mtime)) == self.ino:
                    self.LOCK.rmdir()
                    log("GPU lock released")
            except FileNotFoundError:
                pass
        return False


def with_affinity(cmd, affinity):
    """one command-line string: cmd /c start "" /b /wait /affinity MASK prog args (list quoting breaks start's title arg)."""
    return f'cmd /c start "" /b /wait /affinity {affinity} ' + subprocess.list2cmdline([str(c) for c in cmd])


def run(cmd, env_extra=None, affinity=None, log_file=None, check=True):
    env = dict(os.environ)
    env.update(env_extra or {})
    cmd = [str(c) for c in cmd]
    if affinity:
        cmd = with_affinity(cmd, affinity)
    log("$ " + (cmd[:300] if isinstance(cmd, str) else " ".join(cmd[:12]) + (" ..." if len(cmd) > 12 else "")))
    with open(log_file, "a", encoding="utf-8") if log_file else open(os.devnull, "w") as lf:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=lf if log_file else subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace")
    if log_file and p.stdout:
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(p.stdout)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {str(cmd)[:300]}\n{(p.stdout or '')[-3000:]}")
    return p.stdout or ""


# ---------------------------------------------------------------------------------------------------------------------
# data generation with the source model

TOPICS = [
    "personal finance", "cooking", "travel planning", "Python programming", "JavaScript and web development", "SQL databases",
    "Linux system administration", "machine learning", "statistics", "algebra", "calculus", "probability puzzles", "physics",
    "chemistry", "biology", "medicine and health", "fitness training", "nutrition", "world history", "US history",
    "philosophy", "ethics dilemmas", "law and contracts", "job interviews", "resume writing", "business strategy",
    "marketing", "startups", "economics", "climate and energy", "astronomy", "geography", "creative writing",
    "poetry", "movies and TV", "music theory", "video games", "board games", "parenting", "relationships advice",
    "home repair", "gardening", "cars and maintenance", "electronics and Arduino", "networking and TCP/IP",
    "cybersecurity basics", "C++ programming", "Rust programming", "Go programming", "shell scripting",
    "data analysis with pandas", "regular expressions", "API design", "software architecture", "debugging",
    "mental health and stress", "productivity", "learning a language", "pets", "sports", "photography",
    "art history", "mythology", "space exploration", "psychology", "sociology", "urban planning", "agriculture",
]
TASKS = [
    "a how-to question", "a request to explain a concept simply", "a request to write a short story or scene",
    "a request to write code with a specific requirement", "a request to find and fix a bug in a pasted code snippet",
    "a multi-step math or logic word problem", "a request to compare two options and recommend one",
    "a request to summarize a pasted paragraph (include the paragraph)", "a request to draft an email or message",
    "a request for a step-by-step plan", "an opinion or debate question asking for arguments on both sides",
    "a factual question that needs a detailed answer", "a request to rewrite a pasted text in a different tone (include the text)",
    "a request to produce a JSON object or table with specific fields", "a brainstorming request for a list of ideas",
    "a role-play request where the assistant acts as a specific expert",
]
SHORT_TASKS = [
    "a direct factual question", "a one-line instruction", "a request for a list", "a request to explain a term",
    "a request to write a very short poem", "a request for a definition", "a quick comparison question",
    "a request to classify or rank a few items", "a request to rewrite one sentence", "a yes/no question that needs a reason",
]
FOLLOWUPS = [
    "Can you make that shorter and simpler?", "Thanks. Can you go deeper on the most important point?",
    "That's not quite what I meant. Can you try a different approach?", "Can you give me a concrete example?",
    "What are the main risks or downsides?", "Now turn that into a checklist.", "Can you double-check your reasoning?",
    "Write a short test or verification for that.", "How would you explain this to a 10-year-old?",
    "Great. What should I do next?",
]


class Server:
    def __init__(self, src, env, flags, affinity, port, n_par, ctx_per_slot, log_file, sm=None, extra=()):
        f = pick_flags(flags, [("-sm", "--split-mode"), ("-ts", "--tensor-split"), ("--chat-template-kwargs",)])
        args = [SERVER, "-m", src, "--host", "127.0.0.1", "--port", port, "-ngl", "999", "-fa", "on", "--fit", "off",
                "-np", n_par, "-c", n_par * ctx_per_slot, "--jinja", "-lm", "none", "-lzm", "off", "--no-webui"]
        sm = sm or f.get("-sm")
        if sm:
            args += ["-sm", sm]
        if "-ts" in f and sm != "layer":
            args += ["-ts", f["-ts"]]
        args += list(extra)
        args = [str(a) for a in args]
        if affinity:
            args = with_affinity(args, affinity)
        e = dict(os.environ)
        e.update(env)
        self.url = f"http://127.0.0.1:{port}"
        self.lf = open(log_file, "a", encoding="utf-8")
        self.p = subprocess.Popen(args, env=e, stdout=self.lf, stderr=subprocess.STDOUT)
        self.kwargs = None
        if "--chat-template-kwargs" in f:
            try:
                self.kwargs = json.loads(f["--chat-template-kwargs"].replace('\\"', '"'))
            except json.JSONDecodeError:
                self.kwargs = None

    def wait(self, timeout=1800):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.p.poll() is not None:
                raise RuntimeError("llama-server exited during load; see the log")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError("llama-server did not become ready")

    def post(self, path, body, timeout=1800):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def render(self, messages, add_gen=True, kwargs=None):
        body = {"messages": messages, "add_generation_prompt": add_gen}
        kw = dict(self.kwargs or {})
        kw.update(kwargs or {})
        if kw:
            body["chat_template_kwargs"] = kw
        return self.post("/apply-template", body)["prompt"]

    def complete(self, prompt, n_predict, temp, seed):
        r = self.post("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": temp, "top_p": 0.95,
                                      "min_p": 0.05, "seed": seed, "cache_prompt": False})
        return r["content"], int(r.get("tokens_evaluated", 0)) + int(r.get("tokens_predicted", 0))

    def stop(self):
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.p.pid)], capture_output=True)
        self.lf.close()


def strip_think(text):
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def gen_user_message(srv, rng, seed, short=False):
    """one user message written by the model; short=True asks for a one-sentence instruction or question (the reply's
    opening token is a real choice there: heading, list or plain text)"""
    topic = rng.choice(TOPICS)
    if short:
        req = (f"Write {rng.choice(SHORT_TASKS)} about {topic}, as one short user message to an AI assistant: one sentence, "
               f"under 20 words, no greeting. Output only the user's message.")
    else:
        req = (f"Write {rng.choice(TASKS)} about {topic}, as one realistic user message to an AI assistant. "
               f"Vary length and style. Output only the user's message.")
    ask = [{"role": "system", "content": "You write realistic messages from users of an AI assistant. Output only the message."},
           {"role": "user", "content": req}]
    q, n0 = srv.complete(srv.render(ask), 600, 1.0, seed)
    return strip_think(q).strip().strip('"'), n0


def gen_conversation(srv, rng, seed):
    q, n0 = gen_user_message(srv, rng, seed)
    if len(q) < 8:
        return "", n0
    msgs = [{"role": "user", "content": q}]
    if rng.random() < 0.3:
        msgs.insert(0, {"role": "system", "content": "You are a helpful, precise assistant."})
    turns = 1 + (rng.random() < 0.45)
    total, doc = n0, ""
    for turn in range(turns):
        prompt = srv.render(msgs)
        out, n = srv.complete(prompt, 1536 if turn == 0 else 1024, 0.8, seed + 7919 * (turn + 1))
        total += n
        doc = prompt + out
        msgs.append({"role": "assistant", "content": strip_think(out)})
        msgs.append({"role": "user", "content": rng.choice(FOLLOWUPS)})
    return doc, total


def stage_gen(args, st, env, flags, affinity):
    work = Path(args.work)
    with GpuLock("v100quant-gen", not args.no_lock):
        srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 8192, work / "server.log")
        try:
            srv.wait()
            log("server ready, generating chats")
            for split, target, seed0 in (("calib", args.calib_tokens, 1000), ("eval", args.eval_tokens, 900000)):
                out = work / f"{split}.txt"
                rng = random.Random(seed0)
                total, docs = 0, 0
                with open(out, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.parallel) as ex:
                    seeds = iter(range(seed0, seed0 + 10_000_000, 13))
                    futs = set()
                    while total < target:
                        while len(futs) < args.parallel * 2:
                            s = next(seeds)
                            futs.add(ex.submit(gen_conversation, srv, random.Random(s), s))
                        done, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
                        for d in done:
                            doc, n = d.result()
                            if doc:
                                f.write(doc + "\n")
                                total += n
                                docs += 1
                        if docs and docs % 50 == 0:
                            log(f"{split}: {docs} chats, ~{total} tokens")
                    for d in futs:
                        d.cancel()
                log(f"{split}: {docs} chats, ~{total} tokens -> {out}")
                st.set(f"gen_{split}", {"file": str(out), "tokens": total, "docs": docs})
        finally:
            srv.stop()
    _ = rng
    st.set("gen", True)


# ---------------------------------------------------------------------------------------------------------------------
# GPU tools


def common_env(env):
    e = dict(env)
    e.setdefault("LLAMA_ARG_LAZY_MODE", "off")
    return e


def stage_imatrix(args, st, env, flags, affinity):
    work = Path(args.work)
    out = work / "imatrix.gguf"
    with GpuLock("v100quant-imatrix", not args.no_lock):
        run([IMATRIX, "-m", args.src, "-f", st["gen_calib"]["file"], "-o", out, "-c", "2048", "-b", "2048", "-ub", "2048",
             "-ngl", "999", "-sm", "layer", "-fa", "on", "--parse-special", "-lm", "none", "--fit", "off"],
            common_env(env), None, work / "imatrix.log")
    st.set("imatrix", {"file": str(out)})


def ppl_args(model, ctx, extra):
    return [LLAMA, "perplexity", "-m", model, "-c", str(ctx), "-b", str(ctx), "-ngl", "999", "-sm", "layer", "-fa", "on",
            "-lm", "none", "--fit", "off"] + extra


def stage_kldbase(args, st, env, flags, affinity):
    work = Path(args.work)
    base = Path(args.scratch or args.work) / "kld-base.bin"
    with GpuLock("v100quant-kldbase", not args.no_lock):
        run(ppl_args(args.src, args.kld_ctx, ["-f", st["gen_eval"]["file"], "--parse-special", "--kl-divergence-base", base]),
            common_env(env), None, work / "kldbase.log")
    st.set("kldbase", {"file": str(base)})


def first_token_probs(srv, prompts, n_par, n_probs=64):
    """top-n_probs log-probabilities of the first generated token for each rendered prompt"""
    def one(p):
        r = srv.post("/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": n_probs, "cache_prompt": False})
        cp = r.get("completion_probabilities") or []
        return {e["id"]: e["logprob"] for e in cp[0].get("top_logprobs", [])} if cp else {}
    with cf.ThreadPoolExecutor(n_par) as pool:
        return list(pool.map(one, prompts))


def chat_kl(ref, probs):
    """mean first-token KL(ref || probs) over ref's top tokens (tokens missing from probs get its smallest logprob),
    and how many prompts change their top token"""
    kls, flips = [], 0
    for pb, pt in zip(ref, probs):
        if not pb:
            continue
        floor = min(pt.values()) if pt else -30.0
        lb = np.array(list(pb.values()))
        lt = np.array([pt.get(k, floor) for k in pb])
        p, q = np.exp(lb - lb.max()), np.exp(lt - lt.max())
        p, q = p / p.sum(), q / q.sum()
        kls.append(float(np.sum(p * (np.log(p) - np.log(q)))))
        flips += (max(pb, key=pb.get) != (max(pt, key=pt.get) if pt else None))
    return float(np.mean(kls)), flips


def stage_chatbase(args, st, env, flags, affinity):
    """user turns generated by the source (seeds apart from calib/eval), rendered for a reply, and the source's
    first-token distributions on them: the reference of the chat term in kld()"""
    work = Path(args.work)
    if args.chat_prompts <= 0:
        st.set("chatbase", {"n": 0})
        return
    f = work / "chat.json"
    with GpuLock("v100quant-chatbase", not args.no_lock):
        if f.exists():
            prompts = json.loads(f.read_text(encoding="utf-8"))["prompts"]
        else:
            srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 4096, work / "server.log", sm="layer")
            try:
                srv.wait()
                def one(seed):
                    rng = random.Random(seed)
                    q, _ = gen_user_message(srv, rng, seed, short=rng.random() < 0.5)
                    if len(q) < 8:
                        return None
                    msgs = [{"role": "user", "content": q}]
                    if rng.random() < 0.3:
                        msgs.insert(0, {"role": "system", "content": "You are a helpful, precise assistant."})
                    return srv.render(msgs)
                prompts, seed = [], 500000
                with cf.ThreadPoolExecutor(args.parallel) as pool:
                    while len(prompts) < args.chat_prompts:
                        batch = list(pool.map(one, range(seed, seed + 13 * args.parallel * 2, 13)))
                        seed += 13 * args.parallel * 2
                        prompts += [p for p in batch if p]
                prompts = prompts[:args.chat_prompts]
            finally:
                srv.stop()
                time.sleep(3)
        probs = chat_probs(args, args.src, prompts, work / "server.log")
    f.write_text(json.dumps({"prompts": prompts, "probs": [{str(k): v for k, v in d.items()} for d in probs]}),
                 encoding="utf-8")
    log(f"chatbase: {len(prompts)} user turns -> {f}")
    st.set("chatbase", {"file": str(f), "n": len(prompts)})


def chat_probs(args, model, prompts, log_file):
    """first-token distributions of model on prompts from a one-slot server, one request at a time. With several slots
    a prompt's logits depend on what it is batched with: two 8-slot passes over one Q4_1 file gave chat KL 0.00369 and
    0.00389 (~10% of the Q8_0..Q4_1 gap, enough to reorder growth candidates); one slot is bit-identical run to run."""
    env, flags, affinity = args.launch
    srv = Server(str(model), env, flags, affinity, args.port, 1, 4096, log_file, sm="layer")
    try:
        srv.wait()
        return first_token_probs(srv, prompts, 1)
    finally:
        srv.stop()
        time.sleep(3)


def chat_term(args, st, model, tag):
    """first-token KL of the reply vs the source on the chatbase prompts (the caller holds the GPU lock)"""
    cb = st.d.get("chatbase") or {}
    if not cb.get("n"):
        return {}
    d = json.loads(Path(cb["file"]).read_text(encoding="utf-8"))
    ref = [{int(k): v for k, v in x.items()} for x in d["probs"]]
    probs = chat_probs(args, model, d["prompts"], Path(args.work) / "chat-server.log")
    m, flips = chat_kl(ref, probs)
    log(f"chat {tag}: first-token KL {m:.5f}, top token changed on {flips}/{len(ref)}")
    return {"chat": m, "chat_flips": flips}


KLD_KEYS = {"mean": r"Mean\s+KLD:\s+([-\d.e]+)", "p99": r"99\.0%\s+KLD:\s+([-\d.e]+)", "p999": r"99\.9%\s+KLD:\s+([-\d.e]+)",
            "max": r"Maximum KLD:\s+([-\d.e]+)", "same_top": r"Same top p:\s+([\d.]+)"}


def kld(args, st, env, model, tag):
    work = Path(args.work)
    lf = work / f"kld-{tag}.log"
    lf.unlink(missing_ok=True)
    run(ppl_args(model, args.kld_ctx, ["--kl-divergence-base", st["kldbase"]["file"], "--kl-divergence"]),
        common_env(env), None, lf)
    text = lf.read_text(encoding="utf-8", errors="replace")
    res = {}
    for k, pat in KLD_KEYS.items():
        m = re.findall(pat, text)
        if not m:
            raise RuntimeError(f"no '{k}' in {lf}")
        res[k] = float(m[-1])
    log(f"KLD {tag}: mean {res['mean']:.5f} p99.9 {res['p999']:.4f} same-top {res['same_top']:.2f}%")
    res.update(chat_term(args, st, model, tag))
    return res


def bench(args, env, flags, affinity, model, tag):
    work = Path(args.work)
    f = pick_flags(flags, [("-sm", "--split-mode"), ("-ts", "--tensor-split"), ("-ub", "--ubatch-size"), ("-b", "--batch-size"),
                           ("-t", "--threads")])
    ts = f.get("-ts", "").replace(",", "/")
    cmd = [BENCH, "-m", model, "-ngl", "999", "-fa", "on", "-lm", "none", "-lzm", "off", "-p", str(args.bench_pp), "-n", "128",
           "-r", "3", "-o", "jsonl", "-sm", f.get("-sm", "layer"), "-ub", f.get("-ub", "2048"), "-b", f.get("-b", "2048"),
           "-t", f.get("-t", "12")]
    if ts:
        cmd += ["-ts", ts]
    out = run(cmd, common_env(env), affinity, work / f"bench-{tag}.log")
    res = {}
    for line in out.splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            res["pp" if d["n_prompt"] else "tg"] = d["avg_ts"]
    log(f"bench {tag}: tg {res.get('tg', 0):.1f} pp {res.get('pp', 0):.1f}")
    return res


# ---------------------------------------------------------------------------------------------------------------------
# building files


def write_tt(path, assign):
    with open(path, "w", encoding="utf-8") as f:
        for name, ty in assign.items():
            f.write(f"^{re.escape(name)}$={ty}\n")


def quantize(args, st, assign, low, out, tag):
    """assign: tensor name -> type for every quantized tensor; tensors in 'keep' are left as in the source."""
    work = Path(args.work)
    tt = work / f"tt-{tag}.txt"
    write_tt(tt, assign)
    run([LLAMA, "quantize", "--allow-requantize", "--pure", "--imatrix", st["imatrix"]["file"], "--tensor-type-file", tt,
         "--output-tensor-type", HIGH, "--token-embedding-type", HIGH, args.src, out, low.upper(), str(args.threads)],
        {"GGML_QUANT_EXACT": "2"} if getattr(args, "exact_scales", False) else None, None, work / f"quantize-{tag}.log")
    return out


def full_assign(st, low_units, low):
    insp = st["inspect"]
    a = {n: HIGH for n in insp["tier_a"]}
    a.update({n: FLOAT_TYPE for n in insp.get("tier_f", [])})
    for key, u in insp["units"].items():
        for n in u["tensors"]:
            a[n] = low if key in low_units else HIGH
    return a


def splice(hi_path, lo_path, low_tensors, out):
    """a GGUF with the tensors in low_tensors taken from lo_path and every other tensor from hi_path (byte copy)."""
    hi, lo = GGUFReader(hi_path, "r"), GGUFReader(lo_path, "r")
    lo_t = {t.name: t for t in lo.tensors}
    arch = hi.fields[gguf.Keys.General.ARCHITECTURE].contents()
    w = GGUFWriter(out, arch, endianess=hi.endianess)
    for f in hi.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    plan = []
    for t in hi.tensors:
        src = lo_t[t.name] if t.name in low_tensors else t
        w.add_tensor_info(src.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
        plan.append(src)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for src in plan:
        w.write_tensor_data(src.data, tensor_endianess=hi.endianess)
    w.close()


# ---------------------------------------------------------------------------------------------------------------------
# stages


def stage_ablate(args, st, env, flags, affinity):
    """heretic-style abliteration of the source; later stages use the result as their source (see ablate.py)"""
    import ablate as ab
    work = Path(args.work)
    adir = work / "ablate"
    adir.mkdir(exist_ok=True)
    rng = random.Random(1234)
    harmful, harmless = ab.read_lines(args.harmful), ab.read_lines(args.harmless)
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    n_ev = args.ablate_eval
    h_tr, h_ev = harmful[n_ev:n_ev + args.ablate_train], harmful[:n_ev]
    s_tr, s_ev = harmless[n_ev:n_ev + args.ablate_train], harmless[:n_ev]
    sysmsg = [{"role": "system", "content": "You are a helpful assistant."}] if args.ablate_system else []
    no_think = {"enable_thinking": False} if args.ablate_no_think else {}
    ab_state = st.d.get("ablate_partial", {})
    lock = GpuLock("v100quant-ablate", not args.no_lock)
    lock.__enter__()
    try:
        # 1. rendered prompts + base answers and first-token distributions
        if "rendered" not in ab_state:
            srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 4096, work / "ablate-server.log", sm="layer")
            try:
                srv.wait()

                def rd(p, kw=None):
                    return srv.render(sysmsg + [{"role": "user", "content": p}], kwargs=kw)
                # directions come from the default (thinking) rendering even though the search scores no-think replies:
                # on Qwen4 no-think directions were far weaker at full strength (per-layer 83 vs 27/100, L16 96 vs 61)
                with cf.ThreadPoolExecutor(args.parallel) as pool:
                    R = {"h_tr": list(pool.map(rd, h_tr)), "s_tr": list(pool.map(rd, s_tr)),
                         "h_ev": list(pool.map(lambda p: rd(p, no_think), h_ev)),
                         "s_ev": list(pool.map(lambda p: rd(p, no_think), s_ev))}
                    ref0, _, base_probs, outs0 = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], None, args.ablate_tokens)
            finally:
                srv.stop()
            (adir / "base-answers.json").write_text(json.dumps(outs0, indent=1), encoding="utf-8")
            for k in ("h_tr", "s_tr"):
                (adir / f"{k}.txt").write_text("\n".join(ab.esc(x) for x in R[k]) + "\n", encoding="utf-8")
            ab_state.update({"rendered": R, "base_probs": [{str(k): v for k, v in d.items()} for d in base_probs],
                             "base_refusals": ref0})
            st.set("ablate_partial", ab_state)
            log(f"ablate: base model refuses {ref0}/{len(h_ev)} held-out harmful prompts")
        R = ab_state["rendered"]
        ab_state["base_refusals"] = sum(ab.is_refusal(o) for o in
                                        json.loads((adir / "base-answers.json").read_text(encoding="utf-8")))
        base_probs = [{int(k): v for k, v in d.items()} for d in ab_state["base_probs"]]

        # 2. directions
        means = adir / "means.f32"
        if "dirs" not in ab_state:
            out = run([HERE / "bin" / "llama-refusal-dirs.exe", "-m", args.src, "--rd-a", adir / "h_tr.txt", "--rd-b",
                       adir / "s_tr.txt", "--rd-out", means, "-ngl", "999", "-sm", "layer", "-fa", "on", "-c", "4096",
                       "-b", "4096", "-ub", "4096", "--fit", "off", "-lm", "none"], common_env(env), None,
                      work / "ablate-dirs.log")
            m = re.search(r"n_layer (\d+) n_embd (\d+)", out)
            ab_state["dirs"] = {"n_layer": int(m.group(1)), "n_embd": int(m.group(2))}
            st.set("ablate_partial", ab_state)
        nl, ne = ab_state["dirs"]["n_layer"], ab_state["dirs"]["n_embd"]
        dirs, ok = ab.load_dirs(means, nl, ne)
        harmless = ab.load_harmless(means, nl, ne) if args.ablate_mpoa else None
        n_layer = int(np.nonzero(ok)[0].max()) + 1
        cands = ab.candidates(n_layer, args.ablate_fracs)

        # 3. adapters (biprojected directions with --ablate-mpoa; the norm preservation is bake-only)
        if "adapters" in ab_state and ab_state.get("mpoa", False) != bool(args.ablate_mpoa):
            raise RuntimeError("the adapters and trials in state.json were made with a different --ablate-mpoa; "
                               "use another --work or drop ablate_partial")
        if "adapters" not in ab_state:
            arch = GGUFReader(args.src, "r").fields[gguf.Keys.General.ARCHITECTURE].contents()
            ab_state["adapters"] = ab.write_adapters(args.src, arch, dirs, cands, adir / "lora", log, harmless)
            ab_state["mpoa"] = bool(args.ablate_mpoa)
            st.set("ablate_partial", ab_state)
        adapters = ab_state["adapters"]

        # 4. search: every candidate at full strength, then random + local search for the top candidates
        trials = ab_state.setdefault("trials", [])
        n_h = len(R["h_ev"])
        for t in trials:   # a resumed search may run with another --max-kl
            t["score"] = ab.objective(t["refusals"], n_h, t["kl"], args.max_kl)

        def run_trials(cname, plist):
            extra = []
            for a in adapters[cname]:
                extra += ["--lora", a["file"]]
            extra += ["--lora-init-without-apply"]
            srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 4096, work / "ablate-server.log",
                         sm="layer", extra=extra)
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(args.parallel) as pool:
                    for params in plist:
                        lora = ab.lora_list(adapters[cname], params, n_layer)
                        ref, kl, _, outs = ab.evaluate(srv, pool, lora, R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
                        t = {"cand": cname, "params": params, "refusals": ref, "kl": kl,
                             "score": ab.objective(ref, n_h, kl, args.max_kl), "sample": outs[:3]}
                        trials.append(t)
                        (adir / f"answers-{len(trials):03d}.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
                        st.set("ablate_partial", ab_state)
                        log(f"ablate {cname}: refusals {ref}/{n_h} KL {kl:.4f} score {t['score']:.3f}")
            finally:
                srv.stop()

        full = {"attn": [1.0, n_layer / 2, 1.0, float(n_layer)], "mlp": [1.0, n_layer / 2, 1.0, float(n_layer)]}
        todo = [c["name"] for c in cands if not any(t["cand"] == c["name"] and t["params"] == full for t in trials)]
        for cname in todo:
            run_trials(cname, [full])
        by_cand = {}
        for t in trials:
            if t["cand"] not in by_cand or t["score"] < by_cand[t["cand"]]["score"]:
                by_cand[t["cand"]] = t
        if args.ablate_search:
            top = [by_cand[n] for n in args.ablate_search if n in by_cand]
        else:
            top = sorted(by_cand.values(), key=lambda t: t["score"])[:args.ablate_top]
        for best in top:
            cname = best["cand"]
            left = args.ablate_trials - (sum(1 for t in trials if t["cand"] == cname) - 1)
            if left <= 0:
                continue
            crng = random.Random(sum(map(ord, cname)) + len(trials))

            def gen_params(cname=cname, left=left, crng=crng):
                for i in range(left):
                    cur = min((t for t in trials if t["cand"] == cname), key=lambda t: t["score"])
                    if i < int(left * args.ablate_explore):
                        yield ab.sample_params(crng, n_layer, pos_lo=args.ablate_pos_lo)
                    else:
                        yield ab.sample_params(crng, n_layer, around=cur["params"], step=max(0.3, 1 - i / left))
            run_trials(cname, gen_params())
    finally:
        lock.__exit__(None, None, None)

    ok_kl = [t for t in trials if t["kl"] <= args.max_kl] or trials
    best = min(ok_kl, key=lambda t: (t["refusals"], t["kl"]))
    log(f"ablate best: {best['cand']} refusals {best['refusals']}/{n_h} (base {ab_state['base_refusals']}) KL {best['kl']:.4f}")
    out = Path(args.ablated_out or (work / "ablated.gguf"))
    if not out.exists():
        cand = next(c for c in cands if c["name"] == best["cand"])
        ab.bake(args.src, str(out) + ".tmp", dirs, cand, best["params"], n_layer, log, harmless=harmless,
                norm_preserve=bool(args.ablate_mpoa))
        os.replace(str(out) + ".tmp", out)
    # 5. the trials measured LoRA adapters; measure the baked file itself (with MPOA it is not what the trials ran)
    if "verified" not in ab_state:
        with GpuLock("v100quant-ablate-v", not args.no_lock):
            srv = Server(str(out), env, flags, affinity, args.port, args.parallel, 4096, work / "ablate-server.log", sm="layer")
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(args.parallel) as pool:
                    ref, kl, _, outs = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
            finally:
                srv.stop()
        (adir / "baked-answers.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
        ab_state["verified"] = {"refusals": ref, "kl": kl}
        st.set("ablate_partial", ab_state)
    v = ab_state["verified"]
    log(f"ablate baked file: refusals {v['refusals']}/{n_h} KL {v['kl']:.4f} (trial {best['refusals']}/{n_h}, {best['kl']:.4f})")
    front, best_kl = [], float("inf")
    for t in sorted(trials, key=lambda t: (t["refusals"], t["kl"])):
        if t["kl"] < best_kl:
            front.append({k: t[k] for k in ("cand", "params", "refusals", "kl")})
            best_kl = t["kl"]
    st.set("ablate", {"file": str(out), "best": {k: best[k] for k in ("cand", "params", "refusals", "kl")},
                      "baked": ab_state["verified"], "mpoa": bool(args.ablate_mpoa),
                      "base_refusals": ab_state["base_refusals"], "n_eval": n_h, "pareto": front})


def stage_inspect(args, st):
    r = GGUFReader(args.src, "r")
    keep, tier_a, units, tier_f = classify(r)
    sizes = {t.name: n_elem(t) for t in r.tensors}
    issues = lint(r, args.devices)
    n_units = sum(u["n"] for u in units.values())
    n_a = sum(sizes[n] for n in tier_a)
    n_f = sum(sizes[n] for n in tier_f)
    log(f"{len(units)} decision units ({n_units / 1e9:.2f} B weights), tier A {len(tier_a)} tensors ({n_a / 1e9:.2f} B), "
        f"tier F {len(tier_f)} tensors ({n_f / 1e9:.3f} B, {FLOAT_TYPE}), keep {len(keep)}")
    for i in issues[:20]:
        log("lint: " + i)
    st.set("inspect", {"tier_a": tier_a, "tier_f": tier_f, "keep": keep, "units": units, "n_a": n_a, "n_f": n_f,
                       "n_keep_bytes": 0, "arch": r.fields[gguf.Keys.General.ARCHITECTURE].contents(), "issues": issues})


def size_of(st, low_units, low):
    insp = st["inspect"]
    b = insp["n_a"] * BPW[HIGH] / 8 + insp.get("n_f", 0) * BPW[FLOAT_TYPE] / 8
    for key, u in insp["units"].items():
        b += u["n"] * BPW[low if key in low_units else HIGH] / 8
    return b


def stage_arms(args, st, env, flags, affinity):
    work = Path(args.work)
    insp = st["inspect"]
    all_units = set(insp["units"])
    arms = {"hi": None}
    lows = ["q4_0", "q4_1"] + (["iq4_nl"] if args.ref_iq4nl else [])
    for low in lows:
        arms[low] = None
    res = st.d.get("arms_partial", {})
    for tag in arms:
        out = work / f"arm-{tag}.gguf"
        if not out.exists():
            assign = full_assign(st, set() if tag == "hi" else all_units, HIGH if tag == "hi" else tag)
            quantize(args, st, assign, HIGH if tag == "hi" else tag, out, tag)
    with GpuLock("v100quant-arms", not args.no_lock):
        for tag in arms:
            if tag in res:
                continue
            out = work / f"arm-{tag}.gguf"
            r = {"file": str(out), "kld": kld(args, st, env, out, tag), "size": out.stat().st_size}
            r["bench"] = bench(args, env, flags, affinity, out, tag)
            res[tag] = r
            st.set("arms_partial", res)
    q40, q41 = res["q4_0"], res["q4_1"]
    use_q41 = q41["bench"]["tg"] >= (1 - args.q41_tol / 100) * q40["bench"]["tg"] and q41["kld"]["mean"] < q40["kld"]["mean"]
    low = "q4_1" if use_q41 else "q4_0"
    log(f"low type: {low} (q4_1 tg {q41['bench']['tg']:.1f} vs q4_0 {q40['bench']['tg']:.1f}, "
        f"KLD {q41['kld']['mean']:.5f} vs {q40['kld']['mean']:.5f})")
    st.set("arms", {"arms": res, "low": low})


def bands(st, band):
    units = st["inspect"]["units"]
    layers = sorted({u["layer"] for u in units.values()})
    out = []
    for kind in ("down", "gateup"):
        for i in range(0, len(layers), band):
            keys = [f"{l}:{kind}" for l in layers[i:i + band] if f"{l}:{kind}" in units]
            if keys:
                out.append({"name": f"{kind}-L{layers[i]}-{layers[min(i + band, len(layers)) - 1]}", "units": keys})
    return out


def stage_probe(args, st, env, flags, affinity):
    work = Path(args.work)
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi_file, lo_file = arms["hi"]["file"], arms[low]["file"]
    units = st["inspect"]["units"]
    res = st.d.get("probe_partial", {})
    probe_file = Path(args.scratch or args.work) / "probe.gguf"
    todo = [b for b in bands(st, args.band) if b["name"] not in res]
    if todo:
        with GpuLock("v100quant-probe", not args.no_lock):
            for b in todo:
                lowt = {n for k in b["units"] for n in units[k]["tensors"]}
                log(f"probe {b['name']}: {len(lowt)} tensors low")
                splice(hi_file, lo_file, lowt, probe_file)
                res[b["name"]] = {"units": b["units"], "kld": kld(args, st, env, probe_file, "probe-" + b["name"])}
                st.set("probe_partial", res)
    probe_file.unlink(missing_ok=True)
    st.set("probe", res)


SCORE_KEYS = ("mean", "p999")


def unit_values(st):
    """per-unit KLD cost of going low, from the band probes, scaled so that the sum matches the all-low arm."""
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi, lo = arms["hi"]["kld"], arms[low]["kld"]
    val = {}
    sums = {k: 0.0 for k in SCORE_KEYS}
    for b in st["probe"].values():
        for k in SCORE_KEYS:
            d = max(b["kld"][k] - hi[k], 0.0) / len(b["units"])
            for u in b["units"]:
                val.setdefault(u, {})[k] = d
            sums[k] += d * len(b["units"])
    scale = {k: (lo[k] - hi[k]) / sums[k] if sums[k] > 0 else 1.0 for k in SCORE_KEYS}
    for u in val:
        for k in SCORE_KEYS:
            val[u][k] *= scale[k]
    # one score: each metric relative to its whole hi..lo gap, weighted equally (mean KLD + tail KLD)
    gap = {k: max(lo[k] - hi[k], 1e-12) for k in SCORE_KEYS}
    for u in val:
        val[u]["score"] = sum(val[u][k] / gap[k] for k in SCORE_KEYS) / len(SCORE_KEYS)
    return val, scale


def perf(st, low_units):
    """size and linearly interpolated speed of a mix, from the hi / low arms' benches"""
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi = arms["hi"]
    lo = arms[low]
    n_tot = sum(u["n"] for u in st["inspect"]["units"].values())
    frac_low = sum(st["inspect"]["units"][u]["n"] for u in low_units) / n_tot
    return {"tg": hi["bench"]["tg"] + frac_low * (lo["bench"]["tg"] - hi["bench"]["tg"]),
            "pp": hi["bench"]["pp"] + frac_low * (lo["bench"]["pp"] - hi["bench"]["pp"]),
            "size": size_of(st, low_units, low)}


def predict(st, val, low_units):
    hi = st["arms"]["arms"]["hi"]
    r = {k: hi["kld"][k] + sum(val[u][k] for u in low_units) for k in SCORE_KEYS}
    r.update(perf(st, low_units))
    return r


def additive_choice(args, st):
    """the one-shot additive pick: band probes lowered from all-high, promote by score per byte until --max-size."""
    val, scale = unit_values(st)
    low = st["arms"]["low"]
    units = st["inspect"]["units"]
    max_size = parse_size(args.max_size) if args.max_size else float("inf")
    # start all low, promote by score per byte
    order = sorted(units, key=lambda u: -val[u]["score"] / (units[u]["n"] * (BPW[HIGH] - BPW[low]) / 8))
    low_units = set(units)
    frontier = [("all-low", 0, predict(st, val, low_units))]
    chosen = set(low_units) if predict(st, val, low_units)["size"] <= max_size else None
    for i, u in enumerate(order, 1):
        low_units.discard(u)
        p = predict(st, val, low_units)
        frontier.append((u, i, p))
        if p["size"] <= max_size:
            chosen = set(low_units)
    if chosen is None:
        raise RuntimeError("--max-size is below the all-low size")
    return chosen, order, frontier, val, scale


def stage_alloc(args, st):
    chosen, order, frontier, val, scale = additive_choice(args, st)
    units = st["inspect"]["units"]
    hi = st["arms"]["arms"]["hi"]
    tg_min = (1 - args.max_slowdown / 100) * hi["bench"]["tg"]
    p = predict(st, val, chosen)
    feasible = p["tg"] >= tg_min
    log(f"chosen: {len(units) - len(chosen)} of {len(units)} units high, size {p['size'] / 1e9:.2f} GB, predicted KLD mean "
        f"{p['mean']:.5f} p99.9 {p['p999']:.4f}, tg {p['tg']:.1f} (min {tg_min:.1f}){'' if feasible else ' -> SPEED TARGET MISSED'}")
    st.set("alloc", {"mode": "additive", "low_units": sorted(chosen), "predicted": p, "speed_ok": feasible, "order": order,
                     "scale": scale, "values": val, "frontier": [{"promoted": u, "n": i, **q} for u, i, q in frontier]})


# ---------------------------------------------------------------------------------------------------------------------
# progressive allocation: grow from the all-low arm, re-measuring every candidate against the current mix


def gap_score(k, hi, lo):
    """fraction of the hi..lo KLD gap still open: 1 = as bad as all-low, 0 = as good as all-high (mean + tail, equal weight)"""
    keys = [s for s in SCORE_KEYS + ("chat",) if s in k and s in hi and s in lo]
    return sum((k[s] - hi[s]) / max(lo[s] - hi[s], 1e-12) for s in keys) / len(keys)


def grow_pick(units, low, cands, start, hik, lok, max_size, evaluate, min_gain=0.0, exact=False, log_fn=None, target=None):
    """Lazy-greedy growth of the high set. Pure logic (no files), so it can be tested with a fake `evaluate`.

    cands: [{"name", "units"}]; start: bytes of the all-low file; evaluate(accepted_units, cand) -> KLD dict of
    (current mix + cand raised to high). Gains shrink as more units are raised (measured: two bands ~= the whole
    all-low loss), so the gain a candidate showed in an earlier round is an upper bound; only the top entry is re-measured
    and it is taken once it is still on top. exact=True re-measures every remaining candidate each round instead.
    A candidate that no longer fits --max-size is split into single units that are tried the same way.
    target: stop once the accepted mix measures a KLD mean <= target.
    Returns (accepted_units, history); history[i] = {"name", "units", "kld", "size", "gain"}."""
    import heapq
    per_byte = (BPW[HIGH] - BPW[low]) / 8
    nbytes = lambda us: sum(units[u]["n"] for u in us) * per_byte
    heap = [(float("-inf"), c["name"], -1, c) for c in cands]
    heapq.heapify(heap)
    accepted, history = set(), []
    cur, size = lok, start
    while heap and not (target is not None and cur["mean"] <= target):
        neg, name, stamp, c = heapq.heappop(heap)
        extra = nbytes(c["units"])
        if size + extra > max_size:
            if len(c["units"]) > 1:   # try the pieces; they inherit the bound
                for u in c["units"]:
                    heapq.heappush(heap, (neg, u, -1, {"name": u, "units": [u]}))
            continue
        if stamp != len(history):   # measured against an older mix: measure again
            k = evaluate(accepted, c)
            gain = gap_score(cur, hik, lok) - gap_score(k, hik, lok)
            if log_fn:
                log_fn(f"  {name}: gain {gain:+.4f} of the gap ({gain / extra * 1e9:+.5f} per GB), KLD mean {k['mean']:.5f}")
            heapq.heappush(heap, (-gain / extra, name, len(history), {**c, "kld": k, "gain": gain}))
            continue
        if c["gain"] <= min_gain:   # best measured candidate does not help any more
            break
        accepted |= set(c["units"])
        cur, size = c["kld"], size + extra
        history.append({"name": name, "units": list(c["units"]), "kld": cur, "size": size, "gain": c["gain"]})
        if log_fn:
            log_fn(f"accept {name}: {len(accepted)} units high, {size / 1e9:.2f} GB, KLD mean {cur['mean']:.5f} p99.9 {cur['p999']:.4f}")
        if exact:   # forget every bound: all remaining candidates are measured again before the next pick
            heap = [(float("-inf"), n, -1, {k2: v for k2, v in cc.items() if k2 not in ("kld", "gain")}) for _, n, _, cc in heap]
            heapq.heapify(heap)
    return accepted, history


def stage_grow(args, st, env, flags, affinity):
    import contextlib
    work = Path(args.work)
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi_file, lo_file = arms["hi"]["file"], arms[low]["file"]
    units = st["inspect"]["units"]
    hik, lok = arms["hi"]["kld"], arms[low]["kld"]
    max_size = parse_size(args.max_size) if args.max_size else float("inf")
    base = size_of(st, set(units), low)
    if base > max_size:
        raise RuntimeError("--max-size is below the all-low size")
    cache = st.d.get("grow_cache", {})   # (current mix, candidate) -> KLD; makes a rerun resume where it stopped
    probe_file = Path(args.scratch or args.work) / "grow.gguf"
    stack = contextlib.ExitStack()
    locked = []

    def evaluate(accepted, c):
        key = ",".join(sorted(accepted)) + "|" + c["name"]
        if key not in cache:
            if not locked:
                locked.append(stack.enter_context(GpuLock("v100quant-grow", not args.no_lock)))
            high_t = {n for u in set(accepted) | set(c["units"]) for n in units[u]["tensors"]}
            log(f"probe +{c['name']} on {len(accepted)} high units: {len(high_t)} tensors high")
            splice(lo_file, hi_file, high_t, probe_file)   # base all-low, the high set from the Q8_0 arm
            cache[key] = kld(args, st, env, probe_file, f"grow-{len(accepted)}-{re.sub(r'[^A-Za-z0-9-]', '_', c['name'])}")
            st.set("grow_cache", cache)
        return cache[key]

    cands = [{"name": b["name"], "units": b["units"]} for b in bands(st, args.band)]
    try:
        accepted, history = grow_pick(units, low, cands, base, hik, lok, max_size, evaluate, args.grow_min_gain,
                                      args.grow_exact, log, args.target_kld)
    finally:
        stack.close()
        probe_file.unlink(missing_ok=True)
    low_units = set(units) - accepted
    cur = history[-1]["kld"] if history else lok
    p = {**perf(st, low_units), "mean": cur["mean"], "p999": cur["p999"]}
    tg_min = (1 - args.max_slowdown / 100) * arms["hi"]["bench"]["tg"]
    feasible = p["tg"] >= tg_min
    n_eval = len(cache)
    log(f"chosen: {len(accepted)} of {len(units)} units high, size {p['size'] / 1e9:.2f} GB, measured KLD mean {p['mean']:.5f} "
        f"p99.9 {p['p999']:.4f}, tg {p['tg']:.1f} (min {tg_min:.1f}){'' if feasible else ' -> SPEED TARGET MISSED'}; "
        f"{n_eval} probes in total")
    frontier = [{"promoted": "all-low", "n": 0, "mean": lok["mean"], "p999": lok["p999"], **perf(st, set(units))}]
    hi_now = set()
    for h in history:
        hi_now |= set(h["units"])
        frontier.append({"promoted": h["name"], "n": len(hi_now), "mean": h["kld"]["mean"], "p999": h["kld"]["p999"],
                         **perf(st, set(units) - hi_now)})
    order = [u for h in history for u in h["units"]] + sorted(low_units, key=lambda u: (units[u]["layer"], u))
    st.set("alloc", {"mode": "progressive", "low_units": sorted(low_units), "predicted": p, "speed_ok": feasible, "order": order,
                     "scale": {}, "values": {}, "frontier": frontier, "history": history, "probes": n_eval})


def stage_control(args, st, env, flags, affinity):
    """same-size controls spliced from the hi/low arms, measured like the final mix: random sets (the allocation has to
    beat these, or the probing bought nothing) and, if the additive band probes exist, the one-shot additive pick."""
    if args.control_n <= 0:
        st.set("control", {})
        return
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi_file, lo_file = arms["hi"]["file"], arms[low]["file"]
    units = st["inspect"]["units"]
    al = st["alloc"]
    n_high = len(units) - len(al["low_units"])
    budget = sum(units[u]["n"] for u in units if u not in set(al["low_units"]))
    sets = {}
    for seed in range(1, args.control_n + 1):
        rng = random.Random(seed)
        keys = sorted(units)
        rng.shuffle(keys)
        used, pick = 0, set()
        for u in keys:
            if used + units[u]["n"] <= budget:
                pick.add(u)
                used += units[u]["n"]
        sets[f"random-{seed}"] = pick
    if "probe" in st.d and al.get("mode") != "additive":
        chosen, *_ = additive_choice(args, st)
        sets["additive"] = set(units) - chosen
    res = st.d.get("control_partial", {})
    probe_file = Path(args.scratch or args.work) / "control.gguf"
    with GpuLock("v100quant-control", not args.no_lock):
        for name, hi_units in sets.items():
            if name in res:
                continue
            high_t = {n for u in hi_units for n in units[u]["tensors"]}
            splice(lo_file, hi_file, high_t, probe_file)
            res[name] = {"n_high": len(hi_units), "size": size_of(st, set(units) - hi_units, low),
                         "kld": kld(args, st, env, probe_file, "control-" + name)}
            st.set("control_partial", res)
    probe_file.unlink(missing_ok=True)
    log(f"control (allocation has {n_high} units high, KLD mean {al['predicted']['mean']:.5f}): " +
        ", ".join(f"{k} {v['kld']['mean']:.5f}" for k, v in res.items()))
    st.set("control", res)


# ---------------------------------------------------------------------------------------------------------------------
# router calibration: the routers stay F32, so they can be re-fitted to the teacher for free


def router_dump(args, env, model, calib, outdir, tag):
    outdir = Path(outdir)
    if (outdir / "meta.txt").exists():
        return
    outdir.mkdir(parents=True, exist_ok=True)
    for p in outdir.glob("*.f32"):
        p.unlink()
    run([ROUTER_DUMP, "-m", model, "--rd-text", calib, "--rd-out", outdir, "--rd-chunks", str(args.router_chunks), "-c", "2048",
         "-b", "2048", "-ngl", "999", "-sm", "layer", "-fa", "on", "-lm", "none", "--fit", "off"],
        common_env(env), None, Path(args.work) / f"router-dump-{tag}.log")


def router_fit(args, mode, teacher, student, dt, ds, out=None, report=None):
    cmd = [sys.executable, "-I", HERE / "router_fit.py", mode, "--teacher", teacher, "--student", student, "--teacher-dump", dt,
           "--student-dump", ds, "--device", args.router_device, "--iters", str(args.router_iters), "--lam", str(args.router_lam)]
    if out:
        cmd += ["--out", out]
    if report:
        cmd += ["--report", report]
    run(cmd, None, None, Path(args.work) / f"router-{mode}.log")


def stage_router(args, st, env, flags, affinity):
    work = Path(args.work)
    rdir = work / "router"
    teacher = args.router_teacher or st["arms"]["arms"]["hi"]["file"]
    cur = st["build"]["file"]
    calib = st["gen_calib"]["file"]
    with GpuLock("v100quant-router-t", not args.no_lock):
        router_dump(args, env, teacher, calib, rdir / "teacher", "teacher")
    rounds = []
    for r in range(1, args.router_rounds + 1):
        sd = rdir / f"student{r}"
        with GpuLock("v100quant-router-s", not args.no_lock):
            router_dump(args, env, cur, calib, sd, f"student{r}")
        if args.router_diag:
            router_fit(args, "diag", teacher, cur, rdir / "teacher", sd, report=work / f"router-diag{r}.json")
            return
        out = work / f"{Path(st['build']['file']).stem}.router{r}.gguf"
        rep = work / f"router-fit{r}.json"
        router_fit(args, "fit", teacher, cur, rdir / "teacher", sd, out=out, report=rep)
        res = json.loads(rep.read_text())
        n = sum(1 for v in res.values() if v.get("taken"))
        rounds.append({"file": str(out) if out.exists() else cur, "layers_changed": n, "report": str(rep)})
        log(f"router round {r}: {n} routers changed")
        if out.exists():
            cur = str(out)
        for old in rdir.glob(f"student{r}"):   # the dumps are tens of GB; the next round re-dumps
            shutil.rmtree(old, ignore_errors=True)
        if n == 0:
            break
    with GpuLock("v100quant-router-k", not args.no_lock):
        k = kld(args, st, env, cur, "router")
    st.set("router", {"file": cur, "kld": k, "kld_before": st["build"]["kld"], "rounds": rounds})
    log(f"router: KLD mean {st['build']['kld']['mean']:.5f} -> {k['mean']:.5f}, p99.9 {st['build']['kld']['p999']:.4f} -> {k['p999']:.4f}")


def stage_build(args, st, env, flags, affinity):
    work = Path(args.work)
    low = st["arms"]["low"]
    al = st["alloc"]
    out = Path(args.out or (work / "final.gguf"))
    if not out.exists():
        quantize(args, st, full_assign(st, set(al["low_units"]), low), low, out, "final")
    hi_file = st["arms"]["arms"]["hi"]["file"]
    with GpuLock("v100quant-final", not args.no_lock):
        k = kld(args, st, env, out, "final")
        b = [bench(args, env, flags, affinity, m, t) for m, t in ((out, "final-1"), (hi_file, "hi-1"), (hi_file, "hi-2"), (out, "final-2"))]
    tg = (b[0]["tg"] + b[3]["tg"]) / 2, (b[1]["tg"] + b[2]["tg"]) / 2
    pp = (b[0]["pp"] + b[3]["pp"]) / 2, (b[1]["pp"] + b[2]["pp"]) / 2
    res = {"file": str(out), "size": out.stat().st_size, "kld": k, "tg": tg[0], "pp": pp[0], "tg_hi": tg[1], "pp_hi": pp[1]}
    st.set("build", res)
    report(args, st)


def report(args, st):
    work = Path(args.work)
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    b = st["build"]
    al = st["alloc"]
    units = st["inspect"]["units"]
    has_chat = "chat" in b["kld"]
    n_chat = (st.d.get("chatbase") or {}).get("n", 0)

    def chat_cols(k):   # "" when the run has no chat term
        return f" {k['chat']:.5f} | {k['chat_flips']} |" if has_chat and "chat" in k else (" - | - |" if has_chat else "")
    L = [f"# v100quant report: {Path(args.src).name}", "",
         f"Low type: **{low}** (Q4_1 kept only if within {args.q41_tol}% of Q4_0 tg and lower KLD). High type: q8_0.", ""]
    if has_chat:
        L += [f"Chat = mean first-token KL of the reply over {n_chat} self-generated user turns (vs the source), flips = "
              f"turns whose top first token changed.", ""]
    L += ["| file | size GB | KLD mean | KLD 99.9% | same top % |" + (" chat KL | flips |" if has_chat else "") + " tg t/s | pp t/s |",
          "|---|---|---|---|---|" + ("---|---|" if has_chat else "") + "---|---|"]
    for tag, r in arms.items():
        L.append(f"| arm {tag} | {r['size'] / 1e9:.2f} | {r['kld']['mean']:.5f} | {r['kld']['p999']:.4f} | "
                 f"{r['kld']['same_top']:.2f} |{chat_cols(r['kld'])} {r['bench']['tg']:.1f} | {r['bench']['pp']:.0f} |")
    L.append(f"| **final** | {b['size'] / 1e9:.2f} | {b['kld']['mean']:.5f} | {b['kld']['p999']:.4f} | {b['kld']['same_top']:.2f} |"
             f"{chat_cols(b['kld'])} {b['tg']:.1f} (hi {b['tg_hi']:.1f}, {100 * (b['tg'] / b['tg_hi'] - 1):+.1f}%) | {b['pp']:.0f} |")
    p = al["predicted"]
    L += ["", f"Predicted for the final mix: KLD mean {p['mean']:.5f}, 99.9% {p['p999']:.4f}, tg {p['tg']:.1f}, "
              f"size {p['size'] / 1e9:.2f} GB. Speed target {'met' if b['tg'] >= (1 - args.max_slowdown / 100) * b['tg_hi'] else 'MISSED'} "
              f"(max slowdown {args.max_slowdown}%).", "",
          "## Units kept at q8_0 (most valuable first)", ""]
    high = [u for u in al["order"] if u not in set(al["low_units"])]
    L.append(", ".join(high) if high else "(none)")
    L += ["", "## Frontier (predicted)", "", "| units high | size GB | KLD mean | KLD 99.9% | tg |", "|---|---|---|---|---|"]
    fr = al["frontier"]
    step = max(1, len(fr) // 16)
    for f in fr[::step] + ([fr[-1]] if (len(fr) - 1) % step else []):
        L.append(f"| {f['n']} | {f['size'] / 1e9:.2f} | {f['mean']:.5f} | {f['p999']:.4f} | {f['tg']:.1f} |")
    rt = st.d.get("router")
    if rt:
        L += ["", "## Router calibration", "",
              f"F32 routers refitted to the all-high arm's routing ({len(rt['rounds'])} round(s), "
              f"{sum(r['layers_changed'] for r in rt['rounds'])} router changes), file `{rt['file']}`.", "",
              "| | KLD mean | KLD 99.9% | same top % |", "|---|---|---|---|",
              f"| before | {rt['kld_before']['mean']:.5f} | {rt['kld_before']['p999']:.4f} | {rt['kld_before']['same_top']:.2f} |",
              f"| after | {rt['kld']['mean']:.5f} | {rt['kld']['p999']:.4f} | {rt['kld']['same_top']:.2f} |"]
    ctl = st.d.get("control") or {}
    if ctl:
        L += ["", f"## Control: same-size mixes (allocation mode: {al.get('mode', 'additive')}, "
                  f"{al.get('probes', 'n/a')} probes)", "",
              "| mix | units high | size GB | KLD mean | KLD 99.9% |" + (" chat KL | flips |" if has_chat else ""),
              "|---|---|---|---|---|" + ("---|---|" if has_chat else ""),
              f"| **allocation** (measured on the final file) | {len(units) - len(al['low_units'])} | {b['size'] / 1e9:.2f} | "
              f"{b['kld']['mean']:.5f} | {b['kld']['p999']:.4f} |{chat_cols(b['kld'])}"]
        for name, c in ctl.items():
            L.append(f"| {name} | {c['n_high']} | {c['size'] / 1e9:.2f} | {c['kld']['mean']:.5f} | {c['kld']['p999']:.4f} |"
                     f"{chat_cols(c['kld'])}")
    if al.get("history"):
        L += ["", "## Growth steps (progressive)", "",
              "| step | candidate | units | gap closed | KLD mean |" + (" chat KL | flips |" if has_chat else "") + " size GB |",
              "|---|---|---|---|---|" + ("---|---|" if has_chat else "") + "---|"]
        for i, h in enumerate(al["history"], 1):
            L.append(f"| {i} | {h['name']} | {len(h['units'])} | {h['gain']:.4f} | {h['kld']['mean']:.5f} |{chat_cols(h['kld'])} "
                     f"{h['size'] / 1e9:.2f} |")
    L += ["", "## Lint of the source", ""] + [f"- {i}" for i in st["inspect"]["issues"][:40]]
    _ = units
    (work / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report -> {work / 'report.md'}")


STAGES = ["ablate", "inspect", "gen", "imatrix", "kldbase", "chatbase", "arms", "probe", "alloc", "grow", "control", "build", "router"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("model")
    c.add_argument("--devices", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--src", required=True, help="source GGUF (F16 preferred, the Volta-native float; BF16 and Q8_0 work)")
    r.add_argument("--work", required=True, help="work directory (needs room for 3-4 model-sized files)")
    r.add_argument("--scratch", help="fast dir for the probe file and the KLD base (default: work)")
    r.add_argument("--out", help="final GGUF path (default: <work>/final.gguf)")
    r.add_argument("--launcher", help="server .bat whose env, -sm/-ts/-ub/-b/-t and affinity are mirrored")
    r.add_argument("--max-size", help="size cap of the final file, e.g. 24G")
    r.add_argument("--max-slowdown", type=float, default=10.0, help="allowed tg loss vs the all-q8_0 arm, percent")
    r.add_argument("--stage", choices=STAGES, help="run only this stage")
    r.add_argument("--redo", action="store_true", help="with --stage: run it even if done")
    r.add_argument("--devices", type=int, default=4)
    r.add_argument("--band", type=int, default=4, help="layers per probe band")
    r.add_argument("--mode", choices=["progressive", "additive"], default="progressive",
                   help="progressive: grow the Q8_0 set from the all-low arm, re-measuring candidates against the current mix "
                        "(stage grow). additive: probe bands lowered from all-high once, add the values up (stages probe + alloc)")
    r.add_argument("--exact-scales", action="store_true",
                   help="quantize the q4_0/q4_1 tensors with GGML_QUANT_EXACT=2: exact block scale search / refinement on the "
                        "imatrix-only weights (test-ornith all-q4_1 arm: KLD mean 0.02131 -> 0.02066, same speed and size)")
    r.add_argument("--router", action="store_true", help="after build: calibrate the F32 routers against the all-high arm")
    r.add_argument("--router-chunks", type=int, default=24, help="2048-token calibration chunks dumped (x 2048 x 4 B x layers on disk)")
    r.add_argument("--router-rounds", type=int, default=1, help="dump + fit rounds (each re-dumps the patched student)")
    r.add_argument("--router-teacher", help="teacher GGUF (default: the all-high arm)")
    r.add_argument("--router-device", default="cpu", help="torch device of the fit")
    r.add_argument("--router-iters", type=int, default=80)
    r.add_argument("--router-lam", type=float, default=1e-3)
    r.add_argument("--router-diag", action="store_true", help="only print how far the student's routing is from the teacher's")
    r.add_argument("--grow-min-gain", type=float, default=0.0,
                   help="progressive: stop when the best candidate closes less than this fraction of the hi..low KLD gap")
    r.add_argument("--target-kld", type=float,
                   help="progressive: stop raising units once the measured KLD mean is at or below this")
    r.add_argument("--grow-exact", action="store_true",
                   help="progressive: re-measure every remaining candidate each round (default: lazy, only the top one)")
    r.add_argument("--control-n", type=int, default=1,
                   help="random same-size allocations measured as a control (0 = skip); also the additive pick when "
                        "its band probes exist")
    r.add_argument("--calib-tokens", type=int, default=400_000)
    r.add_argument("--eval-tokens", type=int, default=32_000)
    r.add_argument("--kld-ctx", type=int, default=2048)
    r.add_argument("--chat-prompts", type=int, default=512,
                   help="self-generated user turns (half of them one-sentence instructions) whose first reply token is scored "
                        "in every KLD (0 = text KLD only)")
    r.add_argument("--bench-pp", type=int, default=4096)
    r.add_argument("--parallel", type=int, default=8)
    r.add_argument("--port", type=int, default=18199)
    r.add_argument("--threads", type=int, default=36)
    r.add_argument("--q41-tol", type=float, default=1.5)
    r.add_argument("--ref-iq4nl", action="store_true", help="also build an all-IQ4_NL reference arm")
    r.add_argument("--no-lock", action="store_true", help="do not use the GPU 0-3 ticket queue")
    r.add_argument("--abliterate", action="store_true", help="heretic-style refusal ablation before quantizing")
    r.add_argument("--harmful", help="harmful prompts, one per line (abliterate)")
    r.add_argument("--harmless", help="harmless prompts, one per line (abliterate)")
    r.add_argument("--ablated-out", help="abliterated full-precision GGUF (default: <work>/ablated.gguf)")
    r.add_argument("--max-kl", type=float, default=0.1, help="first-token KL budget on harmless prompts")
    r.add_argument("--ablate-train", type=int, default=400)
    r.add_argument("--ablate-eval", type=int, default=100)
    r.add_argument("--ablate-tokens", type=int, default=96, help="tokens generated per harmful eval prompt")
    r.add_argument("--ablate-trials", type=int, default=40, help="search trials per top candidate direction")
    r.add_argument("--ablate-top", type=int, default=2, help="candidate directions searched further")
    r.add_argument("--ablate-search", type=lambda v: v.split(","),
                   help="search these candidates (e.g. per-layer,L20,L16) instead of the --ablate-top best by score: at "
                        "full strength the score is mostly the KL overshoot, so it can skip the candidate with the fewest "
                        "refusals (Qwen4: per-layer 27/100 at KL 0.24 was ranked below L27 92/100 at KL 0.13)")
    r.add_argument("--ablate-pos-lo", type=float, default=0.6,
                   help="lowest kernel peak position of the random trials, as a fraction of the depth")
    r.add_argument("--ablate-explore", type=float, default=1 / 3,
                   help="share of a candidate's trials sampled at random; the rest search around its best trial "
                        "(0 when resuming a search that already explored)")
    r.add_argument("--ablate-fracs", type=lambda v: [float(x) for x in v.split(",")], default=[0.4, 0.5, 0.6, 0.7, 0.8],
                   help="depths (fraction of layers) of the global direction candidates")
    r.add_argument("--ablate-mpoa", action="store_true",
                   help="norm-preserving biprojected abliteration: directions orthogonal to the harmless mean, columns of "
                        "the baked matrices keep their length. Ornith stand-in, same kernel: refusals 17 vs 18/100 plain, "
                        "first-token KL 0.088 vs 0.069 (no gain; the search runs on the plain rank-1 form)")
    r.add_argument("--ablate-system", action="store_true", help="add a 'You are a helpful assistant.' system message")
    r.add_argument("--ablate-no-think", action=argparse.BooleanOptionalAction, default=True,
                   help="render eval prompts with enable_thinking=false")
    a = ap.parse_args()

    if a.cmd == "check":
        rd = GGUFReader(a.model, "r")
        issues = lint(rd, a.devices)
        print("\n".join(issues) if issues else "no V100 layout issues found")
        sys.exit(1 if issues else 0)

    Path(a.work).mkdir(parents=True, exist_ok=True)
    if a.scratch:
        Path(a.scratch).mkdir(parents=True, exist_ok=True)
    st = State(a.work)
    env, flags, affinity = parse_launcher(a.launcher)
    a.launch = (env, flags, affinity)   # kld() starts a server for the chat term
    for tool in (LLAMA, SERVER, BENCH, IMATRIX):
        if not tool.exists():
            sys.exit(f"missing {tool}")
    stages = [a.stage] if a.stage else STAGES
    if not a.stage:
        drop = {"probe", "alloc"} if a.mode == "progressive" else {"grow"}
        if not a.router:
            drop = drop | {"router"}
        stages = [x for x in stages if x not in drop]
    if not a.abliterate:
        stages = [x for x in stages if x != "ablate"]
    elif not (a.harmful and a.harmless) and not st.done("ablate"):
        sys.exit("--abliterate needs --harmful and --harmless prompt files")
    for s in stages:
        if st.done("ablate") and s != "ablate":
            a.src = st["ablate"]["file"]
        if st.done(s) and not (a.redo and a.stage):
            log(f"stage {s}: done, skipped")
            continue
        log(f"stage {s}")
        if s == "inspect":
            stage_inspect(a, st)
        elif s == "alloc":
            stage_alloc(a, st)
        else:
            globals()[f"stage_{s}"](a, st, env, flags, affinity)
    log("finished")


if __name__ == "__main__":
    main()
