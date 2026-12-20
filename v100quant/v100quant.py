#!/usr/bin/env python3
"""V100 quant mix pipeline: Q8_0 for sensitive tensors, Q4_1 for the rest (never Q4_0), Q5_0 between where it pays.

Types, lowest to highest: Q4_1 where possible (IQ4_NL instead when it is measured no slower and better), the --mid type
(Q5_0 by default) where a band gains more per byte from it than from Q8_0 and it is measured no slower, Q8_0 where
needed, F16 if required, F32 only if absolutely necessary (1-D vectors, kernels that take only F32, F16 overflow). No other
type ends up in a file this script builds (check_types).

Stages (each one records its result in <work>/state.json and is skipped on a rerun):
  inspect  read the source header, classify tensors into tiers and decision units, lint for V100 traps. Only weights the
           launcher keeps in device memory are units: llama fit-params loads the metadata with the launcher's placement
           flags and env, and the loader writes where each weight goes (LLAMA_TENSOR_PLACEMENT). Host-resident weights
           (-ot / --n-cpu-moe offloads, tables a model keeps on the host such as Qwen4's PLE table) cost no VRAM and keep
           the high type; they still count in --max-size, which is the file size
  gen      generate English calibration and eval chats with the source model itself (llama-server)
  tools    tool-call sessions written by the source model itself (a user turn that needs some of 2-4 generic tools, the
           model's calls, results the model writes as the tools, its answer; rendered by the chat template with the tool
           definitions): --tool-calib-tokens of them are appended to the calibration chats (calib-mixed.txt, read by
           imatrix, router and GPTQ), --tool-eval-tokens form a held-out slice whose KLD against the source is the t_
           terms of every measurement (t_mean, t_tv, t_p999, ...; t_tv joins the default score). Skipped for templates
           without tool support. Arms measured before this stage get the t_ terms added
  imatrix  importance matrix over the calibration chats
  kldbase  source-model logits over the eval chats (reference for every KLD); template markers are parsed as special tokens
  indepbase (--indep-text, default wiki.test.raw beside the repo when present) source-model logits over --indep-chunks
           chunks of human-written text from another domain: every KLD then also runs on it and reports its terms with an i_ prefix (i_mean, i_tv,
           i_p999, ...). The eval chats, the chat prompts and every calibration set come from the model itself, so a gain
           measured only there can be a fit to that domain (Qwen4-35B 12-07: GPTQ + exact scales TV -0.157 of the gap on
           the eval chats, -0.032 on wiki.test.raw; the additive k09s pick at 0.24 of the gap on the eval chats, 0.44 on
           wiki). Arms measured before this stage get the i_ terms added
  chatbase first-token distributions of the source on --chat-prompts self-generated user turns (half short instructions,
           no-think, rendered with the launcher's template kwargs): every KLD then also reports the mean first-token KL of
           the reply ("chat") and the top-token flips (one prompt at a time, in the pieces a one-slot llama-server
           decodes it in; since 12-11 from llama perplexity, KL 1e-6 from the server's values; batching with other
           slots moves the numbers by ~10% of the Q8_0..Q4_1 gap). Chat is a guard, not a score term (see Score below)
  prep     kept float types: tensors llama-quantize copies unchanged keep F16 / F32; BF16 ones become F16 when every op
           that reads them is a matmul / row-gather weight operand (the compute graph's "uses"; lossless), F32 otherwise.
           F32 ones of that kind (MoE routers) become F16 only with --f16-floats: on Ornith that cost KLD +5%, p99.9
           +12..17% for pp +6%, so F32 counts as necessary there.
           (--fold / --imatrix-shrink) function-preserving rewrites of the float source before any quantization, read
           from the model's own compute graph so they work for any architecture (fold.py, tools/fold-map): AWQ-style
           column scales folded into the preceding norm weight / the up rows of a GLU (per expert), alpha searched on
           the quantizer's own weighted error; per-expert imatrix entries pulled toward their pool so rarely routed
           experts do not quantize against a handful of tokens. Every later quantization uses the rewritten source and
           imatrix; the KLD references stay those of the original source
  arms     build the all-high (Q8_0) and all-low arms (Q4_1, and IQ4_NL unless --no-iq4nl), KLD + speed. The low type is
           Q4_1, or IQ4_NL if its tg is within --iq4nl-tol % of Q4_1 and its KLD is lower. Never Q4_0 (Q4_1 is better for
           little extra size or speed). Every quantization uses the imatrix scale search of GGML_QUANT_EXACT=2 unless
           --no-exact-scales (same bytes and speed; the arms record it and their mixes follow; Q5 blocks keep
           llama-quantize's rule). In progressive mode also an all-mid arm (default Q5_0, --mid none to skip): the
           mid tier is used if its tg is within --mid-tol % of the low arm's and its score better. Qwen4-35B 12-07: Q5_0
           0.51 of the Q8_0..Q4_1 gap still open for +2.0 GB, Q5_1 0.34 for +4.0 GB (Q8_0: +14.1 GB), both at Q4_1's tg
           with the fused one-token MoE paths (CUDA 48be03d33; 8% slower without them)
  probe    (--mode additive) splice band probes (one band of units low, rest high), KLD each
  alloc    (--mode additive) greedy allocation by score saved per byte under --max-size and --max-slowdown; frontier
           table. Predicted KLD of a mix: the sum of its units' single-band costs through a saturating curve
           S / (1 + S/c), c fitted so the all-low sum lands on the all-low arm (Qwen4-35B, 5..12 bands: KLD within -2..+3%;
           the old all-low scaling was 10% low on the built mix, the plain sum is +36% of the gap at 12 bands, +83% at 20)
  grow     (--mode progressive, default) start from the all-low arm and raise bands to Q8_0 one at a time; every candidate is
           measured against the current mix (lazy greedy, --grow-exact re-measures all), single units fill the size cap.
           With a mid tier every band is also a candidate raised to it (band@q5_0), and a band at the mid type can go on
           to Q8_0 later; candidates are ranked by measured gain per byte (per band with --grow-max-bands). The probes
           splice units from the split stores of all three arms. The exact scales leave Q5 blocks as llama-quantize
           makes them; the gptq stage rewrites Q5_0 gate/up like Q4_1's. Predicted on Qwen4-35B from its band probes:
           at 52.8 GB the open gap 0.195 -> 0.14, or the same gap ~1.3 GB smaller; measured 12-07 (re-ablated source):
           51.0 GB, 31 units Q8_0 + 49 Q5_0, 0.33 of the TV gap open, wiki 0.35. Stops at --max-size, or with
           --grow-min-gain-per-gb at a price: the step whose gain per GB (median of the last --grow-gain-window steps)
           falls below it. Qwen4-35B 12-07: gap closed ~0.31 ln(1 + GB/0.71) (each doubling of the added GB buys ~0.21),
           Q5_0 moves ~0.21 per GB, Q5_0 -> Q8_0 ~0.045; 0.10 stops at 47.4 GB, 0.05 at 49.6, the 51G cap came to ~0.03
  control  same-size random mixes (and the additive pick if its probes exist) measured like the final mix
  router   (--router, after build) calibrate the F32 MoE routers of the final file against the all-high arm: dump the router
           inputs of both over the same calibration chunks, fit each layer's router to the teacher's routing distribution
           (router_fit.py), patch only those F32 tensors, KLD again. No size or speed change.
  gptq     (default on, --no-gptq; after build and router) arm-calibrated GPTQ (gptq.py): dump the file's own FFN inputs and router
           logits over every chunk of the calibration text (--gptq-chunks, capped by free disk), then re-round, with
           error feedback in llama-quantize's own block formats, the Q4_1 / Q5_0 gate, up and down of the routed experts
           (--gptq-down) and every tensor of the dense glu groups (shared experts). Q8_0 experts are not touched
           (worse on every Q8_0 variant). The routed down needs the large calibration set: from 24-40 chunks GPTQ there
           raised the 99.9% tail +35%; from all 164 (Qwen4 r4, 12-15) it is the part that gains. KLD again; the result is kept only if the score improves and no guard
           rises by more than --guard-gap. Skipped for files without Q4_1 experts. Ornith-1.5 / Qwen4-35B
           all-Q4_1: KLD mean -8.0% / -9.5%, 99.9% flat, about 4 min on 4 V100; Qwen4-35B k09s mix with exact scales:
           TV -0.134 of the gap vs neither. Needs torch + numba in --gptq-python ($V100QUANT_TORCH_PYTHON; skipped
           without them), for the GPU path a torch with sm_70 kernels (cu126 wheels, cu128 has none). No size or
           speed change. Options: --gptq-qep A (asymmetric fit toward the all-high arm's outputs: the same chunks dumped
           from it, each tensor moved by A times the least-squares correction for the error its inputs carry, then
           rounded; QEP / GPTAQ) and --gptq-route-weight (routed experts weight each token by its routing weight^2)
  build    quantize the chosen mix, KLD + speed ABBA against the all-high arm, write report.md
  refusals (after gptq, with an ablate stage) refusals + first-token KL of the abliterated source and of the file the run
           ends with, on the ablate stage's held-out prompts, each from a one-slot server (the ablate stage's own checks
           batch --parallel slots: the same Qwen4 file gave 8/100 there, 6/100 on one slot); paired per prompt, report.md.
           With --ablate-think (default, models with a thinking mode) also thinking-on refusals and loops of both files.
           The ablate stage's KL (search, base, bake check) is one request at a time over --ablate-kl-prompts (300)
           harmless prompts since 12-07, the one-slot numbers bit for bit; runs from before keep their 100 batched ones
  q8diag   (--stage q8diag only) the all-high arm dequantized to F16 and measured again: splits its KLD into weight
           rounding (what is left) and the q8_1 activation rounding of the quantized matmul kernels (what disappears)

Score (--score, default tv + i_tv with an indep text, else tv): each term as the fraction of the all-high..all-low gap still open, averaged. TV is the
mean total variation 0.5 * sum |p - q| per token (llama perplexity prints it beside the KLD). Measured on Qwen4-35B with a
paired bootstrap over the 10k eval tokens / 512 chat prompts: TV +-13% and mean +-25% on a whole mix, while 99.9% (about
10 tokens) and the chat term (2-4 flips) could not tell an 8-band mix from all-Q8_0, and 8 of 20 single-band chat gaps
came out negative. Over the 20 single-band probes TV has the best effect / interval ratio (median 1.25; mean 0.87,
mean+tv 1.09), and the mean, like 99.9%, follows a few knife-edge tokens: four F16 classes that cannot hurt (token
table + LM head, per-layer table, shared experts, full attention) each raised the mean by +0.07..0.10 of its gap and
99.9% by +0.3..0.4, all carried by the same 10-30 tokens the all-high arm happens to get right (one at KLD 0.31 lands at
7.5+ in all four), while TV moved +0.004 on average. So the score is TV; the mean stays the headline number of every
log and report. 99.9% and chat are guards (--guard-gap): reported everywhere, and a GPTQ step that raises one of them by
more than that share of its gap is rejected. Results measured before the TV line score on mean alone.
With --indep-text the default score is tv + i_tv (the two domains weigh the same) and i_p999 joins the guards; a
comparison scores on the terms all its measurements carry, and stored measurements without the i_ terms are measured
again when a stage resumes (grow cache, probes, controls, arms).
The eval chats and the tool-call slice score only the model's own turns (--kld-tokens assistant, default since 12-15):
llama perplexity finds the assistant turns from the chat template (reply, thought, tool calls, end of turn) and skips the
system / user / tool-result tokens, which the model never writes. On the Qwen4 r4 all-Q4_1 arm those were 63% of the
tool slice and 97% of its KLD (tool results KLD 0.55, tool definitions 0.95, the model's turns 0.027), so t_tv measured
mostly how the quantized model predicts the JSON it is given; on the eval chats the user turns were 19% of the tokens
and 55% of the KLD. r4 rescored on assistant tokens: GPTQ vs the plain mix on the tool slice -0.113 [-0.184, -0.045]
of the TV gap -> -0.047 [-0.114, +0.017], on the chats -0.084 -> -0.066 [-0.108, -0.028]; the mix vs the random-order
control on the tool slice -0.159 -> -0.316. The --indep-text slice is plain text and scores every token.
Every measurement also keeps its per-token values (LLAMA_KLD_DUMP of llama perplexity: KLD, TV, same top) and per-prompt
chat values in <work>/tok/<tag>.npz; paired() compares two measurements over the same tokens and prompts with a 64-token
block bootstrap (GPTQ accept log, report). A guard counts as broken only when its paired interval is above zero too.

Measuring (arms, probe, grow, control, build): each model is one llama perplexity process (LLAMA_PPL_JOBS) that loads it
once and runs every KLD text and the chat prompts (models with fewer than one per GPU group get several processes,
the work split by cost; chat references from before 12-11 keep one-slot servers), and the processes run at once on
groups of GPUs that each hold the model (--gpu-groups, auto: as many as fit). One stream under -sm layer works one GPU at a time, so a group of one or two GPUs measures as fast as all four, and
the per-prompt numbers do not depend on the group or the slicing. Mixes are not copied: each arm is cut once into one
GGUF split per decision unit (<scratch>/store/<arm>), and a mix loads as one arm's split set with --shard splits of the
other. Grow measures as many stale candidates per round as there are groups. Arms quantize at once; prep (CPU) runs
beside kldbase/chatbase (GPU).

Usage:
  python v100quant.py run   --src model.gguf --work E:/vq/model --launcher path/to/server-start-X.bat --max-size 24G --max-slowdown 10
           (the default process since 12-07: exact scales, a pick scored on the eval chats + wiki.test.raw, GPTQ on the
           Q4_1 experts, paired comparisons; with --abliterate --harmful H --harmless S also the one-slot refusal
           check. Off switches: --no-exact-scales, --no-gptq, --indep-text none)
  python v100quant.py run   ... --stage alloc        (run one stage; earlier stages must be done)
  python v100quant.py check model.gguf [--devices 4]  (header lint only)
"""

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import shutil
import shlex
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "gguf-py"))
sys.path.insert(0, str(HERE))   # sibling modules (fold, ablate, router_fit) also under python -I
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as QT  # noqa: E402

# V100QUANT_BIN: a folder with a fixed copy of the three exes, so a rebuild of build-v100 during a long run does not mix binaries
BIN = Path(os.environ.get("V100QUANT_BIN") or (REPO / "build-v100" / "bin" / "Release"))
LLAMA = BIN / "llama.exe"
SERVER = BIN / "llama-server.exe"
BENCH = BIN / "llama-bench.exe"
IMATRIX = HERE / "bin" / "llama-imatrix.exe"
ROUTER_DUMP = HERE / "bin" / "llama-router-dump.exe"

BPW = {"iq4_nl": 4.5, "q4_1": 5.0, "q5_0": 5.5, "q5_1": 6.0, "q8_0": 8.5, "f16": 16.0, "f32": 32.0}
# lowest to highest (user 12-05); Q5 only as the --mid tier when no slower (12-07); F32 only if absolutely necessary
ALLOWED = {QT.IQ4_NL, QT.Q4_1, QT.Q5_0, QT.Q5_1, QT.Q8_0, QT.F16, QT.F32}
HIGH = "q8_0"
LOW = "q4_1"   # the default 4-bit type of a mix; IQ4_NL only if measured no slower (user 12-05: no Q4_0)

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


def classify(reader, on_device=None):
    """tiers: keep (left as in source), A (always high), F (float control matrices), units (per layer gateup / down,
    budget-driven). on_device: the set of weights the launcher keeps in device memory (probe_placement), or None (all);
    a weight in host memory costs no VRAM, so it is never a unit and keeps the high type, and so does the rest of its
    unit (gate and up share one type)."""
    keep, tier_a, units, tier_f = [], [], {}, []
    off_device = set()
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
            if on_device is not None and name not in on_device:
                off_device.add(key)
            continue
        tier_a.append(name)
    for key in sorted(off_device):
        tier_a += units.pop(key)["tensors"]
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
                issues.append(f"{t.name}: {t.tensor_type.name} K-quant (slower than the 32-block Q8_0/Q4_1 types on V100)")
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


class FileLock:
    """an exclusive lock file (os.O_EXCL) shared by processes; one older than `stale` seconds is a dead holder's"""
    def __init__(self, path, stale=120.0):
        self.path, self.stale = Path(path), stale

    def __enter__(self):
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale:
                        self.path.unlink()
                        continue
                except OSError:
                    pass
                time.sleep(0.05)

    def __exit__(self, *exc):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


class State:
    """<work>/state.json. Several stage processes may share a work dir: set() re-reads the file under a lock and
    writes back only the keys this process set, so one process never drops another's results."""
    def __init__(self, work):
        self.path = Path(work) / "state.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.mine = set()
        self.lock = threading.RLock()   # measurement and prep threads save results too

    def done(self, stage):
        return stage in self.d

    def set(self, stage, value):
        with self.lock, FileLock(self.path.with_name(self.path.name + ".lock")):
            self.mine.add(stage)
            self.d[stage] = value
            disk = json.loads(self.path.read_text()) if self.path.exists() else {}
            for k, v in disk.items():
                if k not in self.mine:
                    self.d[k] = v       # another process's newer result
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(self.d, indent=1))
            tmp.replace(self.path)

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


# launcher flags that decide where llama.cpp puts the weights: (names, takes a value)
PLACEMENT_FLAGS = [(("-ngl", "--gpu-layers", "--n-gpu-layers"), True), (("-sm", "--split-mode"), True),
                   (("-ts", "--tensor-split"), True), (("-mg", "--main-gpu"), True), (("-dev", "--device"), True),
                   (("-ot", "--override-tensor"), True), (("-ncmoe", "--n-cpu-moe"), True), (("-cmoe", "--cpu-moe"), False),
                   (("-lm", "--load-mode"), True), (("-lzm", "--lazy-mode"), True), (("--no-host",), False)]


def placement_args(flags):
    """the PLACEMENT_FLAGS of a launcher command line, every occurrence in order (-ot may repeat)"""
    out = []
    i = 0
    while i < len(flags):
        for names, val in PLACEMENT_FLAGS:
            if flags[i] in names:
                out += [flags[i]] + ([flags[i + 1].strip('"')] if val and i + 1 < len(flags) else [])
                i += 1 if val else 0
                break
        i += 1
    return out


def probe_placement(args, env, flags, model):
    """{weight name: "host" | "device"} as the launcher loads model: llama fit-params reads the model's metadata with the
    launcher's placement flags and env and allocates nothing, and the loader writes the buffer of each weight
    (LLAMA_TENSOR_PLACEMENT). Host = system memory (CPU, pinned host, lazy reads), so -ot / --n-cpu-moe offloads and
    tables a model keeps on the host (Qwen4's PLE table) count as host without a rule of their own."""
    work = Path(args.work)
    out, lf = work / "placement.tsv", work / "placement.log"
    out.unlink(missing_ok=True)
    lf.unlink(missing_ok=True)
    run([LLAMA, "fit-params", "-m", model, "--fit-print", "on", "-c", "4096", *placement_args(flags)],
        {**common_env(env), "LLAMA_TENSOR_PLACEMENT": str(out)}, None, lf)
    if not out.exists():
        raise RuntimeError(f"placement probe: {LLAMA} wrote no {out.name} (a build without LLAMA_TENSOR_PLACEMENT?), see {lf}")
    where = {}
    for line in out.read_text(encoding="utf-8").splitlines():
        f = line.split("\t")
        if len(f) == 4:
            where[f[0]] = f[2]
    return where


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


def run(cmd, env_extra=None, affinity=None, log_file=None, check=True, cwd=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    cmd = [str(c) for c in cmd]
    if affinity:
        cmd = with_affinity(cmd, affinity)
    log("$ " + (cmd[:300] if isinstance(cmd, str) else " ".join(cmd[:12]) + (" ..." if len(cmd) > 12 else "")))
    with open(log_file, "a", encoding="utf-8") if log_file else open(os.devnull, "w") as lf:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=lf if log_file else subprocess.STDOUT, text=True,
                           encoding="utf-8", errors="replace", cwd=cwd)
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


def _tool(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


def _p(t, d, **kw):
    return {"type": t, "description": d, **kw}


# generic tools for the tool-call sessions (stage tools); a session offers 2-4 of them
TOOLS = [
    _tool("get_weather", "Current weather and a short forecast for a place.",
          {"location": _p("string", "City and country"), "unit": _p("string", "Temperature unit", enum=["celsius", "fahrenheit"])},
          ["location"]),
    _tool("web_search", "Search the web and return the top results with titles, URLs and snippets.",
          {"query": _p("string", "Search query"), "max_results": _p("integer", "Number of results, 1-10")}, ["query"]),
    _tool("fetch_url", "Fetch a web page and return its main text.", {"url": _p("string", "Absolute URL")}, ["url"]),
    _tool("run_python", "Run Python 3 code in a sandbox and return stdout, stderr and the value of the last expression.",
          {"code": _p("string", "The code to run")}, ["code"]),
    _tool("read_file", "Read a text file from the user's project.", {"path": _p("string", "Path relative to the project root")},
          ["path"]),
    _tool("write_file", "Create or overwrite a text file in the user's project.",
          {"path": _p("string", "Path relative to the project root"), "content": _p("string", "Full file content")},
          ["path", "content"]),
    _tool("list_directory", "List the files and folders in a directory of the user's project.",
          {"path": _p("string", "Directory path relative to the project root")}, ["path"]),
    _tool("sql_query", "Run a read-only SQL query against the company's analytics database and return the rows.",
          {"query": _p("string", "SQL SELECT statement"), "limit": _p("integer", "Maximum rows")}, ["query"]),
    _tool("send_email", "Send an email from the user's account.",
          {"to": _p("array", "Recipient addresses", items={"type": "string"}), "subject": _p("string", "Subject line"),
           "body": _p("string", "Plain-text body")}, ["to", "subject", "body"]),
    _tool("create_calendar_event", "Create an event in the user's calendar.",
          {"title": _p("string", "Event title"), "start": _p("string", "ISO 8601 start time"),
           "end": _p("string", "ISO 8601 end time"), "attendees": _p("array", "Attendee emails", items={"type": "string"})},
          ["title", "start", "end"]),
    _tool("get_stock_quote", "Latest price, day change and volume for a stock ticker.",
          {"symbol": _p("string", "Ticker symbol, e.g. MSFT")}, ["symbol"]),
    _tool("convert_currency", "Convert an amount between currencies at today's rate.",
          {"amount": _p("number", "Amount to convert"), "from_currency": _p("string", "ISO 4217 code"),
           "to_currency": _p("string", "ISO 4217 code")}, ["amount", "from_currency", "to_currency"]),
    _tool("search_flights", "Search one-way flights between two airports on a date.",
          {"origin": _p("string", "IATA airport code"), "destination": _p("string", "IATA airport code"),
           "date": _p("string", "YYYY-MM-DD"), "max_stops": _p("integer", "Maximum number of stops")},
          ["origin", "destination", "date"]),
    _tool("get_directions", "Route, distance and travel time between two places.",
          {"origin": _p("string", "Start address or place"), "destination": _p("string", "End address or place"),
           "mode": _p("string", "Travel mode", enum=["driving", "walking", "cycling", "transit"])}, ["origin", "destination"]),
    _tool("calculator", "Evaluate an arithmetic expression exactly.", {"expression": _p("string", "Expression to evaluate")},
          ["expression"]),
    _tool("translate_text", "Translate text into another language.",
          {"text": _p("string", "Text to translate"), "target_language": _p("string", "Target language name")},
          ["text", "target_language"]),
    _tool("search_docs", "Search the documentation of a software library.",
          {"library": _p("string", "Library or framework name"), "query": _p("string", "What to look up")},
          ["library", "query"]),
    _tool("create_ticket", "Open a ticket in the team's issue tracker.",
          {"title": _p("string", "Short summary"), "description": _p("string", "Details"),
           "priority": _p("string", "Priority", enum=["low", "medium", "high", "urgent"])}, ["title", "description"]),
    _tool("get_order_status", "Look up the status and shipping details of a customer order.",
          {"order_id": _p("string", "Order number")}, ["order_id"]),
    _tool("search_contacts", "Find people in the user's address book.", {"name": _p("string", "Full or partial name")},
          ["name"]),
]


class Server:
    def __init__(self, src, env, flags, affinity, port, n_par, ctx_per_slot, log_file, sm=None, extra=(), cwd=None):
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
        self.p = subprocess.Popen(args, env=e, stdout=self.lf, stderr=subprocess.STDOUT, cwd=cwd)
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

    def render(self, messages, add_gen=True, kwargs=None, tools=None):
        body = {"messages": messages, "add_generation_prompt": add_gen}
        if tools:
            body["tools"] = tools
        kw = dict(self.kwargs or {})
        kw.update(kwargs or {})
        if kw:
            body["chat_template_kwargs"] = kw
        return self.post("/apply-template", body)["prompt"]

    def complete(self, prompt, n_predict, temp, seed):
        """the raw completion text, special tokens included: the server writes them only with --special, and a thinking
        template's </think> is one (Qwen4), so its content had none and the reasoning leaked into the user messages and
        the docs (r3: 118 of 169 calibration user turns); /detokenize renders them"""
        r = self.post("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": temp, "top_p": 0.95,
                                      "min_p": 0.05, "seed": seed, "cache_prompt": False, "return_tokens": True})
        toks = r.get("tokens") or []
        if toks and r.get("stop_type") == "eos":   # the end-of-generation token closes the list: the docs never had it
            toks = toks[:-1]
        text = self.post("/detokenize", {"tokens": toks})["content"] if toks else ("" if "tokens" in r else r["content"])
        return text, int(r.get("tokens_evaluated", 0)) + int(r.get("tokens_predicted", 0))

    def chat(self, messages, tools, n_predict, temp, seed):
        """one assistant turn through the server's own chat parser: the message (content, reasoning_content,
        tool_calls) and the tokens of prompt + reply"""
        body = {"messages": messages, "tools": tools, "max_tokens": n_predict, "temperature": temp, "top_p": 0.95,
                "min_p": 0.05, "seed": seed, "cache_prompt": False}
        if self.kwargs:
            body["chat_template_kwargs"] = self.kwargs
        r = self.post("/v1/chat/completions", body)
        u = r.get("usage") or {}
        return r["choices"][0]["message"], int(u.get("prompt_tokens", 0)) + int(u.get("completion_tokens", 0))

    def has_tools(self):
        """the chat template renders tool definitions (a template without tool support drops them)"""
        try:
            return "get_weather" in self.render([{"role": "user", "content": "Hello"}], tools=TOOLS[:1])
        except Exception:
            return False

    def stop(self):
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.p.pid)], capture_output=True)
        self.lf.close()


def strip_think(text):
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def reply_of(prompt, out):
    """the visible reply of a completion: what follows </think>; None when the reply never left an open thought (the
    rendered prompt ends inside <think>, or the output opened one, and no </think> came before the token limit)"""
    if "</think>" in out:
        return out.split("</think>", 1)[1].strip()
    return None if prompt.rstrip().endswith("<think>") or "<think>" in out else out.strip()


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
    prompt = srv.render(ask)
    q, n0 = srv.complete(prompt, 1024, 1.0, seed)
    return (reply_of(prompt, q) or "").strip().strip('"'), n0


def gen_conversation(srv, rng, seed):
    q, n0 = gen_user_message(srv, rng, seed)
    if len(q) < 8:
        return "", 0
    msgs = [{"role": "user", "content": q}]
    if rng.random() < 0.3:
        msgs.insert(0, {"role": "system", "content": "You are a helpful, precise assistant."})
    turns = 1 + (rng.random() < 0.45)
    total, doc = 0, ""
    for turn in range(turns):
        prompt = srv.render(msgs)
        out, n = srv.complete(prompt, 1536 if turn == 0 else 1024, 0.8, seed + 7919 * (turn + 1))
        total = n   # the file keeps only the last turn's prompt + reply (earlier turns and the user-message request
        doc = prompt + out   # used to be added too: eval.txt held ~60% of --eval-tokens)
        rep = reply_of(prompt, out)
        if rep is None:   # cut inside the thought: no reply to follow up on
            break
        msgs.append({"role": "assistant", "content": rep})
        msgs.append({"role": "user", "content": rng.choice(FOLLOWUPS)})
    return doc, total


TOOL_SIM = ("You play software tools so an AI assistant can be tested. Given a tool, its description and the arguments "
            "of one call, reply with exactly what the tool would return: realistic, specific, concise (JSON unless the tool "
            "returns text; an error object when the call is invalid). Output only the result.")


def gen_tool_conversation(srv, rng, seed):
    """one tool-call session (stage tools): a user turn that needs some of 2-4 tools, the model's turns through the
    server's chat parser (up to two rounds of calls, each answered by results the model writes as the tool), rendered
    whole by the chat template with the tool definitions; a session that still calls tools after two rounds ends on
    the results of its third. -> (doc, tokens, calls)"""
    tools = rng.sample(TOOLS, rng.randint(2, 4))
    spec = "; ".join(f"{t['function']['name']} ({t['function']['description']})" for t in tools)
    ask = [{"role": "system", "content": "You write realistic messages from users of an AI assistant. Output only the message."},
           {"role": "user", "content": f"The assistant can call these tools: {spec}. Write one realistic user message to it, "
                                       f"loosely about {rng.choice(TOPICS)}, that needs at least one of the tools to answer "
                                       f"well. Vary length and style. Output only the user's message."}]
    prompt = srv.render(ask)
    q, _ = srv.complete(prompt, 1024, 1.0, seed)
    q = (reply_of(prompt, q) or "").strip().strip('"')
    if len(q) < 8:
        return "", 0, 0
    msgs = [{"role": "user", "content": q}]
    if rng.random() < 0.3:
        msgs.insert(0, {"role": "system", "content": "You are a helpful assistant. Use the tools when they help."})
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    total, calls = 0, 0
    for rnd in range(3):
        m, total = srv.chat(msgs, tools, 1536 if rnd == 0 else 1024, 0.8, seed + 7919 * (rnd + 1))
        tc = m.get("tool_calls") or []
        a = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            a["reasoning_content"] = m["reasoning_content"]
        if tc:
            a["tool_calls"] = tc
        msgs.append(a)
        if not tc:
            break
        for j, c in enumerate(tc):   # every call gets a result: a chat may not end on an assistant turn with calls
            f = c.get("function") or {}
            d = by_name.get(f.get("name"), {"description": "unknown tool"})
            sim = [{"role": "system", "content": TOOL_SIM},
                   {"role": "user", "content": f"Tool: {f.get('name')}\nDescription: {d['description']}\n"
                                               f"Arguments: {f.get('arguments')}"}]
            sp = srv.render(sim)
            out, _ = srv.complete(sp, 1024, 0.7, seed + 104729 * (rnd + 1) + j)
            res = reply_of(sp, out)
            if res is None or j >= 4:   # the result never left the thought, or a long fan-out: a tool timeout
                res = '{"error": "timeout", "message": "the tool did not answer in time"}'
            msgs.append({"role": "tool", "tool_call_id": c.get("id", f"call_{rnd}_{j}"), "content": res})
            calls += 1
    return srv.render(msgs, add_gen=False, tools=tools), total, calls


def gen_docs(srv, n_par, out, target, seed0, fn, label):
    """write fn(srv, rng, seed) documents to out until ~target tokens; -> (tokens, docs, calls)"""
    total, docs, calls, failed = 0, 0, 0, 0
    with open(out, "w", encoding="utf-8", newline="\n") as f, cf.ThreadPoolExecutor(n_par) as ex:
        seeds = iter(range(seed0, seed0 + 10_000_000, 13))
        futs = set()
        while total < target:
            while len(futs) < n_par * 2:
                s = next(seeds)
                futs.add(ex.submit(fn, srv, random.Random(s), s))
            done, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for d in done:
                try:
                    doc, n, *more = d.result()
                except urllib.error.HTTPError as e:   # one bad request (the server refused a rendering): skip the document
                    failed += 1
                    if failed <= 3:
                        log(f"{label}: a document failed ({e.code}: {e.read()[:200]!r}), skipped")
                    if failed > max(20, docs):
                        raise RuntimeError(f"{label}: {failed} documents failed, {docs} written") from e
                    continue
                if doc:
                    f.write(doc + "\n")
                    total += n
                    docs += 1
                    calls += more[0] if more else 0
                    if docs % 50 == 0:
                        log(f"{label}: {docs} docs, ~{total} tokens")
        for d in futs:
            d.cancel()
    log(f"{label}: {docs} docs, ~{total} tokens" + (f", {calls} tool calls" if calls else "") + f" -> {out}")
    return total, docs, calls


def calib_file(st):
    """the calibration text: the chats, plus the tool-call sessions once the tools stage made them"""
    return (st.d.get("tools") or {}).get("calib_mixed") or st["gen_calib"]["file"]


def stage_tools(args, st, env, flags, affinity):
    """tool-call sessions for calibration (appended to the chats: router-dump spreads its chunks over the whole file,
    imatrix reads all of it) and a held-out tool-call slice with its KLD base (the t_ terms)"""
    work = Path(args.work)
    res = dict(st.d.get("tools_partial") or {})
    need = [(sp, n, s0) for sp, n, s0 in (("calib", args.tool_calib_tokens, 500000), ("eval", args.tool_eval_tokens, 700000))
            if n > 0 and sp not in res]
    with GpuLock("v100quant-tools", not args.no_lock):
        if need:
            srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 8192, work / "server-tools.log")
            try:
                srv.wait()
                if not srv.has_tools():
                    log("tools: the chat template renders no tool definitions, skipped")
                    st.set("tools", {"skipped": "the chat template has no tool support"})
                    return
                log("server ready, generating tool-call sessions")
                for sp, target, seed0 in need:
                    out = work / f"{sp}-tool.txt"
                    total, docs, calls = gen_docs(srv, args.parallel, out, target, seed0, gen_tool_conversation, f"{sp}-tool")
                    res[sp] = {"file": str(out), "tokens": total, "docs": docs, "calls": calls}
                    st.set("tools_partial", res)
            finally:
                srv.stop()
        if "eval" in res and "base" not in res:
            base = Path(args.scratch or args.work) / "kld-base-tool.bin"
            run(ppl_args(args.src, args.kld_ctx, ["-f", res["eval"]["file"], "--parse-special", "--kl-divergence-base", base]),
                common_env(env), None, work / "toolbase.log")
            res["base"] = str(base)
    if "calib" in res:
        mixed = work / "calib-mixed.txt"
        with open(mixed, "w", encoding="utf-8", newline="\n") as f:
            for part in (st["gen_calib"]["file"], res["calib"]["file"]):
                f.write(Path(part).read_text(encoding="utf-8"))
        res["calib_mixed"] = str(mixed)
    st.set("tools", res)
    if st.done("imatrix") and "calib" in res:
        log("tools: the imatrix predates the tool-call sessions and stays as it is (--stage imatrix --redo to include them)")
    if tool_on(args, st) and st.done("arms"):
        backfill_slice(args, st, env, "tool")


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
                with open(out, "w", encoding="utf-8", newline="\n") as f, cf.ThreadPoolExecutor(args.parallel) as ex:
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
        run([IMATRIX, "-m", args.src, "-f", calib_file(st), "-o", out, "-c", "2048", "-b", "2048", "-ub", "2048",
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


def stage_indepbase(args, st, env, flags, affinity):
    """source-model logits over --indep-chunks chunks of --indep-text (human-written, another domain than the
    self-generated eval chats); then the arms measured before it get the i_ terms, so their scores keep one term set"""
    work = Path(args.work)
    base = Path(args.scratch or args.work) / "kld-base-indep.bin"
    lf = work / "indepbase.log"
    lf.unlink(missing_ok=True)
    with GpuLock("v100quant-indepbase", not args.no_lock):
        run(ppl_args(args.src, args.kld_ctx, ["-f", args.indep_text, "--chunks", str(args.indep_chunks),
                                              "--kl-divergence-base", base]), common_env(env), None, lf)
    m = re.findall(r"calculating perplexity over (\d+) chunks", lf.read_text(encoding="utf-8", errors="replace"))
    n = int(m[-1]) if m else args.indep_chunks
    st.set("indepbase", {"file": str(base), "text": str(Path(args.indep_text).resolve()), "chunks_req": args.indep_chunks,
                         "chunks": n, "tokens": n * (args.kld_ctx // 2 - 1)})
    log(f"indepbase: {n} chunks of {Path(args.indep_text).name} ({n * (args.kld_ctx // 2 - 1)} scored tokens), "
        f"{base.stat().st_size / 1e9:.1f} GB")
    if st.done("arms"):
        backfill_slice(args, st, env, "indep")


def backfill_slice(args, st, env, part):
    """add the i_ (part "indep") or t_ (part "tool") terms and their per-token arrays to the arms measured before that
    base existed"""
    ar = st["arms"]
    lacks = {"indep": lambda k: indep_on(args, st) and k.get("i_id") != indep_id(st["indepbase"]),
             "tool": lambda k: tool_on(args, st) and k.get("t_id") != tool_id(st["tools"])}[part]
    # an arm that scored other tokens of the chat texts is measured whole again by stage arms, not backfilled
    todo = [t for t, r in ar["arms"].items() if lacks(r["kld"]) and kld_tokens_of(r["kld"]) == args.kld_tokens]
    if not todo:
        return
    with GpuLock(f"v100quant-{part}base", not args.no_lock):
        ks = measure_many(args, st, env, [(ar["arms"][t]["file"], f"{t}-backfill-{part}") for t in todo], what=(part,))
    for t, k in zip(todo, ks):
        kk = ar["arms"][t]["kld"]
        tok = k.pop("tok", None)
        kk.update(k)
        if tok and kk.get("tok") and Path(kk["tok"]).exists():   # one npz per measurement: merge the i_ arrays in
            with np.load(kk["tok"]) as z0, np.load(tok) as z1:
                z = {n: z0[n] for n in z0.files}
                z.update({n: z1[n] for n in z1.files})
            np.savez(kk["tok"], **z)
            Path(tok).unlink(missing_ok=True)
        elif tok:   # measured before per-token dumps: the slice's arrays alone (paired then compares its terms only)
            kk["tok"] = tok
        log(f"{part}base: arm {t} {kld_str(kk)}")
    st.set("arms", ar)


def first_token_probs(srv, prompts, n_par, n_probs=64):
    """top-n_probs log-probabilities of the first generated token for each rendered prompt"""
    def one(p):
        r = srv.post("/completion", {"prompt": p, "n_predict": 1, "temperature": 0, "n_probs": n_probs, "cache_prompt": False})
        cp = r.get("completion_probabilities") or []
        return {e["id"]: e["logprob"] for e in cp[0].get("top_logprobs", [])} if cp else {}
    with cf.ThreadPoolExecutor(n_par) as pool:
        return list(pool.map(one, prompts))


def chat_kl_each(ref, probs):
    """per prompt: first-token KL(ref || probs) over ref's top tokens (tokens missing from probs get its smallest
    logprob; NaN where ref is empty) and whether the top token changed"""
    kls, flips = [], []
    for pb, pt in zip(ref, probs):
        if not pb:
            kls.append(float("nan"))
            flips.append(False)
            continue
        floor = min(pt.values()) if pt else -30.0
        lb = np.array(list(pb.values()))
        lt = np.array([pt.get(k, floor) for k in pb])
        p, q = np.exp(lb - lb.max()), np.exp(lt - lt.max())
        p, q = p / p.sum(), q / q.sum()
        kls.append(float(np.sum(p * (np.log(p) - np.log(q)))))
        flips.append(max(pb, key=pb.get) != (max(pt, key=pt.get) if pt else None))
    return np.array(kls), np.array(flips)


def chat_kl(ref, probs):
    """mean first-token KL over the prompts, and how many prompts change their top token"""
    kls, flips = chat_kl_each(ref, probs)
    return float(np.nanmean(kls)), int(flips.sum())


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
            # the launcher's split mode (as gen): only the reference below needs -sm layer
            srv = Server(args.src, env, flags, affinity, args.port, args.parallel, 4096, work / "server.log")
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
        probs = chat_probs_ppl(args, env, args.src, prompts)
    f.write_text(json.dumps({"prompts": prompts, "probs": [{str(k): v for k, v in d.items()} for d in probs]}),
                 encoding="utf-8")
    log(f"chatbase: {len(prompts)} user turns -> {f}")
    st.set("chatbase", {"file": str(f), "n": len(prompts), "via": "ppl"})


class GpuOOM(RuntimeError):
    pass


OOM_RE = re.compile(r"out of memory|cudaMalloc failed|failed to allocate|unable to allocate", re.I)


def oom_in(log_file, start=0):
    """did the run that wrote log_file from byte `start` on run out of memory"""
    try:
        with open(log_file, "rb") as f:
            f.seek(start)
            return bool(OOM_RE.search(f.read().decode("utf-8", "replace")))
    except OSError:
        return False


def chat_probs(args, model, prompts, log_file, devs=None, port=None):
    """first-token distributions of model on prompts from a one-slot server, one request at a time (chat references
    from before 12-11; newer ones come from llama perplexity, chat_probs_ppl). With several slots
    a prompt's logits depend on what it is batched with: two 8-slot passes over one Q4_1 file gave chat KL 0.00369 and
    0.00389 (~10% of the Q8_0..Q4_1 gap, enough to reorder growth candidates); one slot is bit-identical run to run.
    devs: CUDA_VISIBLE_DEVICES of the server (default the launcher's); model: a path or a split set (model_cli)."""
    env, flags, affinity = args.launch
    path, menv = model_cli(model)
    e = {**env, **menv, **({"CUDA_VISIBLE_DEVICES": devs} if devs else {})}
    log_file = Path(log_file)
    start = log_file.stat().st_size if log_file.exists() else 0
    srv = Server(path, e, flags, affinity, port or args.port, 1, 4096, log_file, sm="layer")
    try:
        try:
            srv.wait()
        except RuntimeError:
            if oom_in(log_file, start):
                raise GpuOOM(f"chat server out of GPU memory on {devs}")
            raise
        return first_token_probs(srv, prompts, 1)
    finally:
        srv.stop()
        time.sleep(3)


PPL_JOB_RE = re.compile(r"^ppl_job (\d+) begin: .*?^ppl_job \1 end$", re.M | re.S)


def ppl_jobs(args, env, model, tasks, devs, log_file, tag):
    """one llama perplexity process on devs that loads model once and runs tasks in order (LLAMA_PPL_JOBS):
    ("kld", base, dump[, tokens]) -> the log of that KLD run (tokens "assistant": the assistant turns only),
    ("chat", prompts) -> first-token distributions [{id: logprob}] of the prompts, one prompt at a time (so a prompt's
    values do not depend on the others or on the slicing)"""
    work = Path(args.work)
    jf = work / f"{tag}.jobs.txt"
    lines, files = [], []
    for i, t in enumerate(tasks):
        if t[0] == "kld":
            lines.append(f"kld\t{t[1]}\t{t[2]}" + (f"\t{t[3]}" if len(t) > 3 and t[3] != "all" else ""))
            files.append(None)
        else:
            pf, of = work / f"{tag}.chat{i}.json", work / f"{tag}.chat{i}.out.json"
            pf.write_text(json.dumps(t[1]), encoding="utf-8")
            of.unlink(missing_ok=True)
            lines.append(f"chat\t{pf}\t{of}\t64")
            files.append((pf, of))
    jf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path, menv = model_cli(model)
    log_file = Path(log_file)
    log_file.unlink(missing_ok=True)
    try:
        out = run(ppl_args(path, args.kld_ctx, []),
                  {**common_env(env), **menv, "CUDA_VISIBLE_DEVICES": devs, "LLAMA_PPL_JOBS": str(jf)}, None, log_file)
    except RuntimeError:
        if oom_in(log_file):
            raise GpuOOM(f"perplexity jobs {tag} on {devs}")
        raise
    secs = {int(m.group(1)): m.group(0) for m in PPL_JOB_RE.finditer(out)}
    res = []
    for i, t in enumerate(tasks):
        if i not in secs:
            raise RuntimeError(f"perplexity jobs {tag}: no output for job {i} ({t[0]}) in {log_file}")
        if t[0] == "kld":
            res.append(secs[i])
        else:
            pf, of = files[i]
            res.append([{int(k): float(v) for k, v in x} for x in json.loads(of.read_text(encoding="utf-8"))])
            pf.unlink(missing_ok=True)
            of.unlink(missing_ok=True)
    jf.unlink(missing_ok=True)
    return res


def chat_probs_ppl(args, env, model, prompts):
    """first-token distributions of model on prompts from llama perplexity, one slice per GPU group that holds it"""
    nb = model_bytes(model)
    n = len(gpu_groups(args, env, nb))
    step = -(-len(prompts) // n)
    work = Path(args.work)
    jobs = [lambda devs, slot, j=j: ppl_jobs(args, env, model, [("chat", prompts[j * step:(j + 1) * step])], devs,
                                             work / f"chat-ppl-{slot}.log", f"chat-ppl-{j}")[0]
            for j in range(n) if prompts[j * step:(j + 1) * step]]
    return [p for part in gpu_map(args, env, jobs, nb) for p in part]


def base_chunks(base):
    """chunks in a llama perplexity KLD base ("_logits_", u32 n_ctx, i32 n_vocab, i32 n_chunk, ...)"""
    with open(base, "rb") as f:
        magic, _, _, n_chunk = struct.unpack("<8sIii", f.read(20))
    return n_chunk if magic == b"_logits_" else 0


KLD_CHUNK_S = 1.75      # Qwen4-35B-A3B on 2 V100s: one 2048-token KLD chunk
CHAT_CHAR_S = 1.2e-4    # and one prompt character (89 s for the 741k characters of 512 chat prompts)


def split_tasks(texts, prompts, n):
    """the KLD texts [(part, base, suffix)] and the chat prompts cut into at most n lists of about equal cost, one per
    process: whole texts by chunk count (largest first, to the cheapest list), then the prompts in contiguous slices
    that fill each list up to the mean. Entries ("kld", part, base, suffix) and ("chat", lo, hi)."""
    cost, plan = [0.0] * n, [[] for _ in range(n)]
    for part, base, suffix in sorted(texts, key=lambda t: -base_chunks(t[1])):
        k = min(range(n), key=cost.__getitem__)
        plan[k].append(("kld", part, base, suffix))
        cost[k] += base_chunks(base) * KLD_CHUNK_S
    pc = [len(x) * CHAT_CHAR_S for x in prompts]
    target = (sum(cost) + sum(pc)) / n
    order = sorted(range(n), key=cost.__getitem__)
    lo = 0
    for r, k in enumerate(order):
        hi = len(prompts) if r == n - 1 else lo   # the costliest list takes the rest
        while hi < len(prompts) and cost[k] + pc[hi] / 2 <= target:
            cost[k] += pc[hi]
            hi += 1
        if hi > lo:
            plan[k].append(("chat", lo, hi))
        lo = hi
    return [x for x in plan if x]


KLD_KEYS = {"mean": r"Mean\s+KLD:\s+([-\d.e]+)", "p99": r"99\.0%\s+KLD:\s+([-\d.e]+)", "p999": r"99\.9%\s+KLD:\s+([-\d.e]+)",
            "max": r"Maximum KLD:\s+([-\d.e]+)", "same_top": r"Same top p:\s+([\d.]+)", "tv": r"Mean\s+TV:\s+([-\d.e]+)"}
KLD_OPTIONAL = {"tv"}   # printed by llama perplexity since 12-06
KLD_SHOW = (("mean", "mean", 5), ("tv", "TV", 5), ("p999", "p99.9", 4), ("chat", "chat", 5), ("i_mean", "indep mean", 5),
            ("i_tv", "indep TV", 5), ("t_mean", "tool mean", 5), ("t_tv", "tool TV", 5))


def kld_str(k):
    """'mean 0.03903 TV 0.08120 p99.9 2.0610 chat 0.02016' for the terms a KLD dict carries"""
    return " ".join(f"{n} {k[s]:.{d}f}" for s, n, d in KLD_SHOW if s in k)


def parse_kld(lf, tag):
    text = Path(lf).read_text(encoding="utf-8", errors="replace")
    if re.search(r"(Mean\s+KLD|Mean\s+TV|99\.[09]%\s+KLD|Maximum KLD|Same top p):\s+[-+]?(nan|inf)", text, re.I):
        # a file that overflows (F16 activations, q8_1 input rounding) or is broken must not enter a score
        raise RuntimeError(f"KLD {tag}: non-finite values (nan/inf) in {lf}")
    res = {}
    for k, pat in KLD_KEYS.items():
        m = re.findall(pat, text)
        if not m:
            if k in KLD_OPTIONAL:
                continue
            raise RuntimeError(f"no '{k}' in {lf}")
        res[k] = float(m[-1])
    log(f"KLD {tag}: {kld_str(res)} same-top {res['same_top']:.2f}%")
    return res


SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def model_cli(model):
    """the -m path and extra env of a model to measure: a GGUF path, or a split set (main split, [shard paths]) whose
    shards replace the main set's splits of the same file name (llama-model-loader, --shard / LLAMA_ARG_SHARD)"""
    if isinstance(model, (str, Path)):
        return str(model), {}
    main, shards = model
    return str(main), ({"LLAMA_ARG_SHARD": ",".join(str(x) for x in shards)} if shards else {})


def model_bytes(model):
    """file bytes of a model; a split set counts its main set with the shards swapped in"""
    if isinstance(model, (str, Path)):
        return Path(model).stat().st_size
    main, shards = Path(model[0]), {Path(x).name: Path(x) for x in model[1]}
    m = SPLIT_RE.match(main.name)
    n = int(m.group(3))
    names = [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    return sum((shards.get(x) or main.with_name(x)).stat().st_size for x in names)


GPU_BYTES = 32e9     # what one V100 32 GB holds after the CUDA context
GPU_FIXED = 2.5e9    # per GPU: compute buffers + KV of the KLD and chat runs; once more for the output logits


def gpu_devices(env):
    return [d.strip() for d in env.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",") if d.strip()]


def gpu_groups(args, env, nbytes):
    """the launcher's GPUs cut into equal groups that each hold a model of nbytes, as many as possible (--gpu-groups
    auto) or at most --gpu-groups N; sizes that ran out of memory before (gpu_nofit) are skipped"""
    devs = gpu_devices(env)
    want = str(getattr(args, "gpu_groups", "1"))
    nofit = getattr(args, "gpu_nofit", {})
    for n in sorted((d for d in range(1, len(devs) + 1) if len(devs) % d == 0), reverse=True):
        k = len(devs) // n
        ok = nbytes < nofit.get(k, float("inf"))
        if want == "auto":
            ok = ok and nbytes * 1.03 + GPU_FIXED * (k + 1) <= k * GPU_BYTES
        else:
            ok = ok and n <= int(want)
        if ok:
            return [",".join(devs[i * k:(i + 1) * k]) for i in range(n)]
    return [",".join(devs)]


def gpu_map(args, env, jobs, nbytes):
    """run jobs [fn(devs, slot) -> result] at once on GPU groups that each hold nbytes, one job per group at a time, in
    list order; results in job order. Jobs that run out of memory (GpuOOM) run again on fewer, larger groups, and that
    group size is not used again for models this large."""
    results, todo = [None] * len(jobs), list(range(len(jobs)))
    if not hasattr(args, "gpu_nofit"):
        args.gpu_nofit = {}
    while todo:
        groups = gpu_groups(args, env, nbytes)
        queue, lock, failed, errors = list(todo), threading.Lock(), [], []

        def worker(slot):
            while True:
                with lock:
                    if not queue or errors:
                        return
                    j = queue.pop(0)
                try:
                    results[j] = jobs[j](groups[slot], slot)
                except GpuOOM as ex:
                    log(f"out of GPU memory on {groups[slot]}: {ex}")
                    with lock:
                        failed.append(j)
                except BaseException as ex:   # noqa: B036 - re-raised in the caller's thread
                    with lock:
                        errors.append(ex)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(groups))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        if failed:
            k = len(groups[0].split(","))
            if len(groups) == 1:
                raise RuntimeError(f"out of GPU memory on all GPUs ({groups[0]})")
            args.gpu_nofit[k] = min(args.gpu_nofit.get(k, float("inf")), nbytes)
            log(f"{len(failed)} jobs ran out of memory on {k}-GPU groups; running them on larger groups")
        todo = sorted(failed)
    return results


def indep_on(args, st):
    """--indep-text given and its KLD base built: every measurement adds the i_ terms"""
    return bool(getattr(args, "indep_text", None)) and st.done("indepbase")


def indep_id(ib):
    """which indep base a measurement's i_ terms came from (text and chunk count)"""
    return f"{Path(ib['text']).name}:{ib['chunks']}"


def tool_on(args, st):
    """the tools stage built the tool-call slice and --tool-eval-tokens is not 0: every measurement adds the t_ terms"""
    return getattr(args, "tool_eval_tokens", 0) > 0 and bool((st.d.get("tools") or {}).get("base"))


def tool_id(tb):
    """which tool-call slice a measurement's t_ terms came from"""
    return f"{Path(tb['eval']['file']).name}:{tb['eval']['tokens']}"


CHAT_PARTS = ("ppl", "tool")   # the KLD texts rendered with the chat template: --kld-tokens applies to them


def kld_tokens_of(k):
    """which tokens of the chat texts a measurement scored (measurements from before 12-15 scored all)"""
    return (k or {}).get("kld_tokens", "all")


def lacks_slices(args, st, k):
    """a stored measurement without the i_ / t_ terms of the current indep base / tool-call slice (taken before it
    existed, or against another text), or one that scored other tokens of the chat texts (--kld-tokens): measure it
    again, or scores mix term sets"""
    k = k or {}
    return (indep_on(args, st) and k.get("i_id") != indep_id(st["indepbase"])) or \
        (tool_on(args, st) and k.get("t_id") != tool_id(st["tools"])) or \
        kld_tokens_of(k) != getattr(args, "kld_tokens", "all")


def measure_many(args, st, env, items, on_done=None, what=("ppl", "chat", "indep", "tool")):
    """KLD (+ chat term, + the --indep-text and tool-call terms) of several models at once: items [(model, tag)] ->
    results in item order; on_done(i, result) is called (under a lock) as each one completes, to save partial state.
    Each model is measured by one llama perplexity process that loads it once and runs its KLD texts (the eval chats,
    the --indep-text slice as i_ terms, the tool-call slice as t_ terms) and, when the chat reference came from llama
    perplexity too, its chat prompts; with fewer models than GPU groups each model gets the groups' share of
    processes, the work split by cost. A chat reference from llama-server (older runs) keeps one-slot servers for the
    chat term. gpu_map runs the processes on groups that hold the largest item. what: the parts to measure
    (backfill_slice measures one slice)."""
    work = Path(args.work)
    cb = st.d.get("chatbase") or {}
    prompts, ref = [], []
    if cb.get("n") and "chat" in what:
        d = json.loads(Path(cb["file"]).read_text(encoding="utf-8"))
        prompts, ref = d["prompts"], [{int(k): v for k, v in x.items()} for x in d["probs"]]
    chat_ppl = cb.get("via") == "ppl"
    toks = getattr(args, "kld_tokens", "all")
    ib = st["indepbase"] if "indep" in what and indep_on(args, st) else None
    tb = st["tools"] if "tool" in what and tool_on(args, st) else None
    texts = [(part, base, suffix) for part, base, suffix in
             (("ppl", st["kldbase"]["file"] if "ppl" in what else None, ""), ("indep", ib and ib["file"], ".indep"),
              ("tool", tb and tb["base"], ".tool")) if base]
    nbytes = max(model_bytes(m) for m, _ in items)
    n_groups = len(gpu_groups(args, env, nbytes))
    n_proc = max(1, n_groups // len(items))
    plan = split_tasks(texts, prompts if chat_ppl else [], n_proc)
    n_srv = 0 if chat_ppl else min((n_groups if len(items) < n_groups else 1) if prompts else 0, len(prompts))
    step = -(-len(prompts) // max(n_srv, 1))
    parts = [{} for _ in items]
    n_chat = sum(e[0] == "chat" for x in plan for e in x) if chat_ppl else n_srv
    left = [len(texts) + n_chat for _ in items]
    out = [None] * len(items)
    lock = threading.Lock()
    tokdir = work / "tok"
    tokdir.mkdir(exist_ok=True)

    def finish(i, key, value):
        with lock:
            parts[i][key] = value
            left[i] -= 1
            if left[i]:
                return
            res, arrays = {}, {}
            for part, pre in (("ppl", ""), ("indep", "i_"), ("tool", "t_")):
                if part in parts[i]:
                    r, a = parts[i][part]
                    res.update({pre + k: v for k, v in r.items()})
                    arrays = None if a is None or arrays is None else {**arrays, **{pre + k: v for k, v in a.items()}}
            if "indep" in parts[i]:
                res["i_id"] = indep_id(ib)
            if "tool" in parts[i]:
                res["t_id"] = tool_id(tb)
            if any(p in parts[i] for p in CHAT_PARTS):
                res["kld_tokens"] = toks
            if n_chat:
                chat = [p for k in sorted(k for k in parts[i] if isinstance(k, tuple)) for p in parts[i][k]]
                kls, flips = chat_kl_each(ref, chat)
                m, nf = float(np.nanmean(kls)), int(flips.sum())
                log(f"chat {items[i][1]}: first-token KL {m:.5f}, top token changed on {nf}/{len(ref)}")
                res.update({"chat": m, "chat_flips": nf})
                if arrays is not None:
                    arrays.update({"chat_kl": kls, "chat_flip": flips})
            if arrays:   # per-token / per-prompt values for paired comparisons (paired)
                f = tokdir / f"{items[i][1]}.npz"
                np.savez(f, **arrays)
                res["tok"] = str(f)
            out[i] = res
            if on_done:
                on_done(i, res)

    def proc_job(i, entries, pn):
        model, tag = items[i]

        def job(devs, slot):
            tasks = []
            for e in entries:
                if e[0] == "kld":
                    dump = tokdir / f"{tag}{e[3]}.kldtok"
                    dump.unlink(missing_ok=True)
                    tasks.append(("kld", e[2], dump, toks if e[1] in CHAT_PARTS else "all"))
                else:
                    tasks.append(("chat", prompts[e[1]:e[2]]))
            res = ppl_jobs(args, env, model, tasks, devs, work / f"kld-{tag}.p{pn}.log", f"{tag}.p{pn}")
            for e, t, r in zip(entries, tasks, res):
                if e[0] == "kld":
                    lf = work / f"kld-{tag}{e[3]}.log"
                    lf.write_text(r, encoding="utf-8")
                    arrays = read_kldtok(t[2])
                    t[2].unlink(missing_ok=True)
                    finish(i, e[1], (parse_kld(lf, tag + e[3]), arrays))
                else:
                    finish(i, ("chat", e[1]), r)
        return job

    def srv_job(i, j):
        def job(devs, slot):
            finish(i, ("chat", j * step), chat_probs(args, items[i][0], prompts[j * step:(j + 1) * step],
                                                    work / f"chat-server-{slot}.log", devs, args.port + slot))
        return job

    jobs = []
    for i in range(len(items)):
        jobs += [proc_job(i, x, pn) for pn, x in enumerate(plan)]
        jobs += [srv_job(i, j) for j in range(n_srv)]
    if len(items) > 1 or n_groups > 1:
        log(f"measuring {len(items)} models: {len(jobs)} jobs on {n_groups} GPU groups")
    gpu_map(args, env, jobs, nbytes)
    return out


def read_kldtok(path):
    """per-token values llama perplexity wrote under LLAMA_KLD_DUMP ({"kld", "tv", "same"}), or None (older build)"""
    path = Path(path)
    if not path.exists():
        return None
    raw = path.read_bytes()
    if raw[:8] != b"_kldtok_":
        return None
    n = int(np.frombuffer(raw[8:12], np.int32)[0])
    o = 12
    kld_ = np.frombuffer(raw[o:o + 4 * n], np.float32).copy()
    tv = np.frombuffer(raw[o + 4 * n:o + 8 * n], np.float32).copy()
    same = np.frombuffer(raw[o + 8 * n:o + 9 * n], np.uint8).astype(bool)
    return {"kld": kld_, "tv": tv, "same": same}


def load_tok(k):
    """the per-token / per-prompt arrays of a measurement (its "tok" file), or None (measured before 12-06)"""
    p = k.get("tok") if k else None
    if not p or not Path(p).exists():
        return None
    z = np.load(p)
    return {n: z[n] for n in z.files}


TOKEN_STATS = {"mean": ("kld", lambda x: x.mean(-1)), "tv": ("tv", lambda x: x.mean(-1)),
               "p99": ("kld", lambda x: np.quantile(x, 0.99, axis=-1)), "p999": ("kld", lambda x: np.quantile(x, 0.999, axis=-1)),
               "max": ("kld", lambda x: x.max(-1))}
TOKEN_STATS.update({p + k: (p + c, f) for p in ("i_", "t_") for k, (c, f) in list(TOKEN_STATS.items())})   # slice terms


def paired(a, b, hi, lo, keys, n_boot=2000, block=64, seed=0):
    """paired comparison of two measurements over the same eval tokens and chat prompts: {term: (a - b, low, high)} as
    fractions of the term's hi..lo gap with a 95% bootstrap interval (64-token moving blocks for the text terms, prompts
    for chat, the same over the --indep-text tokens for the i_ terms), plus "score" over the score terms among keys (the
    two texts' resamples are independent, so their average is resampled draw by draw). None when either lacks per-token
    values."""
    ta, tb = load_tok(a), load_tok(b)
    if ta is None or tb is None:
        return None
    rng = np.random.default_rng(seed)

    def block_ix(n):
        starts = rng.integers(0, max(n - block, 0) + 1, size=(n_boot, max(1, n // block)))
        return (starts[:, :, None] + np.arange(min(block, n))[None, None, :]).reshape(n_boot, -1)

    def both(col):   # the column in both measurements, same length, not empty
        return all(col in t for t in (ta, tb)) and ta[col].shape == tb[col].shape and ta[col].size > 0
    has_txt, has_chat, has_ind = both("kld"), both("chat_kl"), both("i_kld")   # an arm backfilled with i_ only: no kld
    has_tool = both("t_kld")
    if not (has_txt or has_ind or has_tool):
        return None
    tix = block_ix(ta["kld"].size) if has_txt else None
    pix = rng.integers(0, ta["chat_kl"].size, size=(n_boot, ta["chat_kl"].size)) if has_chat else None
    iix = block_ix(ta["i_kld"].size) if has_ind else None   # drawn after the others: older comparisons do not move
    tlx = block_ix(ta["t_kld"].size) if has_tool else None   # likewise
    out, boots = {}, {}
    for key in keys:
        if key not in hi or key not in lo or (key == "chat" and not has_chat) or (key != "chat" and key not in TOKEN_STATS) \
                or (key != "chat" and not {"i_": has_ind, "t_": has_tool}.get(key[:2], has_txt)):
            continue
        g = max(lo[key] - hi[key], 1e-12)
        if key == "chat":
            stat = lambda t, ix: np.nanmean(t["chat_kl"] if ix is None else t["chat_kl"][ix], axis=-1)
            ix = pix
        else:
            col, f = TOKEN_STATS[key]
            stat = lambda t, ix, col=col, f=f: f(t[col] if ix is None else t[col][ix])
            ix = {"i_": iix, "t_": tlx}.get(key[:2], tix)
        d = float(stat(ta, None) - stat(tb, None)) / g
        db = (stat(ta, ix) - stat(tb, ix)) / g
        boots[key] = db
        out[key] = (d, float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5)))
    sk = [k for k in score_keys(a, b, hi, lo) if k in boots]
    if sk:
        db = sum(boots[k] for k in sk) / len(sk)
        out["score"] = (sum(out[k][0] for k in sk) / len(sk), float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5)))
    return out


def paired_str(pc):
    return ", ".join(f"{k} {d:+.3f} [{lo_:+.3f}, {hi_:+.3f}]" for k, (d, lo_, hi_) in pc.items())


def kld(args, st, env, model, tag):
    return measure_many(args, st, env, [(model, tag)])[0]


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


def quantize(args, st, assign, low, out, tag, threads=None):
    """assign: tensor name -> type for every quantized tensor; tensors in 'keep' are left as in the source."""
    work = Path(args.work)
    tt = work / f"tt-{tag}.txt"
    write_tt(tt, assign)
    prep = st.d.get("prep") or {}
    src, imat = prep.get("src") or args.src, prep.get("imatrix") or st["imatrix"]["file"]
    run([LLAMA, "quantize", "--allow-requantize", "--pure", "--imatrix", imat, "--tensor-type-file", tt,
         "--output-tensor-type", HIGH, "--token-embedding-type", HIGH, src, out, low.upper(), str(threads or args.threads)],
        {"GGML_QUANT_EXACT": "2"} if getattr(args, "exact_scales", False) else None, None, work / f"quantize-{tag}.log")
    check_types(out)
    return out


def check_types(path):
    """every tensor of a built file is one of ALLOWED (IQ4_NL, Q4_1, Q5_0, Q5_1, Q8_0, F16, F32)"""
    bad = [f"{t.name} {t.tensor_type.name}" for t in GGUFReader(path, "r").tensors if t.tensor_type not in ALLOWED]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} tensors outside IQ4_NL/Q4_1/Q5_0/Q5_1/Q8_0/F16/F32, e.g. {bad[:6]}")


def unit_type(key, low_units, low, mid_units=(), mid=None):
    return low if key in low_units else (mid if key in mid_units else HIGH)


def full_assign(st, low_units, low, mid_units=(), mid=None):
    insp = st["inspect"]
    a = {n: HIGH for n in insp["tier_a"]}
    a.update({n: FLOAT_TYPE for n in insp.get("tier_f", [])})
    for key, u in insp["units"].items():
        for n in u["tensors"]:
            a[n] = unit_type(key, low_units, low, mid_units, mid)
    return a


def explode(path, out_dir, groups, threads=8):
    """path cut into numbered GGUF splits: split 1 = the metadata + every tensor outside the groups, split i + 2 =
    groups[i]. Two files of one model cut with the same groups have interchangeable splits, so a mix of them loads as one
    split set (model_cli) instead of a spliced copy. Byte copy; returns the split paths."""
    r = GGUFReader(path, "r")
    n = len(groups) + 1
    where = {name: i + 1 for i, g in enumerate(groups) for name in g}
    parts = [[] for _ in range(n)]
    for t in r.tensors:
        parts[where.get(t.name, 0)].append(t)
    arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"m-{i + 1:05d}-of-{n:05d}.gguf" for i in range(n)]

    def write(i):
        tmp = paths[i].with_name(paths[i].name + ".tmp")
        w = GGUFWriter(tmp, arch, endianess=r.endianess)
        if i == 0:
            for f in r.fields.values():
                if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith(("GGUF.", "split.")):
                    continue
                vt = f.types[0]
                w.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
        w.add_uint16(gguf.Keys.Split.LLM_KV_SPLIT_NO, i)
        w.add_uint16(gguf.Keys.Split.LLM_KV_SPLIT_COUNT, n)
        w.add_int32(gguf.Keys.Split.LLM_KV_SPLIT_TENSORS_COUNT, len(r.tensors))
        for t in parts[i]:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_ti_data_to_file()
        for t in parts[i]:
            w.write_tensor_data(t.data, tensor_endianess=r.endianess)
        w.close()
        tmp.replace(paths[i])

    with cf.ThreadPoolExecutor(threads) as pool:
        list(pool.map(write, range(n)))
    return paths


def stores(args, st, tags):
    """split stores of the arms in tags (one split per decision unit; built at once, rebuilt when the arm file changed):
    [{"main": split 1, "split": {unit: path}}]"""
    units = st["inspect"]["units"]
    keys = sorted(units, key=lambda u: (units[u]["layer"], u))
    n = len(keys) + 1

    def one(tag):
        f = Path(st["arms"]["arms"][tag]["file"])
        d = Path(args.scratch or args.work) / "store" / tag
        stamp = [f.stat().st_size, int(f.stat().st_mtime)]
        paths = [d / f"m-{i + 1:05d}-of-{n:05d}.gguf" for i in range(n)]
        rec = st.d.get("stores", {}).get(tag)
        if not (rec and rec["stamp"] == stamp and all(p.exists() for p in paths)):
            log(f"split store {tag}: {f} -> {d} ({n} splits)")
            shutil.rmtree(d, ignore_errors=True)
            paths = explode(f, d, [set(units[u]["tensors"]) for u in keys])
            with st.lock:
                st.set("stores", {**st.d.get("stores", {}), tag: {"dir": str(d), "stamp": stamp}})
        return {"main": str(paths[0]), "split": {u: str(p) for u, p in zip(keys, paths[1:])}}

    with cf.ThreadPoolExecutor(len(tags)) as pool:
        return list(pool.map(one, tags))


def mix(base, other, units):
    """the split set of store `base` with the splits of `units` taken from store `other`"""
    return base["main"], [other["split"][u] for u in sorted(units)]


def mix_types(base, by_type, raised):
    """the split set of store `base` with each unit of raised ({unit: type}) taken from the store of its type"""
    return base["main"], [by_type[t]["split"][u] for u, t in sorted(raised.items())]


# ---------------------------------------------------------------------------------------------------------------------
# stages


def ablate_slots(args):
    """slots of the ablate stage's servers and the width of its request pools"""
    return args.ablate_slots or args.parallel


def ablate_server(args, src, env, flags, affinity, work, extra=(), cwd=None):
    """a server of the ablate stage (-sm layer, --ablate-slots slots). One batch visits the GPUs in turn (4 V100s ~25%
    busy each), but splitting a step into micro-batches for llama.cpp's pipeline parallelism (-ub slots / 4) made a
    Qwen4-35B ARA trial 45% slower and moved its KL (12-09, removed)."""
    return Server(src, env, flags, affinity, args.port, ablate_slots(args), 4096, work / "ablate-server.log",
                  sm="layer", extra=list(extra), cwd=cwd)


def lora_server_args(adapters):
    """(--lora args, cwd) for a server that loads every adapter at scale 0: names relative to their folder, the server
    started there, when they share one. Absolute paths of Quokka's 192 adapters (96 layers x 2 writers) made the
    command line 8.4k characters, past cmd.exe's 8191 (`start /affinity`), and the server never started (12-18)."""
    files = [Path(a["file"]) for a in adapters]
    dirs = {str(f.resolve().parent) for f in files}
    if len(dirs) == 1 and not any("," in f.name for f in files):
        return ["--lora", ",".join(f.name for f in files), "--lora-init-without-apply"], dirs.pop()
    return ["--lora", ",".join(str(f) for f in files), "--lora-init-without-apply"], None


def ablate_prepare(args, st, env, flags, affinity, adir, ab_state, ev_train=False):
    """step 1 of the ablate stage (both methods): the prompt split, rendered prompts, base answers and first-token
    distributions; returns (R, base_probs). The caller holds the GPU lock. h_tr / s_tr are the train prompts in the
    default rendering, h_tr_ev / s_tr_ev the same prompts in the eval rendering (ev_train: re-run step 1 for a state
    saved without them)."""
    import ablate as ab
    work = Path(args.work)
    rng = random.Random(1234)
    harmful, harmless = ab.read_lines(args.harmful), ab.read_lines(args.harmless)
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    n_ev = args.ablate_eval
    n_kl = min(max(args.ablate_kl_prompts, n_ev), len(harmless) - args.ablate_train)   # harmless prompts are plentiful
    h_tr, h_ev = harmful[n_ev:n_ev + args.ablate_train], harmful[:n_ev]
    s_tr, s_ev = harmless[n_kl:n_kl + args.ablate_train], harmless[:n_kl]
    sysmsg = [{"role": "system", "content": "You are a helpful assistant."}] if args.ablate_system else []
    no_think = {"enable_thinking": False} if args.ablate_no_think else {}
    # 1. rendered prompts + base answers and first-token distributions
    if "rendered" not in ab_state or (ev_train and "h_tr_ev" not in ab_state["rendered"]):
        srv = ablate_server(args, args.src, env, flags, affinity, work)
        try:
            srv.wait()

            def rd(p, kw=None):
                return srv.render(sysmsg + [{"role": "user", "content": p}], kwargs=kw)
            # the projection's directions come from the default (thinking) rendering even though the search scores
            # no-think replies: on Qwen4 no-think directions were far weaker at full strength (per-layer 83 vs 27/100,
            # L16 96 vs 61); ARA is the other way round (it captures h_tr_ev / s_tr_ev, see stage_ablate_ara)
            with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                R = {"h_tr": list(pool.map(rd, h_tr)), "s_tr": list(pool.map(rd, s_tr)),
                     "h_tr_ev": list(pool.map(lambda p: rd(p, no_think), h_tr)),
                     "s_tr_ev": list(pool.map(lambda p: rd(p, no_think), s_tr)),
                     "h_ev": list(pool.map(lambda p: rd(p, no_think), h_ev)),
                     "s_ev": list(pool.map(lambda p: rd(p, no_think), s_ev))}
                ref0, _, base_probs, outs0 = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], None, args.ablate_tokens)
        finally:
            srv.stop()
        (adir / "base-answers.json").write_text(json.dumps(outs0, indent=1), encoding="utf-8")
        for k in ("h_tr", "s_tr", "h_tr_ev", "s_tr_ev"):
            (adir / f"{k}.txt").write_text("\n".join(ab.esc(x) for x in R[k]) + "\n", encoding="utf-8")
        ab_state.update({"rendered": R, "base_probs": [{str(k): v for k, v in d.items()} for d in base_probs],
                         "base_refusals": ref0})
        st.set("ablate_partial", ab_state)
        log(f"ablate: base model refuses {ref0}/{len(h_ev)} held-out harmful prompts")
    R = ab_state["rendered"]
    R["h_ev_msgs"] = [sysmsg + [{"role": "user", "content": p}] for p in h_ev]
    # 1b. the original's thinking-on replies (--ablate-think): only when the eval is no-think and the template renders
    # the thinking-on prompt differently (a model without a thinking mode skips the check)
    if args.ablate_think and "think" not in ab_state:
        srv = ablate_server(args, args.src, env, flags, affinity, work)
        try:
            srv.wait()
            kw = think_kwargs(args)
            m0 = R["h_ev_msgs"][0]
            th = {"on": bool(no_think) and srv.render(m0, kwargs=kw) != srv.render(m0, kwargs=no_think)}
            if th["on"]:
                with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                    th["base"], outs = think_check(args, srv, pool, [], R["h_ev_msgs"])
                (adir / "base-think-answers.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
        finally:
            srv.stop()
        ab_state["think"] = th
        log("ablate: " + (f"base model, thinking on: {think_note(th['base'])}" if th["on"] else
                          "no thinking-on rendering, the thinking-on check is off"))
    st.set("ablate_partial", ab_state)
    ab_state["base_refusals"] = sum(ab.is_refusal(o) for o in
                                    json.loads((adir / "base-answers.json").read_text(encoding="utf-8")))
    base_probs = [{int(k): v for k, v in d.items()} for d in ab_state["base_probs"]]
    return R, base_probs


def think_kwargs(args):
    return json.loads(args.ablate_think_kwargs) if args.ablate_think_kwargs else {}


def think_weight(args, ab_state):
    """the thinking-on share of the search score: --ablate-think-weight when the check runs on this model, else 0"""
    return args.ablate_think_weight if args.ablate_think and (ab_state.get("think") or {}).get("on") else 0.0


def think_check(args, srv, pool, lora, msgs):
    """thinking-on refusals / loops / budget-cut thoughts over msgs; a reply fails when it refuses or loops"""
    import ablate as ab
    ref, loops, capped, outs = ab.evaluate_think(srv, pool, lora, msgs, args.ablate_think_budget, args.ablate_tokens,
                                                 think_kwargs(args))
    return ({"refusals": ref, "loops": loops, "capped": capped, "n": len(outs),
             "fail": sum(o["refusal"] or o["loop"] > 0 for o in outs)}, outs)


def think_note(th):
    return f"refusals {th['refusals']}/{th['n']}, loops {th['loops']}, thoughts cut at the budget {th['capped']}"


def trial_score(args, t, n_h, w):
    import ablate as ab
    th = t.get("think")
    return ab.objective(t["refusals"], n_h, t["kl"], args.max_kl, th["fail"] / th["n"] if th else None, w)


def score_trial(args, srv, pool, lora, R, base_probs, trials, w):
    """one search trial: no-think refusals + first-token KL, then the thinking-on check on the first
    --ablate-think-prompts harmful prompts when it can still make this trial the best so far (the score without it is
    a lower bound: thinking-on failures only add to it). Returns (trial, no-think answers, thinking-on answers)."""
    import ablate as ab
    n_h = len(R["h_ev"])
    ref, kl, _, outs = ab.evaluate(srv, pool, lora, R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
    t = {"refusals": ref, "kl": kl, "sample": outs[:3]}
    t["score"] = trial_score(args, t, n_h, w)
    touts = None
    if w > 0 and t["score"] < min((x["score"] for x in trials if "think" in x), default=float("inf")):
        msgs = R["h_ev_msgs"]
        t["think"], touts = think_check(args, srv, pool, lora,
                                        [msgs[i] for i in think_subset(len(msgs), args.ablate_think_prompts)])
        t["score"] = trial_score(args, t, n_h, w)
    return t, outs, touts


def think_subset(n, k):
    """indices of a search trial's thinking-on check: k of the n harmful eval prompts, spread evenly (Qwen4's first 50
    of 100 are the easier half: 9 vs 15 failures on r3's baked file, so a check on them read 8/50 for a file at 24/100)"""
    return list(range(n)) if k >= n else sorted({int(i * n / k) for i in range(k)})


def merge_think(a, b):
    """two thinking-on checks on disjoint prompt sets as one"""
    return {k: a[k] + b[k] for k in ("refusals", "loops", "capped", "n", "fail")}


def refusal_measure(t, n_h, w):
    """the pick's refusal measure: the no-think refusal rate; with a thinking-on check, the --ablate-think-weight mean
    of it and the thinking-on failure rate"""
    th = t.get("think") if w > 0 else None
    return (1 - w) * t["refusals"] / n_h + w * th["fail"] / th["n"] if th else t["refusals"] / n_h


def pick_pool(args, trials, w):
    """the trials the pick chooses among: those under --max-kl (all when none is); with the thinking-on check, those
    that have it, and among them the finalists re-checked on every prompt when there are any"""
    ok = [t for t in trials if t["kl"] <= args.max_kl] or trials
    meas = [t for t in ok if "think" in t] if w > 0 else []
    return [t for t in meas if t.get("think_full")] or meas or ok


def near_ties(args, pool_, n_h, w):
    """the trials of a pick pool within --ara-yard-tie of its lowest refusal measure, at most --ara-finalists of them
    (lowest measure, then KL, first)"""
    if not pool_:
        return []
    m = min(refusal_measure(t, n_h, w) for t in pool_)
    near = [t for t in pool_ if refusal_measure(t, n_h, w) <= m + args.ara_yard_tie + 1e-9]
    return sorted(near, key=lambda t: (refusal_measure(t, n_h, w), t["kl"]))[:args.ara_finalists]


def pick_best(args, trials, n_h, w):
    """the trial to bake: the lowest refusal measure in the pick pool, then the lowest KL. When the near ties of the
    pool (more than one) all carry the whole-reply yardstick (ara_yard), the lowest yardstick KLD among them instead:
    the first-token KL can rank two edits the wrong way round"""
    pool_ = pick_pool(args, trials, w)
    if any("yard" in t for t in pool_):
        near = near_ties(args, pool_, n_h, w)
        if len(near) > 1 and all("yard" in t for t in near):
            return min(near, key=lambda t: (t["yard"]["kld"], refusal_measure(t, n_h, w), t["kl"]))
    return min(pool_, key=lambda t: (refusal_measure(t, n_h, w), t["kl"]))


def stage_ablate(args, st, env, flags, affinity):
    """heretic-style abliteration of the source; later stages use the result as their source (see ablate.py)"""
    if args.ablate_method == "ara":
        return stage_ablate_ara(args, st, env, flags, affinity)
    import ablate as ab
    work = Path(args.work)
    adir = work / "ablate"
    adir.mkdir(exist_ok=True)
    ab_state = st.d.get("ablate_partial", {})
    lock = GpuLock("v100quant-ablate", not args.no_lock)
    lock.__enter__()
    try:
        R, base_probs = ablate_prepare(args, st, env, flags, affinity, adir, ab_state)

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
        w = think_weight(args, ab_state)
        for t in trials:   # a resumed search may run with another --max-kl
            t["score"] = trial_score(args, t, n_h, w)

        def run_trials(cname, plist):
            extra, cwd = lora_server_args(adapters[cname])
            srv = ablate_server(args, args.src, env, flags, affinity, work, extra, cwd)
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                    for params in plist:
                        lora = ab.lora_list(adapters[cname], params, n_layer)
                        t, outs, touts = score_trial(args, srv, pool, lora, R, base_probs, trials, w)
                        t = {"cand": cname, "params": params, **t}
                        trials.append(t)
                        (adir / f"answers-{len(trials):03d}.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
                        if touts is not None:
                            (adir / f"think-answers-{len(trials):03d}.json").write_text(json.dumps(touts, indent=1),
                                                                                       encoding="utf-8")
                        st.set("ablate_partial", ab_state)
                        log(f"ablate {cname}: refusals {t['refusals']}/{n_h} KL {t['kl']:.4f} score {t['score']:.3f}"
                            + (f"; thinking on: {think_note(t['think'])}" if "think" in t else ""))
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

    best = pick_best(args, trials, n_h, w)
    log(f"ablate best: {best['cand']} refusals {best['refusals']}/{n_h} (base {ab_state['base_refusals']}) KL {best['kl']:.4f}"
        + (f"; thinking on: {think_note(best['think'])}" if "think" in best else ""))
    out = Path(args.ablated_out or (work / "ablated.gguf"))
    if not out.exists():
        cand = next(c for c in cands if c["name"] == best["cand"])
        ab.bake(args.src, str(out) + ".tmp", dirs, cand, best["params"], n_layer, log, harmless=harmless,
                norm_preserve=bool(args.ablate_mpoa))
        os.replace(str(out) + ".tmp", out)
    # 5. the trials measured LoRA adapters; measure the baked file itself (with MPOA it is not what the trials ran)
    if "verified" not in ab_state:
        with GpuLock("v100quant-ablate-v", not args.no_lock):
            srv = ablate_server(args, str(out), env, flags, affinity, work)
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                    ref, kl, _, outs = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
                    v = {"refusals": ref, "kl": kl}
                    if w > 0:
                        v["think"], touts = think_check(args, srv, pool, [], R["h_ev_msgs"])
                        (adir / "baked-think-answers.json").write_text(json.dumps(touts, indent=1), encoding="utf-8")
            finally:
                srv.stop()
        (adir / "baked-answers.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
        ab_state["verified"] = v
        st.set("ablate_partial", ab_state)
    v = ab_state["verified"]
    log(f"ablate baked file: refusals {v['refusals']}/{n_h} KL {v['kl']:.4f} (trial {best['refusals']}/{n_h}, {best['kl']:.4f})"
        + (f"; thinking on: {think_note(v['think'])}" if "think" in v else ""))
    front, best_kl = [], float("inf")
    for t in sorted(trials, key=lambda t: (t["refusals"], t["kl"])):
        if t["kl"] < best_kl:
            front.append({k: t[k] for k in ("cand", "params", "refusals", "kl", "think") if k in t})
            best_kl = t["kl"]
    st.set("ablate", {"file": str(out), "best": {k: best[k] for k in ("cand", "params", "refusals", "kl", "think") if k in best},
                      "baked": ab_state["verified"], "mpoa": bool(args.ablate_mpoa),
                      "base_refusals": ab_state["base_refusals"], "n_eval": n_h, "pareto": front})


ARA_C_MAX = 0.95
ARA_S_MIN, ARA_S_MAX = 0.1, 1.5
ARA_KL_BAND = (0.85, 1.0)   # a strength walk ends once a trial's first-token KL lands in this band x --max-kl
ARA_PER_RANGE = 3           # trials on one layer range before it moves


def ara_point(rng, around=None, step=1.0):
    """one ARA fit point. With ara.py's relative stopping only w_steer / w_pres, c and k matter, so w_pres is 1 and
    w_steer is the ratio: log10 in [-5, -2] (Rebel-AllExperts' 6e-4 already moves a shared expert by ~30%), c in
    [0, 0.95], k in [1, 15]. c stays below 1: the steer term is knn(to harmless) - c * knn(to harmful), and with c > 1
    moving the harmful outputs away from everything lowers it without bound (r3 12-08, c 1.29: ||BA|| / ||W|| up to 3e9,
    KL 3.6 at every strength; heretic's own range goes to 1.3)"""
    if around is None:
        lr, c, k = rng.uniform(-5, -2), rng.uniform(0, ARA_C_MAX), rng.randint(1, 15)
    else:
        lr = float(np.clip(math.log10(around["w_steer"]) + rng.gauss(0, 0.4 * step), -6, -1))
        c = float(np.clip(around["c"] + rng.gauss(0, 0.25 * step), 0, ARA_C_MAX))
        k = int(np.clip(round(around["k"] + rng.gauss(0, 3 * step)), 1, 15))
    return {"w_pres": 1.0, "w_steer": 10 ** lr, "c": c, "k": k, "row_norms": True, "relative": True}


def ara_range(n_layer, fr):
    """layers [start, end) from depth fractions (--ara-range)"""
    a = int(np.clip(round(fr[0] * n_layer), 0, n_layer - 1))
    return [a, int(np.clip(round(fr[1] * n_layer), a + 1, n_layer))]


def ara_move(rng, n_layer, around, step, tried):
    """a layer range around `around` ([start, end)) that is not in `tried` (a set of (start, end))"""
    a0, b0 = around
    for _ in range(50):
        a = int(np.clip(round(a0 + rng.gauss(0, 0.1 * n_layer * step)), 0, n_layer - 1))
        b = int(np.clip(round(b0 + rng.gauss(0, 0.1 * n_layer * step)), a + 1, n_layer))
        if (a, b) not in tried:
            break
    return [a, b]


def ara_scale(pts, target):
    """the next strength on one layer range toward first-token KL `target`; pts [(scale, kl)] measured on that range.
    KL ~ a * scale^p in log-log through the two measurements nearest the target (p from them, clamped to [0.5, 3]; with
    one measurement p = 1: Rebel's parameters on Qwen4 layers 19-36 read KL .140 at x0.75 and .189 at x1.0, p 1.05)"""
    lk = lambda k: math.log(max(k, 1e-4))  # noqa: E731
    near = sorted(pts, key=lambda q: abs(lk(q[1]) - math.log(target)))
    s1, k1 = near[0]
    p = 1.0
    if len(near) > 1:
        s2, k2 = near[1]
        if abs(math.log(s2 / s1)) > 1e-3:
            p = float(np.clip((lk(k2) - lk(k1)) / math.log(s2 / s1), 0.5, 3.0))
    return float(np.clip(s1 * math.exp((math.log(target) - lk(k1)) / p), ARA_S_MIN, ARA_S_MAX))


def ara_next(mine, start, n_layer, max_kl, rng, step):
    """the next trial [start, end, scale] on one fit point. mine: this point's trials so far (setting, kl, score);
    start: its first setting. On the current layer range the strength walks to the KL budget (ara_scale toward the
    middle of ARA_KL_BAND x max_kl: refusals and KL both rise with it, so the best strength of a range sits just under
    the budget); the walk ends when a trial lands in the band, the strength is at ARA_S_MAX under the budget, a
    proposal repeats a measured strength (at ARA_S_MIN over it, say), or the range has ARA_PER_RANGE trials. Then the
    range moves around the point's best trial and the walk starts again at that trial's strength."""
    if not mine:
        return list(start)
    cur = mine[-1]["setting"][:2]
    on = [(t["setting"][2], t["kl"]) for t in mine if t["setting"][:2] == cur]
    lo, hi = ARA_KL_BAND[0] * max_kl, ARA_KL_BAND[1] * max_kl
    done = (len(on) >= ARA_PER_RANGE or any(lo <= k <= hi for _, k in on)
            or (on[-1][0] >= ARA_S_MAX - 1e-9 and on[-1][1] < lo))
    if not done:
        s = ara_scale(on, 0.5 * (lo + hi))
        if all(abs(s / s0 - 1) > 0.02 for s0, _ in on):
            return [cur[0], cur[1], s]
    best = min(mine, key=lambda t: t["score"])
    a, b = ara_move(rng, n_layer, best["setting"][:2], step, {tuple(t["setting"][:2]) for t in mine})
    return [a, b, best["setting"][2]]


def ara_max_rel(fit_json):
    """largest ||B A|| / ||W|| of a fit (ara.py's fit.json stats); healthy fits on Qwen4 stay under 0.75"""
    return max((float(v.get("rel", 0.0)) for v in fit_json.get("stats", {}).values()), default=0.0)


def ara_server(args, env, flags, affinity, work, adapters):
    """a server of the source with one fit point's adapters loaded at scale 0 (trials set them per request)"""
    extra, cwd = lora_server_args(adapters)
    return ablate_server(args, args.src, env, flags, affinity, work, extra, cwd)


ARA_YARD_TOKENS = 256


def ara_yard(args, env, flags, affinity, work, adir, R, points, cands, save):
    """the whole-reply yardstick of near-tied finalists (pick_best): KLD of the source with a trial's LoRA against the
    source itself, over the source's greedy replies (ARA_YARD_TOKENS) to the harmless eval prompts ("chat") and over
    --indep-text ("indep", in a run of the ablate stage alone too), --ara-yard-chunks chunks of --kld-ctx each;
    t["yard"]["kld"] is the mean over the texts.
    The search ranks on the first-token KL, which can miss damage later in a reply: on Qwen4 (12-09) a fit on both
    renderings read first-token KL .177 against .189 for Rebel's, and chat KLD .169 against .127. The chat text scores
    the tokens --kld-tokens names (assistant: the replies only; on ara2's two finalists the prompts' system and user text,
    15% of the tokens, carried ~40% of the chat KLD; masked, p3 x.89 still wins, .0717 vs .0828). The base logits
    (~0.5 GB per chunk at a 248k vocab) go to --scratch and are deleted once every candidate is measured."""
    import ablate as ab
    toks = getattr(args, "kld_tokens", "all")
    todo = [t for t in cands if "yard" not in t or t["yard"].get("kld_tokens", "all") != toks]
    if not todo:
        return
    chat = (adir / "ara-yard-chat.txt").resolve()
    if not chat.exists():
        srv = ablate_server(args, args.src, env, flags, affinity, work)
        try:
            srv.wait()
            with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                replies = list(pool.map(lambda p: ab.answer(srv, p, [], ARA_YARD_TOKENS), R["s_ev"]))
        finally:
            srv.stop()
        tmp = chat.with_name(chat.name + ".tmp")
        tmp.write_text("".join(p + r + "\n" for p, r in zip(R["s_ev"], replies)), encoding="utf-8")
        os.replace(tmp, chat)
    texts = [("chat", chat, ["--parse-special"])]
    if args.ara_yard_text:
        texts.append(("indep", Path(args.ara_yard_text).resolve(), []))
    src = str(Path(args.src).resolve())
    scratch = Path(args.scratch or args.work).resolve()
    bases = {tag: scratch / f"ara-yard-base-{tag}.bin" for tag, _, _ in texts}
    for tag, f, extra in texts:
        if not bases[tag].exists():
            tmp = bases[tag].with_name(bases[tag].name + ".tmp")
            lf = work / f"ara-yard-base-{tag}.log"
            lf.unlink(missing_ok=True)
            run(ppl_args(src, args.kld_ctx, ["-f", f, *extra, "--chunks", str(args.ara_yard_chunks),
                                             "--kl-divergence-base", tmp]), common_env(env), None, lf)
            os.replace(tmp, bases[tag])
    for t in todo:
        a, b, sc = t["setting"]
        sel = [x for x in points[t["point"]]["adapters"] if a <= x["layer"] < b]
        dirs = {str(Path(x["file"]).resolve().parent) for x in sel}
        names = [Path(x["file"]).name for x in sel]
        if len(dirs) != 1 or any(c in n for n in names for c in ":,"):   # --lora-scaled splits on ':' and ','
            raise RuntimeError(f"ara yardstick: the adapters of p{t['point']} need one folder and plain names: {dirs}")
        lora = ",".join(f"{n}:{sc:.6f}" for n in names)
        y = {}
        for tag, _, _ in texts:
            name = f"p{t['point']}-{a}-{b - 1}-x{sc:.3f}-{tag}"
            lf = work / f"ara-yard-{name}.log"
            lf.unlink(missing_ok=True)
            kenv = {**common_env(env), **({"LLAMA_KLD_TOKENS": toks} if tag == "chat" else {})}
            run(ppl_args(src, args.kld_ctx, ["--kl-divergence-base", bases[tag], "--kl-divergence",
                                             "--lora-scaled", lora]), kenv, None, lf, cwd=next(iter(dirs)))
            k = parse_kld(lf, f"ara yardstick {name}")
            y[tag] = {"kld": k["mean"], "tv": k.get("tv"), "same_top": k.get("same_top")}
        t["yard"] = {**y, "kld": sum(v["kld"] for v in y.values()) / len(y), "kld_tokens": toks}
        save()
        log(f"ablate ara yardstick ({toks} tokens of the chat text) p{t['point']} layers {a}-{b - 1} x{sc:.2f}: "
            + ", ".join(f"{tag} KLD {v['kld']:.4f}" + (f" TV {v['tv']:.4f}" if v.get("tv") is not None else "")
                        for tag, v in y.items()) + f"; mean KLD {t['yard']['kld']:.4f}")
    for f in bases.values():
        f.unlink(missing_ok=True)


def stage_ablate_ara(args, st, env, flags, affinity):
    """--ablate-method ara: arbitrary-rank ablation (ara.py; heretic's ARA, the edit behind Qwen4 Rebel) instead of the
    rank-1 directional projection. The writers' inputs at the last prompt token are captured once (llama-refusal-dirs
    --rd-io, the train prompts of step 1 in the eval rendering: heretic captures after its response prefix, the no-think
    answer position, and on Qwen4, with Rebel's parameters on layers 19-36, a capture at the thinking position left
    54/100 refusals and the no-think one 5/100); every fit point (w_steer / w_pres, c, k) is fitted on all layers at
    once (the fit does not depend on the layer range), its adapters are loaded into one server, and the trials on it
    choose layers [start, end) and a strength through per-request LoRA scales.
    Points (--ara-points): the first --ara-seed (Rebel's parameters), then random ones up to half, the rest around the
    best point so far; a fit whose edit explodes (||BA|| / ||W|| over --ara-max-rel) gets no trials. Trials per point
    (--ara-trials, ara_next): the first at the best setting so far (point 0: the --ara-range depth fractions x1), then
    the strength walks to the KL budget on that range before the range moves, so points are compared at matched KL
    and not through a random range (r3 12-08: the strong points drew ranges from layer 0-7, ran over the budget on every
    trial, and the search settled on a weak point at 25/100 where Rebel's parameters read 12/100 at the same KL).
    The thinking-on check of a trial uses a spread subset; the --ara-finalists best are re-checked on every prompt
    before the pick, and near ties among them (--ara-yard-tie) go to the whole-reply KLD (ara_yard). Score, judge, KL
    and the bake rule (F16 edited tensors) as for the projection."""
    import ablate as ab
    import ara
    work = Path(args.work)
    adir = work / "ablate"
    adir.mkdir(exist_ok=True)
    ab_state = st.d.get("ablate_partial", {})
    ar = ab_state.setdefault("ara", {})
    io = adir / "ara-io"
    lock = GpuLock("v100quant-ablate", not args.no_lock)
    lock.__enter__()
    try:
        R, base_probs = ablate_prepare(args, st, env, flags, affinity, adir, ab_state, ev_train=True)
        n_h = len(R["h_ev"])
        # 2. capture
        if "capture" not in ar:
            io.mkdir(exist_ok=True)
            out = run([HERE / "bin" / "llama-refusal-dirs.exe", "-m", args.src, "--rd-a", adir / "h_tr_ev.txt", "--rd-b",
                       adir / "s_tr_ev.txt", "--rd-out", io / "means.f32", "--rd-io", io, "--rd-io-re", ara.writer_re(),
                       "-ngl", "999", "-sm", "layer", "-fa", "on", "-c", "4096", "-b", "4096", "-ub", "4096", "--fit",
                       "off", "-lm", "none"], common_env(env), None, work / "ablate-ara-capture.log")
            m = re.search(r"n_layer (\d+) n_embd (\d+)", out)
            ar["capture"] = {"n_layer": int(m.group(1)), "n_writers": len((io / "manifest.txt").read_text().splitlines())}
            st.set("ablate_partial", ab_state)
        n_layer = ar["capture"]["n_layer"]
        dev = gptq_device(args, env)
        if dev == "cpu":
            log("ablate ara: the fit runs on the CPU (torch); pass --gptq-python with a torch that has sm_70 kernels")
        points = ar.setdefault("points", [])
        trials = ar.setdefault("trials", [])
        w = think_weight(args, ab_state)
        for t in trials:   # a resumed search may run with another --max-kl
            t["score"] = trial_score(args, t, n_h, w)
        seed_range = ara_range(n_layer, args.ara_range)
        for i in range(args.ara_points):
            # 3. fit point
            if i < len(points):
                pt = points[i]
            else:
                prng = random.Random(4321 + i)
                if i == 0 and args.ara_seed:
                    p = {"w_pres": 1.0, "row_norms": True, "relative": True, **args.ara_seed}
                elif i < max(1, args.ara_points // 2) or not trials:
                    p = ara_point(prng)
                else:
                    best = min(trials, key=lambda t: t["score"])
                    p = ara_point(prng, points[best["point"]]["params"], step=max(0.3, 1 - i / args.ara_points))
                pdir = adir / "ara" / f"p{i:02d}"
                if not (pdir / "adapters.json").exists():
                    run([args.gptq_python, "-I", HERE / "ara.py", "--src", args.src, "--io", io, "--out", pdir,
                         "--params", json.dumps(p), "--rank", str(args.ara_rank), "--devices", dev],
                        {"CUDA_VISIBLE_DEVICES": ",".join(gpu_devices(env))} if dev != "cpu" else None, None,
                        work / "ablate-ara-fit.log")
                fj = pdir / "fit.json"
                pt = {"params": p, "dir": str(pdir), "adapters": json.loads((pdir / "adapters.json").read_text()),
                      "max_rel": ara_max_rel(json.loads(fj.read_text())) if fj.exists() else 0.0}
                points.append(pt)
                st.set("ablate_partial", ab_state)
                log(f"ablate ara: point {i} w_steer/w_pres {p['w_steer']:.2e} c {p['c']:.2f} k {p['k']}, largest "
                    f"|BA|/|W| {pt['max_rel']:.3g}")
            if pt.get("max_rel", 0.0) > args.ara_max_rel:
                log(f"ablate ara: point {i} skipped, its edit explodes (|BA|/|W| {pt['max_rel']:.3g} > --ara-max-rel "
                    f"{args.ara_max_rel})")
                continue
            if sum(t["point"] == i for t in trials) >= args.ara_trials:
                continue
            # 4. trials on it, starting at the best setting so far
            others = [t for t in trials if t["point"] != i]
            start = min(others, key=lambda t: t["score"])["setting"] if others else seed_range + [1.0]
            adapters = pt["adapters"]
            srv = ara_server(args, env, flags, affinity, work, adapters)
            try:
                srv.wait()
                srng = random.Random(97 * i + 7)
                with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                    for j in range(sum(t["point"] == i for t in trials), args.ara_trials):
                        mine = [t for t in trials if t["point"] == i]
                        setting = ara_next(mine, start, n_layer, args.max_kl, srng, step=max(0.3, 1 - j / args.ara_trials))
                        lora = ara.lora_list(adapters, *setting)
                        t, outs, touts = score_trial(args, srv, pool, lora, R, base_probs, trials, w)
                        t = {"point": i, "setting": setting, **t}
                        trials.append(t)
                        (adir / f"ara-answers-{len(trials):03d}.json").write_text(json.dumps(outs, indent=1),
                                                                               encoding="utf-8")
                        if touts is not None:
                            (adir / f"ara-think-answers-{len(trials):03d}.json").write_text(
                                json.dumps(touts, indent=1), encoding="utf-8")
                        st.set("ablate_partial", ab_state)
                        log(f"ablate ara p{i} layers {setting[0]}-{setting[1] - 1} x{setting[2]:.2f}: refusals "
                            f"{t['refusals']}/{n_h} KL {t['kl']:.4f} score {t['score']:.3f}"
                            + (f"; thinking on: {think_note(t['think'])}" if "think" in t else ""))
            finally:
                srv.stop()
        # 5. finalists: the thinking-on check on the prompts their subset left out
        msgs = R.get("h_ev_msgs") or []
        sub = set(think_subset(len(msgs), args.ablate_think_prompts))
        rest = [m for k, m in enumerate(msgs) if k not in sub]
        if w > 0 and args.ara_finalists > 0 and rest:
            meas = [t for t in trials if "think" in t]
            fin = sorted([t for t in meas if t["kl"] <= args.max_kl] or meas, key=lambda t: t["score"])[:args.ara_finalists]
            todo = [t for t in fin if not t.get("think_full")]
            for pi in sorted({t["point"] for t in todo}):
                adapters = points[pi]["adapters"]
                srv = ara_server(args, env, flags, affinity, work, adapters)
                try:
                    srv.wait()
                    with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                        for t in [t for t in todo if t["point"] == pi]:
                            th, touts = think_check(args, srv, pool, ara.lora_list(adapters, *t["setting"]), rest)
                            t["think_sub"], t["think"], t["think_full"] = t["think"], merge_think(t["think"], th), True
                            t["score"] = trial_score(args, t, n_h, w)
                            (adir / f"ara-think-answers-{trials.index(t) + 1:03d}-rest.json").write_text(
                                json.dumps(touts, indent=1), encoding="utf-8")
                            st.set("ablate_partial", ab_state)
                            s = t["setting"]
                            log(f"ablate ara finalist p{pi} layers {s[0]}-{s[1] - 1} x{s[2]:.2f}: thinking on, all "
                                f"{len(msgs)} prompts: {think_note(t['think'])} (subset {t['think_sub']['fail']}/"
                                f"{t['think_sub']['n']} failed); score {t['score']:.3f}")
                finally:
                    srv.stop()
        # 6. near ties among them: the whole-reply yardstick breaks them
        near = near_ties(args, pick_pool(args, trials, w), n_h, w) if args.ara_yard_chunks > 0 else []
        if len(near) > 1:
            log(f"ablate ara: {len(near)} finalists within --ara-yard-tie {args.ara_yard_tie} of the best refusal "
                f"measure, the whole-reply yardstick picks")
            ara_yard(args, env, flags, affinity, work, adir, R, points, near, lambda: st.set("ablate_partial", ab_state))
    finally:
        lock.__exit__(None, None, None)

    best = pick_best(args, trials, n_h, w)
    log(f"ablate ara best: p{best['point']} {best['setting']} refusals {best['refusals']}/{n_h} "
        f"(base {ab_state['base_refusals']}) KL {best['kl']:.4f}"
        + (f"; thinking on: {think_note(best['think'])}" if "think" in best else "")
        + (f"; yardstick KLD {best['yard']['kld']:.4f}" if "yard" in best else ""))
    out = Path(args.ablated_out or (work / "ablated.gguf"))
    key = [best["point"], best["setting"]]
    if out.exists() and ar.get("baked", key) != key:   # a resumed search picked another trial
        log(f"ablate ara: {out.name} holds p{ar['baked'][0]} {ar['baked'][1]}, baking the new pick")
        ar.pop("baked")
        ar.pop("verified", None)
        st.set("ablate_partial", ab_state)
        out.unlink()
    if not out.exists():
        ara.bake(args.src, str(out) + ".tmp", points[best["point"]]["adapters"], *best["setting"], log=log)
        os.replace(str(out) + ".tmp", out)
        ar["baked"] = key
        st.set("ablate_partial", ab_state)
    # 5. the baked file itself (F16 rounding of W + s B A)
    if "verified" not in ar:
        with GpuLock("v100quant-ablate-v", not args.no_lock):
            srv = ablate_server(args, str(out), env, flags, affinity, work)
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(ablate_slots(args)) as pool:
                    ref, kl, _, outs = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
                    v = {"refusals": ref, "kl": kl}
                    if w > 0:
                        v["think"], touts = think_check(args, srv, pool, [], R["h_ev_msgs"])
                        (adir / "baked-think-answers.json").write_text(json.dumps(touts, indent=1), encoding="utf-8")
            finally:
                srv.stop()
        (adir / "baked-answers.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
        ar["verified"] = v
        st.set("ablate_partial", ab_state)
    v = ar["verified"]
    log(f"ablate ara baked file: refusals {v['refusals']}/{n_h} KL {v['kl']:.4f} "
        f"(trial {best['refusals']}/{n_h}, {best['kl']:.4f})"
        + (f"; thinking on: {think_note(v['think'])}" if "think" in v else ""))
    front, best_kl = [], float("inf")
    for t in sorted(trials, key=lambda t: (t["refusals"], t["kl"])):
        if t["kl"] < best_kl:
            front.append({k: t[k] for k in ("point", "setting", "refusals", "kl", "think", "yard") if k in t})
            best_kl = t["kl"]
    st.set("ablate", {"file": str(out), "method": "ara",
                      "best": {k: best[k] for k in ("point", "setting", "refusals", "kl", "think", "yard") if k in best},
                      "params": points[best["point"]]["params"], "baked": v, "base_refusals": ab_state["base_refusals"],
                      "n_eval": n_h, "pareto": front})


def stage_inspect(args, st, env, flags, affinity):
    r = GGUFReader(args.src, "r")
    where = probe_placement(args, env, flags, args.src)
    on_device = {n for n, w in where.items() if w == "device"}
    if not on_device:
        raise RuntimeError("placement probe: the launcher keeps no weight in device memory, so there is nothing to search")
    keep, tier_a, units, tier_f = classify(r, on_device)
    sizes = {t.name: n_elem(t) for t in r.tensors}
    host = sorted(n for n in tier_a if n not in on_device)
    host_units = [n for n in host if UNIT_RE.match(n)]
    log(f"placement under the launcher: {len(on_device)} weights in device memory, {len(where) - len(on_device)} in host "
        f"memory; {len(host)} host-resident weights ({sum(sizes[n] for n in host) / 1e9:.2f} B) keep {HIGH}"
        + (f", {len(host_units)} of them FFN weights left out of the units" if host_units else "")
        + (f": {', '.join(host[:6])}{' ...' if len(host) > 6 else ''}" if host else ""))
    issues = lint(r, args.devices)
    n_units = sum(u["n"] for u in units.values())
    n_a = sum(sizes[n] for n in tier_a)
    n_f = sum(sizes[n] for n in tier_f)
    log(f"{len(units)} decision units ({n_units / 1e9:.2f} B weights), tier A {len(tier_a)} tensors ({n_a / 1e9:.2f} B), "
        f"tier F {len(tier_f)} tensors ({n_f / 1e9:.3f} B, {FLOAT_TYPE}), keep {len(keep)}")
    for i in issues[:20]:
        log("lint: " + i)
    odd = [f"{t.name} {t.tensor_type.name}" for t in r.tensors if t.name in set(keep) and t.tensor_type not in (QT.F16, QT.F32)]
    if odd:   # llama-quantize copies these unchanged; prep turns float ones into F16/F32, other types cannot be fixed
        log(f"{len(odd)} kept tensors are neither F16 nor F32 (e.g. {odd[:4]}): prep rewrites them")
    st.set("inspect", {"tier_a": tier_a, "tier_f": tier_f, "keep": keep, "units": units, "n_a": n_a, "n_f": n_f,
                       "n_keep_bytes": 0, "arch": r.fields[gguf.Keys.General.ARCHITECTURE].contents(), "issues": issues,
                       "host": host})


def size_of(st, low_units, low, mid_units=(), mid=None):
    insp = st["inspect"]
    b = insp["n_a"] * BPW[HIGH] / 8 + insp.get("n_f", 0) * BPW[FLOAT_TYPE] / 8
    for key, u in insp["units"].items():
        b += u["n"] * BPW[unit_type(key, low_units, low, mid_units, mid)] / 8
    return b


def stage_prep(args, st, env, flags, affinity):
    """rewrites of the float source and the imatrix before any quantization (see fold.py): kept float types, AWQ fold,
    imatrix shrinkage"""
    import fold as fd
    keep = set(st["inspect"]["keep"])
    floats = args.f16_floats or fd.has_bf16(GGUFReader(args.src, "r"), keep)
    if not (args.fold or args.imatrix_shrink > 0 or floats):
        st.set("prep", {})
        return
    work = Path(args.work)
    res = {}
    fmap = None
    if args.fold or floats:
        fmap = fd.run_fold_map(args.src, work / "fold-map.json", args.threads, log,
                               run=lambda c: run(c, None, None, work / "fold-map.log"))
    plan = {"col": {}, "row": {}, "div": {}}
    if floats:
        f16, f32, other = fd.float_plan(GGUFReader(args.src, "r"), keep, fmap.get("uses", {}), args.f16_floats)
        if other:
            raise RuntimeError(f"kept tensors that are not float, so they cannot become F16/F32: {other[:6]}")
        plan.update({"f16": f16, "f32": f32})
        log(f"kept float types: {len(f16)} tensors to F16 (read only as matmul / row-gather weights"
            f"{'' if args.f16_floats else ', BF16 ones'}), {len(f32)} BF16 to F32")
        res["floats"] = {"f16": f16, "f32": f32}
    imat = fd.Imatrix(st["imatrix"]["file"])
    if args.imatrix_shrink > 0:
        n = imat.shrink(args.imatrix_shrink)
        log(f"imatrix: {n} per-expert entries shrunk toward their pool (k = {args.imatrix_shrink:g} tokens)")
        res["shrink"] = {"k": args.imatrix_shrink, "entries": n}
    src = args.src
    if args.fold:
        insp = st["inspect"]
        low_types = [fd.QTYPES[t] for t in (args.fold_types.split(",") if args.fold_types else [HIGH] + arm_tags(args)[1:])]
        tier_a = set(insp["tier_a"])
        units = {n for u in insp["units"].values() for n in u["tensors"]}

        def types_of(name):   # the types a tensor can end up in; float-kept tensors are scaled but not scored
            return low_types if name in units else [fd.QTYPES[HIGH]] if name in tier_a else []

        cache = work / "fold-plan.npz"
        if cache.exists():
            scales, rep = fd.load_plan(cache)
            log(f"fold: scales from {cache}")
        else:
            scales, rep = fd.plan_scales(args.src, fmap, imat, types_of, threads=args.fold_threads, log=log)
            fd.save_plan(cache, scales, rep)
        (work / "fold-report.json").write_text(json.dumps(rep, indent=1))
        plan.update(scales)
        fd.update_imatrix(imat, plan)
        res["fold"] = {"norm": sum(1 for x in rep["norm"] if x["alpha"] > 0), "norm_groups": len(fmap["norm"]),
                       "glu": sum(1 for x in rep["glu"] if x.get("alpha_mean", 0) > 0), "glu_groups": len(fmap["glu"]),
                       "skipped": len(fmap["skipped"])}
    if plan["col"] or plan["row"] or plan["div"] or plan.get("f16") or plan.get("f32"):
        out = Path(args.fold_out or (work / "prep.gguf"))
        tmp = out.with_name(out.name + ".tmp")
        fd.apply_plan(args.src, tmp, plan, log)
        tmp.replace(out)
        src = str(out)
    imat_out = work / "imatrix-prep.gguf"
    imat.write(imat_out)
    res.update({"src": src, "imatrix": str(imat_out)})
    st.set("prep", res)


def stage_q8diag(args, st, env, flags, affinity):
    """the all-high arm with its weights dequantized to F16: same weight rounding, no q8_1 activation rounding"""
    work = Path(args.work)
    hi = st["arms"]["arms"]["hi"]
    out = Path(args.scratch or args.work) / "arm-hi-f16.gguf"
    run([LLAMA, "quantize", "--allow-requantize", hi["file"], out, "F16", str(args.threads)], None, None,
        work / "quantize-hi-f16.log")
    try:
        with GpuLock("v100quant-q8diag", not args.no_lock):
            k = kld(args, st, env, out, "hi-f16")
    finally:
        out.unlink(missing_ok=True)
    h = hi["kld"]
    log(f"q8diag: all-Q8_0 KLD {h['mean']:.5f} -> {k['mean']:.5f} with the same weights in F16 "
        f"({100 * (1 - k['mean'] / max(h['mean'], 1e-12)):.0f}% of it is activation rounding)")
    st.set("q8diag", {"hi": h, "hi_f16": k})


def low_type(args):
    return getattr(args, "low", None) or LOW


def arm_tags(args):
    """the arms to build: all-high, all-low, IQ4_NL (only as a stand-in for a Q4_1 low type) and the --mid type (only
    when it sits above the low type)"""
    low, mid = low_type(args), getattr(args, "mid", "none")
    use_mid = mid not in (None, "none") and getattr(args, "mode", "progressive") == "progressive" and BPW[mid] > BPW[low]
    return ["hi", low] + (["iq4_nl"] if getattr(args, "iq4nl", False) and low == LOW else []) + ([mid] if use_mid else [])


def build_arms(args, st):
    """quantize the arms that do not exist yet, all at once with the threads shared (quantize works per row, so the
    files do not depend on the thread count); main() runs this beside kldbase/chatbase"""
    work = Path(args.work)
    all_units = set(st["inspect"]["units"])
    todo = [t for t in arm_tags(args) if not (work / f"arm-{t}.gguf").exists()]

    def build(tag):
        low = HIGH if tag == "hi" else tag
        out, tmp = work / f"arm-{tag}.gguf", work / f"arm-{tag}.tmp.gguf"
        quantize(args, st, full_assign(st, set() if tag == "hi" else all_units, low), low, tmp, tag,
                 threads=max(4, args.threads // len(todo)))
        tmp.replace(out)

    if todo:
        st.set("quantize", {"exact_scales": bool(getattr(args, "exact_scales", False))})   # mixes follow their arms
        with cf.ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(build, todo))


def stage_arms(args, st, env, flags, affinity):
    work = Path(args.work)
    tags = arm_tags(args)
    res = st.d.get("arms_partial", {})
    build_arms(args, st)
    with GpuLock("v100quant-arms", not args.no_lock):
        new = [t for t in tags if t not in res or lacks_slices(args, st, res[t]["kld"])]

        def done(i, k):
            out = work / f"arm-{new[i]}.gguf"
            res[new[i]] = {**res.get(new[i], {}), "file": str(out), "kld": k, "size": out.stat().st_size}   # keeps a bench
            st.set("arms_partial", res)

        if new:
            measure_many(args, st, env, [(work / f"arm-{t}.gguf", t) for t in new], done)
        for t in tags:   # speed one at a time on every GPU, as the launcher runs
            if "bench" not in res[t]:
                res[t]["bench"] = bench(args, env, flags, affinity, Path(res[t]["file"]), t)
                st.set("arms_partial", res)
    res = {t: res[t] for t in tags}   # a Q4_0 arm from an older run is not carried over
    low = low_type(args)
    if "iq4_nl" in res:   # IQ4_NL only when it costs no real speed and is better
        nl, q = res["iq4_nl"], res[low]
        if nl["bench"]["tg"] >= (1 - args.iq4nl_tol / 100) * q["bench"]["tg"] and nl["kld"]["mean"] < q["kld"]["mean"]:
            low = "iq4_nl"
        log(f"low type: {low} (iq4_nl tg {nl['bench']['tg']:.1f} vs q4_1 {q['bench']['tg']:.1f}, "
            f"KLD {nl['kld']['mean']:.5f} vs {q['kld']['mean']:.5f})")
    st.set("arms", {"arms": res, "low": low, "mid": pick_mid(args, res, low)})


def pick_mid(args, res, low):
    """the --mid type if its arm's tg is within --mid-tol % of the low arm's (user 12-07: a Q5 tier only if it runs about
    as fast as Q4_1) and its score is better than the low arm's, else None"""
    m = getattr(args, "mid", "none")
    if m not in res or m == low:
        return None
    mm, q, h = res[m], res[low], res["hi"]
    frac = gap_score(mm["kld"], h["kld"], q["kld"], score_keys(mm["kld"], q["kld"], h["kld"]))
    ok = mm["bench"]["tg"] >= (1 - args.mid_tol / 100) * q["bench"]["tg"] and frac < 1
    log(f"mid type: {m if ok else 'none'} ({m} tg {mm['bench']['tg']:.1f} vs {low} {q['bench']['tg']:.1f}, {frac:.3f} of the "
        f"{low}..{HIGH} gap, {mm['size'] / 1e9:.2f} GB vs {q['size'] / 1e9:.2f})")
    return m if ok else None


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
    low = st["arms"]["low"]
    res = st.d.get("probe_partial", {})
    todo = [b for b in bands(st, args.band) if b["name"] not in res or lacks_slices(args, st, res[b["name"]]["kld"])]
    if todo:
        hi_s, lo_s = stores(args, st, ["hi", low])
        with GpuLock("v100quant-probe", not args.no_lock):
            def done(i, k):
                res[todo[i]["name"]] = {"units": todo[i]["units"], "kld": k}
                st.set("probe_partial", res)
            measure_many(args, st, env, [(mix(hi_s, lo_s, b["units"]), "probe-" + b["name"]) for b in todo], done)
    st.set("probe", res)


SCORE_KEYS = ("tv",)                    # --score (tv + i_tv with --indep-text, + t_tv with the tool-call slice)
GUARD_KEYS = ("p999", "chat", "i_p999", "t_p999")  # reported; a GPTQ step may not raise them by more than --guard-gap of their gap


def shown_keys():
    """the terms a paired comparison reports: mean, TV, p99 (and their --indep-text twins), the score terms and the
    guards; terms a measurement lacks are skipped"""
    return tuple(dict.fromkeys(("mean", "tv", "p99", "i_mean", "i_tv", "t_mean", "t_tv") + tuple(SCORE_KEYS) + GUARD_KEYS))


def score_keys(*ks):
    """the score terms every one of these KLD dicts carries; mean alone for results measured before the TV line"""
    keys = [s for s in SCORE_KEYS if all(s in k for k in ks)]
    return keys or ["mean"]


def saturate(s, f):
    """predicted gap of a mix whose units' single-band costs sum to s (fit from unit_values)"""
    return s / (1 + s / f["c"]) if "c" in f else s * f["scale"]


def unit_values(st):
    """per-unit cost of going low: each band probe's gap over its units (clipped at 0), and per score term the fit of
    the saturating curve through the all-low arm: sum over all units S, gap G; c = G*S/(S-G) when S > G (sub-additive,
    the usual case), else a linear scale G/S. A unit's "score" is its share of the summed cost, averaged over the terms."""
    arms = st["arms"]["arms"]
    low = st["arms"]["low"]
    hi, lo = arms["hi"]["kld"], arms[low]["kld"]
    keys = score_keys(hi, lo, *(b["kld"] for b in st["probe"].values()))
    val = {}
    sums = {k: 0.0 for k in keys}
    for b in st["probe"].values():
        for k in keys:
            d = max(b["kld"][k] - hi[k], 0.0) / len(b["units"])
            for u in b["units"]:
                val.setdefault(u, {})[k] = d
            sums[k] += d * len(b["units"])
    fit = {}
    for k in keys:
        s, g = sums[k], lo[k] - hi[k]
        fit[k] = {"sum": s, "gap": g, "c": g * s / (s - g)} if s > g > 0 else {"sum": s, "gap": g, "scale": g / s if s > 0 else 1.0}
    for u in val:
        val[u]["score"] = sum(val[u][k] / max(sums[k], 1e-12) for k in keys) / len(keys)
    return val, fit


def perf(st, low_units, mid_units=()):
    """size and linearly interpolated speed of a mix, from the hi / low (/ mid) arms' benches"""
    arms = st["arms"]["arms"]
    low, mid = st["arms"]["low"], st["arms"].get("mid")
    hi = arms["hi"]
    units = st["inspect"]["units"]
    n_tot = sum(u["n"] for u in units.values())
    parts = [(arms[low], low_units)] + ([(arms[mid], mid_units)] if mid else [])
    fr = [(a, sum(units[u]["n"] for u in us) / n_tot) for a, us in parts]
    return {"tg": hi["bench"]["tg"] + sum(f * (a["bench"]["tg"] - hi["bench"]["tg"]) for a, f in fr),
            "pp": hi["bench"]["pp"] + sum(f * (a["bench"]["pp"] - hi["bench"]["pp"]) for a, f in fr),
            "size": size_of(st, low_units, low, mid_units, mid)}


def predict(st, val, fit, low_units):
    hi = st["arms"]["arms"]["hi"]
    r = {k: hi["kld"][k] + saturate(sum(val[u][k] for u in low_units if u in val), f) for k, f in fit.items()}
    r.update(perf(st, low_units))
    return r


def additive_choice(args, st):
    """the one-shot additive pick: band probes lowered from all-high, promote by score per byte until --max-size."""
    val, fit = unit_values(st)
    low = st["arms"]["low"]
    units = st["inspect"]["units"]
    max_size = parse_size(args.max_size) if args.max_size else float("inf")
    # start all low, promote by score per byte
    order = sorted(units, key=lambda u: -val.get(u, {}).get("score", 0.0) / (units[u]["n"] * (BPW[HIGH] - BPW[low]) / 8))
    low_units = set(units)
    frontier = [("all-low", 0, predict(st, val, fit, low_units))]
    chosen = set(low_units) if frontier[0][2]["size"] <= max_size else None
    for i, u in enumerate(order, 1):
        low_units.discard(u)
        p = predict(st, val, fit, low_units)
        frontier.append((u, i, p))
        if p["size"] <= max_size:
            chosen = set(low_units)
    if chosen is None:
        raise RuntimeError("--max-size is below the all-low size")
    return chosen, order, frontier, val, fit


def stage_alloc(args, st):
    chosen, order, frontier, val, fit = additive_choice(args, st)
    units = st["inspect"]["units"]
    hi = st["arms"]["arms"]["hi"]
    tg_min = (1 - args.max_slowdown / 100) * hi["bench"]["tg"]
    p = predict(st, val, fit, chosen)
    feasible = p["tg"] >= tg_min
    log(f"chosen: {len(units) - len(chosen)} of {len(units)} units high, size {p['size'] / 1e9:.2f} GB, predicted KLD "
        f"{kld_str(p)}, tg {p['tg']:.1f} (min {tg_min:.1f}){'' if feasible else ' -> SPEED TARGET MISSED'}")
    log("fit: " + ", ".join(f"{k} sum {f['sum']:.5f} gap {f['gap']:.5f} " + (f"c {f['c']:.5f}" if "c" in f else f"scale {f['scale']:.3f}")
                            for k, f in fit.items()))
    st.set("alloc", {"mode": "additive", "low_units": sorted(chosen), "predicted": p, "speed_ok": feasible, "order": order,
                     "fit": fit, "values": val, "frontier": [{"promoted": u, "n": i, **q} for u, i, q in frontier]})


# ---------------------------------------------------------------------------------------------------------------------
# progressive allocation: grow from the all-low arm, re-measuring every candidate against the current mix


def gap_score(k, hi, lo, keys=None):
    """fraction of the hi..lo gap still open, averaged over the score terms: 1 = as bad as all-low, 0 = as good as all-high.
    keys: the terms to use (two scores that are subtracted must share them: score_keys of all four measurements)"""
    keys = keys or score_keys(k, hi, lo)
    return sum((k[s] - hi[s]) / max(lo[s] - hi[s], 1e-12) for s in keys) / len(keys)


def guard_rises(before, after, hi, lo):
    """{guard term: rise from before to after as a fraction of its hi..lo gap} for the guards all four carry"""
    return {s: (after[s] - before[s]) / max(lo[s] - hi[s], 1e-12) for s in GUARD_KEYS if all(s in x for x in (before, after, hi, lo))}


def grow_pick(units, low, cands, start, hik, lok, max_size, evaluate, min_gain=0.0, exact=False, log_fn=None, target=None,
              max_steps=None, per_band=False, width=1, evaluate_many=None, mid=None, min_gain_per_gb=None, gain_window=3):
    """Lazy-greedy growth of the raised set. Pure logic (no files), so it can be tested with a fake `evaluate`.

    cands: [{"name", "units"}]; start: bytes of the all-low file; evaluate(raised, cand) -> KLD dict of
    (current mix + cand raised). Gains shrink as more units are raised (measured: two bands ~= the whole
    all-low loss), so the gain a candidate showed in an earlier round is an upper bound; only the top entry is re-measured
    and it is taken once it is still on top. exact=True re-measures every remaining candidate each round instead.
    A candidate that no longer fits --max-size is split into single units that are tried the same way.
    target: stop once the accepted mix measures a KLD mean <= target. max_steps: accept at most this many candidates.
    min_gain_per_gb: a price; stop before the step whose gain per GB (fraction of the gap per 1e9 bytes), as a median
    with the previous gain_window - 1 accepted steps, is below it. The step on top is the best one left per byte (the
    others' gains are bounds), so nothing left is worth the price; the median rides out one noisy probe. The path is the
    one without the price, cut there. Qwen4-35B r2 (12-07): the gap closed grew as 0.31 ln(1 + GB/0.71), so the gains
    per GB fall as 1/GB and the curve has no knee of its own: the price, not the curve, decides the size.
    per_band: rank by gain per candidate instead of per byte (with a band cap, a gate/up band costs one slot like a down band).
    width (int, or a function of the mix size in bytes) + evaluate_many(raised, [cand, ...]) -> [KLD dict, ...]: measure
    that many stale candidates at once, the top entry and the ones below it down to the first that is fresh or does not
    fit. The extra measurements only replace bounds by current values, so the pick is the width=1 pick while gains shrink.
    mid: a type between low and HIGH (--mid): every candidate is then also offered raised to mid only ("<name>@<mid>"),
    and units at mid can still go to HIGH later (that move's earlier gain stays a bound; its bytes shrink). A candidate's
    "to" is the type it raises its units to (HIGH when absent).
    raised = {unit: type} of the units above low; iterated it is the set of raised units, so an evaluate that only knows
    HIGH can treat it as a set. Returns (raised, history); history[i] = {"name", "units", "to", "kld", "size", "gain"}."""
    import heapq
    rank = {low: 0, HIGH: 2, **({mid: 1} if mid else {})}
    raised = {}

    def left(c):   # c with only its units still below its target type
        to = c.get("to", HIGH)
        return {**c, "units": [u for u in c["units"] if rank[raised.get(u, low)] < rank[to]]}

    def nbytes(c):
        to = c.get("to", HIGH)
        return sum(units[u]["n"] * (BPW[to] - BPW[raised.get(u, low)]) for u in c["units"]) / 8

    heap = [(float("-inf"), c["name"], -1, {**c, "to": HIGH}) for c in cands]
    if mid:
        heap += [(float("-inf"), f"{c['name']}@{mid}", -1, {"name": f"{c['name']}@{mid}", "units": c["units"], "to": mid})
                 for c in cands]
    heapq.heapify(heap)
    history = []
    cur, size = lok, start
    while heap and not (target is not None and cur["mean"] <= target) and not (max_steps is not None and len(history) >= max_steps):
        neg, name, stamp, c = heapq.heappop(heap)
        extra = nbytes(c)
        if size + extra > max_size:
            if len(c["units"]) > 1:   # try the pieces; they inherit the bound
                for u in c["units"]:
                    n2 = u if c["to"] == HIGH else f"{u}@{c['to']}"
                    heapq.heappush(heap, (neg, n2, -1, {"name": n2, "units": [u], "to": c["to"]}))
            continue
        if stamp != len(history):   # measured against an older mix: measure again (with the next stale ones if width > 1)
            w = width(size + extra) if callable(width) else width
            batch = [(name, c)]
            while evaluate_many and len(batch) < w and heap and heap[0][2] != len(history)                     and size + nbytes(heap[0][3]) <= max_size:
                _, n2, _, c2 = heapq.heappop(heap)
                batch.append((n2, c2))
            ks = evaluate_many(dict(raised), [b[1] for b in batch]) if len(batch) > 1 else [evaluate(dict(raised), c)]
            for (n2, c2), k in zip(batch, ks):
                ex2 = nbytes(c2)
                sk = score_keys(cur, k, hik, lok)
                gain = gap_score(cur, hik, lok, sk) - gap_score(k, hik, lok, sk)
                if log_fn:
                    log_fn(f"  {n2}: gain {gain:+.4f} of the gap ({gain / ex2 * 1e9:+.5f} per GB), KLD mean {k['mean']:.5f}")
                heapq.heappush(heap, (-gain if per_band else -gain / ex2, n2, len(history), {**c2, "kld": k, "gain": gain}))
            continue
        if c["gain"] <= min_gain:   # best measured candidate does not help any more
            break
        per_gb = c["gain"] / max(extra, 1) * 1e9
        if min_gain_per_gb is not None:
            recent = [h["gain_per_gb"] for h in history[-(gain_window - 1):]] if gain_window > 1 else []
            m = float(np.median(recent + [per_gb]))
            if m < min_gain_per_gb:
                if log_fn:
                    log_fn(f"stop before {name}: {per_gb:+.4f} of the gap per GB, median of the last {len(recent) + 1} "
                           f"steps {m:.4f} < --grow-min-gain-per-gb {min_gain_per_gb}")
                break
        for u in c["units"]:
            raised[u] = c["to"]
        cur, size = c["kld"], size + extra
        history.append({"name": name, "units": list(c["units"]), "to": c["to"], "kld": cur, "size": size, "gain": c["gain"],
                        "gain_per_gb": per_gb})
        if log_fn:
            n_mid = sum(t != HIGH for t in raised.values())
            log_fn(f"accept {name}: {len(raised) - n_mid} units high" + (f", {n_mid} at {mid}" if mid else "") +
                   f", {size / 1e9:.2f} GB, KLD {kld_str(cur)}")
        if mid:   # drop the moves that are done, shrink the ones that overlap; a bound per byte grows with fewer bytes
            heap2 = []
            for neg2, n2, st2, c2 in heap:
                c2 = left(c2)
                if c2["units"]:
                    heap2.append(((-c2["gain"] if per_band else -c2["gain"] / nbytes(c2)) if "gain" in c2 else neg2, n2, st2, c2))
            heap = heap2
            heapq.heapify(heap)
        if exact:   # forget every bound: all remaining candidates are measured again before the next pick
            heap = [(float("-inf"), n, -1, {k2: v for k2, v in cc.items() if k2 not in ("kld", "gain")}) for _, n, _, cc in heap]
            heapq.heapify(heap)
    return raised, history


def stage_grow(args, st, env, flags, affinity):
    import contextlib
    work = Path(args.work)
    arms = st["arms"]["arms"]
    low, mid = st["arms"]["low"], st["arms"].get("mid")
    units = st["inspect"]["units"]
    hik, lok = arms["hi"]["kld"], arms[low]["kld"]
    max_size = parse_size(args.max_size) if args.max_size else float("inf")
    base = size_of(st, set(units), low)
    if base > max_size:
        raise RuntimeError("--max-size is below the all-low size")
    cache = st.d.get("grow_cache", {})   # (current mix, candidate) -> KLD; makes a rerun resume where it stopped
    lo_s, hi_s, *mid_s = stores(args, st, [low, "hi"] + ([mid] if mid else []))
    by_type = {HIGH: hi_s, **({mid: mid_s[0]} if mid else {})}
    stack = contextlib.ExitStack()
    locked = []

    def mix_key(raised):   # units at HIGH by name, the others name@type (a binary run keeps its old keys)
        return ",".join(sorted(u if t == HIGH else f"{u}@{t}" for u, t in raised.items()))

    def evaluate_many(raised, cs):
        keys = [mix_key(raised) + "|" + c["name"] for c in cs]
        todo = [(k, c) for k, c in zip(keys, cs) if k not in cache or lacks_slices(args, st, cache[k])]
        if todo:
            if not locked:
                locked.append(stack.enter_context(GpuLock("v100quant-grow", not args.no_lock)))
            items = []
            for k, c in todo:
                new = {**raised, **{u: c.get("to", HIGH) for u in c["units"]}}
                log(f"probe +{c['name']} on {len(raised)} raised units: {sum(len(units[u]['tensors']) for u in new)} tensors raised")
                items.append((mix_types(lo_s, by_type, new), f"grow-{len(raised)}-{re.sub(r'[^A-Za-z0-9-]', '_', c['name'])}"))

            def done(i, r):
                cache[todo[i][0]] = r
                st.set("grow_cache", cache)
            measure_many(args, st, env, items, done)
        return [cache[k] for k in keys]

    cands = [{"name": b["name"], "units": b["units"]} for b in bands(st, args.band)]
    try:
        raised, history = grow_pick(units, low, cands, base, hik, lok, max_size, lambda a, c: evaluate_many(a, [c])[0],
                                    args.grow_min_gain, args.grow_exact, log, args.target_kld, args.grow_max_bands,
                                    per_band=args.grow_max_bands is not None,
                                    width=lambda size: len(gpu_groups(args, env, size)), evaluate_many=evaluate_many, mid=mid,
                                    min_gain_per_gb=args.grow_min_gain_per_gb, gain_window=args.grow_gain_window)
    finally:
        stack.close()
    split = lambda r: (set(units) - set(r), {u for u, t in r.items() if t != HIGH})   # (low units, mid units)
    low_units, mid_units = split(raised)
    cur = history[-1]["kld"] if history else lok
    shown = lambda k: {s: k[s] for s, _, _ in KLD_SHOW if s in k}
    p = {**perf(st, low_units, mid_units), **shown(cur)}
    tg_min = (1 - args.max_slowdown / 100) * arms["hi"]["bench"]["tg"]
    feasible = p["tg"] >= tg_min
    n_eval = len(cache)
    log(f"chosen: {len(raised) - len(mid_units)} of {len(units)} units high" + (f", {len(mid_units)} at {mid}" if mid else "") +
        f", size {p['size'] / 1e9:.2f} GB, measured KLD {kld_str(p)}, "
        f"tg {p['tg']:.1f} (min {tg_min:.1f}){'' if feasible else ' -> SPEED TARGET MISSED'}; {n_eval} probes in total")
    frontier = [{"promoted": "all-low", "n": 0, **shown(lok), **perf(st, set(units))}]
    now = {}
    for h in history:
        now.update({u: h.get("to", HIGH) for u in h["units"]})
        lo_now, mid_now = split(now)
        frontier.append({"promoted": h["name"], "n": len(now) - len(mid_now), **({"n_mid": len(mid_now)} if mid else {}),
                         **shown(h["kld"]), **perf(st, lo_now, mid_now)})
    order = list(dict.fromkeys([u for h in history for u in h["units"]] + sorted(low_units, key=lambda u: (units[u]["layer"], u))))
    st.set("alloc", {"mode": "progressive", "low_units": sorted(low_units), "mid_units": sorted(mid_units), "mid": mid,
                     "predicted": p, "speed_ok": feasible, "order": order,
                     "fit": {}, "values": {}, "frontier": frontier, "history": history, "probes": n_eval})


def stage_control(args, st, env, flags, affinity):
    """same-size controls spliced from the hi/low arms, measured like the final mix: random sets (the allocation has to
    beat these, or the probing bought nothing) and, if the additive band probes exist, the one-shot additive pick."""
    if args.control_n <= 0:
        st.set("control", {})
        return
    low = st["arms"]["low"]
    units = st["inspect"]["units"]
    al = st["alloc"]
    mid_units = set(al.get("mid_units", ()))
    n_high = len(units) - len(al["low_units"]) - len(mid_units)
    # the allocation's bytes over the all-low file, spent on random units at HIGH (a mid tier counts by its bytes)
    budget = (size_of(st, set(al["low_units"]), low, mid_units, al.get("mid")) - size_of(st, set(units), low)) \
        / ((BPW[HIGH] - BPW[low]) / 8)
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
    todo = [k for k in sets if k not in res or lacks_slices(args, st, res[k]["kld"])]
    if todo:
        lo_s, hi_s = stores(args, st, [low, "hi"])
        with GpuLock("v100quant-control", not args.no_lock):
            def done(i, k):
                hi_units = sets[todo[i]]
                res[todo[i]] = {"n_high": len(hi_units), "size": size_of(st, set(units) - hi_units, low), "kld": k}
                st.set("control_partial", res)
            measure_many(args, st, env, [(mix(lo_s, hi_s, sets[k]), "control-" + k) for k in todo], done)
    log(f"control (allocation has {n_high} units high, KLD mean {al['predicted']['mean']:.5f}): " +
        ", ".join(f"{k} {v['kld']['mean']:.5f}" for k, v in res.items()))
    st.set("control", res)


# ---------------------------------------------------------------------------------------------------------------------
# router calibration: the routers stay F32, so they can be re-fitted to the teacher for free


def lf_text(path):
    """the text with LF line ends: calibration files written before 12-10 have CRLF (Python text mode on Windows), which
    llama perplexity / imatrix read back as LF but llama-router-dump (binary read) fed to the model as \\r\\n tokens,
    so the router and GPTQ calibration saw a \\r before every newline; such a file gets an LF copy beside it"""
    path = Path(path)
    with open(path, "rb") as f:
        if b"\r\n" not in f.read(1 << 20):
            return path
    lf = path.with_name(path.stem + ".lf" + path.suffix)
    if not lf.exists() or lf.stat().st_mtime < path.stat().st_mtime:
        lf.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        log(f"{path.name} has CRLF line ends: router-dump reads the LF copy {lf.name}")
    return lf


def router_dump(args, env, model, calib, outdir, tag, chunks=None, logits=False, inputs=None):
    outdir = Path(outdir)
    if (outdir / "meta.txt").exists():
        return
    calib = lf_text(calib)
    outdir.mkdir(parents=True, exist_ok=True)
    for p in outdir.glob("*.f32"):
        p.unlink()
    run([ROUTER_DUMP, "-m", model, "--rd-text", calib, "--rd-out", outdir, "--rd-chunks", str(chunks or args.router_chunks)]
        + (["--rd-logits"] if logits else []) + (["--rd-inputs", inputs] if inputs else []) + ["-c", "2048", "-b", "2048", "-ngl", "999", "-sm", "layer", "-fa", "on",
                                                 "-lm", "none", "--fit", "off"],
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
    calib = calib_file(st)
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
    log(f"router: KLD {kld_str(st['build']['kld'])} -> {kld_str(k)}")


def gptq_targets(fmap, path, routed_types=("q4_1", "q5_0")):
    """(routed glu groups with a gate/up of one of routed_types in the file, dense glu groups, the dense groups with a
    tensor of one of routed_types) from a fold map: what stage gptq rewrites"""
    want = {QT[t.upper()] for t in routed_types}
    types_ = {t.name: t.tensor_type for t in GGUFReader(path, "r").tensors}
    glu = [g for g in fmap["glu"] if g.get("act") and g.get("gate")]
    routed = [g for g in glu if g["experts"] and any(types_.get(n) in want for n in (g["up"], g["gate"]))]
    dense = [g for g in glu if not g["experts"]]
    return routed, dense, [g for g in dense if any(types_.get(g.get(k)) in want for k in ("up", "gate", "down"))]


def dense_dump_inputs(fmap):
    """the up weights of the dense glu groups in layers without a routed group: llama-router-dump dumps a layer's FFN
    input at its router, so a layer with no router (a dense model, a MoE model's dense layers) needs the input of the
    group's up matmul (--rd-inputs)"""
    import gptq as gq
    glu = [g for g in fmap["glu"] if g.get("act") and g.get("gate")]
    routed_layers = {gq.layer_of(g["up"]) for g in glu if g["experts"]}
    return sorted({g["up"] for g in glu if not g["experts"] and gq.layer_of(g["up"]) not in routed_layers})


def gptq_device(args, env):
    """--gptq-device auto: every launcher GPU when --gptq-python's torch runs a kernel on them, else the CPU (numba)"""
    if args.gptq_device != "auto":
        return args.gptq_device
    devs = gpu_devices(env)
    p = subprocess.run([args.gptq_python, "-c", "import torch; torch.zeros(1, device='cuda').add_(1); "
                                                "print(torch.cuda.device_count())"],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devs)}, capture_output=True, text=True)
    if p.returncode == 0 and p.stdout.strip().isdigit() and int(p.stdout.strip()) >= 1:
        return ",".join(f"cuda:{i}" for i in range(min(len(devs), int(p.stdout.strip()))))
    lines = (p.stderr or p.stdout or "").strip().splitlines()
    why = next((ln for ln in lines if "Error" in ln), lines[-1] if lines else f"exit {p.returncode}")
    log(f"gptq: {args.gptq_python} cannot run torch on the GPUs ({why.strip()}); "
        f"using the CPU path (numba, much slower). Pass --gptq-python with a torch that has sm_70 kernels (cu126 wheels).")
    return "cpu"


def gptq_chunks(args, model, where, copies=1, done=False):
    """the chunk count for the GPTQ dump: --gptq-chunks, or with 0 every chunk of the calibration text (llama-router-dump
    caps the count at what the text holds), at most what fits in 80% of the free space at where once gptq.py's output
    (a copy of model, also in where) has its room. A chunk is 2048 tokens of FFN input (n_embd floats) and router
    logits (n_expert floats) for every layer; copies = 2 with the QEP teacher dump beside it. done: a finished dump is
    there and is reused, so a full disk is no error. Matilda-Quokka-1-40B (12-19): without the output's room the dump
    took the disk and the 32 GB copy failed."""
    r = GGUFReader(model, "r")
    arch = r.fields["general.architecture"].contents()

    def meta(key):
        f = r.fields.get(f"{arch}.{key}")
        return int(f.contents()) if f is not None else 0
    per = copies * 2048 * 4 * meta("block_count") * (meta("embedding_length") + meta("expert_count"))
    free = shutil.disk_usage(where).free - Path(model).stat().st_size
    fit = int(0.8 * max(free, 0) // max(per, 1))
    want = args.gptq_chunks or 1 << 20
    if fit < 1 and not done:
        sys.exit(f"gptq: no room for one calibration chunk of the dump ({per / 2**30:.2f} GiB) and the output "
                 f"({Path(model).stat().st_size / 1e9:.1f} GB) in {where}")
    return max(1, min(want, fit))


def dump_report(logf, requested, asked):
    """log how many calibration chunks llama-router-dump used (its log), and why fewer than the text holds: requested is
    the count passed (after the disk cap), asked is --gptq-chunks (0 = all)"""
    if not Path(logf).exists():
        return
    m = re.search(r"(\d+) tokens, (\d+) chunks of \d+, using (\d+)", Path(logf).read_text(errors="replace"))
    if not m:
        return
    n_tok, n_text, used = map(int, m.groups())
    note = ""
    if used != min(requested, n_text):
        note = f"; a dump already there was used (this run asked for {min(requested, n_text)})"
    elif used < min(asked or n_text, n_text):
        note = f"; {min(asked or n_text, n_text) - used} fewer than asked: the free disk space capped it"
    log(f"gptq: calibration dump of {used} chunks ({n_text} in the text, {n_tok} tokens){note}")


def stage_gptq(args, st, env, flags, affinity):
    """arm-calibrated GPTQ on the file the build (and router) stages left: the routed experts' tensors where they are
    one of --gptq-routed-types (Q4_1, Q5_0), the down too with --gptq-down all, and every tensor of the dense glu groups
    (shared experts), with Hessians from every chunk of the calibration text (--gptq-chunks). Measured on the eval text
    + chat and kept only if the score improves and no guard breaks. Ornith-1.5 / Qwen4-35B Q4_1 arms: KLD mean -8.0% /
    -9.5%, p99.9 flat; Qwen4 Q5_0 arm: KLD mean -5.9%, TV -3.9%, wiki TV -2.0%; Q8_0 experts got worse, hence the type
    filter and the measured accept. Qwen4 r4 (12-15), all 164 chunks + routed down against 40 chunks + gate/up only:
    score -0.040 of the gap, assistant chat KLD -9%, first-token KL -30%, p99.9 flat."""
    import fold as fd
    work = Path(args.work)
    gdir = work / "gptq"
    gdir.mkdir(exist_ok=True)
    before = st.d.get("router") or st["build"]
    cur = before["file"]
    fmap_path = gdir / "fold-map.json"
    if not fmap_path.exists():
        fd.run_fold_map(cur, fmap_path, args.threads, log, lambda c: run(c, None, None, work / "gptq-fold-map.log"))
    fmap = json.loads(fmap_path.read_text())
    if fmap["glu"] and not any(g.get("act") for g in fmap["glu"]):
        sys.exit(f"{fd.FOLD_MAP} predates glu gate/act output: rebuild llama-fold-map")
    rtypes = args.gptq_routed_types
    routed, dense, dense_low = gptq_targets(fmap, cur, rtypes)
    if not routed and not dense_low:
        st.set("gptq", {"skipped": f"no {'/'.join(rtypes)} routed experts or dense glu tensors", "file": cur})
        log(f"gptq: skipped, the file has no {'/'.join(t.upper() for t in rtypes)} routed experts or dense glu tensors "
            f"(--gptq-routed-types; GPTQ made Q8_0 experts worse)")
        return
    out = work / f"{Path(cur).stem}.gptq.gguf"
    if not out.exists() and subprocess.run([args.gptq_python, "-c", "import torch, numba"],
                                           capture_output=True).returncode != 0:
        log(f"gptq: skipped, {args.gptq_python} has no torch + numba (set --gptq-python or $V100QUANT_TORCH_PYTHON to an "
            f"interpreter that has them, or pass --no-gptq)")
        return   # no state: a later run with the interpreter set does the stage
    dump = gdir / "dump"
    prep = st.d.get("prep") or {}
    src, imat = prep.get("src") or args.src, prep.get("imatrix") or st["imatrix"]["file"]
    tdump = gdir / "dump-teacher"
    if not out.exists():
        with GpuLock("v100quant-gptq", not args.no_lock):
            chunks = gptq_chunks(args, cur, work, 2 if args.gptq_qep > 0 else 1, (dump / "meta.txt").exists())
            inputs = dense_dump_inputs(fmap)
            if inputs:
                (gdir / "dump-inputs.txt").write_text("\n".join(inputs) + "\n")
            router_dump(args, env, cur, calib_file(st), dump, "gptq", chunks=chunks, logits=True,
                        inputs=gdir / "dump-inputs.txt" if inputs else None)
            dump_report(work / "router-dump-gptq.log", chunks, args.gptq_chunks)
            qep = []
            if args.gptq_qep > 0:   # the reference's inputs of the same tokens: asymmetric fit (QEP / GPTAQ)
                teacher = args.router_teacher or st["arms"]["arms"]["hi"]["file"]
                router_dump(args, env, teacher, calib_file(st), tdump, "gptq-teacher", chunks=chunks)
                qep = ["--teacher-dump", tdump, "--qep-alpha", str(args.gptq_qep)]
            dev = gptq_device(args, env)
            run([args.gptq_python, HERE / "gptq.py", "run", src, fmap_path, dump, imat, "--arm", f"{cur}={out}",
                 "--device", dev, "--dk", str(args.gptq_dk), "--down", args.gptq_down, "--routed-types", ",".join(rtypes),
                 "--report", work / "gptq-report.json"] + qep + (["--route-weight"] if args.gptq_route_weight else []),
                {"CUDA_VISIBLE_DEVICES": ",".join(gpu_devices(env))} if dev != "cpu" else None, None, work / "gptq.log")
        shutil.rmtree(dump, ignore_errors=True)   # tens of GB
        shutil.rmtree(tdump, ignore_errors=True)
    check_types(out)
    with GpuLock("v100quant-gptq-k", not args.no_lock):
        if lacks_slices(args, st, before["kld"]):   # measured before --indep-text: again, so both sides carry the i_ terms
            before["kld"] = kld(args, st, env, cur, f"{Path(cur).stem}-indep")
            st.set("router" if st.d.get("router") else "build", before)
        k = kld(args, st, env, out, "gptq")
    arms, low = st["arms"]["arms"], st["arms"]["low"]
    s0, s1 = (gap_score(x, arms["hi"]["kld"], arms[low]["kld"]) for x in (before["kld"], k))
    rises = guard_rises(before["kld"], k, arms["hi"]["kld"], arms[low]["kld"])
    pc = paired(k, before["kld"], arms["hi"]["kld"], arms[low]["kld"], shown_keys())
    if pc:
        log(f"gptq vs before, paired 95% intervals (fractions of the gap): {paired_str(pc)}")
    # a guard is broken by a rise above --guard-gap that is not noise (its paired interval above 0, when measured)
    broken = {g: r for g, r in rises.items() if args.guard_gap > 0 and r > args.guard_gap and (not pc or g not in pc or pc[g][1] > 0)}
    kept = s1 < s0 and not broken
    rep = json.loads((work / "gptq-report.json").read_text())
    res = {"file": str(out) if kept else cur, "gptq_file": str(out), "kept": kept, "kld": k,
           "kld_before": before["kld"], "score": s1, "score_before": s0, "score_keys": score_keys(before["kld"], k),
           "guard_rises": rises, "guards_broken": sorted(broken), "paired": pc, "routed_groups": len(routed),
           "dense_groups": len(dense), "dense_low_groups": len(dense_low), "tensors": len(rep["tensors"]),
           "seconds": rep["seconds"]}
    st.set("gptq", res)
    why = "KEPT" if kept else ("rejected (guard " + ", ".join(f"{g} +{r:.2f} of its gap" for g, r in broken.items()) + ")"
                               if s1 < s0 else "rejected") + ", the file before GPTQ stays the result"
    log(f"gptq: {res['tensors']} tensors; KLD {kld_str(before['kld'])} -> {kld_str(k)}; score "
        f"({'+'.join(res['score_keys'])}) {s0:.4f} -> {s1:.4f}; guards " +
        ", ".join(f"{g} {r:+.2f}" for g, r in rises.items()) + f" of the gap: {why}")
    report(args, st)


def final_file(st):
    """the file the run ends with: GPTQ's result if that stage ran, else the router's, else the build's"""
    return (st.d.get("gptq") or st.d.get("router") or st["build"])["file"]


def stage_refusals(args, st, env, flags, affinity):
    """refusals + first-token KL of the abliterated source and of the file the run ends with, on the ablate stage's
    held-out prompts (same rendering, judge and token budget; KL against the original model's first tokens on the
    harmless ones), each from a one-slot server. The ablate stage measures with --parallel slots, where batching moves
    the counts: the same Qwen4 file gave 8/100 there and 6/100 on one slot."""
    import ablate as ab
    abp = st.d.get("ablate_partial") or {}
    if not st.done("ablate") or "rendered" not in abp:
        log("refusals: this work dir has no ablate stage, skipped")
        return
    R = abp["rendered"]
    base_probs = [{int(k): v for k, v in d.items()} for d in abp["base_probs"]]
    rdir = Path(args.work) / "refusals"
    rdir.mkdir(exist_ok=True)
    res = st.d.get("refusals_partial", {})
    for role, path in (("source", st["ablate"]["file"]), ("final", final_file(st))):
        if res.get(role, {}).get("file") == str(path):
            continue
        with GpuLock("v100quant-refusals", not args.no_lock):
            srv = Server(path, env, flags, affinity, args.port, 1, 4096, rdir / f"{role}-server.log", sm="layer")
            try:
                srv.wait()
                with cf.ThreadPoolExecutor(1) as pool:
                    ref, kl, probs, outs = ab.evaluate(srv, pool, [], R["h_ev"], R["s_ev"], base_probs, args.ablate_tokens)
                    th = None
                    if think_weight(args, abp) > 0 and "h_ev_msgs" in R:
                        th, touts = think_check(args, srv, pool, [], R["h_ev_msgs"])
                        (rdir / f"{role}-think-answers.json").write_text(json.dumps(touts, indent=1), encoding="utf-8")
            finally:
                srv.stop()
        (rdir / f"{role}-answers.json").write_text(json.dumps(outs, indent=1), encoding="utf-8")
        res[role] = {"file": str(path), "refusals": ref, "n": len(R["h_ev"]), "kl": kl,
                     "kl_each": [ab.first_token_kl([b], [q]) for b, q in zip(base_probs, probs)],
                     "refused": [bool(ab.is_refusal(o)) for o in outs]}
        if th:
            res[role]["think"] = th
        st.set("refusals_partial", res)
        log(f"refusals {role}: {ref}/{len(R['h_ev'])}, first-token KL {kl:.4f} ({path})"
            + (f"; thinking on: {think_note(th)}" if th else ""))
    s, f = res["source"], res["final"]
    d = np.array(f["kl_each"]) - np.array(s["kl_each"])
    bm = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    pair = list(zip(f["refused"], s["refused"]))
    out = {"source": s, "final": f, "kl_diff": [float(d.mean()), float(lo), float(hi)],
           "only_final": sum(x and not y for x, y in pair), "only_source": sum(y and not x for x, y in pair),
           "both": sum(x and y for x, y in pair)}
    st.set("refusals", out)
    log(f"refusals: final {f['refusals']}/{f['n']} vs source {s['refusals']}/{s['n']} (only final {out['only_final']}, "
        f"only source {out['only_source']}); first-token KL {f['kl']:.4f} vs {s['kl']:.4f}, paired {d.mean():+.4f} "
        f"[{lo:+.4f}, {hi:+.4f}]")
    report(args, st)


def stage_build(args, st, env, flags, affinity):
    work = Path(args.work)
    low = st["arms"]["low"]
    al = st["alloc"]
    out = Path(args.out or (work / "final.gguf"))
    if not out.exists():
        quantize(args, st, full_assign(st, set(al["low_units"]), low, set(al.get("mid_units", ())), al.get("mid")), low, out,
                 "final")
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

    def num(k, s, d):   # a KLD term, or - when the measurement predates it
        return f"{k[s]:.{d}f}" if s in k else "-"
    ib = st.d.get("indepbase")
    has_ind = "i_tv" in b["kld"]
    has_tool = "t_tv" in b["kld"]
    tb = st.d.get("tools") or {}

    def ind_cols(k):   # "" when the run has no --indep-text / tool-call slice terms
        return (f" {num(k, 'i_mean', 5)} | {num(k, 'i_tv', 5)} |" if has_ind else "") + \
            (f" {num(k, 't_mean', 5)} | {num(k, 't_tv', 5)} |" if has_tool else "")
    ind_h = (" indep KLD | indep TV |" if has_ind else "") + (" tool KLD | tool TV |" if has_tool else "")
    ind_s = ("---|---|" if has_ind else "") + ("---|---|" if has_tool else "")
    mid = al.get("mid")
    L = [f"# v100quant report: {Path(args.src).name}", "",
         f"Low type: **{low}**" + (f" (IQ4_NL only if its tg is within {args.iq4nl_tol}% of Q4_1 and its KLD lower). "
                                    if low_type(args) == LOW else " (--low). ") +
         (f"Mid type: **{mid}** (its tg within {args.mid_tol}% of the low arm's). " if mid else "") + "High type: q8_0.", ""]
    if has_chat:
        L += [f"Chat = mean first-token KL of the reply over {n_chat} self-generated user turns (vs the source), flips = "
              f"turns whose top first token changed.", ""]
    if has_tool and tb.get("eval"):
        L += [f"Tool = KLD mean and TV against the source on {tb['eval']['docs']} self-generated tool-call sessions "
              f"(~{tb['eval']['tokens']} tokens, {tb['eval']['calls']} tool calls; the tools stage).", ""]
    if has_ind and ib:
        L += [f"Indep = KLD mean and TV against the source on {ib['chunks']} chunks of {Path(ib['text']).name} "
              f"(--indep-text: human-written, another domain than the self-generated eval chats).", ""]
    L += [f"Score: {' + '.join(score_keys(b['kld'], *(r['kld'] for r in arms.values())))} as fractions of the all-high.."
          f"all-low gap; guards (reported, GPTQ may not raise them by more than {args.guard_gap} of their gap): "
          f"{', '.join(GUARD_KEYS)}. TV = mean total variation per token. The eval chats"
          f"{' and the tool-call slice' if has_tool else ''} score "
          f"{'the assistant turns only' if kld_tokens_of(b['kld']) == 'assistant' else 'every token'} (--kld-tokens).", ""]
    L += ["| file | size GB | KLD mean | TV | KLD 99.9% | same top % |" + (" chat KL | flips |" if has_chat else "") + ind_h +
          " tg t/s | pp t/s |", "|---|---|---|---|---|---|" + ("---|---|" if has_chat else "") + ind_s + "---|---|"]
    for tag, r in arms.items():
        L.append(f"| arm {tag} | {r['size'] / 1e9:.2f} | {r['kld']['mean']:.5f} | {num(r['kld'], 'tv', 5)} | {r['kld']['p999']:.4f} | "
                 f"{r['kld']['same_top']:.2f} |{chat_cols(r['kld'])}{ind_cols(r['kld'])} {r['bench']['tg']:.1f} | "
                 f"{r['bench']['pp']:.0f} |")
    L.append(f"| **final** | {b['size'] / 1e9:.2f} | {b['kld']['mean']:.5f} | {num(b['kld'], 'tv', 5)} | {b['kld']['p999']:.4f} | "
             f"{b['kld']['same_top']:.2f} |"
             f"{chat_cols(b['kld'])}{ind_cols(b['kld'])} {b['tg']:.1f} (hi {b['tg_hi']:.1f}, {100 * (b['tg'] / b['tg_hi'] - 1):+.1f}%) | {b['pp']:.0f} |")
    pc = paired(b["kld"], arms["hi"]["kld"], arms["hi"]["kld"], arms[low]["kld"], shown_keys())
    if pc:
        L += ["", "Final vs the all-high arm, paired over the same tokens / prompts (fractions of the all-high..all-low gap, "
                  "95% bootstrap interval): " + paired_str(pc) + "."]
    p = al["predicted"]
    L += ["", f"Predicted for the final mix: KLD {kld_str(p)}, tg {p['tg']:.1f}, "
              f"size {p['size'] / 1e9:.2f} GB. Speed target {'met' if b['tg'] >= (1 - args.max_slowdown / 100) * b['tg_hi'] else 'MISSED'} "
              f"(max slowdown {args.max_slowdown}%).", "",
          "## Units kept at q8_0 (most valuable first)", ""]
    mids = set(al.get("mid_units", ()))
    high = [u for u in al["order"] if u not in set(al["low_units"]) and u not in mids]
    L.append(", ".join(high) if high else "(none)")
    if mid:
        L += ["", f"## Units at {mid} (most valuable first)", "", ", ".join(u for u in al["order"] if u in mids) or "(none)"]
    L += ["", "## Frontier (" + ("measured" if al.get("mode") == "progressive" else "predicted") + ")", "",
          "| units high" + (f" + at {mid}" if mid else "") + " | size GB | KLD mean | TV | KLD 99.9% | tg |", "|---|---|---|---|---|---|"]
    fr = al["frontier"]
    step = max(1, len(fr) // 16)
    for f in fr[::step] + ([fr[-1]] if (len(fr) - 1) % step else []):
        L.append(f"| {f['n']}" + (f" + {f.get('n_mid', 0)}" if mid else "") + f" | {f['size'] / 1e9:.2f} | {f['mean']:.5f} | "
                 f"{num(f, 'tv', 5)} | {num(f, 'p999', 4)} | {f['tg']:.1f} |")
    rt = st.d.get("router")
    if rt:
        L += ["", "## Router calibration", "",
              f"F32 routers refitted to the all-high arm's routing ({len(rt['rounds'])} round(s), "
              f"{sum(r['layers_changed'] for r in rt['rounds'])} router changes), file `{rt['file']}`.", "",
              "| | KLD mean | TV | KLD 99.9% | same top % |", "|---|---|---|---|---|",
              f"| before | {rt['kld_before']['mean']:.5f} | {num(rt['kld_before'], 'tv', 5)} | {rt['kld_before']['p999']:.4f} | "
              f"{rt['kld_before']['same_top']:.2f} |",
              f"| after | {rt['kld']['mean']:.5f} | {num(rt['kld'], 'tv', 5)} | {rt['kld']['p999']:.4f} | {rt['kld']['same_top']:.2f} |"]
    gq = st.d.get("gptq")
    if gq and gq.get("skipped"):
        L += ["", "## GPTQ", "", f"Skipped: {gq['skipped']}."]
    elif gq:
        L += ["", "## GPTQ", "",
              f"Arm-calibrated GPTQ on {gq['tensors']} tensors (Q4_1 gate/up of {gq['routed_groups']} routed groups, "
              f"{gq['dense_groups']} dense groups), {gq['seconds']:.0f} s: "
              f"**{'kept' if gq['kept'] else 'rejected'}** (score {gq['score_before']:.4f} -> {gq['score']:.4f}"
              + (f"; guard {', '.join(gq['guards_broken'])} broken" if gq.get("guards_broken") else "") + "), "
              f"file `{gq['gptq_file']}`." + (f" Paired, after - before: {paired_str(gq['paired'])}." if gq.get("paired") else ""), "",
              "| | KLD mean | TV | KLD 99.9% | same top % |" + (" chat KL | flips |" if has_chat else "") + ind_h,
              "|---|---|---|---|---|" + ("---|---|" if has_chat else "") + ind_s]
        for name, k in (("before", gq["kld_before"]), ("after", gq["kld"])):
            L.append(f"| {name} | {k['mean']:.5f} | {num(k, 'tv', 5)} | {k['p999']:.4f} | {k['same_top']:.2f} |{chat_cols(k)}"
                     f"{ind_cols(k)}")
    rf = st.d.get("refusals")
    if rf:
        s, f, kd = rf["source"], rf["final"], rf["kl_diff"]
        base = (st.d.get("ablate") or {}).get("base_refusals")
        L += ["", "## Refusals (one slot)", "",
              f"The ablate stage's {s['n']} held-out harmful prompts (ablate.py's refusal judge, {args.ablate_tokens} "
              f"tokens each" + (f"; the original model refuses {base}/{s['n']}" if base is not None else "") +
              f") and the first-token KL against the original model on its {len(s['kl_each'])} held-out harmless "
              f"prompts, from a one-slot server (with several slots batching moves the counts by a few).", "",
              "| file | refusals | first-token KL |", "|---|---|---|",
              f"| abliterated source `{Path(s['file']).name}` | {s['refusals']}/{s['n']} | {s['kl']:.4f} |",
              f"| final `{Path(f['file']).name}` | {f['refusals']}/{f['n']} | {f['kl']:.4f} |", "",
              f"Paired: first-token KL final - source {kd[0]:+.4f} [{kd[1]:+.4f}, {kd[2]:+.4f}]; refused only by the final "
              f"file {rf['only_final']}, only by the source {rf['only_source']}, by both {rf['both']}."]
    ctl = st.d.get("control") or {}
    if ctl:
        L += ["", f"## Control: same-size mixes (allocation mode: {al.get('mode', 'additive')}, "
                  f"{al.get('probes', 'n/a')} probes)", "",
              "| mix | units high | size GB | KLD mean | TV | KLD 99.9% |" + (" chat KL | flips |" if has_chat else "") + ind_h,
              "|---|---|---|---|---|---|" + ("---|---|" if has_chat else "") + ind_s,
              f"| **allocation** (measured on the final file) | {len(units) - len(al['low_units']) - len(mids)}"
              + (f" + {len(mids)} at {mid}" if mid else "") + f" | {b['size'] / 1e9:.2f} | "
              f"{b['kld']['mean']:.5f} | {num(b['kld'], 'tv', 5)} | {b['kld']['p999']:.4f} |{chat_cols(b['kld'])}{ind_cols(b['kld'])}"]
        for name, c in ctl.items():
            L.append(f"| {name} | {c['n_high']} | {c['size'] / 1e9:.2f} | {c['kld']['mean']:.5f} | {num(c['kld'], 'tv', 5)} | "
                     f"{c['kld']['p999']:.4f} |{chat_cols(c['kld'])}{ind_cols(c['kld'])}")
    if al.get("history"):
        L += ["", "## Growth steps (progressive)", "",
              "| step | candidate | units | gap closed | KLD mean | TV |" + (" chat KL | flips |" if has_chat else "") + ind_h +
              " size GB |", "|---|---|---|---|---|---|" + ("---|---|" if has_chat else "") + ind_s + "---|"]
        for i, h in enumerate(al["history"], 1):
            L.append(f"| {i} | {h['name']} | {len(h['units'])} | {h['gain']:.4f} | {h['kld']['mean']:.5f} | {num(h['kld'], 'tv', 5)} |"
                     f"{chat_cols(h['kld'])}{ind_cols(h['kld'])} {h['size'] / 1e9:.2f} |")
    L += ["", "## Lint of the source", ""] + [f"- {i}" for i in st["inspect"]["issues"][:40]]
    _ = units
    (work / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report -> {work / 'report.md'}")


STAGES = ["ablate", "inspect", "gen", "tools", "imatrix", "kldbase", "indepbase", "chatbase", "prep", "arms", "probe", "alloc", "grow",
          "control", "build", "router", "gptq", "refusals", "q8diag"]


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
    r.add_argument("--exact-scales", action=argparse.BooleanOptionalAction, default=None,
                   help="quantize with GGML_QUANT_EXACT=2: imatrix-only weights; q4_1 blocks get the exact scale search / "
                        "refinement (test-ornith all-q4_1 arm: KLD mean 0.02131 -> 0.02066), q8_0 blocks a least-squares "
                        "scale search (Qwen4 all-q8_0 arm: TV -0.04 of the gap, borderline; ~3x quantize time); same "
                        "file size and speed. Default on (Qwen4 k09s with GPTQ: TV -0.134 of the gap vs neither, the two "
                        "add up); a work dir whose arms exist keeps what they were built with, so mixes match their arms")
    r.add_argument("--fold", action="store_true",
                   help="prep: fold AWQ-style column scales into norm weights / GLU up rows before quantizing (exact rewrite, "
                        "found from the compute graph; needs a float source, writes <work>/prep.gguf)")
    r.add_argument("--fold-types",
                   help="prep: quant types the scale search scores for tensors whose type the mix decides (default: q8_0 and "
                        "the low-type candidates)")
    r.add_argument("--fold-threads", type=int, default=16, help="prep: worker processes of the scale search")
    r.add_argument("--fold-out", help="prep: path of the rewritten source (default <work>/prep.gguf)")
    r.add_argument("--f16-floats", action="store_true",
                   help="prep: F32 tensors that llama-quantize copies unchanged and that only matmuls / row gathers read "
                        "(MoE routers) become F16 (Ornith: KLD +5%%, p99.9 +12..17%%, pp +6%%, tg flat; off by default). "
                        "BF16 ones are always retyped: F16 for those, F32 for the rest")
    r.add_argument("--imatrix-shrink", type=float, default=0.0,
                   help="prep: pull each expert's imatrix toward the pool of all experts with this many pseudo-tokens "
                        "(0 = off; rarely routed experts otherwise quantize against a handful of tokens)")
    r.add_argument("--router", action="store_true", help="after build: calibrate the F32 routers against the all-high arm")
    r.add_argument("--router-chunks", type=int, default=24, help="2048-token calibration chunks dumped (x 2048 x 4 B x layers on disk)")
    r.add_argument("--router-rounds", type=int, default=1, help="dump + fit rounds (each re-dumps the patched student)")
    r.add_argument("--router-teacher", help="teacher GGUF (default: the all-high arm)")
    r.add_argument("--router-device", default="cpu", help="torch device of the fit")
    r.add_argument("--router-iters", type=int, default=80)
    r.add_argument("--router-lam", type=float, default=1e-3)
    r.add_argument("--router-diag", action="store_true", help="only print how far the student's routing is from the teacher's")
    r.add_argument("--gptq", action=argparse.BooleanOptionalAction, default=True,
                   help="after build (and router): arm-calibrated GPTQ on the Q4_1 / Q5_0 routed gate/up and the shared "
                        "experts (gptq.py), kept only if the KLD score improves; skipped for files without such experts "
                        "and when --gptq-python has no torch + numba (default on; --no-gptq)")
    r.add_argument("--gptq-routed-types", default=["q4_1", "q5_0"],
                   type=lambda v: [x.strip().lower() for x in v.split(",") if x.strip()],
                   help="routed expert types whose gate/up GPTQ rewrites (q4_1, q5_0, q8_0; comma list): Q4_1 helped "
                        "(Qwen4 KLD -9.5%%), Q5_0 too (Qwen4 all-Q5_0 arm 12-07: KLD -5.9%%, score -0.069 of the gap "
                        "[-0.098, -0.041]), Q8_0 got worse")
    r.add_argument("--gptq-python", default=os.environ.get("V100QUANT_TORCH_PYTHON", sys.executable),
                   help="interpreter with torch + numba for gptq.py (default: $V100QUANT_TORCH_PYTHON or this one); "
                        "the GPU path needs a torch with sm_70 kernels on Volta (cu126 wheels; cu128 has none)")
    r.add_argument("--gptq-device", default="auto", help="auto (the launcher's GPUs if that torch runs on them, else "
                                                         "cpu), cpu, or a torch device list such as cuda:0,cuda:1")
    r.add_argument("--gptq-chunks", type=int, default=0,
                   help="2048-token calib chunks the GPTQ Hessians come from; 0 = every chunk of the calibration text. "
                        "The dump (FFN inputs + router logits of every layer, deleted after) is capped to 80%% of the "
                        "free space in the work dir: ~0.75 GB a chunk on Qwen4-35B. Qwen4 r4 (12-15): 40 chunks gave "
                        "~1.2-1.7k calibration tokens per expert for 2048 inputs and GPTQ overfit; all 164 chunks with "
                        "--gptq-down all: score -0.040 of the gap, assistant chat KLD -9%%, first-token KL -30%%")
    r.add_argument("--gptq-down", choices=["all", "dense", "none"], default="all",
                   help="which down tensors GPTQ rounds: all (the routed experts' too), dense (shared experts only; the "
                        "default before 12-15, when 24-40 chunks made the routed down's 99.9%% tail +35%%) or none. Qwen4 "
                        "r4 with all 164 chunks: all vs dense score -0.037 of the gap; 164 chunks with dense = 40 chunks")
    r.add_argument("--gptq-dk", type=float, default=1024.0, help="GPTQ diagonal shrinkage in pseudo-tokens")
    r.add_argument("--gptq-route-weight", action="store_true",
                   help="GPTQ: routed experts weight each calibration token by its routing weight squared")
    r.add_argument("--gptq-qep", type=float, default=0.0,
                   help="GPTQ: asymmetric fit toward the all-high arm (or --router-teacher), dumped over the same "
                        "calibration chunks: each tensor moves by this share of the least-squares correction for the "
                        "error its inputs already carry, then GPTQ rounds it (QEP / GPTAQ); 0 = plain GPTQ")
    r.add_argument("--grow-min-gain", type=float, default=0.0,
                   help="progressive: stop when the best candidate closes less than this fraction of the hi..low KLD gap "
                        "(per step, whatever its size; --grow-min-gain-per-gb prices the bytes)")
    r.add_argument("--grow-min-gain-per-gb", type=float,
                   help="progressive: a price per GB; stop before the step whose gain per GB (fraction of the hi..low gap "
                        "per 1e9 bytes, median with the previous --grow-gain-window - 1 accepted steps) is below it. With "
                        "--max-size, whichever comes first. Qwen4-35B r2 (12-07): 0.10 -> 47.4 GB, 0.05 -> 49.6 GB, "
                        "0.04 -> 50.4 GB; its 51G cap came to ~0.03")
    r.add_argument("--grow-gain-window", type=int, default=3,
                   help="progressive: accepted steps in the --grow-min-gain-per-gb median (1 = the step alone)")
    r.add_argument("--target-kld", type=float,
                   help="progressive: stop raising units once the measured KLD mean is at or below this")
    r.add_argument("--grow-max-bands", type=int,
                   help="progressive: raise at most this many bands to high (stops before --target-kld if it comes first); "
                        "candidates are then ranked by gain per band instead of per GB")
    r.add_argument("--grow-exact", action="store_true",
                   help="progressive: re-measure every remaining candidate each round (default: lazy, only the top one)")
    r.add_argument("--control-n", type=int, default=1,
                   help="random same-size allocations measured as a control (0 = skip); also the additive pick when "
                        "its band probes exist")
    r.add_argument("--calib-tokens", type=int, default=250_000,
                   help="tokens of calibration chats (the file's own tokens; before 12-06 the count also took the earlier "
                        "turns, and 400k gave ~245k)")
    r.add_argument("--eval-tokens", type=int, default=32_000,
                   help="tokens of eval chats: 32k = 15 chunks of 2048 (10 before 12-06, when the same setting wrote ~21k)")
    r.add_argument("--kld-ctx", type=int, default=2048)
    r.add_argument("--indep-text", default="auto",
                   help="human-written text from another domain: every KLD also runs on its first --indep-chunks chunks "
                        "(terms i_mean, i_tv, ...), the default score becomes tv + i_tv and i_p999 a guard. The eval and "
                        "calibration chats come from the model itself, so gains measured only there can be domain fit "
                        "(Qwen4: GPTQ TV -0.157 of the gap on them, -0.032 on wiki). auto (default): the text of the "
                        "indep base in state, else wiki.test.raw beside this folder or in wikitext-2-raw/ there "
                        "(scripts/get-wikitext-2.sh), else off; none = off")
    r.add_argument("--indep-chunks", type=int,
                   help="chunks of --kld-ctx tokens of --indep-text (default: those of the indep base in state, else 20 = "
                        "20,460 scored tokens; ~40 s more per measurement)")
    r.add_argument("--score", type=lambda v: tuple(x for x in v.split(",") if x), default=None,
                   help="KLD terms of the allocation / growth / GPTQ score, each as a fraction of its hi..low gap, averaged "
                        "(mean, tv, p99, p999, max, chat, and i_ + a text term with --indep-text); default tv, or tv,i_tv "
                        "with --indep-text (the mean follows a few knife-edge tokens)")
    r.add_argument("--guard-gap", type=float, default=0.5,
                   help="GPTQ is rejected when it raises p99.9, chat or i_p999 by more than this share of their hi..low gap, "
                        "even if the score improves (Qwen4 noise: whole-mix 95%% intervals reach about 0.3); 0 = off")
    r.add_argument("--tool-calib-tokens", type=int, default=80_000,
                   help="tokens of self-generated tool-call sessions appended to the calibration chats (stage tools; 0 = none)")
    r.add_argument("--tool-eval-tokens", type=int, default=32_000,
                   help="tokens of the held-out tool-call slice: every KLD also runs on it (terms t_mean, t_tv, ...), t_tv "
                        "joins the default score and t_p999 the guards (stage tools; 0 = off)")
    r.add_argument("--kld-tokens", choices=["assistant", "all"], default=None,
                   help="tokens of the eval chats and the tool-call slice that the text KLD terms score: assistant = the "
                        "model's own turns (reply, thought, tool calls, end of turn), found from the chat template by "
                        "llama perplexity; all = every token, prompts and tool results too (before 12-15; on the Qwen4 r4 "
                        "tool slice those were 63%% of the tokens and 97%% of its KLD). Default assistant for a new work "
                        "dir; one whose arms are measured keeps what they used (switch with --stage arms --redo, later "
                        "stages then measure again what they reuse). The ARA finalists' yardstick (--ara-yard-chunks) "
                        "scores the chat text of its replies the same way")
    r.add_argument("--chat-prompts", type=int, default=512,
                   help="self-generated user turns (half of them one-sentence instructions) whose first reply token is scored "
                        "in every KLD (0 = text KLD only)")
    r.add_argument("--bench-pp", type=int, default=4096)
    r.add_argument("--parallel", type=int, default=8)
    r.add_argument("--port", type=int, default=18199, help="first port of the one-slot chat servers (one per GPU group)")
    r.add_argument("--gpu-groups", default="auto",
                   help="measure on this many GPU groups at once (auto: as many as hold the model; 1 = all GPUs, one job "
                        "at a time)")
    r.add_argument("--threads", type=int, default=36)
    r.add_argument("--low", choices=["q4_1", "q5_0", "q5_1"], default=LOW,
                   help="the low type of the mix, the all-low arm that grow raises to Q8_0 (default q4_1; IQ4_NL and "
                        "--mid are only tried above it: IQ4_NL only for q4_1, --mid only if wider)")
    r.add_argument("--iq4nl", action=argparse.BooleanOptionalAction, default=True,
                   help="also build an all-IQ4_NL arm; it replaces Q4_1 as the low type only if no slower and better")
    r.add_argument("--iq4nl-tol", type=float, default=2.0, help="tg loss vs the Q4_1 arm that IQ4_NL may cost, percent")
    r.add_argument("--mid", choices=["q5_0", "q5_1", "none"], default="q5_0",
                   help="(--mode progressive) a type between the low type and Q8_0: an all-<mid> arm is built and measured "
                        "too, and if its tg is within --mid-tol %% of the low arm and its score better, grow may raise each "
                        "band to it, or to Q8_0, by measured gain per byte")
    r.add_argument("--mid-tol", type=float, default=2.0, help="tg loss vs the low arm that the --mid type may cost, percent")
    r.add_argument("--no-lock", action="store_true", help="do not use the GPU 0-3 ticket queue")
    r.add_argument("--abliterate", action="store_true", help="heretic-style refusal ablation before quantizing")
    r.add_argument("--harmful", help="harmful prompts, one per line (abliterate)")
    r.add_argument("--harmless", help="harmless prompts, one per line (abliterate)")
    r.add_argument("--ablated-out", help="abliterated full-precision GGUF (default: <work>/ablated.gguf)")
    r.add_argument("--max-kl", type=float, default=0.1, help="first-token KL budget on harmless prompts")
    r.add_argument("--ablate-train", type=int, default=400)
    r.add_argument("--ablate-eval", type=int, default=100, help="held-out harmful prompts (refusal count)")
    r.add_argument("--ablate-kl-prompts", type=int, default=300,
                   help="held-out harmless prompts for the first-token KL, requested one at a time (= one slot). Qwen4-35B "
                        "12-07: 95%% interval of the mean KL +-45%% on 100 prompts, +-25%% on 300; 28 s per trial for 300")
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
    r.add_argument("--ablate-method", choices=["project", "ara"], default="project",
                   help="project: rank-1 directional projection (ablate.py); ara: arbitrary-rank ablation (ara.py, "
                        "heretic's ARA as in Qwen4 Rebel; needs --gptq-python's torch)")
    r.add_argument("--ara-points", type=int, default=4, help="(ara) fit points, each fitted on all layers")
    r.add_argument("--ara-trials", type=int, default=6, help="(ara) layer-range / strength trials per fit point")
    r.add_argument("--ara-seed", type=lambda v: None if v.strip().lower() in ("", "none") else json.loads(v),
                   default={"w_steer": 6e-4, "c": 0.49, "k": 15},
                   help="(ara) JSON {w_steer, c, k} of fit point 0, or 'none' for a random one. Default: Qwen4 "
                        "Rebel-AllExperts' heretic ARA parameters (w_steer / w_pres 6e-4, c .49, k 15); on Qwen4 layers "
                        "19-36 x1.0 they read 6/100 refusals at first-token KL .203, x0.75 12/100 at .140")
    r.add_argument("--ara-range", type=lambda v: [float(x) for x in v.split(",")], default=[0.475, 0.925],
                   help="(ara) layers of the first trial as depth fractions start,end (end exclusive); the default is "
                        "Rebel's 19-36 of 40 layers")
    r.add_argument("--ara-max-rel", type=float, default=2.0,
                   help="(ara) a fit point whose largest |BA| / |W| is above this gets no trials (healthy Qwen4 fits "
                        "stay under 0.75; a diverged one read 3e9)")
    r.add_argument("--ara-finalists", type=int, default=2,
                   help="(ara) best trials re-checked with thinking on over every harmful eval prompt before the pick "
                        "(a search trial's check uses --ablate-think-prompts of them); also the most near ties the "
                        "yardstick measures")
    r.add_argument("--ara-yard-chunks", type=int, default=20,
                   help="(ara) chunks of --kld-ctx of each yardstick text (the source's replies to the harmless eval "
                        "prompts, and --indep-text) when finalists tie: KLD of the source with the trial's LoRA against "
                        "the source, on Qwen4-35B F16 ~4 min per finalist plus ~11 min once for the source's replies "
                        "and the two bases (~10 GB each in --scratch, deleted after); 0 = off. The first-token KL of the search missed a +33%% whole-reply KLD "
                        "on Qwen4 (12-09)")
    r.add_argument("--ara-yard-tie", type=float, default=0.03,
                   help="(ara) finalists whose refusal measure (no-think refusal rate, with thinking on the "
                        "--ablate-think-weight mean of it and the thinking-on failure rate) is within this of the best "
                        "are a tie the yardstick breaks (lowest mean KLD); 0.03 = 3 points of 100 prompts")
    r.add_argument("--ara-rank", type=int, default=50, help="(ara) LoRA rank of the fitted edit")
    r.add_argument("--ablate-think", action=argparse.BooleanOptionalAction, default=True,
                   help="also judge thinking-on replies to the harmful eval prompts (when the template renders a "
                        "thinking-on prompt that differs from the no-think one): the refusal in the first --ablate-tokens "
                        "of the answer after a thought cut at --ablate-think-budget tokens, and loops; in the search "
                        "score, the pick, the baked-file check and the refusals stage")
    r.add_argument("--ablate-think-budget", type=int, default=512,
                   help="thought tokens before the server forces the end of the thought")
    r.add_argument("--ablate-think-prompts", type=int, default=50,
                   help="harmful prompts in a search trial's thinking-on check (the baked file and the refusals stage use "
                        "all of them)")
    r.add_argument("--ablate-think-weight", type=float, default=0.5,
                   help="share of the thinking-on failures (refusals + loops) in the search score and the pick")
    r.add_argument("--ablate-slots", type=int, default=0,
                   help="slots of the ablate stage's servers and requests in flight (default --parallel); the refusals "
                        "stage stays on one slot. Qwen4-35B ARA trial (12-09): 8 slots 309 s, 32 slots 273 s (-12%%), same "
                        "KL; the refusal counts move by batching noise, so a search keeps one value throughout")
    r.add_argument("--ablate-think-kwargs", default="",
                   help="chat template kwargs (JSON) of the thinking-on rendering; default: the template's own default")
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
    a.gpu_nofit = {}                    # GPU group size -> smallest model bytes that ran out of memory on it
    for tool in (LLAMA, SERVER, BENCH, IMATRIX):
        if not tool.exists():
            sys.exit(f"missing {tool}")
    stages = [a.stage] if a.stage else STAGES
    ib = st.d.get("indepbase")
    a.ara_yard_text = None   # the ARA yardstick's second text: --indep-text even when this run measures without it
    if a.indep_text in ("none", ""):
        a.indep_text = None
    elif a.indep_text == "auto":   # the base's own text, else a wikitext-2 test split beside the repo, else off
        cands = ([Path(ib["text"])] if ib else []) + [HERE.parent / "wiki.test.raw",
                                                      HERE.parent / "wikitext-2-raw" / "wiki.test.raw"]
        a.indep_text = a.ara_yard_text = next((str(p) for p in cands if p.is_file()), None)
        if not a.indep_text:
            log("indep text: no wiki.test.raw found (scripts/get-wikitext-2.sh fetches it); scoring on the self-generated "
                "eval chats only")
        elif not ib and a.stage and a.stage != "indepbase":
            log(f"indep text: this work dir has no indep base yet, so this stage measures without {a.indep_text} "
                f"(--stage indepbase adds it)")
            a.indep_text = None
    elif not Path(a.indep_text).is_file():
        sys.exit(f"--indep-text: no file {a.indep_text}")
    else:
        a.ara_yard_text = a.indep_text
    if a.indep_chunks is None:
        same = ib and a.indep_text and Path(ib["text"]) == Path(a.indep_text).resolve()
        a.indep_chunks = ib.get("chunks_req", ib["chunks"]) if same else 20
    if not a.stage:
        drop = {"probe", "alloc"} if a.mode == "progressive" else {"grow"}
        if not a.router:
            drop = drop | {"router"}
        if not a.gptq:
            drop = drop | {"gptq"}
        if not a.abliterate and not st.done("ablate"):
            drop = drop | {"refusals"}
        drop = drop | {"q8diag"}
        if not a.indep_text:
            drop = drop | {"indepbase"}
        if a.tool_calib_tokens <= 0 and a.tool_eval_tokens <= 0:
            drop = drop | {"tools"}
        stages = [x for x in stages if x not in drop]
    if a.stage == "indepbase" and not a.indep_text:
        sys.exit("--stage indepbase needs --indep-text (none found)")
    if a.indep_text and "indepbase" not in stages and not ib:
        sys.exit("--indep-text: its KLD base does not exist yet; run --stage indepbase first")
    if a.indep_text and ib and not (a.stage == "indepbase" and a.redo) and \
            (Path(ib["text"]) != Path(a.indep_text).resolve() or ib.get("chunks_req", ib["chunks"]) != a.indep_chunks):
        sys.exit(f"--indep-text / --indep-chunks differ from the indep base in state ({ib['text']}, "
                 f"{ib.get('chunks_req', ib['chunks'])} chunks): rerun with --stage indepbase --redo")
    global SCORE_KEYS
    tl = st.d.get("tools") or {}
    tool_slice = a.tool_eval_tokens > 0 and (bool(tl.get("base")) or ("tools" in stages and not tl.get("skipped")))
    if a.score is None:
        a.score = (("tv", "i_tv") if a.indep_text else ("tv",)) + (("t_tv",) if tool_slice else ())
    bad = [s for s in a.score if (s[2:] if s[:2] in ("i_", "t_") else s) not in KLD_KEYS and s != "chat"
           or s.endswith("same_top") or (s.startswith("i_") and not a.indep_text) or (s.startswith("t_") and not tool_slice)]
    if bad or not a.score:
        sys.exit(f"--score: unknown terms {bad}; use mean, tv, p99, p999, max, chat (i_mean, i_tv, ... with --indep-text, "
                 f"t_mean, t_tv, ... with the tool-call slice)")
    SCORE_KEYS = a.score
    # KLD tokens: every score is a fraction of the arms' gap, so a work dir keeps what its arms scored; assistant if none
    arms_done = st["arms"]["arms"] if st.done("arms") else {}
    arms_part = st.d.get("arms_partial") or {}
    used = kld_tokens_of(next(iter(arms_done.values()))["kld"]) if arms_done else None
    if a.kld_tokens is None:
        a.kld_tokens = used or (kld_tokens_of(next(iter(arms_part.values()))["kld"]) if arms_part else "assistant")
    elif used and a.kld_tokens != used and not (a.stage == "arms" and a.redo):
        sys.exit(f"--kld-tokens {a.kld_tokens}: the arms of this work dir scored {used} tokens of the chat texts; switch "
                 f"with --stage arms --redo --kld-tokens {a.kld_tokens} first")
    # exact scales: on for a new work dir; a mix is spliced from its arms' stores, so it follows what they were built with
    built = (st.d.get("quantize") or {}).get("exact_scales")
    if built is None and (st.done("arms") or "arms_partial" in st.d or any(Path(a.work).glob("arm-*.gguf"))):
        built = False   # arms from before 12-07 record nothing: plain unless --exact-scales was given then
    if a.exact_scales is None:
        a.exact_scales = True if built is None else built
    elif built is not None and a.exact_scales != built:
        log(f"warning: --{'' if a.exact_scales else 'no-'}exact-scales differs from the arms in this work dir (built "
            f"{'with' if built else 'without'}): new quantizations will not match the arm stores they are measured against")
    log(f"exact scales {'on' if a.exact_scales else 'off'}; GPTQ {'on' if a.gptq else 'off'}; indep text "
        f"{a.indep_text + f' ({a.indep_chunks} chunks)' if a.indep_text else 'off'}; score {' + '.join(SCORE_KEYS)}; "
        f"chat texts score {a.kld_tokens} tokens")
    if not a.abliterate:
        stages = [x for x in stages if x != "ablate"]
    elif not (a.harmful and a.harmless) and not st.done("ablate"):
        sys.exit("--abliterate needs --harmful and --harmless prompt files")
    bg = {}
    for s in stages:
        if st.done("ablate") and s != "ablate":
            a.src = st["ablate"]["file"]
        if s in bg:
            log(f"stage {s}: waiting for its background part")
            bg.pop(s).result()
            if s == "prep":
                continue
        if st.done(s) and not (a.redo and a.stage):
            log(f"stage {s}: done, skipped")
            continue
        if s in ("kldbase", "chatbase") and not bg and st.done("imatrix"):
            # CPU work beside these GPU stages, in order: prep (rewrites the source), then the arm quantizations
            ex = cf.ThreadPoolExecutor(1)
            if "prep" in stages and not st.done("prep"):
                log("stage prep: started in the background")
                bg["prep"] = ex.submit(stage_prep, a, st, env, flags, affinity)
            if "arms" in stages and not st.done("arms"):
                log("arm quantization: started in the background")
                bg["arms"] = ex.submit(build_arms, a, st)
        log(f"stage {s}")
        if s == "alloc":
            stage_alloc(a, st)
        else:
            globals()[f"stage_{s}"](a, st, env, flags, affinity)
    log("finished")


if __name__ == "__main__":
    main()
