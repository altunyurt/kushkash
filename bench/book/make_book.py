"""Builds the kushkash benchmark book: one notebook per chapter, a combined notebook, and the Jupyter Book files.

    python bench/book/make_book.py            # rewrites the notebooks next to this file (commit them)

This script is the source of truth: do not edit the .ipynb files by hand (tests/test_book_cpu.py checks that they
match). Every chapter starts with the same settings cell, so any chapter runs on its own. Benchmarks run as child
processes (`bench/*.py`), never inside the notebook kernel: vLLM sizes its KV cache from free GPU memory, and a CUDA
context in the kernel would shrink it.
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
M, C = "md", "code"

# ====================================================================== shared cells
BOOT = r"""# Settings: edit here, or set the environment variables before starting Jupyter.
import importlib, importlib.metadata, os, subprocess, sys
from pathlib import Path

os.environ.setdefault("KK_GPU", "0")                # GPU index for single-GPU benchmarks
os.environ.setdefault("KK_ROOT", "/content" if Path("/content").is_dir() else str(Path.home() / "kk-bench"))
# os.environ["KK_RERUN"] = "1"                      # uncomment: redo runs whose results already exist
# os.environ["HF_TOKEN"] = "hf_..."                 # only for gated models in chapters 10-11


def _checkout():
    # the kushkash checkout this notebook sits in (JupyterLab / VS Code start the kernel in the notebook's folder)
    for d in (Path.cwd(), *Path.cwd().parents):
        if (d / "bench" / "book" / "kkbook.py").exists() and (d / "kushkash" / "__init__.py").exists():
            return d
    return None


ROOT = Path(os.environ["KK_ROOT"])                  # results, logs: outside the repository
ROOT.mkdir(parents=True, exist_ok=True)
REPO = _checkout()
if REPO is None:                                    # opened alone (Colab from GitHub): fetch the repository
    REPO = ROOT / "src" / "kushkash"
    if not (REPO / ".git").exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/altunyurt/kushkash", str(REPO)], check=True)
os.environ["KK_REPO"] = str(REPO)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # CUDA numbers GPUs like nvidia-smi
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["KK_GPU"]   # every child process sees one GPU (chapter 01 widens it)
os.chdir(ROOT)


def _have(pkg):
    try:
        importlib.metadata.version(pkg)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if not (_have("kushkash") and _have("vllm")):        # non-editable install from the checkout (README section 6)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"{REPO}[vllm,test]", "datasets", "pandas"],
                   check=True)
sys.path.insert(0, str(REPO / "bench" / "book"))
import kkbook
importlib.reload(kkbook)
from kkbook import *  # noqa: E402,F401,F403

COMMIT = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
_ri = run_info()
print(f"run {_ri['run']}: kushkash {_ri['kushkash']} ({_ri['commit']}), vLLM {_ri['vllm']}, GPU {_ri['gpu index']}: "
      f"{_ri['gpu']} (cc {_ri['compute capability']}, {_ri['SMs']} SMs), host {_ri['host']}\\n  code {REPO}\\n  results {RES}")"""


def chapter(title_md, cells):
    return [(M, title_md), (C, BOOT)] + cells


# ====================================================================== 00 setup
CH = {}
CH["00_setup"] = chapter(r"""# 00 · Setup and environment

Records what is being tested and checks the three things every later number depends on.

| Gate | Claim (README) | Bar, set before the run |
|---|---|---|
| S1 | GPU: NVIDIA compute capability 7.5 or newer | `compute_cap` >= 7.5 |
| S2 | vLLM 0.31 to 0.34 | installed vLLM in that range |
| S3 | Kernels compile for this GPU | PTX `.target` = this GPU's architecture; **WARN** if kushkash fell back to `sm_80` PTX |
| S4 | Disk / RAM for the whole book | >= 250 GB free disk, >= 32 GiB free RAM (**WARN** only) |
| S5 | The installed kushkash is this checkout's | same version (**WARN**: benchmarks import the installed package) |

**S3, why it matters on new GPUs:** kushkash builds PTX for the GPU's own architecture. If the Mojo compiler it
ships with cannot target that architecture, it silently builds `sm_80` PTX instead and lets the driver JIT-compile
it: still correct, possibly slower. Whether Mojo < 1.3 targets compute capability 9.0 / 10.0 / 10.3 natively is
**Unknown** until this cell runs.
""", [
    (C, r"""info = gpu_info()
ri = run_info()                                   # build + software + GPU + host; stored in kk_results/runs.json
vers = {p: ri[p] for p in ("kushkash", "vllm")}
disk_gb = shutil.disk_usage(ROOT).free / 1e9
env = {**ri, "free disk GB": round(disk_gb), "free RAM GiB": round(ram_free_gib(), 1)}
(RES / "env.json").write_text(json.dumps(env, indent=1))
show([{"item": k, "value": v} for k, v in env.items()])

cc = float(info["cc"])
gate("S1", "00", "NVIDIA GPU, compute capability 7.5+", ">= 7.5", info["cc"], cc >= 7.5)
mm = tuple(int(v) for v in re.findall(r"\d+", vers["vllm"])[:2]) or (0, 0)
gate("S2", "00", "vLLM 0.31 to 0.34", "0.31 <= vLLM < 0.35", vers.get("vllm"), (0, 31) <= mm <= (0, 34))
pv = re.search(r'^version\s*=\s*"([^"]+)"', (REPO / "pyproject.toml").read_text(), re.M)
pv = pv.group(1) if pv else "?"
gate("S5", "00", "installed kushkash = this checkout", "same version", f"installed {vers['kushkash']}, checkout {pv}",
     True if vers["kushkash"] == pv else "WARN",
     "" if vers["kushkash"] == pv else f"reinstall: pip install '{REPO}[vllm,test]'")
ok = disk_gb >= 250 and ram_free_gib() >= 32
gate("S4", "00", "disk / RAM for every chapter", ">= 250 GB disk, >= 32 GiB RAM",
     f"{disk_gb:.0f} GB, {ram_free_gib():.0f} GiB", True if ok else "WARN",
     "" if ok else "chapters 05 (128k), 07 (RAM tier) and 08 (35B model) need the most")"""),
    (C, r"""# S3: build the decode kernels for the two layouts the book uses (7 and 4 query heads per KV head), in a child
# process, then read the architecture the PTX was built for
probe = r'''
import json, re, kushkash
from kushkash import _build, _cuda
arch = _cuda.arch(0)
for g in (7, 4):
    kushkash.build("cuda", head_dim=128, bits=4, group=g, dtype="bfloat16")
t = set()
for d in _build.cache_root().glob("gpu-*"):
    ok = d / "ok"
    if ok.exists() and f"arch='{arch}'" in ok.read_text():
        for p in d.glob("*.ptx"):
            m = re.search(r"^\.target\s+([\w]+)", p.read_text(), re.M)
            if m:
                t.add(m.group(1))
print("RESULT " + json.dumps({"arch": arch, "targets": sorted(t)}))
'''
(RES / "kernel_probe.py").write_text(probe)
log = LOGS / "kernel_probe.log"
rc = sh(f"{PY} {RES / 'kernel_probe.py'}", log=log, cwd=RES)
res = next((json.loads(l[7:]) for l in (log.read_text() if log.exists() else "").splitlines()
            if l.startswith("RESULT ")), None)
if res is None:
    gate("S3", "00", "kernels compile for this GPU", "build succeeds", f"build failed (exit {rc})", False)
else:
    num_ = lambda s: int(re.sub(r"\D", "", s.split("_")[1]))
    native = all(num_(t) == num_(res["arch"]) for t in res["targets"])
    gate("S3", "00", "kernels compile for this GPU", f"PTX target = {res['arch']}",
         ", ".join(res["targets"]) or "no PTX found", True if native and res["targets"] else "WARN",
         "" if native else "fell back to sm_80 PTX (driver JIT): correct, maybe slower; report it with your results")"""),
    (C, r"""show_gates("00")"""),
])

# ====================================================================== 01 tests
CH["01_tests"] = chapter(r"""# 01 · Correctness tests

The repository's own test suites, before any benchmark: a fast number from a wrong cache is worthless.

| Gate | Suite | Checks | Bar |
|---|---|---|---|
| T1 | `tests/test_cpu.py` | format, kernels vs a reference, HF generation (tiny models) | exit 0 |
| T2 | `tests/test_ragged.py` | vLLM-style mixed batches against ground truth | exit 0 |
| T3 | benchmark statistics / gates (6 CPU suites) | the numbers this book prints | exit 0 |
| T4 | `tests/test_gpu.py` | GPU vs CPU pages, decode vs reference, HF on GPU | exit 0 |
| T5 | `tests/test_vllm_gpu.py` | serving end to end: passkey, prefix caching, RAM tier, tensor parallelism (2 / 4 GPUs) | exit 0 |
| T6 | `tests/test_vllm_memory_gpu.py` | startup memory planning covers every step | exit 0 |

- **Stop here if T4–T6 fail:** later chapters would measure a broken cache.
- T5 sees up to 4 GPUs (`TP_GPUS` below), so tensor parallelism is tested on multi-GPU machines. README: "Not
  tested: the tensor-core kernel under tensor parallelism, 4 or more GPUs": on compute capability 8.0+ with 2-4
  GPUs this suite covers both.
- Time: about 5-10 min for T5 on an A100 (measured 302-527 s on vLLM 0.32-0.34); others Unknown here.
""", [
    (C, r"""TP_GPUS = ",".join(str(i) for i in range(min(n_gpus(), 4)))   # GPUs visible to T5 (tensor-parallel tests)
D = outdir("01_tests")
SUITES = [("T1", "tests/test_cpu.py", None),
          ("T2", "tests/test_ragged.py", None),
          ("T3", "tests/test_quality_stats.py tests/test_rivals_cpu.py tests/test_niah_cpu.py "
                 "tests/test_headline_cpu.py tests/test_smoke_models.py tests/test_prefix_check_cpu.py", None),
          ("T4", "tests/test_gpu.py", None),
          ("T5", "tests/test_vllm_gpu.py", {"CUDA_VISIBLE_DEVICES": TP_GPUS}),
          ("T6", "tests/test_vllm_memory_gpu.py", None)]
for gid, suite, env_ in SUITES:
    log = D / f"{gid}.log"
    if done(log) and "exit 0" in log.read_text()[-200:]:
        rc = 0
    else:
        log.unlink(missing_ok=True)
        rc = sh(f"{PY} -m pytest {suite} -q -rs", log=log, env=env_)
        with open(log, "a") as f:
            f.write(f"\nexit {rc}\n")
    summary = next((l.strip("= \n") for l in reversed(log.read_text().splitlines())
                    if re.search(r"\d+ (passed|failed|error)", l)), f"exit {rc}")
    gate(gid, "01", suite.split()[0] + (" (+5 more)" if gid == "T3" else ""), "exit 0", summary, rc == 0,
         f"GPUs visible: {TP_GPUS}" if gid == "T5" else "")"""),
    (C, r"""show_gates("01")"""),
])

# ====================================================================== 02 capacity
CH["02_capacity"] = chapter(r"""# 02 · Capacity: tokens held

How many tokens the KV cache holds, as vLLM reports at engine start. Qwen2.5-7B-Instruct, bf16 weights.

```
same bytes of KV memory
  vLLM default (bf16)  |████████|                                   1x
  kushkash int8        |███████████████|                            1.85x  (README, L4)
  kushkash int4        |████████████████████████████|               3.46x  (README, L4)
```

| Gate | Claim (README) | Run | Bar |
|---|---|---|---|
| C1 | int4 holds 3.46x (4 GiB pinned budget, L4) | `--kv-gib 4` | kush4 / auto >= 3.30x |
| C2 | int8 holds 1.85x | `--kv-gib 4` | kush8 / auto >= 1.80x |
| C3 | the ratio is a property of the format, not of the budget | `--kv-gib 32` (large-GPU size) | kush4 / auto >= 3.30x |
| C4 | with kushkash's buffers charged: 2.86-3.19x | `--gpu-memory-utilization 0.90` | kush4 / auto >= 2.80x |

- **Pinned budget first.** On vLLM 0.34, capacity under `gpu_memory_utilization` is bimodal for every format
  (about 0.5 GiB lost in a "low state", cause Unknown); mixed states gave a false 2.78x. C4 runs `auto` and `kush4`
  twice in alternation and pairs runs in order; spread > 5% is flagged.
- On a large GPU C4 should come out *higher* than on an L4: kushkash's fixed buffers (~0.34 GiB on 0.34) are a
  smaller share of a bigger cache (calculated, not a README claim).
- Time: each engine start is about 1-3 min; 11 starts.
""", [
    (C, r"""MODEL = "Qwen/Qwen2.5-7B-Instruct"
D = outdir("02_capacity")
RUNS = {"pinned_4g": ("auto,kush4,kush8", "--kv-gib 4"),
        "pinned_32g": ("auto,kush4,kush8", "--kv-gib 32"),
        "charged_090": ("auto,kush4,auto,kush4", "--mem 0.90")}
for name, (kvs, flag) in RUNS.items():
    f = D / f"{name}.jsonl"
    if not done(f):
        bench("vllm_compare.py", f"--model {MODEL} --kv {kvs} --capacity-only {flag} --out {f}")"""),
    (C, r"""rows, R = [], {}
for name in RUNS:
    rs = jl(D / f"{name}.jsonl")
    by = collections.defaultdict(list)
    for r in rs:
        by[r["kv"]].append(r["kv_tokens"])
    a = median(by["auto"])
    R[name] = {kv: ratio(median(v), a) for kv, v in by.items()}
    rows.append({"run": name, "auto tokens": num(a), "kush4 tokens": num(median(by["kush4"])),
                 "kush4 / auto": x(R[name].get("kush4")), "kush8 tokens": num(median(by["kush8"])),
                 "kush8 / auto": x(R[name].get("kush8")), "engine starts": len(rs)})
show(rows)
show([{"README (L4, vLLM 0.31)": "4 GiB pinned", "auto": "74,896", "kush4": "259,104 (3.46x)", "kush8": "138,912 (1.85x)"}])

gate("C1", "02", "int4 holds 3.46x the tokens (pinned 4 GiB)", ">= 3.30x", x(R["pinned_4g"].get("kush4")),
     (R["pinned_4g"].get("kush4") or 0) >= 3.30)
gate("C2", "02", "int8 holds 1.85x the tokens (pinned 4 GiB)", ">= 1.80x", x(R["pinned_4g"].get("kush8")),
     (R["pinned_4g"].get("kush8") or 0) >= 1.80)
gate("C3", "02", "ratio holds at a large budget (pinned 32 GiB)", ">= 3.30x", x(R["pinned_32g"].get("kush4")),
     (R["pinned_32g"].get("kush4") or 0) >= 3.30)
ch = [r for r in jl(D / "charged_090.jsonl")]
a_, k_ = [r["kv_tokens"] for r in ch if r["kv"] == "auto"], [r["kv_tokens"] for r in ch if r["kv"] == "kush4"]
pairs = [k / a for a, k in zip(a_, k_)]
spread = (max(a_) / min(a_) - 1) if a_ else 0
gate("C4", "02", "int4 vs default with kushkash's buffers charged (gpu_memory_utilization 0.90)",
     ">= 2.80x (median of in-order pairs)", " / ".join(x(p) for p in pairs) or "not run",
     (median(pairs) or 0) >= 2.80,
     f"auto spread {100 * spread:.1f}%" + (": bimodal startup, compare pinned rows" if spread > 0.05 else ""))"""),
    (C, r"""show_gates("02")"""),
])

# ====================================================================== 03 quality
CH["03_quality"] = chapter(r"""# 03 · Quality against vLLM's own cache formats

`bench/quality.py`: same weights, same inputs, every format paired token by token with vLLM's bf16 cache.
Perplexity on WikiText-2 (128 windows of 2,048 tokens, fed in 256-token chunks so later chunks read the compressed
cache), 95% CI by bootstrap over windows. GSM8K (all 1,319 questions) is optional: `GSM8K_N = -1`.

| Gate | Claim (README section 4) | Bar |
|---|---|---|
| Q1 | Qwen2.5-7B: kush4 Δppl +0.007 [+0.004, +0.011] | Δppl <= +0.02 and CI upper <= +0.03 |
| Q2 | Qwen3-8B: kush4 Δppl +0.004 [−0.002, +0.009] | Δppl <= +0.02 and CI upper <= +0.03 |
| Q3 | kush8 Δppl +0.0001 / +0.001 | \|Δppl\| <= 0.005 on both models |
| Q4 | vLLM `fp8` breaks Qwen2.5 (ppl 180) | fp8 ppl >= 2x bf16 ppl. **A miss means the README's fp8 claim does not hold on this GPU**: different fp8 attention paths exist per architecture |
| Q5 | GSM8K unchanged (every CI includes 0) | kush4 Δ CI includes 0, both models (only if `GSM8K_N != 0`) |
| Q6 | (no README number) vLLM `nvfp4`, compute capability 10.x only | INFO: Δppl and tokens next to kush4 |
| Q7 | Tensor parallelism: Δppl +0.0073 at 2 GPUs vs +0.0074 on one | \|Δppl(TP2) − Δppl(1 GPU)\| <= 0.003 (needs 2+ GPUs, `RUN_TP`) |

- Tokens held here use `--gpu-memory-utilization 0.90` (README method). Use chapter 02 for capacity claims.
- Time on an L4: about 25 min per model without GSM8K, 3.5 h for the full table with GSM8K (README section 12).
""", [
    (C, r"""MODELS = "Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen3-8B"
GSM8K_N = 0           # 0 = off, -1 = all 1,319 questions (hours), N = first N
RUN_TP = n_gpus() >= 2
QD = outdir("03_quality")
bench("quality.py", f"--models {MODELS} --kv auto,fp8,kush8,kush4 --gsm8k-n {GSM8K_N} --out-dir {QD}")
if nvfp4_available():       # resumable: auto rows are reused, only nvfp4 runs
    bench("quality.py", f"--models {MODELS} --kv auto,nvfp4 --gsm8k-n {GSM8K_N} --out-dir {QD}")
if RUN_TP:
    bench("quality.py", f"--models Qwen/Qwen2.5-7B-Instruct --kv auto,kush4 --gsm8k-n 0 --tensor-parallel 2 "
          f"--out-dir {QD}_tp2", env={"CUDA_VISIBLE_DEVICES": "0,1"})"""),
    (C, r"""import quality as Q
runs = Q.load_runs(str(QD))
rows, S = [], {}
for model, kvs in runs.items():
    base = kvs.get("auto")
    for kv, r in kvs.items():
        c = Q.compare(base, r) if base and kv != "auto" else {}
        S[(model, kv)] = c
        m = r["meta"]
        rows.append({"model": model.split("/")[-1], "kv": kv, "tokens held": num(m.get("kv_tokens")),
                     "x bf16": x(ratio(m.get("kv_tokens"), base["meta"].get("kv_tokens"))) if base else "—",
                     "ppl": m.get("ppl"),
                     "Δppl [95% CI]": f"{c['dppl']:+.4f} [{c['dppl_ci'][0]:+.4f}, {c['dppl_ci'][1]:+.4f}]" if "dppl" in c else "",
                     "top-1 agree": f"{100 * c['agree']:.2f}%" if "agree" in c else "",
                     "GSM8K": f"{100 * m['gsm8k_acc']:.2f}%" if m.get("gsm8k_acc") is not None else "",
                     "Δ GSM8K [95% CI]": f"{100 * c['dacc']:+.2f} [{100 * c['dacc_ci'][0]:+.2f}, {100 * c['dacc_ci'][1]:+.2f}]" if "dacc" in c else ""})
show(rows)

q25, q3 = "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"
def dp(model, kv):
    c = S.get((model, kv), {})
    return (c["dppl"], c["dppl_ci"][1]) if "dppl" in c else (None, None)
for gid, model, ref in (("Q1", q25, "+0.007"), ("Q2", q3, "+0.004")):
    d, hi = dp(model, "kush4")
    gate(gid, "03", f"{model.split('/')[-1]}: kush4 Δppl (README {ref})", "<= +0.02, CI upper <= +0.03",
         "not run" if d is None else f"{d:+.4f} (CI upper {hi:+.4f})", None if d is None else (d <= 0.02 and hi <= 0.03))
k8 = [dp(m, "kush8")[0] for m in (q25, q3)]
gate("Q3", "03", "kush8 Δppl (README +0.0001 / +0.001)", "|Δppl| <= 0.005, both models",
     " / ".join("—" if v is None else f"{v:+.4f}" for v in k8),
     None if None in k8 else all(abs(v) <= 0.005 for v in k8))
f8, b25 = runs.get(q25, {}).get("fp8"), runs.get(q25, {}).get("auto")
gate("Q4", "03", "vLLM fp8 breaks Qwen2.5 (README ppl 180)", "fp8 ppl >= 2x bf16",
     "not run" if not (f8 and b25) else f"{f8['meta']['ppl']:.3f} vs {b25['meta']['ppl']:.3f}",
     None if not (f8 and b25) else f8["meta"]["ppl"] >= 2 * b25["meta"]["ppl"],
     "a FAIL means the README's fp8 warning does not hold on this GPU")
if GSM8K_N:
    cis = [S.get((m, "kush4"), {}).get("dacc_ci") for m in (q25, q3)]
    gate("Q5", "03", "GSM8K unchanged by kush4", "Δ CI includes 0, both models",
         " / ".join("—" if c is None else f"[{100 * c[0]:+.2f}, {100 * c[1]:+.2f}]" for c in cis),
         None if None in cis else all(c[0] <= 0 <= c[1] for c in cis))
else:
    gate("Q5", "03", "GSM8K unchanged by kush4", "Δ CI includes 0, both models", "GSM8K_N = 0", "SKIP")
if nvfp4_available():
    for m in (q25, q3):
        n4, k4 = runs.get(m, {}).get("nvfp4"), runs.get(m, {}).get("kush4")
        d4 = dp(m, "nvfp4")[0]
        gate(f"Q6.{m.split('/')[-1]}", "03", f"{m.split('/')[-1]}: vLLM nvfp4 next to kush4", "INFO (no README number)",
             "nvfp4 did not run" if not n4 else
             f"nvfp4 Δppl {d4:+.4f}, tokens {num(n4['meta'].get('kv_tokens'))} vs kush4 {num(k4['meta'].get('kv_tokens')) if k4 else '—'}",
             "INFO")
else:
    gate("Q6", "03", "vLLM nvfp4 next to kush4", "compute capability 10.x", f"cc {gpu_info()['cc']}", "SKIP")
if RUN_TP:
    tp = Q.load_runs(f"{QD}_tp2").get(q25, {})
    c = Q.compare(tp["auto"], tp["kush4"]) if "auto" in tp and "kush4" in tp else {}
    d1 = dp(q25, "kush4")[0]
    gate("Q7", "03", "tensor parallel 2: Δppl as on one GPU (README +0.0073 vs +0.0074)", "|TP2 − 1 GPU| <= 0.003",
         "not run" if "dppl" not in c or d1 is None else f"{c['dppl']:+.4f} vs {d1:+.4f}",
         None if "dppl" not in c or d1 is None else abs(c["dppl"] - d1) <= 0.003)
else:
    gate("Q7", "03", "tensor parallel 2: Δppl as on one GPU", "2+ GPUs", f"{n_gpus()} GPU", "SKIP")"""),
    (C, r"""sh(f"{PY} {BENCH / 'quality.py'} --report {QD}", filt=False)     # the script's own full report
show_gates("03")"""),
])

# ====================================================================== 04 throughput
CH["04_throughput"] = chapter(r"""# 04 · Serving throughput

Output tokens/s with the queue kept full (2,048-token prompts, 2,048 output tokens), counted over **whole waves**
(every request in flight finishes and is replaced once), so each format is timed over the same mix of prefill and
decode.

```
why the budget is pinned on a large GPU
  |weights| ............ KV cache: millions of tokens ............ |
  7B model, 4k-token requests: the cache never fills -> nothing to gain (RAG run without pressure: kush4 -4%)
  |weights|KV 4 GiB|  pinned: the cache is the limit -> the regime every README claim is about
```

| Gate | Claim (README section 3) | Run | Bar |
|---|---|---|---|
| T1 | 2.61x vLLM's default (L4), 2.22x (RTX PRO 6000) | `headline.py --kv-gib 4`, Qwen2.5-7B | kush4 / best auto >= 2.0x |
| T2 | passkey 10/10 at 8k and 16k | same run | kush4 10/10, 10/10 |
| T3 | fewer preemptions (8 vs 32) | same run | kush4 preemptions <= auto's best run |
| T4 | (no README number) a production-size budget | `headline.py --kv-gib 24 --no-accuracy` | kush4 / best auto >= 1.0x |
| R1 | 2.22x vs 16-bit against other 4-bit formats (Qwen3-8B-AWQ) | `rivals.py`, memory by `gpu_memory_utilization` | kush4 / auto >= 2.0x |
| R2 | 1.62x `int4_per_token_head`'s output | same run | kush4 / int4_per_token_head >= 1.2x |
| R3 | (no README number) vLLM `nvfp4`, compute capability 10.x | `rivals.py --kv auto,nvfp4` | INFO |

- One run per setting (as in the README). Run-to-run spread on the RAG runs was <= 1%; here Unknown.
- **Large budgets (T4, rivals):** thousands of tokens per step and hundreds of requests in flight. If requests in
  flight exceed the batch sizes vLLM captures CUDA graphs for, decode runs eagerly for every format; the
  `mean_running` column shows how many were in flight. Effect on the ratio: Unknown.
- Time on an L4: `headline.py` about 80 min, `rivals.py` about 1 h on an RTX PRO 6000; here Unknown (faster GPUs
  finish waves sooner, larger budgets make waves longer).
""", [
    (C, r"""D = outdir("04_throughput")
H4, H24 = D / "headline_4g.jsonl", D / "headline_24g.jsonl"
if not done(H4):
    bench("headline.py", f"--kv-gib 4 --out {H4}")
if not done(H24):
    bench("headline.py", f"--kv-gib 24 --no-accuracy --out {H24}")"""),
    (C, r"""def best(rows):
    b = {}
    for r in rows:
        if r.get("phase") != "throughput":
            continue
        k = r["kv"].split("@")[0]
        if k not in b or r["throughput_out_tok_s"] > b[k]["throughput_out_tok_s"]:
            b[k] = r
    return b

out_ = []
for name, f in (("4 GiB", H4), ("24 GiB", H24)):
    rows = jl(f)
    acc = {r["kv"]: r for r in rows if r.get("phase") == "accuracy"}
    b = best(rows)
    for kv in ("auto", "kush4"):
        r, a = b.get(kv, {}), acc.get(kv, {})
        out_.append({"budget": name, "kv": kv, "KV tokens": num(a.get("kv_tokens") or r.get("kv_tokens")),
                     "out tok/s": num(r.get("throughput_out_tok_s"), 1),
                     "vs auto": x(ratio(r.get("throughput_out_tok_s"), b.get("auto", {}).get("throughput_out_tok_s"))),
                     "max_num_seqs": r.get("max_num_seqs"), "in flight": r.get("mean_running"),
                     "ms/step": r.get("ms_per_step"), "preemptions": r.get("preemptions"),
                     "whole waves": r.get("whole_waves"), "ppl": a.get("ppl_chunked"),
                     "passkey 8k / 16k": f"{a.get('passkey_8k')} / {a.get('passkey_16k')}" if a.get("passkey_8k") else ""})
show(out_)
show([{"README (L4, vLLM 0.31, 4 GiB)": "auto 256.1 tok/s @256, kush4 669.2 @71 (2.61x); fits 18 / 63; preemptions 32 / 8"}])

b4, a4 = best(jl(H4)), {r["kv"]: r for r in jl(H4) if r.get("phase") == "accuracy"}
r4 = ratio(b4.get("kush4", {}).get("throughput_out_tok_s"), b4.get("auto", {}).get("throughput_out_tok_s"))
ww = all(r.get("whole_waves") for r in jl(H4) if r.get("phase") == "throughput")
gate("T1", "04", "throughput vs vLLM default, 4 GiB (README 2.61x L4 / 2.22x)", ">= 2.0x", x(r4),
     None if r4 is None else r4 >= 2.0, "" if ww else "some windows are not whole waves: ratio may be biased")
pk = (a4.get("kush4", {}).get("passkey_8k"), a4.get("kush4", {}).get("passkey_16k"))
gate("T2", "04", "passkey retrieval 8k / 16k with kush4", "10/10, 10/10", " / ".join(map(str, pk)),
     None if None in pk else pk == ("10/10", "10/10"))
pa, pk4 = b4.get("auto", {}).get("preemptions"), b4.get("kush4", {}).get("preemptions")
gate("T3", "04", "preemptions, kush4 vs auto's best run (README 8 vs 32)", "kush4 <= auto", f"{pk4} vs {pa}",
     None if None in (pa, pk4) else pk4 <= pa)
b24 = best(jl(H24))
r24 = ratio(b24.get("kush4", {}).get("throughput_out_tok_s"), b24.get("auto", {}).get("throughput_out_tok_s"))
gate("T4", "04", "throughput vs vLLM default, 24 GiB pinned (no README number)", ">= 1.0x", x(r24),
     None if r24 is None else r24 >= 1.0,
     f"in flight auto {b24.get('auto', {}).get('mean_running')}, kush4 {b24.get('kush4', {}).get('mean_running')}")"""),
    (C, r"""RIVALS_MEM = 0.90                     # README method: memory by gpu_memory_utilization (buffers charged)
RV, RVN = D / "rivals.jsonl", D / "rivals_nvfp4.jsonl"
base = f"--model Qwen/Qwen3-8B-AWQ --repeats 1 --tp-seconds 1 --mem {RIVALS_MEM}"
if not done(RV):
    rc = bench("rivals.py", f"{base} --kv auto,int4_per_token_head,turboquant_4bit_nc,kush4 --out {RV}")
    if rc:     # a format this vLLM / GPU cannot start stops rivals.py: retry without TurboQuant (kept rows resume)
        RV = D / "rivals_no_tq.jsonl"
        bench("rivals.py", f"{base} --kv auto,int4_per_token_head,kush4 --out {RV}")
if nvfp4_available() and not done(RVN):
    bench("rivals.py", f"{base} --kv auto,nvfp4 --out {RVN}")"""),
    (C, r"""def rivals(path):
    rows = jl(path)
    cap = {r["kv"]: r for r in rows if r.get("phase") == "capacity"}
    tp = collections.defaultdict(list)
    for r in rows:
        if r.get("phase") == "throughput":
            tp[r["kv"]].append(r)
    return cap, {kv: {"tok_s": median([r["throughput_out_tok_s"] for r in rs]), "seqs": rs[0].get("max_num_seqs"),
                      "flight": rs[0].get("mean_running"), "ms": rs[0].get("ms_per_step"),
                      "mhz": rs[0].get("sm_mhz_median"), "tokens": rs[0].get("kv_tokens")} for kv, rs in tp.items()}

if not RV.exists() and (D / "rivals_no_tq.jsonl").exists():
    RV = D / "rivals_no_tq.jsonl"
cap, tp = rivals(RV)
_, tpn = rivals(RVN) if RVN.exists() else ({}, {})
a = tp.get("auto", {}).get("tok_s")
rows = [{"format": kv, "KV tokens": num(v["tokens"]), "max_num_seqs": v["seqs"], "out tok/s": num(v["tok_s"], 1),
         "vs auto": x(ratio(v["tok_s"], a)), "in flight": v["flight"], "ms/step": v["ms"], "SM MHz": v["mhz"]}
        for kv, v in tp.items()]
an = tpn.get("auto", {}).get("tok_s")
rows += [{"format": f"{kv} (separate run)", "KV tokens": num(v["tokens"]), "max_num_seqs": v["seqs"],
          "out tok/s": num(v["tok_s"], 1), "vs auto": x(ratio(v["tok_s"], an)) + " (its own auto)",
          "in flight": v["flight"], "ms/step": v["ms"], "SM MHz": v["mhz"]} for kv, v in tpn.items() if kv != "auto"]
show(rows)
sh(f"{PY} {BENCH / 'rivals.py'} --summarize {RV}", filt=False)

k4 = tp.get("kush4", {}).get("tok_s")
gate("R1", "04", "vs 16-bit, Qwen3-8B-AWQ, memory by utilization (README 2.22x)", ">= 2.0x", x(ratio(k4, a)),
     None if not (k4 and a) else k4 / a >= 2.0)
i4 = tp.get("int4_per_token_head", {}).get("tok_s")
gate("R2", "04", "vs int4_per_token_head (README 1.62x)", ">= 1.2x", x(ratio(k4, i4)),
     None if not (k4 and i4) else k4 / i4 >= 1.2)
if nvfp4_available():
    n4 = tpn.get("nvfp4", {}).get("tok_s")
    gate("R3", "04", "vLLM nvfp4 vs 16-bit (separate run)", "INFO", f"nvfp4 {x(ratio(n4, an))} vs kush4 {x(ratio(k4, a))}",
         "INFO", "ratios from two runs, each against its own auto (calculated)")
else:
    gate("R3", "04", "vLLM nvfp4 vs 16-bit", "compute capability 10.x", f"cc {gpu_info()['cc']}", "SKIP")"""),
    (C, r"""show_gates("04")"""),
])

# ====================================================================== 05 long context
CH["05_long_context"] = chapter(r"""# 05 · Long context and retrieval

Does the error pile up when a token has many compressed tokens behind it? And can the model still find one fact
among look-alikes?

| Gate | Claim (README) | Run | Bar |
|---|---|---|---|
| L1 | 32k: relative Δppl +0.06% (whole window) | `quality.py --win 32000`, 9 windows | <= +0.20% |
| L2 | no growth with context (quarters +0.09% … +0.08%) | same | last quarter − first quarter <= +0.10 points |
| N1 | retrieval 8k / 32k, 128 needles: 44/44 both | `niah.py` | kush4 correct >= auto − 1 |
| N2 | answer log-probability +0.006 [−0.0004, +0.017] | same | mean Δ log-prob >= −0.05 |
| L3 | 128k: +0.10% (Qwen-1M), +0.14% (Llama-3.1) | `quality.py --split pg19 --win 130000` (`RUN_128K`) | <= +0.25% each |
| N3 | 64k / 128k, 32 needles: one flip in 44 (Qwen-1M) | `niah.py` (`RUN_128K`) | kush4 correct >= auto − 1 each |

- `RUN_128K` is on when the GPU has >= 70 GiB (the README used an A100 40 GB for 128k with `--mem 0.85`; larger
  memory only helps). Time on an L4: about 25 min each for the 32k pair; 128k Unknown.
- Qwen2.5-7B-Instruct-1M: the scripts drop `dual_chunk_attention_config` themselves (plain RoPE, README section 7).
""", [
    (C, r"""D = outdir("05_long_context")
M = "Qwen/Qwen2.5-7B-Instruct"
bench("quality.py", f"--models {M} --kv auto,kush4 --win 32000 --max-len 32768 --ppl-windows 9 --gsm8k-n 0 "
      f"--batched-tokens 2048 --mem 0.85 --out-dir {D / 'q_long'}")
bench("niah.py", f"--models {M} --kv auto,kush4 --lengths 8192,32000 --per-cell 2 --needles 128 "
      f"--out-dir {D / 'niah128'}")
RUN_128K = gpu_info()["mem_gib"] >= 70
M128 = "Qwen/Qwen2.5-7B-Instruct-1M,unsloth/Llama-3.1-8B-Instruct"
if RUN_128K:
    bench("quality.py", f"--models {M128} --kv auto,kush4 --split pg19 --win 130000 --max-len 131072 "
          f"--ppl-windows 18 --batched-tokens 8192 --mem 0.85 --gsm8k-n 0 --out-dir {D / 'q_pg19_128k'}")
    bench("niah.py", f"--models {M128} --kv auto,kush4 --lengths 64000,128000 --per-cell 2 --out-dir {D / 'niah_long'}")"""),
    (C, r"""import numpy as np
import quality as Q

def rel_quarters(d, model):
    r = Q.load_runs(str(d)).get(model, {})
    if "auto" not in r or "kush4" not in r:
        return None
    nb, nk = r["auto"]["nll"].astype(np.float64), r["kush4"]["nll"].astype(np.float64)
    n = min(len(nb), len(nk)); nb, nk = nb[:n], nk[:n]
    q = nb.shape[1] // 4
    quart = [100 * (np.exp(nk[:, i * q:(i + 1) * q].mean() - nb[:, i * q:(i + 1) * q].mean()) - 1) for i in range(4)]
    c = Q.compare(r["auto"], r["kush4"])
    return {"whole": 100 * c["dppl"] / np.exp(nb.mean()), "quarters": quart, "dppl": c["dppl"], "ci": c["dppl_ci"], "n": n}

def niah(d, model):
    p = Path(d) / slug(model)
    if not (p / "auto.npz").exists() or not (p / "kush4.npz").exists():
        return None
    a, k = np.load(p / "auto.npz"), np.load(p / "kush4.npz")
    return {"n": len(a["decode_ok"]), "auto": int(a["decode_ok"].sum()), "kush4": int(k["decode_ok"].sum()),
            "dlp": float((k["lp"] - a["lp"]).mean())}

lq = rel_quarters(D / "q_long", M)
if lq:
    show([{"window": "32k", "windows": lq["n"], "Δppl [95% CI]": f"{lq['dppl']:+.4f} [{lq['ci'][0]:+.4f}, {lq['ci'][1]:+.4f}]",
           "relative": f"{lq['whole']:+.3f}%", **{f"quarter {i + 1}": f"{v:+.3f}%" for i, v in enumerate(lq["quarters"])}}])
gate("L1", "05", "32k relative Δppl, whole window (README +0.06%)", "<= +0.20%",
     "not run" if not lq else f"{lq['whole']:+.3f}%", None if not lq else lq["whole"] <= 0.20)
gate("L2", "05", "no growth along the window (README +0.09% -> +0.08%)", "Q4 − Q1 <= +0.10 points",
     "not run" if not lq else f"{lq['quarters'][3] - lq['quarters'][0]:+.3f} points",
     None if not lq else lq["quarters"][3] - lq["quarters"][0] <= 0.10)
nh = niah(D / "niah128", M)
if nh:
    show([{"lengths": "8k, 32k", "needles": 128, "prompts": nh["n"], "auto correct": nh["auto"],
           "kush4 correct": nh["kush4"], "Δ answer log-prob": f"{nh['dlp']:+.4f}"}])
gate("N1", "05", "retrieval 8k / 32k, 128 needles (README 44 / 44)", "kush4 >= auto − 1",
     "not run" if not nh else f"{nh['kush4']} vs {nh['auto']} of {nh['n']}", None if not nh else nh["kush4"] >= nh["auto"] - 1)
gate("N2", "05", "answer log-probability (README +0.006)", "mean Δ >= −0.05",
     "not run" if not nh else f"{nh['dlp']:+.4f}", None if not nh else nh["dlp"] >= -0.05)
for i, m in enumerate(M128.split(",")):
    tag = m.split("/")[-1]
    l3, n3 = (rel_quarters(D / "q_pg19_128k", m), niah(D / "niah_long", m)) if RUN_128K else (None, None)
    gate(f"L3.{i + 1}", "05", f"128k relative Δppl, {tag} (README {['+0.10%', '+0.14%'][i]})", "<= +0.25%",
         "not run" if not l3 else f"{l3['whole']:+.3f}%", None if not l3 else l3["whole"] <= 0.25)
    gate(f"N3.{i + 1}", "05", f"retrieval 64k / 128k, {tag}", "kush4 >= auto − 1",
         "not run" if not n3 else f"{n3['kush4']} vs {n3['auto']} of {n3['n']}", None if not n3 else n3["kush4"] >= n3["auto"] - 1)"""),
    (C, r"""sh(f"{PY} {BENCH / 'niah.py'} --report {D / 'niah128'}", filt=False)
show_gates("05")"""),
])

# ====================================================================== 06 under load
CH["06_under_load"] = chapter(r"""# 06 · Quality under serving load

`bench/ppl_load.py` scores the same windows twice: on an idle server, then next to a full cache of other requests.

| Gate | Claim (README section 4) | Bar |
|---|---|---|
| U1 | perplexity does not change with load: kush4 −0.0002 [−0.0055, +0.0057] | CI includes 0, or \|Δ\| <= 0.002 |
| U2 | a lone run is deterministic | alone == alone2 for auto and kush4 |

- The background fills the whole KV cache. On a large GPU that is thousands of requests, so `LOAD_MEM` sizes the
  engine to about the README's L4 case: weights (~15.2 GiB for Qwen2.5-7B bf16) + about 6 GiB of KV and activations
  (calculated from this GPU's memory below). Set `LOAD_MEM = 0.90` for a full-size test (longer; Unknown time).
- Time on an L4: about 30 min (script estimate).
""", [
    (C, r"""LOAD_MEM = round(min(0.90, (15.2 + 6.0) / max(gpu_info()["mem_gib"], 1.0)), 3)    # calculated, see above
print("gpu_memory_utilization for this chapter:", LOAD_MEM)
D = outdir("06_under_load")
bench("ppl_load.py", f"--kv auto,kush4 --mem {LOAD_MEM} --out-dir {D / 'pplload'}")"""),
    (C, r"""import numpy as np
import ppl_load as PL
p = D / "pplload" / slug("Qwen/Qwen2.5-7B-Instruct")
R = {kv: dict(np.load(p / f"{kv}.npz")) for kv in ("auto", "kush4") if (p / f"{kv}.npz").exists()}
rows = []
for kv, r in R.items():
    s = PL.window_stats(r["alone"], r["loaded"], 10000)
    meta = json.loads((p / f"{kv}.json").read_text()) if (p / f"{kv}.json").exists() else {}
    rows.append({"kv": kv, "background requests": meta.get("background"), "ppl alone": f"{s['ppl_a']:.4f}",
                 "ppl loaded": f"{s['ppl_b']:.4f}", "Δ [95% CI]": f"{s['dppl']:+.5f} [{s['ci'][0]:+.5f}, {s['ci'][1]:+.5f}]",
                 "tokens changed": f"{100 * s['changed']:.1f}%", "alone == alone2": bool(np.array_equal(r["alone"], r["alone2"])),
                 "_s": s})
show([{k: v for k, v in r.items() if k != "_s"} for r in rows])
k = next((r for r in rows if r["kv"] == "kush4"), None)
if k:
    s = k["_s"]
    gate("U1", "06", "kush4 perplexity under load (README −0.0002)", "CI includes 0 or |Δ| <= 0.002",
         f"{s['dppl']:+.5f} [{s['ci'][0]:+.5f}, {s['ci'][1]:+.5f}]", (s["ci"][0] <= 0 <= s["ci"][1]) or abs(s["dppl"]) <= 0.002)
else:
    gate("U1", "06", "kush4 perplexity under load", "CI includes 0 or |Δ| <= 0.002", "not run", None)
gate("U2", "06", "lone runs deterministic", "alone == alone2, auto and kush4",
     ", ".join(f"{r['kv']} {r['alone == alone2']}" for r in rows) or "not run",
     None if len(rows) < 2 else all(r["alone == alone2"] for r in rows))
sh(f"{PY} {BENCH / 'ppl_load.py'} --report {D / 'pplload'}", filt=False)
show_gates("06")"""),
])

# ====================================================================== 07 RAM tier
CH["07_ram_tier"] = chapter(r"""# 07 · System RAM as a second cache tier

40 conversations with 12k-token histories, revisited one at a time in random order with a new turn. Same 4 GiB GPU
KV budget and 10 GiB of RAM for both formats (`bench/offload_reuse.py`). kushkash pages are copied to RAM as they
are, so the same RAM holds 3.46x more context.

```
revisit:   GPU cache hit ──► fastest   |   RAM hit ──► PCIe copy   |   miss ──► recompute 12k tokens
README L4: bf16 + RAM  1.5% / 6.3% / 92.2%    TTFT p50 3.81 s
           kush4 + RAM 25%  / 74%  / 1%       TTFT p50 0.137 s  (27x)
```

| Gate | Claim (README section 7) | Bar |
|---|---|---|
| O1 | time to first token on revisits: 0.137 s vs 3.81 s | kush4+RAM TTFT p50 <= 0.5x bf16+RAM |
| O2 | 1% recomputed | kush4+RAM recomputed <= 10% of revisit tokens |
| O3 | (no README number) same first token as without RAM | INFO |

- Needs about 12 GiB free RAM. The gain is how much fits, not copy speed: a faster PCIe link should help both rows.
- Time on an L4: about 35 min.
""", [
    (C, r"""D = outdir("07_ram_tier")
F = D / "offload_reuse.jsonl"
if ram_free_gib() < 12:
    print(f"only {ram_free_gib():.1f} GiB RAM free: chapter skipped")
elif not done(F):
    bench("offload_reuse.py", f"--out {F}")"""),
    (C, r"""rows, W = [], {}
for r in jl(F):
    if "error" in r:
        rows.append({"cache": r["kind"], "RAM": r.get("offload_gib") or "off", "error": r["error"][:100]})
        continue
    warm = [v for v in r["rows"] if v["round"] > 0]
    tok = sum(v["prompt"] for v in warm) or 1
    key = (r["kind"], bool(r.get("offload_gib")))
    W[key] = {"p50": median([v["ttft"] for v in warm]), "rec": sum(v["recomputed"] for v in warm) / tok,
              "first": {(v["round"], v["session"]): v["first_token"] for v in r["rows"]}}
    rows.append({"cache": r["kind"], "RAM": f"{r['offload_gib']} GiB" if r.get("offload_gib") else "off",
                 "GPU KV tokens": num(r["kv_tokens"]), "TTFT p50 s": f"{W[key]['p50']:.3f}",
                 "GPU hit %": f"{100 * sum(v['gpu_hits'] for v in warm) / tok:.1f}",
                 "RAM hit %": f"{100 * sum(v['ram_hits'] for v in warm) / tok:.1f}",
                 "recomputed %": f"{100 * W[key]['rec']:.1f}"})
show(rows)
a, k = W.get(("auto", True)), W.get(("kush4", True))
gate("O1", "07", "revisit TTFT p50, kush4+RAM vs bf16+RAM (README 0.137 vs 3.81 s)", "<= 0.5x",
     "not run" if not (a and k) else f"{k['p50']:.3f} vs {a['p50']:.3f} s ({x(ratio(k['p50'], a['p50']), 3)})",
     None if not (a and k) else k["p50"] <= 0.5 * a["p50"])
gate("O2", "07", "kush4+RAM recomputed share (README 1%)", "<= 10%",
     "not run" if not k else f"{100 * k['rec']:.1f}%", None if not k else k["rec"] <= 0.10)
ko = W.get(("kush4", False))
if k and ko:
    same = sum(k["first"][q] == ko["first"].get(q) for q in k["first"])
    gate("O3", "07", "kush4: same first token with and without RAM", "INFO", f"{same}/{len(k['first'])}", "INFO")
show_gates("07")"""),
])

# ====================================================================== 08 hybrids
CH["08_hybrid"] = chapter(r"""# 08 · Hybrid models (linear attention + attention)

Qwen3.6-35B-A3B (MoE, 10 attention layers of 40), bf16 (~70 GB of weights). kushkash compresses the attention
layers' cache; the linear layers keep a fixed state per request. **Hybrids are the only path where kushkash patches
vLLM code at runtime**, and the README's hybrid numbers come from vLLM 0.31 only: this chapter is the check on the
installed version.

| Gate | Claim (README section 7) | Bar |
|---|---|---|
| H1-H3 | `prefix_check.py` bars P1-P3 (10/10 keys with prefix caching on and off) | each PASS |
| H4 | Δppl +0.0053 [+0.0014, +0.0092] | Δppl CI upper <= +0.02 |
| H5 | output tok/s 1.63x the 16-bit cache (16k prompt + 2k output) | kush4 / auto >= 1.5x (`RUN_HYBRID_TP`, long) |

- Needs >= 90 GiB of GPU memory; skipped otherwise.
- `--max-seqs 768`: vLLM refuses more running requests than it has state blocks (779 on 96 GB; more on a larger
  GPU).
""", [
    (C, r"""HM = "Qwen/Qwen3.6-35B-A3B"
RUN = gpu_info()["mem_gib"] >= 90
RUN_HYBRID_TP = False          # True: README's throughput run (16k prompts, 2k outputs, whole waves; long)
D = outdir("08_hybrid")
if not RUN:
    print("GPU memory < 90 GiB: chapter skipped")
else:
    PLOG = D / "prefix_check.log"
    if not done(PLOG):
        bench("prefix_check.py", f"--model {HM}", log=PLOG)
    bench("quality.py", f"--models {HM} --kv auto,kush4 --gsm8k-n 0 --max-len 32768 --out-dir {D / 'q_hybrid'}")
    if RUN_HYBRID_TP and not done(D / "rivals_hybrid.jsonl"):
        bench("rivals.py", f"--model {HM} --kv auto,kush4 --repeats 1 --tp-seconds 1 --max-seqs 768 "
              f"--prompt-len 16384 --out-len 2048 --min-ratio 1.5 --out {D / 'rivals_hybrid.jsonl'}")"""),
    (C, r"""import quality as Q
if RUN:
    bars = re.findall(r"^\| (P\d): (.*?) \| (.*?) \| (PASS|FAIL) \|", PLOG.read_text(), re.M) if PLOG.exists() else []
    for i, (p, what, got, st) in enumerate(bars):
        gate(f"H{i + 1}", "08", f"prefix caching {p}: {what}", "PASS", got, st == "PASS")
    if not bars:
        gate("H1", "08", "prefix caching P1-P3", "PASS", "no bar lines in the log", False)
    r = Q.load_runs(str(D / "q_hybrid")).get(HM, {})
    c = Q.compare(r["auto"], r["kush4"]) if "auto" in r and "kush4" in r else {}
    gate("H4", "08", "hybrid Δppl (README +0.0053 [+0.0014, +0.0092])", "CI upper <= +0.02",
         "not run" if "dppl" not in c else f"{c['dppl']:+.4f} [{c['dppl_ci'][0]:+.4f}, {c['dppl_ci'][1]:+.4f}]",
         None if "dppl" not in c else c["dppl_ci"][1] <= 0.02)
    rv = [r for r in jl(D / "rivals_hybrid.jsonl") if r.get("phase") == "throughput"]
    t = {r["kv"]: r["throughput_out_tok_s"] for r in rv}
    gate("H5", "08", "hybrid throughput, 16k + 2k (README 1.63x)", ">= 1.5x", x(ratio(t.get("kush4"), t.get("auto"))),
         None if not ("kush4" in t and "auto" in t) else t["kush4"] / t["auto"] >= 1.5)
else:
    gate("H1", "08", "hybrid model checks", ">= 90 GiB GPU memory", f"{gpu_info()['mem_gib']} GiB", "SKIP")
show_gates("08")"""),
])

# ====================================================================== 09 RAG
CH["09_rag"] = chapter(r"""# 09 · RAG under load

A vLLM OpenAI-compatible server per cache format (`vllm serve`, prefix caching on) and a standard-library client:
BM25 retrieval over a built-in corpus of 40 fictional companies (160 questions with exact answers: codes, cities,
names, years), top-32 chunks per question (~10-11.5k-token prompts). Accuracy is scored automatically.

```
question ─► BM25 top-32 chunks ─► [system][chunks sorted by id][question] ─► vLLM ─► answer, scored
                                   └─ shared chunks = shared prefix: a bigger KV cache keeps more of them
```

**Not a README claim.** Bars come from the 2026-11-23 G4 runs (RTX PRO 6000, vLLM 0.34, 4 GiB pinned KV):

| Gate | Measured on G4 | Scenario | Bar |
|---|---|---|---|
| G1 | 1.19x requests/s | short answers, 64 concurrent | kush4 / auto >= 1.10x |
| G2 | TTFT p50 −16% | short answers, 64 concurrent | kush4 <= auto |
| G3 | TTFT p50 −55% | explain style (~47 output tokens), 64 concurrent | kush4 <= 0.8x auto |
| G4 | 0-1 answers lost per 160 | every scenario | kush4 **confident** losses − gains <= 2 per scenario |
| G4t | (A100 11-25: both losses were near ties) | every scenario | INFO: near ties that went the other way |
| G5 | no gain without memory pressure (−4%) | sequential, short | INFO |
| G6 | prefix reuse in doc-chat: later questions ~0.04 s | one 12k-word document, many questions | INFO |

- **Why 4 GiB pinned on a large GPU:** the gain comes through the prefix cache; with an unpinned 100+ GB cache
  nothing is evicted and both formats answer from cache (measured: −4%, answers identical). `RUN_UNPINNED` adds
  that control run.
- **Confident vs near tie:** the client keeps per-token probabilities (`--logprobs`). For each lost answer,
  `rag_compare.py` finds the first token where the two answers part and reads the 16-bit cache's probability of
  its own token there: >= 0.8 is a **confident** loss (counts in G4), below is a **near tie** (G4t, shown, not
  counted). On the A100 (11-25) both losses were ties: stop token vs surname at 0.50 / 0.50 and 0.58 / 0.40.
  Asking for probabilities adds a little work per token; effect on req/s Unknown (same for both formats).
- Known failure case (G4, explain prompt): one reproducible neighbour-entity error, D02's project code answered with
  C02's. `RUN_PROBE` prints the top-5 token probabilities for that question (auto / kush4 / kush8).
- Time: about 5 min per cache format, plus server starts.
""", [
    (C, r"""import signal, urllib.request
RAG_MODEL, KV_GIB, TOP_K, CONC, N_DOCS = "Qwen/Qwen2.5-7B-Instruct", 4, 32, 64, 40
RUN_UNPINNED, RUN_PROBE = False, False
D = outdir("09_rag")
URL = "http://localhost:8000/v1"

def start(kv, kv_gib):
    env_ = dict(os.environ, MODEL=RAG_MODEL, PORT="8000", MAX_LEN="32768", KV_GIB=str(kv_gib or ""),
                PATH=f"{Path(PY).parent}:{os.environ['PATH']}")   # vllm / python3 of this kernel's environment
    log = open(D / f"server_{kv}_{kv_gib or 'unpinned'}.log", "w")
    p = subprocess.Popen(["bash", str(KIT / "serve.sh"), kv], env=env_, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 1200:        # first start downloads weights and builds kernels
        try:
            urllib.request.urlopen(URL + "/models", timeout=5)
            return p
        except Exception:
            if p.poll() is not None:
                raise RuntimeError(f"server {kv} exited:\n" + Path(log.name).read_text()[-3000:])
            time.sleep(5)
    stop(p)
    raise RuntimeError(f"server {kv} not ready after 20 min")

def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=120)
    except Exception:
        os.killpg(p.pid, signal.SIGKILL)
    wait_gpu_free()

SCEN = {"seq_short": "--mode rag",
        "load_short": f"--mode rag --concurrency {CONC}",
        "load_explain": f"--mode rag --concurrency {CONC} --answer-style explain",
        "doc_chat": "--mode doc-chat"}

def run_kv(kv, kv_gib=KV_GIB, scen=SCEN, tag=""):
    todo = {s: D / f"{s}{tag}_{kv}.jsonl" for s in scen}
    todo = {s: f for s, f in todo.items() if not done(f)}
    if not todo:
        return
    p = start(kv, kv_gib)
    try:
        for s, f in todo.items():
            sh(f"{PY} {KIT / 'rag_client.py'} --base-url {URL} --tag {kv} --n-docs {N_DOCS} --top-k {TOP_K} "
               f"{scen[s]} --logprobs --out {f}", cwd=KIT, log=D / f"{s}{tag}_{kv}.log")
    finally:
        stop(p)

for kv in ("auto", "kush4"):
    run_kv(kv)
if RUN_UNPINNED:
    for kv in ("auto", "kush4"):
        run_kv(kv, None, {"seq_short": SCEN["seq_short"], "load_short": SCEN["load_short"]}, tag="_unpinned")"""),
    (C, r"""def stats(f):
    rows = jl(f)
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return None
    wall = rows[0]["wall_s"]
    tt = sorted(r["ttft_s"] for r in ok if r.get("ttft_s") is not None)
    return {"rows": rows, "n": len(rows), "errors": len(rows) - len(ok),
            "acc": sum(bool(r["correct"]) for r in ok), "req_s": len(ok) / wall,
            "out_tok_s": sum(r.get("completion_tokens") or 0 for r in ok) / wall,
            "ttft50": median(tt), "ttft95": statistics.quantiles(tt, n=20)[18] if len(tt) > 1 else median(tt),
            "ttft_later": median([r["ttft_s"] for r in ok[1:] if r.get("ttft_s") is not None]),
            "ms_tok": median([1000 * r["tpot_s"] for r in ok if r.get("tpot_s")]),
            "out_mean": statistics.mean([r.get("completion_tokens") or 0 for r in ok])}

sys.path.insert(0, str(KIT))
import rag_compare as RC                  # kind(): "confident" / "tie" / "unknown" (no probabilities: counted)

def flips(a, k):
    by = {r["q"]: r for r in a["rows"] if "error" not in r}
    lost = [r for r in k["rows"] if r["q"] in by and by[r["q"]]["correct"] and not r.get("correct")]
    won = [r for r in k["rows"] if r["q"] in by and r.get("correct") and not by[r["q"]]["correct"]]
    ties = sum(RC.kind(by[r["q"]], r) == "tie" for r in lost)
    return len(lost), len(won), ties

table_rows, ST = [], {}
for tag in ("", "_unpinned"):
    for s in SCEN:
        a, k = stats(D / f"{s}{tag}_auto.jsonl"), stats(D / f"{s}{tag}_kush4.jsonl")
        if not (a and k):
            continue
        ST[s + tag] = (a, k, flips(a, k))
        for kv, v in (("auto", a), ("kush4", k)):
            table_rows.append({"scenario": s + tag, "kv": kv, "accuracy": f"{v['acc']}/{v['n']}", "errors": v["errors"],
                               "req/s": f"{v['req_s']:.2f}", "vs auto": x(ratio(v["req_s"], a["req_s"])),
                               "out tok/s": f"{v['out_tok_s']:.1f}", "TTFT p50 s": f"{v['ttft50']:.3f}",
                               "TTFT p95 s": f"{v['ttft95']:.3f}", "later TTFT p50 s": f"{v['ttft_later']:.3f}",
                               "ms/token p50": num(v["ms_tok"], 1), "out tokens mean": f"{v['out_mean']:.0f}",
                               "lost / gained (near ties)": "" if kv == "auto" else "%d / %d (%d)" % ST[s + tag][2]})
show(table_rows)

g = lambda s: ST.get(s)
if g("load_short"):
    a, k, _ = g("load_short")
    gate("G1", "09", "RAG requests/s under load, short answers (G4: 1.19x)", ">= 1.10x", x(k["req_s"] / a["req_s"]),
         k["req_s"] / a["req_s"] >= 1.10)
    gate("G2", "09", "RAG TTFT p50 under load, short answers (G4: −16%)", "kush4 <= auto",
         f"{k['ttft50']:.2f} vs {a['ttft50']:.2f} s", k["ttft50"] <= a["ttft50"])
if g("load_explain"):
    a, k, _ = g("load_explain")
    gate("G3", "09", "RAG TTFT p50 under load, explain style (G4: −55%)", "<= 0.8x auto",
         f"{k['ttft50']:.2f} vs {a['ttft50']:.2f} s ({x(k['ttft50'] / a['ttft50'])})", k["ttft50"] <= 0.8 * a["ttft50"])
if ST:
    net = lambda f: f[0] - f[2] - f[1]                        # confident losses − gains
    worst = max(ST.items(), key=lambda kv: net(kv[1][2]))
    l, w, t = worst[1][2]
    gate("G4", "09", "RAG confident answers lost − gained vs auto, worst scenario (G4: 0-1)", "<= 2",
         f"{l - t} confident lost / {w} gained ({worst[0]})", net(worst[1][2]) <= 2)
    gate("G4t", "09", "RAG near ties that went the other way (16-bit cache < 0.8 sure)", "INFO",
         ", ".join(f"{s}: {f[2]}" for s, (_, _, f) in ST.items() if f[2]) or "none", "INFO")
if g("seq_short"):
    a, k, _ = g("seq_short")
    gate("G5", "09", "sequential, short answers (G4: 1.13x pinned; −4% unpinned)", "INFO", x(k["req_s"] / a["req_s"]), "INFO")
if g("doc_chat"):
    a, k, _ = g("doc_chat")
    gate("G6", "09", "doc-chat: later questions TTFT p50 (prefix reuse)", "INFO",
         f"auto {a['ttft_later']:.3f} s, kush4 {k['ttft_later']:.3f} s", "INFO")
for s in SCEN:
    if g(s):
        print(f"\n### {s}")
        sh(f"{PY} {KIT / 'rag_compare.py'} {D / f'{s}_auto.jsonl'} {D / f'{s}_kush4.jsonl'}", cwd=KIT, filt=False)"""),
    (C, r"""# Known failure case: top-5 token probabilities at every output token, D02 question, explain prompt
if RUN_PROBE:
    Qd = "What is the internal project code of Company D02?"     # right: 25716; C02's code: 73262
    for kv in ("auto", "kush4", "kush8"):
        p = start(kv, KV_GIB)
        try:
            sh(f"{PY} {KIT / 'rag_probe.py'} --base-url {URL} --tag {kv} --question '{Qd}' --top-k {TOP_K} "
               f"--answer-style explain --max-tokens 96 --out {D / f'probe_{kv}.json'}", cwd=KIT, filt=False)
        finally:
            stop(p)
show_gates("09")"""),
])

# ====================================================================== 10 compatibility
CH["10_compatibility"] = chapter(r"""# 10 · Is my model compatible? (`bench/smoke_models.py`)

Two steps, both from the repository's own utility:

```
1. config check (seconds, no GPU)     config.json ──► predicted: runs / runs (hybrid) / refused because ...
                                                     + which decode kernel: tensor cores or CUDA cores
2. smoke run (minutes per model)      vLLM bf16 cache, then kushkash int4, each in its own process:
                                       4 chat prompts · ~3k-token passkey · perplexity on 8 x 1k windows
                                      ──► WORKS / WORKS, CHECK / BROKEN / CRASH / REFUSED / MODEL FAILS
```

| Verdict | Meaning |
|---|---|
| WORKS | perplexity within +0.5% of bf16, answers intact |
| WORKS, CHECK | perplexity +0.5..2%: run `bench/quality.py` before trusting it |
| BROKEN | passkey lost (bf16 found it), degenerate text, or perplexity > +2% |
| CRASH | kushkash started but failed |
| REFUSED | kushkash refused at startup, with the reason (sliding window, MLA, head size ...) |
| MODEL FAILS | the model does not load with vLLM's own cache either (not kushkash's problem) |

8 windows are too few for a quality claim: WORKS means "starts and is not visibly broken". Gated repositories
need `HF_TOKEN` and an accepted license, or their config is not readable.

| Gate | Bar |
|---|---|
| K.<model> | each model in `SMOKE_MODELS`: verdict WORKS (**WARN** for WORKS, CHECK) and the config check predicted it |
""", [
    (C, r"""import smoke_models as SM

def check(models):
    rows = []
    for m in models:
        try:
            c = SM.config_check(SM.fetch_config(m))
        except Exception as e:                      # gated, missing, offline
            c = {"refused": [], "notes": [f"config not readable: {type(e).__name__}"], "kernel": "?"}
        rows.append({"model": m, "prediction": SM.predicted(c), "decode kernel": c.get("kernel"),
                     "head size": c.get("head_size"), "q heads / KV head": c.get("group"),
                     "weights": c.get("weights"), "notes": "; ".join(c.get("notes", []))})
    show(rows)
    return rows

# step 1: any Hugging Face model id; edit the list
check(["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B", "unsloth/Llama-3.1-8B-Instruct", "Qwen/Qwen3.6-35B-A3B",
       "mistralai/Mistral-7B-Instruct-v0.3", "unsloth/gemma-2-9b-it", "microsoft/Phi-3.5-mini-instruct",
       "deepseek-ai/DeepSeek-V2-Lite-Chat", "openai/gpt-oss-20b"])"""),
    (C, r"""# the same check over the Hub's most downloaded text-generation models (no GPU; ~1-2 min, needs internet)
RUN_TOP = True
D = outdir("10_compatibility")
if RUN_TOP:
    bench("smoke_models.py", f"--top 100 --check-only --out-dir {D / 'top100'}", filt=False)"""),
    (C, r"""# step 2: smoke run, one bf16 + one kush4 engine per model (resumable)
SMOKE_MODELS = ["Qwen/Qwen2.5-7B-Instruct", "unsloth/Llama-3.1-8B-Instruct", "Qwen/Qwen3-8B"]
SD = D / "smoke"
bench("smoke_models.py", f"--models {','.join(SMOKE_MODELS)} --out-dir {SD}")      # add --delete-after to free disk (other chapters reuse these models)
pred = {r["model"]: r["prediction"] for r in check(SMOKE_MODELS)}
for m in SMOKE_MODELS:
    v = SM.verdict(str(SD / slug(m))) if (SD / slug(m)).is_dir() else {"verdict": "not run", "why": ""}
    runs_pred = pred[m].startswith("runs")
    ok = {"WORKS": True, "WORKS, CHECK": "WARN"}.get(v["verdict"], False)
    if v["verdict"] == "REFUSED" and not runs_pred:
        ok = True                                   # refusal predicted and confirmed
    gate(f"K.{m.split('/')[-1]}", "10", f"{m}: smoke run", "WORKS, as predicted",
         f"{v['verdict']} (predicted: {pred[m]})", ok if v["verdict"] != "not run" else None, v.get("why", "")[:120])
sh(f"{PY} {BENCH / 'smoke_models.py'} --report {SD}", filt=False)"""),
    (M, r"""**One model per architecture** (the README's compatibility-table recipe; long, downloads many models):

```bash
python bench/smoke_models.py --top 100 --one-per-arch --min-params 1e9 --max-params 9e9 --out-dir top100 \
    --skip-weights modelopt --skip-predicted-refusals --delete-after
```

On a large GPU raise `--max-params` (e.g. `3.5e10`) to include bigger architectures; Nemotron-H and other Mamba-2
hybrids are predicted "runs (hybrid, untested)": a first run tests that prediction."""),
    (C, r"""show_gates("10")"""),
])

# ====================================================================== 11 large model
CH["11_large_model"] = chapter(r"""# 11 · A large model, chosen to fit this machine

Chapters 02-09 use 7-8B models (35B in 08), so on a GPU with a lot of memory they test the *format* under a pinned
budget, not a model sized for the hardware. This chapter picks **the largest model that fits** and runs it with
vLLM's default cache and kushkash int4.

```
candidates, largest first           weights (calculated)   pick the first that fits:
  Qwen2.5-72B-Instruct (bf16)          135.5 GiB             0.90 x GPU memory x TP
  Qwen2.5-72B-Instruct-AWQ              38.5 GiB               − weights − 4 GiB / GPU (activations, buffers)
  Qwen2.5-32B-Instruct (bf16)           61.0 GiB               >= 8 GiB of KV cache per GPU
  Qwen2.5-32B-Instruct-AWQ              18.2 GiB             and free disk >= 1.1 x weights + 20 GB
  Qwen2.5-14B-Instruct-AWQ               9.8 GiB             TP = 1 first, then 2 / 4 / 8 if that many GPUs are visible
```

| Gate | Check | Bar (set before the run) |
|---|---|---|
| B0 | which model, how many GPUs, KV room | INFO |
| B1 | `smoke_models` config check | predicted "runs" |
| B2 | tokens held, memory by `gpu_memory_utilization 0.90` (`vllm_compare.py --no-throughput`) | kush4 / auto >= 2.80x (as C4) |
| B3 | passkey 8k / 16k, same run | kush4 10/10, 10/10 |
| B4 | Δppl, WikiText-2, 128 x 2k windows (`quality.py`) | <= +0.02 and CI upper <= +0.03 (as Q1) |
| B5 | output tok/s, 2k prompt + 2k output, whole waves (`rivals.py`) | INFO: no README number for large models |

- Weight sizes are parameters x bytes per weight plus fp16 embeddings and the output layer (calculated, not
  read from the Hub); about 1-2 GiB of error makes no difference to which model is picked.
- `LARGE_MODEL = "..."` and `LARGE_TP = n` below override the choice.
- Time: Unknown (one download of up to ~145 GB, then 4 engine starts and a throughput run).
""", [
    (C, r"""LARGE_MODEL, LARGE_TP = None, None          # set both to override the automatic choice
CANDIDATES = [("Qwen/Qwen2.5-72B-Instruct", 135.5), ("Qwen/Qwen2.5-72B-Instruct-AWQ", 38.5),
              ("Qwen/Qwen2.5-32B-Instruct", 61.0), ("Qwen/Qwen2.5-32B-Instruct-AWQ", 18.2),
              ("Qwen/Qwen2.5-14B-Instruct-AWQ", 9.8)]            # (model, weights GiB, calculated)
D = outdir("11_large_model")
mem, ngpu = gpu_info()["mem_gib"], n_gpus()
disk_gb = shutil.disk_usage(ROOT).free / 1e9

def kv_room(weights, tp):
    return 0.90 * mem - weights / tp - 4.0                     # GiB of KV per GPU (calculated)

def pick():
    for model, w in CANDIDATES:
        cached = (Path.home() / ".cache/huggingface/hub" / f"models--{model.replace('/', '--')}").exists()
        if not cached and disk_gb < 1.1 * w * 1.074 + 20:       # GiB -> GB
            continue
        for tp in (1, 2, 4, 8):
            if tp <= ngpu and kv_room(w, tp) >= 8.0:
                return model, w, tp
    return None, None, None

if LARGE_MODEL:
    w = dict(CANDIDATES).get(LARGE_MODEL)
    LM, LW, LTP = LARGE_MODEL, w, LARGE_TP or 1
else:
    LM, LW, LTP = pick()
TP_ENV = {"CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in range(LTP))} if LTP and LTP > 1 else None
if LM:
    gate("B0", "11", "large model chosen for this machine", "INFO",
         f"{LM} on {LTP} GPU(s): weights {LW} GiB, KV room ~{kv_room(LW or 0, LTP):.0f} GiB per GPU (calculated)", "INFO")
else:
    gate("B0", "11", "large model chosen for this machine", "a candidate fits",
         f"none fits: {mem} GiB x {ngpu} GPU(s), {disk_gb:.0f} GB disk", "SKIP")"""),
    (C, r"""import smoke_models as SM
if LM:
    try:
        cfg = SM.config_check(SM.fetch_config(LM))
        pred = SM.predicted(cfg)
    except Exception as e:
        cfg, pred = {}, f"config not readable: {type(e).__name__}"
    gate("B1", "11", f"{LM}: config check", 'predicted "runs"',
         f"{pred} (kernel {cfg.get('kernel')}, {cfg.get('group')} q heads / KV head)", pred.startswith("runs"))
    tpf = f"--tensor-parallel {LTP}" if LTP > 1 else ""
    F = D / "compare.jsonl"
    if not done(F):
        bench("vllm_compare.py", f"--model {LM} --kv auto,kush4 --no-throughput --mem 0.90 {tpf} --out {F}", env=TP_ENV)
    bench("quality.py", f"--models {LM} --kv auto,kush4 --gsm8k-n 0 {tpf} --out-dir {D / 'quality'}", env=TP_ENV)
    RV = D / "rivals.jsonl"
    if not done(RV):
        bench("rivals.py", f"--model {LM} --kv auto,kush4 --repeats 1 --tp-seconds 1 --mem 0.90 {tpf} --out {RV}",
              env=TP_ENV)"""),
    (C, r"""import quality as Q
if LM:
    acc = {r["kv"]: r for r in jl(D / "compare.jsonl")}
    a, k = acc.get("auto", {}), acc.get("kush4", {})
    cr = ratio(k.get("kv_tokens"), a.get("kv_tokens"))
    qr = Q.load_runs(str(D / "quality")).get(LM, {})
    c = Q.compare(qr["auto"], qr["kush4"]) if "auto" in qr and "kush4" in qr else {}
    tp = {r["kv"]: r for r in jl(D / "rivals.jsonl") if r.get("phase") == "throughput"}
    rows = []
    for kv in ("auto", "kush4"):
        r, t = acc.get(kv, {}), tp.get(kv, {})
        rows.append({"kv": kv, "tokens held": num(r.get("kv_tokens")), "x auto": x(ratio(r.get("kv_tokens"), a.get("kv_tokens"))),
                     "ppl (chunked)": r.get("ppl_chunked"), "passkey 8k / 16k": f"{r.get('passkey_8k')} / {r.get('passkey_16k')}",
                     "out tok/s": num(t.get("throughput_out_tok_s"), 1),
                     "vs auto": x(ratio(t.get("throughput_out_tok_s"), tp.get("auto", {}).get("throughput_out_tok_s"))),
                     "in flight": t.get("mean_running"), "ms/step": t.get("ms_per_step"), "preemptions": t.get("preemptions")})
    md(f"**{LM}** on {LTP} GPU(s)")
    show(rows)
    gate("B2", "11", "tokens held, kush4 vs auto (gpu_memory_utilization 0.90)", ">= 2.80x", x(cr),
         None if cr is None else cr >= 2.80)
    pk = (k.get("passkey_8k"), k.get("passkey_16k"))
    gate("B3", "11", "passkey 8k / 16k with kush4", "10/10, 10/10", " / ".join(map(str, pk)),
         None if None in pk else pk == ("10/10", "10/10"))
    gate("B4", "11", "kush4 Δppl", "<= +0.02, CI upper <= +0.03",
         "not run" if "dppl" not in c else f"{c['dppl']:+.4f} [{c['dppl_ci'][0]:+.4f}, {c['dppl_ci'][1]:+.4f}]",
         None if "dppl" not in c else (c["dppl"] <= 0.02 and c["dppl_ci"][1] <= 0.03))
    tr = ratio(tp.get("kush4", {}).get("throughput_out_tok_s"), tp.get("auto", {}).get("throughput_out_tok_s"))
    gate("B5", "11", "throughput kush4 vs auto, 2k + 2k", "INFO (no README number)",
         "not run" if tr is None else f"{x(tr)} (in flight {tp['auto'].get('mean_running')} vs {tp['kush4'].get('mean_running')})",
         "INFO" if tr is not None else None)
show_gates("11")"""),
])

# ====================================================================== 12 scorecard
CH["12_scorecard"] = chapter(r"""# 12 · Scorecard

Every gate from every chapter, against the bar set before its run. **PASS** = bar met, **FAIL** = missed,
**WARN** = met with a caveat, **INFO** = measured, no bar, **SKIP** = not run (reason in *measured*).
*last run* = when the row was recorded; rows are kept until that check runs again (delete
`kk_results/gates.json` for a clean pass). *run* = an 8-character id of everything that identifies the run (commit,
package versions, GPU and its UUID, driver, clocks, power limit, host, CPU, RAM); the **Runs** table lists every
field per id. More than one id in the scorecard is flagged.

A FAIL is a result, not an error: report it with the environment block below. A README-claim miss changes the
README row, never the bar.
""", [
    (C, r"""G = gates()
rids = list(dict.fromkeys(g.get("run") for g in G if g.get("run")))
RT = runs_table(rids)
if len(rids) > 1:
    md(f"**WARN: rows come from {len(rids)} different runs** (commit, software, GPU or host differ). "
       "Compare the *run* column with the table below, or delete `kk_results/gates.json` and rerun.")
old = sum(1 for g in G if not g.get("run"))
if old:
    md(f"{old} rows were recorded before run ids existed (run = —).")
md("### Runs in this scorecard")
show([{"field": k, **{r["run"]: r.get(k) for r in RT}} for k in (RT[0] if RT else {})])
cnt = collections.Counter(g["status"] for g in G)
md(" · ".join(f"**{k}** {v}" for k, v in sorted(cnt.items())))
TITLES = {"00": "Setup", "01": "Tests", "02": "Capacity", "03": "Quality", "04": "Throughput", "05": "Long context",
          "06": "Under load", "07": "RAM tier", "08": "Hybrids", "09": "RAG", "10": "Compatibility",
          "11": "Large model"}
lines = []
for ch, title in TITLES.items():
    rows = [g for g in G if g["chapter"] == ch]
    if rows:
        lines += [f"\n### {ch} · {title}\n", table(rows, GATE_COLS)]
report = "\n".join(lines)
md(report)
(RES / "scorecard.md").write_text("# kushkash benchmark scorecard\n\n## Runs\n\n"
                                  + table([{"field": k, **{r["run"]: r.get(k) for r in RT}} for k in (RT[0] if RT else {})])
                                  + "\n\n" + " · ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + "\n" + report + "\n")
print(f"\nwritten: {RES / 'scorecard.md'} (paste it into a GitHub issue with the logs in {LOGS})")
fails = [g["id"] for g in G if g["status"] == "FAIL"]
print("FAIL:", ", ".join(fails) if fails else "none")"""),
])

# ====================================================================== intro + book files
INTRO = r"""# kushkash benchmark book

Checks every measured claim in the kushkash README on **your** GPU, against vLLM's default 16-bit KV cache, and
prints the numbers side by side: default vs kushkash, the ratio, and **PASS / FAIL against a bar set before the
run**. Written for large datacenter GPUs; it runs on any NVIDIA GPU with compute capability 7.5+.

```
00 setup ─► 01 tests ─► 02 capacity ─► 03 quality ─► 04 throughput ─► 05 long context ─► 06 under load
   │            │ fail: stop here                                                         07 RAM tier
   │                                                                                      08 hybrids
   └─ records GPU / versions          09 RAG ─► 10 compatibility ─► 11 large model ─► 12 scorecard
```

## How to run

1. A machine with an NVIDIA GPU, Python 3.10+, git, >= 250 GB free disk, >= 32 GiB free RAM, internet access
   (Hugging Face downloads: Qwen2.5-7B, Qwen3-8B (+AWQ), Llama-3.1-8B, Qwen2.5-7B-1M, Qwen3.6-35B-A3B).
2. Open the chapters **in order** in Jupyter and run all cells. Each chapter starts with the same settings cell:
   it uses the kushkash checkout the notebook sits in (on Colab, where a notebook opens alone, it clones the
   repository's `main`), installs `kushkash[vllm,test]` from that checkout if missing, and writes results to
   `$KK_ROOT/kk_results/` (default `~/kk-bench`, `/content` on Colab), never inside the repository.
3. Or headless: `bash run_all.sh` (executes every chapter in place, no timeout).
4. Chapter 12 writes `kk_results/scorecard.md`.

Runs are resumable: finished results are kept and skipped (`KK_RERUN=1` redoes them). One GPU is used
(`KK_GPU`, default 0); chapter 01 also uses up to 4 GPUs for the tensor-parallel tests, chapter 03 two.

## What can differ by GPU (and why the book does what it does)

| Point | Effect | What the book does |
|---|---|---|
| **Large memory** | a 7B model's cache never fills: kushkash has nothing to gain (measured: −4% on a 96 GB GPU without memory pressure) | pins the KV budget (`--kv-gib`) for like-for-like claims; adds one production-size run (24 GiB), a 32 GiB capacity check, and chapter 11: the largest model that fits the machine |
| **Kernel architecture** | kushkash builds PTX for the GPU; if its Mojo cannot target it, it falls back to `sm_80` PTX silently (correct, maybe slower) | gate S3 reads the PTX target |
| **Compute capability 10.x** | vLLM's `nvfp4` KV cache exists only there; the README has no number for it | added as an extra rival in chapters 03-04 (INFO) |
| **fp8 attention paths differ by architecture** | the README's "fp8 breaks Qwen2.5" was measured on an L4 | gate Q4 checks it |
| **vLLM 0.34 startup** | capacity under `gpu_memory_utilization` is bimodal (cause Unknown) | pinned budgets for comparisons; C4 runs twice |

## Claims and bars

| README claim | Chapter | Bar |
|---|---|---|
| int4 holds 3.46x the tokens, int8 1.85x | 02 | >= 3.30x, >= 1.80x |
| perplexity about +0.1%, GSM8K unchanged | 03 | Δppl <= +0.02; GSM8K CI includes 0 |
| vLLM fp8 breaks Qwen2.5 | 03 | fp8 ppl >= 2x |
| throughput 2.6x (L4) / 2.2x (RTX PRO 6000) | 04 | >= 2.0x |
| faster than `int4_per_token_head` (1.62x) | 04 | >= 1.2x |
| no growth with context to 32k / 128k | 05 | <= +0.20% / +0.25% relative |
| retrieval unchanged (needles with look-alikes) | 05 | kush4 >= auto − 1 |
| perplexity unchanged under load | 06 | CI includes 0 or \|Δ\| <= 0.002 |
| RAM tier: revisit TTFT 0.137 s vs 3.81 s | 07 | <= 0.5x |
| hybrids: Δppl +0.005, prefix caching 10/10 | 08 | CI upper <= +0.02; P1-P3 PASS |
| RAG under load (not in README; G4 runs) | 09 | >= 1.10x req/s, <= 2 confident answers lost |
| (no README claim) the largest model that fits this machine | 11 | capacity >= 2.80x, Δppl <= +0.02, passkey 10/10 |

## Limits of this book

- **One run per setting**, as in the README. A ratio near its bar needs repeats (`rivals.py --repeats 3`).
- Times are known for an L4 / A100 / RTX PRO 6000 only; on other GPUs: Unknown.
- Not covered: SGLang, Hugging Face transformers, contexts beyond 128k, tensor-parallel throughput.
"""

RUN_ALL = r"""#!/usr/bin/env bash
# Execute every chapter in order, in place (outputs saved in the notebooks). Results: $KK_ROOT/kk_results/
set -euo pipefail
cd "$(dirname "$0")"
for nb in 0*.ipynb 1*.ipynb; do
  echo "=== $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb" || echo "!!! $nb failed, continuing"
done
"""

CONFIG = """title: kushkash benchmark book
author: kushkash
execute:
  execute_notebooks: "off"      # run the notebooks on a GPU machine; the book only renders them
repository:
  url: https://github.com/altunyurt/kushkash
html:
  use_repository_button: true
"""

README = """# kushkash benchmark book

Checks the README's measured claims on your GPU, default cache vs kushkash, with pass/fail bars set before each run.
Start with `intro.md`.

- **From a checkout:** `pip install ".[vllm,test]" datasets jupyterlab`, open `bench/book/` in JupyterLab, run the
  chapters in order (or `bash bench/book/run_all.sh`). The notebooks use the checkout they sit in.
- **On Colab:** open a notebook from GitHub (links in the README, section 12); it clones the repository itself.
- Results: `$KK_ROOT/kk_results/` (default `~/kk-bench`, `/content` on Colab), never inside the repository.
- Edit `make_book.py`, then `python bench/book/make_book.py`: the notebooks are generated (do not edit them).
- Render as a book (optional): `pip install "jupyter-book<2" && jupyter-book build bench/book`
"""


def cells_of(spec, prefix):
    out = []
    for i, (kind, src) in enumerate(spec):
        c = nbf.v4.new_markdown_cell(src) if kind == M else nbf.v4.new_code_cell(src)
        c.id = f"{prefix}-{i:02d}"                  # stable ids: regenerating gives identical files
        out.append(c)
    return out


META = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}


def write(nb, path):
    path.write_text(nbf.writes(nb) + "\n")


OUT.mkdir(parents=True, exist_ok=True)
toc = ["format: jb-book", "root: intro", "chapters:"]
for name, spec in CH.items():
    write(nbf.v4.new_notebook(cells=cells_of(spec, name[:2]), metadata=META), OUT / f"{name}.ipynb")
    toc.append(f"- file: {name}")
(OUT / "_toc.yml").write_text("\n".join(toc) + "\n")
(OUT / "_config.yml").write_text(CONFIG)
(OUT / "intro.md").write_text(INTRO)
(OUT / "run_all.sh").write_text(RUN_ALL)
(OUT / "README.md").write_text(README)

allc = cells_of([(M, INTRO)], "in")
for i, (name, spec) in enumerate(CH.items()):
    body = spec if i == 0 else [c for c in spec if c[1] != BOOT]
    allc += cells_of(body, f"a{name[:2]}")
write(nbf.v4.new_notebook(cells=allc, metadata=META), OUT / "kushkash_bench_all.ipynb")
print("wrote", OUT)
