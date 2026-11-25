"""kkbook: helpers shared by every chapter of the kushkash benchmark book.

Nothing here touches the GPU: every benchmark runs in its own process (vLLM sizes its KV cache from the GPU memory
that is free when it starts, so the notebook kernel must not hold any).
"""
from __future__ import annotations

import collections
import datetime as _dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ["KK_ROOT"])                  # results (outside the repository)
REPO = Path(os.environ.get("KK_REPO") or Path(__file__).resolve().parents[2])   # the kushkash checkout
BENCH = REPO / "bench"
KIT = BENCH / "rag"
RES = ROOT / "kk_results"
LOGS = RES / "logs"
GATES = RES / "gates.json"
PY = sys.executable
GPU = os.environ.get("KK_GPU", "0")
RERUN = os.environ.get("KK_RERUN", "0") == "1"      # 1 = redo runs whose results already exist
for _p in (RES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))                 # bench/quality.py etc. are importable for their statistics


# ---------------------------------------------------------------- running things
_KEEP = re.compile(r"^\[\s*[\d.]+s\]|^\||RESULT|ERROR|Error|Traceback|WARNING|PASS|FAIL|passed|failed|skipped|"
                   r"^=+ |^\$ |^== |accuracy|TTFT|wall |decode |exit ")


def sh(cmd: str, log: str | Path | None = None, env: dict | None = None, cwd: Path | None = None,
       filt: bool = True, tail: int = 30) -> int:
    """Run a shell command (bash), stream its output, keep the whole output in a log file. Returns the exit code.
    filt=True prints only progress / result lines (vLLM logs are long); the full text is always in the log."""
    e = dict(os.environ)
    e.update({k: str(v) for k, v in (env or {}).items()})
    if log is None:
        stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(cmd.split()[1] if len(cmd.split()) > 1 else cmd).stem)[:40]
        log = LOGS / f"{_dt.datetime.now():%m%d_%H%M%S}_{stem}.log"
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {cmd}\n  (full log: {log})", flush=True)
    t0, last = time.time(), collections.deque(maxlen=tail)
    with open(log, "a") as lf:
        p = subprocess.Popen(cmd, shell=True, executable="/bin/bash", cwd=str(cwd or REPO), env=e,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
        for line in p.stdout:
            lf.write(line)
            last.append(line)
            if not filt or _KEEP.search(line):
                print(line, end="", flush=True)
        rc = p.wait()
    if rc and filt:
        print("---- last lines ----\n" + "".join(last), flush=True)
    print(f"[exit {rc}, {(time.time() - t0) / 60:.1f} min]", flush=True)
    return rc


def bench(script: str, args: str, **kw) -> int:
    """python bench/<script> <args>, from the repository root."""
    return sh(f"{PY} {BENCH / script} {args}", **kw)


def done(path: Path) -> bool:
    """True if a result file exists and should be kept (KK_RERUN=1 forces a rerun)."""
    path = Path(path)
    if RERUN and path.exists():
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    return path.exists() and (path.is_dir() or path.stat().st_size > 0)


def outdir(*parts) -> Path:
    p = RES.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def jl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- GPU facts (nvidia-smi only: no CUDA context here)
def smi(fields: str, gpu: str | None = GPU) -> list[list[str]]:
    cmd = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"] + (["-i", gpu] if gpu else [])
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except Exception:
        return []
    return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines()]


def gpu_info() -> dict:
    r = smi("name,compute_cap,memory.total,driver_version")
    if not r:
        return {"name": "no NVIDIA GPU found", "cc": "0.0", "mem_gib": 0.0, "driver": "?"}
    name, cc, mem, drv = r[0]
    return {"name": name, "cc": cc, "mem_gib": round(float(mem) / 1024, 1), "driver": drv}


def cc_major() -> int:
    try:
        return int(gpu_info()["cc"].split(".")[0])
    except ValueError:
        return 0


def nvfp4_available() -> bool:
    """vLLM's nvfp4 KV cache needs compute capability 10.x (README section 3)."""
    return cc_major() == 10


def n_gpus() -> int:
    return len(smi("name", gpu=None))


def gpu_used_mib() -> float:
    r = smi("memory.used")
    return float(r[0][0]) if r else 0.0


def wait_gpu_free(limit_mib: float = 1500, timeout: float = 300) -> None:
    t0 = time.time()
    while gpu_used_mib() > limit_mib and time.time() - t0 < timeout:
        time.sleep(3)


def ram_free_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


# ---------------------------------------------------------------- run identity (which build, which machine)
RUNS = RES / "runs.json"
_RUN: dict | None = None
_SM_CORES = {"7.5": 64, "8.0": 64, "8.6": 128, "8.7": 128, "8.9": 128, "9.0": 128}   # FP32 cores per SM; others Unknown


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "?"


def _smi1(field: str) -> str:
    r = smi(field)
    v = r[0][0] if r and r[0] else "?"
    return "?" if v.startswith("[") else v              # [N/A], [Not Supported]


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or "?"


def _ver(pkg: str) -> str:
    import importlib.metadata as im
    try:
        return im.version(pkg)
    except im.PackageNotFoundError:
        return "—"


def run_info() -> dict:
    """Everything that identifies a run: build, software, GPU, host. Computed once per notebook kernel; the torch
    probe runs in a child process (the kernel keeps no CUDA context). run_id = hash of all fields but the host load."""
    global _RUN
    if _RUN is not None:
        return _RUN
    import hashlib, platform, socket
    probe = ("import json, torch; p = torch.cuda.get_device_properties(0); "
             "print(json.dumps({'sms': p.multi_processor_count, 'cuda': torch.version.cuda, "
             "'cudnn': torch.backends.cudnn.version()}))")
    t = {}
    try:
        out = subprocess.run([PY, "-c", probe], capture_output=True, text=True, timeout=180).stdout.strip()
        t = json.loads(out.splitlines()[-1]) if out else {}
    except Exception:
        pass
    cc = _smi1("compute_cap")
    sms = t.get("sms")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    info = {
        "commit": _git("rev-parse", "--short=10", "HEAD") + ("+dirty" if dirty and dirty != "?" else ""),
        "git describe": _git("describe", "--tags", "--always", "--dirty"),
        "commit date": _git("log", "-1", "--format=%cs"),
        "kushkash": _ver("kushkash"), "vllm": _ver("vllm"), "torch": _ver("torch"),
        "torch CUDA": t.get("cuda", "?"), "cuDNN": t.get("cudnn", "?"),
        "mojo": _ver("mojo"), "max-core": _ver("max-core"), "transformers": _ver("transformers"),
        "python": platform.python_version(),
        "gpu": _smi1("name"), "gpu uuid": _smi1("uuid"), "gpu index": GPU, "gpus on host": n_gpus(),
        "compute capability": cc, "SMs": sms if sms is not None else "?",
        "CUDA cores (calculated)": sms * _SM_CORES[cc] if sms and cc in _SM_CORES else "Unknown",
        "gpu memory MiB": _smi1("memory.total"), "max SM clock MHz": _smi1("clocks.max.sm"),
        "max memory clock MHz": _smi1("clocks.max.memory"), "power limit W": _smi1("power.limit"),
        "PCIe": f"gen {_smi1('pcie.link.gen.max')} x{_smi1('pcie.link.width.max')}",
        "ECC": _smi1("ecc.mode.current"), "MIG": _smi1("mig.mode.current"),
        "driver": _smi1("driver_version"), "vbios": _smi1("vbios_version"),
        "host": socket.gethostname(), "cpu": _cpu_model(), "cpu cores": os.cpu_count(),
        "ram GiB": round(int(next((l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                                   if l.startswith("MemTotal:")), 0)) / 2**20, 1),
        "os": platform.platform(),
    }
    info = {"run": hashlib.sha1(json.dumps(info, sort_keys=True).encode()).hexdigest()[:8], **info}
    runs = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    runs.setdefault(info["run"], {**info, "first seen": f"{_dt.datetime.now():%Y-%m-%d %H:%M}"})
    RUNS.write_text(json.dumps(runs, indent=1))
    _RUN = info
    return info


def runs_table(ids: list[str] | None = None) -> list[dict]:
    """One row per run id (all identity fields), for the runs named in ids (default: every run seen)."""
    runs = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    return [runs[i] for i in (ids if ids is not None else list(runs)) if i in runs]


def short_gpu(name: str) -> str:
    return re.sub(r"^NVIDIA\s+", "", name or "?")


# ---------------------------------------------------------------- gates (claims with bars set before the run)
def _load_gates() -> dict:
    return json.loads(GATES.read_text()) if GATES.exists() else {}


def gate(gid: str, chapter: str, claim: str, bar: str, measured, status, note: str = "") -> None:
    """Record one check. status: True / False (bar met / missed), or "INFO", "WARN", "SKIP"."""
    if type(status).__module__ == "numpy":          # numpy comparison results (np.bool_)
        status = bool(status)
    st = {True: "PASS", False: "FAIL", None: "SKIP"}.get(status, status) if isinstance(status, (bool, type(None))) \
        else str(status)
    g = _load_gates()
    g[f"{chapter}.{gid}"] = {"id": gid, "chapter": chapter, "claim": claim, "bar": bar, "measured": str(measured), "status": st,
              "note": note, "last run": f"{_dt.datetime.now():%Y-%m-%d %H:%M}"}
    ri = run_info()
    g[f"{chapter}.{gid}"].update({"run": ri["run"], "commit": ri["commit"], "kushkash": ri["kushkash"],
                                  "vllm": ri["vllm"], "gpu": short_gpu(ri["gpu"]), "host": ri["host"]})
    GATES.write_text(json.dumps(g, indent=1))
    print(f"{st:5} {gid}  {claim}: {measured}   (bar: {bar})" + (f"  [{note}]" if note else ""), flush=True)


def gates(chapter: str | None = None) -> list[dict]:
    g = sorted(_load_gates().values(), key=lambda x: (x["chapter"], x["id"]))
    return [x for x in g if chapter is None or x["chapter"] == chapter]


# ---------------------------------------------------------------- display
def md(text: str) -> None:
    try:
        from IPython.display import Markdown, display
        display(Markdown(text))
    except ImportError:
        print(text)


def table(rows: list[dict], cols: list[str] | None = None) -> str:
    if not rows:
        return "_no rows_"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    cell = lambda v: "—" if v is None or v == "" else str(v).replace("|", "\\|")   # a "|" in text splits the row
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def show(rows: list[dict], cols: list[str] | None = None) -> None:
    md(table(rows, cols))


GATE_COLS = ["status", "id", "claim", "bar", "measured", "note", "last run", "run", "commit", "gpu", "host"]


def show_gates(chapter: str) -> None:
    show(gates(chapter), GATE_COLS)


def ratio(a, b):
    return a / b if a and b else None


def x(v, nd: int = 2) -> str:
    return "—" if v is None else f"{v:.{nd}f}x"


def num(v, nd: int = 0) -> str:
    if v is None:
        return "—"
    return f"{v:,.{nd}f}" if isinstance(v, (int, float)) else str(v)


def median(xs):
    xs = [v for v in xs if v is not None]
    return statistics.median(xs) if xs else None


def slug(model: str) -> str:
    return model.replace("/", "__")
