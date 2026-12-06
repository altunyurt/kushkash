"""kush_decode_tc build variants: warps per block (NW), code prefetch (PF), scale staging (ST), int4 only.

    python bench/decode_variants.py                                  # every set below, both shapes
    python bench/decode_variants.py --sets d256g8 --shape 128,4096 --out dv.md

Why: at head_dim 256 the default int4 kernel spills (prefetch registers kn / vn push it past 255 registers) and the
staging buffer pushes G 7-8 past 48 KB at NW 2, forcing NW 1. The variants separate the three choices. Static counts
(ptxas, 2026-12-06): D 256 with PF 0 has 0-3 local loads / stores per page instead of 56-75.

Each variant is checked in its own process first (a fault cannot end the run): the real (default) decode launch is
captured, run, and compared with the variant's output. Same NW: bit-exact expected (PF / ST change no arithmetic);
other NW: max |diff| <= TOL x max |ref| (warps merge in a different order). Variants that pass are then timed in one
process: CUDA graphs, warm-up, interleaved rounds (order reversed every other round), median per variant, natural
occupancy (no pinning: occupancy is part of what a variant changes).

Bars (fixed before the first run, 2026-12-06):
  D 256: a variant replaces the default on this GPU if its median is <= 0.95 x the default's at every shape
         (fastest such variant wins); D 128 (control): <= 0.97 x.
  valid: per-variant round spread <= 3%; SM clock spread across the session <= 3% (nvidia-smi samples).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SETS = {   # name: (hkv, G, D, variants). "default" = the kernel serving uses (0.6.5: D 256 int4 = n1 / n2, pf0, st0;
           # n1.pf1.st1 / n2.pf1.st1 = 0.6.4's). Run on a new GPU: a variant passing the bar there beats the default.
    "d256g8": (2, 8, 256, ["default", "n1.pf1.st1", "n2.pf0.st0", "n1.pf0.st1", "n2.pf1.st0"]),
    "d256g4": (4, 4, 256, ["default", "n2.pf1.st1", "n2.pf0.st1"]),
    "d128g4": (8, 4, 128, ["default", "n4.pf0.st1", "n4.pf1.st0", "n4.pf0.st0"]),
}
BARS = {256: 0.95, 128: 0.97}
TOL = 5e-3
SPREAD = 0.03
_FUNC_SHARED, _FUNC_REGS, _FUNC_LOCAL = 1, 4, 3


def parse_variant(v: str) -> tuple[int, int, int] | None:
    """'n2.pf0.st1' -> (2, 0, 1); 'default' -> None."""
    if v == "default":
        return None
    try:
        n, pf, st = v.split(".")
        assert n[0] == "n" and pf[:2] == "pf" and st[:2] == "st"
        out = int(n[1:]), int(pf[2:]), int(st[2:])
        assert out[0] in (1, 2, 4) and out[1] in (0, 1) and out[2] in (0, 1)
        return out
    except (ValueError, AssertionError, IndexError):
        raise ValueError(f"variant {v!r}: expected default or nN.pfP.stS (N 1/2/4, P/S 0/1)") from None


def instance(cfg, v: str) -> tuple[str, int]:
    """(kernel instance, warps) of variant v for cfg; raises ValueError if its shared memory does not fit."""
    from kushkash import _build as B
    inst = cfg.kernels()["decode"]
    if not inst.startswith("kush_decode_tc["):
        raise ValueError(f"{cfg} uses the CUDA-core kernel")
    p = parse_variant(v)
    if p is None:
        return inst, cfg.warps
    nw, pf, st = p
    smem = cfg.decode_smem(nw, stage=bool(st))
    if smem > B.SMEM_LIMIT:
        raise ValueError(f"{v}: {smem} B static shared memory > {B.SMEM_LIMIT}")
    head = inst[:inst.index("[") + 1]
    D, bits, G, _, IN = [x.strip() for x in inst[len(head):-1].split(",")][:5]
    return f"{head}{D}, {bits}, {G}, {nw}, {IN}, 0, {pf}, {st}]", nw


def build(cfg, inst: str):
    """(ptx path, entry, param types) of a kush_decode_tc instance, cached like decode_probe's builds."""
    from kushkash import _build as B
    out = B.cache_root() / f"variant-{B._key(repr(cfg), inst, files=('quant.mojo', 'gpu.mojo'))}"
    path = out / "decode.ptx"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=out))
        body = f'    print(String(compile_info[{inst}, emission_kind="asm", target=T]()))\n'
        for arch in dict.fromkeys((cfg.arch, "sm_80")):
            (tmp / "gen.mojo").write_text(B._GEN.format(arch=arch, body=body))
            try:
                text = B._run([B.mojo_exe(), "run", "-I", str(B.PKG_DIR), str(tmp / "gen.mojo")], cwd=tmp)
                break
            except B.BuildError:
                if arch == "sm_80":
                    raise
        (tmp / "decode.ptx").write_text(text)
        (tmp / "decode.ptx").replace(path)
    text = path.read_text()
    m = B._ENTRY.search(text)
    src = (B.MOJO_DIR / "gpu.mojo").read_text()
    return str(path), m.group(1), B.param_types("kush_decode_tc", B._PARAM.findall(m.group(2)),
                                                 B.mojo_param_types(src, "kush_decode_tc"))


def setup(S: int, N: int, hkv: int, G: int, D: int, dtype: str):
    """Cache with N random tokens per sequence; the real decode launch captured with every buffer it uses."""
    import torch
    import kushkash as kk
    from kushkash.cache import rotate
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype     # the CLI passes "float16" / "bfloat16"
    c = kk.KushCache(1, hkv, hkv * G, D, batch_size=S, bits=4, device="cuda", dtype=dtype, max_length=N + 1)
    chunk = max(1, 2 ** 28 // (S * hkv * D * 4))
    torch.manual_seed(0)
    for t0 in range(0, N, chunk):
        k = torch.randn(S, hkv, min(chunk, N - t0), D, device="cuda", dtype=dtype)
        c.write(0, k, k)
    q = rotate(torch.randn(S, hkv * G, D, device="cuda", dtype=dtype), c.rot, c.kdtype).contiguous()
    out = torch.zeros_like(q)
    ns = c.ops.splits(S, hkv, N // 32)
    work = torch.zeros(max(1, S * hkv * ns * G * (2 + D)), dtype=torch.float32, device="cuda")
    real, seen = c.ops.k["decode"], {}

    def record(grid, block, *args):
        seen["launch"] = (grid, block, args)
        real(grid, block, *args)
        torch.cuda.synchronize()
        seen["ref"] = (out.clone(), work.clone())
    c.ops.k["decode"] = record
    c.ops.decode(q, out, c.pool[0], c.block_table, c.seq_lens[0], c.tail_idx, c.tail_k[0], c.scale, ns, work)
    c.ops.k["decode"] = real
    torch.cuda.synchronize()
    return {"cache": c, "q": q, "out": out, "work": work, "launch": seen["launch"], "ref": seen["ref"],
            "cfg": c.ops.cfg, "nbytes": c.memory().quantized_bytes}


def compare(got, ref, exact: bool) -> dict:
    """Output check of one variant against the default kernel's (out, work)."""
    import torch
    worst = 0.0
    for x, r in zip(got, ref):
        if not torch.isfinite(x).all():
            return {"ok": False, "why": "non-finite output"}
        if exact and not torch.equal(x, r):
            return {"ok": False, "why": "not bit-exact (same NW: PF / ST must not change the arithmetic)"}
        scale = r.float().abs().max().item() or 1.0
        worst = max(worst, (x.float() - r.float()).abs().max().item() / scale)
    if worst > TOL:
        return {"ok": False, "why": f"max |diff| {worst:.2e} x max |ref| > {TOL}"}
    return {"ok": True, "rel": worst, "exact": worst == 0.0}


def kernel(cfg, v: str):
    import torch
    from decode_probe import probe_kernel
    inst, nw = instance(cfg, v)
    return probe_kernel(torch.cuda.current_device(), build(cfg, inst)), nw, inst


def check_one(a) -> dict:
    """Child process: one variant against the default kernel at one shape."""
    import torch
    hkv, G, D, _ = SETS[a.set_]
    st = setup(a.S, a.N, hkv, G, D, a.dtype)
    grid, block, args = st["launch"]
    try:
        k, nw, inst = kernel(st["cfg"], a.variant)
    except ValueError as e:
        return {"ok": False, "why": str(e), "skip": True}
    st["out"].zero_()
    st["work"].zero_()
    k(grid, nw * 32, *args)
    torch.cuda.synchronize()
    r = compare((st["out"], st["work"]), st["ref"], exact=nw * 32 == block)
    r.update(inst=inst, regs=k.attr(_FUNC_REGS), local=k.attr(_FUNC_LOCAL), smem=k.attr(_FUNC_SHARED))
    return r


def smi(query: str) -> list[str]:
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits", "-i", dev],
                           capture_output=True, text=True, timeout=30)
        return [x.strip() for x in r.stdout.strip().split(",")]
    except (OSError, subprocess.TimeoutExpired):
        return []


def time_set(name: str, shapes, variants, a, clocks: list) -> dict:
    """Times the variants that passed their checks, per shape, interleaved. {shape: {variant: row}}."""
    import torch
    from bench_decode import graphed, timeit
    hkv, G, D, _ = SETS[name]
    res = {}
    for S, N in shapes:
        ok = variants[(S, N)]
        if not ok:
            continue
        st = setup(S, N, hkv, G, D, a.dtype)
        grid, block, args = st["launch"]
        graphs, rows = {}, {}
        for v in ok:
            k, nw, inst = kernel(st["cfg"], v)
            rows[v] = {"inst": inst, "nw": nw, "regs": k.attr(_FUNC_REGS), "local": k.attr(_FUNC_LOCAL),
                       "smem": k.attr(_FUNC_SHARED), "blocks/SM": k.blocks_per_sm(nw * 32, 0)}
            graphs[v] = graphed(lambda k=k, nw=nw: k(grid, nw * 32, *args))
        t_end = time.monotonic() + a.warmup
        while time.monotonic() < t_end:
            for g in graphs.values():
                g()
            torch.cuda.synchronize()
        times = {v: [] for v in graphs}
        for r in range(a.rounds):
            for v in (list(graphs) if r % 2 == 0 else list(reversed(graphs))):
                times[v].append(timeit(graphs[v], a.iters))
            clocks.append(smi("clocks.sm"))
        for v, ts in times.items():
            t = statistics.median(ts)
            rows[v].update(us=t, spread=(max(ts) - min(ts)) / t, rounds=ts, gbs=st["nbytes"] / t / 1e3)
        res[f"{S} x {N}"] = rows
        del st, graphs
        torch.cuda.empty_cache()
    return res


def verdict(D: int, res: dict) -> list[str]:
    """Pre-set bar: fastest variant <= BARS[D] x default at every shape replaces the default; else keep."""
    bar = BARS[D]
    shapes = list(res)
    if not shapes:
        return ["no shape timed"]
    out = []
    noisy = [f"{v} @ {s} ({r['spread']:.1%})" for s, rows in res.items() for v, r in rows.items()
             if r["spread"] > SPREAD]
    if noisy:
        out.append(f"INVALID (round spread > {SPREAD:.0%}): " + ", ".join(noisy))
    common = [v for v in res[shapes[0]] if v != "default" and all(v in res[s] and "default" in res[s] for s in shapes)]
    ratio = {v: max(res[s][v]["us"] / res[s]["default"]["us"] for s in shapes) for v in common}
    passing = sorted((r, v) for v, r in ratio.items() if r <= bar)
    for v in common:
        out.append(f"- {v}: worst shape {ratio[v]:.3f} x default " + ("PASS" if ratio[v] <= bar else "no"))
    out.append(f"**-> {passing[0][1]} replaces the default (bar {bar})**" if passing
               else f"**-> keep the default (no variant <= {bar} x at every shape)**")
    return out


def report(name: str, res: dict, checks: dict) -> list[str]:
    hkv, G, D, _ = SETS[name]
    out = [f"## {name}: D {D}, G {G}, {hkv} KV heads", ""]
    for (S, N, v), r in checks.items():
        if not r.get("ok"):
            out.append(f"- check {v} @ {S} x {N}: {'SKIPPED' if r.get('skip') else 'FAILED'}: {r.get('why')}")
    for s, rows in res.items():
        out += [f"### {s}", "", "| variant | us (median) | x default | spread | GB/s | NW | regs | local B | "
                "smem B | blocks/SM |", "|---|---|---|---|---|---|---|---|---|---|"]
        base = rows.get("default", {}).get("us")
        for v, r in rows.items():
            x = f"{r['us'] / base:.3f}" if base else "-"
            out.append(f"| {v} | {r['us']:.1f} | {x} | {r['spread']:.1%} | {r['gbs']:,.0f} | {r['nw']} | {r['regs']} | "
                       f"{r['local']} | {r['smem']:,} | {r['blocks/SM']} |")
        out.append("")
    return out + verdict(D, res) + [""]


def parse_shape(s: str) -> tuple[int, int]:
    S, N = (int(x) for x in s.split(","))
    return S, N


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--shape", type=parse_shape, action="append", metavar="S,N")
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--timeout", type=int, default=900, help="seconds per check process")
    ap.add_argument("--out", help="also write the markdown report here")
    ap.add_argument("--check", nargs=4, metavar=("SET", "VARIANT", "S", "N"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.check:
        a.set_, a.variant, a.S, a.N = a.check[0], a.check[1], int(a.check[2]), int(a.check[3])
        print("RESULT " + json.dumps(check_one(a)), flush=True)
        return
    shapes = a.shape or [(128, 4096), (16, 16384)]
    sets = a.sets.split(",")
    for s in sets:
        if s not in SETS:
            ap.error(f"unknown set {s}; known: {', '.join(SETS)}")
        for v in SETS[s][3]:
            parse_variant(v)
    gpu = smi("name,power.limit,power.default_limit,clocks.max.sm")
    lines = [f"# decode_variants: {gpu[0] if gpu else 'GPU Unknown'}", "",
             f"power limit {gpu[1] if len(gpu) > 1 else '?'} W (default {gpu[2] if len(gpu) > 2 else '?'}), "
             f"max SM clock {gpu[3] if len(gpu) > 3 else '?'} MHz; shapes {shapes}; {a.rounds} rounds x {a.iters}", ""]
    clocks = []
    for name in sets:
        checks, passed = {}, {}
        for S, N in shapes:
            passed[(S, N)] = []
            for v in SETS[name][3]:
                cmd = [sys.executable, "-u", __file__, "--check", name, v, str(S), str(N), "--dtype", a.dtype]
                try:
                    p = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
                    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
                    r = json.loads(line[7:]) if line else {"ok": False, "why": (p.stderr.strip().splitlines()
                                                                                or ["no output"])[-1][:300]}
                except subprocess.TimeoutExpired:
                    r = {"ok": False, "why": f"timed out after {a.timeout} s"}
                checks[(S, N, v)] = r
                print(f"{name} {S} x {N} {v}: " + ("ok" + (" (bit-exact)" if r.get("exact") else
                                                          f" (rel {r.get('rel', 0):.1e})") if r.get("ok")
                                                   else f"NOT OK: {r.get('why')}"), flush=True)
                if r.get("ok"):
                    passed[(S, N)].append(v)
            if "default" not in passed[(S, N)]:
                passed[(S, N)] = []                     # nothing to compare with
        res = time_set(name, shapes, passed, a, clocks)
        lines += report(name, res, checks)
        print("\n".join(report(name, res, checks)), flush=True)
    mhz = [float(c[0]) for c in clocks if c and c[0].replace(".", "").isdigit()]
    if mhz:
        spread = (max(mhz) - min(mhz)) / max(mhz)
        lines.append(f"SM clock over the timed rounds: {min(mhz):.0f}-{max(mhz):.0f} MHz, spread {spread:.1%} "
                     f"({'ok' if spread <= SPREAD else 'INVALID: > 3%'})")
    print(lines[-1] if mhz else "SM clock: Unknown (nvidia-smi)")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
