"""Prototype int8 tensor-core decode (Blackwell, sm_100a) for kushkash int4 pages: one B200 session answers
correctness, speed and where the time goes, for the prototype and for the first fixes.

bench/tc5_decode.mojo runs QK and PV on tcgen05 kind::i8 (Q and the softmax weights rounded to 8 bits, codes exact:
bench/tc_numerics.py mode i8). Prototype limits: D 128, int4, 4 q heads per kv head, context % 128 == 0, split-K 1.

Variants (MODE bits of the kernel, @rN = register cap), run 3: cumulative from run 2's best (fastk+mnV = 3):
  3          fastk+mnV       run 2: 1,431.6 us (6.29x 0.6.3); Q8 rows 55% of cycles, staging 18%, softmax 17%
  +32        q8w             Q8 rows built per warp (warp = page, lane = 4 dims) in registers: no CTA barrier / smem
  +64        ld16            16-byte global loads of the codes
  +128       mrg             x4 TMEM loads, group max first in the merge (20 exp per thread, not 32)
  +256       ilp             softmax: the 4 heads' warp reductions interleaved
  +512       share           V staged into K's buffer after QK: 37 -> 21 KB shared, so registers set occupancy
  @r96 / @r80 / @r64         register caps: 5 / 6 / 8 CTAs per SM (the uncapped final variant needs 102 registers
                             = 4 CTAs per SM, which would hide its gains: every step runs at run 2's occupancy, 5)
  -Q8 / -MMA                 timing probes on 483 @r96 (output wrong): cost of the Q8 stage / MMA round trips
Model (run 2 fits it): time ~ cycles per group / CTAs per SM. To beat 0.6.3 at full waves: <= ~1.9k SM cycles per
group, i.e. <= ~9.4k cycles per group at 5 CTAs / SM or <= ~15k at 8.
Each correct-output variant is first checked in its own process (a bad descriptor can fault the GPU context or
hang); a variant that fails or hangs is dropped from timing.

Bars (set 2026-12-03 before this run):
  correctness, per variant: vs fp64 emulator rel L2 <= 3e-3 and vs kushkash decode <= 2e-2 (3 or 7 may fail: one
    MN-major reading is wrong by design)
  decision (fastest correct variant at 1024 x 4096, against 0.6.3 in the same run):
    <= 1.5x  continue: warp specialization / TMA are expected to close <= 1.5x
    <= 2.5x  continue only if the tally shows one dominant stage left
    >  2.5x  STOP the int8 route (no remaining fix is expected to recover 2.5x)

  python bench/tc5_decode.py                    # everything, ~8-10 min incl. builds; writes tc5_report.json
  python bench/tc5_decode.py --check-emu-cpu    # no GPU: emulator vs kushkash's CPU decode (harness self-check)
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import kushkash as kk                                                            # noqa: E402
from kushkash._ops import PAGE, _byte_strides, as_records                       # noqa: E402

D, G, BITS = 128, 4, 4
GEN = """from tc5_decode import tc5_decode
from max.gpu.host.compile import get_gpu_target
from std.compile import compile_info

def main():
    comptime T = get_gpu_target["sm_100a"]()
    print(String(compile_info[tc5_decode[DType.{dt}, {tally}, {mode}], emission_kind="asm", target=T]()))
"""


def record_parts(rec: torch.Tensor, D: int, bits: int):
    """Records [..., RB] -> K codes, ks, kb, V codes, vs, vb in fp32 ([..., 32, D], [..., 1, D] x2, [..., 32, D],
    [..., 32, 1] x2): the fields of _ops.dequant_records, not combined."""
    dc = D if bits == 8 else D // 2
    o = 2 * PAGE * dc
    kq = rec[..., :PAGE * dc].view(torch.int8).unflatten(-1, (PAGE, dc))
    vq = rec[..., PAGE * dc:o].view(torch.int8).unflatten(-1, (PAGE, dc))
    meta = rec[..., o:].contiguous().view(torch.float16).float()

    def codes(c):
        if bits == 4:
            c = torch.cat([(c << 4) >> 4, c >> 4], -1)
        return c.float()
    return (codes(kq), meta[..., None, :D], meta[..., None, D:2 * D],
            codes(vq), meta[..., 2 * D:2 * D + PAGE, None], meta[..., 2 * D + PAGE:, None])


def make_cache(S, N, H, device, dtype, seed=0):
    torch.manual_seed(seed)
    c = kk.KushCache(1, H, H * G, D, batch_size=S, bits=BITS, device=device, dtype=dtype, max_length=N, rotate=False)
    for t0 in range(0, N, 1024):
        n = min(1024, N - t0)
        c.write(0, torch.randn(S, H, n, D, device=device, dtype=dtype), torch.randn(S, H, n, D, device=device,
                                                                                    dtype=dtype))
    q = torch.randn(S, H * G, D, device=device, dtype=dtype)
    return c, q


def kush_decode(c, q):
    out = torch.empty_like(q)
    c.ops.decode(q, out, c.pool[0], c.block_table, c.seq_lens[0], c.tail_idx, c.tail_k[0], c.scale, 1, c._work)
    return out


def emulate(c, q, chunk: int = 8) -> torch.Tensor:
    """The kernel's algorithm in fp64: per (page, head) Q8 row scale amax / 127, P8 row scale amax / 255, page-local
    softmax max, pages merged by log-sum-exp. Returns [S, Hq, D] fp32 (sequences in chunks: bounded memory)."""
    return torch.cat([_emulate(c, q[s0:s0 + chunk], s0) for s0 in range(0, q.shape[0], chunk)])


def _emulate(c, q, s0: int) -> torch.Tensor:
    S, Hq, _ = q.shape
    H = Hq // G
    N = int(c.seq_lens[0][0])
    n = N // PAGE
    rec = as_records(c.pool[0])[c.block_table[s0:s0 + S, :n].long()]                   # [S, n, H, RB]
    kc, ks, kb, vc, vs, vb = (x.double() for x in record_parts(rec, D, BITS))   # [S, n, H, 32, D] ...
    qf = q.double().view(S, 1, H, G, D)                                          # [S, 1, H, G, D]
    x = qf * ks                                                                  # [S, n, H, G, D]
    qs = x.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    q8 = torch.round(x / qs).clamp(-127, 127)
    qb = (qf * kb).sum(-1, keepdim=True)                                         # [S, n, H, G, 1]
    s = ((q8 @ kc.transpose(-1, -2)) * qs + qb) * c.scale                        # [S, n, H, G, 32]
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    lsum = p.sum(-1, keepdim=True)
    pv = p * vs.transpose(-1, -2)                                                # vs [S, n, H, 32, 1] -> [.., 1, 32]
    ps = pv.amax(-1, keepdim=True).clamp_min(1e-30) / 255
    p8 = torch.round(pv / ps).clamp(0, 255)
    o = (p8 @ vc) * ps + p @ vb                                                  # [S, n, H, G, D]
    M = m.amax(1, keepdim=True)
    w = torch.exp(m - M)
    out = (o * w).sum(1) / (lsum * w).sum(1)                                     # [S, H, G, D]
    return out.reshape(S, Hq, D).float()


def rel(a, b) -> float:
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm())


def build(dtype: torch.dtype, tally: bool = False, mode: int = 0) -> str:
    dt = str(dtype).split(".")[1]
    src = open(os.path.join(HERE, "tc5_decode.mojo")).read()
    out = os.path.join(tempfile.gettempdir(), f"tc5_decode_{dt}_{int(tally)}_{mode}_"
                       f"{hashlib.sha256(src.encode()).hexdigest()[:12]}.ptx")
    if not os.path.exists(out):
        from kushkash._build import mojo_exe
        with tempfile.TemporaryDirectory() as tmp:
            gen = os.path.join(tmp, "gen.mojo")
            open(gen, "w").write(GEN.format(dt=dt, tally=tally, mode=mode))
            r = subprocess.run([mojo_exe(), "run", "-I", HERE, gen], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"Mojo build failed (mode {mode}, tally {tally}):\n" + r.stderr[-3000:])
            open(out + ".tmp", "w").write(r.stdout)
            os.replace(out + ".tmp", out)
    return out


def kernel(ptx: str, cap=None):
    """Load a built kernel; cap: `.maxnreg` on the entry (ptxas / driver JIT allocates at most that many registers:
    sets how many CTAs fit on an SM)."""
    from kushkash._build import mojo_param_types, param_types
    from kushkash._cuda import Kernel
    text = open(ptx).read()
    m = re.search(r"\.visible\s+\.entry\s+(\S+)\(([^)]*)\)", text, re.S)
    if cap:
        text = text[:m.end()] + f"\n.maxnreg {cap}" + text[m.end():]
        ptx = ptx[:-4] + f"_r{cap}.ptx"
        open(ptx, "w").write(text)
    src = open(os.path.join(HERE, "tc5_decode.mojo")).read()
    types = param_types("tc5_decode", re.findall(r"\.param\s+\.(\w+)", m.group(2)),
                        mojo_param_types(src, "tc5_decode"))
    return Kernel(torch.cuda.current_device(), ptx, m.group(1), types)


def tc5(k, c, q, tally=None):
    out = torch.empty_like(q)
    S, Hq, _ = q.shape
    bs, hs = _byte_strides(c.pool[0])
    k((S, Hq // G, 1), 128, q.data_ptr(), out.data_ptr(), c.pool[0].data_ptr(), bs, hs, c.block_table.data_ptr(),
      c.seq_lens[0].data_ptr(), c.block_table.stride(0), Hq // G, float(c.scale),
      tally.data_ptr() if tally is not None else 0)
    return out


def timed(fn, iters):
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) * 1e3 / iters                                     # us


NAMES = {0: "base", 1: "fastk", 3: "fastk+mnV", 7: "fastk+mnV swap"}
STEPS = [(32, "+q8w"), (64, "+ld16"), (128, "+mrg"), (256, "+ilp"), (512, "+share")]
# (mode, register cap). Registers set CTAs per SM (128 threads, 64 K registers; 37 KB shared without share):
# 92-96 regs -> 5, 80 -> 6, 64 -> 8 (share only: 20.8 KB shared). Cumulative steps run at 96 = run 2's occupancy.
CORRECT = [(3, None), (35, 96), (99, 96), (227, 96), (483, 96), (483, 80), (995, 80), (995, 64)]
PROBES = [(491, 96), (499, 96)]                       # 483 without the Q8 stage / without the MMA round trips
TALLY = [(3, None), (483, 96), (995, 64)]


def name(v) -> str:
    m, cap = v
    n = NAMES[m & 7] + "".join(t for b, t in STEPS if m & b)
    return n + (" -Q8" if m & 8 else "") + (" -MMA" if m & 16 else "") + (f" @r{cap}" if cap else "")


def smi() -> dict:
    q = "name,clocks.sm,clocks.max.sm,power.draw,power.limit,power.default_limit,temperature.gpu"
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=20)
        v = [x.strip() for x in r.stdout.strip().splitlines()[torch.cuda.current_device()].split(",")]
        return dict(zip(q.split(","), v))
    except Exception as e:                                                       # noqa: BLE001
        return {"error": str(e)}


def check_one(mode: int, cap, S: int, N: int, H: int) -> dict:
    """Correctness of one variant (run in a child process)."""
    dtype = torch.bfloat16
    k = kernel(build(dtype, False, mode), cap)
    c, q = make_cache(S, N, H, "cuda", dtype)
    got = tc5(k, c, q)
    torch.cuda.synchronize()
    emu, ref = emulate(c, q), kush_decode(c, q).float()
    e1, e2 = rel(got, emu), rel(got, ref)
    return {"mode": mode, "cap": cap, "vs_emu": e1, "vs_kush4": e2, "emu_vs_kush4": rel(emu, ref),
            "finite": bool(torch.isfinite(got).all()), "pass": bool(e1 <= 3e-3 and e2 <= 2e-2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="128,4096", help="sequences,tokens (tokens a multiple of 128)")
    ap.add_argument("--shape2", default="1024,4096", help="second timing shape (full waves); empty to skip")
    ap.add_argument("--heads", type=int, default=8, help="kv heads")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default="tc5_report.json")
    ap.add_argument("--check-emu-cpu", action="store_true")
    ap.add_argument("--one", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--cap", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    S, N = (int(x) for x in a.shape.split(","))
    if N % 128:
        ap.error("tokens must be a multiple of 128")
    if a.check_emu_cpu:
        c, q = make_cache(S, N, a.heads, "cpu", torch.float32)
        e, r = emulate(c, q), kush_decode(c, q)
        print(f"emulator vs kushkash CPU decode: relative L2 {rel(e, r):.2e} (8-bit Q / P rounding only)")
        return
    if a.one is not None:
        print(json.dumps(check_one(a.one, a.cap, S, N, a.heads)))
        return
    cap = torch.cuda.get_device_capability()
    print(f"# tc5_decode: {torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]}), {S} x {N}, {a.heads} kv heads, G {G}")
    if cap != (10, 0):
        sys.exit("needs a B200 / GB200 (sm_100)")
    rep = {"gpu": torch.cuda.get_device_name(), "shape": [S, N], "heads": a.heads, "smi_start": smi()}
    print(f"# nvidia-smi: {rep['smi_start']}")
    dtype = torch.bfloat16

    # 1. build every variant in parallel (Mojo -> PTX), ~1-3 min
    jobs = sorted({(False, m) for m, _ in CORRECT + PROBES} | {(True, m) for m, _ in TALLY})
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        futs = {j: ex.submit(build, dtype, j[0], j[1]) for j in jobs}
    ptx = {}
    for j, f in futs.items():
        try:
            ptx[j] = f.result()
        except Exception as e:                                                   # noqa: BLE001
            print(f"build failed: mode {j[1]} tally {j[0]}: {str(e)[-400:]}")
    print(f"# built {len(ptx)} / {len(jobs)} kernels")

    # 2. correctness, each variant in its own process
    rep["correct"] = {}
    ok = []
    for v in CORRECT:
        m, cap = v
        if (False, m) not in ptx:
            continue
        cmd = [sys.executable, __file__, "--one", str(m), "--shape", a.shape, "--heads", str(a.heads)]
        if cap:
            cmd += ["--cap", str(cap)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
            res = json.loads(line) if line else {"mode": m, "pass": False, "error": (r.stderr or r.stdout)[-800:]}
        except subprocess.TimeoutExpired:
            res = {"mode": m, "pass": False, "error": "timeout (300 s): hang"}
        rep["correct"][name(v)] = res
        if res.get("pass"):
            ok.append(v)
        if "error" in res:
            print(f"{name(v):34s} ERROR {res['error'][-300:]}")
        else:
            print(f"{name(v):34s} vs emu {res['vs_emu']:.2e}  vs kush4 {res['vs_kush4']:.2e}  "
                  f"{'PASS' if res['pass'] else 'FAIL'}")
    timing = ok + [p for p in PROBES if (p[0] & ~24, p[1]) in ok]

    # 3. timing, interleaved rounds, at both shapes
    rep["timing"] = {}
    shapes = [(S, N)] + ([tuple(int(x) for x in a.shape2.split(","))] if a.shape2 else [])
    med = {}
    for (s2, n2) in shapes:
        c, q = make_cache(s2, n2, a.heads, "cuda", dtype)
        if (s2, n2) == (S, N):
            vs = timing
        else:                                                                    # reference + the 3 fastest correct
            fast = sorted([v for v in ok if v in med], key=lambda v: med[v])[:3]
            vs = list(dict.fromkeys([CORRECT[0]] + fast))
        ks = {v: kernel(ptx[(False, v[0])], v[1]) for v in vs}
        fns = {"kush4 0.6.3": lambda: kush_decode(c, q)}
        for v, k in ks.items():
            fns[name(v)] = (lambda k=k: tc5(k, c, q))
        for f in fns.values():
            timed(f, 3)
        res = {n: [] for n in fns}
        for _ in range(a.rounds):
            for n, f in fns.items():
                res[n].append(timed(f, a.iters))
        key = f"{s2}x{n2}"
        rep["timing"][key] = res
        base = sorted(res["kush4 0.6.3"])[a.rounds // 2]
        print(f"\n# timing {key} (median of {a.rounds} rounds x {a.iters}; spread = (max - min) / median)")
        for n, vals in res.items():
            md = sorted(vals)[len(vals) // 2]
            print(f"  {n:34s} {md:9.1f} us  x{md / base:5.2f} of kush4  spread {100 * (max(vals) - min(vals)) / md:4.1f}%")
        if (s2, n2) == (S, N):
            med = {v: sorted(res[name(v)])[a.rounds // 2] for v in ks}
        else:
            best = min(vs, key=lambda v: sorted(res[name(v)])[a.rounds // 2])
            ratio = sorted(res[name(best)])[a.rounds // 2] / base
            verdict = ("continue (warp specialization / TMA next)" if ratio <= 1.5 else
                       "continue only if one stage dominates the tally" if ratio <= 2.5 else "STOP the int8 route")
            rep["decision"] = {"best": name(best), "x_kush4": ratio, "verdict": verdict}
            print(f"\n# decision bar (set before the run; best variant at {key}): x{ratio:.2f} of kush4 -> {verdict}")
        del c, q, ks
        torch.cuda.empty_cache()
    rep["smi_end"] = smi()
    print(f"# nvidia-smi: {rep['smi_end']}")

    # 4. per-warp, per-stage cycles (lane 0 of each warp, clock64), mean over CTAs, per 128-token group
    rep["tally"] = {}
    c, q = make_cache(S, N, a.heads, "cuda", dtype)
    stages = ["stage operands", "Q8 rows", "QK", "softmax, P8", "PV", "merge, sync"]
    for v in [v for v in TALLY if v in ok and (True, v[0]) in ptx]:
        tal = torch.zeros(S * a.heads * 4 * 6, dtype=torch.int64, device="cuda")
        tc5(kernel(ptx[(True, v[0])], v[1]), c, q, tal)
        torch.cuda.synchronize()
        per = tal.view(-1, 4, 6).double().mean(0) / (N // 128)                 # [warp, stage]
        rep["tally"][name(v)] = per.tolist()
        tot = per.sum(1)
        print(f"\n# cycles per 128-token group, {name(v)} (lane 0 of each warp; total w0..w3: "
              f"{', '.join(f'{x:.0f}' for x in tot.tolist())})")
        print("  " + " " * 18 + "".join(f"{'warp ' + str(i):>10s}" for i in range(4)) + "   share(w0)")
        for i, nm in enumerate(stages):
            print(f"  {nm:18s}" + "".join(f"{x:10.0f}" for x in per[:, i].tolist())
                  + f"   {100 * per[0, i] / tot[0]:5.1f}%")
    json.dump(rep, open(a.out, "w"), indent=1, default=str)
    print(f"\n# report: {a.out} (send this file)")


if __name__ == "__main__":
    main()
