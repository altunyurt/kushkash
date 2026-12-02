"""Why does the decode kernel stop short of DRAM bandwidth? Splits kush_decode_tc into its memory side and its
math side and times each at the same occupancy as the real kernel (tensor-core int4 / int8 path only).

    python bench/decode_probe.py                                   # 128 x 4096 and 16 x 16384, Qwen3-8B shape
    python bench/decode_probe.py --shape 128,4096 --group 7        # Qwen2.5-7B grouping

Variants (the same kernel source, MODE in kush_decode_tc; MODE 0 builds the PTX that serving uses):
    full     MODE 0: the real kernel
    loads    MODE 1: every global load of every page (codes, scales, block table), no math
    math     MODE 2: all the math, every page of a warp read from its first page (L1-resident)
    scales@L1  MODE 3: the real kernel with each page's scales read from the warp's first page (codes real)
    codes@L1   MODE 4: the real kernel with each page's codes read from the warp's first page (scales real)
    full+pf    MODE 5: the real kernel plus an L1 prefetch of the next page's scales, issued with its codes
    q-pad      MODE 6: the real kernel with step 1 reading q from bank-conflict-free shared copies
    q-reg      MODE 7: q-pad with the fp16 q fragments in registers (q-pad / q-reg: only with --variants all)
    k-scales@L1  MODE 8: k scale / bias (step 1) from the warp's first page, v scale / bias real
    v-scales@L1  MODE 9: v scale / bias (step 4) from the warp's first page, k scale / bias real
    touch1     MODE 10: full+pf with real cached loads (one word per scale line) instead of the prefetch hint
    touch2     MODE 11: touch1 two pages ahead
    cg+touch   MODE 13: code loads past L1 (ld.global.cg) + touch1
    cg+pf      MODE 14: code loads past L1 + full+pf
    old        MODE 15: the kernel before the scale staging (main up to 0.6.2)
    no-sub     MODE 16: full without the int4 code offset subtract (timing only, wrong output)
    no-dq      MODE 17: full without any int4 -> fp16 conversion (timing only, wrong output)
    no-mma     MODE 18: full with each mma.sync replaced by an integer op + fp32 add (timing only, wrong output)
    no-softmax MODE 19: full with the scores cast straight into P, no softmax (timing only, wrong output)
    tally      MODE 21: full + SM cycles per page-loop stage (clock64), per warp; split-K 1 shapes only
    tally-math MODE 20: math (pages pinned to L1) + the same cycle tallies: where the math floor goes
    tally-math-qk2 / tally-qk2  MODE 22 / 23: tally-math / tally with two partial QK accumulators per token tile
               (dependent MMA chains 8 -> 4); compare their "3 QK mma" rows with tally-math / tally

Since the scale staging became the default, `full` is the staged kernel; scales@L1 ... cg+pf vary the old kernel and
are compared with `old`. Default run: full, old, loads, math (+ copy, loads@natural); --variants all runs everything.
    copy     torch copy of a buffer as large as the cache: what this GPU's DRAM gives a plain stream

`loads` and `math` run at the real kernel's blocks per SM (pinned with unused dynamic shared memory); `loads` also
runs at its natural occupancy (fewer registers -> more warps). The verdict applies bars fixed in this file
(VERDICT_BARS) before any run.

--regcap 168,128 adds full@rN and math@rN: the same kernels with the PTX capped at N registers (.maxnreg), timed at
their own (higher) occupancy. full@r168 well under full -> the math waits on latency and more warps per SM hide it;
about equal -> the SM is issuing as fast as it can and only fewer instructions help.

Nsight Compute, one variant at a time (only the timed graph replays are profiled):

    ncu --profile-from-start off --kernel-name regex:kush_decode --launch-count 1 --set full \\
        --import-source yes python bench/decode_probe.py --shape 128,4096 --profile math > ncu_math.txt
"""
import argparse
import ctypes
import os
import re
import statistics
import sys
import time
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# bars, fixed before the first run (2026-11-30). Times are kernel times at the real kernel's occupancy.
VERDICT_BARS = {"explains": 0.85,      # a side "explains" the kernel if it alone takes >= 85% of the full time
                "serial": 0.15,        # loads + math within 15% of full -> the two sides do not overlap
                "pattern": 0.75,       # loads below 75% of the copy bandwidth -> the access pattern costs
                "warps": 1.15,         # loads 15%+ faster with more warps -> loads are latency-bound
                "gap": 0.75,           # (after run 1) a variant that removes >= 75% of full - math names the
                                       # loads whose latency the math waits for
                "prefetch": 0.90,      # (after run 2) with prefetch <= 90% of without -> worth the default
                "q-pad": 0.95,         # (after ncu on math) q-pad <= 95% of full -> worth the default
                "q-reg": 0.97,         # q-reg <= 97% of q-pad -> registers worth it too (run 5: -0.6% / +8.9%, no)
                "step": 0.75,          # (after run 5) k- or v-scales@L1 removing >= 75% of full - scales@L1 names
                                       # the step that waits (1: k scale / bias, 4: v scale / bias)
                "touch": 0.95,         # touch1 <= 95% of full -> real loads work where the prefetch hint did not
                "distance": 0.98,      # touch2 <= 98% of touch1 -> loading two pages ahead matters
                "cg": 0.95,            # cg+touch / cg+pf <= 95% of full -> the code stream evicts the scales
                "staged": 0.90,        # (production, 2026-11-30) A100: full <= 90% of old at 128 x 4096 and 16 x 16384
                "no-regress": 1.03,    # any GPU: full <= 103% of old
                "regcap": 0.90,        # (2026-12-01, B200 static SASS) full@rN <= 90% of full -> occupancy is the lever
                "dequant": 0.80,
                "stage-cost": 0.85,
                "qk2": 0.75}           # (2026-12-02, A100 tally: QK 28% of the math floor) QK row with two
                                       # accumulators <= 75% of one -> MMA-result latency is the limit    # (2026-12-01, after q-pad on the B200) no-mma / no-softmax <= 85% of full ->
                                       # that stage is the B200's math limit       # (2026-12-01, after regcap: B200 not latency-bound) no-dq <= 80% of full ->
                                       # the int4 -> fp16 conversion is worth rewriting        # (2026-12-01, B200 static SASS) full@rN <= 90% of full -> occupancy is the lever

MODES = {"full": 0, "loads": 1, "math": 2, "scales@L1": 3, "codes@L1": 4, "full+pf": 5, "q-pad": 6, "q-reg": 7,
         "k-scales@L1": 8, "v-scales@L1": 9, "touch1": 10, "touch2": 11, "cg+touch": 13, "cg+pf": 14,
         "old": 15, "no-sub": 16, "no-dq": 17, "no-mma": 18,
         "no-softmax": 19, "tally-math": 20, "tally": 21,
         "tally-math-qk2": 22, "tally-qk2": 23}
TALLY = ("tally", "tally-math", "tally-math-qk2", "tally-qk2")
QK2_PAIRS = (("tally-math", "tally-math-qk2"), ("tally", "tally-qk2"))
STAGES = ("next codes issued", "scale block wait", "1 A frags + K bias", "2 stage V", "3 QK mma", "4 softmax",
          "5 PV mma")
SAME_OUTPUT = ("full+pf", "q-pad", "q-reg", "touch1", "touch2", "cg+touch", "cg+pf", "old")   # = full's values
DEFAULT = ("full", "old", "loads", "math")

# CUDA driver enums
_FUNC_SHARED, _FUNC_REGS, _FUNC_MAX_DYN = 1, 4, 8
_DEV_SMEM_OPTIN = 97


def verdict(full: float, loads: float, math: float, loads_bw: float, copy_bw: float,
            loads_natural: float | None = None) -> list[str]:
    """Reading of one shape's times (microseconds) and bandwidths (GB/s) against VERDICT_BARS."""
    b, out = VERDICT_BARS, []
    if loads >= b["explains"] * full:
        out.append(f"memory side: loads alone take {loads / full:.0%} of the kernel")
        if loads_bw < b["pattern"] * copy_bw:
            out.append(f"  loads reach {loads_bw / copy_bw:.0%} of a plain copy: the access pattern / memory pipe "
                       "caps it, not the math")
        else:
            out.append(f"  loads reach {loads_bw / copy_bw:.0%} of a plain copy: DRAM itself is near its limit")
        if loads_natural is not None:
            if loads >= b["warps"] * loads_natural:
                out.append(f"  more warps speed loads up {loads / loads_natural:.2f}x: latency-bound loads "
                           "(more requests in flight would help)")
            else:
                out.append(f"  more warps: {loads / loads_natural:.2f}x: not latency-bound by warp count")
    if math >= b["explains"] * full:
        out.append(f"math side: math alone takes {math / full:.0%} of the kernel (dependency chains / issue)")
    if not out:
        if abs(loads + math - full) <= b["serial"] * full:
            out.append(f"no overlap: loads + math = {(loads + math) / full:.0%} of the kernel; the prefetch does "
                       "not hide the loads")
        else:
            out.append(f"mixed: loads {loads / full:.0%}, math {math / full:.0%}, sum {(loads + math) / full:.0%} "
                       "of the kernel: profile the full kernel (ncu source counters)")
    return out


def gap_shares(full: float, math: float, scales_l1: float, codes_l1: float) -> list[str]:
    """How much of the time the math waits for memory (full - math) each L1 variant removes."""
    gap = full - math
    if gap <= 0:
        return [f"full ({full:.1f} us) is not above math ({math:.1f} us): no memory wait to split"]
    out = []
    for name, t in (("scale loads", scales_l1), ("code loads", codes_l1)):
        share = (full - t) / gap
        tag = " -> the math waits for these" if share >= VERDICT_BARS["gap"] else ""
        out.append(f"{name} from L1 remove {share:.0%} of the {gap:.1f} us the math waits for memory{tag}")
    return out


def prefetch_verdict(no_pf: float, pf: float) -> str:
    ok = pf <= VERDICT_BARS["prefetch"] * no_pf
    return (f"L1 prefetch of the next page's scales: {pf:.1f} us with, {no_pf:.1f} without ({pf / no_pf - 1:+.1%}): "
            + ("PASS" if ok else f"below the bar (<= {VERDICT_BARS['prefetch']:.0%} of without)"))


def scale_verdict(full: float, s_l1: float, k_l1: float, v_l1: float, t1: float, t2: float) -> list[str]:
    b, out, gap = VERDICT_BARS, [], full - s_l1
    if gap > 0:
        for name, t in (("k scale / bias (step 1)", k_l1), ("v scale / bias (step 4)", v_l1)):
            share = (full - t) / gap
            out.append(f"{name} from L1 removes {share:.0%} of the {gap:.1f} us all scales from L1 remove"
                       + (" -> this step waits" if share >= b["step"] else ""))
    out.append(f"real loads of the next page's scale lines: {t1:.1f} vs {full:.1f} us ({t1 / full - 1:+.1%}): "
               + ("PASS" if t1 <= b["touch"] * full else f"below the bar (<= {b['touch']:.0%} of full)"))
    out.append(f"two pages ahead: {t2:.1f} vs {t1:.1f} us ({t2 / t1 - 1:+.1%}): "
               + ("PASS" if t2 <= b["distance"] * t1 else f"below the bar (<= {b['distance']:.0%} of touch1)"))
    return out


def staged_verdict(full: float, old: float) -> str:
    b, r = VERDICT_BARS, full / old
    tag = ("A100 bar PASS" if r <= b["staged"] else f"A100 bar (<= {b['staged']:.0%}) not met") + ", " + (
        "no regression" if r <= b["no-regress"] else f"REGRESSION (> {b['no-regress']:.0%})")
    return f"scale staging (full) vs the kernel before it (old): {full:.1f} vs {old:.1f} us ({r - 1:+.1%}): {tag}"


def fix_verdict(full: float, cg_touch: float, cg_pf: float) -> list[str]:
    b = VERDICT_BARS
    line = lambda name, t, bar: (f"{name}: {t:.1f} vs {full:.1f} us ({t / full - 1:+.1%}): "
                                 + ("PASS" if t <= bar * full else f"below the bar (<= {bar:.0%} of full)"))
    return [line("codes past L1 + real early scale loads", cg_touch, b["cg"]),
            line("codes past L1 + prefetch hint", cg_pf, b["cg"])]


def q_verdict(full: float, pad: float, reg: float) -> list[str]:
    b = VERDICT_BARS
    return [f"conflict-free q reads: {pad:.1f} vs {full:.1f} us ({pad / full - 1:+.1%}): "
            + ("PASS" if pad <= b["q-pad"] * full else f"below the bar (<= {b['q-pad']:.0%} of full)"),
            f"q fragments in registers on top: {reg:.1f} vs {pad:.1f} us ({reg / pad - 1:+.1%}): "
            + ("PASS" if reg <= b["q-reg"] * pad else f"below the bar (<= {b['q-reg']:.0%} of q-pad)")]


def smallest(ok, lo: int, hi: int, step: int = 256) -> int | None:
    """Smallest multiple of `step` in [lo, hi] with ok(x), for ok monotone (False ... False True ... True);
    None if ok(hi) is False."""
    lo, hi = lo // step, hi // step
    if not ok(hi * step):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid * step):
            hi = mid
        else:
            lo = mid + 1
    return lo * step


def split_variant(name: str) -> tuple[str, int | None]:
    """'full@r168' -> ('full', 168); 'full' -> ('full', None)."""
    base, _, cap = name.partition("@r")
    return base, (int(cap) if cap else None)


def cap_registers(text: str, n: int) -> str:
    """PTX with `.maxnreg n` on the entry: ptxas (the driver's JIT) allocates at most n registers, spilling the rest."""
    m = re.search(r"\.visible\s+\.entry\s+(\S+)\(([^)]*)\)", text, re.S)   # = _build._ENTRY (no torch import)
    if m is None:
        raise SystemExit("decode_probe: no .entry in the PTX")
    return text[:m.end()] + f"\n.maxnreg {n}" + text[m.end():]


def regcap_verdict(full: float, capped: float, cap: int, blocks: int, full_blocks: int) -> str:
    bar = VERDICT_BARS["regcap"]
    tag = ("PASS: occupancy is the lever (latency-bound math)" if capped <= bar * full
           else "no: issue-bound or spills cost what occupancy gains")
    return (f"full@r{cap}: {capped:.1f} vs {full:.1f} us ({capped / full - 1:+.1%}) at {blocks} vs {full_blocks} "
            f"blocks/SM: {tag}")


def dequant_verdict(full: float, no_sub: float | None, no_dq: float) -> list[str]:
    bar = VERDICT_BARS["dequant"]
    out = [f"int4 -> fp16 conversion: no-dq {no_dq:.1f} vs full {full:.1f} us ({no_dq / full - 1:+.1%}): "
           + ("PASS: worth rewriting" if no_dq <= bar * full else f"below the bar (<= {bar:.0%} of full)")]
    if no_sub is not None:
        out.append(f"of which the offset subtract: no-sub {no_sub:.1f} us ({no_sub / full - 1:+.1%})")
    return out


def stage_verdict(full: float, name: str, t: float) -> str:
    bar = VERDICT_BARS["stage-cost"]
    return (f"{name}: {t:.1f} vs full {full:.1f} us ({t / full - 1:+.1%}): "
            + ("PASS: this stage is the limit" if t <= bar * full else f"below the bar (<= {bar:.0%} of full)"))


def n_warps(grid: tuple[int, int, int], block: int) -> int:
    """Warps in a launch: block is the thread count (an int, as Probe.__call__ and blocks_per_sm take it)."""
    return grid[0] * grid[1] * grid[2] * (block // 32)


def tally_summary(t) -> dict:
    """t: (warps, 8) uint64 rows [7 stage cycle sums..., pages]. Shares of all loop cycles, cycles per page."""
    t = [list(map(int, r)) for r in t]
    pages = sum(r[7] for r in t)
    tot = [sum(r[k] for r in t) for k in range(7)]
    loop = sum(tot)
    busiest = max(sum(r[:7]) for r in t)
    return {"pages": pages, "share": [x / loop if loop else 0.0 for x in tot],
            "per_page": [x / pages if pages else 0.0 for x in tot], "loop_per_page": loop / pages if pages else 0.0,
            "busiest_warp": busiest}


def qk2_verdict(one: dict, two: dict, names: tuple[str, str]) -> str:
    qk = STAGES.index("3 QK mma")
    a, b = one["per_page"][qk], two["per_page"][qk]
    bar = VERDICT_BARS["qk2"]
    return (f"QK with two accumulators ({names[1]} vs {names[0]}): {b:.0f} vs {a:.0f} cycles per page "
            f"({b / a - 1:+.1%}); whole loop {two['loop_per_page']:.0f} vs {one['loop_per_page']:.0f}: "
            + ("PASS: MMA-result latency is the limit" if b <= bar * a else f"below the bar (<= {bar:.0%})"))


def tally_lines(name: str, s: dict, mhz: float | None) -> list[str]:
    out = [f"### {name}: SM cycles per page-loop stage ({s['pages']:,} pages; {s['loop_per_page']:.0f} cycles per page "
           f"per warp" + (f"; busiest warp {s['busiest_warp'] / mhz:.1f} us at {mhz:.0f} MHz" if mhz else "") + ")",
           "", "| stage | cycles / page | share |", "|---|---|---|"]
    out += [f"| {n} | {c:.0f} | {sh:.1%} |" for n, c, sh in zip(STAGES, s["per_page"], s["share"])]
    return out + [""]


def build(cfg, mode: int, maxnreg: int | None = None) -> tuple[str, str, tuple[str, ...]]:
    """PTX of kush_decode_tc[..., mode] for cfg (cached like the package kernels); maxnreg caps its registers."""
    from kushkash import _build as B
    inst = cfg.kernels()["decode"]
    if not inst.startswith("kush_decode_tc["):
        raise SystemExit(f"decode_probe: {cfg} uses the CUDA-core kernel; the probe covers kush_decode_tc only")
    inst = inst[:-1] + f", {mode}]"
    out = B.cache_root() / f"probe-{B._key(repr(cfg), str(mode), files=('quant.mojo', 'gpu.mojo'))}"
    path = out / "decode.ptx"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=out))
        body = f'    print(String(compile_info[{inst}, emission_kind="asm", target=T]()))\n'
        for arch in dict.fromkeys((cfg.arch, "sm_80")):            # same fallback as the package build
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
    if maxnreg:
        capped = out / f"decode_r{maxnreg}.ptx"
        if not capped.exists():
            capped.write_text(cap_registers(text, maxnreg))
        path, text = capped, capped.read_text()
    m = B._ENTRY.search(text)
    src = (B.MOJO_DIR / "gpu.mojo").read_text()
    return str(path), m.group(1), B.param_types("kush_decode_tc", B._PARAM.findall(m.group(2)),
                                                 B.mojo_param_types(src, "kush_decode_tc"))


def probe_kernel(device: int, spec):
    from kushkash import _cuda

    class Probe(_cuda.Kernel):
        smem = 0

        def attr(self, a: int) -> int:
            v = ctypes.c_int()
            _cuda._check(_cuda._lib().cuFuncGetAttribute(ctypes.byref(v), a, self.func), "cuFuncGetAttribute")
            return v.value

        def blocks_per_sm(self, block: int, smem: int) -> int:
            v = ctypes.c_int()
            _cuda._check(_cuda._lib().cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(v), self.func, block, ctypes.c_size_t(smem)), "cuOccupancyMaxActiveBlocksPerMultiprocessor")
            return v.value

        def allow_smem(self, smem: int) -> None:
            """Raise the dynamic shared memory limit (default 48 KB - static: above it launches and the
            occupancy query both fail)."""
            _cuda._check(_cuda._lib().cuFuncSetAttribute(self.func, _FUNC_MAX_DYN, smem), "cuFuncSetAttribute")

        def set_smem(self, smem: int) -> None:
            if smem:
                self.allow_smem(smem)
            self.smem = smem

        def __call__(self, grid, block, *args):
            self.st.pack_into(self.buf, 0, *args)
            _cuda._check(self.launch(self.func, grid[0], grid[1], grid[2], block, 1, 1, self.smem,
                                     _cuda._raw_stream(self.device), self.params, None), f"launch {self.name}")

    return Probe(device, *spec)


def dev_attr(a: int, device: int) -> int:
    from kushkash import _cuda
    v, d = ctypes.c_int(), ctypes.c_int()
    _cuda._check(_cuda._lib().cuDeviceGet(ctypes.byref(d), device), "cuDeviceGet")
    _cuda._check(_cuda._lib().cuDeviceGetAttribute(ctypes.byref(v), a, d), "cuDeviceGetAttribute")
    return v.value


def sm_clock() -> str:
    import torch
    try:
        return f"{torch.cuda.clock_rate()} MHz"
    except Exception:                                   # needs pynvml
        return "Unknown"


def run_shape(S: int, N: int, a) -> dict:
    import torch
    import kushkash as kk
    from bench_decode import timeit, graphed
    hkv, G, D = a.hkv, a.group, a.dim
    c = kk.KushCache(1, hkv, hkv * G, D, batch_size=S, bits=a.bits, device="cuda", dtype=a.dtype, max_length=N + 1)
    chunk = max(1, 2 ** 28 // (S * hkv * D * 4))
    for t0 in range(0, N, chunk):
        k = torch.randn(S, hkv, min(chunk, N - t0), D, device="cuda", dtype=a.dtype)
        c.write(0, k, k)
    from kushkash.cache import rotate
    cfg, dev = c.ops.cfg, torch.cuda.current_device()
    # the decode call of c.attend(0, q), with every buffer held here for the whole run (attend's q and out are
    # temporaries: launching on their addresses later reads freed memory)
    q = rotate(torch.randn(S, hkv * G, D, device="cuda", dtype=a.dtype), c.rot, c.kdtype).contiguous()
    out = torch.zeros_like(q)                       # zeros: with split-K > 1 decode leaves out untouched
    ns = c.ops.splits(S, hkv, N // 32)
    work = torch.zeros(max(1, S * hkv * ns * G * (2 + D)), dtype=torch.float32, device="cuda")
    real = c.ops.k["decode"]
    seen = {}

    def record(grid, block, *args):                     # capture the real launch, run it, keep its output
        seen["launch"] = (grid, block, args)
        real(grid, block, *args)
        torch.cuda.synchronize()
        seen["ref"] = (out.clone(), work.clone())       # before the split-K combine rewrites out

    c.ops.k["decode"] = record
    c.ops.decode(q, out, c.pool[0], c.block_table, c.seq_lens[0], c.tail_idx, c.tail_k[0], c.scale, ns, work)
    c.ops.k["decode"] = real
    torch.cuda.synchronize()
    grid, block, args = seen["launch"]
    # tally variants write their cycle counts to part_ml, which the split-K 1 launch passes as 0: give them work
    targs = (*args[:-2], work.data_ptr(), args[-1])
    argv = lambda name: targs if name in TALLY else args
    ref = seen["ref"]
    nbytes = c.memory().quantized_bytes

    ks, tallies, full_out = {}, {}, None
    # checked eager launch (a fault names it); full first: every output check compares with full's
    for name in sorted(a.variants, key=lambda n: n != "full"):
        base, cap = split_variant(name)
        k = ks[name] = probe_kernel(dev, build(cfg, MODES[base], cap))
        out.zero_()
        work.zero_()
        k(grid, block, *argv(name))
        try:
            torch.cuda.synchronize()
        except Exception as e:
            raise SystemExit(f"decode_probe: variant {name!r} (MODE {MODES[base]}) faulted on its first launch: {e}")
        if name in TALLY and grid[2] == 1:
            if name == "tally" and not torch.equal(out, full_out[0]):
                raise SystemExit("decode_probe: tally gives different output from full")
            if name == "tally-qk2":                     # fp32 QK sums reassociated: close, not equal
                diff = (out.float() - full_out[0].float()).abs().max().item()
                if not diff <= 1e-2 * full_out[0].float().abs().max().item():
                    raise SystemExit(f"decode_probe: tally-qk2 output too far from full (max |diff| {diff:.3g})")
        same = base in SAME_OUTPUT or (cap and base == "full")    # register caps change no arithmetic
        if same:
            got = (out.clone(), work.clone())
        if name == "full":
            bad = [f"{n} (max |diff| {(x.float() - r.float()).abs().max().item():.3g})"
                   for n, x, r in (("out", out, ref[0]), ("work", work, ref[1])) if not torch.equal(x, r)]
            if bad:
                raise SystemExit(f"decode_probe: the probe's MODE 0 kernel does not reproduce the real kernel: "
                                 f"{', '.join(bad)} differ (split-K {grid[2]})")
        if same and not (torch.equal(got[0], full_out[0])
                                                         and torch.equal(got[1], full_out[1])):
            raise SystemExit(f"decode_probe: variant {name!r} gives different output from full")
        if name == "full":
            full_out = (out.clone(), work.clone())
        print(f"  {S} x {N}: {name} ok", flush=True)
    target = ks["full"].blocks_per_sm(block, 0)
    optin = dev_attr(_DEV_SMEM_OPTIN, dev)
    plan = []
    for name, k in ks.items():
        smem = 0
        if split_variant(name)[1] is None and k.blocks_per_sm(block, 0) != target:   # capped: own occupancy
            room = optin - k.attr(_FUNC_SHARED)
            k.allow_smem(room)
            smem = smallest(lambda d: k.blocks_per_sm(block, d) <= target, 0, room)
            if smem is None or k.blocks_per_sm(block, smem) != target:
                print(f"  {name}: cannot pin to {target} blocks/SM (natural {k.blocks_per_sm(block, 0)}, "
                      f"opt-in smem {optin}, static {k.attr(_FUNC_SHARED)}); timed at its own occupancy")
                smem = 0
        plan.append((name, k, smem))
    if ks["loads"].blocks_per_sm(block, 0) != target:
        plan.append(("loads@natural", ks["loads"], 0))

    # graphs first, then rounds over all variants (order reversed every other round): clock / power drift during
    # a run hits every variant alike instead of the last ones (run 2 on the A100 ended at 1155 MHz, run 3 at 1380)
    rows, graphs = {}, {}
    for name, k, smem in plan:
        k.set_smem(smem)                                # baked into the graph's launch
        rows[name] = {"blocks/SM": k.blocks_per_sm(block, smem), "regs": k.attr(_FUNC_REGS),
                      "smem static": k.attr(_FUNC_SHARED), "smem dyn": smem}
        graphs[name] = graphed(lambda k=k, av=argv(name): k(grid, block, *av))
    x = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    graphs["copy"] = graphed(lambda: y.copy_(x))
    rows["copy"] = {}
    # warm-up: the A100 idles at 210 MHz and takes a while to reach its boost clock. Runs 1-3 timed `full` first,
    # during that ramp (585 us; 498 us warm), which made the scale prefetch look like -13.6% (warm: -1.5%).
    t_end = time.monotonic() + a.warmup
    while time.monotonic() < t_end:
        for g in graphs.values():
            g()
        torch.cuda.synchronize()
    times = {n: [] for n in graphs}
    for r in range(a.rounds):
        for n in (list(graphs) if r % 2 == 0 else list(reversed(graphs))):
            times[n].append(timeit(graphs[n], a.iters, a.profile == n and r == 0))
    for n, ts in times.items():
        t = statistics.median(ts)
        rows[n].update({"us": t, "spread": (max(ts) - min(ts)) / t, "rounds": ts,
                        "GB/s": (2 if n == "copy" else 1) * nbytes / t / 1e3})
    mhz = None
    for name in (n for n in a.variants if n in TALLY and grid[2] == 1):   # split-K 1: tallies go to part_ml;
                                                        # after the warm-up and the rounds: clocks are up
        work.zero_()
        ks[name](grid, block, *targs)
        torch.cuda.synchronize()
        try:
            mhz = float(torch.cuda.clock_rate())
        except Exception:
            pass
        nwarps = n_warps(grid, block)
        tallies[name] = tally_summary(work.view(torch.int64)[: nwarps * 8].view(nwarps, 8).cpu().tolist())
    del x, y, c, q, out, work, ref, graphs
    torch.cuda.empty_cache()
    return {"mhz": mhz, "shape": f"{S} x {N}", "kernel": cfg.kernels()["decode"], "split-K": grid[2], "grid": grid,
            "rows": rows, "rounds": a.rounds, "tallies": tallies}


def report(r: dict) -> list[str]:
    rows = r["rows"]
    out = [f"## {r['shape']}  ({r['kernel']}, grid {r['grid']}, split-K {r['split-K']})", "",
           f"| variant | us (median of {r['rounds']}) | spread | GB/s | blocks/SM | regs | smem static / dyn |",
           "|---|---|---|---|---|---|---|"]
    for name, v in rows.items():
        if name == "copy":
            out.append(f"| copy (read + write) | {v['us']:.1f} | {v['spread']:.1%} | {v['GB/s']:.0f} | | | |")
        else:
            out.append(f"| {name} | {v['us']:.1f} | {v['spread']:.1%} | {v['GB/s']:.0f} | {v['blocks/SM']} | "
                       f"{v['regs']} | {v['smem static']} / {v['smem dyn']} |")
    nat = rows.get("loads@natural", {}).get("us")
    per_round = ["", "<details><summary>per round (us)</summary>", "",
                 *(f"- {n}: " + ", ".join(f"{t:.1f}" for t in v["rounds"]) for n, v in rows.items()), "", "</details>"]
    has = lambda *names: all(n in rows for n in names)
    base = rows["old"]["us"]                            # the variants below vary the kernel before the staging
    out += ["", "- " + staged_verdict(rows["full"]["us"], base),
            *("- " + s for s in verdict(rows["full"]["us"], rows["loads"]["us"], rows["math"]["us"],
                                        rows["loads"]["GB/s"], rows["copy"]["GB/s"], nat)),
            *(("- " + s for s in gap_shares(base, rows["math"]["us"], rows["scales@L1"]["us"], rows["codes@L1"]["us"]))
              if has("scales@L1", "codes@L1") else ()),
            *(("- " + prefetch_verdict(base, rows["full+pf"]["us"]),) if has("full+pf") else ()),
            *(("- " + s for s in scale_verdict(base, rows["scales@L1"]["us"], rows["k-scales@L1"]["us"],
                                                rows["v-scales@L1"]["us"], rows["touch1"]["us"], rows["touch2"]["us"]))
              if has("scales@L1", "k-scales@L1", "v-scales@L1", "touch1", "touch2") else ()),
            *(("- " + s for s in fix_verdict(base, rows["cg+touch"]["us"], rows["cg+pf"]["us"]))
              if has("cg+touch", "cg+pf") else ()),
            *(("- " + s for s in q_verdict(base, rows["q-pad"]["us"], rows["q-reg"]["us"])) if has("q-pad", "q-reg")
              else ()),
            *(("- " + s for s in dequant_verdict(rows["full"]["us"], rows.get("no-sub", {}).get("us"),
                                                  rows["no-dq"]["us"])) if has("no-dq") else ()),
            *("- " + stage_verdict(rows["full"]["us"], n, rows[n]["us"]) for n in ("no-mma", "no-softmax") if n in rows),
            *("- " + regcap_verdict(rows["full"]["us"], v["us"], split_variant(n)[1], v["blocks/SM"],
                                    rows["full"]["blocks/SM"])
              for n, v in rows.items() if n.startswith("full@r")),
            *per_round, ""]
    mhz = r.get("mhz")
    tallies = r.get("tallies", {})
    for n, t in tallies.items():
        out += tally_lines(n, t, mhz)
    out += ["- " + qk2_verdict(tallies[o], tallies[t], (o, t)) for o, t in QK2_PAIRS if o in tallies and t in tallies]
    return out


def parse_shape(s: str) -> tuple[int, int]:
    """'S,N' -> (S, N), as bench_decode.parse_shape (that module imports torch)."""
    try:
        S, N = (int(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--shape takes S,N (e.g. 128,4096), got {s!r}") from None
    if S < 1 or N < 1:
        raise argparse.ArgumentTypeError(f"--shape needs S >= 1 and N >= 1, got {s!r}")
    return S, N


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", type=parse_shape, action="append", metavar="S,N",
                    help="S sequences of N cached tokens (repeatable; default 128,4096 and 16,16384)")
    ap.add_argument("--hkv", type=int, default=8)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--bits", type=int, choices=[4, 8], default=4)
    ap.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5, help="interleaved rounds over all variants; median reported")
    ap.add_argument("--warmup", type=float, default=5.0, help="seconds of replaying every variant before timing")
    ap.add_argument("--variants", default="default",
                    help="comma-separated variants, 'default' (" + ", ".join(DEFAULT) + ") or 'all'")
    ap.add_argument("--regcap", default="", metavar="N,N",
                    help="add full@rN and math@rN: PTX capped at N registers, timed at their own occupancy")
    ap.add_argument("--profile", choices=[*MODES, "loads@natural"],
                    help="cudaProfilerStart / Stop around this variant's timed replays only (for ncu)")
    ap.add_argument("--out", help="also write the report (markdown) here")
    a = ap.parse_args(argv)
    a.shape = a.shape or [(128, 4096), (16, 16384)]
    need = DEFAULT
    if a.variants == "all":
        a.variants = tuple(MODES)
    elif a.variants == "default":
        a.variants = DEFAULT
    else:
        a.variants = tuple(v.strip() for v in a.variants.split(","))
        bad = [v for v in a.variants if split_variant(v)[0] not in MODES]
        if bad:
            ap.error(f"unknown variants {bad}; known: {', '.join(MODES)}")
    try:
        caps = [int(x) for x in a.regcap.split(",") if x.strip()]
    except ValueError:
        ap.error(f"--regcap takes register counts, e.g. 168,128; got {a.regcap!r}")
    if any(not 32 <= c <= 255 for c in caps):
        ap.error("--regcap values must be 32..255")
    a.variants = tuple(dict.fromkeys((*a.variants, *(f"{b}@r{c}" for c in caps for b in ("full", "math")))))
    missing = [v for v in need if v not in a.variants]
    if missing:
        ap.error(f"the report needs {', '.join(missing)}")
    return a


def main(argv=None):
    import torch
    a = parse_args(argv)
    a.dtype = getattr(torch, a.dtype)
    lines = [f"# decode_probe: {torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).multi_processor_count}"
             f" SMs, SM clock at start {sm_clock()}", ""]
    for S, N in a.shape:
        lines += report(run_shape(S, N, a))
    lines.append(f"SM clock at end: {sm_clock()}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
