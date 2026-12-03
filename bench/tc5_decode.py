"""Prototype int8 tensor-core decode (Blackwell, sm_100a) for kushkash int4 pages: correctness and a first timing.

bench/tc5_decode.mojo runs QK and PV on tcgen05 kind::i8 (Q and the softmax weights rounded to 8 bits, codes exact:
the numerics of bench/tc_numerics.py mode i8). Restrictions of the prototype: D 128, int4, 4 q heads per kv head,
context a multiple of 128 tokens, split-K 1, no rotation (the kernels never rotate; callers do).

Checks, on one cache filled through kushkash's own write path:
  emu    the same algorithm in PyTorch (fp64), from the page records
  kush4  kushkash's decode kernel (0.6.3, split-K 1), same q and cache
Bars (set 2026-12-03, before the first run):
  kernel vs emu:   relative L2 error <= 3e-3 (output is bf16; everything else should agree to fp32 rounding)
  kernel vs kush4: relative L2 error <= 2e-2 (the 8-bit rounding of Q and P; tc_numerics measured 6.4e-3 on Qwen3-8B)
  speed: reported only (this kernel stages pages without TMA and runs QK -> softmax -> PV serially per CTA; the
         <= 184 us bar applies to the optimized kernel)

  python bench/tc5_decode.py                    # 128 sequences x 4,096 tokens, 8 kv heads (Qwen3-8B), B200 only
  python bench/tc5_decode.py --check-emu-cpu    # no GPU: emulator vs kushkash's CPU decode (harness self-check)
"""
import argparse
import hashlib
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
    print(String(compile_info[tc5_decode[DType.{dt}], emission_kind="asm", target=T]()))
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


def build(dtype: torch.dtype) -> str:
    dt = str(dtype).split(".")[1]
    src = open(os.path.join(HERE, "tc5_decode.mojo")).read()
    out = os.path.join(tempfile.gettempdir(), f"tc5_decode_{dt}_{hashlib.sha256(src.encode()).hexdigest()[:12]}.ptx")
    if not os.path.exists(out):
        from kushkash._build import mojo_exe
        with tempfile.TemporaryDirectory() as tmp:
            gen = os.path.join(tmp, "gen.mojo")
            open(gen, "w").write(GEN.format(dt=dt))
            r = subprocess.run([mojo_exe(), "run", "-I", HERE, gen], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                sys.exit("Mojo build failed:\n" + r.stderr[-3000:])
            open(out, "w").write(r.stdout)
    return out


def kernel(ptx: str):
    from kushkash._build import mojo_param_types, param_types
    from kushkash._cuda import Kernel
    text = open(ptx).read()
    m = re.search(r"\.visible\s+\.entry\s+(\S+)\(([^)]*)\)", text, re.S)
    src = open(os.path.join(HERE, "tc5_decode.mojo")).read()
    types = param_types("tc5_decode", re.findall(r"\.param\s+\.(\w+)", m.group(2)),
                        mojo_param_types(src, "tc5_decode"))
    return Kernel(torch.cuda.current_device(), ptx, m.group(1), types)


def tc5(k, c, q):
    out = torch.empty_like(q)
    S, Hq, _ = q.shape
    bs, hs = _byte_strides(c.pool[0])
    k((S, Hq // G, 1), 128, q.data_ptr(), out.data_ptr(), c.pool[0].data_ptr(), bs, hs, c.block_table.data_ptr(),
      c.seq_lens[0].data_ptr(), c.block_table.stride(0), Hq // G, float(c.scale))
    return out


def timed(fn, iters):
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) * 1e3 / iters                                     # us


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", default="128,4096", help="sequences,tokens (tokens a multiple of 128)")
    ap.add_argument("--heads", type=int, default=8, help="kv heads")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--check-emu-cpu", action="store_true")
    a = ap.parse_args()
    S, N = (int(x) for x in a.shape.split(","))
    if N % 128:
        ap.error("tokens must be a multiple of 128")
    if a.check_emu_cpu:
        c, q = make_cache(S, N, a.heads, "cpu", torch.float32)
        e, r = emulate(c, q), kush_decode(c, q)
        print(f"emulator vs kushkash CPU decode: relative L2 {rel(e, r):.2e} (8-bit Q / P rounding only)")
        return
    cap = torch.cuda.get_device_capability()
    print(f"# tc5_decode: {torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]}), {S} x {N}, {a.heads} kv heads, G {G}")
    if cap != (10, 0):
        sys.exit("needs a B200 / GB200 (sm_100)")
    dtype = torch.bfloat16
    k = kernel(build(dtype))
    c, q = make_cache(S, N, a.heads, "cuda", dtype)
    got = tc5(k, c, q)
    torch.cuda.synchronize()
    emu, ref = emulate(c, q), kush_decode(c, q).float()
    e1, e2 = rel(got, emu), rel(got, ref)
    print(f"kernel vs emu:   relative L2 {e1:.2e}  (bar <= 3e-3: {'PASS' if e1 <= 3e-3 else 'FAIL'})")
    print(f"kernel vs kush4: relative L2 {e2:.2e}  (bar <= 2e-2: {'PASS' if e2 <= 2e-2 else 'FAIL'})")
    print(f"emu vs kush4:    relative L2 {rel(emu, ref):.2e}")
    if not torch.isfinite(got).all():
        print("kernel output has non-finite values")
    fns = {"kush4 (0.6.3, split-K 1)": lambda: kush_decode(c, q), "tc5 int8 prototype": lambda: tc5(k, c, q)}
    for f in fns.values():                                                       # warm-up
        timed(f, 3)
    res = {n: [] for n in fns}
    for _ in range(a.rounds):
        for n, f in fns.items():
            res[n].append(timed(f, a.iters))
    for n, v in res.items():
        print(f"{n:26s} {sorted(v)[len(v) // 2]:8.1f} us  (rounds: {', '.join(f'{x:.1f}' for x in v)})")


if __name__ == "__main__":
    main()
