"""Blackwell tcgen05 kind::i8 smoke test (B200 / sm_100a only): does one int8 tensor-core MMA through Mojo give the
exact integer product, and which shared-memory layout reading is right?

bench/tc5_smoke.mojo computes D[128 x 16] (int32) = A[128 x 128] . B[16 x 128]^T with four tcgen05.mma.kind::i8
(K = 32 each), operands in shared memory in the canonical no-swizzle K-major layout, accumulator in tensor memory.
Each case runs in its own process (a bad descriptor can fault the context or hang; a hang is cut at 60 s).

  case          data            layout written / descriptor     types (A x B)    expected
  layout-mk     0..7            8-row cores along M, K inner    s8 x s8          PASS (if LBO = K-direction core stride)
  layout-km     0..7            cores along M inner             s8 x s8          PASS (same rule, other order)
  layout-swap   0..7            mk written, LBO / SBO swapped   s8 x s8          FAIL (diagnostic: PASS here = rule swapped)
  s8xs8         full s8 range   mk                              s8 x s8          PASS (decode QK: K codes x Q')
  s8xu8         A s8, B 0..255  mk                              s8 x u8          PASS (decode PV: V codes x P')
Bar (set before the run): layout-mk, layout-km, s8xs8, s8xu8 all exact (max |D - ref| = 0).

  python bench/tc5_smoke.py              # ~1-2 min incl. the Mojo build; prints one line per case + a summary
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
M, N, K = 128, 16, 128
GEN = """from tc5_smoke import tc5_i8_smoke
from max.gpu.host.compile import get_gpu_target
from std.compile import compile_info

def main():
    comptime T = get_gpu_target["sm_100a"]()
    print(String(compile_info[tc5_i8_smoke, emission_kind="asm", target=T]()))
"""
S8, U8 = 1, 0                                    # instruction-descriptor operand formats for kind::i8


def idesc(afmt: int, bfmt: int) -> int:
    """bits 4-5 D format (2 = s32), 7-9 A format, 10-12 B format, 15 / 16 transpose (0 = K-major), 17-22 N >> 3,
    24-28 M >> 4."""
    return (2 << 4) | (afmt << 7) | (bfmt << 10) | ((N >> 3) << 17) | ((M >> 4) << 24)


def layout(order: str, rows: int):
    """(LBO, SBO, K step per MMA) in bytes for an operand of `rows` x K int8."""
    if order == "mk":                            # [row core][k core][8 x 16 B]
        return 128, (K // 16) * 128, 2 * 128
    lbo = (rows // 8) * 128                      # "km": [k core][row core][8 x 16 B]
    return lbo, 128, 2 * lbo


def case_cfg(name: str):
    """(cfg list of 11 ints, A kind, B kind, data range) for a case."""
    order = "km" if name == "layout-km" else "mk"
    alb, asb, ast = layout(order, M)
    blb, bsb, bst = layout(order, N)
    dl = [alb, asb, blb, bsb]
    if name == "layout-swap":
        dl = [asb, alb, bsb, blb]
    types = {"s8xu8": (S8, U8)}.get(name, (S8, S8))
    rng = "small" if name.startswith("layout") else "full"
    return [alb, asb, blb, bsb] + dl + [idesc(*types), ast, bst], types, rng


def build() -> str:
    """PTX path (cached by source hash)."""
    src = open(os.path.join(HERE, "tc5_smoke.mojo")).read()
    out = os.path.join(tempfile.gettempdir(), f"tc5_smoke_{hashlib.sha256(src.encode()).hexdigest()[:12]}.ptx")
    if not os.path.exists(out):
        sys.path.insert(0, os.path.dirname(HERE))
        from kushkash._build import mojo_exe
        with tempfile.TemporaryDirectory() as tmp:
            gen = os.path.join(tmp, "gen.mojo")
            open(gen, "w").write(GEN)
            r = subprocess.run([mojo_exe(), "run", "-I", HERE, gen], cwd=tmp, capture_output=True, text=True)
            if r.returncode:
                sys.exit("Mojo build failed:\n" + r.stderr[-3000:])
            open(out, "w").write(r.stdout)
    return out


def run_case(name: str, ptx: str) -> dict:
    import torch
    sys.path.insert(0, os.path.dirname(HERE))
    from kushkash._cuda import Kernel
    entry = re.search(r"\.visible\s+\.entry\s+(\S+)\(", open(ptx).read()).group(1)
    cfg, (af, bf), rng = case_cfg(name)
    g = torch.Generator().manual_seed(0)
    lo_hi = lambda f: (0, 8) if rng == "small" else ((-128, 128) if f == S8 else (0, 256))
    av = torch.randint(*lo_hi(af), (M, K), generator=g)
    bv = torch.randint(*lo_hi(bf), (N, K), generator=g)
    ref = av @ bv.T                                                  # int64, exact
    dev = torch.device("cuda")
    a = av.to(torch.int16).to(torch.uint8).view(torch.int8).to(dev) if af == U8 else av.to(torch.int8).to(dev)
    b = bv.to(torch.int16).to(torch.uint8).view(torch.int8).to(dev) if bf == U8 else bv.to(torch.int8).to(dev)
    d = torch.full((M, N), -7, dtype=torch.int32, device=dev)
    c = torch.tensor(cfg, dtype=torch.int32, device=dev)
    k = Kernel(dev.index or 0, ptx, entry, ("u64", "u64", "u64", "u64"))
    k((1, 1, 1), 128, a.data_ptr(), b.data_ptr(), d.data_ptr(), c.data_ptr())
    torch.cuda.synchronize()
    got = d.cpu().long()
    err = (got - ref).abs()
    bad = int((err > 0).sum())
    out = {"case": name, "max_abs_err": int(err.max()), "wrong": bad, "of": M * N}
    if bad:
        i = int(err.flatten().argmax())
        out["first_bad"] = {"row": i // N, "col": i % N, "got": int(got.flatten()[i]), "ref": int(ref.flatten()[i])}
        out["untouched"] = int((got == -7).sum())
    return out


CASES = ["layout-mk", "layout-km", "layout-swap", "s8xs8", "s8xu8"]
MUST = ["layout-mk", "layout-km", "s8xs8", "s8xu8"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    ap.add_argument("--ptx", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.case:
        print(json.dumps(run_case(a.case, a.ptx)))
        return
    import torch
    cap = torch.cuda.get_device_capability()
    print(f"# tc5_smoke: {torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]})")
    if cap != (10, 0):
        sys.exit("needs a B200 / GB200 (sm_100); this GPU cannot run tcgen05 kind::i8")
    ptx = build()
    res = {}
    for name in CASES:
        try:
            r = subprocess.run([sys.executable, __file__, "--case", name, "--ptx", ptx], capture_output=True,
                               text=True, timeout=60)
            line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None
            res[name] = json.loads(line) if line else {"case": name, "error": (r.stderr or r.stdout)[-600:]}
        except subprocess.TimeoutExpired:
            res[name] = {"case": name, "error": "timeout (60 s): the MMA never signalled the mbarrier"}
        r = res[name]
        verdict = "PASS" if r.get("wrong") == 0 else "FAIL"
        print(f"{name:12s} {verdict}  {json.dumps({k: v for k, v in r.items() if k != 'case'})}", flush=True)
    ok = all(res[c].get("wrong") == 0 for c in MUST)
    print(f"\nbar (layout-mk, layout-km, s8xs8, s8xu8 exact): {'PASS' if ok else 'FAIL'}")
    if res["layout-swap"].get("wrong") == 0:
        print("note: layout-swap passed: the LBO / SBO reading in tc5_smoke.mojo is swapped")


if __name__ == "__main__":
    main()
