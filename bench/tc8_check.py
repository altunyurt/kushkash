"""First-light check for kush_decode_tc8 on a Blackwell datacenter GPU (B200 / B300).

One script, ~2 minutes of GPU time: correctness of tc8 against the shipped fp16 tensor-core kernel
on identical pages, then kernel-time for both. The only new numerics in tc8 are the Q int8 and P u8
quantizations, so per-element differences around 1e-2 are expected; an O(1) difference means a
fragment-layout or staging bug (the check fails loudly at 5e-2, far above rounding noise).

    KUSHKASH_TC8=1 python bench/tc8_check.py

The first run compiles the kernels (~10-30 s per shape, cached in $KUSHKASH_CACHE); re-runs are seconds.
"""
import argparse
import os

import torch

import kushkash as kk

BAR = 5e-2                                   # max abs diff vs the fp16 kernel before the run is called wrong


def timeit(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters * 1e3


def graphed(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return lambda: g.replay()


def run(S, N, G, D, iters, seed):
    """One shape: fill two identical caches (tc8 off / on), compare one attend() output, time both."""
    old = os.environ.get("KUSHKASH_TC8")
    try:
        os.environ["KUSHKASH_TC8"] = "0"
        ref = kk.KushCache(1, 8, 8 * G, D, batch_size=S, bits=4, device="cuda", dtype=torch.float16,
                           max_length=N + 1)
        os.environ["KUSHKASH_TC8"] = "1"
        tc8 = kk.KushCache(1, 8, 8 * G, D, batch_size=S, bits=4, device="cuda", dtype=torch.float16,
                           max_length=N + 1)
        if not tc8.ops.tc8:
            raise SystemExit(f"decode_tc8 not built or not dispatched on {torch.cuda.get_device_name()}; "
                             f"this check needs sm_100 / sm_103 (B200 / B300)")
        torch.manual_seed(seed)
        chunk = max(1, 2 ** 28 // (S * 8 * D * 4))
        for t0 in range(0, N, chunk):
            k = torch.randn(S, 8, min(chunk, N - t0), D, device="cuda", dtype=torch.float16)
            ref.write(0, k, k)
            tc8.write(0, k, k)                               # identical pages: same data, same codec
        q = torch.randn(S, 8 * G, D, device="cuda", dtype=torch.float16)
        oa, ob = ref.attend(0, q), tc8.attend(0, q)
        diff = (oa - ob).abs()
        max_abs = diff.max().item()
        ok = max_abs < BAR
        nbytes = ref.memory().quantized_bytes
        t_ref = timeit(graphed(lambda: ref.attend(0, q)), iters)
        t_tc8 = timeit(graphed(lambda: tc8.attend(0, q)), iters)
        print(f"shape S={S} N={N} G={G} D={D}  split-K {ref.ops.splits(S, 8, N // kk.PAGE)}  "
              f"tail {N % kk.PAGE} tokens")
        print(f"  ref  {ref.ops.cfg.kernels()['decode']}")
        print(f"  tc8  {tc8.ops.cfg.kernels()['decode_tc8']}")
        print(f"  diff vs ref: max abs {max_abs:.3e}  ({'PASS' if ok else 'FAIL: fragment or staging bug'})")
        print(f"  kernel time: ref {t_ref:8.1f} us   tc8 {t_tc8:8.1f} us   "
              f"({t_tc8 / t_ref:5.2f}x)   tc8 {nbytes / (t_tc8 * 1e-6) / 1e9:7.0f} GB/s")
        return ok
    finally:
        if old is None:
            os.environ.pop("KUSHKASH_TC8", None)
        else:
            os.environ["KUSHKASH_TC8"] = old


def main():
    shapes = {"qwen8b": (16, 4096, 4, 128),        # Qwen3-8B decode shape, split-K, no tail
              "tail": (16, 4091, 4, 128),          # same with a 27-token exact tail page
              "wide256": (8, 2048, 8, 256),        # the D=256/G=8 shape the old kernel spilled on
              "headline": (128, 4096, 4, 128)}     # the shape the 2x was designed for (issue-bound)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="+", choices=list(shapes),   # derived: cannot drift from the dict
                    help="subset of the shapes")
    a = ap.parse_args()
    order = a.only or list(shapes)
    bad = [name for name, args in [(n, shapes[n]) for n in order]
           if not run(*args, a.iters, a.seed)]
    print("ALL PASS" if not bad else f"FAIL: {', '.join(bad)}")


if __name__ == "__main__":
    main()
