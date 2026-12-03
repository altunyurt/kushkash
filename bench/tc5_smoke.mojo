# Blackwell (sm_100a) tcgen05 kind::i8 smoke kernel for bench/tc5_smoke.py.
#
# One CTA, 128 threads: D[128 x 16] (int32, tensor memory) = A[128 x 128] . B[16 x 128]^T, A and B int8 (s8 or u8
# per the instruction descriptor), both K-major (row-major here), in shared memory in the canonical no-swizzle
# layout: core matrices of 8 rows x 16 bytes; element (r, k) of an operand sits at
#   (r // 8) * SBO + (k // 16) * LBO + (r % 8) * 16 + k % 16
# Four MMAs of K = 32 each. Every layout / descriptor / type choice comes from `cfg` at run time, so one build tests
# several readings of the PTX layout rules (see bench/tc5_smoke.py).
#
# cfg (int32): 0 a_lbo  1 a_sbo  2 b_lbo  3 b_sbo   (layout the threads write)
#              4 a_lbo_d 5 a_sbo_d 6 b_lbo_d 7 b_sbo_d (layout the descriptors claim)
#              8 instruction descriptor  9 a K step (bytes per MMA)  10 b K step

from std.memory import stack_allocation
from std.sys import inlined_assembly
from max.gpu import thread_idx, barrier
from max.gpu.memory import AddressSpace

comptime I8P = Pointer[Int8, MutAnyOrigin]
comptime I32P = Pointer[Int32, MutAnyOrigin]
comptime M = 128
comptime N = 16
comptime K = 128


@always_inline
def _desc(addr: UInt32, lbo: Int32, sbo: Int32) -> UInt64:
    """tcgen05 shared-memory matrix descriptor, no swizzle: bits 0-13 addr >> 4, 16-29 LBO >> 4, 32-45 SBO >> 4,
    46-48 = 0b001, base offset 0, swizzle 0."""
    var d = UInt64((addr >> 4) & 0x3FFF)
    d |= UInt64((UInt32(lbo) >> 4) & 0x3FFF) << 16
    d |= UInt64((UInt32(sbo) >> 4) & 0x3FFF) << 32
    d |= UInt64(1) << 46
    return d


@always_inline
def _fence_async():
    inlined_assembly["fence.proxy.async.shared::cta;", NoneType, constraints="", has_side_effect=True]()


@always_inline
def _tc_before():
    inlined_assembly["tcgen05.fence::before_thread_sync;", NoneType, constraints="", has_side_effect=True]()


@always_inline
def _tc_after():
    inlined_assembly["tcgen05.fence::after_thread_sync;", NoneType, constraints="", has_side_effect=True]()


def tc5_i8_smoke(a: I8P, b: I8P, d: I32P, cfg: I32P):
    var sa = stack_allocation[M * K, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var sb = stack_allocation[N * K, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var slot = stack_allocation[4, UInt32, address_space=AddressSpace.SHARED, alignment=16]()
    var mbar = stack_allocation[1, UInt64, address_space=AddressSpace.SHARED, alignment=8]()
    var t = Int(thread_idx.x)

    var alb, asb, blb, bsb = Int(cfg[unsafe_offset=0]), Int(cfg[unsafe_offset=1]), Int(cfg[unsafe_offset=2]), Int(cfg[unsafe_offset=3])
    for i in range(t, M * K, 128):
        var r, k = i // K, i % K
        sa[unsafe_offset=(r // 8) * asb + (k // 16) * alb + (r % 8) * 16 + k % 16] = a[unsafe_offset=i]
    for i in range(t, N * K, 128):
        var r, k = i // K, i % K
        sb[unsafe_offset=(r // 8) * bsb + (k // 16) * blb + (r % 8) * 16 + k % 16] = b[unsafe_offset=i]
    _fence_async()                                   # generic-proxy smem writes -> visible to tcgen05.mma

    var mbar_addr = UInt32(Int(mbar))
    if t < 32:                                       # one warp allocates 32 TMEM columns (16 used)
        inlined_assembly["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 32;", NoneType,
                         constraints="r", has_side_effect=True](UInt32(Int(slot)))
        inlined_assembly["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", NoneType, constraints="",
                         has_side_effect=True]()
    if t == 0:
        inlined_assembly["mbarrier.init.shared::cta.b64 [$0], 1;", NoneType, constraints="r",
                         has_side_effect=True](mbar_addr)
        inlined_assembly["fence.mbarrier_init.release.cluster;", NoneType, constraints="", has_side_effect=True]()
    _tc_before()
    barrier()
    _tc_after()
    var tmem = slot[unsafe_offset=0]

    if t == 0:                                       # a single thread issues the MMAs
        var idesc = UInt32(cfg[unsafe_offset=8])
        var a0, b0 = UInt32(Int(sa)), UInt32(Int(sb))
        for kk in range(K // 32):
            var ad = _desc(a0 + UInt32(kk * Int(cfg[unsafe_offset=9])), cfg[unsafe_offset=4], cfg[unsafe_offset=5])
            var bd = _desc(b0 + UInt32(kk * Int(cfg[unsafe_offset=10])), cfg[unsafe_offset=6], cfg[unsafe_offset=7])
            inlined_assembly[
                "{ .reg .pred p; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::i8 [$0], $1, $2, $3, p; }",
                NoneType, constraints="r,l,l,r,r", has_side_effect=True,
            ](tmem, ad, bd, idesc, UInt32(kk))
        inlined_assembly["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];", NoneType,
                         constraints="r", has_side_effect=True](mbar_addr)

    while True:                                      # every thread waits for the MMAs (phase 0)
        var done = inlined_assembly[
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [$1], 0; selp.u32 $0, 1, 0, p; }",
            UInt32, constraints="=r,r", has_side_effect=True,
        ](mbar_addr)
        if done != 0:
            break
    _tc_after()

    var w = t // 32                                  # warp w reads TMEM lanes 32w .. 32w + 31 = rows of D
    var row = tmem + (UInt32(32 * w) << 16)
    for j in range(N):                               # column j of this thread's row (x1 loads: simple, slow)
        var x = inlined_assembly["tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];", UInt32, constraints="=r,r",
                                 has_side_effect=True](row + UInt32(j))
        inlined_assembly["tcgen05.wait::ld.sync.aligned;", NoneType, constraints="", has_side_effect=True]()
        d[unsafe_offset=t * N + j] = Int32(x)

    _tc_before()
    barrier()
    _tc_after()
    if t < 32:
        inlined_assembly["tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 32;", NoneType, constraints="r",
                         has_side_effect=True](tmem)
