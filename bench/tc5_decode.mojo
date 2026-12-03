# Prototype Blackwell (sm_100a) int8 tensor-core decode for kushkash int4 pages: bench/tc5_decode.py.
# Correctness first: no TMA, no warp specialization, no pipelining across page groups.
#
# Shapes: D = 128, int4 pages (32 tokens), G = 4 q heads per kv head, seq_len % 128 == 0, split-K 1.
# grid (S, Hkv), block 128 threads (4 warps). A group = 4 pages = 128 tokens; per group:
#   QK  S[128 tok x 16] = Kc[128 tok x 128 d] . Q8[16 x 128 d]^T     tcgen05 kind::i8, s8 x s8, TMEM cols 0-15
#       row n of Q8 = (page p = n / 4, head g = n % 4): q_g * k_scale_p rounded to s8 with one scale per row,
#       so token t (page t / 32) uses columns 4p .. 4p + 3; score = (S * qs_n + q_g . k_bias_p) * sm
#   softmax per (page, head) on CUDA cores (warp w = page w of the group), p = exp(s - m_page)
#   PV  O[128 d x 16] = Vc^T[128 d x 128 tok] . P8[16 x 128 tok]^T   s8 x u8, TMEM cols 16-31
#       P8 row n = round(p_t * v_scale_t / ps_n) as u8 (zero outside page n / 4); o = O * ps_n + sum_t p_t v_bias_t
#   pages merged per head with an online softmax (running max / sum per thread, thread = output dim).
# These are the numerics of bench/tc_numerics.py mode i8 (passed on Qwen3-8B, L4, 2026-12-03).
# Shared-memory operands: canonical no-swizzle K-major layout, element (r, k) at
#   (r // 8) * 1024 + (k // 16) * 128 + (r % 8) * 16 + k % 16      (LBO 128, SBO 1024; checked by tc5_smoke)

from std.math import exp
from std.memory import stack_allocation
from std.sys import inlined_assembly, _RegisterPackType
from max.gpu import thread_idx, block_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp

comptime I8P = Pointer[Int8, MutAnyOrigin]
comptime I32P = Pointer[Int32, MutAnyOrigin]
comptime I64P = Pointer[Int64, MutAnyOrigin]
comptime D = 128
comptime G = 4
comptime P = 32
comptime DC = 64                                     # bytes per token row (int4)
comptime OFF_VQ = P * DC
comptime OFF_KS = 2 * P * DC
comptime OFF_KB = OFF_KS + 2 * D
comptime OFF_VS = OFF_KS + 4 * D
comptime OFF_VB = OFF_VS + 2 * P
comptime IDESC_QK = UInt32((2 << 4) | (1 << 7) | (1 << 10) | ((16 >> 3) << 17) | ((128 >> 4) << 24))
comptime IDESC_PV = UInt32((2 << 4) | (1 << 7) | (0 << 10) | ((16 >> 3) << 17) | ((128 >> 4) << 24))


@always_inline
def _pos(r: Int, k: Int) -> Int:
    return (r // 8) * 1024 + (k // 16) * 128 + (r % 8) * 16 + k % 16


@always_inline
def _pos_mn(m: Int, k: Int) -> Int:
    """MN-major canonical no-swizzle (8-bit): 16 bytes along M contiguous, 8 K rows of 16 B, K groups 128 B apart,
    M groups 2048 B apart (the reading MODE bit 2 tests; bit 4 swaps LBO / SBO in the descriptor)."""
    return (m // 16) * 2048 + (k // 8) * 128 + (k % 8) * 16 + m % 16


@always_inline
def _descx(addr: UInt32, lbo: Int, sbo: Int) -> UInt64:
    var d = UInt64((addr >> 4) & 0x3FFF)
    d |= UInt64((lbo >> 4) & 0x3FFF) << 16
    d |= UInt64((sbo >> 4) & 0x3FFF) << 32
    d |= UInt64(1) << 46
    return d


@always_inline
def _desc(addr: UInt32) -> UInt64:
    return _descx(addr, 128, 1024)


@always_inline
def _s8lo(w: UInt32) -> UInt32:
    """Low nibbles of 4 bytes -> 4 sign-extended s8 bytes: nibble ^ 8 = code + 8 (0..15), + 0x78 (no carry),
    ^ 0x80 = code mod 256."""
    return (((w & 0x0F0F0F0F) ^ 0x08080808) + 0x78787878) ^ 0x80808080


@always_inline
def _s8hi(w: UInt32) -> UInt32:
    return _s8lo(w >> 4)


@always_inline
def _asm0[s: StaticString]():
    inlined_assembly[s, NoneType, constraints="", has_side_effect=True]()


@always_inline
def _sync():
    """All threads: order tcgen05 work around a CTA barrier."""
    _asm0["tcgen05.fence::before_thread_sync;"]()
    barrier()
    _asm0["tcgen05.fence::after_thread_sync;"]()


@always_inline
def _mma4(tmem: UInt32, a0: UInt32, b0: UInt32, idesc: UInt32, a_lbo: Int = 128, a_sbo: Int = 1024,
          a_step: Int = 256):
    """Four K = 32 MMAs over K = 128 (one thread). B is K-major (LBO 128, SBO 1024, 256 B per K step)."""
    for kk in range(4):
        inlined_assembly[
            "{ .reg .pred p; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::i8 [$0], $1, $2, $3, p; }",
            NoneType, constraints="r,l,l,r,r", has_side_effect=True,
        ](tmem, _descx(a0 + UInt32(kk * a_step), a_lbo, a_sbo), _desc(b0 + UInt32(kk * 256)), idesc, UInt32(kk))


@always_inline
def _wait(mbar: UInt32, parity: UInt32):
    while True:
        var done = inlined_assembly[
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2; selp.u32 $0, 1, 0, p; }",
            UInt32, constraints="=r,r,r", has_side_effect=True,
        ](mbar, parity)
        if done != 0:
            break


@always_inline
def _ld(addr: UInt32) -> Int32:
    var x = inlined_assembly["tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];", UInt32, constraints="=r,r",
                             has_side_effect=True](addr)
    return Int32(x)


@always_inline
def _ldwait():
    _asm0["tcgen05.wait::ld.sync.aligned;"]()


@always_inline
def _wmax(x: Float32) -> Float32:
    var y = x
    comptime for i in range(5):
        y = max(y, warp.shuffle_xor(y, UInt32(16 >> i)))
    return y


@always_inline
def _wsum(x: Float32) -> Float32:
    var y = x
    comptime for i in range(5):
        y = y + warp.shuffle_xor(y, UInt32(16 >> i))
    return y


@always_inline
def _clk() -> Int64:
    return Int64(inlined_assembly["mov.u64 $0, %clock64;", UInt64, constraints="=l", has_side_effect=True]())


@always_inline
def _wred[N: Int, MAX: Bool](x: SIMD[DType.float32, N]) -> SIMD[DType.float32, N]:
    """N independent warp reductions, interleaved (one shuffle per value per step)."""
    var y = x
    comptime for i in range(5):
        var o = SIMD[DType.float32, N]()
        comptime for k in range(N):
            o[k] = warp.shuffle_xor(y[k], UInt32(16 >> i))
        comptime if MAX:
            y = max(y, o)
        else:
            y = y + o
    return y


@always_inline
def _ld4(addr: UInt32) -> SIMD[DType.int32, 4]:
    var r = inlined_assembly["tcgen05.ld.sync.aligned.32x32b.x4.b32 {$0,$1,$2,$3}, [$4];",
                             _RegisterPackType[UInt32, UInt32, UInt32, UInt32], constraints="=r,=r,=r,=r,r",
                             has_side_effect=True](addr)
    return SIMD[DType.int32, 4](Int32(r[0]), Int32(r[1]), Int32(r[2]), Int32(r[3]))


@always_inline
def _code(b: Int8, hi: Bool) -> Int8:
    return (b >> 4) if hi else ((b << 4) >> 4)


def tc5_decode[IN: DType, TALLY: Bool = False, MODE: Int = 0](
    q: Pointer[Scalar[IN], MutAnyOrigin], o_ptr: Pointer[Scalar[IN], MutAnyOrigin],
    cache: I8P, block_stride: Int32, head_stride: Int32,
    block_table: I32P, seq_lens: I32P, max_pages: Int32, hkv: Int32, sm: Float32, tally: I64P,
):
    """TALLY: lane 0 of each warp adds clock64 cycles per stage (0 stage operands, 1 Q8 rows, 2 QK, 3 softmax /
    P8, 4 PV, 5 merge incl. the closing barrier) over all groups into tally[((s * Hkv + h) * 4 + warp) * 6 + stage].
    MODE bits: 1 FASTK word loads + 2-op nibble unpack, word stores; 2 MNV: V staged token-major as an MN-major A
    operand (transpose bit), word stores, no byte transpose; 4 with 2: LBO / SBO swapped in V's descriptor (the
    other reading); 8 ISO_Q8: Q8 rows built once (group 0) and reused: timing only, output wrong; 16 ISO_MMA: no
    MMA issue / wait: timing only, output wrong; 32 Q8W, 64 LD16, 128 MRG, 256 SOFTILP, 512 SHARE (see their comptime lines)."""
    comptime FASTK = (MODE & 1) != 0
    comptime MNV = (MODE & 2) != 0
    comptime MNSWAP = (MODE & 4) != 0
    comptime ISOQ8 = (MODE & 8) != 0
    comptime ISOMMA = (MODE & 16) != 0
    comptime assert not MNV or FASTK, "MNV needs FASTK"
    comptime assert not MNSWAP or MNV, "MNSWAP needs MNV"
    comptime Q8W = (MODE & 32) != 0                  # Q8 rows per warp (warp = page), registers, no CTA barrier
    comptime LD16 = (MODE & 64) != 0                 # 16-byte global loads of the codes
    comptime MRG = (MODE & 128) != 0                 # x4 TMEM loads, group max first: 20 exp per thread, not 32
    comptime SOFTILP = (MODE & 256) != 0             # softmax: the 4 heads' reductions interleaved
    comptime assert not LD16 or FASTK, "LD16 needs FASTK"
    comptime SHARE = (MODE & 512) != 0               # V staged into K's buffer after QK: 16 KiB less shared memory
    comptime assert not SHARE or MNV, "SHARE needs MNV"
    comptime AVSZ = 16 if SHARE else 128 * 128
    var ak = stack_allocation[128 * 128, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var av_own = stack_allocation[AVSZ, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var av = ak if SHARE else av_own
    var bq = stack_allocation[16 * 128, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var bp = stack_allocation[16 * 128, Int8, address_space=AddressSpace.SHARED, alignment=128]()
    var red = stack_allocation[4 * 32, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var st = stack_allocation[4 * 16, Float32, address_space=AddressSpace.SHARED, alignment=16]()  # m, l, ps, vb
    var qsc = stack_allocation[2 * 16, Float32, address_space=AddressSpace.SHARED, alignment=16]()  # qs, qb
    var slot = stack_allocation[4, UInt32, address_space=AddressSpace.SHARED, alignment=16]()
    var mbar = stack_allocation[1, UInt64, address_space=AddressSpace.SHARED, alignment=8]()

    var s = Int(block_idx.x)
    var h = Int(block_idx.y)
    var H = Int(hkv)
    var t = Int(thread_idx.x)
    var w = t // 32
    var lane = t % 32
    var n_tok = Int(seq_lens[unsafe_offset=s])
    var bt = block_table.unsafe_offset(s * Int(max_pages))
    var mbar_addr = UInt32(Int(mbar))

    if t < 32:
        inlined_assembly["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], 32;", NoneType,
                         constraints="r", has_side_effect=True](UInt32(Int(slot)))
        _asm0["tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"]()
    if t == 0:
        inlined_assembly["mbarrier.init.shared::cta.b64 [$0], 1;", NoneType, constraints="r",
                         has_side_effect=True](mbar_addr)
        _asm0["fence.mbarrier_init.release.cluster;"]()
    _sync()
    var tmem = slot[unsafe_offset=0]
    var parity = UInt32(0)

    # this thread's q values (thread = dim d = t), in fp32
    # Q8W: this lane's q values for dims lane + 32 i, head g at [4 g + i]; per-row scale / bias dot in registers
    var ql = SIMD[DType.float32, 16]()
    var qs4 = SIMD[DType.float32, 4](1)
    var qb4 = SIMD[DType.float32, 4](0)
    comptime if Q8W:
        comptime for g in range(G):
            comptime for i in range(4):
                ql[4 * g + i] = Float32(q[unsafe_offset=((s * H + h) * G + g) * D + lane + 32 * i])
    var qd = stack_allocation[G, Float32]()
    comptime for g in range(G):
        qd[unsafe_offset=g] = Float32(q[unsafe_offset=((s * H + h) * G + g) * D + t])
    # running softmax state per head (identical in every thread) and this thread's output dim per head
    var M = stack_allocation[G, Float32]()
    var L = stack_allocation[G, Float32]()
    var acc = stack_allocation[G, Float32]()
    comptime for g in range(G):
        M[unsafe_offset=g] = Float32.MIN
        L[unsafe_offset=g] = 0
        acc[unsafe_offset=g] = 0

    var cyc = stack_allocation[6, Int64]()
    comptime for i in range(6):
        cyc[unsafe_offset=i] = 0
    var c0 = Int64(0)
    for g4 in range(n_tok // 128):
        comptime if TALLY:
            c0 = _clk()
        # ---- stage operands: thread t = token t of the group (page w, row lane) and dim t
        var blk = Int(bt[unsafe_offset=g4 * 4 + w])
        var rec = cache.unsafe_offset(blk * Int(block_stride) + h * Int(head_stride))
        var krow = rec.unsafe_offset(lane * DC)
        var vrow = rec.unsafe_offset(OFF_VQ + lane * DC)
        var vv = SIMD[DType.uint32, 16]()              # this token's V code words (SHARE stores them after QK)
        comptime if FASTK:
            var kw = krow.unsafe_bitcast[UInt32]()
            var vw = vrow.unsafe_bitcast[UInt32]()
            var akw = ak.bitcast[UInt32]()
            var avw = av.bitcast[UInt32]()
            var kv = SIMD[DType.uint32, 16]()
            comptime if LD16:                        # 4 x 16-byte loads per row, all issued before use
                comptime for j in range(4):
                    var a4 = kw.load[width=4, alignment=16](4 * j)
                    var b4 = vw.load[width=4, alignment=16](4 * j)
                    comptime for e in range(4):
                        kv[4 * j + e] = a4[e]
                        vv[4 * j + e] = b4[e]
            else:
                comptime for i in range(16):
                    kv[i] = kw[unsafe_offset=i]
                    vv[i] = vw[unsafe_offset=i]
            comptime for i in range(16):
                var a = kv[i]
                akw[unsafe_offset=_pos(t, 4 * i) // 4] = _s8lo(a)
                akw[unsafe_offset=_pos(t, 64 + 4 * i) // 4] = _s8hi(a)
                var b = vv[i]
                comptime if SHARE:
                    pass
                elif MNV:
                    avw[unsafe_offset=_pos_mn(4 * i, t) // 4] = _s8lo(b)
                    avw[unsafe_offset=_pos_mn(64 + 4 * i, t) // 4] = _s8hi(b)
                else:
                    var lo = _s8lo(b)
                    var hi = _s8hi(b)
                    comptime for k in range(4):
                        av[unsafe_offset=_pos(4 * i + k, t)] = (lo >> UInt32(8 * k)).cast[DType.uint8]().cast[
                            DType.int8]()
                        av[unsafe_offset=_pos(64 + 4 * i + k, t)] = (hi >> UInt32(8 * k)).cast[DType.uint8]().cast[
                            DType.int8]()
        else:
            for j in range(DC):
                var kb_ = krow[unsafe_offset=j]
                var vb_ = vrow[unsafe_offset=j]
                ak[unsafe_offset=_pos(t, j)] = _code(kb_, False)
                ak[unsafe_offset=_pos(t, j + 64)] = _code(kb_, True)
                av[unsafe_offset=_pos(j, t)] = _code(vb_, False)
                av[unsafe_offset=_pos(j + 64, t)] = _code(vb_, True)
        comptime if TALLY:
            var c1 = _clk()
            cyc[unsafe_offset=0] += c1 - c0
            c0 = c1
        # Q8 rows (page p, head g): this thread holds dim t of all 16 rows
        var do_q8 = True
        comptime if ISOQ8:
            do_q8 = g4 == 0                          # timing probe: Q8 rows from group 0 only
        comptime if Q8W:
            if do_q8:                                # warp w builds rows 4w .. 4w + 3 (its page), lane = 4 dims
                var ksp = rec.unsafe_offset(OFF_KS).unsafe_bitcast[Float16]()
                var kbp = rec.unsafe_offset(OFF_KB).unsafe_bitcast[Float16]()
                var ks4 = SIMD[DType.float32, 4]()
                var kb4 = SIMD[DType.float32, 4]()
                comptime for i in range(4):
                    ks4[i] = Float32(ksp[unsafe_offset=lane + 32 * i])
                    kb4[i] = Float32(kbp[unsafe_offset=lane + 32 * i])
                var xl = SIMD[DType.float32, 16]()
                var am = SIMD[DType.float32, 4](0)
                var bs = SIMD[DType.float32, 4](0)
                comptime for g in range(G):
                    comptime for i in range(4):
                        var xv = ql[4 * g + i] * ks4[i]
                        xl[4 * g + i] = xv
                        am[g] = max(am[g], abs(xv))
                        bs[g] = bs[g] + ql[4 * g + i] * kb4[i]
                am = _wred[4, True](am)
                qb4 = _wred[4, False](bs)
                qs4 = max(am, SIMD[DType.float32, 4](1e-30)) / 127
                comptime for g in range(G):
                    comptime for i in range(4):
                        var c = round(xl[4 * g + i] / qs4[g])
                        bq[unsafe_offset=_pos(4 * w + g, lane + 32 * i)] = Int8(
                            Int(max(min(c, Float32(127)), Float32(-127))))
        else:
            if do_q8:
                var x = stack_allocation[16, Float32]()
                var xb = stack_allocation[16, Float32]()
                for p in range(4):
                    var prec = cache.unsafe_offset(Int(bt[unsafe_offset=g4 * 4 + p]) * Int(block_stride) + h * Int(head_stride))
                    var ks = Float32(prec.unsafe_offset(OFF_KS).unsafe_bitcast[Float16]()[unsafe_offset=t])
                    var kb = Float32(prec.unsafe_offset(OFF_KB).unsafe_bitcast[Float16]()[unsafe_offset=t])
                    comptime for g in range(G):
                        x[unsafe_offset=p * 4 + g] = qd[unsafe_offset=g] * ks
                        xb[unsafe_offset=p * 4 + g] = qd[unsafe_offset=g] * kb
                for n in range(16):                          # row absmax and bias dot, across the 128 threads
                    var am = _wmax(abs(x[unsafe_offset=n]))
                    var bs = _wsum(xb[unsafe_offset=n])
                    if lane == 0:
                        red[unsafe_offset=w * 32 + n] = am
                        red[unsafe_offset=w * 32 + 16 + n] = bs
                barrier()
                if t < 16:
                    var am = max(max(red[unsafe_offset=t], red[unsafe_offset=32 + t]),
                                 max(red[unsafe_offset=64 + t], red[unsafe_offset=96 + t]))
                    var bs = (red[unsafe_offset=16 + t] + red[unsafe_offset=48 + t]) + (
                        red[unsafe_offset=80 + t] + red[unsafe_offset=112 + t])
                    qsc[unsafe_offset=t] = max(am, Float32(1e-30)) / 127
                    qsc[unsafe_offset=16 + t] = bs
                barrier()
                for n in range(16):
                    var c = round(x[unsafe_offset=n] / qsc[unsafe_offset=n])
                    bq[unsafe_offset=_pos(n, t)] = Int8(Int(max(min(c, Float32(127)), Float32(-127))))
        _asm0["fence.proxy.async.shared::cta;"]()
        _sync()

        comptime if TALLY:
            var c1 = _clk()
            cyc[unsafe_offset=1] += c1 - c0
            c0 = c1
        # ---- QK on the tensor cores
        comptime if not ISOMMA:
            if t == 0:
                _mma4(tmem, UInt32(Int(ak)), UInt32(Int(bq)), IDESC_QK)
                inlined_assembly["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
                                 NoneType, constraints="r", has_side_effect=True](mbar_addr)
            _wait(mbar_addr, parity)
            parity ^= 1
        _asm0["tcgen05.fence::after_thread_sync;"]()

        comptime if TALLY:
            var c1 = _clk()
            cyc[unsafe_offset=2] += c1 - c0
            c0 = c1
        # ---- softmax per (page w, head g); this thread = token t (row t of S, lane quarter w)
        var row = tmem + (UInt32(32 * w) << 16)
        var vs = Float32(rec.unsafe_offset(OFF_VS).unsafe_bitcast[Float16]()[unsafe_offset=lane])
        var vbt = Float32(rec.unsafe_offset(OFF_VB).unsafe_bitcast[Float16]()[unsafe_offset=lane])
        var pq = stack_allocation[G, UInt8]()
        comptime if SOFTILP:
            var s4 = _ld4(row + UInt32(4 * w))
            _ldwait()
            var qsv = qs4
            var qbv = qb4
            comptime if not Q8W:
                comptime for g in range(G):
                    qsv[g] = qsc[unsafe_offset=4 * w + g]
                    qbv[g] = qsc[unsafe_offset=16 + 4 * w + g]
            var sv = (s4.cast[DType.float32]() * qsv + qbv) * sm
            var m4 = _wred[4, True](sv)
            var pt = exp(sv - m4)
            var pv = pt * vs
            var r12 = SIMD[DType.float32, 8]()
            comptime for g in range(G):
                r12[g] = pt[g]
                r12[4 + g] = pt[g] * vbt
            var sums = _wred[8, False](r12)
            var pm = max(_wred[4, True](pv), SIMD[DType.float32, 4](1e-30))
            var ps4 = pm / 255
            comptime for g in range(G):
                pq[unsafe_offset=g] = UInt8(Int(min(round(pv[g] / ps4[g]), Float32(255))))
                if lane == 0:
                    var n = 4 * w + g
                    st[unsafe_offset=n] = m4[g]
                    st[unsafe_offset=16 + n] = sums[g]
                    st[unsafe_offset=32 + n] = ps4[g]
                    st[unsafe_offset=48 + n] = sums[4 + g]
        else:
            var sc = stack_allocation[G, Int32]()
            comptime for g in range(G):
                sc[unsafe_offset=g] = _ld(row + UInt32(4 * w + g))
            _ldwait()
            comptime for g in range(G):
                var n = 4 * w + g
                var qsn = qsc[unsafe_offset=n]
                var qbn = qsc[unsafe_offset=16 + n]
                comptime if Q8W:
                    qsn = qs4[g]
                    qbn = qb4[g]
                var sv = (Float32(sc[unsafe_offset=g]) * qsn + qbn) * sm
                var m = _wmax(sv)
                var pt = exp(sv - m)
                var lsum = _wsum(pt)
                var pv = pt * vs
                var pmax = max(_wmax(pv), Float32(1e-30))
                var ps = pmax / 255
                var bsum = _wsum(pt * vbt)
                pq[unsafe_offset=g] = UInt8(Int(min(round(pv / ps), Float32(255))))
                if lane == 0:
                    st[unsafe_offset=n] = m
                    st[unsafe_offset=16 + n] = lsum
                    st[unsafe_offset=32 + n] = ps
                    st[unsafe_offset=48 + n] = bsum
        for n in range(16):                          # column t of P8: this token's page rows, zero elsewhere
            var v = UInt8(0)
            if n // 4 == w:
                v = pq[unsafe_offset=n % 4]
            bp[unsafe_offset=_pos(n, t)] = Int8(v)
        comptime if SHARE:                           # QK has finished reading ak (mbarrier above): V goes there
            var avw2 = ak.bitcast[UInt32]()
            comptime for i in range(16):
                avw2[unsafe_offset=_pos_mn(4 * i, t) // 4] = _s8lo(vv[i])
                avw2[unsafe_offset=_pos_mn(64 + 4 * i, t) // 4] = _s8hi(vv[i])
        _asm0["fence.proxy.async.shared::cta;"]()
        _sync()

        comptime if TALLY:
            var c1 = _clk()
            cyc[unsafe_offset=3] += c1 - c0
            c0 = c1
        # ---- PV on the tensor cores
        comptime if not ISOMMA:
            if t == 0:
                comptime if MNV:                         # A = V token-major = MN-major (transpose bit 15)
                    comptime lbo = 2048 if MNSWAP else 128
                    comptime sbo = 128 if MNSWAP else 2048
                    _mma4(tmem + 16, UInt32(Int(av)), UInt32(Int(bp)), IDESC_PV | UInt32(1 << 15), lbo, sbo, 512)
                else:
                    _mma4(tmem + 16, UInt32(Int(av)), UInt32(Int(bp)), IDESC_PV)
                inlined_assembly["tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
                                 NoneType, constraints="r", has_side_effect=True](mbar_addr)
            _wait(mbar_addr, parity)
            parity ^= 1
        _asm0["tcgen05.fence::after_thread_sync;"]()

        comptime if TALLY:
            var c1 = _clk()
            cyc[unsafe_offset=4] += c1 - c0
            c0 = c1
        # ---- merge the 4 pages into the running output (thread t = output dim t)
        var orow = tmem + (UInt32(32 * w) << 16) + 16
        comptime if MRG:
            var o0 = _ld4(orow)
            var o1 = _ld4(orow + 4)
            var o2 = _ld4(orow + 8)
            var o3 = _ld4(orow + 12)
            _ldwait()
            var oc = [o0, o1, o2, o3]                # oc[p][g] = column 4 p + g
            comptime for g in range(G):
                var mg = max(max(st[unsafe_offset=g], st[unsafe_offset=4 + g]),
                             max(st[unsafe_offset=8 + g], st[unsafe_offset=12 + g]))
                var mn = max(M[unsafe_offset=g], mg)
                var a = exp(M[unsafe_offset=g] - mn)
                var accg = acc[unsafe_offset=g] * a
                var lg = L[unsafe_offset=g] * a
                comptime for p in range(4):
                    comptime n = 4 * p + g
                    var b = exp(st[unsafe_offset=n] - mn)
                    accg += (Float32(oc[p][g]) * st[unsafe_offset=32 + n] + st[unsafe_offset=48 + n]) * b
                    lg += st[unsafe_offset=16 + n] * b
                acc[unsafe_offset=g] = accg
                L[unsafe_offset=g] = lg
                M[unsafe_offset=g] = mn
        else:
            var oi = stack_allocation[16, Int32]()
            for n in range(16):
                oi[unsafe_offset=n] = _ld(orow + UInt32(n))
            _ldwait()
            comptime for g in range(G):
                for p in range(4):
                    var n = 4 * p + g
                    var mp = st[unsafe_offset=n]
                    var mn = max(M[unsafe_offset=g], mp)
                    var a = exp(M[unsafe_offset=g] - mn)
                    var b = exp(mp - mn)
                    var op = Float32(oi[unsafe_offset=n]) * st[unsafe_offset=32 + n] + st[unsafe_offset=48 + n]
                    acc[unsafe_offset=g] = acc[unsafe_offset=g] * a + op * b
                    L[unsafe_offset=g] = L[unsafe_offset=g] * a + st[unsafe_offset=16 + n] * b
                    M[unsafe_offset=g] = mn
        _sync()                                      # S / O / shared operands are rewritten by the next group
        comptime if TALLY:
            cyc[unsafe_offset=5] += _clk() - c0

    comptime for g in range(G):
        var l = L[unsafe_offset=g]
        var v = acc[unsafe_offset=g] / l if l > 0 else Float32(0)
        o_ptr[unsafe_offset=((s * H + h) * G + g) * D + t] = v.cast[IN]()
    comptime if TALLY:
        if lane == 0:
            comptime for i in range(6):
                tally[unsafe_offset=((s * H + h) * 4 + w) * 6 + i] = cyc[unsafe_offset=i]
    _sync()
    if t < 32:
        inlined_assembly["tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, 32;", NoneType, constraints="r",
                         has_side_effect=True](tmem)
