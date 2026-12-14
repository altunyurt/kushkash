# kushkash GPU kernels (NVIDIA sm_75+; tensor-core decode needs sm_80+).
# Cache format and page-record layout: kush/quant.mojo. All kernels work on one layer.
#
# Buffers (the host owns page allocation; vLLM's block tables plug in directly):
#   cache       bytes: record of (block b, kv head h) at cache + b*block_stride + h*head_stride
#   tail_k      IN [slots][Hkv][P][D]   K of the page being filled, exact; sequence s uses slot
#               tail_idx[s]. Its V rows are already final in the page's record (per-token codes).
#   block_table int32 [S][max_pages]    seq_lens int32 [S]
#   q, out      IN [S][Hkv*G][D]   (q head = kv_head*G + g)        IN = fp16 | bf16 | fp32
#
# Kernels
#   kush_append     one new token per sequence (decode step); quantizes a page when it fills
#   kush_write      ragged multi-token writes (prefill / chunked prefill / mixed batches):
#                   one job per (sequence, page); mode 0 quantizes completed pages, mode 1
#                   stashes the unfinished page in the tail (two launches: no tail races)
#   kush_decode_tc  fused paged decode attention on tensor cores (D % 128 == 0, G <= 8, sm_80+)
#   kush_decode     same contract on CUDA cores (any D in {64,128,256}, any G, sm_75+)
#   kush_combine    merges split-K partials (when n_splits > 1)
#
# Dequantization is never materialized in global memory: K scales are folded into Q per
# page, K biases cost one dot per page, V scales fold into the softmax weights, V biases
# into one scalar per head. Codes become floats with prmt (byte under an exponent) + one
# add, instead of int->float conversion instructions.

from std.math import exp
from std.memory import stack_allocation, bitcast
from std.sys import inlined_assembly, size_of
from max.gpu import thread_idx, block_idx, barrier, syncwarp
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_group, load, CacheOperation
from max.gpu.primitives import warp
from max.gpu.compute.mma import mma, ld_matrix
from kush.quant import PAGE, row_bytes, qparams, qcode, pack4, off_vq, off_ks, off_kb, off_vs, off_vb, fwht_scale

comptime F32P = Pointer[Float32, MutAnyOrigin]
comptime I8P = Pointer[Int8, MutAnyOrigin]
comptime I32P = Pointer[Int32, MutAnyOrigin]
comptime SF32P = Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED]
comptime LF32P = Pointer[Float32, MutUntrackedOrigin]
comptime WARP = 32
comptime P = PAGE

comptime XOR8 = UInt32(0x80808080)     # signed int8 code -> unsigned (c + 128)
comptime XOR4 = UInt32(0x08080808)     # masked nibble (two's complement) -> unsigned (c + 8)
comptime XOR88 = UInt32(0x88888888)    # signed int4 code byte -> offset binary (c + 8) per nibble
comptime NIB = UInt32(0x0F0F0F0F)
comptime H64 = UInt32(0x64646464)


# ------------------------------------------------------------------ rotation
@always_inline
def _mul_rn(a: Float32, b: Float32) -> Float32:
    """a * b rounded once, as its own instruction: inline PTX is opaque to LLVM and `.rn` keeps ptxas
    from contracting it into an FMA with the caller's next add (kush/quant.mojo: rotation)."""
    return inlined_assembly["mul.rn.f32 $0, $1, $2;", Float32, constraints="=f,f,f"](a, b)


@always_inline
def _fwht_warp[D: Int](x: SIMD[DType.float32, D // WARP], lane: Int) -> SIMD[DType.float32, D // WARP]:
    """Walsh-Hadamard transform of one row held by a warp: lane holds x[i] = row[lane + i*32]
    (the layout of _quantize_v_row). Canonical order (kush/quant.mojo), bit-identical to the CPU:
    strides 1..16 cross lanes (shuffle_xor), strides 32..D/2 stay in a lane's registers."""
    comptime R = D // WARP
    var y = x
    comptime for k in range(5):                               # h = 1, 2, 4, 8, 16: partner lane ^ h
        comptime h = 1 << k
        var upper = (lane & h) != 0
        comptime for i in range(R):
            var other = warp.shuffle_xor(y[i], UInt32(h))
            y[i] = other - y[i] if upper else y[i] + other    # upper: a - b with a = partner
    comptime if R >= 2:                                       # h = 32: register bit 0
        comptime for i in range(0, R, 2):
            var a = y[i]
            var b = y[i + 1]
            y[i] = a + b
            y[i + 1] = a - b
    comptime if R >= 4:                                       # h = 64: register bit 1
        comptime for i in range(R):
            comptime if i & 2 == 0:
                var a = y[i]
                var b = y[i + 2]
                y[i] = a + b
                y[i + 2] = a - b
    comptime if R >= 8:                                       # h = 128: register bit 2
        comptime for i in range(R):
            comptime if i & 4 == 0:
                var a = y[i]
                var b = y[i + 4]
                y[i] = a + b
                y[i + 4] = a - b
    comptime sc = fwht_scale[D]()
    comptime for i in range(R):
        y[i] = _mul_rn(y[i], sc)
    return y


def kush_fwht[D: Int, IN: DType](
    x: Pointer[Scalar[IN], MutAnyOrigin], y: Pointer[Scalar[IN], MutAnyOrigin], x_stride: Int32,
    y_stride: Int32, rows: Int32,
):
    """grid (ceil(rows / 4)), block 128: one warp per row. y[r] = rotated x[r] (D values per row,
    row strides in elements; y may alias x). Tests and a stand-alone rotation for rows the
    attention kernels do not rotate themselves."""
    var lane = Int(thread_idx.x) % WARP
    var r = Int(block_idx.x) * 4 + Int(thread_idx.x) // WARP
    if r >= Int(rows):
        return
    comptime R = D // WARP
    var v = SIMD[DType.float32, R]()
    comptime for i in range(R):
        v[i] = Float32(x[unsafe_offset=r * Int(x_stride) + lane + i * WARP])
    v = _fwht_warp[D](v, lane)
    comptime for i in range(R):
        y[unsafe_offset=r * Int(y_stride) + lane + i * WARP] = v[i].cast[IN]()


# ------------------------------------------------------------------ write path
@always_inline
def _rec(cache: I8P, blk: Int, h: Int, block_stride: Int32, head_stride: Int32) -> I8P:
    return cache.unsafe_offset(blk * Int(block_stride) + h * Int(head_stride))


@always_inline
def _quantize_k_page[D: Int, BITS: Int, IN: DType](
    ka: Pointer[Scalar[IN], MutAnyOrigin], stride_a: Int,
    kb_src: Pointer[Scalar[IN], MutAnyOrigin], skb: Int, split: Int, rec: I8P,
):
    """K of one page by a block of D threads (thread d = channel d, per-channel range over the
    page). Token row t < split comes from ka + t*stride_a (the tail), the rest from
    kb_src + (t - split)*skb (new tokens)."""
    comptime DC = row_bytes[D, BITS]()
    var kc = rec
    var ksp = rec.unsafe_offset(off_ks[D, BITS]()).unsafe_bitcast[Float16]()
    var kbp = rec.unsafe_offset(off_kb[D, BITS]()).unsafe_bitcast[Float16]()
    var stage_k = stack_allocation[P * D, Int8, address_space=AddressSpace.SHARED]()
    var d = Int(thread_idx.x)

    @always_inline
    def kx(t: Int) {var ka, var kb_src, var split, var stride_a, var skb, var d} -> Float32:
        return Float32(ka[unsafe_offset=t * stride_a + d]) if t < split else Float32(kb_src[unsafe_offset=(t - split) * skb + d])

    var mn = Float32.MAX
    var mx = Float32.MIN
    for t in range(P):
        var x = kx(t)
        mn = min(mn, x)
        mx = max(mx, x)
    var kp = qparams[BITS](mn, mx)
    ksp[unsafe_offset=d] = kp[0].cast[DType.float16]()
    kbp[unsafe_offset=d] = kp[1].cast[DType.float16]()
    for t in range(P):
        var c = qcode[BITS](kx(t), kp[1], kp[2])
        comptime if BITS == 8:
            kc[unsafe_offset=t * DC + d] = c
        else:
            stage_k[unsafe_offset=t * D + d] = c
    comptime if BITS == 4:
        barrier()
        if d < D // 2:
            for t in range(P):
                kc[unsafe_offset=t * DC + d] = pack4(stage_k[unsafe_offset=t * D + d], stage_k[unsafe_offset=t * D + d + D // 2])
    barrier()                                     # sources / staging are reused by the next call


@always_inline
def _quantize_v_row[D: Int, BITS: Int, IN: DType](src: Pointer[Scalar[IN], MutAnyOrigin], rec: I8P, t: Int,
                                                  lane: Int):
    """One warp: V token row src[0:D] -> row t of a record. V ranges are per token, so this is
    the row's final encoding (bit-identical to quantizing the whole page at once)."""
    comptime DC = row_bytes[D, BITS]()
    comptime R = D // WARP
    var x = stack_allocation[R, Float32]()            # R = D/32 values per lane (registers)
    var mn = Float32.MAX
    var mx = Float32.MIN
    comptime for i in range(R):
        x[unsafe_offset=i] = Float32(src[unsafe_offset=lane + i * WARP])
        mn = min(mn, x[unsafe_offset=i])
        mx = max(mx, x[unsafe_offset=i])
    var vp = qparams[BITS](warp.min(mn), warp.max(mx))
    if lane == 0:
        rec.unsafe_offset(off_vs[D, BITS]()).unsafe_bitcast[Float16]()[unsafe_offset=t] = vp[0].cast[DType.float16]()
        rec.unsafe_offset(off_vb[D, BITS]()).unsafe_bitcast[Float16]()[unsafe_offset=t] = vp[1].cast[DType.float16]()
    var vc = rec.unsafe_offset(off_vq[D, BITS]() + t * DC)
    comptime if BITS == 8:
        comptime for i in range(R):
            vc[unsafe_offset=lane + i * WARP] = qcode[BITS](x[unsafe_offset=i], vp[1], vp[2])
    else:
        comptime for i in range(R // 2):          # byte j = dim j | dim j + D/2 (= x[i + R/2])
            vc[unsafe_offset=lane + i * WARP] = pack4(qcode[BITS](x[unsafe_offset=i], vp[1], vp[2]),
                                                      qcode[BITS](x[unsafe_offset=i + R // 2], vp[1], vp[2]))


@always_inline
def _vdeq[D: Int, BITS: Int](rec: I8P, t: Int, c: Int) -> Float32:
    """Dequantized V[t, c] of a record (reads one code + the token's scale / bias)."""
    comptime DC = row_bytes[D, BITS]()
    var row = rec.unsafe_offset(off_vq[D, BITS]() + t * DC)
    var code: Int8
    comptime if BITS == 8:
        code = row[unsafe_offset=c]
    else:
        var byte = row[unsafe_offset=c % (D // 2)]
        code = (byte << 4) >> 4 if c < D // 2 else byte >> 4
    var vs = Float32(rec.unsafe_offset(off_vs[D, BITS]()).unsafe_bitcast[Float16]()[unsafe_offset=t])
    var vb = Float32(rec.unsafe_offset(off_vb[D, BITS]()).unsafe_bitcast[Float16]()[unsafe_offset=t])
    return Float32(code) * vs + vb


def kush_append[D: Int, BITS: Int, IN: DType](
    k_new: Pointer[Scalar[IN], MutAnyOrigin], v_new: Pointer[Scalar[IN], MutAnyOrigin], k_stride: Int32,
    v_stride: Int32, seq_lens: I32P, pos_offset: Int32, advance: Int32, tail_idx: I32P,
    cache: I8P, block_stride: Int32, head_stride: Int32, tail_k: Pointer[Scalar[IN], MutAnyOrigin],
    block_table: I32P, max_pages: Int32, hkv: Int32,
):
    """grid (S), block D. One token per sequence s (row s of k_new/v_new; row strides may
    differ, head h at +h*D) at position seq_lens[s] + pos_offset (HF: 0, then seq_lens += 1
    if advance; vLLM: -1, seq_lens already counts the token). Negative positions (padding
    rows) are skipped. K goes to the exact tail and is quantized when the page fills; V goes
    straight into its record row. The token's page must be in block_table."""
    var s = Int(block_idx.x)
    var H = Int(hkv)
    var d = Int(thread_idx.x)
    var pos = Int(seq_lens[unsafe_offset=s]) + Int(pos_offset)
    if pos < 0:
        return
    var slot = pos % P
    var tb = Int(tail_idx[unsafe_offset=s]) * H * P * D
    var blk = Int(block_table[unsafe_offset=s * Int(max_pages) + pos // P])
    for h in range(H):
        tail_k[unsafe_offset=tb + (h * P + slot) * D + d] = k_new[unsafe_offset=s * Int(k_stride) + h * D + d]
    for h in range(d // WARP, H, D // WARP):
        _quantize_v_row[D, BITS, IN](v_new.unsafe_offset(s * Int(v_stride) + h * D),
                                     _rec(cache, blk, h, block_stride, head_stride), slot, d % WARP)
    barrier()
    if slot == P - 1:
        for h in range(H):
            var t0 = tail_k.unsafe_offset(tb + h * P * D)
            _quantize_k_page[D, BITS, IN](t0, D, t0, D, P, _rec(cache, blk, h, block_stride, head_stride))
    if advance != 0 and d == 0:
        seq_lens[unsafe_offset=s] = Int32(pos + 1)


def kush_write[D: Int, BITS: Int, IN: DType](
    k_new: Pointer[Scalar[IN], MutAnyOrigin], v_new: Pointer[Scalar[IN], MutAnyOrigin], k_stride: Int32,
    v_stride: Int32, query_start_loc: I32P, seq_lens: I32P, tail_idx: I32P, job_seq: I32P, job_page: I32P,
    mode: Int32, cache: I8P, block_stride: Int32, head_stride: Int32, tail_k: Pointer[Scalar[IN], MutAnyOrigin],
    block_table: I32P, max_pages: Int32, hkv: Int32,
):
    """grid (num_jobs, Hkv), block D. Sequence s owns new-token rows [qsl[s], qsl[s+1]) at
    positions [ctx, seq_lens[s]) with ctx = seq_lens[s] - its row count. Job j covers logical
    page job_page[j] of job_seq[j]. mode 0: write the page's new V rows; if the page is
    complete, quantize its K (older tokens from the tail, newer from the new rows). mode 1:
    if it is not, copy its new K rows into the tail. Launch mode 0 for all jobs, then mode 1."""
    var j = Int(block_idx.x)
    var h = Int(block_idx.y)
    var H = Int(hkv)
    var d = Int(thread_idx.x)
    var s = Int(job_seq[unsafe_offset=j])
    var ps = Int(job_page[unsafe_offset=j]) * P
    var q0 = Int(query_start_loc[unsafe_offset=s])
    var total = Int(seq_lens[unsafe_offset=s])
    var ctx = total - (Int(query_start_loc[unsafe_offset=s + 1]) - q0)
    var tb = (Int(tail_idx[unsafe_offset=s]) * H + h) * P * D
    var ks = Int(k_stride)
    var vs = Int(v_stride)
    if mode == 0:
        var rec = _rec(cache, Int(block_table[unsafe_offset=s * Int(max_pages) + ps // P]), h, block_stride, head_stride)
        for t in range(max(ps, ctx) + d // WARP, min(ps + P, total), D // WARP):
            _quantize_v_row[D, BITS, IN](v_new.unsafe_offset((q0 + t - ctx) * vs + h * D), rec, t - ps, d % WARP)
        if ps + P <= total:
            var split = max(0, min(P, ctx - ps))
            _quantize_k_page[D, BITS, IN](tail_k.unsafe_offset(tb), D,
                                          k_new.unsafe_offset((q0 + ps + split - ctx) * ks + h * D), ks, split, rec)
    else:
        if ps + P <= total:
            return
        for t in range(max(ps, ctx), total):
            tail_k[unsafe_offset=tb + (t - ps) * D + d] = k_new[unsafe_offset=(q0 + t - ctx) * ks + h * D + d]


# ------------------------------------------------------------------ unpack (prefill with history)
@always_inline
def _codes_row[D: Int, BITS: Int](row: I8P, lane: Int) -> SIMD[DType.float32, D // WARP]:
    """Codes of one page row for the lane's dims lane + 32*i, as fp32 (exact). int4: byte j holds dim j
    (low nibble) and dim j + D/2 (high), so a lane's first R/2 bytes give all R codes."""
    comptime R = D // WARP
    var c = SIMD[DType.float32, R]()
    comptime if BITS == 8:
        comptime for i in range(R):
            c[i] = Float32(row[unsafe_offset=lane + i * WARP])
    else:
        comptime for i in range(R // 2):
            var byte = row[unsafe_offset=lane + i * WARP]
            c[i] = Float32((byte << 4) >> 4)
            c[i + R // 2] = Float32(byte >> 4)
    return c


@always_inline
def _store_row[D: Int, IN: DType](dst: Pointer[Scalar[IN], MutAnyOrigin], x: SIMD[DType.float32, D // WARP], lane: Int):
    comptime for i in range(D // WARP):
        dst[unsafe_offset=lane + i * WARP] = x[i].cast[IN]()


def kush_unpack[D: Int, BITS: Int, IN: DType](
    cache: I8P, block_stride: Int32, head_stride: Int32, hkv: Int32,
    page_blk: I32P, page_dst: I32P, n_pages: Int32,
    tail_blk: I32P, tail_info: I32P, n_tail: Int32, tail_k: Pointer[Scalar[IN], MutAnyOrigin],
    k_new: Pointer[Scalar[IN], MutAnyOrigin], v_new: Pointer[Scalar[IN], MutAnyOrigin], k_stride: Int32,
    v_stride: Int32, new_dst: I32P, n_new: Int32,
    kp: Pointer[Scalar[IN], MutAnyOrigin], vp: Pointer[Scalar[IN], MutAnyOrigin], rot: Int32,
):
    """Builds a packed-prefill group's keys and values in kp / vp ([rows][Hkv][D], IN) in one launch.
    grid (n_pages + n_tail + ceil(n_new / 32), Hkv), block 128 (4 warps; a warp does one token row at a time,
    lane holding dims lane + 32*i). Block x:
      < n_pages            full history page: record of block page_blk[x] -> rows page_dst[x] + t, t < 32
      < n_pages + n_tail   partial page i: tail_info[3i..3i+2] = (first row, tokens n, tail slot); K rows from
                           the exact tail (slot), V rows from the record of block tail_blk[i]
      else                 32 rows of the new chunk: row j of k_new / v_new (row strides) -> row new_dst[j]
    Dequantization is fma(code, scale, bias) in fp32 (scales and biases are fp16, exact in fp32), rounded once
    to IN. rot != 0: history (pages and tail) is rotated back with the canonical Walsh-Hadamard transform
    before rounding; new rows are copied as they are. Same arithmetic as the CPU _unpack: bit-identical."""
    comptime R = D // WARP
    comptime DC = row_bytes[D, BITS]()
    var b = Int(block_idx.x)
    var h = Int(block_idx.y)
    var H = Int(hkv)
    var w = Int(thread_idx.x) // WARP
    var lane = Int(thread_idx.x) % WARP
    var np = Int(n_pages)
    var nt = Int(n_tail)
    var rs = H * D                                         # row stride of kp / vp
    if b < np + nt:
        var page = b < np
        var i = b - np
        var rec = _rec(cache, Int(page_blk[unsafe_offset=b]) if page else Int(tail_blk[unsafe_offset=i]), h,
                       block_stride, head_stride)
        var dst0 = Int(page_dst[unsafe_offset=b]) if page else Int(tail_info[unsafe_offset=3 * i])
        var n = P if page else Int(tail_info[unsafe_offset=3 * i + 1])
        var vsp = rec.unsafe_offset(off_vs[D, BITS]()).unsafe_bitcast[Float16]()
        var vbp = rec.unsafe_offset(off_vb[D, BITS]()).unsafe_bitcast[Float16]()
        var ks = SIMD[DType.float32, R]()
        var kb = SIMD[DType.float32, R]()
        if page:                                           # per-channel K scale / bias: once per block
            var ksp = rec.unsafe_offset(off_ks[D, BITS]()).unsafe_bitcast[Float16]()
            var kbp = rec.unsafe_offset(off_kb[D, BITS]()).unsafe_bitcast[Float16]()
            comptime for j in range(R):
                ks[j] = Float32(ksp[unsafe_offset=lane + j * WARP])
                kb[j] = Float32(kbp[unsafe_offset=lane + j * WARP])
        var tk = 0
        if not page:
            tk = (Int(tail_info[unsafe_offset=3 * i + 2]) * H + h) * P * D
        for t in range(w, n, 4):
            var kx: SIMD[DType.float32, R]
            if page:
                kx = _codes_row[D, BITS](rec.unsafe_offset(t * DC), lane).fma(ks, kb)
            else:
                kx = SIMD[DType.float32, R]()
                comptime for j in range(R):
                    kx[j] = Float32(tail_k[unsafe_offset=tk + t * D + lane + j * WARP])
            var vx = _codes_row[D, BITS](rec.unsafe_offset(off_vq[D, BITS]() + t * DC), lane).fma(
                SIMD[DType.float32, R](Float32(vsp[unsafe_offset=t])), SIMD[DType.float32, R](Float32(vbp[unsafe_offset=t])))
            if rot != 0:
                kx = _fwht_warp[D](kx, lane)
                vx = _fwht_warp[D](vx, lane)
            var o = (dst0 + t) * rs + h * D
            _store_row[D, IN](kp.unsafe_offset(o), kx, lane)
            _store_row[D, IN](vp.unsafe_offset(o), vx, lane)
    else:
        var j0 = (b - np - nt) * P
        for t in range(w, P, 4):
            var j = j0 + t
            if j < Int(n_new):
                var o = Int(new_dst[unsafe_offset=j]) * rs + h * D
                comptime for c in range(R):
                    kp[unsafe_offset=o + lane + c * WARP] = k_new[unsafe_offset=j * Int(k_stride) + h * D + lane + c * WARP]
                    vp[unsafe_offset=o + lane + c * WARP] = v_new[unsafe_offset=j * Int(v_stride) + h * D + lane + c * WARP]


# ------------------------------------------------------------------ shared decode helpers
@always_inline
def _byte_f32[k: Int](w: UInt32) -> Float32:
    """Unsigned byte k of w -> fp32 exactly: prmt puts it under exponent 0x4B (2^23 + u).
    A float with bits 0x4B000000 | u is exactly 2^23 + u (exponent 23, and u < 2^23 is exact in the
    mantissa), so one subtract of 2^23 turns the byte into the integer as a float without an
    int->float conversion. 4 bytes per word, one prmt each."""
    comptime sel = UInt32(k | (4 << 4) | (5 << 8) | (7 << 12))
    var bits = inlined_assembly["prmt.b32 $0, $1, $2, $3;", UInt32, constraints="=r,r,r,r"](
        w, UInt32(0x4B000000), sel)
    return bitcast[DType.float32](bits) - Float32(8388608.0)


@always_inline
def _w2f(w: UInt32) -> SIMD[DType.float32, 4]:
    var r = SIMD[DType.float32, 4]()
    comptime for k in range(4):
        r[k] = _byte_f32[k](w)
    return r


@always_inline
def _w_to_h4[HALF: Int](w: UInt32) -> SIMD[DType.float16, 4]:
    """4 unsigned code bytes (u = c + HALF) -> signed codes c as fp16, exact (2 values / op).
    The same trick as _byte_f32 in fp16: prmt moves a byte under fp16's exponent for 1024 (0x64),
    then subtracting 1024 + HALF undoes both the exponent bias and the code offset in one add."""
    var lo = inlined_assembly["prmt.b32 $0, $1, $2, $3;", UInt32, constraints="=r,r,r,r"](w, H64, UInt32(0x4140))
    var hi = inlined_assembly["prmt.b32 $0, $1, $2, $3;", UInt32, constraints="=r,r,r,r"](w, H64, UInt32(0x4342))
    var off = SIMD[DType.float16, 2](Float16(1024 + HALF))
    return (bitcast[DType.float16, 2](lo) - off).join(bitcast[DType.float16, 2](hi) - off)


@always_inline
def _clk() -> UInt64:
    return inlined_assembly["mov.u64 $0, %clock64;", UInt64, constraints="=l", has_side_effect=True]()


@always_inline
def _tick[CL: Bool, K: Int](mut tacc: SIMD[DType.uint64, 8], mut t0: UInt64):
    """decode_probe MODE 20 / 21: add the SM cycles since t0 to stage K of this warp's tally."""
    comptime if CL:
        var t1 = _clk()
        tacc[K] += t1 - t0
        t0 = t1


@always_inline
def _nib[SHIFT: Int](w: UInt32) -> UInt32:
    """Nibbles at bit SHIFT of each byte, two's complement -> unsigned (c + 8): ((w >> SHIFT) & 0x0F0F0F0F) ^
    0x08080808 as one LOP3 (lut 0x6A = (a & b) ^ c); written out, the compiler emits an AND and an XOR."""
    var x = w >> UInt32(SHIFT) if SHIFT else w
    return inlined_assembly["lop3.b32 $0, $1, $2, $3, 0x6A;", UInt32, constraints="=r,r,r,r"](x, NIB, XOR4)


@always_inline
def _split_range(full: Int, n_splits: Int, z: Int) -> Tuple[Int, Int]:
    """[start, end) in pages for split z: ceil(full / n_splits) pages each. A split can come out
    empty (more splits than pages), which the callers handle as a no-op."""
    var pps = (full + n_splits - 1) // n_splits
    var start = min(full, z * pps)
    return (start, min(full, start + pps))


@always_inline
def _load_q[D: Int, G: Int, NW: Int, IN: DType](
    q: Pointer[Scalar[IN], MutAnyOrigin], qbase: Int, sm: Float32, qsm: SF32P,
):
    """q * softmax scale into shared memory, once per block; the per-page K scale is then folded into
    this shared copy instead of re-scaling q from global memory for every page."""
    for i in range(Int(thread_idx.x), G * D, NW * WARP):
        qsm[unsafe_offset=i] = Float32(q[unsafe_offset=qbase + i]) * sm
    barrier()


@always_inline
def _merge_store[D: Int, G: Int, NW: Int, IN: DType](
    c_acc: SF32P, c_m: SF32P, c_l: SF32P,
    o_ptr: Pointer[Scalar[IN], MutAnyOrigin], part_ml: F32P, part_o: F32P,
    qbase: Int, pbase: Int, n_splits: Int,
):
    """Merge the NW warps' (m, l, unnormalized O) of this block (after a barrier). One split:
    write the normalized output. Else write (M, L, O) of this split for kush_combine."""
    for idx in range(Int(thread_idx.x), G * D, NW * WARP):
        var g = idx // D
        var M = Float32.MIN
        comptime for w in range(NW):
            M = max(M, c_m[unsafe_offset=w * G + g])
        var L = Float32(0)
        var o = Float32(0)
        if M > Float32.MIN:                      # else: no tokens in this split
            comptime for w in range(NW):
                var mw = c_m[unsafe_offset=w * G + g]
                if mw > Float32.MIN:
                    var f = exp(mw - M)
                    L += c_l[unsafe_offset=w * G + g] * f
                    o += f * c_acc[unsafe_offset=(w * G + g) * D + idx % D]
        if n_splits == 1:
            o_ptr[unsafe_offset=qbase + idx] = (o / L if L > 0 else Float32(0)).cast[IN]()
        else:
            part_o[unsafe_offset=(pbase + g) * D + idx % D] = o
            if idx % D == 0:
                part_ml[unsafe_offset=(pbase + g) * 2] = M
                part_ml[unsafe_offset=(pbase + g) * 2 + 1] = L


def kush_combine[D: Int, G: Int, IN: DType](
    o_ptr: Pointer[Scalar[IN], MutAnyOrigin], part_ml: F32P, part_o: F32P, n_splits: Int32, hkv: Int32,
):
    """grid (S, Hkv), block 256: merge split-K partials into the normalized output."""
    var s = Int(block_idx.x)
    var h = Int(block_idx.y)
    var H = Int(hkv)
    var NS = Int(n_splits)
    for idx in range(Int(thread_idx.x), G * D, 256):
        var g = idx // D
        var M = Float32.MIN
        for z in range(NS):
            M = max(M, part_ml[unsafe_offset=(((s * H + h) * NS + z) * G + g) * 2])
        var L = Float32(0)
        var o = Float32(0)
        for z in range(NS):
            var pb = ((s * H + h) * NS + z) * G + g
            var mz = part_ml[unsafe_offset=pb * 2]
            if mz > Float32.MIN:
                var f = exp(mz - M)
                L += part_ml[unsafe_offset=pb * 2 + 1] * f
                o += f * part_o[unsafe_offset=pb * D + idx % D]
        o_ptr[unsafe_offset=(s * H + h) * G * D + idx] = (o / L if L > 0 else Float32(0)).cast[IN]()


# ------------------------------------------------------------------ tensor-core decode
#   QK:  S[16 x 8 tok] += Q'[16 x 16] . K^T[16 x 8 tok]  (rows = q heads; rows >= G are zero)
#        mma.m16n8k16 f16 x f16 -> f32, Q' = fp16(q * sm * k_scale) per page. The contraction
#        over D is permuted so each lane's B fragment is one 32-bit word of a K row: lane
#        (g, t) owns physical dims c*64 + t*16 + j*4 + {0..3} (int4: low/high nibble tiles).
#   PV:  O^T[16 dims x 8 heads] += V^T[16 x 16 tok] . P^T[16 tok x 8 heads]; P^T comes straight
#        from the S accumulators, V^T via ldmatrix.trans from a padded fp16 page in shared memory.

@always_inline
def _kphys[D: Int, BITS: Int, kt: Int](tid: Int) -> Int:
    """Physical dim lane (g, tid) covers for k-tile kt: dims c*64 + tid*16 + j*4 + {0..3}. Choosing
    this permutation is what lets each lane's B fragment be one aligned 32-bit word of a K row;
    int4 needs a separate permutation for the low-nibble and the high-nibble tiles."""
    comptime HT = D // 32
    comptime if BITS == 8 or kt < HT:
        return (kt // 4) * 64 + tid * 16 + (kt % 4) * 4
    else:
        return D // 2 + ((kt - HT) // 4) * 64 + tid * 16 + ((kt - HT) % 4) * 4


@always_inline
def _load_page_tc[D: Int, BITS: Int, CG: Bool = False](
    rec: I8P, lane: Int,
    kw: Pointer[UInt32, MutUntrackedOrigin], vw: Pointer[UInt32, MutUntrackedOrigin],
):
    """K rows nt*8 + g (nt = 0..3): 16 bytes per chunk at c*64 + t*16 -> kw[(nt*NC + c)*4 + j].
    V: 512-byte slabs, lane L takes bytes 16L.. of slab j -> vw[j*4 ..] (token row j*RPI + L // CH, 16-byte chunk
    L % CH, CH = DC // 16 chunks per row): every load instruction reads 512 contiguous bytes. (One row per lane, the
    earlier layout, read 16 bytes per 64-byte row per instruction: 2x the sectors, ncu A100.) All loads 16-byte,
    issued together. CG (decode_probe MODE 13 / 14): the loads skip L1 (ld.global.cg), the codes are never reused."""
    comptime DC = row_bytes[D, BITS]()
    comptime NC = DC // 64
    var g = lane // 4
    var tid = lane % 4
    comptime for nt in range(4):
        comptime for c in range(NC):
            var kp = rec.unsafe_offset((nt * 8 + g) * DC + c * 64 + tid * 16).unsafe_bitcast[UInt32]()
            var w4: SIMD[DType.uint32, 4]
            comptime if CG:
                w4 = load[4, cache_policy=CacheOperation.GLOBAL, alignment=16](kp)
            else:
                w4 = kp.unsafe_load[width=4, alignment=16]()
            comptime for j in range(4):
                kw[unsafe_offset=(nt * NC + c) * 4 + j] = w4[j]
    var vp = rec.unsafe_offset(off_vq[D, BITS]() + lane * 16).unsafe_bitcast[UInt32]()
    comptime for j in range(DC // 16):
        var v4: SIMD[DType.uint32, 4]
        comptime if CG:
            v4 = load[4, cache_policy=CacheOperation.GLOBAL, alignment=16](vp.unsafe_offset(j * 128))
        else:
            v4 = vp.unsafe_load[width=4, alignment=16](j * 128)
        comptime for k in range(4):
            vw[unsafe_offset=j * 4 + k] = v4[k]


@always_inline
def _quad_sum(x: Float32) -> Float32:
    """Sum over the 4 lanes of a quad (lane // 4 = q head g, lane % 4 = tid). Those 4 lanes split
    the page's tokens and the contraction dims between them, so a quad reduction is a full reduce
    for one q head: 2 shuffle_xor steps, no shared memory."""
    var y = x + warp.shuffle_xor(x, UInt32(1))
    return y + warp.shuffle_xor(y, UInt32(2))


@always_inline
def _quad_max(x: Float32) -> Float32:
    var y = max(x, warp.shuffle_xor(x, UInt32(1)))
    return max(y, warp.shuffle_xor(y, UInt32(2)))


@always_inline
def _rescale_ot[MT: Int](o: LF32P, ca: Float32, cb: Float32):
    """Rescale the O^T accumulators after a softmax correction. Each lane holds two q heads (columns
    0, 2 and 1, 3 of the 4-wide fragment), so the two corrections are applied separately."""
    comptime for mt in range(MT):
        o[unsafe_offset=mt * 4 + 0] *= ca
        o[unsafe_offset=mt * 4 + 1] *= cb
        o[unsafe_offset=mt * 4 + 2] *= ca
        o[unsafe_offset=mt * 4 + 3] *= cb


@always_inline
def _blk[MODE: Int](bt: I32P, lp: Int, first: Int) -> Int:
    """Block id of page lp for the codes. MODE 2 / 4 (bench/decode_probe.py) pin every page of a warp to its first
    one, so the codes come from L1."""
    comptime if MODE == 2 or MODE == 4 or MODE == 20:
        return Int(bt[unsafe_offset=first])
    return Int(bt[unsafe_offset=lp])


@always_inline
def _prefetch_scales_l1[D: Int, BITS: Int](rec: I8P, lane: Int):
    """Bring a page's scale / bias block (k_scale, k_bias, v_scale, v_bias: 4 * D + 4 * PAGE bytes, contiguous
    after the codes) into L1, one 128-byte line per lane; no registers held."""
    comptime SB = 4 * D + 4 * PAGE
    if lane * 128 < SB:
        var p = rec.unsafe_offset(off_ks[D, BITS]() + lane * 128)
        inlined_assembly["prefetch.global.L1 [$0];", NoneType, constraints="l", has_side_effect=True](p)


@always_inline
def _touch_scales[D: Int, BITS: Int](rec: I8P, lane: Int) -> UInt32:
    """A real (cached) 4-byte load from each 128-byte line of a page's scale block, lanes 0-4: unlike
    prefetch.global.L1 the hardware cannot drop it. The value is folded into a sink one page later."""
    comptime SB = 4 * D + 4 * PAGE
    if lane * 128 < SB:
        var p = rec.unsafe_offset(off_ks[D, BITS]() + lane * 128)
        return inlined_assembly["ld.global.ca.u32 $0, [$1];", UInt32, constraints="=r,l", has_side_effect=True](p)
    return 0


@always_inline
def _issue_scales[D: Int, BITS: Int](rec: I8P, dst: Pointer[Int8, MutUntrackedOrigin, address_space=AddressSpace.SHARED],
                                     lane: Int, ok: Bool):
    """cp.async of a page's scale block (4 * D + 4 * PAGE bytes) into a warp's shared slot (kush_decode_tc, int4), one
    commit group; ok False commits an empty group so the group count stays uniform."""
    comptime NSC = (4 * D + 4 * PAGE) // 16
    if ok:
        comptime for i in range((NSC + WARP - 1) // WARP):
            var c = i * WARP + lane
            if c < NSC:
                async_copy[16](rec.unsafe_offset(off_ks[D, BITS]() + c * 16).unsafe_address_space_cast[AddressSpace.GLOBAL](),
                               dst.unsafe_offset(c * 16))
    async_copy_commit_group()


def kush_decode_tc[D: Int, BITS: Int, G: Int, NW: Int, IN: DType, MODE: Int = 0, PF: Int = -1, ST: Int = -1](
    q: Pointer[Scalar[IN], MutAnyOrigin], o_ptr: Pointer[Scalar[IN], MutAnyOrigin],
    cache: I8P, block_stride: Int32, head_stride: Int32,
    tail_k: Pointer[Scalar[IN], MutAnyOrigin], tail_idx: I32P,
    block_table: I32P, seq_lens: I32P, max_pages: Int32, hkv: Int32, sm: Float32,
    n_splits: Int32, part_ml: F32P, part_o: F32P,
):
    """grid (S, Hkv, n_splits), block NW warps. Split z owns a contiguous page range; warps
    take pages w, w+NW, ... (int4 prefetches the next page's codes into registers and copies its scale block into
    shared memory with cp.async).
    MODE (diagnostics only, bench/decode_probe.py; outputs are wrong for MODE != 0): 1 = the page loop issues
    every global load of a page (codes, scales, block table) and skips the math; 2 = full math, every page of a
    warp read from that warp's first page (L1-resident); 3 = real codes, scales from the first page; 4 = codes
    from the first page, real scales; 5 = the real kernel plus an L1 prefetch of each page's scales one page
    ahead (with its codes); 6 = q read from bank-conflict-free shared copies in step 1; 7 = 6 with the fp16 q
    fragments held in registers; 8 = k scale / bias from the first page (v real); 9 = v scale / bias from the first
    page (k real); 10 = 5 with real loads instead of the prefetch hint; 11 = 10 two pages ahead; 12 rejected (was 0
    under another name); 13 = codes loaded past L1 (ld.global.cg) + 10; 14 = codes past L1 + 5; 15 = 0 without the
    scale staging (the kernel before it); 16-19 retired (2026-12-02: timing-only removals of the int4 conversion, the
    MMAs, the softmax; results in the project's results docs); 20 / 21 = 2 / 0 tallying SM cycles per page-loop
    stage into part_ml (split-K 1; outputs correct, part_ml overwritten). 1-11, 13, 14 vary that older kernel.
    Static shared memory: _build.GpuConfig.decode_smem mirrors these stack_allocations (NW is picked from it)."""
    comptime assert D % 128 == 0, "tensor-core path needs D % 128 == 0 (use kush_decode)"
    comptime assert G <= 8, "tensor-core path supports up to 8 q heads per kv head"
    comptime assert 0 <= MODE <= 21 and MODE != 12 and not (16 <= MODE <= 19), (
        "decode_probe MODE: 0-11, 13-15, 20, 21 (12, 16-19 retired)")
    comptime DC = row_bytes[D, BITS]()
    comptime NC = DC // 64
    comptime NKW = 4 * NC * 4
    comptime NVW = DC // 4
    comptime KT = D // 16
    comptime MT = D // 16
    comptime HT = D // 32
    comptime VS = D + 8                           # padded fp16 row stride: conflict-free ldmatrix
    comptime HALF = 1 << (BITS - 1)
    # PF / ST: -1 = default (int4: both on), 0 = off, 1 = on (int4 only). Independent switches: at D 256 the
    # prefetch registers (kn / vn) push the kernel past 255 registers, and the staging buffer past 48 KB at NW 2.
    comptime PREFETCH = BITS == 4 and PF != 0
    # int4: the next page's scale block (k scale / bias, v scale / bias) is copied into this warp's shared slot with
    # cp.async while the current page computes. Read on demand from global memory, those values held ~31% of the
    # warp-stall samples (ncu, A100) and cost ~15% of the kernel's time (bench/decode_probe.py: 505 -> 430 us).
    # MODE 15 (probe) is the kernel without it; other probe MODEs keep the on-demand path they were built to vary.
    comptime STG = BITS == 4 and ST != 0 and (MODE == 0 or MODE == 21)
    comptime CL = MODE == 20 or MODE == 21             # probe: per-stage SM cycle tallies (see the end of the kernel)
    comptime STAGE = P * VS
    comptime TA = 4 * size_of[Scalar[IN]]()          # alignment of a 4-wide tail load
    comptime CH = DC // 16                            # 16-byte V chunks per token row
    comptime RPI = WARP // CH                         # V rows per 512-byte load slab
    comptime assert NW * STAGE * 2 >= NW * G * D * 4, "merge scratch must fit in the V staging buffer"
    var s = Int(block_idx.x)
    var h = Int(block_idx.y)
    var z = Int(block_idx.z)
    var NS = Int(n_splits)
    var H = Int(hkv)
    var w_id = Int(thread_idx.x) // WARP
    var lane = Int(thread_idx.x) % WARP
    var g = lane // 4
    var tid = lane % 4
    var hv = g < G
    var gq = min(g, G - 1)
    var vrow = lane // CH
    var vch = lane % CH
    var n = Int(seq_lens[unsafe_offset=s])
    var tail_n = n % P
    var rng = _split_range(n // P, NS, z)
    var bt = block_table.unsafe_offset(s * Int(max_pages))

    var qsm = stack_allocation[G * D, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var qh = stack_allocation[G * D, Float16, address_space=AddressSpace.SHARED, alignment=16]()
    var stage_all = stack_allocation[NW * STAGE, Float16, address_space=AddressSpace.SHARED, alignment=16]()
    var ewt = stack_allocation[G * P, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var c_m = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    var c_l = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    var qbase = (s * H + h) * G * D
    _load_q[D, G, NW, IN](q, qbase, sm, qsm)
    # fp16 copy of q * sm for the A fragments (step 1 multiplies by k_scale in fp16: 2 HMUL2 per k-tile instead of
    # 4 fp16->fp32 conversions, 4 FMUL and 2 packs). The K-bias dot stays in fp32 on qsm.
    for i in range(Int(thread_idx.x), G * D, NW * WARP):
        qh[unsafe_offset=i] = qsm[unsafe_offset=i].cast[DType.float16]()
    barrier()
    var vst = stage_all.unsafe_offset(w_id * STAGE)

    # MODE 6 / 7 (probe): step 1 reads q from bank-conflict-free copies. Unpadded, a lane's 16-byte qsm load and
    # 8-byte qh load hit the banks of the other q rows (rows are 512 / 256 B apart) and of tid +- 2 (128 B apart):
    # 6 + 3 extra wavefronts per k-tile, 72 per page (ncu on the A100: 73). qsp pads 4 floats per 32 and rows to
    # RSQ (RSQ / 4 = 2 mod 8): the 8 lanes of each 16-byte phase use 8 different bank groups; qhp pads rows to
    # D + 4 halfs (row offset = 1 bank pair): the 16 lanes of each 8-byte phase use 16 different bank pairs.
    comptime QP = MODE == 6 or MODE == 7
    comptime QL = D + D // 8
    comptime RSQ = QL + 4 * ((2 - (QL // 4) % 8 + 8) % 8)
    comptime RSH = D + 4
    var qsp = qsm
    var qhp = qh
    comptime if QP:
        qsp = stack_allocation[G * RSQ, Float32, address_space=AddressSpace.SHARED, alignment=16]()
        qhp = stack_allocation[G * RSH, Float16, address_space=AddressSpace.SHARED, alignment=16]()
        for i in range(Int(thread_idx.x), G * D, NW * WARP):
            var gi = i // D
            var di = i % D
            qsp[unsafe_offset=gi * RSQ + di + 4 * (di // 32)] = qsm[unsafe_offset=i]
            qhp[unsafe_offset=gi * RSH + di] = qh[unsafe_offset=i]
        barrier()
    # MODE 7: this lane's q * sm fp16 fragments live in registers for the whole page loop (KT * 4 halfs)
    var qreg = stack_allocation[KT * 4 if MODE == 7 else 4, Float16]()
    comptime if MODE == 7:
        comptime for kt in range(KT):
            qreg.unsafe_store(kt * 4, qh.unsafe_load[width=4, alignment=8](gq * D + _kphys[D, BITS, kt](tid))
                              if hv else SIMD[DType.float16, 4](0))

    var o = stack_allocation[MT * 4, Float32]()        # O^T accumulators (dim, head) per lane
    comptime for i in range(MT * 4):
        o[unsafe_offset=i] = 0
    var m = Float32.MIN                                 # softmax state of head g (quad-replicated)
    var l = Float32(0)
    var vbacc = Float32(0)
    var afr = stack_allocation[KT * 8, Float16]()
    var sacc = stack_allocation[8, Float32]()
    var pfr = stack_allocation[8, Float16]()
    var kw = stack_allocation[NKW, UInt32]()
    var vw = stack_allocation[NVW, UInt32]()
    var kn = stack_allocation[NKW, UInt32]()
    var vn = stack_allocation[NVW, UInt32]()

    var lp = rng[0] + w_id
    var first = lp
    var sink = UInt32(0)                                # MODE 1: keeps the loads alive
    comptime if PREFETCH:
        if lp < rng[1]:
            _load_page_tc[D, BITS, MODE == 13 or MODE == 14](_rec(cache, _blk[MODE](bt, lp, first), h, block_stride, head_stride), lane, kn, vn)
            comptime if MODE == 5 or MODE == 14:
                _prefetch_scales_l1[D, BITS](_rec(cache, _blk[MODE](bt, lp, first), h, block_stride, head_stride), lane)
    var touch = UInt32(0)                               # MODE 10 / 11: scale lines loaded ahead, consumed later
    comptime if MODE == 10 or MODE == 11 or MODE == 13:
        if lp < rng[1]:
            touch = _touch_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=lp]), h, block_stride, head_stride), lane)
    # STG: per-warp double buffer for the scale block, filled by cp.async one page ahead
    comptime SB = 4 * D + 4 * P
    var ssl = stage_all.unsafe_bitcast[Int8]()
    var kpg = 0
    comptime if STG:
        ssl = stack_allocation[NW * 2 * SB, Int8, address_space=AddressSpace.SHARED, alignment=16]()
        _issue_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=min(lp, max(rng[1] - 1, 0))]), h, block_stride, head_stride),
                               ssl.unsafe_offset(w_id * 2 * SB), lane, lp < rng[1])
    var touch_b = UInt32(0)                             # MODE 11: the second page ahead
    comptime if MODE == 11:
        if lp + NW < rng[1]:
            touch_b = _touch_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=lp + NW]), h, block_stride, head_stride), lane)
    var tacc = SIMD[DType.uint64, 8](0)
    var t0 = UInt64(0)
    while lp < rng[1]:
        comptime if CL:
            t0 = _clk()
            tacc[7] += 1
        var nxt = lp + NW
        var rec = _rec(cache, _blk[MODE](bt, lp, first), h, block_stride, head_stride)
        var krec = rec                                  # scales' records (differ only in MODE 3 / 4 / 8 / 9)
        var vrec = rec
        comptime if MODE == 3:
            krec = _rec(cache, Int(bt[unsafe_offset=first]), h, block_stride, head_stride)
            vrec = krec
        comptime if MODE == 4:
            krec = _rec(cache, Int(bt[unsafe_offset=lp]), h, block_stride, head_stride)
            vrec = krec
        comptime if MODE == 8:
            krec = _rec(cache, Int(bt[unsafe_offset=first]), h, block_stride, head_stride)
        comptime if MODE == 9:
            vrec = _rec(cache, Int(bt[unsafe_offset=first]), h, block_stride, head_stride)
        var ksp = krec.unsafe_offset(off_ks[D, BITS]()).unsafe_bitcast[Float16]()
        var kbp = krec.unsafe_offset(off_kb[D, BITS]()).unsafe_bitcast[Float16]()
        var vsp = vrec.unsafe_offset(off_vs[D, BITS]()).unsafe_bitcast[Float16]()
        var vbp = vrec.unsafe_offset(off_vb[D, BITS]()).unsafe_bitcast[Float16]()
        comptime if PREFETCH:
            comptime for i in range(NKW):
                kw[unsafe_offset=i] = kn[unsafe_offset=i]
            comptime for i in range(NVW):
                vw[unsafe_offset=i] = vn[unsafe_offset=i]
            if nxt < rng[1]:
                var nrec = _rec(cache, _blk[MODE](bt, nxt, first), h, block_stride, head_stride)
                _load_page_tc[D, BITS, MODE == 13 or MODE == 14](nrec, lane, kn, vn)
                comptime if MODE == 5 or MODE == 14:
                    _prefetch_scales_l1[D, BITS](nrec, lane)
                comptime if MODE == 10 or MODE == 13:
                    sink += touch                       # last page's touch: long back by now
                    touch = _touch_scales[D, BITS](nrec, lane)
            comptime if MODE == 11:
                if nxt + NW < rng[1]:
                    sink += touch
                    touch = touch_b
                    touch_b = _touch_scales[D, BITS](
                        _rec(cache, Int(bt[unsafe_offset=nxt + NW]), h, block_stride, head_stride), lane)
        else:
            _load_page_tc[D, BITS](rec, lane, kw, vw)

        _tick[CL, 0](tacc, t0)                          # loads issued (codes of the next page)
        comptime if STG:                         # next page's scales in flight; this page's have landed
            _issue_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=min(nxt, rng[1] - 1)]), h, block_stride, head_stride),
                                   ssl.unsafe_offset(w_id * 2 * SB + ((kpg + 1) % 2) * SB), lane, nxt < rng[1])
            async_copy_wait_group(Int32(1))
            syncwarp()
            var sb = ssl.unsafe_offset(w_id * 2 * SB + (kpg % 2) * SB)
            ksp = sb.unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
            kbp = sb.unsafe_offset(2 * D).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
            vsp = sb.unsafe_offset(4 * D).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
            vbp = sb.unsafe_offset(4 * D + 2 * P).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
            kpg += 1

        _tick[CL, 1](tacc, t0)                          # scale block landed (cp.async wait)
        comptime if MODE == 1:                          # the same global loads as steps 1 and 4, no math
            var x = UInt32(0)
            comptime for i in range(NKW):
                x += kw[unsafe_offset=i]
            comptime for i in range(NVW):
                x += vw[unsafe_offset=i]
            comptime for kg in range(KT // 4):
                var base0 = _kphys[D, BITS, kg * 4](tid)
                x += bitcast[DType.uint32, 8](ksp.unsafe_load[width=16, alignment=16](base0)).reduce_add()
                x += bitcast[DType.uint32, 8](kbp.unsafe_load[width=16, alignment=16](base0)).reduce_add()
            comptime for nt in range(4):
                x += bitcast[DType.uint32, 1](vsp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2))[0]
                x += bitcast[DType.uint32, 1](vbp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2))[0]
            sink += x
            lp = nxt
            continue

        # 1. A fragments Q' = fp16(q * sm) * k_scale in fp16 at this lane's dims; K bias dot in fp32. The 4 k-tiles of a
        #    group cover 16 contiguous dims of this lane: one 32-byte load each for k_scale and k_bias
        var kbs4 = SIMD[DType.float32, 4](0)
        comptime for kg in range(KT // 4):
            var base0 = _kphys[D, BITS, kg * 4](tid)
            var ks16 = ksp.unsafe_load[width=16, alignment=16](base0)
            var kb16 = kbp.unsafe_load[width=16, alignment=16](base0)
            comptime for j in range(4):
                comptime kt = kg * 4 + j
                comptime assert _kphys[D, BITS, kt](0) == _kphys[D, BITS, kg * 4](0) + 4 * j, "k-tile group not contiguous"
                var kb4 = kb16.slice[4, offset=4 * j]().cast[DType.float32]()
                var q4: SIMD[DType.float32, 4]
                var qh4: SIMD[DType.float16, 4]
                comptime if QP:
                    var dd = base0 + 4 * j
                    q4 = qsp.unsafe_load[width=4, alignment=16](gq * RSQ + dd + 4 * (dd // 32)) if hv else SIMD[DType.float32, 4](0)
                    comptime if MODE == 7:
                        qh4 = qreg.unsafe_load[width=4](kt * 4)
                    else:
                        qh4 = qhp.unsafe_load[width=4, alignment=8](gq * RSH + dd) if hv else SIMD[DType.float16, 4](0)
                else:
                    q4 = qsm.unsafe_load[width=4, alignment=16](gq * D + base0 + 4 * j) if hv else SIMD[DType.float32, 4](0)
                    qh4 = qh.unsafe_load[width=4, alignment=8](gq * D + base0 + 4 * j) if hv else SIMD[DType.float16, 4](0)
                var a4 = qh4 * ks16.slice[4, offset=4 * j]()
                afr.unsafe_store(kt * 8, SIMD[DType.float16, 8](a4[0], a4[1], 0, 0, a4[2], a4[3], 0, 0))
                kbs4 = q4.fma(kb4, kbs4)
        var kbs = _quad_sum(kbs4.reduce_add())

        _tick[CL, 2](tacc, t0)                          # step 1 done
        # 2. stage the V chunks this lane loaded (_load_page_tc) as exact fp16 codes: slab j, row j*RPI + vrow,
        #    words vch*4 .. vch*4+3 of that row
        comptime for j in range(DC // 16):
            var row = (j * RPI + vrow) * VS
            comptime for k in range(0, 4, 2):
                var w0 = vw[unsafe_offset=j * 4 + k]
                var w1 = vw[unsafe_offset=j * 4 + k + 1]
                var col = 4 * (vch * 4 + k)
                comptime if BITS == 8:
                    vst.unsafe_store[alignment=16](row + col, _w_to_h4[HALF](w0 ^ XOR8).join(_w_to_h4[HALF](w1 ^ XOR8)))
                else:
                    vst.unsafe_store[alignment=16](row + col, _w_to_h4[HALF](_nib[0](w0)).join(_w_to_h4[HALF](_nib[0](w1))))
                    vst.unsafe_store[alignment=16](row + D // 2 + col,
                        _w_to_h4[HALF](_nib[4](w0)).join(_w_to_h4[HALF](_nib[4](w1))))

        _tick[CL, 3](tacc, t0)                          # step 2 done
        # 3. QK^T: 4 token tiles x KT k-tiles
        comptime for nt in range(4):
            var acc = SIMD[DType.float32, 4](0)
            comptime for kt in range(KT):
                var bfr: SIMD[DType.float16, 4]
                comptime if BITS == 8:
                    bfr = _w_to_h4[HALF](kw[unsafe_offset=(nt * NC + kt // 4) * 4 + kt % 4] ^ XOR8)
                else:
                    comptime kk = kt if kt < HT else kt - HT
                    var wv = kw[unsafe_offset=(nt * NC + kk // 4) * 4 + kk % 4]
                    comptime if kt < HT:
                        bfr = _w_to_h4[HALF](_nib[0](wv))
                    else:
                        bfr = _w_to_h4[HALF](_nib[4](wv))
                mma(acc, afr.unsafe_load[width=8](kt * 8), bfr, acc)
            sacc[unsafe_offset=nt * 2 + 0] = acc[0] + kbs if hv else Float32(0)
            sacc[unsafe_offset=nt * 2 + 1] = acc[1] + kbs if hv else Float32(0)

        _tick[CL, 4](tacc, t0)                          # step 3 done
        # 4. page-granular online softmax, head g, tokens nt*8 + tid*2 + e
        var rmax = Float32.MIN
        comptime for i in range(8):
            rmax = max(rmax, sacc[unsafe_offset=i])
        var mn = max(m, _quad_max(rmax))
        var corr = exp(m - mn)
        var rsum = Float32(0)
        var rvb = Float32(0)
        comptime for nt in range(4):
            var vs2 = vsp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2).cast[DType.float32]()
            var vb2 = vbp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2).cast[DType.float32]()
            comptime for e in range(2):
                var ev = exp(sacc[unsafe_offset=nt * 2 + e] - mn)
                rsum += ev
                rvb += ev * vb2[e]
                pfr[unsafe_offset=nt * 2 + e] = (ev * vs2[e]).cast[DType.float16]() if hv else Float16(0)
        l = l * corr + _quad_sum(rsum)
        vbacc = vbacc * corr + _quad_sum(rvb)
        m = mn
        var ca = warp.shuffle_idx(corr, UInt32(tid * 8))
        var cb = warp.shuffle_idx(corr, UInt32(tid * 8 + 4))
        if ca != 1 or cb != 1:                  # no running max moved (most pages of a long context): exact skip
            _rescale_ot[MT](o, ca, cb)
        syncwarp()

        _tick[CL, 5](tacc, t0)                          # step 4 done
        # 5. PV: O^T[dims x heads] += V^T . P^T
        var r8 = lane % 8
        var q8 = lane // 8
        comptime for kt2 in range(2):
            var b4 = pfr.unsafe_load[width=4](kt2 * 4)
            var tok = kt2 * 16 + r8 + (8 if q8 >= 2 else 0)
            comptime for mt in range(MT):
                var a8 = ld_matrix[8, transpose=True](vst.unsafe_offset(tok * VS + mt * 16 + (8 if q8 % 2 == 1 else 0)))
                var c4 = o.unsafe_load[width=4](mt * 4)
                mma(c4, a8, b4, c4)
                o.unsafe_store(mt * 4, c4)
        syncwarp()
        _tick[CL, 6](tacc, t0)                          # step 5 done
        lp = nxt

    # tail page (exact K, V rows from its record): last split, warp that would take the next page
    if tail_n > 0 and z == NS - 1 and w_id == max(0, rng[1] - rng[0]) % NW:
        var tk = tail_k.unsafe_offset((Int(tail_idx[unsafe_offset=s]) * H + h) * P * D)
        var trec = _rec(cache, Int(bt[unsafe_offset=n // P]), h, block_stride, head_stride)   # tail V rows
        var rmax = Float32.MIN
        comptime for j in range(8):
            var t = tid + 4 * j
            var x = Float32.MIN
            if hv and t < tail_n:
                var acc4 = SIMD[DType.float32, 4](0)
                for c in range(0, D, 4):
                    acc4 += qsm.unsafe_load[width=4, alignment=16](g * D + c) * tk.unsafe_load[width=4, alignment=TA](t * D + c).cast[DType.float32]()
                x = acc4.reduce_add()
            sacc[unsafe_offset=j] = x
            rmax = max(rmax, x)
        var mn = max(m, _quad_max(rmax))
        var corr = exp(m - mn) if mn > Float32.MIN else Float32(1)
        var rsum = Float32(0)
        comptime for j in range(8):
            var t = tid + 4 * j
            var ev = exp(sacc[unsafe_offset=j] - mn) if (hv and t < tail_n) else Float32(0)
            rsum += ev
            if hv:
                ewt[unsafe_offset=g * P + t] = ev
        l = l * corr + _quad_sum(rsum)
        vbacc = vbacc * corr
        m = mn
        _rescale_ot[MT](o, warp.shuffle_idx(corr, UInt32(tid * 8)), warp.shuffle_idx(corr, UInt32(tid * 8 + 4)))
        syncwarp()
        for t in range(tail_n):
            var wa = ewt[unsafe_offset=(tid * 2) * P + t] if tid * 2 < G else Float32(0)
            var wb = ewt[unsafe_offset=(tid * 2 + 1) * P + t] if tid * 2 + 1 < G else Float32(0)
            comptime for mt in range(MT):
                var v0 = _vdeq[D, BITS](trec, t, mt * 16 + g)
                var v1 = _vdeq[D, BITS](trec, t, mt * 16 + g + 8)
                o[unsafe_offset=mt * 4 + 0] += wa * v0
                o[unsafe_offset=mt * 4 + 1] += wb * v0
                o[unsafe_offset=mt * 4 + 2] += wa * v1
                o[unsafe_offset=mt * 4 + 3] += wb * v1

    comptime if MODE == 1:
        o[unsafe_offset=0] += Float32(Int(sink & 1))
    comptime if MODE == 10 or MODE == 11 or MODE == 13: # keeps the touch loads; changes no output in practice
        if sink + touch + touch_b == UInt32(0x9E3779B9):
            o[unsafe_offset=0] += 1

    # merge warps; scratch aliases the V staging buffers
    barrier()
    var c_acc = stage_all.unsafe_bitcast[Float32]()
    var vba = warp.shuffle_idx(vbacc, UInt32(tid * 8))
    var vbb = warp.shuffle_idx(vbacc, UInt32(tid * 8 + 4))
    comptime for mt in range(MT):
        var d0 = mt * 16 + g
        if tid * 2 < G:
            c_acc[unsafe_offset=(w_id * G + tid * 2) * D + d0] = o[unsafe_offset=mt * 4 + 0] + vba
            c_acc[unsafe_offset=(w_id * G + tid * 2) * D + d0 + 8] = o[unsafe_offset=mt * 4 + 2] + vba
        if tid * 2 + 1 < G:
            c_acc[unsafe_offset=(w_id * G + tid * 2 + 1) * D + d0] = o[unsafe_offset=mt * 4 + 1] + vbb
            c_acc[unsafe_offset=(w_id * G + tid * 2 + 1) * D + d0 + 8] = o[unsafe_offset=mt * 4 + 3] + vbb
    if tid == 0 and hv:
        c_m[unsafe_offset=w_id * G + g] = m
        c_l[unsafe_offset=w_id * G + g] = l
    barrier()
    _merge_store[D, G, NW, IN](c_acc, c_m, c_l, o_ptr, part_ml, part_o, qbase, ((s * H + h) * NS + z) * G, NS)
    comptime if CL:                                     # split-K 1 only (part_ml is free then): 8 u64 per warp
        if lane == 0:
            part_ml.unsafe_bitcast[UInt64]().unsafe_store((((s * H + h) * NS + z) * NW + w_id) * 8, tacc)


# ------------------------------------------------------------------ tc8 decode (sm_100a / sm_103a)
# The native 4-bit path (docs/sm-arch-decode.md): the shared-memory load unit expands packed
# int4 codes to bytes (ldmatrix.b8x16.b4x16_p64) and the math runs on int8 tensor cores.
#   QK:  S[16 x 8 tok] += Q8[16 x 32] . K^T[32 x 8 tok]      mma.m16n8k32 s8 x s8 -> s32
#   PV:  O^T[16 dims x 8 heads] += V^T[16 x 32 tok] . P^T    mma.m16n8k32 u8 x u8 -> s32
# Page format unchanged: K/V stay 32-token rows of signed int4 codes with fp16 scales/biases.
# Staging: XOR each code byte with 0x88 (signed nibble c -> offset binary u = c + 8, which the
# hardware's U4 expansion returns verbatim as an s8/u8 byte) and fold the -8 into the biases
# (b_k' = b_k - 8*s_k, b_v' = b_v - 8*s_v). Q is quantized to int8 per (page, head) with scale
# alpha = mx/127; P to u8 per page with beta = max(exp(score-m)*s_v)/255.
#
# Fragment math (PTX ISA 9.7.16.5.10-11, verified against the layout figures):
#   - m8n16.x2: thread t gets nibbles 4(t%4)..4(t%4)+3 of the slot addressed by thread t/4
#     (d0 = matrix 0) and of the slot addressed by thread 8 + t/4 (d1 = matrix 1): exactly the
#     mma.m16n8k32.s8 B operand (b0, b1). Slots: plane 2p row t = token t's chunk 2p.
#   - m16n16.x2.trans: thread t gets (a0..a3) = the mma.m16n8k32 A operand; one 16-byte row
#     address per lane (matrix 0 = lanes 0-15, matrix 1 = lanes 16-31), so lane L addresses
#     token L's row (B200-measured, see bench/tc8_ldsm_probe.py and docs/sm-arch-decode.md).
#   - A operand of QK: a0/a2 = Q[head g][values 4tid..4tid+3 of chunk 2p / 2p+1]; a1/a3 = head
#     g+8, always zero (G <= 8). C rows g+8 are dead; only c0, c1 carry scores.
#   - B operand of PV: b0/b1 = P[tokens 4tid..4tid+3 / 16+4tid..16+4tid+3][head g], built with
#     two shfl.idx per register from lanes 4*g + 2*tid % 4 and +1 (the owners of those tokens).


@always_inline
def _ldm_b16x2(p: Pointer[UInt8, MutUntrackedOrigin, address_space=AddressSpace.SHARED]) -> Tuple[UInt32, UInt32]:
    """ldmatrix.m8n16.x2 b4x16_p64: (b0, b1) for the QK B operand. The two destination
    registers are exactly the mma.m16n8k32.s8 B fragment."""
    return __mlir_op.`pop.inline_asm`[
        assembly="ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64 {$0, $1}, [$2];".value,
        _type=Tuple[UInt32, UInt32],
        constraints="=r,=r,r".value,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=False.__mlir_i1__(),
    ](p)


@always_inline
def _ldm_b16x4t(p: Pointer[UInt8, MutUntrackedOrigin, address_space=AddressSpace.SHARED]) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """ldmatrix.m16n16.x2.trans b4x16_p64: (a0..a3) for the PV A operand (V^T). The four
    destination registers are exactly the mma.m16n8k32.u8 A fragment."""
    return __mlir_op.`pop.inline_asm`[
        assembly="ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64 {$0, $1, $2, $3}, [$4];".value,
        _type=Tuple[UInt32, UInt32, UInt32, UInt32],
        constraints="=r,=r,=r,=r,r".value,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=False.__mlir_i1__(),
    ](p)


@always_inline
def _imma_s8(a: SIMD[DType.uint32, 4], b0: UInt32, b1: UInt32, c: SIMD[DType.uint32, 4]) -> SIMD[DType.uint32, 4]:
    """mma.m16n8k32.s8.s8.s32.satfinite: QK. A = Q int8, B = K codes as offset binary. The C
    operands are tied to the D registers (constraints 0-3), so the accumulation is exact."""
    var r = __mlir_op.`pop.inline_asm`[
        assembly="mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};".value,
        _type=Tuple[UInt32, UInt32, UInt32, UInt32],
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,0,1,2,3".value,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=False.__mlir_i1__(),
    ](a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3])
    return SIMD[DType.uint32, 4](r[0], r[1], r[2], r[3])


@always_inline
def _imma_u8(a: SIMD[DType.uint32, 4], b0: UInt32, b1: UInt32, c: SIMD[DType.uint32, 4]) -> SIMD[DType.uint32, 4]:
    """mma.m16n8k32.u8.u8.s32.satfinite: PV. A = V codes, B = P u8. C tied to D as in _imma_s8."""
    var r = __mlir_op.`pop.inline_asm`[
        assembly="mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};".value,
        _type=Tuple[UInt32, UInt32, UInt32, UInt32],
        constraints="=r,=r,=r,=r,r,r,r,r,r,r,0,1,2,3".value,
        hasSideEffects=True.__mlir_i1__(),
        isStackAligned=False.__mlir_i1__(),
    ](a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3])
    return SIMD[DType.uint32, 4](r[0], r[1], r[2], r[3])


@always_inline
def _tc8_dim[D: Int](c: Int, v: Int) -> Int:
    """Physical dim of value v (0..15) of chunk c (8 code bytes). The hardware expands the nibbles
    in memory order (byte v//2, low then high), so the values interleave low/high dims: probe dump
    2026-12-14 (bench/tc8_ldsm_probe)."""
    return 8 * c + v // 2 if v % 2 == 0 else D // 2 + 8 * c + v // 2


@always_inline
def _stage4[D: Int, BITS: Int](src: I8P, tile: Pointer[UInt8, MutUntrackedOrigin, address_space=AddressSpace.SHARED], lane: Int):
    """One token row (DC bytes) from global into CHUNKS planes of 32 rows x 16 B (8 code bytes
    XOR'd with 0x88 per byte, 8 unread pad bytes). Lane = token row; the 16-byte slots are the
    b4x16_p64 format ldmatrix consumes. Pad bytes are never read, so they stay uninitialized."""
    comptime DC = row_bytes[D, BITS]()
    comptime for i in range(DC // 16):
        var w4 = src.unsafe_offset(lane * DC + i * 16).unsafe_bitcast[UInt32]().unsafe_load[width=4, alignment=16]()
        comptime for j2 in range(2):
            var lo = w4[2 * j2] ^ XOR88
            var hi = w4[2 * j2 + 1] ^ XOR88
            tile.unsafe_offset((2 * i + j2) * 512 + lane * 16).unsafe_bitcast[UInt64]().unsafe_store(
                UInt64(lo) | (UInt64(hi) << 32))


@always_inline
def _cvt_s8(x: Float32) -> UInt8:
    """round(x) saturating to int8, one instruction (cvt.rni.sat.s8.f32); the returned byte is
    the s8 bit pattern (the mma reads it as signed)."""
    return inlined_assembly["cvt.rni.sat.s8.f32 $0, $1;", UInt8, constraints="=r,f"](x)


@always_inline
def _cvt_u8(x: Float32) -> UInt8:
    """round(x) saturating to uint8, one instruction (cvt.rni.sat.u8.f32)."""
    return inlined_assembly["cvt.rni.sat.u8.f32 $0, $1;", UInt8, constraints="=r,f"](x)


def kush_decode_tc8[D: Int, BITS: Int, G: Int, NW: Int, IN: DType](
    q: Pointer[Scalar[IN], MutAnyOrigin], o_ptr: Pointer[Scalar[IN], MutAnyOrigin],
    cache: I8P, block_stride: Int32, head_stride: Int32,
    tail_k: Pointer[Scalar[IN], MutAnyOrigin], tail_idx: I32P,
    block_table: I32P, seq_lens: I32P, max_pages: Int32, hkv: Int32, sm: Float32,
    n_splits: Int32, part_ml: F32P, part_o: F32P,
):
    """grid (S, Hkv, n_splits), block NW warps. Same contract as kush_decode_tc; int4 only,
    D % 128 == 0, G <= 8, sm_100a / sm_103a. Each warp stages the full K and V page into its own
    padded plane tiles (single-buffered), then one ldm + IMMA per (token group, dim group).
    shortcut: no double-buffered tiles yet; the page code loads expose their latency (the scale
    block rides cp.async like kush_decode_tc)."""
    comptime assert BITS == 4, "tc8 is the int4 path"
    comptime assert D % 128 == 0 and G <= 8
    comptime DC = row_bytes[D, BITS]()
    comptime CHUNKS = DC // 8
    comptime PLANE = 32 * 16
    comptime DP = CHUNKS // 2                     # QK dim groups (chunk pairs)
    comptime TA = 4 * size_of[Scalar[IN]]()
    comptime INV127 = Float32(1) / Float32(127)
    var s = Int(block_idx.x)
    var h = Int(block_idx.y)
    var z = Int(block_idx.z)
    var NS = Int(n_splits)
    var H = Int(hkv)
    var w_id = Int(thread_idx.x) // WARP
    var lane = Int(thread_idx.x) % WARP
    var g = lane // 4
    var tid = lane % 4
    var hv = g < G
    var gq = min(g, G - 1)
    var n = Int(seq_lens[unsafe_offset=s])
    var tail_n = n % P
    var rng = _split_range(n // P, NS, z)
    var bt = block_table.unsafe_offset(s * Int(max_pages))
    var qbase = (s * H + h) * G * D

    var qsm = stack_allocation[G * D, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var ktile = stack_allocation[NW * CHUNKS * PLANE, UInt8, address_space=AddressSpace.SHARED, alignment=16]()
    var vtile = stack_allocation[NW * CHUNKS * PLANE, UInt8, address_space=AddressSpace.SHARED, alignment=16]()
    var ewt = stack_allocation[G * P, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var c_m = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    var c_l = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    _load_q[D, G, NW, IN](q, qbase, sm, qsm)
    var kp = ktile.unsafe_offset(w_id * CHUNKS * PLANE)
    var vp = vtile.unsafe_offset(w_id * CHUNKS * PLANE)
    var o = stack_allocation[CHUNKS * 4, Float32]()   # O^T accumulators: [chunk][(value g, g+8) x (head 2tid, 2tid+1)]
    comptime for i in range(CHUNKS * 4):
        o[unsafe_offset=i] = 0
    var m = Float32.MIN
    var l = Float32(0)
    var vbacc = Float32(0)
    var qf = stack_allocation[DP * 4, UInt32]()       # Q int8 A fragments, rebuilt per page
    var sacc = stack_allocation[8, Float32]()          # scores of head g, tokens nt*8 + 2tid + e
    comptime SB = 4 * D + 4 * P                        # bytes of a page's scale block (ks, kb, vs, vb)
    var ssl = stack_allocation[NW * 2 * SB, Int8, address_space=AddressSpace.SHARED, alignment=16]()

    var lp = rng[0] + w_id
    var kpg = 0                                        # scale staging: issue page lp's scales before the loop
    _issue_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=min(lp, max(rng[1] - 1, 0))]), h, block_stride,
                                head_stride), ssl.unsafe_offset(w_id * 2 * SB), lane, lp < rng[1])
    while lp < rng[1]:
        var nxt = lp + NW
        var rec = _rec(cache, Int(bt[unsafe_offset=lp]), h, block_stride, head_stride)
        _stage4[D, BITS](rec, kp, lane)
        _stage4[D, BITS](rec.unsafe_offset(off_vq[D, BITS]()), vp, lane)
        syncwarp()
        # this page's scales have landed in slot kpg % 2; issue the next page's into the other slot
        _issue_scales[D, BITS](_rec(cache, Int(bt[unsafe_offset=min(nxt, rng[1] - 1)]), h, block_stride, head_stride),
                               ssl.unsafe_offset(w_id * 2 * SB + ((kpg + 1) % 2) * SB), lane, nxt < rng[1])
        async_copy_wait_group(Int32(1))
        syncwarp()
        var sb = ssl.unsafe_offset(w_id * 2 * SB + (kpg % 2) * SB)
        var ksp = sb.unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
        var kbp = sb.unsafe_offset(2 * D).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
        var vsp = sb.unsafe_offset(4 * D).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
        var vbp = sb.unsafe_offset(4 * D + 2 * P).unsafe_bitcast[Float16]().unsafe_address_space_cast[AddressSpace.GENERIC]().unsafe_origin_cast[MutAnyOrigin]()
        kpg += 1

        # per-head Q int8 scale alpha = mx / 127 over |q*sm*ks| and the corrected K bias dot
        # (b_k' = b_k - 8*s_k): one load pass over this lane's D/4 dims, quad-reduced; the q*sm*ks
        # products are stashed (comptime-indexed, so they stay in registers) and the quantize
        # pass below reuses them instead of reloading qsm and ks
        var mx = Float32(0)
        var kbs = Float32(0)
        var qp = stack_allocation[D // 4, Float32]()   # q*sm*ks per lane dim, in value order
        comptime for c in range(CHUNKS):
            # the lane's 4 dims of the chunk: values 4tid..4tid+3 = dims 8c+2tid..+1 and
            # D/2+8c+2tid..+1 (interleaved nibble order), two 4-byte-aligned fp16 pairs each
            var dd = 8 * c + 2 * tid
            var ks2l = ksp.unsafe_load[width=2, alignment=4](dd)
            var kb2l = kbp.unsafe_load[width=2, alignment=4](dd)
            var ks2h = ksp.unsafe_load[width=2, alignment=4](D // 2 + dd)
            var kb2h = kbp.unsafe_load[width=2, alignment=4](D // 2 + dd)
            comptime for j in range(2):
                var qvl = qsm[unsafe_offset=gq * D + dd + j]
                var qvh = qsm[unsafe_offset=gq * D + D // 2 + dd + j]
                var pl = qvl * Float32(ks2l[j])
                var ph = qvh * Float32(ks2h[j])
                mx = max(mx, abs(pl))
                mx = max(mx, abs(ph))
                kbs = qvl.fma(Float32(kb2l[j]) - 8 * Float32(ks2l[j]), kbs)
                kbs = qvh.fma(Float32(kb2h[j]) - 8 * Float32(ks2h[j]), kbs)
                qp[unsafe_offset=c * 4 + 2 * j] = pl      # values 4tid+2j (even) and 4tid+2j+1 (odd)
                qp[unsafe_offset=c * 4 + 2 * j + 1] = ph
        var mxq = _quad_max(mx)
        var inva = Float32(127) / mxq if mxq > 0 else Float32(0)
        kbs = _quad_sum(kbs)
        # A fragments per dim group: a0/a2 = Q[g][values 4tid..4tid+3 of chunk 2p / 2p+1],
        # a1/a3 = head g+8 = always zero (G <= 8)
        comptime for p in range(DP):
            var a0b = UInt32(0)
            var a2b = UInt32(0)
            comptime for half in range(2):
                comptime for j in range(4):
                    var q8c = _cvt_s8(qp[unsafe_offset=(2 * p + half) * 4 + j] * inva) if hv else UInt8(0)
                    comptime if half == 0:
                        a0b = a0b | (UInt32(q8c) << UInt32(8 * j))
                    else:
                        a2b = a2b | (UInt32(q8c) << UInt32(8 * j))
            qf[unsafe_offset=p * 4 + 0] = a0b
            qf[unsafe_offset=p * 4 + 1] = 0
            qf[unsafe_offset=p * 4 + 2] = a2b
            qf[unsafe_offset=p * 4 + 3] = 0

        # QK: 4 token groups x DP dim groups; C rows g+8 are dead (A rows zero)
        comptime for nt in range(4):
            var c4 = SIMD[DType.uint32, 4](0)
            comptime for p in range(DP):
                var lt = lane & 15                 # lanes 16-31: address unused, keep it valid
                var a = kp.unsafe_offset((2 * p + Int(lt >= 8)) * PLANE + (nt * 8 + (lane & 7)) * 16)
                var b2 = _ldm_b16x2(a)
                c4 = _imma_s8(qf.unsafe_load[width=4, alignment=16](p * 4), b2[0], b2[1], c4)
            comptime for e in range(2):
                var si = Float32(bitcast[DType.int32, 1](SIMD[DType.uint32, 1](c4[e]))[0]) * mxq * INV127
                sacc[unsafe_offset=nt * 2 + e] = si + kbs if hv else Float32(0)
        # page-granular online softmax, head g, tokens nt*8 + 2tid + e (same as kush_decode_tc)
        var rmax = Float32.MIN
        comptime for i in range(8):
            rmax = max(rmax, sacc[unsafe_offset=i])
        var mn = max(m, _quad_max(rmax))
        var corr = exp(m - mn)
        var rsum = Float32(0)
        var rvb = Float32(0)
        var pmax = Float32(0)
        var pv = stack_allocation[8, Float32]()     # exp(score - mn) * s_v per token
        comptime for nt in range(4):
            var vs2 = vsp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2).cast[DType.float32]()
            var vb2 = vbp.unsafe_load[width=2, alignment=4](nt * 8 + tid * 2).cast[DType.float32]()
            comptime for e in range(2):
                var ev = exp(sacc[unsafe_offset=nt * 2 + e] - mn)
                rsum += ev
                rvb += ev * (vb2[e] - 8 * vs2[e])
                var pw = ev * vs2[e]
                if hv:                       # g >= G lanes score 0 forever: keep their exp(0)*s_v out of beta
                    pmax = max(pmax, pw)
                    pv[unsafe_offset=nt * 2 + e] = pw
                else:
                    pv[unsafe_offset=nt * 2 + e] = 0
        l = l * corr + _quad_sum(rsum)
        vbacc = vbacc * corr + _quad_sum(rvb)
        m = mn
        var ca = warp.shuffle_idx(corr, UInt32(tid * 8))
        var cb = warp.shuffle_idx(corr, UInt32(tid * 8 + 4))
        if ca != 1 or cb != 1:                      # no running max moved (most pages): exact skip
            _rescale_ot[CHUNKS](o, ca, cb)
        # beta: page max of exp(score - m) * s_v over all heads, shared scale (one / page);
        # xor 4 / 8 / 16 reduce the three head bits (quad-max did the tid bits)
        var bmax = _quad_max(pmax)
        bmax = max(bmax, warp.shuffle_idx(bmax, UInt32(lane ^ 4)))
        bmax = max(bmax, warp.shuffle_idx(bmax, UInt32(lane ^ 8)))
        bmax = max(bmax, warp.shuffle_idx(bmax, UInt32(lane ^ 16)))
        var invb = Float32(255) / bmax if bmax > 0 else Float32(0)
        var beta = bmax / 255
        # P u8 per token; pf byte k = token (k // 2) * 8 + 2tid + (k % 2)
        var pf = stack_allocation[2, UInt32]()
        comptime for i in range(2):
            pf[unsafe_offset=i] = 0
        comptime for k in range(8):
            var p8 = UInt32(_cvt_u8(pv[unsafe_offset=k] * invb))
            pf[unsafe_offset=k // 4] = pf[unsafe_offset=k // 4] | (p8 << UInt32(8 * (k % 4)))
        syncwarp()
        # B fragments: b0/b1 = P[tokens 4tid..4tid+3 / 16+4tid..][head g]. Token t lives in lane
        # (g, (t // 2) % 4), pf[t // 16] byte (2 * (t // 8) + t % 2) % 4: the two bytes of the half
        # (tid // 2) of the pf regs come from lanes (g, 2tid % 4) and (g, (2tid + 1) % 4)
        var sh = UInt32(16 * (tid // 2))
        var la = 4 * g + (2 * tid) % 4
        var lb = la + 1
        var x0 = warp.shuffle_idx(pf[unsafe_offset=0], UInt32(la))
        var x1 = warp.shuffle_idx(pf[unsafe_offset=0], UInt32(lb))
        var y0 = warp.shuffle_idx(pf[unsafe_offset=1], UInt32(la))
        var y1 = warp.shuffle_idx(pf[unsafe_offset=1], UInt32(lb))
        var b0 = ((x0 >> sh) & 0xFFFF) | (((x1 >> sh) & 0xFFFF) << 16)
        var b1 = ((y0 >> sh) & 0xFFFF) | (((y1 >> sh) & 0xFFFF) << 16)
        # PV: one ldm + IMMA per chunk; o += beta * C (fp32, rescale-safe). m16n16.x2 takes one
        # 16-byte row address per lane (matrix 0 = lanes 0-15, matrix 1 = lanes 16-31), so lane L
        # addresses token L's row.
        comptime for c in range(CHUNKS):
            var a4 = _ldm_b16x4t(vp.unsafe_offset(c * PLANE + lane * 16))
            var c4u = _imma_u8(SIMD[DType.uint32, 4](a4[0], a4[1], a4[2], a4[3]), b0, b1,
                               SIMD[DType.uint32, 4](0, 0, 0, 0))
            comptime for j in range(4):
                var ci = Float32(bitcast[DType.int32, 1](SIMD[DType.uint32, 1](c4u[j]))[0])
                o[unsafe_offset=c * 4 + j] = ci.fma(beta, o[unsafe_offset=c * 4 + j])
        lp = nxt

    # tail page (exact K, V rows from its record): same arithmetic as kush_decode_tc
    if tail_n > 0 and z == NS - 1 and w_id == max(0, rng[1] - rng[0]) % NW:
        var tk = tail_k.unsafe_offset((Int(tail_idx[unsafe_offset=s]) * H + h) * P * D)
        var trec = _rec(cache, Int(bt[unsafe_offset=n // P]), h, block_stride, head_stride)   # tail V rows
        var rmax = Float32.MIN
        comptime for j in range(8):
            var t = tid + 4 * j
            var x = Float32.MIN
            if hv and t < tail_n:
                var acc4 = SIMD[DType.float32, 4](0)
                for c in range(0, D, 4):
                    acc4 += qsm.unsafe_load[width=4, alignment=16](g * D + c) * tk.unsafe_load[width=4, alignment=TA](t * D + c).cast[DType.float32]()
                x = acc4.reduce_add()
            sacc[unsafe_offset=j] = x
            rmax = max(rmax, x)
        var mn = max(m, _quad_max(rmax))
        var corr = exp(m - mn) if mn > Float32.MIN else Float32(1)
        var rsum = Float32(0)
        comptime for j in range(8):
            var t = tid + 4 * j
            var ev = exp(sacc[unsafe_offset=j] - mn) if (hv and t < tail_n) else Float32(0)
            rsum += ev
            if hv:
                ewt[unsafe_offset=g * P + t] = ev
        l = l * corr + _quad_sum(rsum)
        vbacc = vbacc * corr
        m = mn
        _rescale_ot[CHUNKS](o, warp.shuffle_idx(corr, UInt32(tid * 8)), warp.shuffle_idx(corr, UInt32(tid * 8 + 4)))
        syncwarp()
        for t in range(tail_n):
            var wa = ewt[unsafe_offset=(tid * 2) * P + t] if tid * 2 < G else Float32(0)
            var wb = ewt[unsafe_offset=(tid * 2 + 1) * P + t] if tid * 2 + 1 < G else Float32(0)
            comptime for mt in range(D // 32):
                # o[(2mt)*4 + 0..1] = chunk 2mt value g, heads 2tid / 2tid+1; +2..3 = value g+8;
                # o[(2mt+1)*4 + ..] = chunk 2mt+1 (the chunk/value order of _tc8_dim)
                var v0 = _vdeq[D, BITS](trec, t, _tc8_dim[D](2 * mt, g))
                var v1 = _vdeq[D, BITS](trec, t, _tc8_dim[D](2 * mt + 1, g))
                var v2 = _vdeq[D, BITS](trec, t, _tc8_dim[D](2 * mt, g + 8))
                var v3 = _vdeq[D, BITS](trec, t, _tc8_dim[D](2 * mt + 1, g + 8))
                o[unsafe_offset=2 * mt * 4 + 0] += wa * v0
                o[unsafe_offset=2 * mt * 4 + 1] += wb * v0
                o[unsafe_offset=(2 * mt + 1) * 4 + 0] += wa * v1
                o[unsafe_offset=(2 * mt + 1) * 4 + 1] += wb * v1
                o[unsafe_offset=2 * mt * 4 + 2] += wa * v2
                o[unsafe_offset=2 * mt * 4 + 3] += wb * v2
                o[unsafe_offset=(2 * mt + 1) * 4 + 2] += wa * v3
                o[unsafe_offset=(2 * mt + 1) * 4 + 3] += wb * v3

    # merge warps; scratch aliases the K tiles (done with them)
    barrier()
    var c_acc = ktile.unsafe_bitcast[Float32]()
    var vba = warp.shuffle_idx(vbacc, UInt32(tid * 8))
    var vbb = warp.shuffle_idx(vbacc, UInt32(tid * 8 + 4))
    comptime for c in range(CHUNKS):
        comptime for j in range(4):
            var head = tid * 2 + j % 2
            var dim = _tc8_dim[D](c, g + 8 * Int(j >= 2))
            if head < G:
                c_acc[unsafe_offset=(w_id * G + head) * D + dim] = o[unsafe_offset=c * 4 + j] + (vba if j % 2 == 0 else vbb)
    if tid == 0 and hv:
        c_m[unsafe_offset=w_id * G + g] = m
        c_l[unsafe_offset=w_id * G + g] = l
    barrier()
    _merge_store[D, G, NW, IN](c_acc, c_m, c_l, o_ptr, part_ml, part_o, qbase, ((s * H + h) * NS + z) * G, NS)


# ------------------------------------------------------------------ CUDA-core decode
# Any D in {64, 128, 256}, any G, sm_75+. Lane t loads K and V row t of a page with
# 16-byte loads (int4 also prefetches the next page). K is consumed from registers
# (lane = token); V rows go through a padded per-warp shared buffer read column-wise
# (lane = dims); softmax weights are broadcast from shared memory.

@always_inline
def _lane_dim[D: Int, BITS: Int](lane: Int, i: Int) -> Int:
    """Output dim owned by `lane` in slot i (int4: matching low/high-nibble dims)."""
    comptime R = D // WARP
    comptime if BITS == 8:
        return lane * R + i
    else:
        comptime HR = R // 2
        return lane * HR + i if i < HR else D // 2 + lane * HR + (i - HR)


@always_inline
def _load_rows[NWD: Int](krow: I8P, vrow: I8P,
                         dk: Pointer[UInt32, MutUntrackedOrigin], dv: Pointer[UInt32, MutUntrackedOrigin]):
    var kp = krow.unsafe_bitcast[UInt32]()
    var vp = vrow.unsafe_bitcast[UInt32]()
    comptime for c4 in range(0, NWD, 4):
        var a4 = kp.unsafe_load[width=4, alignment=16](c4)
        var b4 = vp.unsafe_load[width=4, alignment=16](c4)
        comptime for j in range(4):
            dk[unsafe_offset=c4 + j] = a4[j]
            dv[unsafe_offset=c4 + j] = b4[j]


def kush_decode[D: Int, BITS: Int, G: Int, NW: Int, IN: DType](
    q: Pointer[Scalar[IN], MutAnyOrigin], o_ptr: Pointer[Scalar[IN], MutAnyOrigin],
    cache: I8P, block_stride: Int32, head_stride: Int32,
    tail_k: Pointer[Scalar[IN], MutAnyOrigin], tail_idx: I32P,
    block_table: I32P, seq_lens: I32P, max_pages: Int32, hkv: Int32, sm: Float32,
    n_splits: Int32, part_ml: F32P, part_o: F32P,
):
    comptime assert D == 64 or D == 128 or D == 256, "D must be 64, 128 or 256"
    comptime R = D // WARP
    comptime HR = R // 2
    comptime DC = row_bytes[D, BITS]()
    comptime NWD = DC // 4
    comptime SROW = NWD + 4                   # padded shared row stride (words)
    comptime STAGE = P * SROW
    comptime PREFETCH = BITS == 4
    comptime HALF = Float32(1 << (BITS - 1))
    comptime SCR = max(NW * STAGE, NW * G * D)
    comptime TA = 4 * size_of[Scalar[IN]]()
    comptime VQ = off_vq[D, BITS]()
    var s = Int(block_idx.x)
    var h = Int(block_idx.y)
    var z = Int(block_idx.z)
    var NS = Int(n_splits)
    var H = Int(hkv)
    var w_id = Int(thread_idx.x) // WARP
    var lane = Int(thread_idx.x) % WARP
    var n = Int(seq_lens[unsafe_offset=s])
    var tail_n = n % P
    var rng = _split_range(n // P, NS, z)
    var bt = block_table.unsafe_offset(s * Int(max_pages))

    var qsm = stack_allocation[G * D, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var qs_all = stack_allocation[NW * G * D, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var scratch = stack_allocation[SCR, UInt32, address_space=AddressSpace.SHARED, alignment=16]()
    var wsh_all = stack_allocation[NW * P * G, Float32, address_space=AddressSpace.SHARED, alignment=16]()
    var c_m = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    var c_l = stack_allocation[NW * G, Float32, address_space=AddressSpace.SHARED]()
    var qbase = (s * H + h) * G * D
    _load_q[D, G, NW, IN](q, qbase, sm, qsm)
    var qs = qs_all.unsafe_offset(w_id * G * D)
    var vst = scratch.unsafe_offset(w_id * STAGE)
    var wsh = wsh_all.unsafe_offset(w_id * P * G)

    var lane_dims = stack_allocation[R, Int]()
    comptime for i in range(R):
        lane_dims[unsafe_offset=i] = _lane_dim[D, BITS](lane, i)
    var m = stack_allocation[G, Float32]()
    var l = stack_allocation[G, Float32]()
    var vbacc = stack_allocation[G, Float32]()
    var acc = stack_allocation[G * R, Float32]()
    var kbs = stack_allocation[G, Float32]()
    var sc4 = stack_allocation[G * 4, Float32]()
    var kr = stack_allocation[NWD, UInt32]()
    var vr = stack_allocation[NWD, UInt32]()
    var kn = stack_allocation[NWD, UInt32]()
    var vn = stack_allocation[NWD, UInt32]()
    comptime for g in range(G):
        m[unsafe_offset=g] = Float32.MIN
        l[unsafe_offset=g] = 0
        vbacc[unsafe_offset=g] = 0
        comptime for i in range(R):
            acc[unsafe_offset=g * R + i] = 0

    var lp = rng[0] + w_id
    comptime if PREFETCH:
        if lp < rng[1]:
            var r0 = _rec(cache, Int(bt[unsafe_offset=lp]), h, block_stride, head_stride)
            _load_rows[NWD](r0.unsafe_offset(lane * DC), r0.unsafe_offset(VQ + lane * DC), kn, vn)
    while lp < rng[1]:
        var nxt = lp + NW
        var rec = _rec(cache, Int(bt[unsafe_offset=lp]), h, block_stride, head_stride)
        var ksp = rec.unsafe_offset(off_ks[D, BITS]()).unsafe_bitcast[Float16]()
        var kbp = rec.unsafe_offset(off_kb[D, BITS]()).unsafe_bitcast[Float16]()
        var vsp = rec.unsafe_offset(off_vs[D, BITS]()).unsafe_bitcast[Float16]()
        var vbp = rec.unsafe_offset(off_vb[D, BITS]()).unsafe_bitcast[Float16]()
        comptime if PREFETCH:
            comptime for i in range(NWD):
                kr[unsafe_offset=i] = kn[unsafe_offset=i]
                vr[unsafe_offset=i] = vn[unsafe_offset=i]
            if nxt < rng[1]:
                var rn = _rec(cache, Int(bt[unsafe_offset=nxt]), h, block_stride, head_stride)
                _load_rows[NWD](rn.unsafe_offset(lane * DC), rn.unsafe_offset(VQ + lane * DC), kn, vn)
        else:
            _load_rows[NWD](rec.unsafe_offset(lane * DC), rec.unsafe_offset(VQ + lane * DC), kr, vr)
        # 1. fold K scale into q; K bias (minus HALF*scale for unsigned codes) -> 1 const per head
        comptime for g in range(G):
            kbs[unsafe_offset=g] = 0
        comptime for i in range(R):
            var d = lane_dims[unsafe_offset=i]
            var ksd = Float32(ksp[unsafe_offset=d])
            var kbd = Float32(kbp[unsafe_offset=d]) - HALF * ksd
            comptime for g in range(G):
                var qv = qsm[unsafe_offset=g * D + d]
                qs[unsafe_offset=g * D + d] = qv * ksd
                kbs[unsafe_offset=g] += qv * kbd
        var vs_t = Float32(vsp[unsafe_offset=lane])
        var vb_t = Float32(vbp[unsafe_offset=lane]) - HALF * vs_t
        comptime for c4 in range(0, NWD, 4):
            vst.unsafe_store[alignment=16](lane * SROW + c4, SIMD[DType.uint32, 4](
                vr[unsafe_offset=c4], vr[unsafe_offset=c4 + 1], vr[unsafe_offset=c4 + 2], vr[unsafe_offset=c4 + 3]))
        comptime for g in range(G):
            kbs[unsafe_offset=g] = warp.sum(kbs[unsafe_offset=g])
        syncwarp()
        # 2. K phase: lane = token, 4-wide accumulators per head, one reduction per page
        comptime for i in range(G * 4):
            sc4[unsafe_offset=i] = 0
        comptime for wj in range(NWD):
            var wv = kr[unsafe_offset=wj]
            comptime if BITS == 8:
                var f = _w2f(wv ^ XOR8)
                comptime for g in range(G):
                    var q4 = qs.unsafe_load[width=4, alignment=16](g * D + wj * 4)
                    comptime for k in range(4):
                        sc4[unsafe_offset=g * 4 + k] += q4[k] * f[k]
            else:
                var flo = _w2f((wv & NIB) ^ XOR4)
                var fhi = _w2f(((wv >> 4) & NIB) ^ XOR4)
                comptime for g in range(G):
                    var qlo = qs.unsafe_load[width=4, alignment=16](g * D + wj * 4)
                    var qhi = qs.unsafe_load[width=4, alignment=16](g * D + D // 2 + wj * 4)
                    comptime for k in range(4):
                        sc4[unsafe_offset=g * 4 + k] += qlo[k] * flo[k] + qhi[k] * fhi[k]
        # 3. page-granular online softmax; weights to shared for broadcast
        comptime for g in range(G):
            var x = kbs[unsafe_offset=g] + (sc4[unsafe_offset=g * 4] + sc4[unsafe_offset=g * 4 + 1]) \
                + (sc4[unsafe_offset=g * 4 + 2] + sc4[unsafe_offset=g * 4 + 3])
            var mo = m[unsafe_offset=g]
            var mn = max(mo, warp.max(x))
            var corr = exp(mo - mn)
            var e = exp(x - mn)
            l[unsafe_offset=g] = l[unsafe_offset=g] * corr + warp.sum(e)
            vbacc[unsafe_offset=g] = vbacc[unsafe_offset=g] * corr + warp.sum(e * vb_t)
            m[unsafe_offset=g] = mn
            comptime for i in range(R):
                acc[unsafe_offset=g * R + i] *= corr
            wsh[unsafe_offset=lane * G + g] = e * vs_t
        syncwarp()
        # 4. V phase: lane = dims; codes converted once per token, shared by G heads
        comptime for t in range(P):
            var codes = SIMD[DType.float32, R]()
            comptime if BITS == 8:
                comptime for wi in range(0, R, 4):
                    var byte_off = lane * R + wi
                    var f = _w2f((vst[unsafe_offset=t * SROW + byte_off // 4] >> UInt32(8 * (byte_off % 4))) ^ XOR8)
                    comptime for k in range(min(4, R - wi)):
                        codes[wi + k] = f[k]
            else:
                var byte_off = lane * HR
                var wv = vst[unsafe_offset=t * SROW + byte_off // 4] >> UInt32(8 * (byte_off % 4))
                var flo = _w2f((wv & NIB) ^ XOR4)
                var fhi = _w2f(((wv >> 4) & NIB) ^ XOR4)
                comptime for k in range(HR):
                    codes[k] = flo[k]
                    codes[HR + k] = fhi[k]
            comptime for g in range(G):
                var wt = wsh[unsafe_offset=t * G + g]
                comptime for i in range(R):
                    acc[unsafe_offset=g * R + i] += wt * codes[i]
        syncwarp()
        lp = nxt

    # tail page (exact K, V rows from its record): last split, warp that would take the next page
    if tail_n > 0 and z == NS - 1 and w_id == max(0, rng[1] - rng[0]) % NW:
        var tk = tail_k.unsafe_offset((Int(tail_idx[unsafe_offset=s]) * H + h) * P * D)
        var trec = _rec(cache, Int(bt[unsafe_offset=n // P]), h, block_stride, head_stride)   # tail V rows
        var valid = lane < tail_n
        comptime for g in range(G):
            var x = Float32.MIN
            if valid:
                var a4 = SIMD[DType.float32, 4](0)
                comptime for c in range(0, D, 4):
                    a4 += qsm.unsafe_load[width=4, alignment=16](g * D + c) * tk.unsafe_load[width=4, alignment=TA](lane * D + c).cast[DType.float32]()
                x = a4.reduce_add()
            var mo = m[unsafe_offset=g]
            var mn = max(mo, warp.max(x))
            var corr = exp(mo - mn)
            var e = exp(x - mn) if valid else Float32(0)
            l[unsafe_offset=g] = l[unsafe_offset=g] * corr + warp.sum(e)
            vbacc[unsafe_offset=g] = vbacc[unsafe_offset=g] * corr
            m[unsafe_offset=g] = mn
            comptime for i in range(R):
                acc[unsafe_offset=g * R + i] *= corr
            wsh[unsafe_offset=lane * G + g] = e
        syncwarp()
        for t in range(tail_n):
            comptime for g in range(G):
                var wt = wsh[unsafe_offset=t * G + g]
                comptime for i in range(R):
                    acc[unsafe_offset=g * R + i] += wt * _vdeq[D, BITS](trec, t, lane_dims[unsafe_offset=i])

    # merge warps; scratch aliases the V staging buffers
    barrier()
    var c_acc = scratch.unsafe_bitcast[Float32]()
    comptime for g in range(G):
        comptime for i in range(R):
            c_acc[unsafe_offset=(w_id * G + g) * D + lane_dims[unsafe_offset=i]] = acc[unsafe_offset=g * R + i] + vbacc[unsafe_offset=g]
        if lane == 0:
            c_m[unsafe_offset=w_id * G + g] = m[unsafe_offset=g]
            c_l[unsafe_offset=w_id * G + g] = l[unsafe_offset=g]
    barrier()
    _merge_store[D, G, NW, IN](c_acc, c_m, c_l, o_ptr, part_ml, part_o, qbase, ((s * H + h) * NS + z) * G, NS)
