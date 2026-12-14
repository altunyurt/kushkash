# Decode on sm_*: format + kernel decision (2026-12-03, verified)

Status: design decision. The B200/B300 fix is to let the shared-memory load unit expand
4-bit codes to 8-bit and transpose them, then use native int8 MMA. The page format does
not change. No GPU was available here; instruction availability and SASS were verified
with `ptxas` 12.9 / `nvdisasm` (PTX 8.8), and Mojo 1.2 was used to emit the PTX.

## Decision

| arch | examples | limiter | KV codec | decode kernel |
|---|---|---|---|---|
| sm_75 .. sm_86 | T4, A100 40 GB | DRAM | int4 | current CUDA-core / `mma` path |
| sm_89, sm_120 | L4, RTX PRO 6000 | DRAM | int4 | current `kush_decode_tc` |
| sm_90 | H100 / H200 | issue | int4 | current path; later `ldmatrix.s8.s4` |
| A100 80 GB | | issue/DRAM edge | int4 | current `kush_decode_tc` |
| sm_100 | B200 | issue | int4, unchanged | new `ldmatrix` + int8 kernel |
| sm_103 | B300 | issue | int4, unchanged | same source, `sm_103a` build |

One source, two decode instantiations. Selection by arch and roofline; the current kernel
stays the default everywhere else, so A100 / L4 / RTX PRO 6000 / H100 cannot regress.

## Verified instruction facts

For `sm_100a`, PTX 8.8, with the toolchain in this environment (assembly checked with ptxas;
fragment behavior measured on a B200 with `bench/tc8_ldsm_probe.py`, 2026-12-14):

| PTX | SASS | use |
|---|---|---|
| `ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64` | `LDSM.U4x16P64TO8.M816.2` | K as the B operand (QK) |
| `ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64` | `LDSM.U4x16P64TO8.MT1616.2` | V^T as the A operand (PV) |
| `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` | `IMMA.16832.S8.S8.SAT` | QK |
| `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32` | `IMMA.16832.U8.U8.SAT` | PV |

Measured fragment semantics (the B200 probe dump):
- The 16 nibbles of a code chunk expand in memory order: value v = byte v//2, low nibble first
  (unsigned). The values interleave low/high dims - the earlier "8 lows then 8 highs" note was
  wrong, and `_tc8_dim` in gpu.mojo encodes the interleaved order.
- `m8n16.x2`: 16 addresses (lanes 0-15), one 16-byte slot each; thread t gets nibbles
  4(t%4)..4(t%4)+3 of the slot addressed by thread t/4 (d0 = matrix 0) and of the slot addressed
  by thread 8 + t/4 (d1 = matrix 1): exactly the mma.m16n8k32.s8 B operand (b0, b1).
- `m16n16.x2.trans`: one 16-byte row address per lane - matrix 0 = lanes 0-15, matrix 1 = lanes
  16-31 (not eight 32-byte row pairs). (d0..d3) = the mma.m16n8k32 A operand exactly: rows g, g+8
  x cols 4tid..4tid+3 / 16+4tid..4tid+3. Lane L addresses token L's row.
  Caveat: the committed dump (ldsm_dump) came from the pre-fix probe, whose lanes 16-31 were
  clamped to one address - matrix 1 read that address for every row, which is what exposed the
  per-lane semantics. The fixed probe (lane*16) has not been re-run on the B200.

Two shortcuts do **not** exist here:

- Plain `mma ... m16n8k64.s4.s4` assembles but `ptxas` emulates it (~223 SASS instructions,
  including two `IMMA`), so it is worse than the current expansion. Do not use it.
- `ldmatrix.m8n16.s8.s4` (signed, no XOR, no padding) needs PTX 9.4. Mojo 1.2 emits PTX 8.8,
  so this is a future optimization, not the first implementation.
- `tcgen05.mma kind::mxf4` consumes native e2m1 but needs both operands e2m1, i.e. a new page
  codec. That is phase 2 at the earliest.

Mojo 1.2 accepts `sm_100a`, `sm_103a`, `sm_120a`; it rejects `sm_100f`. Build B200 at
`sm_100a` and B300 at `sm_103a` (they are not forward-compatible). `_cuda.arch()` returns
`sm_100`, so the new kernel needs an arch-selection fix before it can ship.

## Fragment mapping (the detail that matters)

`ldmatrix.m16n16.x2.trans` produces the **A**-fragment layout (16 rows x 32 k), not the B
layout. Use it for V, not for K:

- **QK:** S[heads x tokens] = Q[heads x dims] . K^T[dims x tokens].
  - A = Q, 16 heads x 32 dims, built in registers from int8 q.
  - B = K, 32 dims x 8 tokens. Load K from shared stored token-major with
    `m8n16.x2` (no transpose): matrix 0 is 8 tokens x dims 0-15, matrix 1 is the same
    8 tokens x dims 16-31; the two output registers are exactly B's b0-b7.
  - Per 32 tokens: 4 token groups x 4 dim groups = 16 `LDSM.x2` + 16 `IMMA` per page.
- **PV:** O^T[dims x heads] = V^T[dims x tokens] . P^T[tokens x heads].
  - A = V^T, 16 dims x 32 tokens. For each 16-dim chunk, one `m16n16.x2.trans` with
    matrix 0 = token rows 0-15 and matrix 1 = token rows 16-31 of that chunk: 8
    `LDSM.x2` + 8 `IMMA` per page.
  - B = P^T, 32 tokens x 8 heads. P is quantized to u8 and its B fragment is built in
    registers with a 4x4 lane transpose (two `shfl.bfly` stages on packed pairs, ~8
    instructions/page). `m8n16.b8` does not exist and 4-bit P would be too coarse.

This removes the 37% nibble expansion and most of the 18% MOV/staging, halves the MMA
count (m16n8k32 instead of m16n8k16), and moves K/V out of registers.

## Shared layout and staging

The page is unchanged: K and V are 32 token rows x 64 bytes; byte j holds dim j (low
nibble) and dim j+64 (high nibble). A 64-byte row is eight 8-byte chunks, each sixteen
4-bit values. The shared tile is plane-major: for each chunk `c` (0..7), 32 token rows of
16 bytes (8 code bytes + 8 pad bytes, the `b4x16_p64` format). For K this lets lanes 0-7
address 8 token rows; for V every lane addresses its own token row (`m16n16.x2` takes one
16-byte row address per lane, matrix 0 = lanes 0-15, matrix 1 = lanes 16-31 - measured).

Staging one page per tensor:

1. 4x `LDG.128` (16 bytes/lane) from the page row-major codes.
2. XOR each 32-bit word with `0x88888888`: two's-complement signed nibble c -> offset
   binary u = c + 8. Both nibbles of a code byte are signed, so the mask is 0x88 per
   byte, not 0x08. This is the only per-value transformation left: 16 `LOP3` per page
   per tensor (32 for K and V together).
3. 8x `STS.128` (or `STS.64` plus untouched padding) into the padded planes (8 data
   bytes + 8 uninitialized pad bytes).

That is ~56 warp instructions per page for K and V together (8 `LDG`, 32 `LOP3`,
16 padded stores), versus ~360 for the current nibble expansion. Double-buffer at
16-token tile granularity (about 4 KB/warp per tile, K and V included); four warps fit
comfortably under 48 KB with q and scales.

The 16 elements of a code chunk `c` expand in memory order (value v = byte v//2, low nibble
first): dims `8c + v//2` for even v and `D/2 + 8c + v//2` for odd v - low/high interleaved.
That permutation is harmless: build the Q int8 fragment in the same order and use the
inverse permutation when storing O (`_tc8_dim` in gpu.mojo). With PTX
9.4 / `ldmatrix.s8.s4` the XOR disappears and the hardware supplies signed codes
directly; Mojo 1.2 emits PTX 8.8, so that is a later optimization, not the first step.

The code prefetch registers (`kw`, `vw`, `kn`, `vn`, 64 registers today) disappear. The
new kernel loads straight to shared and targets <=64-80 registers, which allows 4 blocks/SM
(the B200 load probe reaches 5.9 TB/s there versus 4.1 at current occupancy).

## Exact corrections (no extra reductions)

The XOR gives u = c + 8. Fold the -8 into the existing biases:

- K: `b_k' = b_k - 8*s_k`; Q is quantized from `q*sm*s_k`, so
  `S = (1/Sq) * sum(q_int8 * u) + dot(q*sm, b_k')`. No per-page `sum(q)` step.
- V: `b_v' = b_v - 8*s_v`; P is quantized from `P' = exp(score-m)*s_v`, so
  `O = (1/Sp) * sum(p_int * u) + sum(exp(score-m) * b_v')`. The existing `vbacc`
  accumulator uses `b_v'`; no `8*L` term.

Q is int8 with a per-page/per-head scale; P is u8 with a per-page scale (V scale is per
token but shared by all query heads). The K/V codes are exact; only q/P rounding is new.
Q and P have 256/8-bit levels around a 4-bit cache, so the added error should be far below
the existing K/V quantization error. The tail page keeps the exact CUDA-core path.

Two quantizer fallbacks, both cheap because the tensor cores are idle: if per-head Q int8
is too coarse when `k_scale` varies widely across channels (rotation usually prevents
this), use one Q scale per 32-dim MMA group and rescale the four QK partial sums before
adding them; if P u8 is too coarse, split P into hi/lo and use two MMAs, or keep PV in
fp16 (twice the PV MMAs, plus ~12 CVT per page). Neither changes the page format.

## Arch selection

The new instructions exist only on architecture-specific targets, but no mapping is needed:
`get_gpu_target["sm_100"]` and `["sm_103"]` already emit `.target sm_100a` / `.target sm_103a`
in the current Mojo (verified by emitting tc8 PTX). Do not use `sm_100f`: Mojo 1.2 rejects it.
The `sm_80` fallback excludes tc8 and the module scan follows what was emitted (see finding 1
in docs/sm-100-issues.md).

## Instruction and time budget

Replacing expansion (37%), most staging/MOV (18%) and half the MMA count, and adding
~56 staging instructions, 24 `LDSM`, ~40 q-quantize/pack, and ~12 P-pack instructions,
gives a plausible **3.0-3.5 thread instructions/byte**, down from 6.59. At the measured
48% issue efficiency:

    B200 issue cap 37.2 T/s * 0.48 / 3.0..3.5 = 5.1 .. 6.0 TB/s

which is at or near the measured 5.9 TB/s load ceiling. If the freed registers lift issue
efficiency (the point of removing 64 code registers), the load ceiling is the limit. So:

| | today | new (calculated) |
|---|---|---|
| B200 kernel | 229.8 us, 2.70 TB/s | 105-125 us, 5.0-5.9 TB/s (ceiling-bound) |
| B200 step (AWQ) | 125 ms | ~95-100 ms, kernel ~20-26 ms |

The remaining B200 step is the AWQ weight path (~72 ms), outside kushkash. Report kernel
and step separately, and repeat with FP8/bf16 weights where the kernel share is larger.

## Answers to the open questions

1. **Which unit?** The shared-memory load unit, via `ldmatrix.b4x16_p64`, not wgmma or
   tcgen05 first. wgmma has no int4 input; tcgen05 native FP4 needs a new e2m1 codec.
   Follow with native int8 `mma.sync`.
2. **Change the page format?** No. The hardware expansion consumes the existing signed
   int4 codes, scales and biases. A write-time fragment layout alone leaves the 37%
   expansion and cannot close a 2.6x gap. e2m1 becomes interesting only with tcgen05;
   FP8 doubles traffic like int8 without the existing write path.
3. **Separate sm_100 kernel?** Yes: one source, per-arch instantiations. A single kernel
   cannot avoid either regressing A100/H100 (stored int8 bytes) or leaving B200 at 34%.
4. **Is B200 worth it?** Yes. The kernel is 39% of the step; 2x on it is ~1.25-1.35x on
   the step now, and more with FP8/bf16 weights. It is the only path from 1.14x to about
   1.4-1.55x auto. The AWQ weight cost is real but does not cancel the gain.

## Validation gates

- **PTX/SASS:** build the new instantiation for `sm_100a`; confirm the four instructions
  above appear and no `__local_depot` spill. Use `sm_103a` for B300.
- **B200 kernel:** `decode_probe` with the new path: loads >= 80% of copy and >= 5.5 TB/s;
  math < loads at real occupancy. If `ldmatrix` cannot beat 5.04 TB/s (stored-int8
  break-even), stop and use the fallback.
- **Correctness:** compare against the current fp16 path on the same pages. Only q/P
  rounding and the tail may differ.
- **Quality:** paired ppl and GSM8K against `kush4`/`auto` on Qwen3-8B-AWQ; stay inside
  |delta ppl| < 0.02 and the GSM8K non-inferiority margin. If P u8 is too coarse, split P
  into hi/lo and use two MMAs (tensor cores are idle, so the extra 5% is affordable), or
  use fp16 PV with V expanded by `ldmatrix`.
- **No regression:** run `decode_probe` on A100 80 GB, L4, RTX PRO 6000 and H100 with the
  current int4 kernel unchanged.
- **End-to-end:** B200 step with AWQ, FP8 and bf16 weights; kernel and step reported
  separately.

## Fallback

If `ldmatrix` cannot be emitted or does not beat 5.04 TB/s on B200, use stored int8
(`kush8`) on B200 only: no format change, no new expansion, but 1.865x traffic and 1.86x
capacity instead of 3.46x. Measured copy/loads make 1.17-1.39x plausible. Do not use stored
int8 on A100/H100/H200 (break-even above peak or marginal).

## Rejected

- Stored int8 on sm_90/sm_100 as the primary fix: 1.865x bytes, loses H100/A100 and
  capacity.
- int8 MMA on int4 codes without hardware expansion (`s8qk`): keeps the 37% expansion;
  measured +2.2% on B200.
- Plain `mma.sync` s4: emulated by `ptxas`, ~223 SASS instructions.
- More warps, bank-conflict padding, removing softmax/MMA, wave tuning, splitting QK:
  measured, each moves the limit to another stage.
- fp16 V / fp16 cache: removes expansion but doubles the main traffic.
- A single kernel for all archs: regresses one side of the roofline by construction.
