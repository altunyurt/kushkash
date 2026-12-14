# Decode optimisation plan (v2)

Status: audit re-verified statically on 2026-12-06 (Mojo 1.2.0, CUDA 12.9 `ptxas`);
no GPU was available in this environment. GPU timings quoted below are the earlier
B200/A100 runs recorded in the repo and are not re-measured here.

Scope: the decode hot loop (`kush_decode_tc`, `kushkash/kush/gpu.mojo:634`) and the
build/dispatch machinery that selects it. The page format, write path, prefill path and
CPU kernels stay byte-compatible. Adjacent work (prefill re-unpack, rotation fusion) is
listed separately and is not part of the kernel budget.

Target: make int4 decode issue-light on Blackwell. On a B200 the kernel is issue-bound,
not DRAM-bound: `bench/decode_probe.py` measured 2.70 TB/s / 229.8 us against a
5.9 TB/s plain-copy ceiling, with arithmetic alone at 90% of kernel time.

## 0. Verdict

The v1 diagnosis stands: 42% of the page loop expands int4 to fp16, 18.5% moves
registers, and the tensor cores are 5%. The fix is still a new int8 `ldmatrix` + `IMMA`
kernel. The re-audit adds four things v1 missed or overstated:

1. **D=256 is pathological, not merely tight.** Every D=256 int4 tensor-core config uses
   255 registers and spills (G=1: 240 B, G=4: 224 B, G=8: 224 B). The page loop at
   D=256/G=8 is 1625 instructions with 73 spill loads/stores. The old kernel cannot be
   tuned out of this: the four register buffers alone are 256 registers at D=256.
2. **Scale staging costs a warp at D=256/G=7–8.** With staging, the block needs 50,160 /
   51,840 B at NW=2 and falls to NW=1; without it, 45,552 / 47,232 B fit at NW=2. This
   was a measured +15–18% win at D=128, but it has never been measured where it halves
   the warps.
3. **`STG` and `PREFETCH` are independent, but the code ties them.** Static experiment:
   D=256/G=8, staging off + register prefetch off → NW=2, 1368 loop instructions
   (vs 1625), 32 B spill (vs 224 B). D=256/G=4, prefetch off + staging on → 1658
   instructions (neutral) but zero spills. This is a cheap stopgap and a useful
   measurement axis, not the final fix.
4. **G=4 wastes 75% of the QK MMA rows**, and this does not change with int8. The rewrite
   is justified by instruction count, not by tensor-core utilisation. Do not budget a
   tensor-core speedup from it.

Plan in one line: land the measured sm_100 change (970 → 846), fix/measure the D=256
cliff, then build `kush_decode_tc8` (PV half first, then QK half) and retune split-K
from the new occupancy.

## 1. Baseline (static, reproducible here)

### 1.1 Page loop, instructions per warp per page

The loop is a backward branch span in the SASS; counts are the instructions in that span
(D=128 int4 fp16, G=4 unless noted). v1 counted 975; the exact 0.6.4 span is 970 (the
difference is the loop boundary, not a code change).

| config | arch | loop instr | regs | spill/stack | NW | smem (B) | thread instr/byte |
|---|---|---|---|---|---|---|---|
| D128 G4 int4 f16 | sm_80 | 881 | 222 | 0 | 4 | 43,648 | 5.95 |
| D128 G4 int4 f16 | sm_89 | 878 | 229 | 0 | 4 | 43,648 | 5.93 |
| D128 G4 int4 f16 | sm_90 | 957 | 212 | 0 | 4 | 43,648 | 6.47 |
| D128 G4 int4 f16 | sm_100a | **970** | **212** | 0 | 4 | 43,648 | **6.55** |
| D128 G4 int4 f16 | sm_120a | 966 | 212 | 0 | 4 | 43,648 | 6.53 |
| D128 G8 int4 f16 | sm_100a | — | 226 | 0 | 4 | 47,360 | — |
| D256 G1 int4 f16 | sm_100a | — | 255 | 240 B / 424+336 | 2 | 40,080 | — |
| D256 G4 int4 f16 | sm_100a | — | 255 | 224 B / 400+296 | 2 | 45,120 | — |
| D256 G8 int4 f16 | sm_100a | **1625** | **255** | **224 B / 380+324** | **1** | 32,576 | 5.56 |

D=128 page bytes = 2×32×64 + 4×128 + 4×32 = 4,736; D=256 = 9,344. The D=256 page loop
is 1625 instructions and contains `LDL 53 + STL 20` per page: the spills are in the hot
path, not the prologue.

sm_100a loop histogram (970): MOV 180, HADD2 176, PRMT 134, LOP3 66, FMUL 49, HMMA 48,
SHF 34, LDS 32, FADD 32, IADD3 23, CS2R 19, FFMA2 16, HMUL2 16, STS 16, LDSM 16, SEL 12,
LDG 10, SHFL 10, FFMA 10, MUFU 9. The v1 numbers (180 / 410 / 48 / 16) reproduce exactly.

### 1.2 The register ceiling is structural

Per lane, the four long-lived buffers are exactly the tile state:

| buffer | D=128/G=4 | D=256 (any G) |
|---|---|---|
| `kw` + `kn` (current + next K words) | 16 + 16 = 32 | 32 + 32 = 64 |
| `vw` + `vn` (current + next V words) | 16 + 16 = 32 | 32 + 32 = 64 |
| `afr` (`KT*8` fp16 halves, half zero) | 32 | 64 |
| `o` (`MT*4` fp32 accumulators) | 32 | 64 |
| **total** | **128** | **256** |

At D=128 the remaining ~84 registers are addresses, scales, the q fragments, `sacc`,
`pfr` and scheduling temporaries → 212. At D=256 the four buffers alone are 256, so the
compiler must cap at 255 and spill. No amount of loop tuning removes this; only removing
the buffers (the tc8 rewrite) does. For reference, 4 CTAs/SM at 128 threads needs
≤128 regs; 212 gives 2 CTAs, 226 still gives 2.

### 1.3 Shared memory and the D=256 warp cliff

`GpuConfig.decode_smem` (`_build.py:124`) mirrors the allocations:
`G·D·6` (q fp32 + fp16) + `NW·32·(D+8)·2` (V fp16 staging) + `G·32·4` (softmax
weights) + `2·NW·G·4` (merge m/l), plus, for int4 only, `NW·2·(4D+4·32)` for the scale
staging (`ssl`, `gpu.mojo:772`).

| D | G | bits | with staging NW/smem | without staging NW/smem |
|---|---|---|---|---|
| 128 | 4 | 4 | 4 / 43,648 | 4 / 38,528 |
| 128 | 8 | 4 | 4 / 47,360 | 4 / 42,240 |
| 256 | 4 | 4 | 2 / 45,120 | 2 / 40,512 |
| 256 | 7 | 4 | **1 / 30,912** | **2 / 45,552** |
| 256 | 8 | 4 | **1 / 32,576** | **2 / 47,232** |

The 16-byte rounding in `decode_smem` is already pinned by
`tests/test_build_cpu.py:20-28`; the two D=256 anchors above 49,152 B are the evidence
of the cliff, and `test_int4_scale_staging_drops_d256_g7_g8_to_one_warp` pins the
behaviour. This is not a regression from a code change; it is the cost of keeping the
staging unconditional. Treat it as a per-shape decision to be measured.

### 1.4 Reproduce

```bash
# PTX for one config (importlib: _build has no torch dependency)
uv run python - <<'PY'
import importlib.util, sys, tempfile
from pathlib import Path
spec = importlib.util.spec_from_file_location('b', 'kushkash/_build.py')
b = importlib.util.module_from_spec(spec); sys.modules['b'] = b; spec.loader.exec_module(b)
for D, B, G in [(128, 4, 4), (128, 4, 8), (256, 4, 1), (256, 4, 4), (256, 4, 8)]:
    cfg = b.GpuConfig(D, B, G, 'float16', 'sm_100a')
    with tempfile.TemporaryDirectory() as t:
        Path(f'/tmp/kk_{D}_{G}.ptx').write_text(b._emit_ptx(cfg, 'sm_100a', Path(t))['decode'])
    print(cfg.kernels()['decode'], 'warps', cfg.warps, 'smem', cfg.decode_smem(cfg.warps))
PY
BIN=$(dirname "$(find "${CUDA_HOME:-/usr/local/cuda}" "$HOME/.uv_cache" "$HOME/.cache" \
      -name ptxas 2>/dev/null | head -1)")          # any CUDA 12.9+ ptxas
for f in /tmp/kk_128_4 /tmp/kk_256_8; do
  "$BIN/ptxas" -arch=sm_100a -v "$f.ptx" -o "$f.cubin"
  "$BIN/nvdisasm" -c "$f.cubin" > "$f.sass"
done
```

The loop counter is a backward-branch span: parse `.L_x_N:` labels to addresses, find
`BRA` targets below the branch, take the span whose length is 500–2500 instructions and
whose span is closest to `0x3700` (the D=128 page loop). Add this as
`bench/static_audit.py` in Phase 0 so every change reports: loop instructions, the
histogram, registers, spills, smem, NW and thread instr/byte.

## 2. Audit findings

### 2.1 Unoptimal implementations (runtime cost, ordered)

1. **Nibble expansion in software** — `_load_page_tc` (`gpu.mojo:529-560`), `_w_to_h4`
   (`:399-407`), `_nib` (`:424-429`), V staging (`:885-900`), K B-fragments (`:901-915`).
   Each page converts K and V codes to fp16 with PRMT/HADD2/LOP3/SHF: 410 of 970
   instructions. It also doubles the V bytes written to shared memory (2 KB codes → 8 KB
   fp16 at D=128).
2. **K/V register double buffering** — `kw/vw/kn/vn` (`:750-753`) hold the current and
   next page's words and are copied every page (`:803-807`). At D=128 this is 64
   registers and 32 MOV/page; at D=256 it is 128 registers and 64 MOV/page, and together
   with `afr`+`o` it is the 256-register structural ceiling above.
3. **Zero-padded QK A rows** — `afr` stores `[a0,a1,0,0,a2,a3,0,0]` (`:880`) and uses
   `mma.m16n8k16` 32 times/page. With G≤8, rows 8–15 are always zero; with G=4 only 4 of
   the 16 rows are useful. The k dimension is *not* half empty (see 2.2). This is a
   tensor-core utilisation issue, not an instruction-count lever: 48 HMMA/page is 5%.
4. **Scale staging is a second pipeline** — `_issue_scales` (`:619-631`) copies
   `4D+4·PAGE` bytes per page per warp through its own 2-slot shared buffer (`:769-774`,
   `:826-836`). It is a measured win at D=128 (−15.6% A100, −17.8% B200 vs on-demand) and
   should be kept there, but it is what tips D=256/G=7–8 to one warp and it should be a
   per-shape `STG` flag, not an unconditional `BITS == 4`.
5. **Two copies of q** — `qsm` fp32 and `qh` fp16 (`:699-711`), plus MODE 6/7 padded
   copies (`:714-739`). The fp16 copy saves per-page conversions but costs `G·D·2` bytes
   (4 KB at D=256/G=8) and a second pass + barrier in the prologue. Drop it only with a
   measured replacement (rebuild fp16 from `qsm` per page, or fold the fragments into
   registers), not because the buffer is redundant by itself.
6. **Tail page is scalar and unvectorized** — `:961-999` loads exact K with 4-wide
   vectors and dequantizes V with `_vdeq` per (token, dim), reloading `vs`/`vb` for every
   element (`:191-204`). At `tail_n=31` the tail is roughly 8–9 page-loops of work on
   one warp; the block waits for it. The 128×4096 benchmark has `tail_n=0`, so this is
   invisible in the headline number and visible in real serving at `n % 32 != 0`.
7. **Split-K heuristic is occupancy-blind** — `Ops.splits` (`_ops.py:182-189`) targets
   `6*sms` blocks and a power of two, with no knowledge of `cfg.warps`, the D=256
   one-warp cliff, or the partial-buffer size. Retune after the new occupancy, and cap
   the number of splits by `work.numel()`, not only by pages.
8. **Prologue duplication** — `_load_q` does one pass + barrier; the `qh` copy then does
   a second pass over the same `G·D` values + barrier (`:706-711`). One pass can write
   both `qsm` and `qh` and reach one barrier. Prologue only, but free.

### 2.2 Corrections to v1 (do not propagate the wrong budget)

- **"Half the K-dimension is zero" is wrong.** `afr` has 4 of 8 halves zero, but those
  are the *row* halves (`a2,a3,a6,a7` = rows group+8), not k. The four lanes of a head
  group fill all 16 k slots (lane tid owns k = 2tid, 2tid+1, 2tid+8, 2tid+9). The waste
  is rows 8–15 always, and rows ≥G for G<8: QK has 16/G useful rows (4× waste at G=4).
  Consequence: `mma.m16n8k32` halves the *instruction count* by doubling k (16 → 32
  dims), not by removing padding, and it still uses only G/16 rows. Do not count a
  tensor-core speedup from tc8.
- **The v1 Phase 1 numbers are verified.** `origin/fewer-instructions` (`2edf106`,
  `b8b980e`): sm_100a loop 970 → 846, registers 212 → 226, sm_80/D128/G4 PTX
  byte-identical to 0.6.4 (verified with `cmp`; the commit claims sm_80/89/90 for all
  configs — add the hash test). The exact count is 846 here vs 851 in the commit text
  (boundary difference).
- **D=256 is worse than v1 implied.** v1 framed 128 registers as the double-buffer cost;
  the real issue is that 128 (buffers) + 128 (afr+o) = 256 at D=256, so every D=256
  config spills. See 1.2.
- **Dropping `qh` is not free.** It saves 4 KB of shared memory (which restores NW=2 at
  D=256/G=7–8) but costs per-page fp16 rebuilds. Gate it on ptxas + measurement.
- **2× unrolling is the only way to remove the buffer copy** (registers cannot be
  swapped at runtime). It saves 32/64 MOV/page but doubles the loop's SASS footprint
  (≈15.5 KB → ≈31 KB at D=128), which can thrash the instruction cache. Keep only if
  the measured net is >2%.

### 2.3 Dead code / probe machinery (compile-time removed; maintainability cost)

`kush_decode_tc` carries MODE 0–21 diagnostics inside the production function:

- `_blk` (`:589-595`), `_prefetch_scales_l1` (`:598-605`), `_touch_scales` (`:608-616`),
  `_clk`/`_tick` (`:410-422`), `sink`/`touch`/`touch_b` (`:757-778`), the MODE 1 block
  (`:839-854`), the MODE 10/11/13 output guard (`:1003-1005`), the clock tally
  (`:1025-1027`) and the seven `_tick` calls (`:825,838,884,900,919,945,958`).
- MODE docstring (`:641-655`) and assert (`:658-659`); MODE 12 and 16–19 are already
  retired, 6/7/20/21 are probe-only.
- `QP`/`QL`/`RSQ`/`RSH`/`qsp`/`qhp` (`:719-733`) and `qreg` (`:735-739`) are MODE 6/7.
- `PREFETCH` (`:669`), `STG` (`:674`), `CL` (`:675`) are compile-time switches layered on
  each other.
- `krec`/`vrec` (`:787-798`) exist only for MODE 3/4/8/9.

MODE 0 PTX is already DCE'd: deleting this does **not** speed up the current kernel.
Do it so the next kernel is not bolted onto a probe switchboard. Move the probe into
`bench/gpu_probe.mojo` (or a `probe` comptime package) and keep `gpu.mojo` MODE 0 only.

The CUDA-core `kush_decode` (`:1060-1260`) is not dead: it is the fallback for sm_75/76,
G>8 and D not a multiple of 128. Keep it and its tests.

### 2.4 Spaghetti tanglings

- Production, benchmark and fault-injection variants share one function. A new
  architecture path must be a **new function** (`kush_decode_tc8`), not another MODE.
- Scale prefetch (`STG`) and code prefetch (`PREFETCH`) are independent pipelines with
  different lifetimes; `STG` is currently derived from `PREFETCH`, which is why turning
  off code prefetch silently removes the scale staging. Decouple them and make both
  build-time `GpuConfig` fields.
- The double-buffer index `kpg` (`:770-836`) is computed manually and is easy to get
  wrong. The new kernel should use one two-stage pipeline with one buffer index.
- The tail condition `w_id == max(0, rng[1]-rng[0]) % NW` is duplicated in the CUDA-core
  kernel (`:1222`). Factor the tail decision into one helper before adding a third copy.
- `_build.decode_smem` (`:124-134`) manually mirrors `stack_allocation` order, including
  the 16-byte rounding hack (`:128-131`). It is pinned by `tests/test_build_cpu.py`; any
  new layout must extend that test, not just the formula.
- `kush_append`/`kush_write` are clean (32/56 regs, no spills, 4 KB shared); the write
  path is not the decode problem. `_quantize_k_page` reads each token twice (min/max
  pass, then code pass); it is a once-per-page cost and is not worth changing before the
  decode rewrite.

### 2.5 Build / dispatch (prerequisites, not optional)

- `_cuda.arch()` (`_cuda.py:111-113`) returns `sm_100`. `GpuConfig.tensor_cores` only
  checks `_sm >= 80`, so a new kernel would be emitted as `sm_100` and fail on
  `ldmatrix.b4x16`. Add a mapping used **only** by the new kernel:
  `sm_100 → sm_100a`, `sm_103 → sm_103a`, `sm_120 → sm_120a`; leave the old kernel's
  targets untouched.
- `gpu_modules` (`_build.py:240-244`) silently retries `sm_80` on `BuildError`. That
  excluded tc8 from the fallback and made the module scan follow what was emitted (a silent
  `sm_80` build would otherwise hide a missing feature and
  produce a kernel the driver cannot run as intended).
- `GpuConfig.kernels()` (`:145-155`) hardcodes `kush_decode_tc`; add the tc8 predicate
  (`bits == 4`, `D % 128 == 0`, `G <= 8`, arch mapped to a/e) and the `STG` flag, and
  include the new source file in `_build._key` (`:54-60`) so a source edit rebuilds.
- `pytest` anchors (`tests/test_build_cpu.py:20-28`) and the warp-count test
  (`:31-38`) must mirror the new layout; add tc8 anchors at D=128/256, G=1/4/8 and a
  test that `decode_smem == ptxas -v` bytes.

### 2.6 Adjacent, out of scope for this budget

- Prefill with history re-unpacks the whole history every chunk (`temp/yetto.md` #1:
  up to ~8× waste at 32k in 2k chunks). That is a planner/unpack issue, not this loop.
- Rotation (`kush_fwht`) is two extra GEMMs per layer per step; fold it into the decode
  prologue/epilogue only after the decode kernel is at the copy ceiling (Phase 4).
- The write path is called once per token; its 4 KB shared staging and barrier are fine.

## 3. Optimisation plan

### Phase 0 — make every change measurable (0.5 day)

1. Add `bench/static_audit.py`: emit PTX for a config matrix, run `ptxas -v`/`nvdisasm`,
   print the loop span, histogram, regs, spills, smem, NW and instr/byte. This is the
   recipe in 1.4, committed.
2. Freeze the baseline: record the 1.1 table for D=128/G=4 and D=256/G=8, bits 4/8,
   fp16/bf16, sm_80/89/90/100a/120a. Store the SASS hashes for the frozen PTX.
3. Set gates before coding:
   - tc8 ≥ 5.5 TB/s and ≥ 80% of copy on B200 at 128×4096;
   - math ≤ loads (stop being issue-bound);
   - D=128: ≤ 80 regs, ≥ 4 CTAs/SM, 0 spills; D=256: ≤ 128 regs, ≥ 4 CTAs/SM
     (2 warps/block), 0 spills;
   - no regression > 3% on A100 40/80, L4, H100, RTX PRO 6000 with the old kernel.
4. Run the existing `MODE 24` (s8 QK) on the B200 branch before the rewrite. It removes
   the QK expansion but leaves V; its measured delta is the lower bound for the QK half
   and tells us whether to land PV first.
5. Test commands: `uv sync --extra test && uv run pytest -q` (CPU) after every change;
   on the GPU box `uv run pytest tests/test_gpu.py -q` plus `bench/decode_probe.py`
   with interleaved A/B variants and at least three rounds.

### Phase 1 — no-regret wins and the D=256 cliff (2–4 days)

1. **Port the measured sm_100 changes** (`2edf106` then `b8b980e`, not the MODE 24
   commit): unpredicated q loads on sm_100+, D≤128, and PV into a fresh accumulator with
   one paired add. Static: 970 → 846 (−12.8%), regs 212 → 226; the commit reports
   sm_80/89/90 PTX unchanged (we verified sm_80/D128/G4 with `cmp`). This is a floor,
   not the solution.
2. **Decouple `STG` from `PREFETCH`** and make `STG` a `GpuConfig` field. Choose
   `(NW, STG)` lexicographically (prefer more warps; keep staging when it does not cost
   a warp). This is the clean fix for the D=256/G=7–8 cliff.
3. **D=256 stopgap (measure per shape):** for D≥256, disable the register prefetch
   (`PREFETCH = BITS == 4 and D <= 128`, only in `kush_decode_tc`; leave the CUDA-core
   kernel alone). Static effect at G=8 with staging off: NW=2, 1368 loop instr (−15.8%),
   32 B spill vs 224 B. At G=4 with staging on: 1658 instr (neutral) but 0 spills vs
   224 B. Do not ship both changes blind: the exposed page-load latency may cost more
   than the spills save. Gate on B200/G=4 and G=8 at 128×4096 and 16×16384.
4. **Vectorize the tail:** hoist `vs`/`vb` per token and expand V 4 dims per load
   (`_codes_row`/`_w_to_h4`) instead of `_vdeq` per element; keep the exact K dot. Gate
   at `n=4095` (tail 31) vs `n=4096`; expected 3–4× fewer tail instructions and a
   measurable win only when `n % 32 != 0`.
5. **Optional 2× unroll** of the page loop to remove `kw←kn`, `vw←vn` (−32 MOV at
   D=128, −64 at D=256). Registers unchanged. Reject if the doubled loop footprint
   (>30 KB SASS) raises I-cache misses; measure, do not assume.
6. **Merge the q prologue** (`qsm` + `qh` in one pass, one barrier) and **retune
   `Ops.splits`** after 2/3: target blocks = `sms * CTAs/SM`, not `6*sms`; cap splits by
   the partial buffer. These are small and safe.

Exit gate: MODE 0 PTX on sm_80/89/90 is byte-identical to 0.6.4 (hash test); sm_100+
differs only by the ported changes; D=128 no spills; D=256 either no spills or a
documented, measured choice.

### Phase 2 — the real fix: int8 `ldmatrix` + `IMMA` decode (1–2 weeks)

New entry point `kush_decode_tc8`, int4 only, D%128==0, G≤8, sm_100a/sm_103a. Page
format unchanged; K/V remain 32-token rows of signed int4; scales/biases fp16. Follow
`docs/sm-arch-decode.md`. Verified with `ptxas` 12.9 (this run): the four instructions
assemble on sm_100a:

| PTX | SASS | use |
|---|---|---|
| `ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64` | `LDSM.U4x16P64TO8.M816.2` | K, B operand |
| `ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64` | `LDSM.U4x16P64TO8.MT1616.2` | V^T, A operand |
| `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` | `IMMA.16832.S8.S8.SAT` | QK |
| `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32` | `IMMA.16832.U8.U8.SAT` | PV |

The `m8n16` form returns 2 `.u32` registers; the `m16n16.trans` form returns 4. This is
the kind of detail that fails silently in Mojo; add a tiny assemble test for both.

**Staging (per page, K and V):**
1. 4× `LDG.128` per lane per tensor from the row-major codes (16 bytes = 2 chunks).
2. XOR each 32-bit word with `0x88888888` (one `LOP3` per word): signed nibble `c` →
   unsigned `u = c + 8`. 32 `LOP3`/lane for K+V.
3. 8× `STS.128` per tensor into the padded plane-major tile (one byte-chunk per 16-byte
   slot; the second 8 bytes are pad and may hold the neighbouring chunk). 16 `STS` total.
   That is ~56 warp instructions/page for K+V, versus ~410 for expansion.

**Exact corrections (no extra reductions):**
- With `q8 = round(q·sm·s_k / α)`: `score = α·Σ(q8·u) + dot(q·sm, b_k')`, where
  `b_k' = b_k − 8·s_k`. (v1 wrote `(1/Sq)`; define α so the sign is unambiguous.)
- With `P = exp(score−m)·s_v`, `p8 = round(P / β)`:
  `output = β·Σ(p8·u) + Σ(exp(score−m)·b_v')`, `b_v' = b_v − 8·s_v`. `vbacc` keeps `b_v'`.
- Q is int8 per (page, q head); P is u8 per (page, q head). If per-head Q is too coarse
  when `k_scale` varies, use one Q scale per 32-dim group and rescale four QK partials;
  if P is too coarse, split P hi/lo or keep PV fp16. Neither changes the page format.

**Sizing:**
- D=128: K+V tiles 4 KB per 16-token tile, double-buffered 8 KB/warp; 4 warps = 32 KB
  plus scales (~5 KB) and tail scratch (~3 KB) → ≈40 KB, fits 48 KB.
- D=256: K+V tiles 8 KB per tile, double-buffered 16 KB/warp; 2 warps = 32 KB plus
  scales/tail → ≈42 KB. Target 4 warps at D=128 and 2 at D=256; do not assume 4 at
  D=256.
- Registers: D=128 target ≤80 (Q fragments 16, o 32, P 4, sacc 8, ~20 overhead);
  D=256 target ≤128 (Q 32, o 64, P 4, sacc 8, ~20). The v1 "≤80 / 4 CTAs" applies to
  D=128 only; D=256 with 2 warps and ≤128 regs gives ≥4 CTAs/SM.

**Land it in two measured halves:**
- **2a, PV first:** V staged via `ldmatrix.m16n16.trans`, P u8, `IMMA.u8`. This removes
  the V expansion (the larger shared-memory cost: 8 KB → 4 KB at D=128) and proves the
  ldmatrix/transpose/IMMA plumbing with a smaller change.
- **2b, QK:** K via `ldmatrix.m8n16`, Q int8 pack per page, `IMMA.s8`. This removes the
  remaining K expansion and the zero-padded `afr` (32 regs at D=128, 64 at D=256).

**Dispatch:** only `bits==4`, `D%128==0`, `G<=8`, target mapped to `sm_100a`/`sm_103a`.
`sm_120a` compiles but is **not** dispatched by default (RTX PRO 6000 is DRAM-bound;
requires a measured tc8-vs-tc run first). Everything else stays on `kush_decode_tc`.

**Build:** `.maxnreg 80` (D=128) / `.maxnreg 128` (D=256) or measured tighter; spills
are a build error for this path. Update `decode_smem`, the ptxas anchors, the warp test,
and the PTX-hash test.

**Tail:** keep the exact fp16/bf16 K path and the record's V rows; do not change its
arithmetic. First keep it in tc8 (simpler correctness); move it out only if the
divergent warp is measurable (Phase 3).

### Phase 3 — pipeline / occupancy tuning (2–3 days, after tc8 is correct)

- Measure 2 vs 3 vs 4 CTAs/SM and 2 vs 4 warps; keep the fastest correct point per shape.
- Tune prefetch distance to DRAM latency (two 16-token tiles, a third only if smem
  allows). Do not add code registers.
- Move the exact-K tail out of the page loop (separate launch or a specialised last
  warp) so the long-context loop has no divergent tail branch.
- Re-derive `Ops.splits` from the new occupancy and cap it by the partial buffer.
- Only at the copy ceiling: consider `cp.async.bulk`/TMA for the raw page copy. Note it
  cannot apply the XOR or the 8+8 padding; it would need a compute pass or the future
  `ldmatrix.s8.s4` (PTX 9.4). Do not put TMA on the critical path before that.

### Phase 4 — optional, measure before doing

- Fold the Walsh-Hadamard rotation of q and the output into the decode kernel (saves two
  cuBLAS launches per layer per step). End-to-end only; not part of the kernel budget.
- Stored int8 fallback on B200: only if tc8 cannot beat 5.04 TB/s. It costs 1.86×
  traffic/capacity; a safety net, not the plan.
- Do not change the page codec to e2m1/FP4 this round.

## 4. Validation gates (each can stop the work)

1. **Static/SASS:** tc8 assembles for sm_100a/sm_103a; the four instructions appear;
   no `__local_depot`; D=128 regs ≤80, D=256 ≤128; smem ≤48 KB; old-kernel PTX on
   sm_80/89/90 byte-identical to 0.6.4 (hash test).
2. **Correctness:** tc8 vs `kush_decode_tc` on the same pages, D=128/256, G=1/4/7/8,
   fp16/bf16, bits=4. Expected differences only from Q/P rounding (same order as the
   int8 emulator on `origin/tc5`: rel L2 ~1e-3, not a correctness failure). Tail
   matches exactly up to the same Q/P rounding.
3. **Kernel probe on B200:** tc8 ≥ 5.5 TB/s, ≥ 80% of copy, math ≤ loads; hard stop
   below 5.04 TB/s.
4. **No regression:** A100 40/80, L4, H100, RTX PRO 6000 run the old path and stay
   within 3% of 0.6.4. Also check D=256/G=4 and G=8 on the old path with the Phase 1
   stopgap (they currently spill).
5. **Quality:** paired WikiText-2 perplexity and GSM8K on Qwen3-8B-AWQ; |Δppl| < 0.02 vs
   the current int4 path and the GSM8K non-inferiority margin. If P u8 is too coarse,
   split P hi/lo or keep PV fp16; do not change K/V codes.
6. **End-to-end:** B200 with AWQ, FP8 and bf16 weights; report kernel and step time
   separately. Target kernel 105–125 us (from 229.8; the 5.9 TB/s copy ceiling puts the
   floor at ~105 us) and step ~95–100 ms (from 125 ms) with AWQ. Do not claim an
   end-to-end win the weight path prevents.

## 5. Risk register / rollback

| risk | mitigation / rollback |
|---|---|
| `ldmatrix.b4x16`/IMMA not expressible in Mojo 1.2 | Phase 0 assemble test; keep old kernel; if blocked, PV-only int8 with fp16 QK is still worth measuring |
| Q int8 per page loses accuracy | per-32-dim group scales; revert QK half; keep PV int8 |
| P u8 too coarse | P hi/lo two MMAs, or fp16 PV (tensor cores idle) |
| D=256 register budget | 2 warps + ≤128 regs; if not, keep D=256 on the old kernel (documented) |
| 2× unroll I-cache thrash | revert; keep the copy |
| D=256 stopgap exposes latency | revert to prefetch+staging per shape (measured choice) |
| silent sm_80 fallback | tc8 excluded from the fallback; the scan follows what was emitted (implemented) |
| measurement noise | interleaved A/B, ≥3 rounds, report spread; use `decode_probe`'s existing harness |

## 6. Expected result and effort

| | current | after Phase 1 | after Phase 2 (D=128) |
|---|---|---|---|
| Page-loop instructions/warp | 970 | 814–846 | 300–450 (calculated) |
| Registers | 212 | 226 | ≤80 (D=128), ≤128 (D=256) |
| CTAs/SM (B200) | 2 | 2 | 4–6 |
| Thread instr/byte | 6.55 | 5.5–5.7 | 2.0–3.5 |
| B200 kernel | 229.8 us, 2.70 TB/s | ~195–210 us | 105–125 us, 5.0–5.9 TB/s |
| B200 step (AWQ) | 125 ms | ~115 ms | ~95–100 ms |

Effort: Phase 0 0.5 d; Phase 1 2–4 d; Phase 2 1–2 wk (2a ≈ 3–4 d, 2b ≈ 1 wk);
Phase 3 2–3 d; Phase 4 optional. Phase 1 is a safe ~13–16% kernel win and should land
first. Phase 2 is the only path that removes the 42% conversion + 18.5% MOV tax and the
register ceiling. Phase 3 is tuning, not a new algorithm.

## 7. Rejected / do not repeat

- `mma.m16n8k64.s4`: `ptxas` emulates it (~223 SASS instructions); worse than the
  current expansion. Do not use.
- `ldmatrix.m8n16.s8.s4` (no XOR, no padding): needs PTX 9.4; Mojo 1.2 emits PTX 8.8.
  Revisit only when the toolchain moves.
- `tcgen05.mma kind::mxf4`: needs both operands e2m1, i.e. a new page codec.
- tcgen05 `kind::i8` prototype (`origin/tc5`): measured 6.29× slower in run 2 and still
  outside the 1.5× bar after the first fixes. Do not restart without a new stage tally.
- s8 QK over int4 codes without V expansion (`origin/fewer-instructions` MODE 24): only
  −8.1% instructions; it leaves the 42% V conversion and the register double-buffers.
  Use it as a measurement, not the plan.
- Stored int8 on A100/H100/H200: break-even above peak or marginal; keep int4.
- Removing the scale staging entirely: measured −15.6%/−17.8% at D=128; only disable it
  per shape when it costs a warp.
- TMA/`cp.async.bulk` for the padded/XOR page copy: cannot transform; it needs a compute
  pass. Keep LDG+LOP3+STS until `ldmatrix.s8.s4`.
- More warps or bank-conflict padding alone: measured; each just moves the limit.
- Changing the page format for this round: the page is the compatibility contract.

## 8. Definition of done

- `kush_decode_tc8` is the default on sm_100a/sm_103a for int4, D%128==0, G≤8; sm_120
  stays on `kush_decode_tc` unless a measured opt-in on RTX PRO 6000 shows a win.
- The old kernel is untouched and still selected everywhere else; its PTX on sm_80/89/90
  is identical to 0.6.4.
- B200: ≥5.5 TB/s, ≥80% of copy, math ≤ loads, 0 spills, D=128 ≤80 regs/4+ CTAs,
  D=256 ≤128 regs/4+ CTAs.
- Correctness, quality and no-regression gates above all pass.
- Production `kush_decode_tc` has no probe MODEs; diagnostics live in `bench/`.
- `bench/static_audit.py` reports the 1.1 table for every config.

## 9. State ledger (2026-12-06)

Verified here (no GPU):
- 0.6.4 SASS loop counts/registers/spills/smem for sm_80/89/90/100a/120a, D=128/G=4;
  registers/spills/smem for D=256/G=1,4,8 and D=128/G=8; the D=256/G=8 loop count
  (table 1.1).
- The structural 256-register ceiling at D=256 and the 224–240 B spills on every D=256
  config.
- The scale-staging warp cliff at D=256/G=7–8, with and without-staging smem numbers.
- The `fewer-instructions` diff: sm_100a 970 → 846, regs 212 → 226;
  sm_80/D128/G4 PTX `cmp` identical.
- The four tc8 PTX instructions assemble to the expected SASS on sm_100a (m8n16 = 2
  registers, m16n16.trans = 4).
- The D=256 stopgap static experiment: G=8 staging-off + prefetch-off → NW=2, 1368
  instructions, 32 B spill; G=4 prefetch-off + staging-on → 1658 instructions, 0 spill.

Not verified here (needs the GPU box):
- B200/A100 kernel times, copy ceiling, math/loads split, MODE 24 runtime, ppl/GSM8K.
- Whether the D=256 stopgap's exposed latency is cheaper than the spill traffic.
- The 2× unroll's I-cache effect.
- The exact tc8 instruction count (300–450 is calculated, not measured).

Repo state: `main` at `bc05b9c` (0.6.4); `origin/fewer-instructions` at `13d2394`
(cherry-pick `2edf106`, `b8b980e`, not `13d2394`). The torch import in this environment
fails on `libcublasLt`; the static audit only needs `mojo` + `ptxas`.

Next actions, in order:
1. Commit `bench/static_audit.py` and the SASS hashes (Phase 0).
2. Cherry-pick the two measured commits; run the B200/A100 probe.
3. Implement the `STG`/`PREFETCH` decoupling and the D=256 stopgap; measure G=4/G=8.
4. Start tc8 with the PV half behind a build flag.

## 10. State ledger (2026-12-14, tc8 implemented - HISTORICAL, superseded by 11-13 and
docs/sm-100-issues.md)

`kush_decode_tc8` landed: `kushkash/kush/gpu.mojo` (new section before the CUDA-core kernel),
built by `_build.GpuConfig.kernels()` for int4 tensor-core configs on `sm_100`/`sm_103`
(`get_gpu_target` maps both to the `a` targets; verified `.target sm_100a` / `sm_103a`),
dispatched from `_ops.Ops` behind `KUSHKASH_TC8=1` (off until the B200 gates pass). The old
`kush_decode_tc` and every other build are untouched; page format unchanged.

Verified here (no GPU, Mojo 1.2.0 + ptxas 13.3 from the dev box's triton bundle; the
earlier sm-arch-decode run used ptxas 12.9 - both agree on the instruction set):
- Emission path: `inlined_assembly` in Mojo 1.2 supports ONE output register only; the
  two/four-register ldmatrix and the four-register mma use `__mlir_op.pop.inline_asm` with
  `_type=Tuple[...]`. Without tied constraints the mma C operands are silently dropped
  (uninitialized D); the helpers use `=r,...,0,1,2,3` ties — verified in the PTX.
- Fragment layouts re-derived from the PTX ISA 9.5 text + figures (OCR) + cute's
  copy_traits: m8n16.x2 thread t gets nibbles 4(t%4)..+3 of the slot addressed by threads
  t/4 and 8+t/4 = exactly b0/b1; m16n16.x2.trans gives exactly a0..a3; addresses are
  2-row token pairs (32 contiguous bytes) - SUPERSEDED by section 12: one 16-byte row
address per lane. See the corrected docs/sm-arch-decode.md.
- b4x16_p64 expands UNSIGNED (LDSM.U4...), so the 0x88-per-byte XOR + bias folding
  (b_k' = b_k - 8*s_k, b_v' = b_v - 8*s_v) is exact; no per-page 8-sum needed.
  SUPERSEDED by section 12 (B200 probe): the nibble order is memory-interleaved, not
  "8 lows then 8 highs", and m16n16.x2.trans takes one 16-byte row address per lane.
- sm_100a ptxas: D=128/G=4: 932 loop instr (0.6.4: 970), 130 regs, 0 spills, 35,456 B smem;
  D=256/G=4: 177 regs, 0 spills, 37,440 B; D=256/G=8: 166 regs, 0 spills, 25,664 B;
  sm_103a: identical to sm_100a. All four instructions present, no `__local_depot`.
- `tests/test_build_cpu.py`: tc8 dispatch, smem-fit and PTX-emission gates (379 passed).

Known gaps (measured round, in order):
1. The Q quantize is single-pass (products stashed in registers) and the scale block
   rides cp.async; D=128 loop 928 instr at 137 regs / 0 spills (was 1053 / 136). The
   remaining instruction budget: the quantize math itself (~250) and the pack path.
2. D=128 sits at 137 regs (3 CTAs/SM at 128 threads; the target is <=128 / 4 CTAs).
3. No tile double-buffering yet (single-buffered pages; the code-load latency is
   exposed) - Phase 3.
4. QK A rows 8-15 stay zero (16/G row utilization) - accepted, not an instruction lever.
5. Runtime gates still pending: correctness vs the fp16 path, ppl/GSM8K, B200 probe
   loads >= 80% of copy, and the tc8-vs-tc comparison on RTX PRO 6000 if ever dispatched.

## 11. State ledger (2026-12-14, first B200 run + review fixes - HISTORICAL, superseded by
12-13 and docs/sm-100-issues.md)

The first B200 run (bench/tc8_check.py) failed correctness: max abs diff ~20 vs the fp16
kernel on all three shapes. A code review found five real bugs, all fixed (0df363d..HEAD):
1. The PV P fragment shuffles for tid 2/3 read lanes 4g+4 / 4g+5 (head g+1's P) and the
   wrong pf half. Token 4tid+j lives in lane (g, (2tid + j//2) % 4), pf[tid//4], bytes
   (tid//2 % 2)*2 .. +1: shuffles now use lanes 4g + 2tid%4 / +1 and shift by 16*(tid//2).
2. The beta reduction missed xor 4, so the P u8 scale was per-head-parity; added.
3. Lanes with g >= G pollute beta with exp(0)*s_v; pmax / pv now guarded by hv.
4. The 8-wide fp16 scale loads were 8-byte aligned for tid 1/3 (UB) and the tid 3 one
   over-read past the scale arrays at the last chunk; back to scalar loads.
5. The sm_80 fallback in gpu_modules emitted decode_tc8 for sm_80 (its ldmatrix/IMMA are
   sm_100a-only) - the fallback build would fail; the fallback now excludes tc8.
Also: the tc8 PTX test skips properly when mojo is missing; dead `round` import removed.

Static gates re-verified after the fixes (Mojo 1.2 + the dev box's ptxas 13.3, no GPU):
D=128/G=4: 130 regs, 0 spills, 0 B stack, 35,456 B smem; D=256/G=4: 177 regs; G=8: 168
regs, both 0 spills; loop ~1031 instr (scalar scale loads; vectorizing them demoted the
SIMD to local memory, re-measure on the box). tests/test_build_cpu.py: 379 passed.

Still open: the ldmatrix b4x16_p64 nibble order / m16n16.trans address semantics are
hardware behavior the docs do not pin down; bench/tc8_ldsm_probe.py dumps them in one run
(its --selftest records the B200-measured semantics). bench/static_audit.py remains unbuilt
(Phase 0). Re-run tc8_check after the probe run and the next fix.

## 12. State ledger (2026-12-14, probe dump decoded, kernel fixed)

The B200 probe dump (bench/tc8_ldsm_probe.py) settled both open questions, and a second run with
the fixed lane*16 probe confirmed the per-lane row-address model directly:
1. Nibble expansion order = memory order (byte v//2, low then high): values interleave
   low/high dims. `_tc8_dim` and the Q quantize / alpha / kbs / tail / merge dims fixed.
2. m16n16.x2.trans takes one 16-byte row address per lane (matrix 0 = lanes 0-15, matrix 1
   = lanes 16-31); the earlier eight-32-byte-row-pairs model was wrong. The V address is
   now lane * 16 (each lane's own token row); the A fragment mapping was already right.
Also confirmed by the dump: m8n16.x2 exactly as implemented, unsigned expansion, and
(d0..d3) = the mma.m16n8k32 A fragment.
docs/sm-arch-decode.md corrected (both wrong claims). Static gates re-verified: D=128/G=4
130 regs, D=256/G=4 180, G=8 168, all 0 spills, 0 stack.

## 13. State ledger (2026-12-14, B200 run 2: correctness PASS)

Caveat (docs/sm-100-issues.md finding 1): this run predates the scale staging, single-pass Q
quantize and .maxnreg commits (82a37ac..64301da) - current HEAD needs a re-run; 'tile
double-buffering' below does not exist yet (the kernel docstring says so).

With the _stage4 lane fix, the fixed probe re-run, and the layout fixes in place:
- bench/tc8_check.py ALL PASS (max abs diff vs the fp16 kernel: 1.49e-2 at S=16/N=4096/G=4/D=128,
  2.41e-2 with a 27-token tail, 4.35e-2 at D=256/G=8 - the expected int8/uint8 quantization noise).
- Kernel time vs the fp16 kernel: 1.22x / 1.13x / 1.05x SLOWER (65.2/76.7/88.2 us; 1191/1012/434
  GB/s). Correctness first; the speedup is the measured-round work: single-pass Q quantize, the
  cp.async scale staging, tile double-buffering, and .maxnreg tuning (sections 10-12).

## 14. State ledger (2026-12-14, B200 run 3 with the optimizations)

tc8_check on current HEAD (staging + single-pass Q + spill-free .maxnreg):
- ALL PASS, diffs bit-identical to run 2 (1.49e-2 / 2.41e-2 / 4.35e-2) - the optimizations
  are numerically neutral as designed.
- Kernel time vs the fp16 kernel: 0.98x / 0.95x / 1.00x (was 1.22x / 1.13x / 1.05x in run 2):
  tc8 is now at parity or ahead at these small batches; GB/s 1486 / 1206 / 455.
- Still missing: the headline shape (S=128, N=4096), where the fp16 kernel is issue-bound at
  ~2.7 TB/s and the 2x was designed for; tile double-buffering (last planned Phase-3 item).

Next actions, in order:
1. On the B200 box: `KUSHKASH_TC8=1 python bench/tc8_check.py --only headline`.
2. If the headline ratio disappoints: tile double-buffering (16-token half-tiles, the Phase-3
   design), then the pack-path micro-opts.
3. Quality gates (ppl/GSM8K); then default decode_tc8 on sm_100a/sm_103a.
