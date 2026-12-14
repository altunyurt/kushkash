# sm_100 branch audit (state)

Scope: `main..sm_100`, `3ece623` -> `64301da`. This run continues from the previous state
(`cc1d447`), audits the four later commits (`193de40`, `82a37ac`, `828bde2`, `64301da`) and
re-checks every earlier finding against current `HEAD`. No production code was changed by
this audit. This file is the state/report.

Commits in scope:

- `0df363d` decode: tc8 kernel, build dispatch, tests, docs
- `4eecfc1` bench: tc8_ldsm_probe
- `e8abe27` bench: probe pattern/selftest
- `2bac653` bench: probe callers / tc8_check GB/s
- `e33056c` decode: fix five tc8 bugs found in review
- `2fd48e8` docs: sm_100 branch audit findings
- `45f97bf` bench: probe tensor creation / output path, drop numpy
- `9d0935e` decode: nibble order + m16n16 address semantics from the B200 probe
- `1c328bd` build: fix the sm_80 fallback crash, gate tc8 on the opt-in, close audit findings
- `25e89fe` docs: B200 ldmatrix probe dump
- `cc1d447` decode: fix _stage4 missing lane offset; env-aware kernel caches; stale comments
- `193de40` docs: B200 run 2 - probe confirms lane*16 model; tc8_check ALL PASS
- `82a37ac` decode: tc8 scale staging via cp.async, as in kush_decode_tc
- `828bde2` decode: single-pass Q quantize (products in registers)
- `64301da` build: cap tc8 D=128 at 120 registers (.maxnreg), 4 CTAs/SM

## Verdict

The branch compiles (`uv run pytest -q tests/test_build_cpu.py`: **381 passed**) and
`ptxas-blackwell` assembles the emitted tc8 PTX. No syntax errors or undefined references
were found.

The four new commits **changed the tc8 kernel and build path after the only reported hardware
pass** (`193de40`): `82a37ac` adds cp.async scale staging, `828bde2` rewrites Q quantize to a
single pass, and `64301da` post-processes D=128 PTX with `.maxnreg 120`. No committed run or
test re-validates correctness/performance of the current kernel on hardware. Worse, the
`.maxnreg 120` cap **introduces ptxas register spills** on supported D=128 configurations
(G=8 fp16: 8 B spill; fp32 G=4: 56 B spill stores / 40 B spill loads), despite the code and
docs claiming 0 spills. `ldsm_dump` was replaced by a hand-written prose summary rather than
raw probe output, and the probe's `--selftest` never asserts expected fragments.

Static inspection of the new scale-staging and single-pass Q arithmetic finds the data
mapping internally consistent, but there is still no CPU/golden test for `_stage4`,
fragments, tail, Q single-pass indexing, or scale staging.

## Must fix

1. **Post-run kernel optimizations are unvalidated and docs misrepresent the B200 run**
   (`193de40` -> `82a37ac`, `828bde2`, `64301da`; `docs/optimization-plan.md:599-611`)

   The documented "B200 run 2: correctness PASS" happened at `193de40`, before the cp.async
   scale staging, single-pass Q quantize, and `.maxnreg` commits. The same section says the
   "speedup is the measured-round work: single-pass Q quantize, the cp.async scale staging,
   tile double-buffering, and .maxnreg tuning", but (a) those changes landed later and were
   not measured by that run, and (b) **tile double-buffering does not exist** — the kernel
   docstring (`kushkash/kush/gpu.mojo:1156`) still says `shortcut: no double-buffered tiles
   yet`. Section 13's next-actions still list these already-landed optimizations as pending.

   Fix: rerun `KUSHKASH_TC8=1 python bench/tc8_check.py` on B200/B300 with current `HEAD`
   (all shapes, tail included); record raw output; update/remove the run-2 claims and the
   false "tile double-buffering" statement.

2. **`.maxnreg 120` spills on supported D=128 configs and the test hides it**
   (`kushkash/_build.py:260-267,291-296`; `tests/test_build_cpu.py:112-136`)

   `_gpu_modules` applies `.maxnreg 120` to every `decode_tc8` with `head_dim == 128`
   (all G, all dtypes, sm_100a and sm_103a). `_maxnreg`'s docstring and commit `64301da`
   claim ptxas fits it with 0 spills, but actual `ptxas-blackwell` (`-arch=sm_100a -v`) on
   current emission gives:

   - D=128/G=4 fp16: 120 regs, 0 spills, 40,576 B smem (passes)
   - D=128/G=1 fp16: 120 regs, 0 spills, 38,560 B smem
   - D=128/G=4 bf16: 120 regs, 0 spills, 40,576 B smem
   - **D=128/G=8 fp16: 120 regs, 8 B spill stores + 8 B spill loads**
   - **D=128/G=4 fp32: 120 regs, 56 B spill stores + 40 B spill loads, 16 B stack**
   - D=256/G=4 fp16 raw: 245 regs, 0 spills, 42,048 B smem
   - D=256/G=8 fp16 raw: 235 regs, 0 spills, 27,968 B smem
   - D=256/G=4 bf16 raw: 246 regs, 0 spills, 42,048 B smem
   - **D=256/G=8 fp32 raw: 255 regs, 16 B spill stores + 16 B spill loads**

   Also, the `__local_depot` warning at `:292-293` runs **before** `_maxnreg`, so ptxas
   spills introduced by the cap are never warned. The test only emits D=128/G=4 fp16 and
   looks for `ptxas-blackwell`/`ptxas` on `PATH`; under `uv run` the Triton-bundled
   `ptxas-blackwell` is in `.venv/.../triton/backends/nvidia/bin`, not on `PATH`, so the
   spill assertion is silently skipped (as in this audit run). The test also never checks a
   post-processed sm_103a module or D=256.

   Fix: choose the cap per config/dtype from actual ptxas results (or only cap when
   spill-free), move the spill check after post-processing, surface `ptxas` from the
   environment/package (or make absence fail/skip loudly), and test the full claimed matrix.

3. **`ldsm_dump` is no longer raw evidence**
   (`ldsm_dump:1-20`; `bench/tc8_ldsm_probe.py:111-126`;
   `docs/sm-arch-decode.md:24-25,34-46`; `docs/optimization-plan.md:585-597`)

   `193de40` replaced the 135-line raw terminal paste with a 20-line hand-written summary
   that claims to be the "post-fix probe (lane*16 addresses, 2026-12-14, run 2)" dump but
   contains no `t00..t31` rows and cannot be reproduced from the probe output format. Its
   slot-identity examples are consistent with `p_slot()` under the stated mapping (`t04` =
   g 1, tid 0: nibble 1 = byte-0 high nibble of slots 16..19 = 1,1,1,1), but the file is
   still an unverifiable summary, not the probe dump. `--selftest` still only prints
   "see the comment above selftest()" and does not assert any expected `d0..d3` values.

   Fix: commit actual raw probe output (or generate it in docs from the probe), and add real
   expected-fragment assertions to `--selftest`. Remove `ldsm_dump` from the repo root.

4. **Stale/wrong comments inside tc8 remain**
   (`kushkash/kush/gpu.mojo:1053-1054`; also `:1050`, `:1226-1228`)

   - `:1053-1054` still says the PV B-fragment shuffles read lanes `(2tid, 2tid+1)`; the
     actual source lanes are `4*g + (2*tid) % 4` and `+1` (`:1332-1337`). Previous finding 3
     was not fixed.
   - `:1050` says `m16n16.x2.trans` is "B200-measured"; the only committed run-2 evidence is
     the hand-written summary in finding 3. Keep the claim only after fixing that evidence.
   - `:1226-1228` comment says "one pass over this lane's D/4 dims" and then quantize reuses
     `qp`; the single-pass indexing is internally consistent, but the comment still says
     "one pass" while the code now has two compute loops (alpha pass + reuse). Minor wording.

5. **`decode_smem()` still models only `kush_decode_tc`**
   (`kushkash/_build.py:131-155`; `tests/test_build_cpu.py:87-99`)

   `GpuConfig.warps` is still chosen from the old-kernel `decode_smem` formula. tc8 allocates
   `2*NW*CHUNKS*512 + G*D*4 + G*PAGE*4 + 2*NW*G*4 + NW*2*(4*D+4*PAGE)` bytes per block. The
   test now duplicates that full formula (including scale staging) but still does not model
   Mojo's 16-byte alignment padding for `ssl` when `c_m + c_l` is not 16-byte aligned, and it
   does not make `warps` tc8-aware. Current shapes fit (latent), but a layout/dtype change
   can overcommit static shared memory at launch.

   Fix: teach `decode_smem`/`warps` about tc8 (or make the test assert actual ptxas smem
   bytes) and remove the hand-duplicated formula from the test.

6. **Docs still contain conflicting/false claims and stale ledgers**

   - `docs/sm-arch-decode.md:57-59`: still says "`_cuda.arch()` returns `sm_100`, so the new
     kernel needs an arch-selection fix before it can ship", contradicting lines 139-145 and
     actual `get_gpu_target` mapping.
   - `docs/sm-arch-decode.md:48`: "Two shortcuts do **not** exist here" is followed by three
     bullets.
   - `docs/optimization-plan.md:252-254`: still says the silent `sm_80` fallback "must be a
     hard error for tc8"; code deliberately excludes tc8 from the fallback instead.
   - `docs/optimization-plan.md:479`: definition of done says tc8 is "the default on
     sm_100a/sm_103a"; code is opt-in (`KUSHKASH_TC8=1`, default off).
   - `docs/optimization-plan.md:136,274,487,516`: promise/reference `bench/static_audit.py`,
     which does not exist.
   - `docs/optimization-plan.md:378-380,438`: promise spill build errors and a PTX-hash test
     that do not exist (and the new `.maxnreg` path spills on some configs).
   - Historical ledgers `:521-611` are stale/contradictory: section 10 says tc8 is built for
     all int4 sm_100/103 configs (now env-gated) and quotes old register/smem counts; section
     11 says 379 tests and old 130/177/168 regs; section 12 says D=256/G=4 180 regs (current
     ptxas after the single-pass Q change is 245; section 10 says 177); section 13 attributes
     future optimizations to the run-2 measurement and claims non-existent tile
     double-buffering. Pick one policy for fallback/default and update all ledgers once.
   - `docs/sm-arch-decode.md:130-131`: "The tail page keeps the exact CUDA-core path" is
     stale/misleading; tc8 has its own tail path (`gpu.mojo:1352-1397`), not the CUDA-core
     kernel, though it uses `_vdeq` exact arithmetic.
   - `kushkash/_build.py:46`: `mojo_exe()` still tells users `pip install mojo` (>= 1.1)
     after `pyproject.toml` raised the minimum to `>= 1.2`.
   - `README.md` env table (`:512-518`) does not document `KUSHKASH_TC8`; the opt-in is only
     discoverable in planning docs/tests.

## Should fix

7. **tc8 static/correctness gates are still weak**
   (`tests/test_build_cpu.py:102-136`; `bench/tc8_check.py:88-96`)

   - No CPU/golden test for `_stage4` token-row addressing, fragment index coverage,
     single-pass `qp` mapping, scale staging copy offsets, or tail arithmetic.
   - PTX test compiles only D=128/G=4 fp16; no D=256/G=8, bf16, or fp32.
   - ptxas spill gate is skipped when `ptxas` is not on `PATH` (normal `uv run` env) and only
     checks `"0 bytes spill stores"`, not loads/stack; it does not exercise `_gpu_modules`
     post-processing on sm_103a.
   - No test covers the `KUSHKASH_TC8` toggle for `_cuda._kernels` (only `_build._gpu_modules`
     is tested); a regression in the cuda cache key would not be caught.
   - `bench/tc8_check.py` covers only three fp16 shapes; missing bf16/fp32, G=1/7, D=256/G=4;
     tolerance 5e-2 is close to the reported 4.35e-2 max diff on `wide256`; compares only
     max-abs on one random query, not repeated seeds/relative error.
   - `bench/tc8_ldsm_probe.py --selftest` still has no expected-fragment assertions.

8. **Env-aware caches use the raw env string and read it twice**
   (`kushkash/_build.py:169-174,270-274`; `kushkash/_cuda.py:105-111`;
   `kushkash/_ops.py:59-60`)

   `gpu_modules` and `kernels` key on the raw string from
   `os.environ.get("KUSHKASH_TC8")` while `cfg.kernels()` only enables tc8 for exactly
   `"1"`. Unset, `"0"`, `"false"`, etc. create separate lru/cache directories/kernel loads
   for the same kernel set; `_gpu_modules`/`_kernels` also re-read the environment through
   `cfg.kernels()`/`gpu_cache_dir()` rather than using the key value. Toggling in-process
   also leaves old `Kernel` modules cached. Prefer a `GpuConfig` field or normalized bool key.

   Also `GpuConfig.kernels()` keeps `"decode"` and adds `"decode_tc8"` when opted in; `Ops`
   dispatches only `decode_tc8`, so a successful tc8 build still compiles/loads the unused
   fp16 `decode` kernel (build/load overhead; fallback still needs it).

9. **Dead/unrelated artifacts and process docs**
   - `ldsm_dump` is a root-level terminal artifact (currently hand-written summary) that is
     not production code; remove it or move a verified raw dump into docs.
   - `docs/optimization-plan.md` (611 lines) mixes a design plan, historical ledgers, and
     claims of non-existent tests/scripts; it is already contradicting itself/current code.
     Trim or mark historical sections clearly.
   - `kushkash/kush/gpu.mojo:1050` and docs cite "B200-measured" semantics; only the
     hand-written `ldsm_dump` summary exists in-repo (finding 3).
   - `bench/tc8_check.py` docstring says first run compiles all shapes (~10-30 s per shape);
     with both ref and tc8, the ref path can hit an existing cache while tc8 builds; minor.
   - `_GEN` unconditionally imports `kush_decode_tc8` even for non-Blackwell/fallback builds
     (`_build.py:178`); acceptable with `mojo>=1.2`, but means a tc8 source parse/type error
     breaks every build, not just opted-in tc8.

## Fixed / closed since the previous report

- **Previous 1 (`_stage4` token row):** stayed fixed; current `gpu.mojo:1125` uses
  `lane * DC`. Hardware correctness was reported PASS at `193de40`, but the later kernel
  changes still need revalidation (finding 1).
- **Previous 2 (`KUSHKASH_TC8` in-process build/cuda caches):** stayed fixed for exact
  `"0"`/`"1"` toggles; raw-env smell remains (finding 8). New smoke: `uv run pytest -q
  tests/test_build_cpu.py` -> **381 passed**.
- **Previous 3 (probe address pattern):** probe code still uses `lane*16`; `ldsm_dump` is
  now a summary rather than the stale pre-fix dump, but remains invalid as raw evidence
  (finding 3).
- **Previous 4 (Mojo 1.1 compatibility):** closed by `mojo>=1.2,<1.3`; stale error text
  remains (finding 6).
- **Previous 5 (`tc8_check.py` dead path/env leak):** kept fixed.
- **Previous 6 (tc8 smem test undercount/coverage):** test now counts `c_m + c_l` and scale
  staging, loops G=1..8/D=128/256/archs; still duplicates formula and omits alignment
  padding (finding 5).
- **Previous 7 (PTX test weak gate):** partially improved (sm_103a added, fallback test
  works, ptxas assertion added); remaining gaps in finding 7.
- **Previous 9/10 (stale docs/comments):** partially fixed; many stale lines remain
  (findings 3-6).
- Earlier closed items remain closed: sm_80 fallback crash, tc8 gating, scale load
  alignment, beta xor 4, `hv` guards, P-fragment shuffle lanes, dead `round` import, probe
  NumPy removal.

## Verified here

- `uv run pytest -q tests/test_build_cpu.py` -> **381 passed** (5.86 s).
- Mojo 1.2 emits tc8 PTX for `sm_100a`/`sm_103a`; the four ldmatrix/IMMA instructions are
  present.
- `ptxas-blackwell` (Triton bundle, 13.x) `-arch=sm_100a -v` on current emission:
  - D=128/G=4 fp16 raw capped 120: 0 bytes stack, 0 spill stores/loads, 40,576 B smem.
  - D=128/G=1 fp16 capped 120: 0 spills, 38,560 B smem.
  - D=128/G=4 bf16 capped 120: 0 spills, 40,576 B smem.
  - **D=128/G=8 fp16 capped 120: 8 B stack, 8 B spill stores, 8 B spill loads, 43,264 B.**
  - **D=128/G=4 fp32 capped 120: 16 B stack, 56 B spill stores, 40 B spill loads, 40,576 B.**
  - D=256/G=4 fp16 raw (no cap): 245 regs, 0 spills, 42,048 B smem.
  - D=256/G=8 fp16 raw: 235 regs, 0 spills, 27,968 B smem.
  - D=256/G=4 bf16 raw: 246 regs, 0 spills, 42,048 B smem.
  - **D=256/G=8 fp32 raw: 255 regs, 16 B stack, 16 B spill stores/loads, 27,968 B.**
- Not run: any GPU execution, `bench/tc8_check.py`, `bench/tc8_ldsm_probe.py`, numerical
  correctness of current kernel, ppl/GSM8K, SASS instruction count.

## Peer-review pass (this run)

- Re-ran the full ptxas matrix independently (Triton `ptxas-blackwell` 13.3.33,
  `temp/recheck_ptxas.py`): all nine numbers above reproduce exactly (stack frames only
  nonzero at the three flagged configs; smem bytes identical).
- Re-checked finding 3's example claim against `ldsm_dump`: the report's "self-contradictory
  example" charge was wrong — the dump's second example is `t04` (g=1, tid=0), and
  `d2 = nibble 1 of slots 16..19` = byte-0 high nibbles of `0x10..0x13` = `01,01,01,01`,
  consistent with `p_slot()`. Finding 3 was corrected: `ldsm_dump` remains an unverifiable
  hand-written summary (raw `t00..t31` rows existed before `193de40`; confirmed via git), but
  its examples are not contradictory. Line refs in finding 4 corrected to `:1226-1228`,
  `:1332-1337`.
- Verified against HEAD: `_maxnreg` policy (`_build.py:294-295`, docstring `:260-263`), the
  `__local_depot` scan ordering (`:291-293`), the silent PATH skip and store-only spill gate
  (`tests/test_build_cpu.py:129-136`), raw-env cache keys (`_build.py:274-278`,
  `_cuda.py:108-111`, `_ops.py:60`), docs contradictions (`sm-arch-decode.md:48,59,131`;
  `optimization-plan.md:252-254,378-380,479,599-611`; `static_audit` at 136/274/487/516),
  README missing `KUSHKASH_TC8`, `_build.py:46` ">= 1.1", float32 not excluded from tc8,
  unconditional commit group in `_issue_scales` (`gpu.mojo:621-632`, so the wait_group(1)
  pipelining is sound), and `git log`/`origin/sm_100` state. No further defects found.

## Working tree / state notes

- `HEAD` is `64301da`; `origin/sm_100` is at `cc1d447` (local branch is ahead by
  `193de40`, `82a37ac`, `828bde2`, `64301da`; none of the post-cc1d447 work is pushed).
- `docs/sm-100-issues.md` is modified in the working tree; no production code changed.
- Untracked in the tree: `consensus.py`, `findings.md`, `problem.md`, `test_consensus.py`,
  `temp/`, `kushkash.egg-info/`, `uv.lock`. None are part of `main..sm_100`.
- `ldsm_dump` is tracked in HEAD as the hand-written run-2 summary.

## Next actions, in order

1. Fix/limit the `.maxnreg 120` policy to spill-free configs (at minimum D=128 G=8 and
   fp32), move spill checking after post-processing, and make the test find the bundled
   ptxas or fail loudly.
2. Rerun `KUSHKASH_TC8=1 python bench/tc8_check.py` on B200/B300 with current `HEAD` after
   the cap fix; capture raw output.
3. Replace `ldsm_dump` with real probe output and add expected-value assertions to
   `--selftest`.
4. Correct the stale comments/docs and ledgers (findings 4, 6), including removing the
   false "tile double-buffering" and "default" claims.
5. Teach `decode_smem` about tc8, normalize the tc8 env cache key, add CPU/golden coverage
   for `_stage4`/fragments/single-pass/tail, and document `KUSHKASH_TC8` in README.
