# sm_100 branch audit (state)

Scope: `main..sm_100`, `3ece623` -> `9d0935e`. HEAD moved during this run:
`45f97bf` -> `9d0935e` ("fix nibble order and m16n16 address semantics from the B200 probe").
This run re-audited every commit added since `main`; no production code was changed by this audit.
This file is the state/report.

Commits in scope:

- `0df363d` decode: tc8 kernel, build dispatch, tests, docs
- `4eecfc1` bench: tc8_ldsm_probe
- `e8abe27` bench: probe pattern/selftest
- `2bac653` bench: probe callers / tc8_check GB/s
- `e33056c` decode: fix five tc8 bugs found in review
- `2fd48e8` docs: sm_100 branch audit findings
- `45f97bf` bench: probe tensor creation / output path, drop numpy
- `9d0935e` decode: nibble order + m16n16 address semantics from the B200 probe

## Verdict

The changed Mojo compiles with Mojo 1.2.0. No syntax errors or undefined references were found in
the added code. The four tc8 instructions are emitted; no `__local_depot` appears. The previous
must-fix findings 1-4 are fixed, but the sm_80 fallback fix introduced a new crash, and the B200
probe does not actually exercise the new `lane*16` address pattern.

The latest nibble-order and V-address changes (`9d0935e`) are correct as far as can be checked
statically: the probe dump supports the interleaved nibble order, the PTX ISA figures support the
A/B/C fragment maps, and a dimension-coverage check confirms every physical dim appears exactly
once. No GPU run was possible here.

## Must fix

1. **`sm_80` fallback now crashes with `FileNotFoundError`**
   (`kushkash/_build.py:270-273`, `282-286`)

   The fallback emits PTX for `{k != "decode_tc8"}`, but the post-build loop still iterates
   `cfg.kernels()`, which contains `decode_tc8` on `sm_100`/`sm_103`. The loop then reads
   `out/decode_tc8.ptx`, which was never written. Reproduced by forcing the fallback:

   ```
   FileNotFoundError: .../gpu-<key>/decode_tc8.ptx
   ```

   Impact: on any Mojo that cannot target `sm_100a`/`sm_103a` (the project still allows
   `mojo>=1.1,<1.3`), every GPU build fails even when `KUSHKASH_TC8=0`. The `ok` marker is written
   before the loop, so the broken directory is then reused on later calls.

   Fix: iterate the emitted `ptx` keys (not `cfg.kernels()`), or remove `decode_tc8` from the
   fallback config/`Ops`. Add a test that monkeypatches `_emit_ptx` to raise for `sm_100a` and
   asserts `gpu_modules()` returns a dict without `decode_tc8`.

2. **tc8 is built and loaded even when opt-in is off**
   (`kushkash/_build.py:171-172`, `kushkash/_build.py:282`, `kushkash/_ops.py:60`)

   `kernels()` always adds `decode_tc8` for int4 tensor-core `sm_100`/`sm_103`, so every B200/B300
   build compiles and loads it, changes the cache key, and makes the default fp16 path depend on
   tc8 compiling/loading. With finding 1, a tc8-only failure also breaks the normal path.

   Fix: add the key only when `KUSHKASH_TC8=1`, or isolate the tc8 module so its failure cannot
   fail the default kernel set. This was finding 11 in the previous run; still open.

3. **The m16n16 probe still uses the old 32-byte row-pair address pattern**
   (`bench/tc8_ldsm_probe.py:64-65`)

   The measured semantics is one 16-byte row address per lane (matrix 0 = lanes 0-15,
   matrix 1 = lanes 16-31), and the kernel now uses `vp + lane*16`. The probe still does:

   ```
   shl.b32 %off32, %t, 5;      // 32-byte stride
   min.u32 %off32, %off32, 480;
   ```

   With that pattern, matrix 0 rows are even slots 0,2,...,30 and matrix 1 rows are all slot 30.
   The dump therefore does **not** exercise odd token rows or matrix 1 rows 0-14; it cannot directly
   validate the kernel's `lane*16` mapping. The `--selftest` comment now describes the measured
   semantics, but the probe still does not produce them.

   Fix: use `shl %off32, %t, 4; min %off32, %off32, 496` for `probe_m16n16t`, and make the selftest
   assert the expected `d0..d3` for at least one thread. (Finding 9 was only partially closed.)

4. **Mojo 1.1 compatibility is unproven and the import is unconditional**
   (`pyproject.toml` allows `mojo>=1.1,<1.3`; `kushkash/_build.py:176`)

   `_GEN` imports `kush_decode_tc8` for every build, including `sm_80` fallbacks. The tc8 code uses
   `__mlir_op.pop.inline_asm`, `Tuple`, and the new ldmatrix/mma forms. Only Mojo 1.2 was verified.
   If 1.1 cannot parse/typecheck the imported function, both the normal build and the fallback fail,
   not just tc8.

   Fix: either raise the minimum to Mojo 1.2, or put tc8 in a separate module/import that is only
   imported when the arch/env selects it.

5. **`tc8_check.py` path setup is dead and the env leaks**
   (`bench/tc8_check.py:18-21`, `50-52`)

   `import kushkash as kk` happens before `HERE` is inserted into `sys.path`, so the insertion
   cannot help when the package is not installed. The script also leaves `KUSHKASH_TC8=1` set after
   `run()`. Move the path lines above the import or drop them, and restore the env in a `finally`.

## Should fix

6. **tc8 shared-memory test undercounts and covers too few shapes**
   (`tests/test_build_cpu.py:85-95`)

   The kernel allocates `c_m` and `c_l`, each `NW*G*4` bytes (`gpu.mojo:1186-1187`), but the test
   adds only one `nw*G*4`. It tests only `G = 1,4,8`; add `2,3,5,6,7` or loop `1..8`. It currently
   passes because the margin is large.

7. **tc8 PTX test is a weak gate**
   (`tests/test_build_cpu.py:98-114`)

   - Compiles only `sm_100a`, not `sm_103a`.
   - `__local_depot` is not a spill test; register spills show up in `ptxas -v`
     (`bytes spill stores/loads`) or SASS. The "0 spills" claim is not covered.
   - No fallback regression test (see finding 1).

8. **`decode_smem()` still models only `kush_decode_tc`**
   (`kushkash/_build.py:124-150`)

   tc8 allocates `2*NW*CHUNKS*512` plus `G*D*4`, `G*P*4`, `2*NW*G*4`. Every currently supported
   `(D,G)` still fits 48 KB (checked D=128/256, G=1..8), so this is latent, not a live failure.
   A future shape or layout change can pick too many warps and fail at `cuModuleLoadData`/launch.

9. **Docs contain stale or false claims**

   - `docs/optimization-plan.md:523`: `kush/kush/gpu.mojo` is the wrong path; the file is
     `kushkash/kush/gpu.mojo`.
   - `:136,274,487,516`: `bench/static_audit.py` is referenced four times and promised in "next
     actions", but does not exist in the branch.
   - `:529,572`: says `ptxas 13.3`; `docs/sm-arch-decode.md` says CUDA 12.9. The current
     environment has no `ptxas` at all, so neither was reverified here.
   - `:580`: "The probe needs numpy, which torch already provides" is false since `45f97bf` dropped
     NumPy; the venv has no NumPy.
   - `:579`: "its --selftest prints the model's predictions" is false; the selftest now prints a
     pointer to a comment.
   - `:536-537,562`: section 11 still states the old "2-row token pairs (32 contiguous bytes)" and
     "8 lows then 8 highs" models that section 12 and `docs/sm-arch-decode.md` now say were wrong.
     Mark those lines superseded or correct them.
   - `docs/sm-arch-decode.md:54-56`: still says `_cuda.arch()` returns `sm_100` and "the new kernel
     needs an arch-selection fix". `get_gpu_target` maps `sm_100 -> sm_100a` and `sm_103 -> sm_103a`
     in the current Mojo; verified by emitting `.target sm_100a` / `.target sm_103a`.
   - `docs/optimization-plan.md:438`: says a silent `sm_80` fallback should be a hard error for tc8;
     the implementation silently excludes tc8 (and then crashes per finding 1). Pick one policy.

10. **P-fragment comment is wrong (code is correct)**
    (`kushkash/kush/gpu.mojo:1309-1311`)

    The comment says token `t` lives in `pf[t // 8]` at bytes `(t % 4) * 2 .. +1`. The packing code
    actually stores token `t` in `pf[t // 16]` at byte
    `(2 * (t // 8) + (t % 2)) % 4`. The shuffles and packing are correct; the comment is misleading
    for the next reader. This was also wrong in the previous run's commit message.

## Fixed / closed since the previous report

1. **PV P fragment** (`gpu.mojo:1309-1320`): fixed in `e33056c`. Re-derived tokens:
   token `t` is in lane `(g, (t // 2) % 4)`, `pf[t // 16]`, byte
   `(2 * (t // 8) + (t % 2)) % 4`. The shuffle sources `4g + 2tid%4 / +1` and shifts
   `16*(tid//2)` are correct for `b0` tokens `4tid..+3` and `b1` tokens `16+4tid..+3`.
2. **`bmax` missing `xor 4`**: fixed; reduction is now quad-max plus `lane^4`, `^8`, `^16`.
3. **Invalid `g >= G` lanes polluting beta**: fixed; `pmax` and `pv` are guarded by `hv`.
4. **Misaligned 8-wide scale loads**: fixed. The current code uses `width=2, alignment=4` at even
   element offsets; no overread at the last chunk (checked D=128/256, c=CHUNKS-1, tid=3).
5. **NumPy dependency in the probe**: fixed by `45f97bf`; the probe stays in torch.
6. **Dead `round` import**: fixed.
7. **tc8 PTX test skip without Mojo**: fixed (wrap `mojo_exe()` in `try/except BuildError`).
8. **Probe selftest "predictions"**: the wrong predictions were removed, but the probe address
   pattern issue remains (must-fix 3).
9. **`9d0935e` nibble order / V address**: verified statically and against the B200 dump:
   - Nibble order is memory order, `v = byte v//2`, low then high. `_tc8_dim` now maps even/odd `v`
     to low/high dims; Q alpha/kbs, Q A fragments, tail `_vdeq`, and merge all agree.
   - `m16n16.x2.trans` uses one 16-byte row per lane; kernel uses `vp + lane*16`, matrix 0 =
     tokens 0-15, matrix 1 = tokens 16-31.
   - A/B/C fragment maps match PTX ISA `mma.m16n8k32`: A registers rows `g/g+8`, B registers
     k `4tid..+3` / `16+4tid..+3`, C registers rows `g/g+8`, cols `2tid/2tid+1`.
   - Dimension coverage check: every physical dim is written exactly once by the merge and by the
     Q quantize pass for D=128/256.

## Verified here

- `uv run pytest -q tests/test_build_cpu.py` -> **379 passed**.
- `py_compile` and `pyflakes` clean on the changed Python files.
- PTX emission for `sm_100`/`sm_103` (D=128/256, G=1/4/8) succeeds; `.target sm_100a` /
  `.target sm_103a`; the four tc8 instructions are present; no `__local_depot`.
- Fallback repro (monkeypatched `_emit_ptx`) fails with
  `FileNotFoundError: .../decode_tc8.ptx` as described in finding 1.
- Not run: `ptxas` (not installed here), SASS/spill counts, any GPU execution, `tc8_check.py`,
  or numerical correctness. The latest layout fixes rest on the untracked B200 dump `ldsm_dump`
  and static reasoning, not a run in this environment.

## Working tree / state notes

- `HEAD` is `9d0935e`; `origin/sm_100` is `45f97bf` (local branch is one commit ahead).
- Untracked in the tree: `consensus.py`, `test_consensus.py`, `findings.md`, `problem.md`,
  `temp/`, `kushkash.egg-info/`, `uv.lock`, `ldsm_dump`. None are part of `main..sm_100`; the
  `ldsm_dump` file is a pasted B200 probe output and is not reproducible from the repo.
- Full `pytest` still cannot collect cleanly in this venv because NumPy is absent and the
  untracked `test_consensus.py` is unrelated; `tests/test_build_cpu.py` is the branch test.

## Next actions, in order

1. Fix the fallback loop in `_build.py` (finding 1) and add the regression test.
2. Gate `decode_tc8` build/load on `KUSHKASH_TC8` (finding 2).
3. Change `probe_m16n16t` to `lane*16` and re-run it on the B200 (finding 3).
4. Fix `tc8_check.py` path/env and the stale docs lines (findings 5, 9).
5. Re-run `KUSHKASH_TC8=1 python bench/tc8_check.py`; then the ppl/GSM8K gates.
