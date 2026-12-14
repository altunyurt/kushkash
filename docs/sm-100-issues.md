# sm_100 branch audit

Scope: `main..sm_100` (`3ece623` -> `2bac653`, four commits). No production code changed; this is the
state/report file.

Previous state: `docs/sm-100-issues.md` did not exist in git or the working tree when this run started.
`findings.md` in the tree belongs to the old `decode-probe` task, so it was not used as the base.
This file is now the state for the sm_100 audit.

Commits checked:

- `0df363d` decode: tc8 kernel, build dispatch, tests, docs
- `4eecfc1` bench: tc8_ldsm_probe
- `e8abe27` bench: probe pattern/selftest
- `2bac653` bench: probe callers / tc8_check GB/s (local only; `origin/sm_100` is still `e8abe27`)

## Must fix

1. **PV P fragment is assembled from the wrong lanes and the wrong 16-bit half**
   (`kushkash/kush/gpu.mojo:1297-1304`)

   `pf[0]`/`pf[1]` hold, for lane `(g, tid)`, the P bytes of head `g` at tokens
   `2tid, 2tid+1, 8+2tid, 8+2tid+1` (and the same for `16+`, `24+` in `pf[1]`). The B fragment
   for `mma.m16n8k32` needs, for lane `(g, tid)`, tokens `4tid..4tid+3` and `16+4tid..16+4tid+3`
   for head `g`.

   For `tid = 0,1` the code's shuffle happens to work (`4*g+2*tid` is the right source lane and
   the low half is right). For `tid = 2,3` it is wrong twice:

   - `4*g + 2*tid` = `4g+4` or `4g+6`, i.e. lanes of the **next head** (`g+1`), not head `g`;
   - the wanted tokens are in the **high** 16 bits of `pf[0]`/`pf[1]`, but the code always takes
     `& 0xFFFF` (low half).

   For `g = 7, tid = 3` the source index is 34, outside the 32-lane warp. Concrete effect: with
   `G = 1`, head 0 tokens 8..15 get P from head 1 (invalid) and/or zero/wrong half, so every page
   has wrong PV weights for half its tokens. This is an O(1) output error, not rounding.

   Fix (small): `src = 4*g + 2*(tid & 1)`, `half = 16 * (tid >> 1)`, shuffle `pf[0]` and `pf[1]`
   from `src, src+1`, then `((x0 >> half) & 0xFFFF) | (((x1 >> half) & 0xFFFF) << 16)`; same for
   `b1`.

2. **`bmax` (the P u8 scale) is not reduced across all heads**
   (`kushkash/kush/gpu.mojo:1283-1288`)

   `_quad_max(pmax)` reduces over the four `tid` lanes of one head. `lane ^ 8` then combines head
   `g` with `g^2`, and `lane ^ 16` with `g^4`. Bit 0 of `g` is never toggled, so lane group `g`
   only sees heads of the same parity: `{0,2,4,6}` or `{1,3,5,7}`. If the page maximum lives in
   the other parity, its `invb = 255/bmax` is too large and `cvt.rni.sat.u8.f32` clamps valid P
   values at 255. That is a real output error whenever `G >= 2`.

   Fix: add `bmax = max(bmax, warp.shuffle_idx(bmax, UInt32(lane ^ 4)))` before/after the `^8`,
   `^16` steps (three steps total).

3. **`bmax` also includes invalid q-head lanes** (`gpu.mojo:1264-1288`)

   With `G < 8`, lanes `g >= G` still compute `pv`/`pmax` from `sacc = 0` and the page's V
   scale. Those lanes' P is not stored (their B column is dead), but their `pmax` is folded into
   the shared `bmax`. A large invalid-head `pmax` coarsens P for the valid heads and can make
   small valid P values round to zero. Fix: set `pmax = 0` when `!hv` (or skip the update), before
   the cross-head reduction.

4. **`ksp`/`kbp` scale loads are misaligned and over-read for half the lanes**
   (`kushkash/kush/gpu.mojo:1216-1218`, `1232-1233`)

   `dd = 8*c + (D//2 - 8 if tid >= 2 else 0) + 4*tid`. For `tid = 1,3`, `dd` is 4 elements into
   the array (8 bytes); the code then does `unsafe_load[width=8, alignment=16]` (16 bytes). The
   emitted PTX is `ld.global.v4.b32` at an address that is only 8-byte aligned. NVIDIA vector
   loads require natural alignment; worst case the low address bits are masked, so lanes 1 and 3
   read the wrong K scale/bias and Q8 is built from wrong scales.

   At the last chunk and `tid = 3`, `dd = D-4`, so the 8-element load also reads 4 values past the
   `D`-element `ks`/`kb` array (into the next array). The extra values are unused, but the load is
   still out of bounds.

   Only 4 values per lane are used (`j = 0..3`). Fix: use `width=4, alignment=8`, or restructure
   the per-lane offset so the 8-wide load is 16-byte aligned.

5. **`sm_80` fallback can emit a `decode_tc8` PTX module that no driver can load**
   (`kushkash/_build.py:169-172`, `264-269`)

   `GpuConfig.kernels()` adds `decode_tc8` for every int4 `sm_100`/`sm_103` tensor-core config,
   regardless of `KUSHKASH_TC8`. `gpu_modules()` then builds **all** kernel instances; if this
   Mojo cannot target `sm_100a`/`sm_103a`, it catches `BuildError` and re-emits everything for
   `sm_80`. The resulting `decode_tc8` PTX still contains `ldmatrix ... b4x16_p64` / `m16n16`
   under `.target sm_80`; `ptxas -arch=sm_80` fails with:

   ```
   error: Feature '.m16n16' not supported on .target 'sm_80'
   error: Feature 'ldmatrix with format conversion' not supported on .target 'sm_80'
   ```

   `_cuda.kernels()` creates a `Kernel` for every key, so loading `decode_tc8` can fail even when
   `KUSHKASH_TC8=0`. This breaks the normal B200 path on any Mojo that lacks the `a` target
   (the project still allows `mojo>=1.1,<1.3`). Fix: never fall back to `sm_80` for `decode_tc8`;
   drop the key from the fallback PTX set (and from `Ops.tc8`), or gate the tc8 key on a successful
   target probe / Mojo version.

## Should fix

6. **tc8 shared-memory test undercounts by one `c_l` array** (`tests/test_build_cpu.py:92`)

   The live kernel allocates `c_m` and `c_l`, each `NW*G*4` bytes: `gpu.mojo:1185-1186`. The test
   adds only one `nw * G * 4`. It still passes because the margin is large, but the test does not
   mirror the kernel as claimed. It also tests only `G = 1,4,8`; add `2,3,5,6,7` or loop `1..8`.

7. **tc8 PTX test does not test spills and does not skip without Mojo**
   (`tests/test_build_cpu.py:98-112`)

   `_b.mojo_exe()` raises `BuildError` when `mojo` is missing; the `if not ...: pytest.skip(...)`
   never runs, so the test errors instead of skipping. The spill check only looks for
   `__local_depot` in PTX; register spills are visible in `ptxas -v` (`bytes spill stores/loads`)
   or SASS, not reliably as a PTX local depot. The commit's "0 spills" claim is therefore not
   covered by this test. It also compiles only `sm_100a`, not `sm_103a`.

8. **`bench/tc8_ldsm_probe.py` uses NumPy but NumPy is not a project dependency**
   (`bench/tc8_ldsm_probe.py:138`)

   `out.view(...).cpu().numpy()` needs NumPy; `pyproject.toml` lists no NumPy and `uv sync` does
   not install it (the current venv really has no NumPy). The probe fails after the GPU launch on
   a clean environment. Use `.tolist()`/manual masks, or add NumPy explicitly.

9. **Probe `p_slot` predictions are wrong** (`bench/tc8_ldsm_probe.py:95-97`, `120-123`)

   For slot `s`, every data byte is `s`, so the 16 nibbles of a source row are
   `[s&15] * 8 + [s>>4] * 8`, not `s` repeated. A thread loading 4 consecutive columns gets
   `[s&15, s>>4, s&15, s>>4]`, not `slot(t//4)` repeated. The printed predictions for
   `probe_m8n16 p2` and `probe_m16n16t p2` are therefore not what the current patterns can show.
   The probe still dumps real data, but the "expected" lines can falsely flag a correct layout.
   Fix the pattern or compute the prediction from the fragment map.

10. **`decode_smem()` does not model tc8** (`kushkash/_build.py:131-154`)

    The shared-memory estimate mirrors only `kush_decode_tc`; tc8 allocates K/V tiles instead
    (`2*NW*CHUNKS*512` plus `G*D*4` q, `G*P*4` ewt, `2*NW*G*4` merge). Today every supported
    `(D,G)` still fits 48 KB at the warps chosen for the old kernel (checked D=128/256, G=1..8),
    so this is not a live failure. It is a latent one: a future shape or a changed tile/merge
    layout can pick too many warps and fail at `cuModuleLoadData`/launch. Add a tc8 branch or a
    separate `tc8_smem()`.

11. **tc8 is built even when the opt-in is off** (`kushkash/_build.py:169-172`,
    `kushkash/_ops.py:56-60`)

    The key is always in `kernels()` on `sm_100`/`sm_103` int4, so every B200/B300 build compiles
    tc8, changes the cache key, and makes the default fp16 path depend on tc8 compiling. Combined
    with finding 5, a tc8 compile/load failure takes down the whole GPU path. Prefer building the
    key only when the environment opts in, or isolate the tc8 module so its failure cannot fail
    the default kernel set.

## Nice to have / dead code

12. **Unused `round` import** (`kushkash/kush/gpu.mojo:25`)

    `from std.math import exp, round`: `round` is never used in the file (the new conversions use
    `cvt.rni`). Remove it.

13. **`tc8_check.py` path setup is dead / after the import**
    (`bench/tc8_check.py:15-21`)

    `import kushkash as kk` happens before `HERE` is inserted into `sys.path`, so the insertion
    cannot help when the package is not installed. Move both path lines above the `kushkash`
    import or drop the insertion. The script also leaves `KUSHKASH_TC8=1` set after `run()`.

14. **Docs point at a missing helper and a wrong path**
    (`docs/optimization-plan.md:136,274,487,516,523`)

    `bench/static_audit.py` is referenced four times and promised in the "next actions", but does
    not exist in the branch. `kush/kush/gpu.mojo` is the wrong path; the file is
    `kushkash/kush/gpu.mojo`. The tc8 ledger says `ptxas 13.3`, while `docs/sm-arch-decode.md`
    says CUDA 12.9 and the ptxas in this environment is 12.9.86. The claim that fragment layouts
    are "pinned by tests" is not true for the P fragment (finding 1) or the B-fragment high half.

15. **Stale state in docs** (`docs/sm-arch-decode.md:45-47`)

    The doc still says `_cuda.arch()` returns `sm_100` and "the new kernel needs an arch-selection
    fix before it can ship"; the current build already relies on `get_gpu_target` mapping
    `sm_100 -> sm_100a`. Update the doc or state the exact mapping as a prerequisite.

## Verified here

- `tests/test_build_cpu.py`: 379 passed, including the three new tc8 tests.
- Added Python files pass `py_compile` and `pyflakes` (no new pyflakes errors).
- PTX emission for `sm_100a` / `sm_103a` succeeds; the four native instructions are present.
- `ptxas` (CUDA 12.9.86) for D=128/256, G=1..8, fp16/bf16/fp32: 0 spill stores/loads, static smem
  as expected (max 38,144 B for D=128/G=8 at NW=4).
- `ptxas -arch=sm_80` on the fallback `decode_tc8` PTX fails as described in finding 5.

Not run: any GPU execution, so findings 1-3 are from fragment/layout reasoning plus emitted PTX,
not a B200 run. The probe has not been run on hardware.

## Working tree / state notes

- `HEAD` is `2bac653`; `origin/sm_100` is `e8abe27`.
- Untracked in the tree: `consensus.py`, `test_consensus.py`, `findings.md`, `problem.md`,
  `diff.patch`, `temp/`, `kushkash.egg-info/`, `uv.lock`. None are part of `main..sm_100`.
- Full `pytest` cannot collect in the current venv because NumPy is absent and the untracked
  `test_consensus.py` fails; `tests/test_build_cpu.py` is the relevant branch test and passes.

## Next action

Start with findings 1-4 in `kushkash/kush/gpu.mojo`: fix the P shuffle, add `lane ^ 4` and mask
invalid `pmax`, and change the K scale loads to `width=4, alignment=8`. Then re-run
`uv run pytest -q tests/test_build_cpu.py` and emit `sm_100a`/`sm_103a` PTX with `ptxas -v`.
