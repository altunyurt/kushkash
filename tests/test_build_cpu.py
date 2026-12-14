"""CPU checks for kushkash/_build.py: the decode kernel's shared-memory estimate and the warp count picked from it."""
import importlib.util
import os
import subprocess
import sys

import pytest

_spec = importlib.util.spec_from_file_location(      # _build alone: no torch import
    "kk_build", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kushkash", "_build.py"))
_b = importlib.util.module_from_spec(_spec)
sys.modules["kk_build"] = _b                        # the frozen dataclasses look their module up while being built
_spec.loader.exec_module(_b)
del sys.modules["kk_build"]
SMEM_LIMIT, GpuConfig = _b.SMEM_LIMIT, _b.GpuConfig

# ptxas -v "bytes smem" (sm_80, fp16), 2026-12-01: (D, bits, G, NW) -> bytes. G <= 8: kush_decode_tc; G > 8:
# kush_decode (CUDA cores; D=256 G=9 NW=2 is the tightest supported config, 624 B under the limit)
PTXAS = {(256, 4, 7, 2): 50160, (256, 4, 8, 2): 51840, (256, 4, 7, 1): 30912, (256, 4, 8, 1): 32576,
         (256, 4, 4, 2): 45120, (256, 8, 7, 2): 45552, (256, 8, 8, 2): 47232,
         (256, 4, 9, 2): 48528, (256, 8, 9, 2): 48528, (256, 4, 12, 1): 38496, (256, 8, 12, 1): 38496}
# int4 D 256 rows above were measured with the scale staging on (0.6.4's build); without it (0.6.5's build), ptxas -v
# sm_80, 2026-12-06:
PTXAS_UNSTAGED = {(256, 4, 8, 2): 47232, (256, 4, 8, 1): 30272, (256, 4, 4, 2): 40512}


@pytest.mark.parametrize("key", sorted(PTXAS))
def test_decode_smem_matches_ptxas(key):
    D, bits, G, nw = key
    est = GpuConfig(D, bits, G, "float16", "sm_80").decode_smem(nw, stage=True)
    assert est == PTXAS[key]


@pytest.mark.parametrize("key", sorted(PTXAS_UNSTAGED))
def test_decode_smem_matches_ptxas_unstaged(key):
    D, bits, G, nw = key
    cfg = GpuConfig(D, bits, G, "float16", "sm_80")
    assert cfg.decode_smem(nw) == cfg.decode_smem(nw, stage=False) == PTXAS_UNSTAGED[key]   # the build's default


@pytest.mark.parametrize("arch", ["sm_80", "sm_89", "sm_90", "sm_100", "sm_120"])
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("G", range(1, 13))
def test_warps_fit_static_shared_memory(arch, D, bits, G):
    cfg = GpuConfig(D, bits, G, "float16", arch)
    assert cfg.decode_smem(cfg.warps) <= SMEM_LIMIT


def test_wide_int4_build():
    """D 256 int4 (0.6.5): no prefetch / staging; G <= 7 gets 2 warps, G 8 one (measured faster on the A100)."""
    assert [GpuConfig(256, 4, G, "float16", "sm_80").warps for G in (4, 6, 7, 8)] == [2, 2, 2, 1]
    assert [GpuConfig(256, 8, G, "float16", "sm_80").warps for G in (7, 8)] == [2, 2]   # int8: no staging
    assert GpuConfig(256, 4, 8, "float16", "sm_90").kernels()["decode"] == \
        "kush_decode_tc[256, 4, 8, 1, DType.float16, 0, 0, 0]"
    assert GpuConfig(256, 4, 4, "bfloat16", "sm_100").kernels()["decode"] == \
        "kush_decode_tc[256, 4, 4, 2, DType.bfloat16, 0, 0, 0]"
    for D, bits in ((128, 4), (256, 8)):                                  # unchanged builds
        k = GpuConfig(D, bits, 4, "float16", "sm_90").kernels()["decode"]
        assert k.endswith("DType.float16]") and not GpuConfig(D, bits, 4, "float16", "sm_90").wide_int4
    assert GpuConfig(128, 4, 4, "float16", "sm_80").warps == 4


def test_gpu_cache_key_follows_kernel_instances(monkeypatch):
    """A changed build policy (same cfg, same Mojo files, different kernel instances) must get a new cache dir."""
    monkeypatch.setattr(_b, "_mojo_version", lambda: "mojo 1.2.0")
    cfg = GpuConfig(256, 4, 8, "bfloat16", "sm_80")
    new = _b.gpu_cache_dir(cfg)
    assert new == _b.gpu_cache_dir(GpuConfig(256, 4, 8, "bfloat16", "sm_80"))       # stable
    old = {k: v.replace(", 0, 0, 0]", "]") for k, v in cfg.kernels().items()}       # 0.6.4's instances
    monkeypatch.setattr(GpuConfig, "kernels", lambda self: old)
    assert _b.gpu_cache_dir(cfg) != new


def test_tc8_kernel_dispatch(monkeypatch):
    """decode_tc8 builds only for int4 tensor-core sm_100 / sm_103 AND the KUSHKASH_TC8 opt-in."""
    tc8 = "kush_decode_tc8[128, 4, 4, 4, DType.float16]"
    assert "decode_tc8" not in GpuConfig(128, 4, 4, "float16", "sm_100").kernels()   # off by default
    monkeypatch.setenv("KUSHKASH_TC8", "1")
    assert GpuConfig(128, 4, 4, "float16", "sm_100").kernels()["decode_tc8"] == tc8
    assert GpuConfig(128, 4, 4, "float16", "sm_103").kernels()["decode_tc8"] == tc8
    assert "decode_tc8" not in GpuConfig(128, 4, 4, "float16", "sm_120").kernels()  # compiles, not dispatched
    assert "decode_tc8" not in GpuConfig(128, 4, 4, "float16", "sm_80").kernels()
    assert "decode_tc8" not in GpuConfig(128, 8, 4, "float16", "sm_100").kernels()  # int8 cache: no nibbles
    assert "decode_tc8" not in GpuConfig(128, 4, 12, "float16", "sm_100").kernels()  # G > 8: CUDA-core path


def test_tc8_static_shared_memory_fits():
    """The tc8 tiles (2 * CHUNKS * 512 B per warp) plus q / tail / merge scratch fit 48 KB at the
    warps the shared estimator picks. Mirrors the kush_decode_tc invariant in test_warps_fit."""
    for arch in ("sm_100", "sm_103"):
        for D in (128, 256):
            for G in range(1, 9):
                cfg = GpuConfig(D, 4, G, "float16", arch)
                nw = cfg.warps
                # tiles + qsm + ewt + c_m + c_l + scale staging (the merge scratch aliases the K tile)
                smem = nw * 2 * (D // 2 // 8) * 512 + G * D * 4 + G * 32 * 4 + 2 * nw * G * 4 \
                    + nw * 2 * (4 * D + 4 * 32)
                assert smem <= SMEM_LIMIT, (D, G, nw, smem)
                assert nw * (D // 2 // 8) * 512 >= nw * G * D * 4


def test_tc8_ptx_has_the_native_int4_instructions(monkeypatch, tmp_path):
    """The tc8 emission gate (docs/sm-arch-decode.md): the four sm_100a instructions must appear in the
    emitted PTX and Mojo must not spill to local memory. Slow: runs the Mojo compiler."""
    try:
        _b.mojo_exe()                                # raises if `mojo` is not on PATH
    except _b.BuildError:
        pytest.skip("mojo not installed")
    monkeypatch.setenv("KUSHKASH_TC8", "1")          # kernels() gates tc8 on the opt-in
    import tempfile
    from pathlib import Path
    cfg = GpuConfig(128, 4, 4, "float16", "sm_100a")
    inst = cfg.kernels()["decode_tc8"]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        ptx = _b._emit_ptx(cfg, "sm_100a", t, {"decode_tc8": inst})["decode_tc8"]
        ptx103 = _b._emit_ptx(cfg, "sm_103a", t, {"decode_tc8": inst})["decode_tc8"]
    for p in (ptx, ptx103):
        assert "ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64" in p
        assert "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64" in p
        assert "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32" in p
        assert "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32" in p
        assert "__local_depot" not in p
    assert ".target sm_100a" in ptx and ".target sm_103a" in ptx103
    capped = _b._maxnreg(ptx, 120)                         # the D=128 fp16 G=4 cap must not spill
    assert ".maxnreg 120" in capped and ".maxnreg" not in ptx103
    ptxas = _find_ptxas()
    if ptxas is None:
        pytest.skip("ptxas not found (not on PATH, not in $CUDA_HOME, not in the triton uv-cache bundle)")
    f = tmp_path / "capped.ptx"
    f.write_text(capped)
    r = subprocess.run([ptxas, "-arch=sm_100a", "-v", str(f), "-o", str(tmp_path / "c.cubin")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "0 bytes spill stores" in r.stderr and "0 bytes spill loads" in r.stderr


def _find_ptxas():
    """ptxas from PATH, $CUDA_HOME, a triton package (site-packages bundle), or the uv caches."""
    import glob
    import shutil
    cands = [shutil.which("ptxas-blackwell"), shutil.which("ptxas")]
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    cands += [os.path.join(cuda, "bin", "ptxas")]
    roots = []
    try:
        import site
        roots += site.getsitepackages() + [site.getusersitepackages()]
    except Exception:
        pass
    for base in (os.path.expanduser("~/.uv_cache"), os.path.expanduser("~/.cache"),
                 os.environ.get("UV_CACHE_DIR", "")):
        if base:
            roots.append(base)
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", "triton", "backends", "nvidia", "bin", "ptxas*"),
                         recursive=True)
        cands += sorted(hits, reverse=True)
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def test_gpu_modules_maxnreg_policy(monkeypatch, tmp_path):
    """The .maxnreg 120 cap applies only where ptxas is measured spill-free: D=128 fp16/bf16
    G<=4. G=8 and fp32 stay uncapped (they spill at 120)."""
    monkeypatch.setenv("KUSHKASH_TC8", "1")
    monkeypatch.setenv("KUSHKASH_CACHE", str(tmp_path))
    monkeypatch.setattr(_b, "_mojo_version", lambda: "mojo 1.2.0")
    src = (_b.MOJO_DIR / "gpu.mojo").read_text()

    def fake_emit(cfg, arch, tmp, kernels=None):
        ks = cfg.kernels() if kernels is None else kernels
        (tmp / "gen.mojo").write_text("")
        out = {}
        for name, inst in ks.items():
            fn = inst.split("[", 1)[0]
            params = _b.mojo_param_types(src, fn)
            out[name] = (f".visible .entry {fn}("
                         + ", ".join(f".param .b32 p{i}" for i in range(len(params)))
                         + ")\n{\n\tret;\n}\n")
        return out

    monkeypatch.setattr(_b, "_emit_ptx", fake_emit)
    _b._gpu_modules.cache_clear()
    for D, G, dt, capped in ((128, 4, "float16", True), (128, 4, "bfloat16", True),
                             (128, 8, "float16", False), (128, 4, "float32", False),
                             (256, 4, "float16", False)):
        cfg = GpuConfig(D, 4, G, dt, "sm_100")
        txt = open(_b.gpu_modules(cfg)["decode_tc8"][0]).read()
        assert (".maxnreg 120" in txt) == capped, (D, G, dt)


def test_gpu_modules_fallback_skips_tc8_and_caches(monkeypatch, tmp_path):
    """A native-arch emit failure must fall back to sm_80 without decode_tc8, and the published dir
    must be scanable on later (cache-hit) calls: audit finding 1."""
    monkeypatch.setenv("KUSHKASH_TC8", "1")
    monkeypatch.setenv("KUSHKASH_CACHE", str(tmp_path))
    monkeypatch.setattr(_b, "_mojo_version", lambda: "mojo 1.2.0")
    src = (_b.MOJO_DIR / "gpu.mojo").read_text()

    def fake_emit(cfg, arch, tmp, kernels=None):
        if arch != "sm_80":
            raise _b.BuildError("no native target")
        ks = cfg.kernels() if kernels is None else kernels
        assert "decode_tc8" not in ks, "the fallback must exclude tc8"
        (tmp / "gen.mojo").write_text("")           # the real emit creates it; gpu_modules unlinks it
        out = {}
        for name, inst in ks.items():
            fn = inst.split("[", 1)[0]
            params = _b.mojo_param_types(src, fn)
            out[name] = (f".visible .entry {fn}("
                         + ", ".join(f".param .b32 p{i}" for i in range(len(params)))
                         + ")\n{\n\tret;\n}\n")
        return out

    monkeypatch.setattr(_b, "_emit_ptx", fake_emit)
    _b._gpu_modules.cache_clear()
    cfg = GpuConfig(128, 4, 4, "float16", "sm_100")
    first = _b.gpu_modules(cfg)                       # builds via the fallback
    assert set(first) == set(cfg.kernels()) - {"decode_tc8"}
    assert "decode_tc8" not in first
    second = _b.gpu_modules(cfg)                      # cache hit: same set, no crash
    assert set(second) == set(first)
    assert len((_b.gpu_cache_dir(cfg) / "ok").read_text().splitlines()) == 2   # records what was built


def test_gpu_modules_cache_key_follows_tc8_env(monkeypatch, tmp_path):
    """Toggling KUSHKASH_TC8 in one process must change the kernel set: the lru_cache key
    includes the env (otherwise tc8_check would silently keep the fp16 kernel)."""
    monkeypatch.setenv("KUSHKASH_CACHE", str(tmp_path))
    monkeypatch.setattr(_b, "_mojo_version", lambda: "mojo 1.2.0")
    src = (_b.MOJO_DIR / "gpu.mojo").read_text()

    def fake_emit(cfg, arch, tmp, kernels=None):
        ks = cfg.kernels() if kernels is None else kernels
        (tmp / "gen.mojo").write_text("")
        out = {}
        for name, inst in ks.items():
            fn = inst.split("[", 1)[0]
            params = _b.mojo_param_types(src, fn)
            out[name] = (f".visible .entry {fn}("
                         + ", ".join(f".param .b32 p{i}" for i in range(len(params)))
                         + ")\n{\n\tret;\n}\n")
        return out

    monkeypatch.setattr(_b, "_emit_ptx", fake_emit)
    _b._gpu_modules.cache_clear()
    cfg = GpuConfig(128, 4, 4, "float16", "sm_100")
    monkeypatch.setenv("KUSHKASH_TC8", "0")
    off = _b.gpu_modules(cfg)
    assert "decode_tc8" not in off and len(off) == 6
    monkeypatch.setenv("KUSHKASH_TC8", "1")
    on = _b.gpu_modules(cfg)
    assert "decode_tc8" in on and len(on) == 7
    monkeypatch.setenv("KUSHKASH_TC8", "0")
    off2 = _b.gpu_modules(cfg)
    assert set(off2) == set(off)
