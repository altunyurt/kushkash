"""CPU checks for kushkash/_build.py: the decode kernel's shared-memory estimate and the warp count picked from it."""
import importlib.util
import os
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


def test_tc8_kernel_dispatch():
    """decode_tc8 exists only for int4 tensor-core configs on sm_100 / sm_103 (Blackwell datacenter)."""
    tc8 = "kush_decode_tc8[128, 4, 4, 4, DType.float16]"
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
        for D, G in ((128, 1), (128, 4), (128, 8), (256, 1), (256, 4), (256, 8)):
            cfg = GpuConfig(D, 4, G, "float16", arch)
            nw = cfg.warps
            smem = nw * 2 * (D // 2 // 8) * 512 + G * D * 4 + G * 32 * 4 + nw * G * 4
            assert smem <= SMEM_LIMIT, (D, G, nw, smem)
            # the merge scratch aliases the K tile: nw * chunks * 512 >= nw * G * D * 4
            assert nw * (D // 2 // 8) * 512 >= nw * G * D * 4


def test_tc8_ptx_has_the_native_int4_instructions():
    """The tc8 emission gate (docs/sm-arch-decode.md): the four sm_100a instructions must appear in the
    emitted PTX and Mojo must not spill to local memory. Slow: runs the Mojo compiler."""
    try:
        _b.mojo_exe()                                # raises if `mojo` is not on PATH
    except _b.BuildError:
        pytest.skip("mojo not installed")
    import tempfile
    from pathlib import Path
    cfg = GpuConfig(128, 4, 4, "float16", "sm_100a")
    with tempfile.TemporaryDirectory() as t:
        ptx = _b._emit_ptx(cfg, "sm_100a", Path(t))["decode_tc8"]
    assert "ldmatrix.sync.aligned.m8n16.x2.shared::cta.b8x16.b4x16_p64" in ptx
    assert "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64" in ptx
    assert "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32" in ptx
    assert "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32" in ptx
    assert "__local_depot" not in ptx
