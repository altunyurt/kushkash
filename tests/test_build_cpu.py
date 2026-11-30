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


@pytest.mark.parametrize("key", sorted(PTXAS))
def test_decode_smem_matches_ptxas(key):
    D, bits, G, nw = key
    est = GpuConfig(D, bits, G, "float16", "sm_80").decode_smem(nw)
    assert 0 <= PTXAS[key] - est <= 16          # ptxas rounds each allocation up to its alignment


@pytest.mark.parametrize("arch", ["sm_80", "sm_89", "sm_90", "sm_100", "sm_120"])
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("G", range(1, 13))
def test_warps_fit_static_shared_memory(arch, D, bits, G):
    cfg = GpuConfig(D, bits, G, "float16", arch)
    assert cfg.decode_smem(cfg.warps) + 16 <= SMEM_LIMIT


def test_int4_scale_staging_drops_d256_g7_g8_to_one_warp():
    assert [GpuConfig(256, 4, G, "float16", "sm_80").warps for G in (6, 7, 8)] == [2, 1, 1]
    assert [GpuConfig(256, 8, G, "float16", "sm_80").warps for G in (7, 8)] == [2, 2]   # int8: no staging
