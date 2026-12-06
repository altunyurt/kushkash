"""CPU checks for bench/decode_variants.py (variant parsing, instances and their shared-memory gate, the verdict bar)
and _build.GpuConfig.decode_smem's stage switch."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import decode_variants as dv  # noqa: E402
from kushkash import _build as B  # noqa: E402


def test_parse_variant():
    assert dv.parse_variant("default") is None
    assert dv.parse_variant("n2.pf0.st1") == (2, 0, 1)
    for bad in ("n3.pf0.st1", "n2.pf2.st0", "x2.pf0.st0", "n2.pf0", "n2"):
        with pytest.raises(ValueError):
            dv.parse_variant(bad)


def test_decode_smem_stage_switch():
    c = B.GpuConfig(256, 4, 8, "float16", "sm_90")
    assert c.decode_smem(2, stage=True) == 51840                              # 0.6.4's build
    assert c.decode_smem(2) == c.decode_smem(2, stage=False) == 47232         # 0.6.5: D 256 int4 unstaged
    assert c.decode_smem(2, stage=False) <= B.SMEM_LIMIT < c.decode_smem(2, stage=True)
    assert c.warps == 1
    assert B.GpuConfig(128, 4, 4, "float16", "sm_90").decode_smem(4) == 43648   # D 128: still staged
    assert B.GpuConfig(256, 4, 7, "float16", "sm_90").decode_smem(2, stage=True) == 50160
    assert B.GpuConfig(256, 4, 7, "float16", "sm_90").decode_smem(2, stage=False) == 45552
    c8 = B.GpuConfig(128, 8, 4, "float16", "sm_90")
    assert c8.decode_smem(4) == c8.decode_smem(4, stage=True)                 # int8: never staged


def test_instances():
    c = B.GpuConfig(256, 4, 8, "float16", "sm_100")
    assert dv.instance(c, "default") == ("kush_decode_tc[256, 4, 8, 1, DType.float16, 0, 0, 0]", 1)
    assert dv.instance(c, "n1.pf1.st1") == ("kush_decode_tc[256, 4, 8, 1, DType.float16, 0, 1, 1]", 1)   # 0.6.4
    assert dv.instance(c, "n2.pf0.st0") == ("kush_decode_tc[256, 4, 8, 2, DType.float16, 0, 0, 0]", 2)
    with pytest.raises(ValueError, match="shared memory"):
        dv.instance(c, "n2.pf0.st1")                                          # 51,840 B > 48 KB
    for name, (hkv, G, D, vs) in dv.SETS.items():
        for v in vs:
            dv.instance(B.GpuConfig(D, 4, G, "float16", "sm_80"), v)          # every listed variant fits


def _res(times):
    return {s: {v: {"us": t, "spread": 0.01} for v, t in rows.items()} for s, rows in times.items()}


def test_verdict_bar():
    r = _res({"a": {"default": 100, "x": 90, "y": 94}, "b": {"default": 100, "x": 96, "y": 93}})
    v = dv.verdict(256, r)
    assert "**-> y replaces the default (bar 0.95)**" in v                    # x fails shape b (0.96)
    assert "**-> keep the default" in dv.verdict(128, _res({"a": {"default": 100, "x": 98}}))[-1]
    noisy = _res({"a": {"default": 100, "x": 80}})
    noisy["a"]["x"]["spread"] = 0.05
    assert dv.verdict(256, noisy)[0].startswith("INVALID")


def test_setup_converts_cli_dtype(monkeypatch):
    """The CLI's dtype string must reach KushCache as a torch dtype (A100 run 2026-12-06: every check failed)."""
    import types
    import torch
    seen = {}

    class Stop(Exception):
        pass

    def fake_cache(*a, **k):
        seen["dtype"] = k["dtype"]
        raise Stop
    monkeypatch.setitem(sys.modules, "kushkash", types.SimpleNamespace(KushCache=fake_cache))
    monkeypatch.setitem(sys.modules, "kushkash.cache", types.SimpleNamespace(rotate=None))
    with pytest.raises(Stop):
        dv.setup(1, 32, 1, 4, 128, "bfloat16")
    assert seen["dtype"] is torch.bfloat16


def test_probe_with_mode():
    import decode_probe as dp
    assert dp.with_mode("kush_decode_tc[128, 4, 4, 4, DType.float16]", 2) == \
        "kush_decode_tc[128, 4, 4, 4, DType.float16, 2]"
    assert dp.with_mode("kush_decode_tc[256, 4, 8, 1, DType.float16, 0, 0, 0]", 21) == \
        "kush_decode_tc[256, 4, 8, 1, DType.float16, 21, 0, 0]"
