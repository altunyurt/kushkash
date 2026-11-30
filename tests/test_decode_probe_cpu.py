"""CPU checks for bench/decode_probe.py: the shared-memory pinning arithmetic and the verdict bars."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import decode_probe as dp  # noqa: E402

A100 = dict(smem_sm=167936, reserved=1024, optin=166912)       # sm_80: 164 KB per SM, 1 KB reserved per block


def test_pin_smem_holds_blocks_exactly():
    static = 38528                                              # kush_decode_tc[128, 4, 4, 4, fp16], ptxas sm_80
    for blocks in (1, 2, 3):
        dyn = dp.pin_smem(static, blocks=blocks, **A100)
        assert dyn is not None and dyn % 256 == 0
        per = static + dyn + A100["reserved"]
        assert blocks * per <= A100["smem_sm"] < (blocks + 1) * per


def test_pin_smem_refuses_what_cannot_fit():
    assert dp.pin_smem(100_000, blocks=2, **A100) is None       # two such blocks never fit


def test_verdict_names_the_side_that_explains_the_time():
    assert dp.verdict(600, 560, 200, 1100, 1800)[0].startswith("memory side")
    assert any("access pattern" in s for s in dp.verdict(600, 560, 200, 1100, 1800))
    assert any("latency-bound loads" in s for s in dp.verdict(600, 560, 200, 1100, 1800, loads_natural=400))
    assert dp.verdict(600, 200, 560, 1100, 1800)[0].startswith("math side")
    assert dp.verdict(600, 330, 300, 1100, 1800)[0].startswith("no overlap")
    assert dp.verdict(600, 300, 200, 1100, 1800)[0].startswith("mixed")
