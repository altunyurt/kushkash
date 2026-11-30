"""CPU checks for bench/decode_probe.py: the shared-memory pinning arithmetic and the verdict bars."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import decode_probe as dp  # noqa: E402

def test_smallest_finds_the_first_passing_step():
    blocks = lambda d: 167936 // (38528 + d + 1024)              # A100-like: blocks per SM vs dynamic smem
    d = dp.smallest(lambda d: blocks(d) <= 2, 0, 166912 - 38528)
    assert blocks(d) == 2 and blocks(d - 256) == 3 and d % 256 == 0
    assert dp.smallest(lambda d: False, 0, 4096) is None
    assert dp.smallest(lambda d: True, 0, 4096) == 0


def test_verdict_names_the_side_that_explains_the_time():
    assert dp.verdict(600, 560, 200, 1100, 1800)[0].startswith("memory side")
    assert any("access pattern" in s for s in dp.verdict(600, 560, 200, 1100, 1800))
    assert any("latency-bound loads" in s for s in dp.verdict(600, 560, 200, 1100, 1800, loads_natural=400))
    assert dp.verdict(600, 200, 560, 1100, 1800)[0].startswith("math side")
    assert dp.verdict(600, 330, 300, 1100, 1800)[0].startswith("no overlap")
    assert dp.verdict(600, 300, 200, 1100, 1800)[0].startswith("mixed")
