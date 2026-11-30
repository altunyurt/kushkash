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


def test_gap_shares_split_the_memory_wait():
    s = dp.gap_shares(585.6, 450.4, 460.0, 580.0)           # scales from L1 remove 93% of the 135 us wait
    assert "the math waits for these" in s[0] and "the math waits for these" not in s[1]
    assert "no memory wait" in dp.gap_shares(400, 450, 400, 400)[0]


def test_prefetch_verdict_bar():
    assert "PASS" in dp.prefetch_verdict(585.7, 520.0)
    assert "below the bar" in dp.prefetch_verdict(585.7, 540.0)
