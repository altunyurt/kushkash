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
    assert "PASS" in dp.prefetch_verdict(585.4, 505.5)
    assert "below the bar" in dp.prefetch_verdict(585.4, 540.0)


def _kphys(D, kt, tid):                                     # kushkash/kush/gpu.mojo _kphys
    HT = D // 32
    if kt < HT:
        return (kt // 4) * 64 + tid * 16 + (kt % 4) * 4
    return D // 2 + ((kt - HT) // 4) * 64 + tid * 16 + ((kt - HT) % 4) * 4


def _wavefronts(addrs, width):
    """Shared-memory wavefronts of one warp load (sm_80 rule: 16-byte accesses in 8-lane phases, 8-byte in
    16-lane phases; per phase, the most distinct 4-byte words that share a bank)."""
    per, total = {16: 8, 8: 16}[width], 0
    for p in range(0, 32, per):
        banks = {}
        for a in addrs[p:p + per]:
            for w in range(a // 4, (a + width) // 4):
                banks.setdefault(w % 32, set()).add(w)
        total += max(len(v) for v in banks.values())
    return total


def test_qpad_layout_reaches_the_phase_minimum():
    """MODE 6's q copies (gpu.mojo: RSQ, RSH, d + 4 * (d // 32)): every step-1 load of a page takes the minimum
    wavefronts (16-byte: 4, 8-byte: 2) for every G and D; the unpadded layout does not."""
    for D in (128, 256):
        QL = D + D // 8
        RSQ, RSH = QL + 4 * ((2 - (QL // 4) % 8 + 8) % 8), D + 4
        for G in range(1, 9):
            pad = raw = 0
            for kt in range(D // 16):
                lanes = [(min(l // 4, G - 1), _kphys(D, kt, l % 4)) for l in range(32)]
                pad += _wavefronts([4 * (g * RSQ + d + 4 * (d // 32)) for g, d in lanes], 16)
                pad += _wavefronts([2 * (g * RSH + d) for g, d in lanes], 8)
                raw += _wavefronts([4 * (g * D + d) for g, d in lanes], 16)
                raw += _wavefronts([2 * (g * D + d) for g, d in lanes], 8)
            assert pad == 6 * (D // 16), (D, G, pad)
            assert raw > pad, (D, G, raw)


def test_q_verdict_bars():
    v = dp.q_verdict(505.5, 470.0, 450.0)
    assert "PASS" in v[0] and "PASS" in v[1]
    assert "below the bar" in dp.q_verdict(505.5, 495.0, 494.0)[0]


def test_scale_verdict_bars():
    v = dp.scale_verdict(505.5, 421.1, 430.0, 500.0, 470.0, 455.0)
    assert "this step waits" in v[0] and "this step waits" not in v[1]
    assert "PASS" in v[2] and "PASS" in v[3]
    v = dp.scale_verdict(505.5, 421.1, 480.0, 480.0, 500.0, 499.0)
    assert "this step waits" not in v[0] + v[1] and "below the bar" in v[2] and "below the bar" in v[3]


def test_default_variants():
    a = dp.parse_args([])
    assert a.variants == ("full", "old", "loads", "math")
    assert "q-reg" in dp.parse_args(["--variants", "all"]).variants


def test_staged_verdict_bars():
    assert "A100 bar PASS" in dp.staged_verdict(430.5, 505.5) and "no regression" in dp.staged_verdict(430.5, 505.5)
    v = dp.staged_verdict(525.0, 505.0)
    assert "not met" in v and "REGRESSION" in v
    assert "no regression" in dp.staged_verdict(515.0, 505.0)


def test_fix_verdict_bars():
    v = dp.fix_verdict(505.0, 470.0, 490.0)
    assert "PASS" in v[0] and "below the bar" in v[1]
    assert "stage" not in dp.MODES and 12 not in dp.MODES.values()   # MODE 12 was MODE 0 under another name


def test_regcap_variants_and_ptx():
    a = dp.parse_args(["--regcap", "168,128"])
    assert a.variants[-4:] == ("full@r168", "math@r168", "full@r128", "math@r128")
    assert dp.split_variant("math@r168") == ("math", 168) and dp.split_variant("full") == ("full", None)
    ptx = ".version 8.8\n.visible .entry kern(\n\t.param .u64 p0\n)\n{\n\tret;\n}\n"
    out = dp.cap_registers(ptx, 168)
    assert out.index(".maxnreg 168") > out.index(")") and out.index(".maxnreg 168") < out.index("{")


def test_regcap_verdict_bar():
    assert "PASS" in dp.regcap_verdict(230.0, 200.0, 168, 3, 2)
    assert "no:" in dp.regcap_verdict(230.0, 215.0, 168, 3, 2)


def test_dequant_verdict_bar():
    v = dp.dequant_verdict(230.0, 215.0, 170.0)
    assert "PASS" in v[0] and "offset subtract" in v[1]
    assert "below the bar" in dp.dequant_verdict(230.0, None, 200.0)[0]
    assert dp.MODES["no-sub"] == 16 and dp.MODES["no-dq"] == 17


def test_stage_verdict_bar():
    assert "PASS" in dp.stage_verdict(230.0, "no-mma", 150.0)
    assert "below the bar" in dp.stage_verdict(230.0, "no-softmax", 210.0)
    assert dp.MODES["no-mma"] == 18 and dp.MODES["no-softmax"] == 19


def test_tally_summary_and_lines():
    rows = [[10, 20, 30, 40, 50, 60, 70, 2], [10, 20, 30, 40, 50, 60, 70, 2]]
    s = dp.tally_summary(rows)
    assert s["pages"] == 4 and abs(sum(s["share"]) - 1) < 1e-9 and s["per_page"][6] == 35.0
    assert s["loop_per_page"] == 140.0 and s["busiest_warp"] == 280
    lines = dp.tally_lines("tally", s, 1410.0)
    assert "| 5 PV mma | 35 | 25.0% |" in lines and "busiest warp 0.2 us" in lines[0]
    assert dp.MODES["tally"] == 21 and dp.MODES["tally-math"] == 20


def test_n_warps_takes_the_launch_block_int():
    assert dp.n_warps((128, 8, 1), 128) == 4096       # run_shape's block is 32 * warps (an int)


def test_qk2_verdict_bar():
    one = dp.tally_summary([[0, 0, 0, 0, 900, 0, 0, 1]])
    assert "PASS" in dp.qk2_verdict(one, dp.tally_summary([[0, 0, 0, 0, 600, 0, 0, 1]]), ("tally", "tally-qk2"))
    assert "below the bar" in dp.qk2_verdict(one, dp.tally_summary([[0, 0, 0, 0, 800, 0, 0, 1]]), ("a", "b"))
    assert dp.MODES["tally-qk2"] == 23 and "tally-math-qk2" in dp.TALLY
