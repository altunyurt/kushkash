"""vLLM plugin entry point without vLLM: the untested-version warning (vLLM itself is not imported)."""
from kushkash.vllm import TESTED, untested_vllm


def test_tested_range_is_quiet():
    for v in ("0.31.0", "0.32.1", "0.33.0", "0.34.0", "0.34.0+cu130", "0.34.1rc2"):
        assert untested_vllm(v) is None, v


def test_outside_range_warns():
    for v in ("0.30.2", "0.35.0", "1.0.0"):
        msg = untested_vllm(v)
        assert msg and v in msg and "0.31 to 0.34" in msg


def test_unparsable_is_quiet():
    for v in ("", "dev", "0", "main.abc"):
        assert untested_vllm(v) is None


def test_range_matches_pyproject():
    import re
    from pathlib import Path
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    pin = re.search(r'"vllm\s*>=\s*(\d+)\.(\d+)\s*,\s*<\s*(\d+)\.(\d+)\s*"', text)
    assert pin, "pyproject.toml: no vllm>=A.B,<C.D pin found (update this test if the pin's form changed)"
    lo, hi = (int(pin[1]), int(pin[2])), (int(pin[3]), int(pin[4]) - 1)
    assert TESTED == (lo, hi)
