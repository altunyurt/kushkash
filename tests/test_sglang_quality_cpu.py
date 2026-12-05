"""CPU checks for bench/sglang_quality.py (input-logprob parsing, kind -> engine arguments, report through
quality.py) and bench/sglang_spike.py's kush4-vs-nvfp4 verdict. SGLang is not imported."""
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import quality  # noqa: E402
import sglang_quality as sq  # noqa: E402
import sglang_spike as sp  # noqa: E402

A = SimpleNamespace(model="m", mem=0.85, max_len=4096, batched_tokens=256, max_reqs=256, quantization=None)


def _meta(w, with_first=True):
    lp = [(-0.5 * i, t, None) for i, t in enumerate(w)]
    tops = [[(-0.1, 100 + i, None)] for i in range(len(w))]
    lp[0], tops[0] = (None, w[0], None), None
    if not with_first:
        lp, tops = lp[1:], tops[1:]
    return {"input_token_logprobs": lp, "input_top_logprobs": tops}


@pytest.mark.parametrize("with_first", [True, False])
def test_window_nll_both_layouts(with_first):
    w = [7, 8, 9, 10]
    nll, top1 = sq.window_nll(_meta(w, with_first), w)
    assert nll == [0.5, 1.0, 1.5]
    assert top1 == [101, 102, 103]


def test_window_nll_rejects_offset_errors():
    w = [7, 8, 9, 10]
    m = _meta(w)
    m["input_token_logprobs"] = m["input_token_logprobs"][2:]      # two entries short
    m["input_top_logprobs"] = m["input_top_logprobs"][2:]
    with pytest.raises(ValueError):
        sq.window_nll(m, w)
    m = _meta(w)
    m["input_token_logprobs"][2] = (-1.0, 99, None)                # token id does not match the window
    with pytest.raises(ValueError, match="position 2"):
        sq.window_nll(m, w)


def test_engine_kwargs():
    kw, env = sq.engine_kwargs("auto", A)
    assert "kv_cache_dtype" not in kw and "attention_backend" not in kw and env == {}
    assert kw["page_size"] == 32 and kw["disable_radix_cache"] and kw["chunked_prefill_size"] == 256
    assert sq.engine_kwargs("nvfp4", A)[0]["kv_cache_dtype"] == "nvfp4"
    assert sq.engine_kwargs("fp8", A)[0]["kv_cache_dtype"] == "fp8_e4m3"
    kw, env = sq.engine_kwargs("kush4", A)
    assert kw["attention_backend"] == "kushkash" and env == {"KUSHKASH_BITS": "4"} and "kv_cache_dtype" not in kw
    with pytest.raises(ValueError):
        sq.engine_kwargs("int4_per_token_head", A)


def test_finish_type():
    assert sq.finish_type({"finish_reason": {"type": "length", "length": 1024}}) == "length"
    assert sq.finish_type({"finish_reason": "stop"}) == "stop"


def test_report_reads_sglang_rows(tmp_path):
    import numpy as np
    d = tmp_path / "m"
    d.mkdir()
    rng = np.random.default_rng(0)
    base = rng.uniform(1, 3, (8, 15)).astype(np.float32)
    top = rng.integers(0, 50, (8, 15)).astype(np.int32)
    for kv, shift in (("auto", 0.0), ("nvfp4", 0.01)):
        np.savez_compressed(d / f"{kv}.npz", nll=base + shift, top1=top)
        meta = {"engine": "SGLang 0.5.22", "vllm": None, "model": "m", "kv": kv, "kv_tokens": 1000 * (1 + shift * 300),
                "win": 16, "split": "test", "ppl_windows": 8, "gsm8k_n": None}
        json.dump(meta, open(d / f"{kv}.json", "w"))
    out = quality.report(str(tmp_path), B=200)
    assert "SGLang 0.5.22, weights" in out and "vLLM None" not in out
    assert "| nvfp4 | 4000.0 | 4.00x |" in out


def _row(kind, tps, kv, mhz=2400, pending=900):
    return {"kind": kind, "tp_out_tokens": tps * 300, "tp_s": 300, "kv_tokens": kv, "tp_pending": pending,
            "max_running_requests": 768, "sm_mhz_median": mhz,
            "gpu": {"power.limit": 600.0, "power.default_limit": 600.0, "clocks.max.sm": 2430.0}}


def test_verdict_bar():
    v = sp.verdict([_row("default", 2000, 500), _row("kush4", 4200, 1800), _row("nvfp4", 4000, 1900)])
    assert any("1.050 -> kush4 faster" in x for x in v)
    v = sp.verdict([_row("kush4", 4100, 1800), _row("nvfp4", 4000, 1900)])
    assert any("tie (within 5%)" in x for x in v)
    v = sp.verdict([_row("kush4", 3700, 1800), _row("nvfp4", 4000, 1900, mhz=2300, pending=100)])
    assert any("nvfp4 faster" in x for x in v)
    assert any("nvfp4: queue full at window end NO" in x for x in v)
    assert any("OVER 3%" in x for x in v)
