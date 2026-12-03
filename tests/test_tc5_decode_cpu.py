"""CPU check for bench/tc5_decode.py: its emulator of the int8 tensor-core decode reduces to kushkash's own decode
when the 8-bit rounding is switched off, and stays close with it on."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import tc5_decode as td  # noqa: E402


def test_emulator_matches_kushkash_decode(monkeypatch):
    c, q = td.make_cache(3, 256, 2, "cpu", torch.float32)
    ref = td.kush_decode(c, q)
    assert td.rel(td.emulate(c, q, chunk=2), ref) < 3e-2                 # 8-bit Q / P rounding only
    monkeypatch.setattr(td.torch, "round", lambda x: x)
    assert td.rel(td.emulate(c, q, chunk=2), ref) < 1e-5                 # no rounding: same attention
