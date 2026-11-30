"""Benchmark book (bench/book): the notebooks match their generator, carry no outputs, every cell parses, every
benchmark flag exists, and every chapter's analysis runs on made-up results (no GPU, no vLLM: the benchmark calls are
stubbed, so this checks the notebook code, not kushkash)."""
import ast
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[1]
BOOK = REPO / "bench" / "book"
NOTEBOOKS = sorted(BOOK.glob("*.ipynb"))


def code_cells(path):
    return [c for c in nbformat.read(path, 4).cells if c.cell_type == "code"]


def _content(path):
    """What a notebook says (cells, outputs and metadata), not how this nbformat version serializes it."""
    nb = nbformat.read(path, 4)
    return nb.metadata, [(c.cell_type, c.get("id"), c.source, c.metadata, c.get("outputs"), c.get("execution_count"))
                         for c in nb.cells]


def test_notebooks_match_generator(tmp_path):
    subprocess.run([sys.executable, str(BOOK / "make_book.py"), str(tmp_path)], check=True, capture_output=True)
    made = sorted(p.name for p in tmp_path.iterdir())
    for name in made:
        same = (_content(BOOK / name) == _content(tmp_path / name) if name.endswith(".ipynb")
                else (BOOK / name).read_text() == (tmp_path / name).read_text())
        assert same, f"bench/book/{name} differs from make_book.py's output: run python bench/book/make_book.py"
    assert {p.name for p in NOTEBOOKS} == {n for n in made if n.endswith(".ipynb")}


def test_no_outputs_and_cells_parse():
    assert len(NOTEBOOKS) >= 14
    for nb in NOTEBOOKS:
        for c in code_cells(nb):
            assert c.outputs == [] and c.execution_count is None, f"{nb.name}: outputs committed"
            ast.parse(c.source, filename=nb.name)


def test_benchmark_flags_exist():
    """Every --flag the notebooks pass to bench/*.py or bench/rag/*.py is defined by that script."""
    src = "\n".join(c.source for nb in NOTEBOOKS for c in code_cells(nb))
    calls = re.findall(r'bench\("(\w+\.py)",\s*((?:f?"[^"]*"\s*)+)', src)
    calls += re.findall(r"BENCH / '(\w+\.py)'\}([^\"\n]*)", src)
    calls += [(s, a) for s, a in re.findall(r"KIT / '(\w+\.py)'\}([^)]*)\)", src)]
    scen = re.search(r"SCEN = \{(.*?)\}", src, re.S)
    calls.append(("rag_client.py", scen.group(1)))
    assert len(calls) > 20
    for script, args in calls:
        rag = REPO / "bench" / "rag" / script
        text = (rag if rag.exists() else REPO / "bench" / script).read_text()
        for flag in set(re.findall(r"(--[a-z][a-z0-9-]*)", args)):
            assert f'"{flag}"' in text, f"{script} has no {flag}"


# ---------------------------------------------------------------- dry run on made-up results
def _wj(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _qdir(d, model, kvs, rng, bias=None):
    md = d / model.replace("/", "__")
    md.mkdir(parents=True, exist_ok=True)
    base = rng.random((4, 400)).astype(np.float32)
    for kv in kvs:
        nll = base + (bias or {}).get(kv, 0.001) * (kv != "auto")
        np.savez_compressed(md / f"{kv}.npz", nll=nll, top1=np.zeros((4, 400), np.int32))
        (md / f"{kv}.json").write_text(json.dumps({"model": model, "kv": kv, "tensor_parallel": 1,
                                                   "kv_tokens": 3000 if kv.startswith("kush") else 1000,
                                                   "ppl": float(np.exp(nll.astype(np.float64).mean()))}))


def _fake_results(R):
    rng = np.random.default_rng(0)
    _wj(R / "02_capacity/pinned_4g.jsonl", [{"kv": "auto", "kv_tokens": 74880}, {"kv": "kush4", "kv_tokens": 259072},
                                            {"kv": "kush8", "kv_tokens": 138912}])
    _wj(R / "02_capacity/pinned_32g.jsonl", [{"kv": "auto", "kv_tokens": 599040}, {"kv": "kush4", "kv_tokens": 2072576}])
    _wj(R / "02_capacity/charged_090.jsonl", [{"kv": k, "kv_tokens": t} for k, t in
                                              (("auto", 73728), ("kush4", 230208), ("auto", 82944), ("kush4", 265664))])
    for m in ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"):
        _qdir(R / "03_quality", m, ["auto", "fp8", "kush8", "kush4"], rng, bias={"fp8": 3.0})
    _qdir(R / "05_long_context/q_long", "Qwen/Qwen2.5-7B-Instruct", ["auto", "kush4"], rng)
    nd = R / "05_long_context/niah128/Qwen__Qwen2.5-7B-Instruct"
    nd.mkdir(parents=True)
    for kv in ("auto", "kush4"):
        np.savez_compressed(nd / f"{kv}.npz", decode_ok=np.ones(44, bool), lp=np.zeros(44))
    pd = R / "06_under_load/pplload/Qwen__Qwen2.5-7B-Instruct"
    pd.mkdir(parents=True)
    for kv in ("auto", "kush4"):
        a = rng.random((16, 300))
        np.savez_compressed(pd / f"{kv}.npz", alone=a, loaded=a + 1e-5, alone2=a)
        (pd / f"{kv}.json").write_text(json.dumps({"background": 15}))

    def hl(ka, kk, ta, tk):
        return [{"phase": "accuracy", "kv": "auto", "kv_tokens": ka, "ppl_chunked": 6.0, "passkey_8k": "10/10",
                 "passkey_16k": "10/10"},
                {"phase": "accuracy", "kv": "kush4", "kv_tokens": kk, "ppl_chunked": 6.01, "passkey_8k": "10/10",
                 "passkey_16k": "10/10"},
                {"phase": "throughput", "kv": "auto", "throughput_out_tok_s": ta, "preemptions": 32, "whole_waves": True},
                {"phase": "throughput", "kv": "kush4@63", "throughput_out_tok_s": tk, "preemptions": 8, "whole_waves": True}]
    _wj(R / "04_throughput/headline_4g.jsonl", hl(74880, 259072, 256.1, 669.2))
    _wj(R / "04_throughput/headline_24g.jsonl", hl(449000, 1550000, 1500, 2500))
    _wj(R / "04_throughput/rivals.jsonl", [{"phase": "throughput", "kv": k, "throughput_out_tok_s": v, "max_num_seqs": s,
                                            "mean_running": s, "ms_per_step": 60, "kv_tokens": 1, "sm_mhz_median": 2415}
                                           for k, v, s in (("auto", 2251, 137), ("int4_per_token_head", 3081, 517),
                                                           ("kush4", 4993, 461))])

    def orows(ttft, rec):
        return [{"round": r, "session": s, "prompt": 12000, "ttft": ttft if r else 2.0, "gpu_hits": 0,
                 "ram_hits": 12000 - rec, "recomputed": rec, "first_token": 5} for r in range(3) for s in range(5)]
    _wj(R / "07_ram_tier/offload_reuse.jsonl", [{"kind": k, "offload_gib": g, "kv_tokens": 1, "rows": orows(t, rec)}
                                                for k, g, t, rec in (("auto", None, 3.9, 11000), ("auto", 10, 3.81, 11000),
                                                                     ("kush4", None, 3.5, 11000), ("kush4", 10, 0.137, 100))])
    for s in ("seq_short", "load_short", "load_explain", "doc_chat"):       # q3: a near tie lost, q7: a confident loss
        for kv, f in (("auto", 1.0), ("kush4", 0.8)):
            bad = lambda i: kv == "kush4" and i in (3, 7)
            _wj(R / f"09_rag/{s}_{kv}.jsonl",
                [{"tag": kv, "wall_s": 60 * f, "q": f"q{i}", "correct": not bad(i), "answer": "a" if bad(i) else "a b",
                  "toks": [["a", 0.99, 0.01], ["<e>" if bad(i) else " b", 0.5 if i == 3 else 0.95, 0.4]],
                  "ttft_s": 0.4 * f, "total_s": 1, "tpot_s": 0.01, "completion_tokens": 5, "prompt_tokens": 11000}
                 for i in range(160)])
    lm = "Qwen/Qwen2.5-72B-Instruct"
    _wj(R / "11_large_model/compare.jsonl", [
        {"kv": "auto", "kv_tokens": 70000, "ppl_chunked": 4.1, "passkey_8k": "10/10", "passkey_16k": "10/10"},
        {"kv": "kush4", "kv_tokens": 242000, "ppl_chunked": 4.11, "passkey_8k": "10/10", "passkey_16k": "10/10"}])
    _qdir(R / "11_large_model/quality", lm, ["auto", "kush4"], rng)
    _wj(R / "11_large_model/rivals.jsonl", [
        {"phase": "throughput", "kv": "auto", "throughput_out_tok_s": 300.0, "mean_running": 17},
        {"phase": "throughput", "kv": "kush4", "throughput_out_tok_s": 700.0, "mean_running": 59}])


def test_chapters_run_on_made_up_results(tmp_path, monkeypatch):
    root = tmp_path / "kk"
    monkeypatch.setenv("KK_ROOT", str(root))
    monkeypatch.setenv("KK_REPO", str(REPO))
    monkeypatch.setenv("KK_GPU", "0")
    monkeypatch.setenv("PATH", str(tmp_path / "bin") + os.pathsep + os.environ["PATH"])
    (tmp_path / "bin").mkdir()
    smi = tmp_path / "bin" / "nvidia-smi"                       # no GPU: nvidia-smi fails, as on a CPU runner
    smi.write_text("#!/bin/sh\nexit 1\n")
    smi.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(BOOK))
    import kkbook
    import importlib
    importlib.reload(kkbook)
    monkeypatch.setattr(kkbook, "run_info", lambda: {"run": "test", "commit": "test", "kushkash": "0", "vllm": "0",
                                                     "gpu": "none", "host": "ci"})
    sm = importlib.import_module("smoke_models")
    monkeypatch.setattr(sm, "fetch_config", lambda m: (_ for _ in ()).throw(OSError("offline")))
    R = root / "kk_results"
    _fake_results(R)
    for nb in [p for p in NOTEBOOKS if p.name[:2].isdigit()]:
        ns = {"__name__": "__main__"}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for i, c in enumerate(code_cells(nb)):
                if c.source.startswith("# Settings:"):         # the settings cell without clone / pip / CUDA probe
                    exec("import importlib, importlib.metadata, os, subprocess, sys\nfrom pathlib import Path\n"
                         "from kkbook import *\nCOMMIT = 'test'\nROOT = Path(os.environ['KK_ROOT'])\n"
                         f"REPO = Path({str(REPO)!r})\ndef _have(p): return False\n", ns)
                    ns.update(bench=lambda *a, **k: 0, sh=lambda *a, **k: 0)
                    if nb.name.startswith("11"):              # a large GPU: the largest candidate is picked
                        ns["gpu_info"] = lambda: {"name": "X", "cc": "9.0", "mem_gib": 178.0, "driver": "?"}
                        ns["n_gpus"] = lambda: 1
                        ns["shutil"] = types.SimpleNamespace(disk_usage=lambda p: types.SimpleNamespace(free=10 ** 13))
                    continue
                try:
                    exec(compile(c.source, f"{nb.name}#{i}", "exec"), ns)
                except Exception as e:
                    raise AssertionError(f"{nb.name} cell {i}: {type(e).__name__}: {e}\n{out.getvalue()[-2000:]}") from e
    g = json.loads((R / "gates.json").read_text())
    st = {k: v["status"] for k, v in g.items()}
    assert st["02.C1"] == "PASS" and st["03.Q4"] == "PASS" and st["04.T1"] == "PASS"
    assert st["09.G4"] == "PASS" and "confident lost" in g["09.G4"]["measured"] and st["09.G4t"] == "INFO"
    assert st["11.B0"] == "INFO" and "Qwen2.5-72B-Instruct on 1 GPU" in g["11.B0"]["measured"]
    assert st["06.U3"] == "INFO" and st["05.L1"] == "PASS"
    assert (R / "scorecard.md").exists() and "| PASS | C1 |" in (R / "scorecard.md").read_text()


def test_u1_note_branches():
    """A U1 FAIL names its cause only as far as the background counts show it."""
    cell = next(c.source for c in code_cells(BOOK / "06_under_load.ipynb") if "def u1_note" in c.source)
    fn = next(n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == "u1_note")
    ns = {}
    exec(ast.get_source_segment(cell, fn), ns)
    note = ns["u1_note"]
    assert "not recorded" in note(None, 118) and "not recorded" in note(27, None)
    assert "documented effect" in note(0, 118)                  # 0 is a recorded count, not a missing one
    assert "documented effect" in note(27, 118)
    assert "may not apply" in note(27, 40)
