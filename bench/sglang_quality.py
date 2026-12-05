"""KV-format quality under SGLang: perplexity, top-1 agreement and GSM8K, paired against SGLang's 16-bit cache.

Same measurements and file layout as bench/quality.py (vLLM), so `python bench/quality.py --report <out-dir>` prints
the table. Kinds:
  auto    SGLang's default cache (model dtype)
  fp8     --kv-cache-dtype fp8_e4m3
  nvfp4   --kv-cache-dtype nvfp4 (Blackwell: SM100 or SM120; SGLang picks flashinfer prefill + trtllm_mha decode)
  kush4 / kush8   --attention-backend kushkash, KUSHKASH_BITS=4 / 8

  ppl    wikitext-2 test, N x 2k windows, chunked prefill of --batched-tokens (later chunks read the cache),
         input-token logprobs (logprob_start_len 0, top-1) -> per-token NLL and top-1 token.
  gsm8k  zero-shot CoT, greedy, --gsm8k-tokens max (decode reads the cache).
Radix cache off (as quality.py turns vLLM's prefix caching off); page_size 32 for every kind (kushkash needs it).

  python bench/sglang_quality.py --model Qwen/Qwen3-8B-AWQ --kv auto,fp8,nvfp4,kush4 --out-dir sgq
  python bench/quality.py --report sgq
Resumable: a kind with a saved result is skipped. One process per kind.
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import GSM_SUFFIX, extract_answer, gsm8k_skip, ppl_windows, report, slug, to_num  # noqa: E402

KV_DTYPE = {"fp8": "fp8_e4m3", "nvfp4": "nvfp4"}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def engine_kwargs(kind: str, a) -> tuple[dict, dict]:
    """(sgl.Engine kwargs, environment additions) for one kind."""
    kw = dict(model_path=a.model, mem_fraction_static=a.mem, context_length=a.max_len,
              chunked_prefill_size=a.batched_tokens, disable_radix_cache=True, page_size=32,
              max_running_requests=a.max_reqs, random_seed=0, log_level="warning")
    if a.quantization:
        kw["quantization"] = a.quantization
    env = {}
    if kind.startswith("kush"):
        env["KUSHKASH_BITS"] = kind[4:]
        kw["attention_backend"] = "kushkash"
    elif kind in KV_DTYPE:
        kw["kv_cache_dtype"] = KV_DTYPE[kind]
    elif kind != "auto":
        raise ValueError(f"unknown kind {kind!r} (auto, fp8, nvfp4, kush4, kush8)")
    return kw, env


def window_nll(meta_info: dict, w: list) -> tuple[list, list]:
    """Per-token NLL and top-1 token for positions 1..len(w)-1 of one window from SGLang's input logprobs.
    SGLang may or may not include an entry for position 0 (no logprob there); every entry used is checked against
    the window's own token id, so an offset error fails loudly instead of scoring the wrong tokens."""
    lp, tops = meta_info["input_token_logprobs"], meta_info["input_top_logprobs"]
    off = len(lp) - len(w)
    if off not in (0, -1) or len(tops) != len(lp):
        raise ValueError(f"{len(lp)} input logprobs / {len(tops)} top lists for a {len(w)}-token window")
    nll, top1 = [], []
    for i in range(1, len(w)):
        e = lp[i + off]
        if e[1] != w[i] or e[0] is None:
            raise ValueError(f"position {i}: logprob entry {e[:2]} does not match token {w[i]}")
        nll.append(-e[0])
        top1.append(tops[i + off][0][1])
    return nll, top1


def finish_type(meta_info: dict) -> str:
    fr = meta_info.get("finish_reason")
    return fr.get("type", "?") if isinstance(fr, dict) else str(fr)


def run_one(a):
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer
    kw, env = engine_kwargs(a.kv, a)
    os.environ.update(env)
    import sglang as sgl

    out = os.path.join(a.out_dir, slug(a.model))
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    log(f"{a.model} kv={a.kv}: loading {kw}")
    eng = sgl.Engine(**kw)
    info = eng.get_server_info()
    meta = {"vllm": None, "engine": f"SGLang {sgl.__version__}", "model": a.model, "kv": a.kv,
            "kv_tokens": info.get("max_total_num_tokens"), "quantization": a.quantization, "win": a.win,
            "split": a.split, "batched_tokens": a.batched_tokens, "mem": a.mem, "max_len": a.max_len,
            "max_num_seqs": a.max_reqs,
            "sglang": {k: info.get(k) for k in ("kv_cache_dtype", "attention_backend", "prefill_attention_backend",
                                                "decode_attention_backend", "prefill_kv_cache_dequant_dtype",
                                                "page_size", "cuda_graph_max_bs", "max_running_requests")},
            "env": {k: v for k, v in os.environ.items() if k.startswith(("KUSHKASH_", "SGLANG_", "PYTORCH_CUDA"))}}
    if a.kv.startswith("kush"):
        import kushkash
        from kushkash._ops import rotation_enabled
        meta.update(rotate=rotation_enabled(int(a.kv[4:])), kushkash=getattr(kushkash, "__version__", None))
    log(f"   {meta['sglang']}, KV tokens {meta['kv_tokens']}")
    arrays = {}

    windows = ppl_windows(tok, a.split, a.win, a.ppl_windows) if a.ppl_windows else []
    n = len(windows)
    if n == 0 and a.ppl_windows:
        raise SystemExit(f"no {a.split} text of {a.win} tokens")
    nll = np.zeros((n, a.win - 1), np.float32)
    top1 = np.zeros((n, a.win - 1), np.int32)
    log(f"1/2 perplexity: {n} x {a.win} tokens, prefill chunks of {a.batched_tokens}" if n else "1/2 perplexity: off")
    for s in range(0, n, 16):
        wins = windows[s:s + 16]
        outs = eng.generate(input_ids=wins, sampling_params={"max_new_tokens": 1, "temperature": 0},
                            return_logprob=True, logprob_start_len=0, top_logprobs_num=1)
        for j, (w, o) in enumerate(zip(wins, outs)):
            nll[s + j], top1[s + j] = window_nll(o["meta_info"], w)
    if n:
        arrays.update(nll=nll, top1=top1)
        meta.update(ppl=round(math.exp(float(nll.astype(np.float64).mean())), 4), ppl_windows=n)
        log(f"   ppl = {meta['ppl']}")
    else:
        meta.update(ppl=None, ppl_windows=0)

    skip = gsm8k_skip(a.gsm8k_n, meta["ppl"], a.skip_gsm8k_ppl)
    if skip:
        meta["gsm8k_skipped"] = skip
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        m = len(ds) if a.gsm8k_n < 0 else min(a.gsm8k_n, len(ds))
        prompts = [tok.apply_chat_template([{"role": "user", "content": ds[i]["question"] + GSM_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for i in range(m)]
        log(f"2/2 GSM8K: {m} questions, greedy, max {a.gsm8k_tokens} tokens")
        outs = eng.generate(prompt=prompts, sampling_params={"max_new_tokens": a.gsm8k_tokens, "temperature": 0})
        gold = [to_num(ds[i]["answer"].split("####")[-1]) for i in range(m)]
        recs, ok = [], []
        for i, o in enumerate(outs):
            txt = o["text"]
            p = extract_answer(txt)
            ok.append(p is not None and gold[i] is not None and abs(p - gold[i]) < 1e-6)
            recs.append({"i": i, "gold": gold[i], "pred": p, "ok": ok[-1],
                         "len": o["meta_info"].get("completion_tokens"), "finish": finish_type(o["meta_info"]),
                         "text": txt})
        arrays["gsm8k"] = np.array(ok, dtype=bool)
        meta.update(gsm8k_n=m, gsm8k_acc=round(float(np.mean(ok)), 4),
                    gsm8k_truncated=sum(r["finish"] == "length" for r in recs))
        with gzip.open(os.path.join(out, a.kv + ".gsm8k.jsonl.gz"), "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        log(f"   GSM8K = {meta['gsm8k_acc']} ({meta['gsm8k_truncated']} hit max tokens)")

    np.savez_compressed(os.path.join(out, a.kv + ".npz"), **arrays)
    with open(os.path.join(out, a.kv + ".json"), "w") as f:      # written last: marks the run complete
        json.dump(meta, f)
    try:
        eng.shutdown()
    except Exception:
        pass
    print("RESULT " + json.dumps(meta), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B-AWQ")
    ap.add_argument("--kv", default="auto,fp8,nvfp4,kush4", help="comma list; auto is always run first")
    ap.add_argument("--out-dir", default="sglang_quality")
    ap.add_argument("--quantization", default=None, help="weights, e.g. fp8 (default: the checkpoint's own)")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--mem", type=float, default=0.85, help="mem_fraction_static, same for every kind")
    ap.add_argument("--max-reqs", type=int, default=256, help="max_running_requests, same for every kind")
    ap.add_argument("--batched-tokens", type=int, default=256,
                    help="chunked_prefill_size (small = ppl reads the cache)")
    ap.add_argument("--win", type=int, default=2048)
    ap.add_argument("--split", default="test", choices=["test", "train", "pg19"])
    ap.add_argument("--ppl-windows", type=int, default=128, help="0 = perplexity off")
    ap.add_argument("--gsm8k-n", type=int, default=-1, help="-1 = all 1,319, 0 = off")
    ap.add_argument("--gsm8k-tokens", type=int, default=1024)
    ap.add_argument("--skip-gsm8k-ppl", type=float, default=50.0, help="skip GSM8K for collapsed formats")
    ap.add_argument("--timeout", type=int, default=5400, help="seconds per kind")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.win >= a.max_len:
        ap.error(f"--win {a.win} must be smaller than --max-len {a.max_len}")
    if a.one:
        return run_one(a)
    from vllm_compare import wait_gpu_free
    kvs = a.kv.split(",")
    kvs = ["auto"] + [k for k in kvs if k != "auto"]
    md = os.path.join(a.out_dir, slug(a.model))
    os.makedirs(md, exist_ok=True)
    for kv in kvs:
        engine_kwargs(kv, a)                                   # unknown kind: fail before any GPU work
        done = os.path.join(md, kv + ".json")
        if os.path.exists(done):
            log(f"{kv}: saved, skipped")
            continue
        wait_gpu_free()
        cmd = [sys.executable, "-u", __file__, "--one", "--kv", kv] + [
            x for k, v in vars(a).items() if k not in ("kv", "one", "timeout") and v is not None
            for x in (f"--{k.replace('_', '-')}", str(v))]
        rc = None
        with open(os.path.join(md, kv + ".log"), "ab") as lf:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            t_end = time.time() + a.timeout
            os.set_blocking(p.stdout.fileno(), False)
            while True:
                try:
                    chunk = os.read(p.stdout.fileno(), 65536)
                except BlockingIOError:
                    chunk = None
                if chunk:
                    lf.write(chunk)
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.flush()
                    continue
                if chunk == b"" or p.poll() is not None:
                    rc = p.wait()
                    break
                if time.time() > t_end:
                    p.kill()
                    rc = p.wait()
                    log(f"{kv}: killed after --timeout {a.timeout} s")
                    break
                time.sleep(0.2)
        log(f"{kv}: " + ("done" if rc == 0 and os.path.exists(done) else f"FAILED (exit {rc}); see {kv}.log"))
    print(report(a.out_dir))


if __name__ == "__main__":
    main()
