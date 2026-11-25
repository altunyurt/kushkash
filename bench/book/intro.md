# kushkash benchmark book

Checks every measured claim in the kushkash README on **your** GPU, against vLLM's default 16-bit KV cache, and
prints the numbers side by side: default vs kushkash, the ratio, and **PASS / FAIL against a bar set before the
run**. Written for large datacenter GPUs; it runs on any NVIDIA GPU with compute capability 7.5+.

```
00 setup ─► 01 tests ─► 02 capacity ─► 03 quality ─► 04 throughput ─► 05 long context ─► 06 under load
   │            │ fail: stop here                                                         07 RAM tier
   │                                                                                      08 hybrids
   └─ records GPU / versions          09 RAG ─► 10 compatibility ─► 11 large model ─► 12 scorecard
```

## How to run

1. A machine with an NVIDIA GPU, Python 3.10+, git, >= 250 GB free disk, >= 32 GiB free RAM, internet access
   (Hugging Face downloads: Qwen2.5-7B, Qwen3-8B (+AWQ), Llama-3.1-8B, Qwen2.5-7B-1M, Qwen3.6-35B-A3B).
2. Open the chapters **in order** in Jupyter and run all cells. Each chapter starts with the same settings cell:
   it uses the kushkash checkout the notebook sits in (on Colab, where a notebook opens alone, it clones the
   repository's `main`), installs `kushkash[vllm,test]` from that checkout if missing, and writes results to
   `$KK_ROOT/kk_results/` (default `~/kk-bench`, `/content` on Colab), never inside the repository.
3. Or headless: `bash run_all.sh` (executes every chapter in place, no timeout).
4. Chapter 12 writes `kk_results/scorecard.md`.

Runs are resumable: finished results are kept and skipped (`KK_RERUN=1` redoes them). One GPU is used
(`KK_GPU`, default 0); chapter 01 also uses up to 4 GPUs for the tensor-parallel tests, chapter 03 two.

## What can differ by GPU (and why the book does what it does)

| Point | Effect | What the book does |
|---|---|---|
| **Large memory** | a 7B model's cache never fills: kushkash has nothing to gain (measured: −4% on a 96 GB GPU without memory pressure) | pins the KV budget (`--kv-gib`) for like-for-like claims; adds one production-size run (24 GiB), a 32 GiB capacity check, and chapter 11: the largest model that fits the machine |
| **Kernel architecture** | kushkash builds PTX for the GPU; if its Mojo cannot target it, it falls back to `sm_80` PTX silently (correct, maybe slower) | gate S3 reads the PTX target |
| **Compute capability 10.x** | vLLM's `nvfp4` KV cache exists only there; the README has no number for it | added as an extra rival in chapters 03-04 (INFO) |
| **fp8 attention paths differ by architecture** | the README's "fp8 breaks Qwen2.5" was measured on an L4 | gate Q4 checks it |
| **vLLM 0.34 startup** | capacity under `gpu_memory_utilization` is bimodal (cause Unknown) | pinned budgets for comparisons; C4 runs twice |

## Claims and bars

| README claim | Chapter | Bar |
|---|---|---|
| int4 holds 3.46x the tokens, int8 1.85x | 02 | >= 3.30x, >= 1.80x |
| perplexity about +0.1%, GSM8K unchanged | 03 | Δppl <= +0.02; GSM8K CI includes 0 |
| vLLM fp8 breaks Qwen2.5 | 03 | fp8 ppl >= 2x |
| throughput 2.6x (L4) / 2.2x (RTX PRO 6000) | 04 | >= 2.0x |
| faster than `int4_per_token_head` (1.62x) | 04 | >= 1.2x |
| no growth with context to 32k / 128k | 05 | <= +0.20% / +0.25% relative |
| retrieval unchanged (needles with look-alikes) | 05 | kush4 >= auto − 1 |
| perplexity unchanged under load | 06 | CI includes 0 or \|Δ\| <= 0.002 |
| RAM tier: revisit TTFT 0.137 s vs 3.81 s | 07 | <= 0.5x |
| hybrids: Δppl +0.005, prefix caching 10/10 | 08 | CI upper <= +0.02; P1-P3 PASS |
| RAG under load (not in README; G4 runs) | 09 | >= 1.10x req/s, <= 2 confident answers lost |
| (no README claim) the largest model that fits this machine | 11 | capacity >= 2.80x, Δppl <= +0.02, passkey 10/10 |

## Limits of this book

- **One run per setting**, as in the README. A ratio near its bar needs repeats (`rivals.py --repeats 3`).
- Times are known for an L4 / A100 / RTX PRO 6000 only; on other GPUs: Unknown.
- Not covered: SGLang, Hugging Face transformers, contexts beyond 128k, tensor-parallel throughput.
