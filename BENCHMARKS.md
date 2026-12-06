# kushkash benchmarks

Every measured result behind the [README](README.md)'s summary, in two kinds of table: a **setups** table (what ran:
engine, model, GPU, memory, request shape) and a **results** table keyed by the setup's ID (T = throughput,
Q = quality). "—" means not recorded in that run. Calculated values are not listed.

| Section | Contents |
|---|---|
| [1. Serving throughput](#1-serving-throughput) | [method](#method), [setups](#throughput-setups), [results](#throughput-results), [why the gain differs by GPU](#why-the-gain-differs-by-gpu), [kernel changes by version](#kernel-changes-by-version), [RAM tier](#ram-as-a-second-tier-time-to-first-token) |
| [2. Quality](#2-quality) | [method](#method-1), [setups](#quality-setups), [results](#quality-results), [run-to-run variation](#run-to-run-variation-gsm8k-qwen3-8b), [long context](#long-context-32k-to-128k), [retrieval](#retrieval), [under load](#under-serving-load) |
| [3. Reproduce](#3-reproduce) | commands for each table |

## 1. Serving throughput

### Method

| | |
|---|---|
| Metric | output tokens/s with the request queue kept full |
| Whole wave | every request in flight finishes and is replaced once, so each cache type covers the same mix of prompt processing and generation (`bench/rivals.py`, `bench/headline.py`) |
| Fixed window | a 300 s window instead of a whole wave (T17, T18): covers a different part of a wave per cache type, so the ratio may be off by an unmeasured amount |
| KV memory | either pinned (same bytes for every cache type) or set by `--gpu-memory-utilization`, which charges kushkash's buffers |
| Runs | one per setting unless the setup says otherwise |

### Throughput setups

| ID | Engine | Model (weights) | GPU | KV memory | Prompt + output tokens | Window | kushkash kernel | Runs |
|---|---|---|---|---|---|---|---|---|
| T1 | vLLM 0.31 | Qwen2.5-7B-Instruct (bf16) | L4 | 4 GiB pinned | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T2 | vLLM 0.34 | Qwen2.5-7B-Instruct (bf16) | RTX PRO 6000 | 4 GiB pinned | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T3 | vLLM 0.34 | Qwen2.5-7B-Instruct (bf16) | A100 80 GB | 4 GiB pinned | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T4 | vLLM 0.34 | Qwen2.5-7B-Instruct (bf16) | RTX PRO 6000 | 24 GiB pinned | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T5 | vLLM 0.34 | Qwen2.5-7B-Instruct (bf16) | A100 80 GB | 24 GiB pinned | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T6 | vLLM 0.31 | Qwen3-8B-AWQ | RTX PRO 6000 | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.2 | 1 per cache |
| T7 | vLLM 0.34 | Qwen3-8B-AWQ | RTX PRO 6000 | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T8 | vLLM 0.34 | Qwen3-8B-AWQ | A100 80 GB (400 W cap) | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.2 | 1 |
| T9 | vLLM 0.34 | Qwen3-8B-AWQ | A100-SXM4-40GB | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.3 | 3 (spread < 0.1%) |
| T10 | vLLM 0.34 | Qwen3-8B-AWQ | H100 80GB HBM3 | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.3 | 1 |
| T11 | vLLM 0.34 | Qwen3-8B-AWQ | B200 | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.3 | 2 (spread < 0.1%) |
| T12 | vLLM 0.34 | Qwen3-8B-AWQ | B200 | utilization 0.90 | 2,048 + 2,048 | whole wave | 0.6.3 | 1 per cache, one session |
| T13 | vLLM 0.34 | Qwen2.5-72B-Instruct-AWQ | RTX PRO 6000 | utilization 0.90 (~44 GiB KV) | 2,048 + 2,048 | whole wave | — | 1 |
| T14 | vLLM 0.31 | Qwen3.6-35B-A3B (bf16, hybrid) | RTX PRO 6000 | utilization 0.90 | 16,384 + 2,048 | whole waves | — | 1 |
| T15 | vLLM 0.31 | Qwen3.6-27B (bf16, hybrid) | RTX PRO 6000 | utilization 0.90 | 16,384 + 2,048 | whole waves | — | 1 |
| T16 | vLLM 0.34 | Qwen3.6-35B-A3B (bf16, hybrid) | A100 80 GB | utilization 0.95, `--max-num-seqs` 768 | 4,096 + 2,048 | whole wave | 0.6.4 and 0.6.5 | 1 per kernel (0.6.4: 3) |
| T17 | SGLang 0.5.22 | Qwen2.5-7B-Instruct (bf16) | L4 | `mem_fraction_static` 0.85, 384 requests max | 2,048 + 1,024 | fixed 300 s, no rotation | — | 1 |
| T18 | vLLM | Qwen2.5-7B-Instruct (FP8 weights) | L4 | — | — | fixed window | — | 1 |

### Throughput results

| Setup | Cache | KV tokens (x 16-bit) | Requests in flight | ms per step | Output tok/s | x 16-bit |
|---|---|---|---|---|---|---|
| T1 | 16-bit (vLLM default) | 74,896 (1x) | 24.6 | 96 | 256.1 | 1.00x |
| T1 | **kushkash int4** | 259,104 (3.46x) | 69.2 | 104 | 669.2 | **2.61x** |
| T1 | kushkash int8 | 138,912 (1.85x) | — | — | — | — |
| T2 | kushkash int4 | — | — | — | — | **2.38x** |
| T3 | kushkash int4 | — | — | — | — | **2.14x** |
| T4 | kushkash int4 | — | — | — | — | **2.22x** |
| T5 | kushkash int4 | — | — | — | — | **1.63x** |
| T6 | 16-bit (vLLM default) | 567,440 (1x) | 137 | 61 | 2,251 | 1.00x |
| T6 | `turboquant_4bit_nc` | 2.90x | 398 | 260 | 1,535 | 0.68x |
| T6 | `int4_per_token_head` | **3.74x** | 517 | 169 | 3,081 | 1.37x |
| T6 | **kushkash int4** | 3.39x | 461 | 93 | **4,993** | **2.22x** |
| T7 | kushkash int4 | — | — | — | — | **2.25x** |
| T8 | 16-bit (vLLM default) | — | 112 | 58.5 | 1,914 | 1.00x |
| T8 | **kushkash int4** | — | 384 | 119.8 | 3,218 | **1.68x** |
| T9 | 16-bit (vLLM default) | — | 49 | 29.2 | 1,675 | 1.00x |
| T9 | **kushkash int4** | — | 165 | 54.6 | 3,039 | **1.81x** |
| T10 | 16-bit (vLLM default) | — | 109 | 25.3 | 4,308 | 1.00x |
| T10 | **kushkash int4** | — | 364 | 47.2 | 7,684 | **1.78x** |
| T11 | 16-bit (vLLM default) | — | 264 | 41.6 | 6,371 | 1.00x |
| T11 | **kushkash int4** | — | 898 | 125.0 | 7,240 | **1.14x** |
| T12 | 16-bit (vLLM default) | 1.00x | 264 | 41.8 | 6,330 | 1.00x |
| T12 | **kushkash int4** | 3.41x | 899 | 124.9 | 7,252 | 1.15x |
| T12 | `fp8` | 2.00x | 526 | 62.4 | 8,491 | 1.34x |
| T12 | `nvfp4` | **3.50x** | 922 | 97.5 | **9,560** | **1.51x** |
| T13 | 16-bit (vLLM default) | 1x | 32.9 | — | — | 1.00x |
| T13 | **kushkash int4** | 3.35x | 101.7 | — | — | **1.58x** |
| T14 | **kushkash int4** | — | — | — | — | **1.63x** |
| T15 | **kushkash int4** | — | — | — | — | **1.65x** |
| T16 | 16-bit (vLLM default) | 247,125 (1x) | 31.9 | 30.9 | 1,036.5 | 1.00x |
| T16 | kushkash int4, 0.6.4 kernel | 437,452 (1.77x) | 57.8 | 41.7 | 1,389.5–1,390.0 | **1.34x** |
| T16 | **kushkash int4, 0.6.5 kernel** | 437,452 (1.77x) | 57.8 | 40.0 | **1,447.5** | 1.40x (16-bit row from the 0.6.4 session) |
| T17 | 16-bit (SGLang default, flashinfer) | 79,104 (1x) | — | — | 274.5 | 1.00x |
| T17 | **kushkash int4** | 252,352 (3.19x) | — | — | 582.2 | **2.12x** |
| T17 | kushkash int8 | 135,296 (1.71x) | — | — | 431.9 | 1.57x |
| T18 | kushkash int4 | — | — | — | — | **1.90x** |

"—": not recorded in that run.

| Setup | Note |
|---|---|
| T1 | best `max_num_seqs` per cache (table below); 16-bit 32 preemptions, int4 8; passkey 8k / 16k 10/10 for 16-bit, int4 and int8 |
| T1 | requests that fit at 4k tokens each: 16-bit 18, int4 63 (3.50x), int8 33 (1.83x) |
| T1 | KV memory pinned at 4 GiB, kushkash's buffers on top; under `--gpu-memory-utilization`, which charges them, int4 holds 3.19x ([Q1](#quality-results)) |
| T6 | `--max-model-len 4096`, `--max-num-seqs` = tokens held ÷ 4,096; GPU clock 2,415 MHz, except `turboquant_4bit_nc` at 2,235 MHz (later run, 600 W power limit) |
| T6 | `nvfp4` not included: vLLM 0.31 offers it on compute capability 10.x only (this GPU is 12.0). vLLM 0.34 also offers it on 8.x, 9.x and 12.x (its source); not measured there |
| T12 | quality of the same caches: [Q6](#quality-results) |
| T13 | 7 of 128 perplexity windows non-finite with either cache (the model's fp16 weights) |
| T14, T15 | requests that fit by request length: [hybrid models](README.md#hybrid-models-qwen35--36) |
| T16 | 0.6.4 kernel: three runs within 0.04%; `--mem 0.90` left no room for the cache on this GPU |
| T17 | prefill tok/s (6k-token prompts): 16-bit 3,532, int4 3,559, int8 3,595; passkey 6/6 for all, greedy answers identical; capacity below 3.46x because the plugin's exact key buffer (337 MiB at 384 requests) comes out of the same memory |

T1, output tok/s by `max_num_seqs` (same run):

| `max_num_seqs` | 16-bit | kushkash int4 |
|---|---|---|
| what fits (18 / 63) | 223.3 | 650.9 (no preemptions) |
| 71 | — | **669.2** |
| 256 (vLLM's default) | **256.1** | 639.7 (443 preemptions; no whole wave in 30 minutes) |

### Why the gain differs by GPU

With the queue full, every request in flight produces one token per decode step, so output tok/s tracks
1 ÷ (step time per request in flight). Holding more requests does not raise throughput by itself; the gain is how
much cheaper each request's share of a step becomes.

```
step = weight matrix products (grow with requests in flight; the cache does not change them) + attention

16-bit cache   |== weights ==|=========== attention: 3.46x the bytes ===========|
kushkash int4  |== weights ==|==== attention: fewer bytes, more work per byte ====|
```

| Setup | GPU | 16-bit: ms per request | kushkash int4: ms per request | ratio | tok/s ratio |
|---|---|---|---|---|---|
| T9 | A100-SXM4-40GB | 0.601 | 0.331 | 1.82 | 1.81x |
| T10 | H100 80GB HBM3 | 0.233 | 0.130 | 1.80 | 1.78x |
| T11 | B200 | 0.158 | 0.139 | 1.13 | 1.14x |

ms per request = ms per step ÷ requests in flight ([T results](#throughput-results)).

| Finding | GPU | Measured |
|---|---|---|
| The int4 decode kernel is limited by its arithmetic, not memory bandwidth (`bench/decode_probe.py`, 128 sequences x 4,096 tokens) | B200 | arithmetic alone = 90% of the kernel's time |
| | H100 | arithmetic alone = 92%; the kernel reads at 82% of the plain-copy rate |
| | L4, RTX PRO 6000 | limited by memory bandwidth (0.6.3's change below barely moved them) |
| The model's 4-bit AWQ weights are slow on the B200 (one-off scripts outside this repository; 16-token prompts, slope between 128 and 512 requests) | B200 | vLLM AWQ matrix products 0.040 ms per request per step; bf16 matrix products of the same shapes (random weights, a lower bound) 0.009 ms |
| At equal batch the int4 step is still faster | A100 40 GB (vLLM 0.31) | 49 requests: int4 1.36x the 16-bit cache's tok/s |

Not measured: serving on the B200 with 16-bit or FP8 weights.

### Kernel changes by version

| Version | Change | GPU | Kernel shape (`bench/`) | Kernel time vs the previous version |
|---|---|---|---|---|
| 0.6.3 | each page's scale block copied to shared memory one page ahead | A100 80 GB | head size 128, 128 x 4,096 (`decode_probe.py`) | −15.6% |
| 0.6.3 | | B200 | same | −17.8% |
| 0.6.3 | | RTX PRO 6000 | same | −1.6% |
| 0.6.3 | | L4 | same | −0.8% |
| 0.6.5 | head size 256 int4 built without the code prefetch and the scale staging (they pushed it past 255 registers into 248 B of spilled local memory per thread) | A100 | 4 query heads per KV head, 128 x 4,096 / 16 x 16,384 (`decode_variants.py`) | 0.570x / 0.577x |
| 0.6.5 | | A100 | 8 query heads per KV head, same shapes | 0.567x / 0.578x |

- 0.6.5 serving effect: [T16](#throughput-results), +4.2% tok/s (41.7 → 40.0 ms per step). Head size 128 builds are
  unchanged. Other GPUs: not measured.

### RAM as a second tier: time to first token

Qwen2.5-7B-Instruct, 4 GiB GPU KV cache + 10 GiB RAM for both caches; 40 conversations with 12k-token histories,
revisited one at a time in random order, each with a new turn (`bench/offload_reuse.py`; setup:
[System RAM as a second cache tier](README.md#system-ram-as-a-second-cache-tier)).

| GPU | vLLM | 16-bit + RAM: TTFT median | kushkash int4 + RAM | 16-bit ÷ int4 |
|---|---|---|---|---|
| L4 | — | 3.81 s | **0.137 s** | 27.8x |
| RTX PRO 6000 | 0.34 | 0.556 s | 0.041 s | 13.6x |
| A100 80 GB | 0.34 | 0.880 s | 0.076 s | 11.6x |

| L4 | 16-bit + RAM | kushkash int4 + RAM |
|---|---|---|
| Revisits served from GPU / RAM / recomputed | 1.5% / 6.3% / 92.2% | 25% / 74% / 1% |
| TTFT median when everything fits either way (12 conversations) | 0.166 s | 0.115 s |

- About 1% of revisits are recomputed on all three GPUs. Both larger GPUs recompute a revisit faster than the L4,
  which shrinks the gap; why the A100's gain is the smaller of the two is Unknown.

## 2. Quality

### Method

| | |
|---|---|
| Perplexity | WikiText-2, 128 windows of 2,048 tokens, fed in 256-token chunks so later chunks read the compressed cache; per-token comparison with the 16-bit cache on the same inputs (`bench/quality.py`) |
| Δppl | perplexity minus the 16-bit cache's, 95% confidence interval by bootstrap over windows |
| Top-1 same | positions where the most likely next token equals the 16-bit cache's |
| GSM8K | all 1,319 test questions, zero-shot, greedy, up to 1,024 answer tokens; Δ points with a 95% CI, answers lost / gained, exact McNemar p |
| "breaks down" | perplexity far above the 16-bit cache's (value in brackets) |

### Quality setups

| ID | Engine | Model (weights) | GPU | KV memory |
|---|---|---|---|---|
| Q1 | vLLM | Qwen2.5-7B-Instruct (bf16) | L4 | utilization 0.90, `--max-model-len 4096`, 256 requests |
| Q2 | vLLM | Qwen3-8B (bf16) | L4 | same |
| Q3 | vLLM | Qwen3-8B-AWQ | L4 | same |
| Q4 | vLLM | Qwen2.5-7B-Instruct-AWQ | L4 | same |
| Q5 | vLLM 0.31 | Qwen3-8B-AWQ | RTX PRO 6000 | as T6 |
| Q6 | vLLM 0.34 | Qwen3-8B-AWQ | B200 | as T12 |
| Q7 | SGLang 0.5.22 | Qwen3-8B-AWQ | RTX PRO 6000 Blackwell Max-Q (300 W) | `mem_fraction_static` 0.85, page 32, radix cache off, 256-token prefill chunks (`bench/sglang_quality.py`) |
| Q8 | vLLM 0.34 | Qwen2.5-72B-Instruct-AWQ | RTX PRO 6000 | as T13 (121 of 128 windows; see T13 note) |
| Q9 | vLLM 0.31 | Qwen3.6-35B-A3B (bf16, hybrid) | RTX PRO 6000 | as T14 |
| Q10 | vLLM 0.31 | Qwen3.6-27B (bf16, hybrid) | RTX PRO 6000 | as T15 |
| Q11 | vLLM 0.31 | Qwen2.5-7B-Instruct (fp16) | 2x T4, `--tensor-parallel-size 2` | one engine across both GPUs |

### Quality results

| Setup | Cache | KV tokens (x 16-bit) | ppl / Δppl [95% CI] | Top-1 same | GSM8K % / Δ points [95% CI] | Lost / gained | McNemar p |
|---|---|---|---|---|---|---|---|
| Q1 | 16-bit (bf16) | 92,144 (1x) | ppl 7.478 | | 91.8% | | |
| Q1 | `fp8` | 1.49x | breaks down (180) | | | | |
| Q1 | `fp8_e5m2` | 1.49x | breaks down (720) | | | | |
| Q1 | `fp8_per_token_head` | 1.57x | breaks down (363) | | | | |
| Q1 | `int8_per_token_head` | 1.57x | +0.091 [+0.080, +0.103] | | +0.30 [−0.68, +1.29] | | |
| Q1 | kushkash int8 | — | +0.0001 [−0.0013, +0.0015] | | +0.38 [−0.30, +1.06] | | |
| Q1 | `turboquant_k8v4` | 1.72x | +0.023 [+0.019, +0.028] | | −0.53 [−1.67, +0.61] | | |
| Q1 | `turboquant_4bit_nc` | 2.72x | +0.012 [+0.008, +0.017] | | −0.53 [−1.74, +0.68] | | |
| Q1 | `int4_per_token_head` | 3.05x | breaks down (11,046) | | | | |
| Q1 | **kushkash int4** | **3.19x** | **+0.007 [+0.004, +0.011]** | | +0.15 [−0.83, +1.06] | | |
| Q2 | 16-bit (bf16) | 28,544 (1x) | ppl 9.715 | | 93.1% | | |
| Q2 | `fp8` | 1.29x | −0.015 | | −0.15 [−1.21, +0.91] | | |
| Q2 | `fp8_e5m2` | 1.29x | +0.206 | | +0.53 [−0.61, +1.67] | | |
| Q2 | `fp8_per_token_head` | 1.41x | +0.011 | | −0.45 [−1.14, +0.23] | | |
| Q2 | `int8_per_token_head` | 1.41x | −0.022 | | +0.23 [−0.53, +1.06] | | |
| Q2 | kushkash int8 | — | +0.001 | | 0.00 [−0.61, +0.61] | | |
| Q2 | `turboquant_k8v4` | 2.21x | −0.021 | | −0.68 [−1.74, +0.38] | | |
| Q2 | `turboquant_4bit_nc` | 2.91x | +0.022 | | −0.91 [−2.20, +0.38] | | |
| Q2 | `int4_per_token_head` | **3.74x** | +0.098 [+0.072, +0.123] | | +0.53 [−0.45, +1.52] | | |
| Q2 | **kushkash int4** | 2.86x | **+0.004 [−0.002, +0.009]** | | +0.38 [−0.53, +1.36] | | |
| Q3 | 16-bit | 90,192 (1x) | ppl 10.180 | | 92.72% | | |
| Q3 | `int4_per_token_head` | 3.67x | +0.075 [+0.048, +0.102] | | −0.45 [−1.59, +0.68] | 31 / 25 | |
| Q3 | **kushkash int4** | 3.28x | **+0.0013 [−0.005, +0.007]** | | −0.08 [−0.91, +0.76] | 17 / 16 | |
| Q4 | 16-bit | 242,128 (1x) | ppl 7.873 | | 91.05% | | |
| Q4 | `int4_per_token_head` | 3.76x | breaks down (11,757) | | not run | | |
| Q4 | **kushkash int4** | **3.36x** | **+0.010 [+0.007, +0.014]** | | +0.76 [−0.23, +1.74] | 16 / 26 | |
| Q5 | 16-bit | 1x (T6) | ppl 10.180 | | | | |
| Q5 | `turboquant_4bit_nc` | 2.90x (T6) | +0.113 [+0.103, +0.124] | | | | |
| Q5 | `int4_per_token_head` | 3.74x (T6) | +0.070 [+0.039, +0.101] | | | | |
| Q5 | **kushkash int4** | 3.39x (T6) | **+0.0006 [−0.005, +0.006]** | | | | |
| Q6 | 16-bit | 1x (T12) | ppl 10.1797 | 100% | 93.03% [91.5, 94.3] | | |
| Q6 | **kushkash int4** | 3.41x (T12) | **+0.0003 [−0.0053, +0.0061]** | **98.3%** | −0.38 [−1.21, +0.53] | 20 / 15 | 0.50 |
| Q6 | `fp8` | 2.00x (T12) | −0.0723 [−0.0857, −0.0579] | 95.8% | −0.15 [−1.29, +0.99] | 29 / 27 | 0.89 |
| Q6 | `nvfp4` | 3.50x (T12) | +0.0528 [+0.0212, +0.0857] | 90.6% | −0.38 [−1.59, +0.83] | 38 / 33 | 0.64 |
| Q7 | 16-bit | 541,440 (1x) | ppl 10.1788 | 100% | 93.03% [91.5, 94.3] | | |
| Q7 | **kushkash int4** | 3.43x | **+0.0010 [−0.0048, +0.0068]** | **98.31%** | −0.30 [−1.14, +0.53] | 17 / 13 | 0.585 |
| Q7 | `fp8` (`fp8_e4m3`) | 2.00x | −0.0644 [−0.0709, −0.0580] | 97.76% | −0.08 [−0.99, +0.83] | 20 / 19 | 1 |
| Q7 | `nvfp4` | 3.39x | +0.0174 [+0.0010, +0.0341] | 94.82% | −0.61 [−1.67, +0.45] | 30 / 22 | 0.332 |
| Q8 | **kushkash int4** | 3.35x | +0.0068 [+0.0051, +0.0085] | | | | |
| Q9 | **kushkash int4** | — | +0.0053 [+0.0014, +0.0092] | | | | |
| Q10 | **kushkash int4** | — | −0.0078 [−0.0158, −0.0003] | | | | |
| Q11 | 16-bit | 197,216 (1x) | ppl 7.4764 | | | | |
| Q11 | **kushkash int4** | 666,336 (3.38x) | +0.0073 [+0.0046, +0.0100] (one L4: +0.0074) | 98.17% | | | |

| Reading | From |
|---|---|
| Qwen2.5 (key bias): vLLM's 8-bit float caches and `int4_per_token_head` break down; of the formats that hold up, kushkash int4 holds the most tokens with the smallest 4-bit perplexity change | Q1, Q4 |
| Qwen3 (no key bias): every format holds up; `int4_per_token_head` holds 31% more tokens than kushkash int4, which has the smaller perplexity change and serves faster (T6) | Q2, Q3, Q5 |
| No cache type changes GSM8K measurably: every interval includes 0 | Q1–Q4, Q6, Q7 |
| `nvfp4` raises perplexity; it changes the top-1 token 3.1x (Q7) and 5.5x (Q6) as often as kushkash int4 | Q6, Q7 |
| `fp8` lowers perplexity on Qwen3-8B-AWQ (a real shift in outputs, not an improvement) | Q6, Q7 |
| kushkash int8 capacities with the current prompt workspace are not measured | Q1, Q2 |

### Run-to-run variation (GSM8K, Qwen3-8B)

Two runs with identical perplexities but different cache sizes (requests batched differently); the intervals above
do not include this:

| Cache | 16-bit | kushkash int4 | `turboquant_4bit_nc` | `turboquant_k8v4` |
|---|---|---|---|---|
| Answers changed between the two runs (of 1,319) | 11 | 37 | 66 | 101 (4.6 points) |

### Long context (32k to 128k)

Does the error pile up when a token has many compressed tokens behind it? Δ perplexity of kushkash int4 against the
16-bit cache, by position in the window.

32k: Qwen2.5-7B-Instruct, L4, WikiText-2, 9 windows of 32,000 tokens:

| Tokens into the window | 0–8k | 8k–16k | 16k–24k | 24k–32k | whole window |
|---|---|---|---|---|---|
| Δ perplexity [95% CI] | +0.0065 [+0.0024, +0.0102] | −0.0000 [−0.0030, +0.0028] | +0.0048 [+0.0013, +0.0080] | +0.0052 [+0.0020, +0.0081] | +0.0039 [+0.0019, +0.0059] |
| Relative | +0.09% | 0.00% | +0.08% | +0.08% | +0.06% |

128k: windows of 130,000 tokens (A100 for 128k, L4 for 2k):

| Relative Δ perplexity | Qwen2.5-7B-Instruct-1M | Llama-3.1-8B-Instruct |
|---|---|---|
| PG-19 books, 2k (100 windows) | +0.07% | +0.17% |
| PG-19 books, 128k (18 windows) | +0.10% | +0.14% |
| WikiText-2 train, 128k (19 / 18 windows) | +0.09% | +0.16% |
| PG-19, 32k quarters of a 128k window | +0.08% to +0.12% | +0.11% to +0.16% |
| Capacity at 128k (RTX PRO 6000) | 3.3–3.4x the tokens; 30.9 requests vs 9.1 (16-bit) | — |

- No measurable growth with context: Llama's larger change is the model's own level (same at 2k); Qwen-1M is a
  little higher at 128k than at 2k, with overlapping intervals.
- Qwen2.5-*-1M runs with plain RoPE ([Compatibility](README.md#compatibility)).

### Retrieval

`bench/niah.py`: prompts with many needles, about half of the distractors sharing the target's word.

| Length | Model | GPU | Prompts | 16-bit correct | kushkash int4 correct |
|---|---|---|---|---|---|
| 8k and 32k, 128 needles | Qwen2.5-7B-Instruct | L4 | 44 | 44 | 44 (answer log-probability +0.006 [−0.0004, +0.017]) |
| 64k and 128k, 32 needles | Qwen2.5-7B-Instruct-1M | RTX PRO 6000 | 44 | 44 | 43 (one 128k prompt flipped; McNemar p = 1) |
| 64k and 128k, 32 needles | Llama-3.1-8B-Instruct | RTX PRO 6000 | 44 | 43 | 43 (same answers) |

The one flip is the prompt the 16-bit cache was least sure of, and the only retrieval miss kushkash int4 has shown.

### Under serving load

`bench/ppl_load.py` scores the same windows twice: on an idle server, then next to a full cache of other requests.

| | 2k, Qwen2.5-7B-Instruct, L4: 16-bit | kushkash int4 | 128k, Qwen2.5-7B-Instruct-1M, A100: 16-bit | kushkash int4 |
|---|---|---|---|---|
| Windows | 16 x 2,048 | 16 x 2,048 | 8 PG-19 books x 130,000 | 8 x 130,000 |
| Other requests running | 15 | 78 | 79 | 255 |
| Perplexity, idle | 6.9582 | 6.9643 | 9.2156 | 9.2245 |
| Perplexity, busy | 6.9582 | 6.9642 | 9.2156 | 9.2257 |
| Change [95% CI] | −0.00001 | −0.0002 [−0.0055, +0.0057] | +0.00003 | +0.0012 [−0.0003, +0.0025] |
| Tokens whose score changed | 0.2% | 94.9% | — | — |

| Other GPUs, 2k | kushkash int4: change idle → busy [95% CI] |
|---|---|
| A100 | +0.0007 [−0.0047, +0.0059] |
| RTX PRO 6000 (vLLM 0.34; 118 background requests, 16-bit: 27) | **+0.0071 [+0.0036, +0.0105]** |
| Same, idle server, 128-token prefill chunks instead of 256 | Δppl +0.0048 → +0.0091 (+0.0043) |

- At 128k, load adds about +0.01% to kushkash int4's +0.10%, evenly along the book; that missed the bar set before
  the run (≤ 0.001), and two identical busy runs differed by 0.0017, so the bar was below the noise.
- On the RTX PRO 6000 the larger cache held more background requests, so each scored window got smaller prefill
  chunks and read more of its history from the 4-bit cache. Larger steps (`--max-num-batched-tokens`) give larger
  chunks.

Single tokens move with load, with either cache (each cause measured on its own, perplexity unchanged every time):

| What changes | 16-bit | kushkash int4 |
|---|---|---|
| Where prompts are cut into chunks: tokens moved | 0.4%, mean 0.0001 nats | 90.3%, mean 0.032 nats |
| Tokens per step (224 instead of 256): tokens moved | 99.4%, mean 0.023 nats | 99.7%, mean 0.039 nats |
| Tokens per step: positions where the top choice changed | 1.2% | 2.0% |

- **Chunk cuts** matter only to kushkash: keys in the chunk being processed are read exact, earlier keys from the
  4-bit cache, so moving a cut moves keys between the two.
- **Tokens per step** change matrix-multiplication shapes and rounding for every cache.
- So the same prompt can get a slightly different greedy answer from an idle and a busy server even with a 16-bit
  cache; kushkash int4 changes the top choice at about 1.7x as many positions. A single token's score moves by up to
  about 2 nats.

Reproduce any table: [section 3](#3-reproduce).

## 3. Reproduce

Setup, once, on a machine with an NVIDIA GPU:

```bash
git clone https://github.com/altunyurt/kushkash && cd kushkash
pip install ".[vllm,test]" datasets
pytest tests/test_cpu.py tests/test_gpu.py tests/test_vllm_gpu.py -q    # correctness first
```

Run one benchmark at a time with nothing else on the GPU (vLLM sizes its cache from the free memory). Each prints a
table to compare with these.

| # | Result | GPU, time |
|---|---|---|
| 1 | T6 (throughput against the other 4-bit formats) | RTX PRO 6000, about 1 h |
| 2 | Q3, Q4, Q5 (quality on AWQ weights) | L4, about 25 min without GSM8K |
| 3 | Q1's breakdowns, quick version (vLLM's 8-bit and per-token 4-bit caches on Qwen2.5) | L4, about 15 min |
| 4 | Q1, Q2 (the full quality table) | L4, about 3.5 h |
| 5 | Capacity with kushkash's buffers charged | any, about 1 min each |
| 6 | RAM as a second tier | L4, about 35 min, 12 GiB free RAM |
| 7 | T1, T17 | L4, about 80 and 45 min |
| 8 | Long context 32k, retrieval at 8k / 32k | L4, about 25 min each |
| 9 | 64k and 128k perplexity and retrieval | A100 40 GB (128k), L4 (2k); not timed |
| 10 | Under serving load | L4 (2k), A100 40 GB (128k) |
| 11 | T12 and Q6 (B200 against vLLM's `fp8` / `nvfp4`) | B200 |
| 12 | Q7 (SGLang `fp8` / `nvfp4` quality) | Blackwell GPU with SGLang 0.5.22 |
| 13 | Kernel changes by version (0.6.5, head size 256) | any GPU with compute capability 8.0+, about 20 min |

```bash
# 1
python bench/rivals.py --model Qwen/Qwen3-8B-AWQ --kv auto,turboquant_4bit_nc,int4_per_token_head,kush4 \
    --repeats 1 --tp-seconds 1
# 2  (leave out --gsm8k-n 0 to add GSM8K; repeat with Qwen/Qwen2.5-7B-Instruct-AWQ)
python bench/quality.py --models Qwen/Qwen3-8B-AWQ --kv auto,turboquant_4bit_nc,int4_per_token_head,kush4 \
    --gsm8k-n 0 --out-dir q_awq
# 3
python bench/quality.py --models Qwen/Qwen2.5-7B-Instruct --kv auto,fp8,int4_per_token_head,kush4 \
    --gsm8k-n 0 --ppl-windows 32 --out-dir q_quick
# 4  (--report prints the tables from saved runs; --base compares against another format)
python bench/quality.py --models Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen3-8B --out-dir quality
python bench/quality.py --report quality --base int4_per_token_head
# 5  (compare the "GPU KV cache size" lines vLLM logs)
python bench/mem_probe.py auto --max-len 4096
python bench/mem_probe.py kush4 --max-len 4096
# 6
python bench/offload_reuse.py
# 7  (SGLang needs SGLang 0.5.22)
python bench/headline.py --sweep
python bench/sglang_spike.py --model Qwen/Qwen2.5-7B-Instruct --mem 0.85 --max-reqs 384 --tp-out 1024
# 8  (per-quarter rows come from q_long/*/*.npz)
python bench/quality.py --models Qwen/Qwen2.5-7B-Instruct --kv auto,kush4 --win 32000 --max-len 32768 \
    --ppl-windows 9 --gsm8k-n 0 --batched-tokens 2048 --mem 0.85 --out-dir q_long
python bench/niah.py --kv auto,kush4 --lengths 8192,32000 --per-cell 2 --needles 128 --out-dir niah128
# 9
M=Qwen/Qwen2.5-7B-Instruct-1M,unsloth/Llama-3.1-8B-Instruct
python bench/quality.py --models $M --kv auto,kush4 --split pg19 --win 130000 --max-len 131072 \
    --ppl-windows 100 --batched-tokens 8192 --mem 0.85 --gsm8k-n 0 --out-dir q_pg19_128k
python bench/quality.py --models $M --kv auto,kush4 --split pg19 --ppl-windows 100 --gsm8k-n 0 --out-dir q_pg19_2k
python bench/quality.py --models $M --kv auto,kush4 --split train --win 130000 --max-len 131072 \
    --ppl-windows 19 --batched-tokens 8192 --mem 0.85 --gsm8k-n 0 --out-dir q_wiki_128k
python bench/niah.py --models $M --kv auto,kush4 --lengths 64000,128000 --per-cell 2 --out-dir niah_long
# 10
python bench/ppl_load.py --kv auto,kush4                                   # 2k idle vs busy
python bench/ppl_load.py --kv auto,kush4 --bg 1 --out-dir pplload_bg1      # chunk cuts moved, steps still full
for n in 256 224; do python bench/quality.py --models Qwen/Qwen2.5-7B-Instruct --kv auto,kush4 --gsm8k-n 0 \
    --ppl-windows 32 --batched-tokens $n --out-dir q_c$n; done
python bench/quality.py --compare q_c256 q_c224                            # tokens per step
python bench/ppl_load.py --model Qwen/Qwen2.5-7B-Instruct-1M --kv auto,kush4 --split pg19 --serial \
    --win 130000 --max-len 131072 --batched-tokens 8192 --windows 8 --mem 0.85 --out-dir pplload_128k
# 11
python bench/rivals.py --model Qwen/Qwen3-8B-AWQ --kv auto,kush4,fp8,nvfp4 --repeats 1 --tp-seconds 1
python bench/quality.py --models Qwen/Qwen3-8B-AWQ --kv auto,kush4,fp8,nvfp4 --out-dir q_b200
# 12
python bench/sglang_quality.py --model Qwen/Qwen3-8B-AWQ --kv auto,fp8,nvfp4,kush4 --out-dir q_sglang
# 13
python bench/decode_variants.py --out decode_variants.md
```

Results that differ from these, or come from other GPUs and models, are welcome as issues.
