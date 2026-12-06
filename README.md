# kushkash

kushkash is a compressed KV cache for LLM inference. It stores attention keys and values in 4-bit or 8-bit form
instead of 16-bit, and its decode attention kernel, written in [Mojo](https://www.modular.com/mojo), reads the
compressed cache directly. The kernels run on NVIDIA GPUs and on CPUs.

**In short** (kushkash int4 against vLLM's 16-bit cache; every number links to its table):

| | Measured | Table |
|---|---|---|
| Tokens held | 2.9–3.5x on 7–8B models (higher at long context); 1.77x on a hybrid model with 6k-token requests (T16) | [T results](#throughput-results), [Q results](#quality-results) |
| Perplexity | +0.0003 to +0.010 on 7–8B models; no measurable growth up to 128k tokens, idle or under full load | [Q results](#quality-results), [long context](#long-context-32k-to-128k), [under load](#under-serving-load) |
| GSM8K accuracy | no measurable change in any run | [Q results](#quality-results) |
| Serving throughput | 1.14x (B200) to 2.61x (L4); set by the GPU's balance of compute and memory bandwidth | [T results](#throughput-results), [why](#why-the-gain-differs-by-gpu) |
| Not covered | MLA and sliding-window models (refused), hybrid models outside vLLM, Mamba-2 hybrids, H200, tensor-parallel throughput, non-hybrid models above 8B except Qwen2.5-72B-AWQ (T13, Q8), vLLM's `nvfp4` cache on GPUs other than the B200 | [limits](#14-limits-and-open-questions) |

Outputs are not batch-invariant, with a 16-bit cache too: the same prompt can give slightly different text on a busy
server ([under load](#under-serving-load)).

## 1. The core idea

```
bytes per token per KV head (K + V, head size 128)
16-bit cache    |################################################| 512 B
kushkash int8   |##########################|                       276 B   1.86x smaller
kushkash int4   |##############|                                   148 B   3.46x smaller
                 -> more requests in flight, longer contexts, fewer bytes read per decode step
```

| Question | Answer |
|---|---|
| What it buys | more requests in flight on the same GPU, longer contexts before memory runs out, less memory traffic per decode step |
| Where it helps | when the KV cache is the bottleneck: many concurrent requests, long prompts, long outputs |
| Where it helps less | few short requests (weights dominate), or GPUs where weight matrix products set the step time ([why](#why-the-gain-differs-by-gpu)) |
| Accuracy | close to a 16-bit cache, including on models whose keys have large per-channel offsets (Qwen2.x), where vLLM's 8-bit float caches and its per-token 4-bit cache break down ([Q results](#quality-results)) |

The format ratios above are the format alone; kushkash's own buffers lower the end-to-end figure a little
([Memory kushkash reserves](#memory-kushkash-reserves)).

## 2. Four ways to use it

| Integration | How to enable | Notes |
|---|---|---|
| **vLLM** | install `kushkash[vllm]`, run with `--attention-backend CUSTOM` | plugin: no fork, no patches ([details](#7-using-it-with-vllm)) |
| **SGLang** | install `kushkash[sglang]`, run with `--attention-backend kushkash` | plugin ([details](#8-using-it-with-sglang)) |
| **Hugging Face transformers** | `kushkash.enable(model)`, and `kushkash.KushHFCache` instead of `DynamicCache` | transformers 5.0 or newer ([details](#9-using-it-with-hugging-face-transformers)) |
| **Python API** | `KushCache` directly | plain tensors, no framework ([details](#10-using-the-python-api-directly)) |

## 3. Measured: serving throughput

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
| T14, T15 | requests that fit by request length: [hybrid models](#hybrid-models-qwen35--36) |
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
[System RAM as a second cache tier](#system-ram-as-a-second-cache-tier)).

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

## 4. Quality compared with vLLM's cache formats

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
- Qwen2.5-*-1M runs with plain RoPE ([Compatibility](#compatibility)).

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

Reproduce any table: [section 12](#reproduce-the-numbers-in-this-readme).

## 5. How it works

**Pages.** The cache is split into pages of 32 tokens per layer and KV head. Each page is one contiguous record:

```
[ K codes | V codes | K scales | K offsets | V scales | V offsets ]
```

| Head size 128 | Bytes per token per KV head | vs 16-bit |
|---|---|---|
| 16-bit cache | 512 | 1x |
| kushkash int8 | 276 | 1.86x smaller |
| kushkash int4 | 148 (a page: 4,736) | 3.46x smaller |

vLLM, SGLang and Hugging Face use the same record layout and kernels.

**Quantization.** Every value is stored as `x ≈ scale · code + offset`, with scale and offset in fp16.

- **Keys** get one scale and offset *per channel* per page. A few key channels are often always large or shifted
  (as in Qwen2.x); per-channel ranges absorb that instead of letting them blow up the error of all the others.
- **Values** get one scale and offset *per token*.
- This is the split proposed by KIVI [[1]](#references), used here at 4 and 8 bits with a group of 32 tokens.

**The page being filled.** Key ranges need a full page, so the keys of each request's newest, unfinished page are
kept exactly (in the model's dtype) in a small per-request buffer and quantized when the page fills. Values are
written straight into their final place. The buffer costs `requests × layers × kv_heads × 32 × head_size × 2` bytes
(about 225 MiB for Qwen2.5-7B at 256 requests).

**Rotation (4 bits).** Keys and values are multiplied by a Hadamard matrix along the head dimension before they are
stored, as in QuaRot [[2]](#references); queries get the same rotation and the output is rotated back, so attention
is unchanged (`q·k = (qH)·(kH)`). It spreads a vector's few large channels over all channels, so 4-bit codes lose
less.

| Rotation effect | Measured |
|---|---|
| KL divergence from a 16-bit cache (emulation: Qwen2.5-1.5B, Llama-3.2-1B, Qwen2.5-7B; 2k and 8k) | 11–46% lower |
| vLLM perplexity, Qwen2.5-7B-Instruct, L4 (16-bit cache: 6.001) | 6.0105 with, 6.0127 without |
| Output tokens/s | 1.5% lower |

On by default at 4 bits only (`KUSHKASH_ROTATE=auto`). Every process that shares a cache must use the same setting.

**Attention kernels.**

- *Decode:* a fused Mojo kernel reads the compressed pages and the exact buffer and computes attention without
  writing unpacked keys or values to memory. Scales are folded into the query and the softmax weights. On compute
  capability 8.0+ it uses tensor cores; long sequences are split across thread blocks and combined.
- *Writes:* small kernels append decode tokens and write prompt chunks, quantizing pages as they fill.
- *Prompt chunks that follow earlier context* (chunked long prompts, multi-turn chats, prefix-cache hits): one Mojo
  kernel per group of requests unpacks the earlier context into a bounded workspace, then FlashAttention (vLLM) or
  FlashInfer (SGLang) runs over many requests per call. On an L4 that is 10–31% less attention time per layer than the
  PyTorch fallback (`KUSHKASH_UNPACK=torch`). Hugging Face and `KUSHKASH_PREFILL=loop` unpack a fixed-size block at
  a time.
- *Prompts with no earlier context* use FlashAttention (vLLM), FlashInfer (SGLang) or PyTorch attention (Hugging
  Face).

CPU and GPU kernels share the format and arithmetic: the same inputs give byte-identical pages (rotation off).
Attention outputs differ slightly across devices: the tensor-core kernel multiplies q by the key scales in fp16
(score error rms 0.0018 vs 0.0013, against 0.49 from the 4-bit codes; emulated, head size 128).

## 6. Requirements and installation

- Python 3.10 or newer, PyTorch 2.5 or newer.
- Mojo and MAX from pip (`mojo` < 1.3, `max-core` < 26.8), installed as dependencies.
- GPU: NVIDIA compute capability 7.5 or newer (tensor cores on 8.0+) and the NVIDIA driver. No CUDA toolkit or
  `nvcc`.
- vLLM 0.31 to 0.34 (each tested), SGLang 0.5.22, or transformers 5.0 or newer.

kushkash is not on PyPI; install it from GitHub:

```bash
pip install "kushkash @ git+https://github.com/altunyurt/kushkash"              # core package
pip install "kushkash[vllm] @ git+https://github.com/altunyurt/kushkash"        # vLLM backend
pip install "kushkash[sglang] @ git+https://github.com/altunyurt/kushkash"      # SGLang backend
pip install "kushkash[hf] @ git+https://github.com/altunyurt/kushkash"          # Hugging Face integration
pip install "kushkash[hf,test] @ git+https://github.com/altunyurt/kushkash"     # plus what the tests need
```

From a source checkout, use `pip install ".[vllm]"` (not `-e`): an editable install is ignored when Python runs
from a directory that contains a folder named `kushkash`.

Kernels compile on first use (about ten seconds per configuration) and are cached in `~/.cache/kushkash`
(`KUSHKASH_CACHE` sets another folder; `KUSHKASH_MOJO` points at the Mojo compiler if it is not on `PATH`). To
compile ahead of time:

```python
import kushkash
kushkash.build("cuda", head_dim=128, bits=4, group=7, dtype="bfloat16")   # group = query heads per KV head
kushkash.build("cpu")
```

**CPU-only machines:** install PyTorch's CPU wheel first; kushkash adds no GPU packages.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "kushkash @ git+https://github.com/altunyurt/kushkash"
```

## 7. Using it with vLLM

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --attention-backend CUSTOM                    # 4-bit cache (default)
KUSHKASH_BITS=8 vllm serve Qwen/Qwen2.5-7B-Instruct --attention-backend CUSTOM    # 8-bit cache
```

```python
from vllm import LLM
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", attention_backend="CUSTOM")
```

### Recommended settings

- **Leave `--kv-cache-dtype` unset.** kushkash chooses the format (`KUSHKASH_BITS`); other values are refused.
- **Cap requests at what fits:** `--max-num-seqs` ≈ KV cache tokens (printed by vLLM at startup, compression
  included) ÷ (prompt + output tokens). Without a cap, vLLM admits more than fit, then pauses and redoes work.
- **Size memory with `--gpu-memory-utilization`**, not `--kv-cache-memory-bytes`: kushkash's buffers are set up
  before vLLM measures memory, so vLLM plans around them. With `--kv-cache-memory-bytes`, leave about 1 GiB free.
- **Comparing cache formats? Pin the budget** (`--kv-cache-memory-bytes`, same value for each). On vLLM 0.34 the
  capacity vLLM plans under `--gpu-memory-utilization` sometimes comes out about 0.5 GiB lower from one start to the
  next, for every format (seen on an L4; cause unknown): runs started in different states compare unfairly.

### Memory kushkash reserves

Both buffers come out of the memory vLLM would otherwise give to the KV cache.

| Buffer | What it is for | Size | Set by |
|---|---|---|---|
| Exact key buffer | keys of each request's unfinished 32-token page | about 225 MiB for Qwen2.5-7B, 576 MiB for Qwen3-8B, at 256 requests | `--max-num-seqs` |
| Prompt workspace | unpacking earlier context when a prompt continues it | 64 MiB at `--max-model-len 4096`, up to 512 MiB at 128k | `KUSHKASH_PACK_MB` |

- Net effect on an L4 (`--gpu-memory-utilization 0.90`, `--max-model-len 4096`, 256 requests): the int4 cache holds
  3.19x the tokens of vLLM's default on Qwen2.5-7B and 2.86x on Qwen3-8B, where the format alone gives 3.46x. A
  lower `--max-num-seqs` shrinks the exact key buffer in proportion.
- On larger GPUs the buffers are a smaller share: Qwen2.5-7B holds 3.44x on an A100 80 GB and on an RTX PRO 6000
  (vLLM 0.34, same settings).
- The workspace size does not change outputs. A step with more earlier context than fits runs in more groups (a
  two-group step: 2.5–3% more attention time per layer on an L4).

### Settings

| Environment variable | Default | Effect |
|---|---|---|
| `KUSHKASH_BITS` | `4` | `4` or `8` bits per stored value |
| `KUSHKASH_ROTATE` | `auto` | Hadamard rotation ([How it works](#5-how-it-works)): `auto` = on for 4 bits only; `0` off; `1` on |
| `KUSHKASH_PACK_MB` | `auto` | prompt workspace in MiB: `auto` = two full-length requests, 64 to 512 MiB; `0` = none, slower prompt processing |
| `KUSHKASH_PREFILL` | `packed` | `loop` = process prompts one request at a time (slower, no workspace) |
| `KUSHKASH_UNPACK` | `mojo` | `torch` = PyTorch unpacking of earlier context (slower, extra 32 MiB; for comparisons) |
| `KUSHKASH_PROFILE_STEP` | `1` | `0` skips the test step vLLM's startup memory check runs through kushkash (not recommended) |
| `KUSHKASH_MEM_STATS` | `0` | `N` = print PyTorch memory counters every N prompt steps (debugging) |

### Compatibility

| | |
|---|---|
| **Works with** | chunked prefill, prefix caching, preemption, CUDA graphs, `torch.compile`, CPU offloading (below), tensor parallelism ([2 GPUs tested](#tensor-parallelism)), [hybrid models](#hybrid-models-qwen35--36) (Gated DeltaNet + attention), FP8 weights (1.90x the 16-bit cache's throughput on an L4, Qwen2.5-7B; fixed-window measurement), AWQ weights ([Q3, Q4](#quality-results)) |
| **Needs** | vLLM 0.31 to 0.34 with its default model runner, an NVIDIA GPU, a decoder-only model whose attention layers use full attention (other layers may be linear attention: [hybrids](#hybrid-models-qwen35--36)), head size 64, 128 or 256, fp16 or bf16 |
| **Refuses to start** (with an error saying why) | speculative decoding, sliding-window attention, ALiBi, logit soft-capping, attention sinks, MLA, cross-layer KV sharing, micro-batching (`--enable-dbo`, `--ubatch-size`) |

**Qwen2.5-*-1M models** carry `dual_chunk_attention_config`, which vLLM 0.31 has no backend for (later versions
not checked). Drop it by saving the model's `config.json` without that key and passing `--hf-config-path` (weights
still load from the model); the model then uses plain RoPE, which Qwen documents as accurate to 262,144 tokens.
`bench/quality.py` and `bench/niah.py` do this for you. (`--hf-overrides '{"dual_chunk_attention_config": null}'`
fails with a `TypeError`.)

```bash
python -c "import json, os; from huggingface_hub import hf_hub_download as get
c = json.load(open(get('Qwen/Qwen2.5-7B-Instruct-1M', 'config.json'))); c.pop('dual_chunk_attention_config')
os.makedirs('q1m-config', exist_ok=True); json.dump(c, open('q1m-config/config.json', 'w'), indent=2)"
vllm serve Qwen/Qwen2.5-7B-Instruct-1M --hf-config-path q1m-config --max-model-len 131072 ...
```

### Tensor parallelism

Each GPU keeps the kushkash pages of its own KV heads; nothing to set beyond vLLM's `--tensor-parallel-size`.
Measured on 2x T4: [Q11](#quality-results).

`tests/test_vllm_gpu.py` also checks passkey retrieval, determinism and capacity at 2 GPUs. **Not tested:** the
tensor-core kernel under tensor parallelism (T4 uses the CUDA-core kernel), 4 or more GPUs (KV heads replicated when
there are fewer than GPUs), throughput, the RAM tier together with tensor parallelism.

```bash
python bench/quality.py --models Qwen/Qwen2.5-7B-Instruct --kv auto,kush4 --gsm8k-n 0 --tensor-parallel 2 \
    --out-dir quality-tp2     # a directory with 1-GPU results is refused
```

### Hybrid models (Qwen3.5 / 3.6)

Models that mix linear-attention layers (Gated DeltaNet) with attention layers run on vLLM with nothing to set.
kushkash compresses the attention layers' cache; the linear layers keep a fixed-size state per request, which it does
not touch. Quality: [Q9, Q10](#quality-results); throughput: [T14–T16](#throughput-results). Checks on an RTX PRO
6000 (96 GB), bf16 weights, vLLM 0.31:

| | Qwen3.6-35B-A3B (MoE) | Qwen3.6-27B (dense) |
|---|---|---|
| Layers: attention / total | 10 / 40 | 16 / 64 |
| Passkey at 8k / 16k tokens (both caches) | 10/10, 10/10 | 10/10, 10/10 |
| Prefix caching (`bench/prefix_check.py`, 11.7k-token shared prompt) | 10/10 keys on and off; 88,320 tokens from cache (16-bit: 104,544) | 10/10; 88,064 (16-bit: 98,784) |
| Requests that fit vs the 16-bit cache: 4k-token requests | 1.38x | not measured |
| 18k-token requests | 2.30x | 2.66x |
| 32k-token requests | 2.90x | 2.95x |

The gain grows with request length because vLLM sizes every cache block to one linear-layer state, and each
request holds a few such state blocks whatever its length:

```
memory per request = 3 state blocks (fixed, not compressed) + attention blocks for its tokens
Qwen3.6-35B-A3B block: 1,056 tokens (16-bit) or 3,680 tokens (kushkash int4)
  4k request:  16-bit 3 + 4 = 7 blocks   kushkash 3 + 2 = 5   -> 1.4x the requests
  32k request: 16-bit 3 + 32 = 35        kushkash 3 + 9 = 12  -> 2.9x
```

Throughput gains less than capacity here (T14, T15): with 16k prompts most of each step is prefill work, so more
requests per step mean more compute (power and clock limits were reached). **Not tested:** Mamba-2 hybrids
(Nemotron-H), prefix-cache eviction with many users, short-prompt throughput, SGLang and Hugging Face transformers
(both still refuse hybrid models).

```bash
python bench/quality.py --models Qwen/Qwen3.6-35B-A3B --kv auto,kush4 --gsm8k-n 0 --max-len 32768
python bench/rivals.py --model Qwen/Qwen3.6-35B-A3B --kv auto,kush4 --repeats 1 --tp-seconds 1 \
    --max-seqs 768 --prompt-len 16384 --out-len 2048 --min-ratio 1.5
python bench/prefix_check.py --model Qwen/Qwen3.6-35B-A3B
```

`--max-seqs`: vLLM refuses more running requests than it has state blocks (779 for this model on 96 GB).

### System RAM as a second cache tier

vLLM's CPU offloading works with kushkash unchanged: pages are copied to and from RAM as they are, so RAM holds 3.46x
more context (int4). Returning sessions (multi-turn chats, agents, shared document prefixes) are copied back over
PCIe instead of recomputed.

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --attention-backend CUSTOM --kv-offloading-size 10    # GiB of RAM
```

Measured time to first token: [RAM as a second tier](#ram-as-a-second-tier-time-to-first-token). The gain is how
much fits, not copy speed. vLLM offloads prompt tokens only by default; pass
`kv_transfer_config={"kv_connector_extra_config": {"offload_prompt_only": False}}` to offload replies too.
Reproduce: [section 12](#reproduce-the-numbers-in-this-readme), item 6.

## 8. Using it with SGLang

```bash
python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --attention-backend kushkash
KUSHKASH_BITS=8 python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --attention-backend kushkash
```

```python
import sglang as sgl
engine = sgl.Engine(model_path="Qwen/Qwen2.5-7B-Instruct", attention_backend="kushkash")
```

- **The plugin sets what the format needs:** page size 32, and `max_running_requests` 256 unless set. Its exact key
  buffer comes out of SGLang's KV budget (about 225 MiB for Qwen2.5-7B at 256 requests).
- **Leave `kv_cache_dtype` at `auto`;** choose bits with `KUSHKASH_BITS`. `KUSHKASH_ROTATE` works as for vLLM.
- **Decode steps run as CUDA graphs; prompt processing runs eagerly.**
- **Leave GPU memory free for prompts that continue earlier context:** the SGLang backend unpacks it into a per-step
  buffer outside `mem_fraction_static`, up to `KUSHKASH_PACK_MB` (512 MiB by default).
- **Supported:** radix (prefix) cache, chunked prefill, decode CUDA graphs. **Refused:** speculative decoding, other
  quantized `kv_cache_dtype` values, ALiBi, attention sinks, logit soft-capping, hybrid / sliding-window / MLA models.
  **Not tested:** tensor parallelism, HiCache, prefill-decode disaggregation (refused with an error).

Measured numbers: [T17](#throughput-results), [Q7](#quality-results).

## 9. Using it with Hugging Face transformers

```python
import torch, kushkash
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")
kushkash.enable(model)                                  # checks the model and selects kushkash attention

inputs = tok("The capital of France is", return_tensors="pt").to("cuda")
cache = kushkash.KushHFCache(model.config, bits=4)      # use instead of DynamicCache
out = model.generate(**inputs, past_key_values=cache, max_new_tokens=64)
print(tok.decode(out[0]))
print(cache.memory())                                   # how much memory the cache uses
```

For faster generation, `kushkash.generate` runs the prompt in chunks and replays each decode step as one CUDA graph:

```python
tokens = kushkash.generate(model, inputs.input_ids, max_new_tokens=256, bits=4,
                           prefill_chunk=1024, eos_token_id=tok.eos_token_id)
```

`cuda_graph="auto"` (default) keeps the graph only if it is clearly faster, and falls back if capture runs out of
memory. Greedy decoding and temperature / top-k sampling are supported.

Limits:

- **All sequences in a batch must have the same length.** Padded batches are rejected at prompt processing; decode
  steps are not re-checked.
- **Sliding-window models are rejected** by `enable()` (a window at or past the model's maximum length is accepted).
- One `KushHFCache` per conversation, passed as `past_key_values` with `use_cache=True` to every forward pass. A
  later call must continue the tokens the cache holds (multi-turn: the earlier ids plus the new turn). A new prompt
  passed to `generate()` no longer than the cache raises; a longer, different prompt, or any prompt passed to a
  plain forward (it continues from the cache position), cannot be detected and gives wrong output (as with
  `DynamicCache`). `cache.reset()` empties the cache for another prompt.
- `KushHFCache(..., rotate=False)` turns the rotation off.
- Without a PyTorch fused attention that returns log-sum-exp values, kushkash warns and uses a plain version whose
  memory grows with the context.

## 10. Using the Python API directly

`KushCache` works with plain tensors, without transformers or vLLM:

```python
import torch
from kushkash import KushCache

kv = KushCache(num_layers=28, num_kv_heads=4, num_q_heads=28, head_dim=128,
               batch_size=8, bits=4, device="cuda", dtype=torch.bfloat16)

kv.write(layer, k, v)             # append tokens; k, v: [batch, kv_heads, new_tokens, head_dim]
out = kv.attend(layer, q)         # one decode step; q: [batch, q_heads, head_dim]
out = kv.attend_chunk(layer, q, k, v)   # several new tokens attending to the cache plus themselves
kv.dequantize(layer)              # the stored K and V as regular tensors (for testing)
kv.memory()                       # memory statistics
kv.reset()                        # drop all tokens, keep the allocated memory
kv.freeze(max_tokens); kv.advance(1)    # helpers for capturing decode steps in CUDA graphs
```

`memory().ratio` counts the exact buffer for the unfinished page, allocated in full up front. For int4 at head size
128:

| Sequence length (tokens) | < 25 | 64–96 | 1,000 | long |
|---|---|---|---|---|
| `memory().ratio` vs a 16-bit cache | below 1 | about 2x | about 3.2x | approaches 3.46x |

## 11. Supported configurations

| | GPU | CPU |
|---|---|---|
| Head size | 64, 128, 256 | 64, 128, 256 |
| Cache bits | 4, 8 | 4, 8 |
| Query heads per KV head | tensor-core kernel: head size 128 or 256, up to 8, compute capability 8.0+; otherwise a CUDA-core kernel, up to 54 (head size 64), 29 (128) or 15 (256) | any |
| Input / output dtype | fp16, bf16, fp32 (fp32 on the tensor-core kernel computes in fp16 with fp32 accumulation) | any; computed in fp32 |
| Hardware | NVIDIA compute capability 7.5+ | x86-64 (other CPUs Mojo supports: untested) |

## 12. Tests and benchmarks

### Check the claims on your own GPU

`bench/book/` is a set of Jupyter notebooks that rerun this README's measurements on your GPU, vLLM's default cache
against kushkash, and mark each claim PASS or FAIL against a bar set before the run: tests, capacity, quality,
throughput, long context, quality under load, the RAM tier, hybrid models, RAG, model compatibility, and the
largest model that fits your machine. A scorecard at the end lists every result with the commit, GPU and host it
came from.

- **From a checkout:** `pip install ".[vllm,test]" datasets jupyterlab`, open `bench/book/` in JupyterLab and run the
  chapters in order (or `bash bench/book/run_all.sh`).
- **On Colab:** [open the whole book in one notebook](https://colab.research.google.com/github/altunyurt/kushkash/blob/main/bench/book/kushkash_bench_all.ipynb);
  it clones the repository itself. Copy `kk_results/` to Drive between sessions.
- A full run takes hours; chapters run on their own, and finished results are kept. Start at `bench/book/intro.md`.

### Reproduce the numbers in this README

Setup, once, on a machine with an NVIDIA GPU:

```bash
git clone https://github.com/altunyurt/kushkash && cd kushkash
pip install ".[vllm,test]" datasets
pytest tests/test_cpu.py tests/test_gpu.py tests/test_vllm_gpu.py -q    # correctness first
```

Run one benchmark at a time with nothing else on the GPU (vLLM sizes its cache from the free memory). Each prints a
table to compare with the README's.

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

Results that differ from the README's, or come from other GPUs and models, are welcome as issues.

### Tests

| Command | Needs | Checks |
|---|---|---|
| `pytest tests/test_cpu.py` | nothing | format, kernels vs a reference, HF generation (tiny models) |
| `pytest tests/test_ragged.py` | nothing | vLLM-style mixed batches against ground truth |
| `pytest tests/test_sglang_backend_cpu.py` | nothing (SGLang stubbed) | SGLang backend bookkeeping |
| `pytest tests/test_quality_stats.py tests/test_rivals_cpu.py tests/test_niah_cpu.py tests/test_headline_cpu.py tests/test_smoke_models.py tests/test_prefix_check_cpu.py` | nothing | benchmark statistics, reports and gates |
| `pytest tests/test_rag_cpu.py tests/test_book_cpu.py` | nothing (`nbformat`) | RAG kit; benchmark-book notebooks match their generator, every benchmark flag exists, every chapter's analysis runs |
| `pytest tests/test_build_cpu.py tests/test_decode_probe_cpu.py` | nothing | decode kernel's shared-memory estimate and warp count; `bench/decode_probe.py` occupancy pinning and verdict bars |
| `pytest tests/test_vllm_backend_cpu.py tests/test_packed_microbench_cpu.py tests/test_steady_cpu.py tests/test_vllm_hybrid_cpu.py` | vLLM importable | vLLM backend on CPU, benchmark gates, whole-wave window, hybrid-model metadata |
| `pytest tests/test_gpu.py` | NVIDIA GPU | GPU vs CPU pages, decode vs reference, HF on GPU |
| `pytest tests/test_vllm_gpu.py -s` (or `python tests/test_vllm_gpu.py` for every execution mode) | GPU + vLLM | end-to-end serving: passkey, prefix caching, RAM tier, tensor parallelism (2 / 4 GPUs, skipped with fewer) |
| `pytest tests/test_vllm_memory_gpu.py` | GPU + vLLM | startup memory planning covers every step |
| `pytest tests/test_sglang_gpu.py -s` | GPU + SGLang | radix-cache prefixes that end mid-page |

### Other benchmarks

| Command | Measures |
|---|---|
| `python bench/vllm_compare.py --kv auto,kush4,kush8` | capacity, perplexity, passkey, throughput per cache type (`--kv` takes vLLM's `kv_cache_dtype` values plus `kush4` / `kush8`; `kush4@64` sets `max_num_seqs`) |
| `python bench/offload_check.py` | RAM tier: offloaded pages are correct |
| `python bench/prefix_check.py --model M` | prefix caching with one long shared prompt (hybrid models' large blocks): hits, right keys, repeats |
| `python bench/packed_microbench.py --max-len 4096` | prefill attention per layer (no model) |
| `python bench/bench_decode.py [--shape 128,4096 --only kush4 --profile]` | decode kernel time, optionally vs FlashInfer; `--profile` for Nsight Compute |
| `python bench/decode_probe.py [--shape 128,4096 --profile math]` | why the decode kernel stops short of DRAM bandwidth: its loads alone, its math alone and a plain copy, at the kernel's own occupancy |
| `python bench/bench_e2e.py --model Qwen/Qwen2.5-1.5B-Instruct --batch 4 --prompt 8192 --new 128` | Hugging Face: kushkash vs `DynamicCache` |
| `python bench/smoke_models.py --check-only [--top 100]` | which models kushkash would refuse, from `config.json` (no GPU) |
| `python bench/smoke_models.py --delete-after` | does each model start and answer sanely with kushkash int4 |
| `bash bench/rag/run_ab.sh` ([`bench/rag/`](bench/rag/README.md)) | RAG under load: accuracy, time to first token, requests/s per cache; lost answers marked confident or near tie |

Debugging the vLLM backend: `KUSHKASH_CHECK=<log file>` compares layer 0 against a PyTorch reference (slow);
`KUSHKASH_SYNC=1` synchronizes the GPU after every step.

## 13. Project layout and scope

```
kushkash/
  kush/quant.mojo      cache format: quantization math and page layout
  kush/gpu.mojo        GPU kernels: append, write, decode (tensor-core and CUDA-core), split-K combine, unpack
  kush/cpu.mojo        CPU kernels with the same format
  _build.py            compiles the kernels on first use and caches them
  _cuda.py, _cpu.py    load and launch the compiled kernels
  _ops.py              kernel wrapper shared by the integrations, plus the PyTorch helpers
  cache.py             KushCache (framework-independent API)
  hf.py, _generate.py  Hugging Face integration
  vllm/                vLLM plugin and attention backend
  sglang/              SGLang plugin, KV pool and attention backend
tests/                 test suites
bench/                 benchmarks
  rag/                 RAG test kit (vLLM server per cache + client)
  book/                benchmark book: notebooks that check this README on your GPU (generated by make_book.py)
```

kushkash is a cache format plus the kernels that write and read it. It does not schedule requests, sample tokens or
run models; vLLM, SGLang or transformers do that. The attention kernels belong to it because a compressed cache only
helps if attention can read it without unpacking all of it into a full-size copy.

## 14. Limits and open questions

1. **T17 (SGLang, 2.12x) and T18 (FP8 weights, 1.90x) were measured over a fixed window** and may be off by an
   unmeasured amount; every other T setup is measured over whole waves.
2. **On models without a key bias (Qwen3-8B), `int4_per_token_head` holds more tokens than kushkash int4** (3.74x
   against 2.86x on an L4); kushkash's advantage there is perplexity and decode speed.
3. **The comparisons against other cache formats (T6, T12) are one model, one request shape, one run each.**
4. **kushkash int8's capacities (Q1, Q2) are not measured** with the current prompt workspace.
5. **GSM8K on Qwen3 varies between runs** more than its confidence intervals show, and per-token outputs depend on
   server load with either cache ([under load](#under-serving-load)).
6. **All performance numbers are GPU numbers.** The CPU kernels match the GPU's pages; no CPU performance is claimed.
7. **Not measured yet:** contexts beyond 128k, long context on more than two model families, Llama through SGLang,
   H200, vLLM's `nvfp4` cache on GPUs other than the B200 (vLLM 0.34 offers it on compute capability 8.x, 9.x and
   12.x), tensor-parallel throughput, the tensor-core kernel under tensor parallelism, 4+ GPUs, the RAM tier under
   concurrent sessions, 0.6.5's head size 256 kernel on GPUs other than the A100.

Tried and ruled out (measured or reasoned): an 8-bit exact key buffer, low-rank values, per-layer bit widths, lower
bits for older pages, 2 and 3 bits (everywhere or per page), page skipping, special treatment of the first tokens,
and the kushkash format for model weights.

## References

1. Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu.
   *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024.
   [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
2. Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan
   Alistarh, Torsten Hoefler, James Hensman. *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs.*
   NeurIPS 2024. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456)
