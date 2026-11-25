# RAG test kit

A vLLM OpenAI-compatible server per cache format, and a client that does retrieval-augmented question answering
against it. Standard library only (plus vLLM and kushkash on the GPU machine). Chapter 09 of the benchmark book
(`bench/book/`) runs it with pass/fail bars.

| File | What it does |
|---|---|
| `serve.sh` | starts `vllm serve` with `kush4`, `kush8` or `auto` (vLLM's 16-bit cache) |
| `rag_client.py` | BM25 retrieval, streamed requests, accuracy, time to first token, prefix-cache hits |
| `rag_compare.py` | compares result files question by question (first file = baseline); near ties vs confident losses |
| `rag_probe.py` | one question: the top-5 tokens and their probabilities at every output token |
| `run_ab.sh` | one shot: each cache in turn (start server, run both modes, stop), then the comparison |

## Quick start (one GPU)
```bash
pip install ".[vllm]"                       # from the repository root
bash bench/rag/run_ab.sh                    # auto vs kush4, built-in corpus
KV_GIB=4 CONCURRENCY=64 CLIENT_ARGS="--top-k 32" bash bench/rag/run_ab.sh    # under memory pressure
```

## Manual (two terminals)
```bash
bash bench/rag/serve.sh kush4                                   # terminal 1
python3 bench/rag/rag_client.py --tag kush4 --logprobs          # terminal 2: classic RAG
python3 bench/rag/rag_client.py --tag kush4 --mode doc-chat     # same long document, many questions
python3 bench/rag/rag_client.py --tag kush4 --concurrency 32    # load test
# stop, serve.sh auto, rerun with --tag auto, then:
python3 bench/rag/rag_compare.py results_auto.jsonl results_kush4.jsonl
```

## Built-in corpus
40 fictional companies (`--n-docs`), four facts each (founding year, city, chief executive, project code) buried in
filler text: 160 questions with one exact answer each, scored automatically. The corpus is fixed (seeded), so runs
on different GPUs answer the same questions. Look-alike names (Company C02 / D02) are on purpose.

## Modes and answer styles
| Option | Prompt / output | Shows |
|---|---|---|
| `--mode rag` (default) | `[system][top-k chunks, sorted by id][question]` | accuracy and speed of classic RAG |
| `--mode doc-chat` | the same ~12k-word document for every question | prefix reuse: later questions skip most of the prefill |
| `--answer-style short` (default) | the answer only, max 32 tokens | prefill-heavy |
| `--answer-style explain` | exact answer + 4-6 sentences, max 320 tokens | more decode |

## Near ties vs confident losses (`--logprobs`)
With `--logprobs` the client keeps, per output token, the chosen token's probability and the runner-up's.
`rag_compare.py` then finds, for each answer the baseline got right and the other run got wrong, the first token where
the two answers part, and reads the baseline's probability of its own token there:

```
LOST  [tie p=0.50]        Who is the chief executive of Company V01?  got 'Deniz'  base 'Deniz Petrov'
LOST  [confident p=0.97]  ...
```
- `confident` (>= 0.8): the baseline was sure; a real loss.
- `tie` (< 0.8): the baseline itself was close to a coin flip; any small change can tip it.
- `unknown`: no probabilities in one of the files (counted as a loss).

## Your own data
```bash
# questions.jsonl: {"q": "What is ...?", "a": "expected answer"}   ("a" optional: no accuracy without it)
python3 bench/rag/rag_client.py --tag kush4 --docs ./mydocs --questions questions.jsonl
CLIENT_ARGS="--docs ./mydocs --questions questions.jsonl" bash bench/rag/run_ab.sh
```

## Settings
| Variable / flag | Default | Note |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-7B-Instruct` | any model kushkash supports |
| `MAX_LEN` | 32768 | max tokens per request |
| `KV_GIB` | unset | pin the KV cache size (same budget for every cache) |
| `RAM_GIB` | unset | RAM as a second cache tier |
| `CACHES` | `auto kush4` | caches `run_ab.sh` runs, first = baseline |
| `--top-k`, `--chunk-words` | 8, 300 | retrieval |
| `--doc-words` | 12000 | doc-chat document size (~16k tokens) |

At light load with short prompts expect no speed difference: kushkash pays off when the KV cache is full.
