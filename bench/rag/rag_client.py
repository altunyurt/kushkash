#!/usr/bin/env python3
"""RAG test client for a vLLM OpenAI-compatible server (kushkash or the default cache). Standard library only.

Built-in corpus: fictional company records, each with facts that exist nowhere else (codes, cities, names), padded with
filler text so contexts get long. Every question has one exact answer, so accuracy is checked automatically.
Your own documents: --docs DIR (all .txt / .md files) plus --questions FILE (JSONL: {"q": ..., "a": ...}; "a" optional).

    python rag_client.py --tag kush4                          # classic RAG: top-k chunks per question
    python rag_client.py --tag kush4 --mode doc-chat          # one long document, many questions (prefix reuse)
    python rag_client.py --tag kush4 --concurrency 32         # load test
    python rag_client.py --tag auto --base-url http://localhost:8000/v1
Writes results_<tag>.jsonl (one row per question) and prints a summary. Compare runs with rag_compare.py.

Modes
  rag       per question: BM25 top-k chunks -> prompt [system][chunks, sorted by id][question]
  doc-chat  every question gets the SAME first --doc-tokens of the corpus, then the question: the server's
            prefix cache can reuse the document's KV, so time to first token after the first question shows the reuse
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

STYLES = {
    "short": ("Answer the question using only the documents below. Reply with the answer only: a short phrase, "
              "no explanation. If the documents do not contain the answer, reply: unknown."),
    # decode-heavy: the exact answer still appears in the reply, so substring scoring keeps working
    "explain": ("Answer the question using only the documents below. Start with the exact answer, then explain in "
                "four to six sentences how the documents support it, naming the document ids you used. If the "
                "documents do not contain the answer, reply: unknown."),
}

# ---------------------------------------------------------------- built-in corpus
_CITIES = ["Ankara", "Lisbon", "Osaka", "Quito", "Tallinn", "Hobart", "Accra", "Bergen", "Cusco", "Dakar",
           "Gdansk", "Hanoi", "Izmir", "Kazan", "Leeds", "Malmo", "Nantes", "Oulu", "Porto", "Recife"]
_FIRST = ["Ada", "Bora", "Cem", "Deniz", "Ece", "Femi", "Gale", "Hana", "Ilya", "Jun", "Kai", "Lale", "Mira", "Nils",
          "Oya", "Pia", "Rui", "Sena", "Tao", "Umut"]
_LAST = ["Arslan", "Brandt", "Costa", "Dahl", "Erdem", "Fischer", "Gomez", "Holm", "Ivanov", "Jensen", "Kaya",
         "Lund", "Moreau", "Nakamura", "Ortiz", "Petrov", "Quinn", "Rossi", "Sato", "Tan"]
_FILLER = ("The quarterly review covered logistics, staffing and supplier contracts. Meetings were held on schedule "
           "and minutes were filed with the archive. Several routine maintenance tasks were completed without "
           "incident. The planning committee noted steady progress on long-term objectives. ")


def builtin_corpus(n_docs: int, filler_reps: int, seed: int = 7) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    docs, qs = [], []
    for i in range(n_docs):
        name = f"Company {chr(65 + i % 26)}{i // 26 + 1:02d}"
        code = f"{rng.randint(10000, 99999)}"
        city = rng.choice(_CITIES)
        ceo = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        year = rng.randint(1950, 2020)
        facts = [f"{name} was founded in {year}.", f"The headquarters of {name} are in {city}.",
                 f"The chief executive of {name} is {ceo}.", f"The internal project code of {name} is {code}."]
        body = []
        for f in facts:                                   # each fact buried somewhere in filler
            body += [_FILLER] * rng.randint(1, filler_reps) + [f]
        body += [_FILLER] * rng.randint(1, filler_reps)
        docs.append({"id": f"doc{i:03d}", "title": name, "text": f"{name}.\n" + "".join(body)})
        qs += [{"q": f"What is the internal project code of {name}?", "a": code, "doc": f"doc{i:03d}"},
               {"q": f"In which city are the headquarters of {name}?", "a": city, "doc": f"doc{i:03d}"},
               {"q": f"Who is the chief executive of {name}?", "a": ceo, "doc": f"doc{i:03d}"},
               {"q": f"In which year was {name} founded?", "a": str(year), "doc": f"doc{i:03d}"}]
    rng.shuffle(qs)
    return docs, qs


def load_dir(path: str) -> list[dict]:
    docs = []
    for root, _, files in os.walk(path):
        for f in sorted(files):
            if f.lower().endswith((".txt", ".md")):
                p = os.path.join(root, f)
                with open(p, encoding="utf-8", errors="replace") as fh:
                    docs.append({"id": os.path.relpath(p, path), "title": f, "text": fh.read()})
    if not docs:
        sys.exit(f"no .txt / .md files under {path}")
    return docs


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- chunking + BM25
_TOK = re.compile(r"[A-Za-z0-9]+")


def words(s: str) -> list[str]:
    return [w.lower() for w in _TOK.findall(s)]


def chunk(docs: list[dict], size_words: int, overlap: int) -> list[dict]:
    out = []
    for d in docs:
        w = d["text"].split()
        step = max(1, size_words - overlap)
        for j, s in enumerate(range(0, max(1, len(w)), step)):
            piece = " ".join(w[s:s + size_words])
            if piece:
                out.append({"id": f"{d['id']}#{j:04d}", "doc": d["id"], "title": d["title"], "text": piece})
            if s + size_words >= len(w):
                break
    return out


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(words(c["title"] + " " + c["text"])) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def top(self, query: str, k: int) -> list[dict]:
        q = set(words(query))
        scores = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in q:
                f = t.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append((s, i))
        scores.sort(reverse=True)
        return [self.chunks[i] for s, i in scores[:k] if s > 0]


# ---------------------------------------------------------------- server I/O
def http_json(url: str, payload: dict | None = None, timeout: float = 600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def server_model(base: str) -> str:
    with http_json(base + "/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def prefix_metrics(base: str) -> dict[str, float]:
    """Prefix-cache counters from vLLM's Prometheus endpoint (names vary by version: match loosely)."""
    root = base.rsplit("/v1", 1)[0]
    try:
        with urllib.request.urlopen(root + "/metrics", timeout=10) as r:
            text = r.read().decode()
    except Exception:
        return {}
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or "prefix_cache" not in line:
            continue
        name, _, val = line.rpartition(" ")
        key = name.split("{")[0]
        try:
            out[key] = out.get(key, 0.0) + float(val)
        except ValueError:
            pass
    return out


def ask(base: str, model: str, messages: list[dict], max_tokens: int, logprobs: bool = False) -> dict:
    """One streamed chat completion: time to first token, total time, text, token usage.
    logprobs: also keep, per output token, [token, p(chosen), p(runner-up)] (compare runs at the first token where
    two answers part: a near tie there is a coin flip, not a model error)."""
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
               "stream": True, "stream_options": {"include_usage": True}}
    if logprobs:
        payload.update(logprobs=True, top_logprobs=2)
    t0 = time.perf_counter()
    ttft, parts, usage, toks = None, [], {}, []
    try:
        with http_json(base + "/chat/completions", payload) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices", []):
                    for t in ((ch.get("logprobs") or {}).get("content") or []):
                        alts = sorted((math.exp(x["logprob"]) for x in t.get("top_logprobs", [])), reverse=True)
                        p = math.exp(t["logprob"])
                        second = next((q for q in alts if q < p - 1e-12), alts[1] if len(alts) > 1 else 0.0)
                        toks.append([t["token"], round(p, 4), round(second, 4)])
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        parts.append(piece)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:300]}", "total_s": time.perf_counter() - t0}
    except Exception as e:                                  # connection reset, timeout, ...
        return {"error": f"{type(e).__name__}: {e}", "total_s": time.perf_counter() - t0}
    total = time.perf_counter() - t0
    n_out = usage.get("completion_tokens")
    tpot = (total - ttft) / (n_out - 1) if ttft is not None and n_out and n_out > 1 else None
    out = {"answer": "".join(parts).strip(), "ttft_s": ttft, "total_s": total, "tpot_s": tpot,
           "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n_out}
    if logprobs:
        out["toks"] = toks
    return out


# ---------------------------------------------------------------- prompts
def context_block(chunks: list[dict]) -> str:
    chunks = sorted(chunks, key=lambda c: c["id"])          # deterministic order: same chunks -> same prefix
    return "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in chunks)


def doc_prefix(docs: list[dict], max_words: int) -> str:
    out, n = [], 0
    for d in sorted(docs, key=lambda d: d["id"]):
        w = d["text"].split()
        if n + len(w) > max_words:
            break
        out.append(f"[{d['id']}] {d['title']}\n{d['text']}")
        n += len(w)
    return "\n\n".join(out)


def norm(s: str) -> str:
    return " ".join(words(s))


def correct(answer: str, expected: str | None) -> bool | None:
    if expected is None:
        return None
    return norm(expected) in norm(answer)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--tag", required=True, help="label for this run, e.g. kush4 / auto (output file name)")
    ap.add_argument("--mode", choices=["rag", "doc-chat"], default="rag")
    ap.add_argument("--docs", help="folder of .txt / .md files (default: built-in corpus)")
    ap.add_argument("--questions", help="JSONL with {'q': ..., 'a': ...} (required with --docs)")
    ap.add_argument("--n-docs", type=int, default=40, help="built-in corpus: companies (4 questions each)")
    ap.add_argument("--filler", type=int, default=12, help="built-in corpus: max filler paragraphs between facts")
    ap.add_argument("--n-questions", type=int, default=0, help="use only the first N questions (0 = all)")
    ap.add_argument("--top-k", type=int, default=8, help="rag mode: chunks per question")
    ap.add_argument("--chunk-words", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--doc-words", type=int, default=12000, help="doc-chat mode: shared document size in words")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: 32 (short), 320 (explain)")
    ap.add_argument("--answer-style", choices=sorted(STYLES), default="short",
                    help="short: answer only (prefill-heavy); explain: answer + a few sentences (decode-heavy)")
    ap.add_argument("--system", help="your own system prompt (replaces --answer-style's)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--logprobs", action="store_true",
                    help="keep per-token probabilities (rag_compare.py then tells near ties from confident losses)")
    ap.add_argument("--out", help="default: results_<tag>.jsonl")
    a = ap.parse_args()

    if a.max_tokens is None:
        a.max_tokens = 320 if a.answer_style == "explain" else 32
    SYSTEM = a.system or STYLES[a.answer_style]
    if a.docs:
        if not a.questions:
            sys.exit("--docs needs --questions")
        docs, qs = load_dir(a.docs), load_questions(a.questions)
    else:
        docs, qs = builtin_corpus(a.n_docs, a.filler)
        if a.questions:
            qs = load_questions(a.questions)
    shared = doc_prefix(docs, a.doc_words) if a.mode == "doc-chat" else ""
    if shared and not a.questions:                      # keep questions whose answer is in the shared document
        ids = set(re.findall(r"^\[([^\]]+)\]", shared, re.M))
        qs = [q for q in qs if q.get("doc") in ids] or qs
    if a.n_questions:
        qs = qs[:a.n_questions]

    base = a.base_url.rstrip("/")
    try:
        model = server_model(base)
    except Exception as e:
        sys.exit(f"server not reachable at {base}: {e}")

    if a.mode == "rag":
        index = BM25(chunk(docs, a.chunk_words, a.overlap))
        build = lambda q: [{"role": "system", "content": SYSTEM + "\n\n" + context_block(index.top(q["q"], a.top_k))},
                           {"role": "user", "content": q["q"]}]
    else:
        build = lambda q: [{"role": "system", "content": SYSTEM + "\n\n" + shared},
                           {"role": "user", "content": q["q"]}]

    print(f"server {base}  model {model}  tag {a.tag}  mode {a.mode}  docs {len(docs)}  questions {len(qs)}  "
          f"concurrency {a.concurrency}", flush=True)
    m0 = prefix_metrics(base)
    rows: list[dict] = [None] * len(qs)                     # type: ignore[list-item]
    t0 = time.perf_counter()

    def run(i: int) -> None:
        q = qs[i]
        r = ask(base, model, build(q), a.max_tokens, a.logprobs)
        r.update({"i": i, "q": q["q"], "expected": q.get("a"), "correct": correct(r.get("answer", ""), q.get("a"))})
        rows[i] = r
        mark = {True: "ok ", False: "BAD", None: "   "}[r["correct"]] if "error" not in r else "ERR"
        print(f"  {mark} {i + 1:4d}/{len(qs)}  ttft {r.get('ttft_s') or 0:6.3f}s  prompt {r.get('prompt_tokens') or 0:6d} tok  "
              f"{(r.get('answer') or r.get('error', ''))[:60]!r}", flush=True)

    with cf.ThreadPoolExecutor(max_workers=max(1, a.concurrency)) as ex:
        list(ex.map(run, range(len(qs))))
    wall = time.perf_counter() - t0
    m1 = prefix_metrics(base)

    out = a.out or f"results_{a.tag}.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"tag": a.tag, "mode": a.mode, "style": a.answer_style, "wall_s": round(wall, 3), **r}) + "\n")

    ok = [r for r in rows if "error" not in r]
    graded = [r for r in ok if r["correct"] is not None]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    comp = sum(r.get("completion_tokens") or 0 for r in ok)
    print(f"\n== {a.tag} ({a.mode}) -> {out}")
    print(f"errors          {len(rows) - len(ok)}")
    if graded:
        print(f"accuracy        {sum(r['correct'] for r in graded)}/{len(graded)} "
              f"({100 * sum(r['correct'] for r in graded) / len(graded):.1f}%)")
    if ttfts:
        p95 = statistics.quantiles(ttfts, n=20)[18] if len(ttfts) >= 2 else ttfts[0]
        first = (rows[0] or {}).get("ttft_s")
        rest = [r["ttft_s"] for r in ok[1:] if r.get("ttft_s") is not None]
        print(f"TTFT s          p50 {statistics.median(ttfts):.3f}  p95 {p95:.3f}"
              + (f"  first question {first:.3f}" if first is not None else "")
              + (f"  later p50 {statistics.median(rest):.3f}" if rest else ""))
    tp = [r["tpot_s"] for r in ok if r.get("tpot_s")]
    if tp:
        print(f"decode          per-user tok/s p50 {1 / statistics.median(tp):.1f}  (time per output token "
              f"p50 {1000 * statistics.median(tp):.1f} ms)   output tokens mean {comp / max(1, len(ok)):.0f}")
    pt = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens")]
    if pt:
        print(f"prompt tokens   mean {statistics.mean(pt):,.0f}  max {max(pt):,}")
    print(f"wall            {wall:.1f} s   output tok/s {comp / wall:.1f}   requests/s {len(ok) / wall:.2f}")
    delta = {k: m1[k] - m0.get(k, 0.0) for k in m1 if m1[k] - m0.get(k, 0.0)}
    if delta:
        print("prefix cache    " + "  ".join(f"{k.replace('vllm:', '')} +{v:,.0f}" for k, v in sorted(delta.items())))


if __name__ == "__main__":
    main()
