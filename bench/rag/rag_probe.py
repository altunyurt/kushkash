#!/usr/bin/env python3
"""Probe one question: send exactly the prompt rag_client.py builds and print, for every generated token, the model's
top-5 alternatives with probabilities. Shows how close a wrong answer was (a coin flip, or a confident mistake).

    python rag_probe.py --tag kush4 --question "What is the internal project code of Company D02?" \
        --top-k 32 --answer-style explain
Run it once per server (auto, kush4, kush8) and compare the lines around the answer.
Defaults match rag_client.py (built-in corpus, rag mode); pass the same --n-docs / --filler / --top-k / --chunk-words.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import rag_client as rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--question", required=True)
    ap.add_argument("--mode", choices=["rag", "doc-chat"], default="rag")
    ap.add_argument("--answer-style", choices=sorted(rc.STYLES), default="short")
    ap.add_argument("--system")
    ap.add_argument("--n-docs", type=int, default=40)
    ap.add_argument("--filler", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--chunk-words", type=int, default=300)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--doc-words", type=int, default=12000)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--out", help="also write the token table as JSON")
    a = ap.parse_args()

    docs, _ = rc.builtin_corpus(a.n_docs, a.filler)
    system = a.system or rc.STYLES[a.answer_style]
    if a.mode == "rag":
        ctx = rc.context_block(rc.BM25(rc.chunk(docs, a.chunk_words, a.overlap)).top(a.question, a.top_k))
    else:
        ctx = rc.doc_prefix(docs, a.doc_words)
    messages = [{"role": "system", "content": system + "\n\n" + ctx}, {"role": "user", "content": a.question}]

    base = a.base_url.rstrip("/")
    model = rc.server_model(base)
    payload = {"model": model, "messages": messages, "max_tokens": a.max_tokens, "temperature": 0,
               "logprobs": True, "top_logprobs": 5}
    with rc.http_json(base + "/chat/completions", payload) as r:
        res = json.load(r)
    content = res["choices"][0]["logprobs"]["content"]
    print(f"[{a.tag or base}] {res['choices'][0]['message']['content']!r}\n")
    print(f"{'#':>3}  {'chosen':<14} {'p':>6}   top-5 alternatives (p)")
    rows = []
    for i, t in enumerate(content):
        alts = [(x["token"], math.exp(x["logprob"])) for x in t.get("top_logprobs", [])]
        p = math.exp(t["logprob"])
        flag = "  <-- close" if len(alts) > 1 and alts[1][1] > 0.2 else ""
        print(f"{i:>3}  {t['token']!r:<14} {p:6.3f}   " + "  ".join(f"{tok!r}:{q:.3f}" for tok, q in alts) + flag)
        rows.append({"i": i, "token": t["token"], "p": p, "alts": alts})
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"tag": a.tag, "question": a.question, "text": res["choices"][0]["message"]["content"],
                       "tokens": rows}, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
