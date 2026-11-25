#!/usr/bin/env python3
"""Compare two or more rag_client.py result files, question by question. The first file is the baseline.

    python rag_compare.py results_auto.jsonl results_kush4.jsonl
"""
from __future__ import annotations

import json
import re
import statistics
import sys


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def norm(s: str | None) -> str:
    return " ".join(w.lower() for w in re.findall(r"[A-Za-z0-9]+", s or ""))


def p50(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def fmt(x: float | None, nd: int = 3) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


CONFIDENT = 0.8      # baseline's probability of its own token where two answers part: below this, a near tie


def parting(base: dict, other: dict) -> float | None:
    """Baseline's probability of its chosen token at the first token where the two answers differ (needs --logprobs
    on both runs). None if unknown (no token data)."""
    a, b = base.get("toks"), other.get("toks")
    if not a or not b:
        return None
    for i, t in enumerate(a):
        if i >= len(b) or b[i][0] != t[0]:
            return t[1]
    return None


def kind(base: dict, other: dict) -> str:
    p = parting(base, other)
    return "unknown" if p is None else "confident" if p >= CONFIDENT else "tie"


def out_rate(rows: list[dict]) -> float | None:
    """Output tokens per second over the run, from the client's wall time (stored per row as wall_s)."""
    wall = rows[0].get("wall_s") if rows else None
    toks = sum(r.get("completion_tokens") or 0 for r in rows if "error" not in r)
    return toks / wall if wall else None


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    runs = [(p, load(p)) for p in sys.argv[1:]]
    base_path, base = runs[0]
    by_q = {r["q"]: r for r in base}

    print(f"| run | questions | errors | accuracy | TTFT p50 s | TTFT p95 s | total p50 s | ms/token p50 | out tok/s | same answer as {runs[0][1][0].get('tag', 'base')} |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for path, rows in runs:
        ok = [r for r in rows if "error" not in r]
        graded = [r for r in ok if r.get("correct") is not None]
        acc = f"{sum(r['correct'] for r in graded)}/{len(graded)}" if graded else "—"
        tt = sorted(r["ttft_s"] for r in ok if r.get("ttft_s") is not None)
        p95 = statistics.quantiles(tt, n=20)[18] if len(tt) >= 2 else (tt[0] if tt else None)
        same = [norm(r.get("answer")) == norm(by_q[r["q"]].get("answer")) for r in ok
                if r["q"] in by_q and "error" not in by_q[r["q"]]]
        tag = rows[0].get("tag", path) if rows else path
        tp = p50([1000 * r["tpot_s"] for r in ok if r.get("tpot_s")])
        print(f"| {tag} | {len(rows)} | {len(rows) - len(ok)} | {acc} | {fmt(p50(tt))} | {fmt(p95)} | "
              f"{fmt(p50([r['total_s'] for r in ok]))} | {fmt(tp, 1)} | {fmt(out_rate(rows), 1)} | {sum(same)}/{len(same)} |")

    for path, rows in runs[1:]:
        tag = rows[0].get("tag", path) if rows else path
        flips = []
        for r in rows:
            b = by_q.get(r["q"])
            if not b or "error" in r or "error" in b:
                continue
            if b.get("correct") is not None and b["correct"] != r.get("correct"):
                flips.append((b["correct"], r["correct"], r))
        if flips:
            lost = sum(1 for bc, rc, _ in flips if bc and not rc)
            won = sum(1 for bc, rc, _ in flips if rc and not bc)
            kinds = [kind(by_q[r["q"]], r) for _, _, r in flips]
            conf = sum(1 for (bc, _, _), k in zip(flips, kinds) if bc and k != "tie")
            print(f"\n{tag} vs {runs[0][1][0].get('tag', 'base')}: {lost} questions lost, {won} gained "
                  f"({conf} lost where the baseline was confident or unknown, {lost - conf} near ties)")
            for (bc, rc, r), k in zip(flips[:20], kinds):
                p = parting(by_q[r["q"]], r)
                print(f"  {'LOST' if bc else 'GAIN'}  [{k}{'' if p is None else f' p={p:.2f}'}]  {r['q'][:70]}  "
                      f"expected {r.get('expected')!r}  got {r.get('answer')!r}  base {by_q[r['q']].get('answer')!r}")


if __name__ == "__main__":
    main()
