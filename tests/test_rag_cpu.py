"""RAG test kit (bench/rag): fixed built-in corpus, retrieval, streamed answers with per-token probabilities, and the
near-tie / confident classification of lost answers. No GPU: a stdlib server stands in for vLLM."""
import importlib.util
import json
import math
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RAG = Path(__file__).resolve().parents[1] / "bench" / "rag"


def _load(name):                                    # by file path: sys.path and sys.modules stay untouched
    spec = importlib.util.spec_from_file_location(f"_kk_{name}", RAG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc, cmp = _load("rag_client"), _load("rag_compare")


def test_builtin_corpus_is_fixed():
    """Results from different runs and GPUs are only comparable if the corpus never changes."""
    docs, qs = rc.builtin_corpus(40, 12)
    assert len(docs) == 40 and len(qs) == 160
    code = {q["q"]: q["a"] for q in qs if "project code" in q["q"]}
    assert code["What is the internal project code of Company D02?"] == "25716"
    assert code["What is the internal project code of Company C02?"] == "73262"     # the known look-alike


def test_retrieval_finds_the_fact():
    docs, _ = rc.builtin_corpus(40, 12)
    top = rc.BM25(rc.chunk(docs, 300, 40)).top("What is the internal project code of Company D02?", 32)
    ids = [c["id"] for c in top]
    assert "doc029#0003" in ids and "doc028#0004" in ids


def _server(tokens):
    """OpenAI-style streaming server: each answer is `tokens` [(text, p_chosen, p_runner_up)], then the stop token."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"data": [{"id": "m"}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            for text, p, q in tokens:
                lp = {"content": [{"token": text, "logprob": math.log(p),
                                   "top_logprobs": [{"token": text, "logprob": math.log(p)},
                                                    {"token": "x", "logprob": math.log(q)}]}]}
                ev = {"choices": [{"delta": {"content": text}, "logprobs": lp if req.get("logprobs") else None}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": len(tokens)}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def test_logprobs_and_tie_classification():
    srv_a, url_a = _server([("Deniz", 0.99, 0.01), (" Petrov", 0.50, 0.50)])       # baseline: a coin flip
    srv_b, url_b = _server([("Deniz", 0.99, 0.01), ("<|im_end|>", 0.70, 0.29)])
    try:
        msg = [{"role": "user", "content": "q"}]
        a = rc.ask(url_a, "m", msg, 8, logprobs=True)
        b = rc.ask(url_b, "m", msg, 8, logprobs=True)
        plain = rc.ask(url_a, "m", msg, 8)
    finally:
        srv_a.shutdown()
        srv_b.shutdown()
    assert a["answer"] == "Deniz Petrov" and a["toks"] == [["Deniz", 0.99, 0.01], [" Petrov", 0.5, 0.5]]
    assert "toks" not in plain
    assert cmp.parting(a, b) == 0.5 and cmp.kind(a, b) == "tie"
    sure = {**a, "toks": [["Deniz", 0.99, 0.01], [" Petrov", 0.95, 0.04]]}
    assert cmp.kind(sure, b) == "confident"
    assert cmp.kind({"answer": "x"}, b) == "unknown"                 # no probabilities: counted as a real loss


def test_compare_reports_ties(tmp_path):
    def row(tag, q, ans, ok, toks):
        return json.dumps({"tag": tag, "wall_s": 1.0, "q": q, "answer": ans, "expected": "Deniz Petrov", "correct": ok,
                           "ttft_s": 0.1, "total_s": 0.2, "completion_tokens": 2, "toks": toks})
    base = [row("auto", "q1", "Deniz Petrov", True, [["Deniz", .99, .01], [" Petrov", .5, .5]]),
            row("auto", "q2", "Deniz Petrov", True, [["Deniz", .99, .01], [" Petrov", .97, .02]])]
    other = [row("kush4", "q1", "Deniz", False, [["Deniz", .99, .01], ["<e>", .7, .3]]),
             row("kush4", "q2", "Deniz", False, [["Deniz", .99, .01], ["<e>", .6, .4]])]
    (tmp_path / "a.jsonl").write_text("\n".join(base) + "\n")
    (tmp_path / "b.jsonl").write_text("\n".join(other) + "\n")
    out = subprocess.run([sys.executable, str(RAG / "rag_compare.py"), str(tmp_path / "a.jsonl"),
                          str(tmp_path / "b.jsonl")], capture_output=True, text=True, check=True).stdout
    assert "2 questions lost, 0 gained (1 lost where the baseline was confident or unknown, 1 near ties)" in out
    assert "[tie p=0.50]" in out and "[confident p=0.97]" in out
