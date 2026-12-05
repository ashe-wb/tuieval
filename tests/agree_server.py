"""A fake server for `tuieval agree` tests: character-level tokenizer, and a deterministic "model" whose next-token
distribution depends on the prefix. --mode llama returns top-k log-probabilities with token ids (llama.cpp's
shape); --mode splash refuses logprobs the way Splash 1.7.6 does and returns only the text. --noise perturbs the
distribution so two servers disagree at near-ties; --shift adds one to every token id the tokenizer gives.

python3 agree_server.py --port N --mode llama|splash [--noise X] [--name served-name]
"""
import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--mode", choices=["llama", "splash"], default="llama")
ap.add_argument("--noise", type=float, default=0.0)
ap.add_argument("--name", default="m")
ap.add_argument("--shift", type=int, default=0)
ap.add_argument("--multimodal", action="store_true",
                help="as llama.cpp with an mmproj: /v1/completions refuses token-id prompts; /completion takes them")
A = ap.parse_args()
V = 64          # vocabulary: token id t is the character chr(32 + t)


def logits(prefix):
    h = sum((i + 1) * t for i, t in enumerate(prefix[-8:])) + len(prefix)
    out = [math.sin(h * 0.37 + v * 1.3) * 3 for v in range(V)]
    if A.noise:
        out = [x + A.noise * math.sin(h * 2.1 + v * 0.7) for v, x in enumerate(out)]
    return out


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self.send(200, {"object": "list", "data": [{"id": A.name}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/tokenize":
            ids = [min(V - 1, max(0, ord(c) - 32)) + A.shift for c in body["content"]]
            return self.send(200, {"tokens": ids})
        if self.path == "/completion" and A.mode == "llama":
            prefix = body["prompt"]
            p = softmax(logits(prefix))
            order = sorted(range(V), key=lambda v: -p[v])
            k = int(body.get("n_probs") or 0)
            tok = order[0]
            out = {"content": chr(32 + tok)}
            if k:
                out["completion_probabilities"] = [{
                    "id": tok, "token": chr(32 + tok), "logprob": math.log(p[tok]),
                    "top_logprobs": [{"id": v, "token": chr(32 + v), "logprob": math.log(p[v])} for v in order[:k]]}]
            return self.send(200, out)
        if self.path == "/v1/completions":
            if A.multimodal and isinstance(body.get("prompt"), list):
                return self.send(400, {"error": {"code": 400, "type": "invalid_request_error",
                                                 "message": "[json.exception.type_error.302] type must be string, but is array"}})
            if A.mode == "splash" and "logprobs" in body:
                return self.send(400, {"error": {"message": "logprobs is not supported"}})
            prefix = body["prompt"]
            p = softmax(logits(prefix))
            order = sorted(range(V), key=lambda v: -p[v])
            tok = order[0]
            choice = {"text": chr(32 + tok), "index": 0, "finish_reason": "length", "logprobs": None}
            if A.mode == "llama" and body.get("logprobs"):
                k = int(body["logprobs"])
                choice["logprobs"] = {"content": [{
                    "id": tok, "token": chr(32 + tok), "logprob": math.log(p[tok]),
                    "top_logprobs": [{"id": v, "token": chr(32 + v), "logprob": math.log(p[v])} for v in order[:k]]}]}
            return self.send(200, {"choices": [choice], "object": "text_completion"})
        self.send(404, {"error": "no route"})


ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
