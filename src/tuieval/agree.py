"""tuieval agree: do two servers compute the same model the same way? A teacher-forced comparison of two model
entries that serve the same weights (llama.cpp against Splash, two KV types, two builds), which isolates the
engines' numerics (kernels, KV and state precision) from chat templates, tool parsing and sampling.

    tuieval agree <label-a> <label-b> [--texts code,prose,logs] [--text FILE] [--stride N] [--top-k K]

How it works, for each model in turn (one server at a time, under the machine lock, after a memory check):
  1. Tokenize each text with the server's own /tokenize. Both servers must give the same token ids (same weights,
     same tokenizer); a difference is reported and the first server's ids are used for both.
  2. Walk the text: at every position i (every N-th with --stride), send the first i tokens as a raw prompt of
     token ids to /v1/completions and ask for one token, greedy (temperature 0), with the top-K log-probabilities
     when the server gives them. The server keeps the prompt prefix cached, so each step costs about one token
     of prefill and one of decode.
  3. Save the steps to results/agreement/raw/<label>.json (reused next time while the server command, the texts
     and the settings are unchanged).

Then compare the two walks position by position:
  top-1 agreement   share of positions where both pick the same next token (by token id when both report ids,
                    else by the token's text). Every server can do this, Splash included (it reports no
                    log-probabilities). Identical numerics agree almost everywhere; KV or kernel precision
                    differences show as disagreements at near-ties.
  first difference  the first position where they disagree, with the text around it
  KL(A||B)          mean and 95th percentile, when both report log-probabilities: over the union of both top-K
                    lists, each list's leftover probability lumped into one "other" bucket (an approximation:
                    not the full vocabulary)
  NLL / PPL         each server's mean negative log-likelihood of the text's actual next token, over positions
                    where both top-K lists contain it (with the share of positions that qualify)
  correct top-1     how often each server's greedy token is the text's actual next token

What it does not measure: chat templates, tool-call parsing and sampling (raw text prompts, greedy); compare
models on packs for that. For llama.cpp against llama.cpp, llama-perplexity --kl-divergence compares the full
vocabulary exactly.
"""
import hashlib
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request

from . import engine as engine_mod

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "agree_corpus")
FORMAT = 1
REQUEST_TIMEOUT_S = 120


def corpus(names=None, files=()):
    """{name: text} from the built-in texts (code, prose, logs) and any files given."""
    builtin = sorted(f[:-4] for f in os.listdir(CORPUS_DIR) if f.endswith(".txt"))
    out = {}
    for n in names or builtin:
        if n not in builtin:
            raise ValueError(f"no built-in text {n!r}; built in: {', '.join(builtin)}")
        out[n] = open(os.path.join(CORPUS_DIR, n + ".txt"), encoding="utf-8").read()
    for f in files:
        out[os.path.basename(f)] = open(os.path.expanduser(f), encoding="utf-8").read()
    return out


class Unsupported(Exception):
    pass


def _post(url, body, headers, timeout=REQUEST_TIMEOUT_S):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise engine_mod.ModelFailed(f"HTTP {e.code} from {url}: {detail}") from None


class Scorer:
    """One server: tokenizes texts and takes one greedy step at a time, with top-K log-probabilities when the
    server gives them (then logprobs is True)."""

    def __init__(self, base_url, model_id, headers=None, top_k=20, extra=None):
        self.base, self.model_id, self.headers = base_url.rstrip("/"), model_id, dict(headers or {})
        self.top_k, self.extra = top_k, dict(extra or {})
        self.logprobs = None      # unknown until the first step
        self.native = False       # llama.cpp's own /completion instead of /v1/completions (see step)

    def tokenize(self, text):
        d = _post(self.base + "/tokenize", {"content": text, "add_special": True}, self.headers)
        toks = d.get("tokens")
        if not isinstance(toks, list):
            raise engine_mod.ModelFailed(f"{self.base}/tokenize gave no token list")
        return [t["id"] if isinstance(t, dict) else int(t) for t in toks]

    def step(self, prefix):
        """{"text": str, "id": int|None, "top": [[key, logprob], ...] | None, "by": "id"|"text"} for the token the
        server picks after prefix (a list of token ids)."""
        if self.native:
            return self._native_step(prefix)
        body = {"model": self.model_id, "prompt": list(prefix), "max_tokens": 1, "temperature": 0.0, **self.extra}
        if self.logprobs is not False:
            body["logprobs"] = self.top_k
        try:
            d = _post(self.base + "/v1/completions", body, self.headers)
        except engine_mod.ModelFailed as e:
            if "must be string, but is array" in str(e):
                # llama.cpp with a vision projector (mmproj) loaded reads /v1/completions' prompt as a string only
                # (handle_completions_impl, b9fcf77a4); its own /completion takes token ids
                self.native = True
                return self._native_step(prefix)
            if self.logprobs is None and "logprobs" in str(e):
                self.logprobs = False          # e.g. Splash: "logprobs is not supported"
                return self.step(prefix)
            raise
        choice = (d.get("choices") or [{}])[0]
        text = choice.get("text") or ""
        lp = choice.get("logprobs")
        out = {"text": text, "id": None, "top": None, "by": "text"}
        if isinstance(lp, dict) and lp.get("content"):            # llama.cpp: per-token ids and top_logprobs
            tok = lp["content"][0]
            out["id"] = tok.get("id")
            out["top"] = [[t["id"] if "id" in t else t.get("token"), t.get("logprob")]
                          for t in tok.get("top_logprobs") or []]
            out["by"] = "id" if out["id"] is not None and all("id" in t for t in tok.get("top_logprobs") or []) else "text"
            if out["by"] == "text":
                out["top"] = [[t.get("token"), t.get("logprob")] for t in tok.get("top_logprobs") or []]
        elif isinstance(lp, dict) and lp.get("top_logprobs"):     # the legacy OpenAI shape: [{token: logprob}]
            first = lp["top_logprobs"][0] or {}
            out["top"] = [[k, v] for k, v in sorted(first.items(), key=lambda kv: -kv[1])]
        if self.logprobs is None:
            self.logprobs = out["top"] is not None
        return out


    def _native_step(self, prefix):
        """llama.cpp's /completion: the same token ids, one greedy token, n_probs top log-probabilities."""
        body = {"prompt": list(prefix), "n_predict": 1, "temperature": 0.0, "n_probs": self.top_k, **self.extra}
        d = _post(self.base + "/completion", body, self.headers)
        probs = d.get("completion_probabilities") or []
        out = {"text": d.get("content") or "", "id": None, "top": None, "by": "text"}
        if probs:
            tok = probs[0]
            out["id"] = tok.get("id")
            top = tok.get("top_logprobs") or []
            out["top"] = [[t["id"], t.get("logprob")] for t in top if "id" in t] or None
            out["by"] = "id" if out["id"] is not None and out["top"] else "text"
        if self.logprobs is None:
            self.logprobs = out["top"] is not None
        return out


def walk(scorer, ids, stride=1, emit=lambda **k: None, name=""):
    """Steps at positions stride, 2*stride, ... len(ids)-1 (predicting ids[i] from ids[:i])."""
    positions = list(range(max(1, stride), len(ids), stride))
    steps, t0 = [], time.time()
    for n, i in enumerate(positions):
        steps.append(scorer.step(ids[:i]))
        if n % 100 == 99:
            emit(message=f"{name}: {n + 1}/{len(positions)} positions ({time.time() - t0:.0f} s)", progress=True)
    return positions, steps


def score_model(eng, label, texts, stride=1, top_k=20, emit=lambda **k: None, ids_from=None):
    """Serve one model and walk every text. ids_from: {name: ids} to use instead of this server's own
    tokenization (the other server's, when they differ). Returns the raw record."""
    m = eng.model(label)
    room, why = _room(eng)
    need = eng.serving(m).need_gb
    if why:
        raise engine_mod.ModelFailed(why)
    if need and room is not None and need > room:
        raise engine_mod.ModelFailed(
            f"{label} needs about {need:.0f} GB and this machine has about {room:.0f} GB free for it now; close other "
            "models or apps first (tuieval agree never stops them)")
    server = eng.cfg["servers"][m["server"]]
    extra = {"cache_prompt": True} if "cache_prompt" in (server.get("request") or {}) else {}
    raw = {"format": FORMAT, "label": label, "texts": {}, "top_k": top_k, "stride": stride}
    with eng.serve(m, log_name=f"{label}.agree") as (url, info):
        raw["command"] = info.get("command")
        raw["server_version"] = eng.server_version(m) if hasattr(eng, "server_version") else None
        sc = Scorer(url.rstrip("/").removesuffix("/v1"), m["served_name"], eng.request_headers(m), top_k, extra)
        for name, text in texts.items():
            own = sc.tokenize(text)
            ids = (ids_from or {}).get(name) or own
            emit(message=f"{label}: {name}, {len(ids)} tokens")
            positions, steps = walk(sc, ids, stride, emit, f"{label} {name}")
            raw["texts"][name] = {"text_sha": _sha(text), "ids": ids, "own_ids_match": own == ids,
                                  "positions": positions, "steps": steps}
        raw["logprobs"] = bool(sc.logprobs)
    return raw


def _room(eng):
    from . import ctxbench
    return ctxbench.room_gb(eng)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _key(step, by):
    return step["id"] if by == "id" and step.get("id") is not None else step["text"]


def _dist(step):
    """{key: prob} of the top-K, plus "__other__" for the rest."""
    d = {k: math.exp(lp) for k, lp in step["top"] if lp is not None}
    d["__other__"] = max(0.0, 1.0 - sum(d.values()))
    return d


def kl(p, q, floor=1e-9):
    keys = set(p) | set(q)
    return sum(p.get(k, 0.0) * math.log(max(p.get(k, 0.0), floor) / max(q.get(k, floor), floor))
               for k in keys if p.get(k, 0.0) > 0)


def compare_text(a, b, text=""):
    """Metrics for one text's two walks (same positions and ids)."""
    sa, sb = a["steps"], b["steps"]
    by = "id" if all(s.get("id") is not None for s in sa + sb) else "text"
    pos = a["positions"]
    n = min(len(sa), len(sb))
    agree, first = 0, None
    for j in range(n):
        if _key(sa[j], by) == _key(sb[j], by):
            agree += 1
        elif first is None:
            first = j
    out = {"positions": n, "compared_by": by, "top1_agree": agree / n if n else None}
    if first is not None:
        out["first_difference"] = {"position": pos[first], "a": sa[first]["text"], "b": sb[first]["text"],
                                   "context": _context(text, a["ids"], pos[first], sa[first]["text"])}
    ids = a["ids"]
    for side, steps in (("a", sa), ("b", sb)):
        hits = [s.get("id") == ids[p] for s, p in zip(steps, pos) if s.get("id") is not None]
        if hits:
            out[f"correct_top1_{side}"] = sum(hits) / len(hits)
    if all(s.get("top") for s in sa[:n] + sb[:n]) and by == "id":
        kls = [kl(_dist(x), _dist(y)) for x, y in zip(sa[:n], sb[:n])]
        out["kl_mean"] = statistics.fmean(kls)
        out["kl_p95"] = sorted(kls)[max(0, int(0.95 * len(kls)) - 1)]
        nll_a, nll_b = [], []
        for x, y, p in zip(sa[:n], sb[:n], pos[:n]):
            la, lb = dict(map(tuple, x["top"])).get(ids[p]), dict(map(tuple, y["top"])).get(ids[p])
            if la is not None and lb is not None:
                nll_a.append(-la)
                nll_b.append(-lb)
        if nll_a:
            out["nll_coverage"] = len(nll_a) / n
            out["ppl_a"], out["ppl_b"] = math.exp(statistics.fmean(nll_a)), math.exp(statistics.fmean(nll_b))
    return out


def _context(text, ids, position, _piece, chars=60):
    """Roughly where in the text a position is (by its share of the tokens), for showing a difference."""
    at = int(len(text) * position / max(1, len(ids)))
    return text[max(0, at - chars):at].replace("\n", "⏎")


def compare(raw_a, raw_b, sources=None):
    """sources: {name: text}, only to show where the first difference is."""
    texts = {}
    for name in raw_a["texts"]:
        if name in raw_b["texts"]:
            ta, tb = raw_a["texts"][name], raw_b["texts"][name]
            texts[name] = compare_text(ta, tb, (sources or {}).get(name, ""))
            texts[name]["same_tokenization"] = ta["ids"] == tb["ids"] and tb.get("own_ids_match", True)
    n = sum(t["positions"] for t in texts.values())
    overall = {"positions": n,
               "top1_agree": sum(t["top1_agree"] * t["positions"] for t in texts.values()) / n if n else None}
    for k in ("kl_mean",):
        if all(k in t for t in texts.values()) and texts:
            overall[k] = sum(t[k] * t["positions"] for t in texts.values()) / n
    return {"a": raw_a["label"], "b": raw_b["label"], "logprobs": [raw_a.get("logprobs"), raw_b.get("logprobs")],
            "overall": overall, "texts": texts}


def raw_path(eng, label):
    return os.path.join(eng.results_dir, "agreement", "raw", f"{label}.json")


def cache_key(eng, label, texts, stride, top_k):
    m = eng.model(label)
    cmd = eng.server_command(m)[0]
    return hashlib.sha256(json.dumps({"cmd": cmd, "texts": {k: _sha(v) for k, v in sorted(texts.items())},
                                      "stride": stride, "top_k": top_k, "sampling": m.get("sampling")},
                                     sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_raw(eng, label, key):
    p = raw_path(eng, label)
    try:
        d = json.load(open(p))
    except (OSError, ValueError):
        return None
    return d if d.get("key") == key else None


def save_raw(eng, raw):
    p = raw_path(eng, raw["label"])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(raw, f)
    return p


def run(eng, label_a, label_b, texts, stride=1, top_k=20, fresh=False, emit=lambda **k: None):
    """Score both models (or reuse saved walks) and compare. Returns (comparison, path written)."""
    raws = {}
    for label in (label_a, label_b):
        key = cache_key(eng, label, texts, stride, top_k)
        raw = None if fresh else load_raw(eng, label, key)
        if raw:
            emit(message=f"{label}: reusing the saved walk ({os.path.relpath(raw_path(eng, label), eng.root)})")
        else:
            other = raws.get(label_a)
            ids_from = {n: t["ids"] for n, t in other["texts"].items()} if other else None
            raw = score_model(eng, label, texts, stride, top_k, emit, ids_from)
            raw["key"] = key
            emit(message=f"{label}: saved {os.path.relpath(save_raw(eng, raw), eng.root)}")
        raws[label] = raw
    result = compare(raws[label_a], raws[label_b], texts)
    result["date"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    result["machine"] = eng.machine().id
    out = os.path.join(eng.results_dir, "agreement", f"{label_a}__vs__{label_b}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    return result, out


def saved(eng):
    """The saved comparisons, newest first."""
    d = os.path.join(eng.results_dir, "agreement")
    out = []
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".json") and "__vs__" in f:
            try:
                out.append(json.load(open(os.path.join(d, f))))
            except (OSError, ValueError):
                pass
    return sorted(out, key=lambda r: r.get("date", ""), reverse=True)


def report(result):
    """The comparison as printable lines."""
    lines = [f"{result['a']}  vs  {result['b']}"]
    lp = result["logprobs"]
    if not all(lp):
        who = [x for x, has in zip((result["a"], result["b"]), lp) if not has]
        lines.append(f"  {', '.join(who)} reports no log-probabilities: top-1 agreement only")
    o = result["overall"]
    lines.append(f"  top-1 agreement {o['top1_agree']:.2%} over {o['positions']} positions"
                 + (f";  mean KL {o['kl_mean']:.4f} nats" if "kl_mean" in o else ""))
    for name, t in result["texts"].items():
        bits = [f"{name:8} agree {t['top1_agree']:.2%} ({t['positions']}, by {t['compared_by']})"]
        if "kl_mean" in t:
            bits.append(f"KL mean {t['kl_mean']:.4f} p95 {t['kl_p95']:.4f}")
        if "ppl_a" in t:
            bits.append(f"PPL {t['ppl_a']:.3f} vs {t['ppl_b']:.3f} ({t['nll_coverage']:.0%} of positions)")
        if "correct_top1_a" in t and "correct_top1_b" in t:
            bits.append(f"correct top-1 {t['correct_top1_a']:.1%} vs {t['correct_top1_b']:.1%}")
        if not t.get("same_tokenization", True):
            bits.append("TOKENIZATION DIFFERS: B's tokenizer split the text differently; B walked A's ids")
        lines.append("  " + ";  ".join(bits))
        fd = t.get("first_difference")
        if fd:
            lines.append(f"    first difference at token {fd['position']}: {fd['a']!r} vs {fd['b']!r}"
                         + (f"  after …{fd['context'][-40:]}" if fd.get("context") else ""))
    return lines
