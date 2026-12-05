"""The built-in adapter for opencode (https://opencode.ai), for agent packs: runs `opencode run` on the model
tuieval serves.

    [agents.opencode-bare]    cmd = ["{tuieval_python}", "-m", "tuieval.adapters.opencode"]              (built in)
    [agents.opencode-yours]   cmd = ["{tuieval_python}", "-m", "tuieval.adapters.opencode", "--yours"]   (built in)

Bare (the default): opencode runs with a private server (--standalone, never your background service), scratch
HOME and XDG folders, and a config (OPENCODE_CONFIG) holding one provider, "tuieval", at TUIEVAL_BASE_URL, with
model and small_model (titles) both the served model, so no request goes to another model. The web, media and
question tools are off (websearch, webfetch, generate_image, generate_video, question): pi has no web tool, the
tasks are offline, and there is no one to answer a question. Its other tools stay as opencode ships them,
subagent included.

--yours: your ~/.config/opencode is linked in (agents, commands, plugins, AGENTS.md) except opencode.json and
service.json; opencode.json is yours with the provider, model and small_model replaced; your tool settings stay.

opencode has no turn limit of its own: the adapter counts steps (one model response each) and stops it at
TUIEVAL_MAX_TURNS. Tokens: input + cache reads, output + reasoning, per step. Work done by the subagent tool runs
in child sessions whose tokens opencode's run stream does not report: subagent_calls counts the calls, and their
tokens are NOT in the totals (a known undercount for opencode runs that delegate).
"""
import json
import os
import sys

from .common import (SAMPLING_KEYS, Harness, end, has_tool_markup, is_parse_error, link_config, new_stats,
                     runs_tests, save, short, tool_version)

OC_HOME = os.path.expanduser("~/.config/opencode")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
OFF_TOOLS = ("websearch", "webfetch", "generate_image", "generate_video", "question")
YOURS_SKIP = (r"service\.json", r".*\.bak.*", r"node_modules")


def variant(sampling):
    if sampling.get("enable_thinking") is False:
        return "off"
    effort = sampling.get("reasoning_effort")
    return effort if effort in EFFORTS else None


def config(sampling, model_id, yours):
    """opencode.json: the tuieval provider and model (yours: merged into your own config)."""
    ctx = int(os.environ.get("TUIEVAL_CONTEXT") or 32768)
    options = {k: sampling[k] for k in SAMPLING_KEYS if k in sampling}
    if "enable_thinking" in sampling:
        options["chat_template_kwargs"] = {"enable_thinking": bool(sampling["enable_thinking"])}
    variants = {e: {"reasoningEffort": e} for e in EFFORTS if e != "none"}
    variants["off"] = {"reasoningEffort": "none"}
    model = {"name": model_id, "tool_call": True, "reasoning": True, "attachment": False,
             "modalities": {"input": ["text"], "output": ["text"]},
             "limit": {"context": ctx, "output": min(int(sampling.get("max_tokens") or 16384), ctx)},
             "options": options, "variants": variants}
    provider = {"npm": "@ai-sdk/openai-compatible", "name": "tuieval",
                "options": {"baseURL": os.environ["TUIEVAL_BASE_URL"],
                            "apiKey": os.environ.get("TUIEVAL_API_KEY") or "none"},
                "models": {model_id: model}}
    cfg = {}
    if yours:
        try:
            cfg = json.load(open(os.path.join(OC_HOME, "opencode.json")))
        except (OSError, ValueError):
            cfg = {}
    cfg.update({"$schema": "https://opencode.ai/config.json", "model": f"tuieval/{model_id}",
                "small_model": f"tuieval/{model_id}", "autoupdate": False, "share": "disabled",
                "provider": {"tuieval": provider}})
    if not yours:
        cfg["tools"] = {t: False for t in OFF_TOOLS}
    return cfg


def build_command(model_id, sampling, prompt):
    v = variant(sampling)
    return ["opencode", "run", "--standalone", "--format", "json", "--auto",
            "--model", f"tuieval/{model_id}" + (f"#{v}" if v else ""), "--", prompt], v


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    yours = "--yours" in argv
    sampling = json.loads(os.environ.get("TUIEVAL_SAMPLING") or "{}")
    max_turns = int(os.environ.get("TUIEVAL_MAX_TURNS") or 40)
    prompt = open(os.environ["TUIEVAL_PROMPT_FILE"]).read()
    model_id = os.environ["TUIEVAL_MODEL_ID"]
    stats = new_stats(tool_version("opencode", "opencode") + (" + your config" if yours else ""))
    stats["subagent_calls"] = 0
    cmd, v = build_command(model_id, sampling, prompt)
    h = Harness("opencode", cmd, os.environ, stats, read_only=[OC_HOME] if yours else [])
    xdg = {k: h.path("xdg", k.split("_")[1].lower()) for k in
           ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME")}
    for d in xdg.values():
        os.makedirs(d)
    if yours:
        link_config(OC_HOME, os.path.join(xdg["XDG_CONFIG_HOME"], "opencode"), YOURS_SKIP, {"opencode.json"})
    cfg_path = h.path("opencode.json")
    with open(cfg_path, "w") as f:
        json.dump(config(sampling, model_id, yours), f, indent=1)
    h.env.update(xdg, OPENCODE_CONFIG=cfg_path, OPENCODE_DISABLE_AUTOUPDATE="1", OPENCODE_DISABLE_SHARE="1")
    print(f"$ {' '.join(cmd[:-1])} <task>   (variant {v or 'default'}, max {max_turns} turns, "
          f"sandbox {'on' if h.sandbox else 'OFF'}{', your config' if yours else ''})", flush=True)
    try:
        h.start()
    except OSError as e:
        h.finish()
        stats.update(stop="error", final_message=f"can't start opencode: {e}")
        save(stats)
        return 1
    error, text, calls_this_step = "", "", False
    try:
        for ev in h.events():
            kind, part = ev.get("type"), ev.get("part") or {}
            if kind == "step_start":
                text, calls_this_step = "", False
            elif kind == "text":
                text += part.get("text") or ""
            elif kind == "tool_use":
                calls_this_step = True
                stats["tool_calls"] += 1
                st = part.get("state") or {}
                args = st.get("input") or {}
                what = (args.get("command") or args.get("filePath") or args.get("path") or json.dumps(args)
                        if isinstance(args, dict) else args)
                if runs_tests(args):
                    stats["ran_tests"] = True
                tool = part.get("tool")
                if tool in ("subagent", "task"):
                    stats["subagent_calls"] += 1
                print(f"  {tool}: {short(what)}", flush=True)
                if st.get("status") == "error" and tool not in ("shell", "bash", "execute"):
                    stats["tool_errors"] += 1
                    msg = st.get("error") or st.get("output") or ""
                    if is_parse_error(msg):
                        stats["parse_errors"] += 1
                    print(f"  ! {tool} failed: {short(msg)}", flush=True)
            elif kind == "step_finish":
                tok = part.get("tokens") or {}
                cache = tok.get("cache") or {}
                stats["turns"] += 1
                out = (tok.get("output") or 0) + (tok.get("reasoning") or 0)
                stats["output_tokens"] += out
                stats["input_tokens"] += (tok.get("input") or 0) + (cache.get("read") or 0)
                t = text.strip()
                if t:
                    stats["final_message"] = t
                if not calls_this_step and has_tool_markup(t):
                    stats["parse_errors"] += 1
                reason = part.get("reason")
                print(f"turn {stats['turns']}: {out} tokens, {reason}" + (f": {short(t)}" if t else ""), flush=True)
                if reason in ("stop", "length", "end_turn"):
                    stats["stop"] = "done"
                elif reason == "error":
                    error = error or "the model's response ended with an error"
                if stats["turns"] >= max_turns and reason == "tool-calls":
                    stats["stop"] = "turn limit"
                    print(f"turn limit ({max_turns}) reached", flush=True)
                    break
            elif kind == "error":
                e = ev.get("error") or part.get("error") or ev
                error = str(e.get("data", {}).get("message") or e.get("message") or e) if isinstance(e, dict) else str(e)
                print(f"  [error: {short(error)}]", flush=True)
    finally:
        code = h.finish()
    if stats["stop"] == "done" and error:
        stats["stop"] = "error"
    end(stats, error, code, "opencode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
