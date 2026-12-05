"""The built-in adapter for omp (oh-my-pi, https://github.com/can1357/oh-my-pi), for agent packs: runs omp in
print mode on the model tuieval serves.

    [agents.omp-bare]    cmd = ["{tuieval_python}", "-m", "tuieval.adapters.omp"]              (built in)
    [agents.omp-yours]   cmd = ["{tuieval_python}", "-m", "tuieval.adapters.omp", "--yours"]   (built in)

Bare (the default): omp gets a scratch agent folder (PI_CODING_AGENT_DIR) holding one provider, "tuieval", at
TUIEVAL_BASE_URL, and every model role (default, smol, slow, plan) pinned to the served model, so no request goes
to another model. It runs with no extensions, skills, rules, context files, LSP, title generation or saved
session, and without the web_search tool (pi has no web tool; the tasks are offline). Its other tools stay as
omp ships them, task (subagents) included: they are part of what omp is.

--yours: your ~/.omp/agent is linked into the scratch folder (extensions, settings, skills) except sessions and
databases, models.yml is replaced by the tuieval provider and every role in config.yml is pinned to it; omp's
discovery stays on. The sandbox lets omp read your config but write only the scratch folder.

Subagent work (the task tool) is counted in the run's tokens and as subagent_* stats; the turn limit counts the
lead's turns. The sandbox is the pi adapter's (see common.sandbox_profile); omp lives in ~/.bun, which the
sandbox lets it read.
"""
import json
import os
import sys

from .common import (SAMPLING_KEYS, Harness, end, has_tool_markup, is_parse_error, link_config, new_stats,
                     runs_tests, save, short, tool_version)

OMP_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
OMP_HOME = os.path.expanduser("~/.omp/agent")
ROLES = ("default", "smol", "slow", "plan")
# omp's built-in tools minus web_search (checked against omp 19.3.0's request on 2026-12-04)
BARE_TOOLS = "read,bash,edit,eval,glob,grep,task,wait,todo,write"
YOURS_SKIP = (r"sessions", r".*\.db", r".*\.db-(shm|wal)", r".*\.lock", r"blobs", r"cache", r"predict",
              r"terminal-sessions", r".*\.bak.*", r"logs")
SUBAGENT_STATS = ("subagent_calls", "subagent_tasks", "subagent_failed", "subagent_turns", "subagent_input_tokens",
                  "subagent_output_tokens")


def level(sampling):
    if sampling.get("enable_thinking") is False:
        return "off"
    effort = sampling.get("reasoning_effort")
    return effort if effort in OMP_LEVELS else None


def models_yml(sampling, model_id):
    """omp's models.yml (JSON is valid YAML) with the one tuieval provider."""
    ctx = int(os.environ.get("TUIEVAL_CONTEXT") or 32768)
    extra = {k: sampling[k] for k in SAMPLING_KEYS if k in sampling}
    if "enable_thinking" in sampling:
        extra["chat_template_kwargs"] = {"enable_thinking": bool(sampling["enable_thinking"])}
    compat = {"maxTokensField": "max_tokens", **({"extraBody": extra} if extra else {}),
              **({} if sampling.get("reasoning_effort") else {"supportsReasoningEffort": False})}
    model = {"id": model_id, "name": model_id, "reasoning": True, "input": ["text"], "contextWindow": ctx,
             "maxTokens": min(int(sampling.get("max_tokens") or 16384), ctx), "compat": compat}
    key = os.environ.get("TUIEVAL_API_KEY")
    provider = {"baseUrl": os.environ["TUIEVAL_BASE_URL"], "api": "openai-completions",
                **({"apiKey": key} if key else {"auth": "none"}), "models": [model]}
    return {"providers": {"tuieval": provider}}


def config_yml(model_id, yours):
    """config.yml: your settings for --yours (as JSON, valid YAML) with every role pinned to the tuieval model."""
    roles = {r: f"tuieval/{model_id}" for r in ROLES}
    if not yours:
        return {"modelRoles": roles}
    text = ""
    try:
        text = open(os.path.join(OMP_HOME, "config.yml")).read()
    except OSError:
        pass
    # Replace the modelRoles block of your YAML without a YAML parser (standard library only): drop it and
    # append ours. modelRoles is a top-level mapping in omp's config.yml.
    out, skipping = [], False
    for line in text.splitlines():
        if line.startswith("modelRoles:"):
            skipping = True
            continue
        if skipping and (line.startswith((" ", "\t")) or not line.strip()):
            continue
        skipping = False
        out.append(line)
    return "\n".join(out + ["modelRoles:"] + [f"  {r}: tuieval/{model_id}" for r in ROLES]) + "\n"


def write_config(dest, sampling, model_id, yours):
    if yours:
        link_config(OMP_HOME, dest, YOURS_SKIP, {"models.yml", "config.yml", "models.json"})
    os.makedirs(dest, mode=0o700, exist_ok=True)
    with open(os.path.join(dest, "models.yml"), "w") as f:
        json.dump(models_yml(sampling, model_id), f, indent=1)
    cfg = config_yml(model_id, yours)
    with open(os.path.join(dest, "config.yml"), "w") as f:
        f.write(cfg if isinstance(cfg, str) else json.dumps(cfg, indent=1))


def build_command(model_id, sampling, prompt, yours):
    cmd = ["omp", "-p", "--mode", "json", "--no-session", "--auto-approve", "--model", f"tuieval/{model_id}"]
    cmd += [f"--{r}=tuieval/{model_id}" for r in ("smol", "slow", "plan")]
    if not yours:
        cmd += ["--no-extensions", "--no-skills", "--no-rules", "--no-context-files", "--no-lsp", "--no-title",
                "--offline", "--tools", BARE_TOOLS]
    lv = level(sampling)
    if lv:
        cmd += ["--thinking", lv]
    return cmd + ["--", prompt], lv


def add_subagents(stats, ev):
    """Count a finished task-tool call (omp's subagents) into stats; returns its summary line."""
    d = (ev.get("result") or {}).get("details") or {}
    u = d.get("usage") or {}
    rs = d.get("results") or []
    stats["subagent_calls"] += 1
    stats["subagent_tasks"] += len(rs)
    stats["subagent_failed"] += sum(1 for r in rs if isinstance(r, dict) and (r.get("error") or r.get("exitCode")))
    tokens_in = (u.get("input") or 0) + (u.get("cacheRead") or 0)
    out = u.get("output") or 0
    stats["subagent_input_tokens"] += tokens_in
    stats["subagent_output_tokens"] += out
    stats["input_tokens"] += tokens_in
    stats["output_tokens"] += out
    return f"  subagents: {len(rs)} task(s), {out} output tokens" + (" [error]" if ev.get("isError") else "")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    yours = "--yours" in argv
    sampling = json.loads(os.environ.get("TUIEVAL_SAMPLING") or "{}")
    max_turns = int(os.environ.get("TUIEVAL_MAX_TURNS") or 40)
    prompt = open(os.environ["TUIEVAL_PROMPT_FILE"]).read()
    model_id = os.environ["TUIEVAL_MODEL_ID"]
    stats = new_stats(tool_version("omp", "omp") + (" + your config" if yours else ""))
    stats.update(dict.fromkeys(SUBAGENT_STATS, 0))
    cmd, lv = build_command(model_id, sampling, prompt, yours)
    h = Harness("omp", cmd, os.environ, stats, read_only=[OMP_HOME] if yours else [])
    cfg_dir = h.path("omp-agent")
    write_config(cfg_dir, sampling, model_id, yours)
    h.env.update(PI_CODING_AGENT_DIR=cfg_dir, PI_TELEMETRY="0")
    print(f"$ {' '.join(cmd[:-1])} <task>   (thinking {lv or 'default'}, max {max_turns} turns, "
          f"sandbox {'on' if h.sandbox else 'OFF'}{', your config' if yours else ''})", flush=True)
    try:
        h.start()
    except OSError as e:
        h.finish()
        stats.update(stop="error", final_message=f"can't start omp: {e}")
        save(stats)
        return 1
    error = ""
    try:
        for ev in h.events():
            kind = ev.get("type")
            if kind == "message_end" and (ev.get("message") or {}).get("role") == "assistant":
                m = ev["message"]
                u = m.get("usage") or {}
                stats["turns"] += 1
                stats["output_tokens"] += u.get("output") or 0
                stats["input_tokens"] += (u.get("input") or 0) + (u.get("cacheRead") or 0)
                content = m.get("content") or []
                text = "".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
                calls = any(c.get("type") == "toolCall" for c in content)
                if text:
                    stats["final_message"] = text
                if not calls and has_tool_markup(text):
                    stats["parse_errors"] += 1
                if m.get("errorMessage"):
                    error = str(m["errorMessage"])
                print(f"turn {stats['turns']}: {u.get('output') or 0} tokens, {m.get('stopReason')}"
                      + (f": {short(text)}" if text else "") + (f" [error: {short(error)}]" if error else ""),
                      flush=True)
                if stats["turns"] >= max_turns and m.get("stopReason") == "toolUse":
                    stats["stop"] = "turn limit"
                    print(f"turn limit ({max_turns}) reached", flush=True)
                    break
            elif kind == "auto_retry_start":     # the harness retries a failed response on its own
                stats["retries"] = stats.get("retries", 0) + 1
                msg = str(ev.get("errorMessage") or "")
                if is_parse_error(msg):
                    stats["parse_errors"] += 1
                print(f"  ! retry {ev.get('attempt', '')}: {short(msg)}", flush=True)
            elif kind == "tool_execution_start":
                stats["tool_calls"] += 1
                args = ev.get("args") or {}
                what = (args.get("command") or args.get("path") or json.dumps(args)) if isinstance(args, dict) else args
                if runs_tests(args):
                    stats["ran_tests"] = True
                print(f"  {ev.get('toolName')}: {short(what)}", flush=True)
            elif kind == "tool_execution_end" and ev.get("toolName") == "task":
                print(add_subagents(stats, ev), flush=True)
                if ev.get("isError"):
                    stats["tool_errors"] += 1
            elif kind == "tool_execution_end" and ev.get("isError"):
                if ev.get("toolName") not in ("bash", "eval"):   # a failed edit or a bad call, not a failing command
                    stats["tool_errors"] += 1
                    out = " ".join(c.get("text", "") for c in (ev.get("result") or {}).get("content", [])
                                   if isinstance(c, dict))
                    if is_parse_error(out):
                        stats["parse_errors"] += 1
                    print(f"  ! {ev.get('toolName')} failed: {short(out)}", flush=True)
            elif kind == "agent_end" and ev.get("isTerminal", True):
                stats["stop"] = stats["stop"] or ("error" if error else "done")
                break
    finally:
        code = h.finish()
    end(stats, error, code, "omp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
