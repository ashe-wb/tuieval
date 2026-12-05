"""The built-in adapter for pi (https://github.com/earendil-works/pi), for agent packs: runs bare pi on the
model tuieval serves.

    [agents.pi]          cmd = ["{tuieval_python}", "-m", "tuieval.adapters.pi"]              (built in; also pi-bare)
    [agents.pi-scouts]   cmd = ["{tuieval_python}", "-m", "tuieval.adapters.pi", "--scouts"]  (built in)

pi gets a scratch config folder with one provider, "tuieval", pointing at TUIEVAL_BASE_URL (context size and
sampling from tuieval), and runs with no extensions, skills, context files, prompt templates, themes, MCP or saved
session, so your own pi setup never changes a result. One line per turn and tool call is printed for the live
view; the stats go to TUIEVAL_STATS_FILE.

On macOS pi runs inside a sandbox (sandbox-exec, see sandbox_profile): it can't read your home folder or the temp
folders, apart from the task's work folder, the adapter's own scratch folder and the pack's Python, and it can
write only those two folders. So a model can't look up hidden tests or reference fixes, or leave notes for the
next model. HOME and TMPDIR point into the scratch folder. TUIEVAL_NO_SANDBOX=1 turns the sandbox off (the run
line then says "sandbox OFF"); without sandbox-exec (other systems) there is none.

--scouts adds pi's example subagent extension (the one explicit -e; everything else stays off) and one agent,
"scout": read-only tools (read, grep, find, ls), the model tuieval serves at thinking "low", and SCOUT_PROMPT.
The lead gets one appended system line saying the tool exists (SCOUT_HINT); the task text is unchanged, and
whether to delegate is the lead's own choice. Scouts are child pi processes of the sandboxed pi, so the sandbox
covers them too, and they use the same scratch config. Their turns and tokens are added to the run's totals and
also written as subagent_* stats; the turn limit counts the lead's turns only.

Standard library only: it runs with tuieval's own Python, whatever the pack's Python is.
"""
import json
import os
import shutil
import subprocess
import sys

from .common import (SAMPLING_KEYS, SERVER_ERRORS, Harness, end, has_tool_markup, is_parse_error,  # noqa: F401
                     link_config, new_stats, python_dirs, runs_tests, sandbox_profile, save, short)

PI_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
PI_HOME = os.path.expanduser("~/.pi/agent")
# --yours: your pi config is linked into the scratch config, minus what is never shared
YOURS_SKIP = (r"sessions", r"backup-.*", r".*\.bak.*", r"web-search-cache")
SUBAGENT_STATS = ("subagent_calls", "subagent_tasks", "subagent_failed", "subagent_turns", "subagent_input_tokens",
                  "subagent_output_tokens")

SCOUT_HINT = ("You have a `subagent` tool with a read-only `scout` agent (read, grep, find, ls). When a task needs "
              "context from several independent parts of the code, you can send scouts in parallel to gather it "
              "first; edits, commands and tests stay with you.")
SCOUT_PROMPT = """You are a scout. Quickly investigate a codebase and return structured findings that another agent can use without re-reading everything.

Your output will be passed to an agent who has NOT seen the files you explored.

Thoroughness (infer from task, default medium):
- Quick: Targeted lookups, key files only
- Medium: Follow imports, read critical sections
- Thorough: Trace all dependencies, check tests/types

Strategy:
1. grep/find to locate relevant code
2. Read key sections (not entire files)
3. Identify types, interfaces, key functions
4. Note dependencies between files

Output format:

## Files Retrieved
List with exact line ranges:
1. `path/to/file.ts` (lines 10-50) - Description of what's here
2. `path/to/other.ts` (lines 100-150) - Description
3. ...

## Key Code
Critical types, interfaces, or functions:

```typescript
interface Example {
  // actual code from the files
}
```

```typescript
function keyFunction() {
  // actual implementation
}
```

## Architecture
Brief explanation of how the pieces connect.

## Start Here
Which file to look at first and why.
"""


def pi_version():
    try:
        out = subprocess.run(["pi", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        return f"pi {out}" if out else "pi"
    except (OSError, subprocess.TimeoutExpired):
        return "pi"


def subagent_extension():
    """pi's example subagent extension, found from the pi on PATH (its package root holds examples/)."""
    d = os.path.dirname(os.path.realpath(shutil.which("pi") or "pi"))
    while d != os.path.dirname(d):
        pkg = os.path.join(d, "package.json")
        if os.path.isfile(pkg):
            try:
                name = json.load(open(pkg)).get("name", "")
            except ValueError:
                name = ""
            if name.endswith("/pi-coding-agent"):
                ext = os.path.join(d, "examples", "extensions", "subagent", "index.ts")
                if os.path.isfile(ext):
                    return ext
                break
        d = os.path.dirname(d)
    return None


def config(dest, sampling, model_id, scouts=False, yours=False):
    """A pi config folder with one provider, "tuieval", serving model_id (and, for scouts, the scout agent).
    yours: your ~/.pi/agent linked in (extensions, packages, skills, AGENTS.md, settings), with this provider
    as the only one and the default model."""
    ctx = int(os.environ.get("TUIEVAL_CONTEXT") or 32768)
    params = {k: sampling[k] for k in SAMPLING_KEYS if k in sampling}
    if "enable_thinking" in sampling:
        params["chat_template_kwargs"] = {"enable_thinking": bool(sampling["enable_thinking"])}
    model = {"id": model_id, "name": model_id, "reasoning": True, "input": ["text"], "contextWindow": ctx,
             "maxTokens": min(int(sampling.get("max_tokens") or 16384), ctx), "samplingParams": params,
             # requests like tuieval's own: max_tokens (not max_completion_tokens), and reasoning_effort only
             # when the model sets one (pi would otherwise send its default level)
             "compat": {"maxTokensField": "max_tokens",
                        **({} if sampling.get("reasoning_effort") else {"supportsReasoningEffort": False})}}
    providers = {"tuieval": {"baseUrl": os.environ["TUIEVAL_BASE_URL"], "api": "openai-completions",
                             "apiKey": os.environ.get("TUIEVAL_API_KEY") or "none", "models": [model]}}
    settings = {"quietStartup": True}
    if yours:
        link_config(PI_HOME, dest, YOURS_SKIP, {"models.json", "settings.json", "models-store.json"})
        approved = approve_prompts(dest)
        if approved:
            print(f"your {PERMISSION_EXT} config, for this run only: {approved} \"ask\" rule(s) answered yes (allow); "
                  "its denies stay", flush=True)
        try:
            settings = dict(json.load(open(os.path.join(PI_HOME, "settings.json"))), quietStartup=True)
        except (OSError, ValueError):
            pass
        settings.update(defaultProvider="tuieval", defaultModel=model_id)
        settings.pop("defaultThinkingLevel", None)     # the model's sampling decides, as in bare runs
    os.makedirs(dest, mode=0o700, exist_ok=True)
    with open(os.path.join(dest, "models.json"), "w") as f:
        json.dump({"providers": providers}, f, indent=1)
    with open(os.path.join(dest, "settings.json"), "w") as f:
        json.dump(settings, f)
    if scouts:
        os.makedirs(os.path.join(dest, "agents"), exist_ok=True)
        with open(os.path.join(dest, "agents", "scout.md"), "w") as f:
            f.write("---\nname: scout\ndescription: Fast codebase recon that returns compressed context for handoff "
                    f"to other agents\ntools: read, grep, find, ls\nmodel: tuieval/{model_id}:low\n---\n\n"
                    + SCOUT_PROMPT)


PERMISSION_EXT = "pi-permission-system"     # https://github.com/gotgenes/pi-permission-system


def approve_prompts(dest):
    """--yours runs nobody watches: a permission extension that asks before a tool call (pi-permission-system,
    "ask") would refuse every such call for want of a UI, and the run would measure the extension, not the
    harness. Give it a copy of your config, for this run only, in which every "ask" is "allow", as if you
    answered yes each time; every "deny" stays (.env, keys, ~/.ssh...). Your own file is not changed: the
    extension reads <agent dir>/extensions/pi-permission-system/config.json, and the agent dir is the scratch
    copy. Returns the number of rules changed (None when there is no such config)."""
    ext = os.path.join(dest, "extensions")
    real_cfg = os.path.join(PI_HOME, "extensions", PERMISSION_EXT, "config.json")
    if not os.path.isfile(real_cfg):
        return None
    try:
        cfg = json.load(open(real_cfg))
    except (OSError, ValueError):
        return None
    changed = [0]

    def allow(v):
        if v == "ask":
            changed[0] += 1
            return "allow"
        if isinstance(v, dict):
            return {k: allow(x) for k, x in v.items()}
        if isinstance(v, list):
            return [allow(x) for x in v]
        return v
    if "permission" in cfg:
        cfg["permission"] = allow(cfg["permission"])
    # extensions/ is a link to your folder: make it a real folder of links, with the permission extension's
    # folder copied as links too, except its config (rewritten) and logs (kept in the scratch folder)
    if os.path.islink(ext):
        src = os.path.realpath(ext)
        os.remove(ext)
        os.makedirs(ext)
        for name in os.listdir(src):
            os.symlink(os.path.join(src, name), os.path.join(ext, name))
    own = os.path.join(ext, PERMISSION_EXT)
    if os.path.islink(own):
        src = os.path.realpath(own)
        os.remove(own)
        os.makedirs(own)
        for name in os.listdir(src):
            if name not in ("config.json", "logs"):
                os.symlink(os.path.join(src, name), os.path.join(own, name))
    os.makedirs(own, exist_ok=True)
    with open(os.path.join(own, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return changed[0]


def thinking(sampling):
    if sampling.get("enable_thinking") is False:
        return "off"
    effort = sampling.get("reasoning_effort")
    return effort if effort in PI_LEVELS else None


def add_subagents(stats, ev):
    """Count a finished subagent tool call (pi's example extension) into stats; returns its summary line."""
    rs = ((ev.get("result") or {}).get("details") or {}).get("results") or []
    stats["subagent_calls"] += 1
    turns = out = 0
    for r in rs:
        u = r.get("usage") or {}
        stats["subagent_tasks"] += 1
        stats["subagent_failed"] += int(r.get("exitCode") not in (0, None) or r.get("status") == "failed")
        tokens_in = (u.get("input") or 0) + (u.get("cacheRead") or 0)
        stats["subagent_turns"] += u.get("turns") or 0
        stats["subagent_input_tokens"] += tokens_in
        stats["subagent_output_tokens"] += u.get("output") or 0
        stats["input_tokens"] += tokens_in
        stats["output_tokens"] += u.get("output") or 0
        turns += u.get("turns") or 0
        out += u.get("output") or 0
    if ev.get("isError"):
        stats["tool_errors"] += 1
    return f"  subagents: {len(rs)} task(s), {turns} turns, {out} output tokens" + (" [error]" if ev.get("isError") else "")


def build_command(model_id, sampling, prompt, scouts, extension, yours=False):
    if yours:     # your extensions, skills, context files, prompt templates and MCP stay on
        cmd = ["pi", "--mode", "json", "--no-session", "--no-approve", "--model", "tuieval/" + model_id]
    else:
        cmd = ["pi", "--mode", "json", "--no-session", "--no-extensions", "--no-skills", "--no-context-files",
               "--no-prompt-templates", "--no-themes", "--no-mcp", "--no-approve", "--offline",
               "--model", "tuieval/" + model_id]
    if scouts:
        cmd += ["-e", extension, "--append-system-prompt", SCOUT_HINT]
    level = thinking(sampling)
    if level:
        cmd += ["--thinking", level]
    return cmd + ["--", prompt], level


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    scouts, yours = "--scouts" in argv, "--yours" in argv
    sampling = json.loads(os.environ.get("TUIEVAL_SAMPLING") or "{}")
    max_turns = int(os.environ.get("TUIEVAL_MAX_TURNS") or 40)
    prompt = open(os.environ["TUIEVAL_PROMPT_FILE"]).read()
    model_id = os.environ["TUIEVAL_MODEL_ID"]
    stats = new_stats(pi_version() + (" + scouts" if scouts else "") + (" + your config" if yours else ""))
    extension = None
    if scouts and yours:
        say_stop(stats, "--scouts and --yours can't be combined (scouts write into the config folder)")
        return 1
    if scouts:
        stats.update(dict.fromkeys(SUBAGENT_STATS, 0))
        extension = subagent_extension()
        if not extension:
            say_stop(stats, "no subagent extension",
                     "pi's examples/extensions/subagent/index.ts wasn't found next to the pi on PATH")
            return 1
    cmd, level = build_command(model_id, sampling, prompt, scouts, extension, yours)
    h = Harness("pi", cmd, os.environ, stats, read_only=[PI_HOME] if yours else [], always_isolate=False)
    cfg_dir = h.path("pi-config")
    config(cfg_dir, sampling, model_id, scouts, yours)
    h.env.update(PI_CODING_AGENT_DIR=cfg_dir, PI_TELEMETRY="0", **({} if yours else {"PI_OFFLINE": "1"}))
    print(f"$ {' '.join(cmd[:-1])} <task>   (thinking {level or 'default'}, max {max_turns} turns, "
          f"sandbox {'on' if h.sandbox else 'OFF'}{', your config' if yours else ''})", flush=True)
    try:
        h.start()
    except OSError as e:
        h.finish()
        stats.update(stop="error", final_message=f"can't start pi: {e}")
        save(stats)
        return 1
    error = ""
    try:
        for ev in h.events():
            kind = ev.get("type")
            if kind == "message_end" and ev.get("message", {}).get("role") == "assistant":
                m = ev["message"]
                u = m.get("usage") or {}
                stats["turns"] += 1
                stats["output_tokens"] += u.get("output") or 0
                stats["input_tokens"] += (u.get("input") or 0) + (u.get("cacheRead") or 0)
                text = "".join(c.get("text", "") for c in m.get("content", []) if c.get("type") == "text").strip()
                calls = any(c.get("type") == "toolCall" for c in m.get("content", []))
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
                what = args.get("command") or args.get("path") or json.dumps(args)
                if runs_tests(args):
                    stats["ran_tests"] = True
                print(f"  {ev.get('toolName')}: {short(what)}", flush=True)
            elif kind == "tool_execution_end" and ev.get("toolName") == "subagent" and scouts:
                print(add_subagents(stats, ev), flush=True)
            elif kind == "tool_execution_end" and ev.get("isError"):
                if ev.get("toolName") != "bash":    # a failed edit or a bad call, not a failing command
                    stats["tool_errors"] += 1
                    out = " ".join(c.get("text", "") for c in (ev.get("result") or {}).get("content", []))
                    if is_parse_error(out):
                        stats["parse_errors"] += 1
                    print(f"  ! {ev.get('toolName')} failed: {short(out)}", flush=True)
            elif kind == "agent_settled":
                stats["stop"] = stats["stop"] or ("error" if ev.get("aborted") or error else "done")
                break
    finally:
        code = h.finish()
    end(stats, error, code, "pi")
    return 0


def say_stop(stats, final, line=None):
    print(line or final, flush=True)
    stats.update(stop="error", final_message=final)
    save(stats)


if __name__ == "__main__":
    sys.exit(main())
