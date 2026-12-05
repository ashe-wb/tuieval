"""What the built-in agent adapters (pi, omp, opencode) share: the macOS sandbox, the stats they report, telling a
server failure from a model failure, and running the harness while reading its JSON event stream.

Standard library only: the adapters run with tuieval's own Python, whatever the pack's Python is.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile

# provider errors that are the server's fault, not the model's (tuieval asks the task again)
SERVER_ERRORS = ("ECONNREFUSED", "ECONNRESET", "socket hang up", "fetch failed", "502", "503",
                 "Internal Server Error", "Service Unavailable", "Bad Gateway")
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")

# A tool call the harness could not use because of its format, not its content: the model and the harness
# disagree on how a call is written (chat template, tool-call parser, argument schema). Counted as parse_errors,
# apart from tool_errors, so an integration problem isn't read as a weak harness or model.
PARSE_ERROR_RE = re.compile(
    r"invalid (json|arguments|tool|input)|unknown tool|tool .{0,40}not found|no such tool|failed to parse|"
    r"could not parse|unexpected token|is not valid json|validation (failed|error)|does not match (the )?schema|"
    r"required property|missing required|expected (an? )?(object|string)", re.IGNORECASE)
# a tool call written as text instead of as a call: the server's parser didn't recognise the model's format
TOOL_MARKUP_RE = re.compile(r"<tool_call>|<function=|<\|tool_call|\[TOOL_CALLS\]|<invoke name=|\"tool_calls\"\s*:")


def new_stats(agent):
    return {"agent": agent, "turns": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": 0, "tool_errors": 0,
            "parse_errors": 0, "ran_tests": False, "stop": "", "final_message": ""}


def is_parse_error(message):
    return bool(PARSE_ERROR_RE.search(str(message or "")))


def has_tool_markup(text):
    return bool(TOOL_MARKUP_RE.search(str(text or "")))


def runs_tests(args):
    s = json.dumps(args) if not isinstance(args, str) else args
    return "pytest" in s or "unittest" in s


def short(v, n=140):
    v = " ".join(str(v).split())
    return v if len(v) <= n else v[:n - 1] + "…"


def save(stats):
    with open(os.environ["TUIEVAL_STATS_FILE"], "w") as f:
        json.dump(stats, f)


def say(line):
    print(line, flush=True)


def tool_version(exe, name):
    """'<name> <version>' from `<exe> --version`, or just the name."""
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30,
                             stdin=subprocess.DEVNULL).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return name
    v = out[0].strip() if out else ""
    for prefix in (name + "/", name + " v", name + " ", "v"):
        if v.lower().startswith(prefix):
            v = v[len(prefix):]
    return f"{name} {v}".strip()


def sandbox_profile(work, scratch, python_dirs, read_only=()):
    """A macOS sandbox (sandbox-exec) profile for the harness and everything it runs, so a model can't look up
    answers or leave notes for the next model:
      reads   nothing in your home folder, the temp folders or /Volumes, except the task's work folder, the
              adapter's own scratch folder (config, HOME, TMPDIR), the pack's Python and read_only (the harness's
              install when it lives in your home folder, and for "yours" runs your harness config)
      writes  only the work folder, the scratch folder and /dev
      escapes no Apple Events (Office, Terminal, System Events…), no LaunchServices (`open -a …`), no
              launchctl/at/crontab, no ssh to this Mac: each would run code outside the sandbox
    Everything else (the harness install, system libraries, the network to the model server) is allowed."""
    q = lambda p: json.dumps(os.path.realpath(p))   # SBPL strings use the same escapes as JSON
    home = os.path.realpath(os.path.expanduser("~"))
    hidden = [home, "/private/tmp", "/private/var/tmp", "/private/var/folders"]
    hidden += [p for p in ("/Volumes",) if os.path.isdir(p)]
    ok_rw = [work, scratch]
    rules = ["(version 1)", "(allow default)",
             "(deny file-read* " + " ".join(f"(subpath {q(p)})" for p in hidden) + ")",
             "(allow file-read* " + " ".join(f"(subpath {q(p)})" for p in ok_rw + list(python_dirs) + list(read_only))
             + ")",
             "(allow file-read-metadata)",     # stat() on parent folders, which path lookups need; no contents
             "(deny file-write* (require-not (require-any "
             + " ".join(f"(subpath {q(p)})" for p in ok_rw) + ' (subpath "/dev"))))',
             "(deny appleevent-send)",
             '(deny mach-lookup (global-name "com.apple.coreservices.launchservicesd")'
             ' (global-name "com.apple.coreservices.quarantine-resolver"))',
             '(deny process-exec (literal "/bin/launchctl") (literal "/usr/bin/at") (literal "/usr/bin/crontab")'
             ' (literal "/usr/bin/open") (literal "/usr/bin/ssh") (literal "/usr/bin/osascript")'
             ' (literal "/usr/bin/shortcuts") (literal "/usr/bin/automator"))',
             '(deny network-outbound (remote tcp "localhost:22"))']
    return "\n".join(rules)


def python_dirs():
    """Folders the pack's Python needs to read: its venv (first on PATH, put there by tuieval) and the base
    install the venv points at."""
    dirs = []
    first = (os.environ.get("PATH") or "").split(os.pathsep)[0]
    venv = os.path.dirname(first)
    cfg = os.path.join(venv, "pyvenv.cfg")
    if os.path.isfile(cfg):
        dirs.append(venv)
        for line in open(cfg):
            k, _, v = line.partition("=")
            if k.strip() == "home" and v.strip():
                dirs.append(os.path.dirname(os.path.realpath(v.strip())))   # …/bin -> the install
    return dirs


def install_root(exe):
    """Folders the sandbox must let a harness read when it is installed in your home folder (the sandbox hides
    home): for a node package, the folder holding its outermost node_modules (its sibling packages and the
    install's package.json), else the executable's folder; plus a bun or node runtime that lives in home."""
    real = os.path.realpath(shutil.which(exe) or exe)
    home = os.path.realpath(os.path.expanduser("~"))
    if not real.startswith(home + os.sep):
        return []
    marker = os.sep + "node_modules" + os.sep
    roots = [real.split(marker)[0] if marker in real else os.path.dirname(real)]
    for rt in ("bun", "node"):
        p = os.path.realpath(shutil.which(rt) or "")
        if p.startswith(home + os.sep):
            roots.append(os.path.dirname(os.path.dirname(p)))     # …/bin/bun -> the runtime's folder
    return roots


COPY_MAX = 4 << 20     # link_config copies files up to this size


def link_config(src, dest, skip, replace):
    """A scratch copy of a harness config folder for "yours" runs. Entries in skip (sessions, databases,
    backups: never shared) and replace (written fresh by the adapter) are left out; small files are copied (a
    harness locks and rewrites files such as auth.json in place), folders and large files are linked. The
    sandbox lets the harness read src but write only the scratch folder, so your real config can't be changed;
    the copies are deleted with the scratch folder."""
    os.makedirs(dest, mode=0o700, exist_ok=True)
    if not os.path.isdir(src):
        return
    for name in os.listdir(src):
        if name in replace or any(re.fullmatch(p, name) for p in skip):
            continue
        s, d = os.path.join(src, name), os.path.join(dest, name)
        if os.path.isfile(s) and os.path.getsize(s) <= COPY_MAX:
            shutil.copy2(s, d)
        else:
            os.symlink(s, d)


class Harness:
    """Runs a harness command (sandboxed unless TUIEVAL_NO_SANDBOX=1), yields its stdout lines parsed as JSON,
    and always stops it and its children at the end."""

    def __init__(self, name, cmd, env, stats, read_only=(), always_isolate=True):
        self.name, self.stats, self.always_isolate = name, stats, always_isolate
        self.tmp = tempfile.mkdtemp(prefix=f"{name}-adapter-")
        self.env = dict(env)
        self.cmd = list(cmd)
        self.read_only = list(read_only)
        self.sandbox = os.environ.get("TUIEVAL_NO_SANDBOX") != "1" and shutil.which("sandbox-exec")
        self.home = os.path.join(self.tmp, "home")
        os.makedirs(self.home)
        os.makedirs(os.path.join(self.tmp, "tmp"))
        self.proc = None

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def start(self):
        cmd, env = list(self.cmd), dict(self.env)
        env["PWD"] = os.getcwd()     # tuieval's own PWD is its workspace: a harness that chdirs to $PWD (opencode)
                                     # would leave the work folder (and the sandbox hides the workspace)
        if self.sandbox or self.always_isolate:     # pi keeps your HOME when unsandboxed, as it always has
            env.update(HOME=self.home, TMPDIR=self.path("tmp") + "/", ZDOTDIR=self.home)
        if self.sandbox:
            exe = shutil.which(cmd[0]) or cmd[0]
            read_only = self.read_only + install_root(cmd[0])
            cmd = ["sandbox-exec", "-p", sandbox_profile(os.getcwd(), self.tmp, python_dirs(), read_only), exe] + cmd[1:]
        self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, start_new_session=True)
        signal.signal(signal.SIGTERM, lambda *a: (self.stop(), save(self.stats), sys.exit(1)))

    def events(self):
        for raw in iter(self.proc.stdout.readline, b""):
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if isinstance(ev, dict):
                yield ev

    def stop(self):
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):   # already gone (macOS reports a reaped group as EPERM)
            pass

    def finish(self):
        """Stop the harness, print its stderr's tail, remove the scratch folder; returns the exit code."""
        self.stop()
        code = None
        if self.proc is not None:
            self.proc.wait()
            code = self.proc.returncode
            err = self.proc.stderr.read().decode("utf-8", "replace").strip()
            if err:
                say(f"{self.name} stderr: " + short(err, 600))
        shutil.rmtree(self.tmp, ignore_errors=True)
        return code


def end(stats, error, code, name):
    """Final bookkeeping shared by the adapters: a stop reason, and a server failure marked as one."""
    if not stats["stop"]:
        stats["stop"] = "error"
        error = error or f"{name} exited ({code})"
    if error and any(s in error for s in SERVER_ERRORS):
        stats["server_error"] = error     # the server failed, not the model: tuieval asks the task again
    save(stats)
