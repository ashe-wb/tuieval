"""Terminal UI for the evals: pick eval types and models, then watch the run live.

    tuieval            (in a workspace folder; see tuieval init)

Setup screen:  space toggles, s starts, a adds a model, m scans for new models, r shows results, q quits.
               t tunes the ticked models' server speed flags for this machine.
               Type in the filter box to narrow the models by label or tag.
               x hides/unhides the highlighted model (results kept; 'Show hidden' lists them).
Run screen:    live reasoning and answer, per-test ✓/✗, TTFT and tokens/s, progress and ETA.
               k skips the current model, c cancels everything, f pauses auto-scroll.
               r shows results at any time (also mid-run); n starts a new run when it ends.
               Enter on a Recent results row shows that answer in full.
Results:       opens on the PTA index (parsimony, time and accuracy per model, as bars). Per
               question compares each model's tokens and seconds on the same question. ctrl+r
               reloads (it also reloads when a run's pack finishes). Enter on a Failures row or a
               Per question cell shows the answer: grading and checks, reasoning, answer, question.
Answer detail: [ and ] step to the previous/next answer; esc/q close.
Anywhere:      esc/q go back (q quits only on Setup), ctrl+q quits, w lists this session's runs and
               tunes. Leaving a live run or tune keeps it going; the header shows its progress.
"""
import argparse
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time

from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import (Button, Checkbox, Collapsible, DataTable, Footer, Header, Input, Label, Log, OptionList,
                             ProgressBar, RadioButton, RadioSet, Select, SelectionList, Static, TabbedContent,
                             TabPane, TextArea)
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

import yaml
from rich.cells import cell_len
from rich.text import Text

from . import compare
from . import dates
from . import engine
from . import verdict

NO_PACKS = [
    "[yellow]No packs yet.[/yellow] A pack is a folder of your own questions.",
    "[dim]In a terminal:[/dim]  tuieval new-pack my-first-pack",
    "[dim]Edit[/dim] packs/my-first-pack/tests.yaml",
    "[dim]Check it:[/dim]  tuieval selftest",
    "[dim]Then open tuieval again. Guide: docs/writing-packs.md[/dim]",
]

VERDICT_STYLE = {"PASS": "bold green", "FAIL": "bold red", "INCONCLUSIVE": "yellow", "NO DATA": "dim"}


def model_verdicts(e):
    """{label: [(use case, status, when)]} in pack order: each use case's verdict from current
    results (when = None) or, failing that, the last recorded one (when = its date)."""
    current = verdict.readiness(e)
    last = verdict.latest(verdict.load_history(e))
    groups = use_case_order(e)
    out = {}
    for m in e.cfg["models"]:
        label, rows = m["label"], []
        now = current.get(label, {})
        for g in groups + sorted({g for (l, g) in last if l == label} - set(groups)):
            if g in now and now[g][0].status != "NO DATA":
                rows.append((g, now[g][0].status, None))
            elif (label, g) in last:
                rows.append((g, last[label, g]["status"], last[label, g]["time"][:10]))
        out[label] = rows
    return out


VERDICT_MARK = {"PASS": "✓", "FAIL": "✗", "INCONCLUSIVE": "?"}


def use_case_order(e):
    """Every use case, section by section in pack order (see verdict.sections)."""
    return [u for _, ucs in verdict.sections(e.packs) for u in ucs]


def section_starts(e):
    """The use cases that open a section after the first: the model list puts a divider before each."""
    return {ucs[0] for _, ucs in verdict.sections(e.packs)[1:]}


def group_codes(e):
    """{use case: short code}: its first letter, or its words' initials, or more letters, whichever
    is the shortest that keeps every code unique (Coding -> C; Demo answer, Demo code -> DA, DC)."""
    groups = use_case_order(e)

    def initials(g, extra=0):
        words = g.split() or [g]
        return ("".join(w[0] for w in words[:-1]) + words[-1][:1 + extra]).upper()
    for code in (lambda g: g[:1].upper(), initials, lambda g: g[:2].upper(), lambda g: initials(g, 1),
                 lambda g: g[:3].upper(), lambda g: initials(g, 2)):
        codes = {g: code(g) for g in groups}
        if len(set(codes.values())) == len(codes):
            return codes
    return {g: f"{g[:1].upper()}{i + 1}" for i, g in enumerate(groups)}


def verdict_codes(rows, codes, starts=()):
    """Compact markup, e.g. C✗ D? │ T✓ (colour = verdict, dim = from earlier results), one fixed
    column per use case so rows line up; blank where a use case has no verdict. starts: use cases that
    open a section (a divider goes before each)."""
    by_group = {g: (status, when) for g, status, when in rows}
    out = []
    for g in list(codes) + [g for g in by_group if g not in codes]:
        if g in starts and out:
            out.append("│")
        code = codes.get(g, g[:1].upper())
        if g not in by_group:
            out.append(" " * (len(code) + 1))
            continue
        status, when = by_group[g]
        text = f"{code}{VERDICT_MARK.get(status, '·')}"
        out.append(f"[dim]{text}[/dim]" if when else f"[{VERDICT_STYLE.get(status, 'dim')}]{text}[/]")
    return " ".join(out)


def verdict_rank(rows):
    """Sort key: more passes first, then fewer failures (untested models sit above failing ones)."""
    statuses = [s for _, s, _ in rows]
    return -statuses.count("PASS"), statuses.count("FAIL")


def short_note(note, width=60):
    """A job note for the queue table: a server that never started says so briefly (the notice has the
    detail), and long notes end in … rather than mid-word."""
    if " while loading" in note and note.startswith("server exited"):
        note = "didn't start: " + note.split(" while loading", 1)[1].lstrip(": ") or "didn't start"
    return note if len(note) <= width else note[:width - 1].rsplit(" ", 1)[0] + "…"


def quant_text(ep):
    """A pinned endpoint's quantization, as the provider declares it."""
    q = (ep or {}).get("quantization")
    return "quantization undeclared by provider" if q in (None, "unknown") else q


def serving_badge(e, m, newcomer=False):
    """One-line markup: how the model fits and is tuned on this machine; for a hosted model, the
    provider endpoint and quantization its answers come from. newcomer (nothing has run yet): only
    what stops a run (doesn't fit), not context sizes and tuning."""
    try:
        ep = e.endpoint(m)
        if ep:
            return f"  [magenta]{quant_text(ep)}[/magenta] [dim]via {ep['tag']}[/dim]"
        sv = e.serving(m)
    except Exception:
        return ""
    if sv.perf_source == "n/a":
        return ""
    if not sv.fits:
        return "  [bold red]doesn't fit here[/bold red]"
    if newcomer:
        return ""
    ctx = f"{sv.ctx // 1024}k" if sv.ctx else ""
    src = {"tuned": "[green]tuned[/green]", "seeded": "[green]hand-tuned[/green]",
           "untuned": "[yellow]untuned[/yellow]"}.get(sv.perf_source, "[yellow]retune[/yellow]")
    return f"  [dim]{ctx}[/dim] {src}"


LAT_STYLE = {"OK": "green", "TOO SLOW": "bold red", "DOESN'T FIT": "bold red", "NO DATA": "dim"}


def latency_cell(x):
    if x is None:
        return "[dim]-[/dim]"
    if x.status in ("NO DATA", "DOESN'T FIT"):
        return f"[{LAT_STYLE[x.status]}]{x.status.lower()}[/]"
    return f"[{LAT_STYLE[x.status]}]{x.status} {x.p90_s:.0f}s[/] [dim]{x.kind}[/dim]"


DIFF_STYLE = {"easy": "green", "medium": "yellow", "hard": "bold red", "unrated": "dim"}


def diff_badge(level):
    return f"[{DIFF_STYLE.get(level, 'dim')}]{level.upper() if level != 'unrated' else 'unrated'}[/]"


STATUS_STYLE = {"waiting": "dim", "loading": "yellow", "running": "bold cyan", "done": "green",
                "failed": "bold red", "skipped": "dim"}


def fmt_secs(secs):
    secs = int(secs)
    if secs >= 3600:
        return f"{secs // 3600}h{secs % 3600 // 60:02d}m"
    return f"{secs // 60}m{secs % 60:02d}s" if secs >= 60 else f"{secs}s"


# -- sorting Results tables by a click on a column name
SORT_ARROWS = (" ▲", " ▼")
SORT_RANKS = {"EASY": 1, "MEDIUM": 2, "HARD": 3, "FAIL": 1, "INCONCLUSIVE": 2, "PASS": 3,
              "DOESN'T FIT": float("inf")}


class SortCell(Text):
    """A table cell that sorts by its `sort_value` instead of what it shows."""


def sort_cell(markup, value):
    t = Text.from_markup(markup)
    cell = SortCell(t.plain, spans=t.spans)
    cell.sort_value = value
    return cell


def _sort_number(tok):
    """1,234 · 3.1k · 2.4× · 12/20 · 4m10s · 1h02m · 12.5s as a number, else None."""
    tok = tok.rstrip("★×%").replace(",", "")
    if m := re.fullmatch(r"(\d+)/(\d+)", tok):    # answers right: the share, then the count
        a, b = int(m[1]), int(m[2])
        return (a / b if b else 0) + a * 1e-9
    if (m := re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", tok)) and any(m.groups()):
        h, mi, s = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0)
    if m := re.fullmatch(r"(-?\d+(?:\.\d+)?)(k?)", tok):
        return float(m[1]) * (1000 if m[2] else 1)
    return None


def sort_value(cell):
    """What a Results cell sorts by: the number it shows, a rank for levels and verdicts, else its
    text; None (always last) for an empty cell."""
    if isinstance(cell, SortCell):
        return cell.sort_value
    plain = (cell.plain if isinstance(cell, Text) else Text.from_markup(str(cell)).plain).strip()
    if plain.lower() in ("", "-", "no data", "unrated"):
        return None
    if plain.upper() in SORT_RANKS:
        return SORT_RANKS[plain.upper()]
    first = re.sub(r"^(OK|TOO SLOW) ", "", plain).split()[0]   # latency: by its p90 seconds
    n = _sort_number(first)
    return plain.casefold() if n is None else n


class _Desc:
    """Reverses the order of what it wraps (so empty cells stay last when sorting descending)."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return self.v == other.v

    def __lt__(self, other):
        return other.v < self.v


def sort_key(cell, reverse=False):
    v = sort_value(cell)
    if v is None:
        return (1,)
    return (0, isinstance(v, str), _Desc(v) if reverse else v)


def column_name(label):
    """A column's label without the sort arrow."""
    text = label.plain if isinstance(label, Text) else str(label)
    return next((text[:-len(a)] for a in SORT_ARROWS if text.endswith(a)), text)


class StreamView(TextArea):
    """Read-only, word-wrapped text that grows as tokens stream in. Scroll it with the mouse; it follows
    new text only while scrolled to the bottom."""

    can_focus = False

    MAX_CHARS = 200_000  # keep very long reasoning responsive: drop the oldest text

    def __init__(self, **kw):
        super().__init__(read_only=True, soft_wrap=True, show_cursor=False, max_checkpoints=1, **kw)
        self.trim_pending = False

    def append(self, text, follow=True):
        # Follow only when already at the bottom: scrolled up to read, the view stays put.
        follow = follow and self.scroll_y >= self.max_scroll_y - 1
        self.insert(text, self.document.end)
        if len(self.text) > self.MAX_CHARS:
            if follow:
                self.trim()
            elif not self.trim_pending:   # once the new text is laid out, so the place is measured right
                self.trim_pending = True
                self.call_after_refresh(self.trim)
        if follow:
            self.scroll_end(animate=False)

    def trim(self):
        """Drop the oldest text, keeping the view the same distance from the end (the text that's left)."""
        self.trim_pending = False
        from_end = self.max_scroll_y - self.scroll_y
        self.load_text("…" + self.text[-self.MAX_CHARS // 2:])
        self.call_after_refresh(lambda: self.scroll_to(y=max(0, self.max_scroll_y - from_end), animate=False))


CLIPBOARD_TOOLS = (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"],
                   ["clip"])


def copy_text(app, text):
    """Put text on the system clipboard with the first tool here that takes it (pbcopy, wl-copy, xclip, xsel,
    clip). Without one, the terminal is asked to (OSC 52), which not every terminal allows. True if a tool did."""
    for cmd in CLIPBOARD_TOOLS:
        if not shutil.which(cmd[0]):
            continue
        try:
            subprocess.run(cmd, input=text.encode("utf-16" if cmd[0] == "clip" else "utf-8"),
                           capture_output=True, check=True, timeout=10)
            return True
        except (OSError, subprocess.SubprocessError):
            continue      # e.g. xclip without a display: try the next
    app.copy_to_clipboard(text)
    return False


def notify_copied(app, what, text, note=""):
    if not text:
        app.notify(f"No {what} to copy.", severity="warning")
    elif copy_text(app, text):
        app.notify(f"Copied {what}{note}: {len(text):,} chars.")
    else:
        app.notify(f"Sent {what}{note} ({len(text):,} chars) to the terminal's clipboard. If nothing pastes, "
                   "the terminal doesn't allow it: install a clipboard tool (wl-copy, xclip or xsel).",
                   severity="warning", timeout=10)


# ------------------------------------------------------------------ answer detail
def answer_entry(row):
    """An answer for AnswerScreen from a compare row (None when the row has no stored answer)."""
    if not row.get("raw"):
        return None
    return {"model": row["model"], "pack": row["suite"], "record": row["raw"], "partial": row.get("partial", False),
            "pack_fp": row.get("pack_fp")}


def read_log_sections(path):
    """(reasoning, answer) from a logs/live/ request file, or None if unreadable."""
    try:
        with open(path, errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    head, sep, rest = text.partition("\n\n=== REASONING ===\n")
    if not sep:
        _, sep, transcript = text.partition("\n=== AGENT OUTPUT ===\n")   # an agent pack's task
        return (transcript, "") if sep else None
    reasoning, sep, answer = rest.partition("\n\n=== ANSWER ===\n")
    return reasoning, answer if sep else ""


def agent_checks(test):
    """The test files that grade an agent pack's task, for What's checked."""
    out = []
    for title, folder in (("VISIBLE TESTS (the originals, whatever the agent did to them)",
                           os.path.join(test["task_dir"], "repo", test.get("visible_tests", "tests"))),
                          ("HIDDEN TESTS (the agent never sees them)", os.path.join(test["task_dir"], "hidden"))):
        for dirpath, dirnames, files in os.walk(folder):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for fn in sorted(f for f in files if f.endswith(".py")):
                try:
                    with open(os.path.join(dirpath, fn), errors="replace") as f:
                        out.append(f"=== {title}: {os.path.relpath(os.path.join(dirpath, fn), folder)} ===\n"
                                   + f.read())
                except OSError:
                    pass
    return "\n".join(out) or "(no test files found)"


def find_reasoning(e, entry):
    """(reasoning text, log file name) for an answer, or (None, why). Newer results name their log
    file; for older ones the log is found by model, pack and test, and matched on the answer text."""
    live = os.path.join(e.log_dir, "live")
    rec = entry["record"]
    if rec.get("log"):
        got = read_log_sections(os.path.join(live, rec["log"]))
        if got:
            return got[0], rec["log"]
        return None, f"its log file logs/live/{rec['log']} is gone"
    pattern = glob.escape(f"_{entry['model']}_{entry['pack']}_{rec['test'][:40]}") + ".txt"
    names = sorted((os.path.basename(p) for p in glob.glob(os.path.join(glob.escape(live), "*" + pattern))),
                   reverse=True)
    answer = rec.get("answer") or ""
    for name in names[:300]:
        got = read_log_sections(os.path.join(live, name))
        if got and got[1].startswith(answer + "\n"):
            return got[0], name
    return None, "no log file in logs/live/ matches this answer"


def check_lines(rec, test):
    """Markup lines for a code test's checks: from the result when it names them, otherwise
    rebuilt from the test's check names and the grading reason (older results)."""
    if rec.get("checks"):
        return [f"[green]✓[/green] {k}" if v is None else f"[red]✗ {k}[/red]  {rich_escape(str(v))}"
                for k, v in rec["checks"].items()]
    if not test or test.get("grader") != "code" or not test.get("hidden_tests"):
        return []
    from .graders import code as code_grader
    names = [n for n, _ in code_grader._split_checks(test["hidden_tests"])[1]]
    reason = rec.get("reason", "")
    if rec.get("pass"):
        return [f"[green]✓[/green] {n}" for n in names]
    if not reason.startswith("Failed "):
        return [f"[dim]· {n}  (not run)[/dim]" for n in names]
    return [f"[red]✗ {n}[/red]" if f"{n}: " in reason else f"[green]✓[/green] {n}" for n in names]


def rich_escape(text):
    return text.replace("[", r"\[")


def mid_trim(text, width, head=None):
    """text cut to width cells with … in the middle, so both ends of a model name show (its family and
    its server suffix, e.g. -llama / -vllm). head: how many leading characters to keep (default: half)."""
    if cell_len(text) <= width or width < 5:
        return text
    head = width - 1 - width // 2 if head is None else min(head, width - 2)
    return text[:head] + "…" + text[head - width + 1:]


def trim_names(names, width):
    """names cut to width (mid_trim), still telling them apart: when cutting the middle would make two
    alike, the cut moves into the start they all share; if that's not enough either, names stay whole."""
    trimmed = [mid_trim(n, width) for n in names]
    if len(set(trimmed)) == len(set(names)):
        return trimmed
    shared = len(os.path.commonprefix(list(names)))
    head = width - 1 - max(len(n) - shared for n in names)   # keep every name's end from where they differ
    if head < 1:
        return list(names)
    trimmed = [mid_trim(n, width, head=head) for n in names]
    return trimmed if len(set(trimmed)) == len(set(names)) else list(names)


def repeats_tag(counts):
    """A model's answers per question as markup, as the PTA index shows them: "×3", or "×1-3" when it varies;
    yellow when it's ×1 (one answer decides each result, the roughest), else dim. "" for no answers."""
    if not counts:
        return ""
    few, most = min(counts), max(counts)
    return f"[{'yellow' if most == 1 else 'dim'}]×{few}{'' if few == most else f'-{most}'}[/]"


def fit_first_column(header, rows, room, floor=24):
    """rows with the first cell trimmed in the middle (mid_trim) so a table of these columns fits room
    cells across, but never below floor cells. Cells are Rich markup; each column adds 2 cells of padding."""
    rest = sum(2 + max(cell_len(h), *(Text.from_markup(r[i]).cell_len for r in rows))
               for i, h in enumerate(header) if i)
    names = trim_names([r[0] for r in rows], max(floor, room - rest - 2))
    return [[n] + r[1:] for n, r in zip(names, rows)]


class BlockDumper(yaml.SafeDumper):
    """Multi-line strings (reference code, expected text) as readable | blocks, not escaped \\n."""


BlockDumper.add_representer(str, lambda d, v: d.represent_scalar("tag:yaml.org,2002:str", v,
                                                                   style="|" if "\n" in v else None))


GLOSSARY = """[b]Words tuieval uses[/b]
  [b]pack[/b]        a folder of your own questions with checkable answers (packs/<name>/)
  [b]use case[/b]    a pack's group; a model PASSES a use case when all its packs pass
  [b]Smoke[/b]       3 questions per pack, once: checks the model and server work (minutes)
  [b]Screen[/b]      a sample of each pack, once: drops weak models fast; can say FAIL, not PASS
  [b]Certify[/b]     every question, with repeats: the only tier that can say PASS
  [b]PASS[/b]        enough answers right, with zero critical failures, to trust the model for this
  [b]FAIL[/b]        it got too much wrong, or broke a hard rule (a critical failure)
  [b]INCONCLUSIVE[/b] not enough answers yet to decide; the verdict says what's missing
  [b]critical[/b]    a failure that disqualifies on its own (a forbidden action, an invented answer)
  [b]gate[/b]        what PASS means for a pack (pack.toml \\[gate]); docs/writing-packs.md explains it"""

HELP = {
    "SetupScreen": """[b]Setup: choose what to run[/b]

1. Tick [b]packs[/b] on the left and [b]models[/b] on the right (space; type to filter models).
2. Pick a [b]tier[/b]: Smoke first to check the setup, then Screen, then Certify for finalists.
3. Press [b]s[/b]. The line above the buttons says how many answers that is and roughly how long.

[b]Models at a time[/b]: how many of the ticked models run side by side (blank: this machine's
parallel_models in models.toml, default 1). Answers note the models they ran alongside.

[b]Retest[/b]: ask the ticked questions again even if they're already answered (only the tests
picked with e, if any). Without it, answered questions are skipped. Before anything moves, Start lists
the packs with earlier answers and lets you choose for each: Zero (ask everything again), Continue
(keep what's answered, ask the rest) or Leave out. Replaced answers go to history/, never deleted.

[b]Stop a pack once it fails[/b]: stop each pack as soon as its FAIL is certain (a critical failure, or
an accuracy or truncation bar out of reach) and move on, asking first the questions models fail most.
Packs with stop_early = true in pack.toml always do this. A later Certify fills in the rest.

[b]Keys[/b]
  s  start (with a run going: add to it, or queue it)   r  results
  a  add a model (a GGUF, a model id, openrouter:<id>)  m  scan model folders for new GGUFs
  e  pick which tests of the highlighted pack run       p  save or load a selection (preset)
  t  tune the ticked models' speed flags here (after   x  hide or unhide a model
     a first run)
  g  with 2 models ticked: do their servers compute the same tokens? (tuieval agree: same weights on two
     engines or settings); with none ticked: the saved comparisons
  w  runs and queue of this session                     q  quit

Something not working? In a terminal: [b]tuieval doctor[/b] checks servers, models and keys.""",
    "RunScreen": """[b]A run in progress[/b]

The top shows progress, ETA and the live score per model and pack. Below: the current question
with the model's reasoning and answer as they stream, then recent results with the grader's reason
(enter on one opens it in full).

[b]Keys[/b]
  k  skip the current model          c  cancel everything (finished answers are kept; it resumes next time)
  f  pause or resume auto-scroll     r  results     n  more evals: add them to this run or queue them
  w  runs and queue                  esc  back to Setup (the run keeps going)
  v  with several models at a time: stream the next one (k skips the one streaming)""",
    "ResultsScreen": """[b]Results[/b]

  Overview               the answer first: how many models are ready, undecided or blocked, the
                         reference, the best model per use case, the strongest models' verdicts and the
                         Certify runs that would settle them. Results open here; enter on a model
                         opens it in Readiness, a click on a count card shows those models there.
  Leaderboard            the PTA index as one ranked table: accuracy (longer is better), then tokens and
                         time per answer (shorter is better; 2.4× = 2.4 times the best, ★ the best).
                         ◆ marks the frontier: no other model is both more accurate and leaner.
                         ✂ answers cut off at max_tokens (they count as wrong), ⚠ answers past the
                         max_tokens sent (over budget), ×n answers per question (×1: one answer decides
                         each result). Partial credit shows as Score when it differs. Click a model's
                         name to hide it (every tab); "show which" lists the models not compared.
  Insights               one card per question (who's worth keeping, best per use case, fine-tunes vs
                         their base, why answers fail, accuracy vs cost, question health, next runs):
                         its conclusion on top, the chart under it ("show all" unfolds a long one)
  Readiness              one verdict per model and use case: ✓ pass, ✗ fail (n crit = critical
                         failures), ◐ undecided, · not run, ⏱ too slow on this machine. The pane
                         under it says why for the highlighted model; enter shows every pack and the
                         p90 time per machine. PASS needs a Certify run with zero critical failures
                         over enough trials and an accuracy lower bound that clears the pack's gate.
  Per question           every question, model by model (filters: pack, level, Models disagree).
                         A cell: result (passes/answers if repeated), median tokens, median seconds;
                         bold = fewest tokens among passing answers, cut = hit max_tokens, over = ran
                         past max_tokens (the provider didn't stop it), ◐ = pack unfinished (not in
                         scores), dim seconds = hosted or another machine (tokens compare across
                         machines, seconds don't). ×tokens = most / fewest tokens across models; ×n
                         beside a model: answers per question (×1: one answer decides each result).
                         Click a model's column name to sort by its tokens.
  Failures               every wrong answer: a bar of the kinds of failure (click a kind to see only
                         it), the list, and under it the highlighted one's whole reason and the end of
                         its answer; enter opens it in full

Click a column name to sort a table by it; click it again to reverse. Empty cells stay last.

More in the terminal: tuieval compare (--pairwise: is a difference real), tuieval history,
tuieval items (test quality).

[b]Keys[/b]  esc back · ctrl+r refresh · w runs · i settings warnings in full""",
    "AgreeScreen": """[b]Do two servers compute the same model?[/b] (tuieval agree)

Two model entries that serve the same weights (llama.cpp and Splash, two KV types, two builds) each walk three
fixed texts one token at a time: raw token ids, greedy, no chat template or sampling. One server at a time,
after a memory check. The report shows how often they pick the same next token (any server, Splash included),
where they first differ, and, when both give log-probabilities, KL divergence and perplexity. Saved walks are
reused while a server's command and settings stay the same. See docs/models.md.

[b]Keys[/b]
  c  cancel          w  runs and queue          esc  back to Setup (it keeps going)""",
    "TuneScreen": """[b]Tuning speed flags[/b]

tuieval tries speed-only server flags (batch sizes, flash attention, speculative decoding …) on this
machine and keeps the fastest set. A guard rejects any flag that changes the model's answers, so
tuning never changes results, only speed. It takes several minutes per model.

[b]Keys[/b]  c cancel · esc back to Setup · w runs""",
    "AnswerScreen": """[b]One answer in full[/b]

The grade and the grader's reason at the top, then tabs: the model's reasoning and answer, the
question as sent, and what the grader checked.

[b]Keys[/b]  [ and ] previous / next answer · esc close""",
    "PickTestsScreen": """[b]Pick tests[/b]

Tick the tests of this pack to run (space). Type to filter by id, description or category, enter to
go back to the list, and [b]a[/b] ticks every test the filter shows. With none ticked the tier's usual
tests run. Runs of different tests add up; the pack can PASS once all its tests have run.""",
}


class HelpScreen(ModalScreen):
    """What the screen underneath is for, its keys, and the words tuieval uses."""
    BINDINGS = [Binding("escape", "close", "Close"), Binding("question_mark", "close", "Close", show=False),
                Binding("q", "close", "Close", show=False)]

    def __init__(self, screen_name):
        super().__init__()
        self.text = HELP.get(screen_name, "[b]Help[/b]\n\nesc closes this dialog.")

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            with VerticalScroll(id="help-body"):
                yield Static(self.text + "\n\n" + GLOSSARY)
            yield Label("[dim]esc closes · docs: README.md and docs/ in the tuieval repository[/dim]")

    def action_close(self):
        self.dismiss()


class AnswerScreen(ModalScreen):
    """Everything about one answer: grading, timing, the question, the reasoning and the answer.
    [ and ] step through the other answers of the list it was opened from."""
    BINDINGS = [
        Binding("escape", "close", "Close", priority=True),
        Binding("q", "close", "Close", show=False, priority=True),
        Binding("left_square_bracket", "step(-1)", "Previous", priority=True),
        Binding("right_square_bracket", "step(1)", "Next", priority=True),
        Binding("y", "copy('reasoning')", "Copy reasoning", priority=True),
        Binding("a", "copy('answer')", "Copy answer", priority=True),
    ]

    def __init__(self, entries, index=0, what="answer"):
        super().__init__()
        self.entries, self.index, self.what = entries, index, what
        self.texts = {}       # what's shown: "reasoning", "answer" -> text, for the copy keys

    def check_action(self, action, parameters):
        return len(self.entries) > 1 if action == "step" else True

    def compose(self) -> ComposeResult:
        with Vertical(id="answer-dialog"):
            yield Static(id="answer-head")
            with VerticalScroll(id="answer-grading"):
                yield Static(id="answer-grading-text")
            with TabbedContent(id="answer-tabs"):
                with TabPane("Reasoning & answer", id="answer-tab-text"):
                    with Horizontal():
                        with Vertical(classes="stream"):
                            yield Label(id="answer-reasoning-label")
                            yield TextArea(id="answer-reasoning", read_only=True, soft_wrap=True, show_cursor=False)
                        with Vertical(classes="stream"):
                            yield Label("[b]Answer[/b]")
                            yield TextArea(id="answer-answer", read_only=True, soft_wrap=True, show_cursor=False)
                with TabPane("Question", id="answer-tab-question"):
                    yield TextArea(id="answer-question", read_only=True, soft_wrap=True, show_cursor=False)
                with TabPane("What's checked", id="answer-tab-checked"):
                    yield TextArea(id="answer-checked", read_only=True, soft_wrap=True, show_cursor=False)
            yield Footer()

    def on_mount(self):
        self.show()

    def action_close(self):
        self.dismiss()

    def action_step(self, delta):
        self.index = (self.index + delta) % len(self.entries)
        self.show()

    def action_copy(self, what):
        notify_copied(self.app, what, self.texts.get(what, ""))

    def show(self):
        e = self.app.engine
        entry = self.entries[self.index]
        rec = entry["record"]
        pack = e.packs.get(entry["pack"])
        test = next((t for t in pack.tests if t["id"] == rec["test"]), None) if pack else None
        mark = "[bold green]✓ PASS[/]" if rec["pass"] else "[bold red]✗ FAIL[/]"
        if not rec["pass"] and rec.get("severity") == "critical":
            mark += " [bold red]CRITICAL[/]"
        pos = f"   [dim]{self.what} {self.index + 1} of {len(self.entries)}  (\\[ and ] step)[/dim]" \
            if len(self.entries) > 1 else ""
        partial = "  [cyan](pack still running or unfinished: not in scores yet)[/cyan]" if entry.get("partial") else ""
        quant = f"  [magenta]{rec['quantization']}[/magenta]" if rec.get("quantization") else ""
        finish = rec.get("finish") or "?"
        limit = f"this pack's max_tokens, {pack.max_tokens:,}" if pack and pack.max_tokens else "max_tokens"
        finish = (f"[bold red]{finish} (cut off at {limit})[/]" if finish == "length"
                  else f"[bold red]loop (stopped: it kept repeating itself)[/]" if finish == "loop" else finish)
        toks = rec.get("completion_tokens")
        split = ", ".join(f"{k} {rec[k + '_tokens']:,}" for k in ("reasoning", "answer")
                          if rec.get(k + "_tokens") is not None)
        a = rec.get("agent") or {}
        facts = [f"{a.get('version') or a.get('name')}: {a.get('stop')}",
                 f"{rec['total_s'] / 60:.1f} min" if rec.get("total_s") is not None else "",
                 f"{a['turns']} turns" if a.get("turns") is not None else "",
                 f"{a['output_tokens']:,} output tokens" if a.get("output_tokens") else "",
                 f"{a['tool_calls']} tool calls" if a.get("tool_calls") is not None else "",
                 f"[yellow]{a['tool_errors']} tool errors[/yellow]" if a.get("tool_errors") else "",
                 "ran the tests" if a.get("ran_tests") else "[yellow]never ran the tests[/yellow]",
                 f"on {rec['machine']}" if rec.get("machine") else ""] if a else [f"finish {finish}",
                 (f"{toks:,} tokens" + (f" ({split})" if split else "")
                  + (f" [yellow]over the {rec['over_budget']:,} limit sent (the provider didn't stop it)[/yellow]"
                     if rec.get("over_budget") else "")) if toks else "",
                 f"prompt {rec['prompt_tokens']:,} tokens" if rec.get("prompt_tokens") else "",
                 (f"TTFT {rec['ttft_s']:.1f}s" + (f" [yellow]⟲ {rec['cached_tokens']} cached[/yellow]"
                                                   if rec.get("cached_tokens") else "")) if rec.get("ttft_s") is not None else "",
                 f"{rec['gen_tps']:.0f} tok/s" if rec.get("gen_tps") else "",
                 f"{rec['total_s']:.0f}s total" if rec.get("total_s") is not None else "",
                 f"on {rec['machine']}" if rec.get("machine") else "",
                 f"[yellow]ran alongside {', '.join(rec['ran_alongside'])}[/yellow]" if rec.get("ran_alongside") else "",
                 f"seed {rec['seed']}" if "seed" in rec else ""]
        when = dates.minute(dates.answered_at(rec))
        added = e.test_dates.text(entry["pack"], rec["test"])
        self.query_one("#answer-head", Static).update(
            f"{mark}  {diff_badge(rec.get('difficulty', 'unrated'))}  [b]{rich_escape(rec.get('description', rec['test']))}[/b]"
            f"{partial}{pos}\n"
            f"[b]{entry['model']}[/b]{quant} · {pack.label if pack else entry['pack']} · {rec['test']} · "
            f"repeat {rec.get('repeat', 0) + 1}" + (f" · answered {when}" if when else "")
            + (f" · test added {added}" if added else "") + "\n"
            + " · ".join(f for f in facts if f))
        grading = [f"[b]Grading:[/b] {rich_escape(rec.get('reason', ''))}"]
        grading += ["  " + line for line in check_lines(rec, test)]
        if rec.get("identical_to_repeat") is not None:
            grading.append(f"[red]Exact copy of repeat {rec['identical_to_repeat'] + 1}: possibly a cached answer.[/red]")
        if test is None:
            grading.append("[yellow]This test is no longer in the pack; question and checks can't be shown.[/yellow]")
        elif entry.get("pack_fp") and pack and entry["pack_fp"] != pack.fingerprint:
            grading.append("[yellow]The pack's questions changed since this answer; Question and What's checked show "
                           "the current version.[/yellow]")
        self.query_one("#answer-grading-text", Static).update("\n".join(grading))

        reasoning, source = find_reasoning(e, entry)
        title = "Agent transcript" if a else "Reasoning"
        if reasoning is None:
            label = f"[b]{title}[/b]  [dim]{rec.get('reasoning_chars', 0):,} chars; not available: {source}[/dim]"
            reasoning = ""
        else:
            label = f"[b]{title}[/b]  [dim]logs/live/{rich_escape(source)}[/dim]"
        self.query_one("#answer-reasoning-label", Label).update(label)
        answer = rec.get("answer") or ""
        if rec.get("tool_calls"):
            answer += "\n\n=== TOOL CALLS ===\n" + json.dumps(rec["tool_calls"], indent=2)
        if a:
            answer = (answer or "(no final message)") + "\n\n=== CHANGES ===\n" + (a.get("diff") or "(none)") \
                + ("\n… (cut here; the whole diff is in the transcript's log)" if a.get("diff_cut") else "")
        for wid, text in (("#answer-reasoning", reasoning), ("#answer-answer", answer or "(empty)")):
            self.query_one(wid, TextArea).load_text(text)
        self.texts = {"reasoning": reasoning, "answer": answer}

        question, checked = "(test not found)", "(test not found)"
        if test:
            parts = []
            if pack.system:
                parts.append("=== SYSTEM ===\n" + pack.system.strip())
            if pack.tools:
                parts.append("=== TOOLS ===\n" + ", ".join(t.get("function", t).get("name", "?") for t in pack.tools))
            parts.append("=== USER ===\n" + str(test["input"]).strip())
            if test.get("image"):
                parts.append(f"=== IMAGE ===\n{pack.asset(test['image'])}")
            question = "\n\n".join(parts)
            rest = {k: v for k, v in test.items() if k not in ("id", "input", "description", "hidden_tests")}
            checked = f"Grader: {test.get('grader', '?')}\n\n" + yaml.dump(rest, Dumper=BlockDumper, sort_keys=False,
                                                                          allow_unicode=True, width=100)
            if test.get("hidden_tests"):
                checked += "\n=== HIDDEN TESTS (run against the last ```python block) ===\n" + test["hidden_tests"]
            if test.get("task_dir"):   # an agent pack: its original visible tests and its hidden ones decide
                checked += "\n" + agent_checks(test)
        self.query_one("#answer-question", TextArea).load_text(question)
        self.query_one("#answer-checked", TextArea).load_text(checked)


# ------------------------------------------------------------------ setup
class SetupScreen(Screen):
    BINDINGS = [
        Binding("s", "start", "Start"),
        Binding("a", "add_model", "Add model"),
        Binding("m", "scan", "Scan for models"),
        Binding("p", "presets", "Presets", show=False),
        Binding("e", "pick_tests", "Pick tests"),
        Binding("t", "tune", "Tune speed"),
        Binding("g", "agree", "Agree", show=False),
        Binding("r", "results", "Results"),
        Binding("x", "hide_model", "Hide/unhide", show=False),
        Binding("w", "runs", "Runs"),
        Binding("q", "quit", "Quit"),
    ]

    def check_action(self, action, parameters):
        if action == "runs":
            return bool(self.app.sessions)
        if action == "tune":   # speed tuning matters once a model runs; ? lists it, and tuieval tune works
            return self.app.engine.has_results()
        return True

    def action_quit(self):
        # q means "back" everywhere else, so a q too many shouldn't silently drop this session's runs
        if self.app.sessions and not self.app.active_session:
            self.app.push_screen(ConfirmScreen(f"Quit? This session's {len(self.app.sessions)} run(s) stay "
                                               "in Results, but the w list closes."
                                               + self.app.queue_loss_text()),
                                 lambda yes: yes and self.app.exit())
        else:
            self.app.action_quit_app()

    def action_runs(self):
        self.app.open_sessions()

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="machine")
        with Horizontal(id="pickers"):
            with Vertical(classes="picker", id="packs-picker"):
                yield Label("[b]Eval packs[/b]  (space to toggle · e picks tests)")
                yield SelectionList(id="suites")
            with Vertical(classes="picker"):
                yield Label(id="models-legend")
                with Horizontal(id="filter-row"):
                    yield Input(placeholder="filter by label or tag…", id="filter")
                    yield Checkbox("Show hidden", id="show-hidden")
                yield SelectionList(id="models")
                yield Static(id="model-detail")
        with Horizontal(id="tier-row"):
            yield Label("Tier")
            with RadioSet(id="tier"):
                yield RadioButton("Smoke (3 tests, check setup)", id="tier-smoke")
                yield RadioButton("Screen (a sample: drop weak models)", id="tier-screen", value=True)
                yield RadioButton("Certify (everything, with repeats: finalists)", id="tier-certify")
        with Horizontal(id="options"):
            yield Label("Repeats")
            yield Input("", id="repeat", type="integer", max_length=2, placeholder="1")
            yield Label("Models at a time")
            yield Input("", id="parallel", type="integer", max_length=1, placeholder="1")
            yield Checkbox("Retest (ask again, even if already answered)", id="force")
        with Horizontal(id="options2"):
            yield Checkbox("Stop a pack once it fails (a critical failure, or a bar out of reach)", id="stop-early")
        yield Static(id="estimate")
        with Horizontal(id="buttons"):
            yield Button("Start  [s]", id="start", variant="success")
            yield Button("Add model  [a]", id="add")
            yield Button("Results  [r]", id="results")
            yield Button("Quit  [q]", id="quit", variant="error")
        yield Footer()

    def on_mount(self):
        self.selected_models = set()
        self.picks = {}    # pack -> test ids to run instead of the tier's usual tests
        self.refresh_machine()
        self.refresh_packs()
        self.refresh_models()
        state = self.app.load_state()
        if state:   # packs and options carry over; models start unticked every time
            self.apply_selection({k: v for k, v in state.items() if k != "models"}, quiet=True)
        else:
            self.first_time_defaults()
        self.query_one("#suites", SelectionList).focus()

    def clear_models(self):
        """Untick every model (Setup shown again after a run: each run picks its models afresh)."""
        self.selected_models = set()
        self.refresh_models()

    def first_time_defaults(self):
        """With nothing chosen before: tick the only pack and the only local model, and start on
        Smoke until something has run (a 3-question check of the setup)."""
        e = self.app.engine
        if len(e.packs) == 1:
            self.query_one("#suites", SelectionList).select(next(iter(e.packs)))
        local = [m["label"] for m in e.cfg["models"] if not m.get("remote")]
        if len(local) == 1:
            self.selected_models.add(local[0])
            self.refresh_models()
        if not e.has_results():
            self.query_one("#tier-smoke", RadioButton).value = True

    def refresh_machine(self):
        e = self.app.engine
        here, others = e.machines()[0], [mc.id for mc in e.machines()[1:]]
        self.query_one("#machine", Static).update(
            f"[b]Machine[/b] {here.id}  [dim]{here.summary}"
            + (f" · also known: {', '.join(others)}" if others else "")
            + (" · t tunes the ticked models here" if e.has_results() else "") + "[/dim]")

    def refresh_packs(self):
        e = self.app.engine
        packs = self.query_one("#suites", SelectionList)
        keep, at = set(packs.selected), packs.highlighted
        packs.clear_options()
        for name, pk in e.packs.items():
            picked = self.current_picks().get(name)
            count = (f"[b cyan]{len(picked)}/{len(pk.tests)} tests picked[/]" if picked
                     else f"[dim]{len(pk.tests)} tests[/dim]")
            needs = f"  [magenta]{', '.join(pk.needs)}[/magenta]" if pk.needs else ""
            if pk.max_tokens:
                needs += f"  [dim]max_tokens {pk.max_tokens:,}[/dim]"
            mix = {lvl: sum(t.get("difficulty") == lvl for t in pk.tests) for lvl in ("easy", "medium", "hard")}
            mixed = " ".join(f"[{DIFF_STYLE[l]}]{n}{l[0].upper()}[/]" for l, n in mix.items() if n)
            packs.add_option(Selection(f"[dim]{pk.group} ·[/dim] {pk.label}  {count} {mixed}{needs}",
                                       name, name in keep))
        if at is not None and at < packs.option_count:
            packs.highlighted = at
        if not e.packs:
            for i, line in enumerate(NO_PACKS):
                packs.add_option(Selection(line, f"\x00nopacks:{i}", disabled=True))
        self.fit_packs_panel()

    def fit_packs_panel(self):
        """Eval packs gets the width its longest line needs (at most 45% of the screen); the models
        panel, whose lines are longer, gets the rest."""
        packs = self.query_one("#suites", SelectionList)
        if not self.size.width or not packs.option_count:
            return
        widest = max(Text.from_markup(str(packs.get_option_at_index(i).prompt)).cell_len
                     for i in range(packs.option_count))
        need = max(widest, len("Eval packs  (space to toggle · e picks tests)")) + 10   # tick box, scrollbar, padding
        self.query_one("#packs-picker").styles.width = max(30, min(need, int(self.size.width * 0.45)))

    def on_resize(self, event):
        self.fit_packs_panel()

    def refresh_models(self, select=None):
        """Local models, then each hosted API's models tried so far, best verdicts first. Hidden
        models only show with "Show hidden" (or while ticked); the line under the list shows the
        highlighted model in full."""
        e = self.app.engine
        e.reload()
        models = self.query_one("#models", SelectionList)
        if select:
            self.selected_models.add(select)
        text = self.query_one("#filter", Input).value.strip().lower()
        show_hidden = self.query_one("#show-hidden", Checkbox).value
        keep = models.highlighted_option.value if models.highlighted_option else None
        keep_at = models.highlighted
        hidden = e.hidden()
        newcomer = not e.has_results()   # nothing run yet: leave out context sizes and tuning
        try:
            self.verdicts = model_verdicts(e)
        except Exception as err:  # a broken results file must not hide the model list
            self.verdicts = {}
            self.app.log(f"verdicts failed: {err!r}")
        codes, starts = group_codes(e), section_starts(e)
        self.legend_codes = codes
        n_hidden = sum(m["label"] in hidden for m in e.cfg["models"])
        self.query_one("#show-hidden", Checkbox).label = f"Show hidden ({n_hidden})"
        sections = {}
        for i, m in enumerate(e.cfg["models"]):
            hay = " ".join([m["label"], m["server"], *m["tags"]]).lower()
            if text and not all(word in hay for word in text.split()):
                continue
            if m["label"] in hidden and not show_hidden and m["label"] not in self.selected_models:
                continue
            section = f"{m['server']} models tried" if m.get("remote") else "Local models"
            sections.setdefault(section, []).append((verdict_rank(self.verdicts.get(m["label"], [])), i, m))
        width = max((len(m["label"]) for rows in sections.values() for _, _, m in rows), default=0)
        models.clear_options()
        for section in sorted(sections, key=lambda s: s != "Local models"):
            models.add_option(Selection(f"[b $accent]{section}[/]", "\x00section:" + section, disabled=True))
            for _, _, m in sorted(sections[section], key=lambda r: r[:2]):
                label = m["label"]
                states = [e.result_status(label, n) for n in e.packs]
                flags = ("  [yellow]~[/yellow]" if any(st and st.startswith("outdated") for st in states) else "") + \
                        ("  [yellow]…[/yellow]" if "partial" in states else "")
                extra = ("  [magenta]vision[/magenta]" if m["vision"] else "") + \
                        ("  [yellow]no-think[/yellow]" if m.get("thinking") is False else "") + \
                        ("  [dim italic]hidden[/dim italic]" if label in hidden else "")
                where = "" if m.get("remote") else f"  [dim]{m['server']}[/dim]{serving_badge(e, m, newcomer)}"
                rows = self.verdicts.get(label, [])
                vcodes = (verdict_codes(rows, codes, starts) if rows
                          else f"[dim]{'not run':<{len(verdict_codes([], codes, starts))}}[/dim]")
                # a Selection shows one line only: keep it short, the detail line has the rest
                models.add_option(Selection(f"{label:<{width}}  {vcodes}{flags}{where}{extra}",
                                            label, label in self.selected_models))
        # One row per hosted API that serves any model (OpenRouter): ticking it opens its model list.
        for name, server in e.cfg["servers"].items():
            if server.get("any_model") and (not text or all(w in f"{name} any model" for w in text.split())):
                models.add_option(Selection(f"[b]+ {name}[/b]: any model  [dim]tick to choose one[/dim]", PICK + name, False))
        values = [models.get_option_at_index(i).value for i in range(models.option_count)]
        enabled = [i for i in range(models.option_count) if not models.get_option_at_index(i).disabled]
        if enabled:
            at = values.index(keep) if keep in values else min(keep_at or 0, models.option_count - 1)
            models.highlighted = min((i for i in enabled if i >= at), default=enabled[-1])
        self.show_detail()
        self.update_legend()
        self.update_estimate()

    def unseen_models(self):
        """Ticked models the list doesn't show right now (the filter leaves them out)."""
        models = self.query_one("#models", SelectionList)
        visible = {models.get_option_at_index(i).value for i in range(models.option_count)}
        return [m["label"] for m in self.app.engine.cfg["models"]
                if m["label"] in self.selected_models and m["label"] not in visible]

    def update_legend(self):
        """The Models heading: how many are ticked (and which ones the filter hides), then the key."""
        n, unseen = len(self.selected_models), self.unseen_models()
        count = f"[b]{n}[/b] selected" if n else "[dim]none selected[/dim]"
        if unseen:
            count += f" [yellow]({len(unseen)} not shown: {rich_escape(', '.join(unseen))})[/yellow]"
        self.query_one("#models-legend", Label).update(
            f"[b]Models[/b]  {count}  [dim][green]✓[/green] pass  [red]✗[/red] fail  [yellow]?[/yellow] "
            "inconclusive  grey = earlier  ·  x hides[/dim]\n[dim]"
            + "  ".join(f"{c} {g}" for g, c in getattr(self, "legend_codes", {}).items()) + "[/dim]")

    @on(SelectionList.SelectionHighlighted, "#models")
    def show_detail(self, *_):
        """Everything about the highlighted model: verdicts in full, serving, per-pack results."""
        e, detail = self.app.engine, self.query_one("#model-detail", Static)
        opt = self.query_one("#models", SelectionList).highlighted_option
        label = opt.value if opt else None
        if not label or not any(m["label"] == label for m in e.cfg["models"]):
            detail.update("[dim]Highlight a model to see its verdicts and results.[/dim]")
            return
        m = e.model(label)
        mark = {"certified": "[green]✓[/green]", "screened": "[cyan]◐[/cyan]", "partial": "[yellow]…[/yellow]"}
        packs, why = [], {}
        for n in e.packs:
            st = e.result_status(label, n)
            if st:
                reps = e.result_repeats(label, n) if st in ("certified", "screened") else None
                times = ("" if not reps else f"[dim]×{reps[0]}[/dim]" if reps[0] == reps[1]
                         else f"[dim]×{reps[0]}-{reps[1]}[/dim]")
                packs.append(f"{mark.get(st, '[yellow]~[/yellow]')}{n}{times}")
                if st.startswith("outdated"):
                    why.setdefault(st.removeprefix("outdated: "), []).append(n)
        if why:  # each reason once, not once per pack
            packs.append("[dim]· outdated: " + "; ".join(
                (f"{r} ({', '.join(ns)})" if len(why) > 1 else r) for r, ns in why.items()) + "[/dim]")
        verdicts = "  ".join(f"[{VERDICT_STYLE.get(s, 'dim')}]{g} {s}[/]" if not when
                             else f"[dim]{g} {s} ({when})[/dim]"
                             for g, s, when in getattr(self, "verdicts", {}).get(label, [])) or "[dim]no verdicts yet[/dim]"
        hidden = "  [dim italic]hidden (x unhides)[/dim italic]" if label in e.hidden() else ""
        tags = [t for t in m["tags"] if t != m["server"]]
        hidden = (f"  [cyan]{' '.join(tags)}[/cyan]" if tags else "") + hidden
        detail.update(f"[b]{label}[/b]  [dim]{m['server']} · {m.get('model') or ''}[/dim]"
                      f"{serving_badge(e, m, not e.has_results())}{hidden}\n{verdicts}\n"
                      + ("[dim]results (✓ certified ◐ screened ~ outdated … partial; ×n answers per question):[/dim] " + "  ".join(packs)
                         if packs else "[dim]no results yet[/dim]"))

    @on(Checkbox.Changed, "#show-hidden")
    def toggle_hidden(self, _):
        self.refresh_models()

    def action_hide_model(self):
        models = self.query_one("#models", SelectionList)
        opt = models.highlighted_option
        e = self.app.engine
        if self.focused is not models or not opt or not any(m["label"] == opt.value for m in e.cfg["models"]):
            self.notify("Highlight a model in the Models list first, then press x.", severity="warning")
            return
        label, hide = opt.value, opt.value not in e.hidden()
        e.set_hidden(label, hide)
        if hide:
            self.selected_models.discard(label)
            shown = self.query_one("#show-hidden", Checkbox).value
            self.notify(f"Hid {label}; its results are kept."
                        + ("" if shown else " Tick 'Show hidden' to see it again (x unhides)."))
        else:
            self.notify(f"{label} is listed again.")
        self.refresh_models()

    @on(Input.Changed, "#filter")
    def filter_models(self, _):
        self.refresh_models()

    @on(SelectionList.SelectedChanged, "#models")
    def remember_models(self, _):
        """Keep ticks for models hidden by the filter; sync the visible ones."""
        models = self.query_one("#models", SelectionList)
        picks = [v for v in models.selected if v.startswith(PICK)]
        if picks:
            models.deselect(picks[0])
            def done(label):
                if label:
                    self.refresh_models(select=label)
                    self.notify(f"Added {label} for this session. It stays listed once it has results.")
            self.app.push_screen(RemoteModelScreen(picks[0].removeprefix(PICK)), done)
            return
        visible = {models.get_option_at_index(i).value for i in range(models.option_count)}
        self.selected_models = (self.selected_models - visible) | set(models.selected)
        self.update_legend()
        self.update_estimate()

    def tier(self):
        pressed = self.query_one("#tier", RadioSet).pressed_button
        return pressed.id.removeprefix("tier-") if pressed else "screen"

    def settings(self):
        try:
            repeat = max(1, int(self.query_one("#repeat", Input).value)) or None
        except ValueError:
            repeat = None  # blank: the tier default (1, or each pack's certification repeats)
        order = [m["label"] for m in self.app.engine.cfg["models"]]
        return ([l for l in order if l in self.selected_models],
                list(self.query_one("#suites", SelectionList).selected), repeat,
                self.tier(), self.query_one("#force", Checkbox).value)

    def repeat_total(self):
        """Is the Repeats count the rounds in all? Yes while it's a loaded preset's; a typed one adds rounds."""
        value = self.query_one("#repeat", Input).value
        return bool(value) and value == getattr(self, "preset_repeat", None)

    def parallel(self):
        """Models at a time for the next run: the field, or blank for this machine's parallel_models."""
        try:
            return max(1, int(self.query_one("#parallel", Input).value)) or None
        except ValueError:
            return None

    def current_picks(self, suites=None):
        """{pack: picked test ids} for packs that still have those tests (and, given suites, are ticked)."""
        e = self.app.engine
        out = {}
        for name, ids in getattr(self, "picks", {}).items():
            pk = e.packs.get(name)
            known = [i for i in ids if pk and any(t["id"] == i for t in pk.tests)]
            if known and (suites is None or name in suites):
                out[name] = known
        return out

    def action_pick_tests(self):
        """Choose which tests of the highlighted pack run (none ticked: the tier's usual tests)."""
        packs = self.query_one("#suites", SelectionList)
        opt = packs.highlighted_option
        if opt is None or opt.value not in self.app.engine.packs:
            self.notify("Highlight a pack first.", severity="warning")
            return
        name = opt.value

        def done(ids):
            if ids is None:
                return
            if ids:
                self.picks[name] = ids
                packs.select(name)
            else:
                self.picks.pop(name, None)
            self.refresh_packs()
            self.update_estimate()
        self.app.push_screen(PickTestsScreen(self.app.engine.packs[name], self.current_picks().get(name, [])), done)

    @on(SelectionList.SelectedChanged)
    @on(Input.Changed)
    @on(Checkbox.Changed)
    @on(RadioSet.Changed)
    def update_estimate(self, *_):
        labels, suites, repeat, tier, force = self.settings()
        est = self.query_one("#estimate", Static)
        e = self.app.engine
        defaults = sorted({e.default_repeat(e.packs[p], tier) for p in suites}) or [1]
        self.query_one("#repeat", Input).placeholder = str(defaults[0]) if len(defaults) == 1 else "pack"
        self.query_one("#parallel", Input).placeholder = str(e.parallel_models())
        if not e.packs:
            est.update("[yellow]No packs yet.[/yellow] [dim]Quit, run tuieval new-pack <name>, "
                       "and open tuieval again.[/dim]")
            return
        if not e.cfg["models"]:
            est.update("[yellow]No models yet.[/yellow] [dim]Press a to add one (a GGUF path, a model id on "
                       "a running server, or openrouter:<model id>).[/dim]")
            return
        if not labels or not suites:
            est.update("Tick at least one [b]pack[/b] (left) and one [b]model[/b] (right) with space, then press "
                       "[b]s[/b] to start." + self.queue_hint())
            return
        picks = self.current_picks(suites)
        total = self.repeat_total()
        jobs = self.app.engine.plan(labels, suites, repeat, tier, force, picks, total=total)
        rerun = not any(j.status == "waiting" for j in jobs)
        if rerun:   # everything has results: Start runs it again, so estimate that
            jobs = self.app.engine.plan(labels, suites, repeat, tier, True, picks, total=total)
        run = [j for j in jobs if j.status == "waiting"]
        skipped = [j for j in jobs if j.status == "skipped"]
        secs, notes = self.app.engine.estimate_seconds(jobs)
        todo = sum(j.total - j.done for j in run)
        reps = sorted({j.repeat - j.base for j in jobs})
        reps_text = "/".join(map(str, reps)) + (" (pack default)" if repeat is None and len(reps) > 1 else "") \
            + (" in all (preset)" if total else "")
        bases = sorted({j.base for j in run if j.base})
        if bases:   # a chosen count adds to the rounds already answered
            reps_text += " more" + " [dim](" + ", ".join(f"×{b} → ×{b + repeat}" for b in bases) + ")[/dim]"
        text = (f"[b]{tier.title()}[/b]: [b]{len(labels)}[/b] model(s) × [b]{len(suites)}[/b] pack(s) × "
                f"[b]{reps_text}[/b] repeat(s) = "
                f"[b]{todo:,}[/b] answers · about [b]{fmt_secs(secs)}[/b]"
                + (f" [dim](rough: {'; '.join(notes)})[/dim]" if notes else ""))
        if tier == "smoke" and not e.has_results():
            text += "\n[green]First run: Smoke asks 3 questions per pack to check the setup works. Press s.[/green]"
        if picks:
            text += f"\n[cyan]Picked tests only in {', '.join(e.packs[p].label for p in picks)}[/cyan]" \
                    "[dim] (e changes; a pack with picked tests can't PASS until all its tests have run)[/dim]"
        elif tier == "screen":
            text += "\n[dim]Screening can only say FAIL or promising; PASS needs Certify.[/dim]"
        finished = [j for j in jobs if j.status == "done"]
        if finished:
            text += f"   [dim]{len(finished)} pack(s) already done[/dim]"
        if skipped:
            reasons = {}
            for j in skipped:
                reasons.setdefault(j.note, []).append(j.key)
            text += "   [dim]skipping: " + "; ".join(f"{len(v)} {k}" for k, v in reasons.items()) + "[/dim]"
        if not run:
            text += "\n[yellow]Nothing selected can run (see skipping).[/yellow]"
        elif rerun:
            text += "\n[yellow]Everything selected has results; Start asks which packs to ask again.[/yellow]"
        if force:
            text += "\n[yellow]Retest: Start lists the packs that would start from zero and lets you choose.[/yellow]"
        resumed = [j for j in run if "done earlier" in j.note]
        if resumed:
            text += f"   [yellow]{len(resumed)} pack(s) continue from earlier results[/yellow]"
        at_once = e.models_at_once({j.label for j in run}, self.parallel())
        if at_once > 1:
            text += (f"\n[cyan]Up to {at_once} models at a time[/cyan][dim] (the time above assumes one at a "
                     "time). Answers note the models they ran alongside, since those share the machine's "
                     "speed.[/dim]")
        est.update(text + self.queue_hint())

    def queue_hint(self):
        """Says what Start will do when something is already running, here or in another window."""
        app = self.app
        if app.is_busy():
            add = "add this to the run going or " if isinstance(app.active_session, RunScreen) else ""
            return (f"\n[cyan]{app.busy_text()}: Start lets you {add}queue it as #{len(app.queue) + 1} "
                    "(w shows the queue).[/cyan]")
        holder = app.engine.machine_holder()
        if holder:
            return f"\n[yellow]Start waits: {engine.holder_text(holder)}.[/yellow]"
        return ""

    def apply_selection(self, sel, quiet=False):
        """Tick the given models/packs (unknown names are ignored) and set the options."""
        if not sel:
            return
        e = self.app.engine
        self.selected_models = {l for l in sel.get("models", []) if any(m["label"] == l for m in e.cfg["models"])}
        self.picks = {p: list(ids) for p, ids in (sel.get("tests") or {}).items()}
        self.refresh_packs()
        packs = self.query_one("#suites", SelectionList)
        packs.deselect_all()
        for name in sel.get("packs", []):
            if name in e.packs:
                packs.select(name)
        self.preset_repeat = str(sel["repeat"]) if sel.get("repeat") and sel.get("repeat_total") else None
        self.query_one("#repeat", Input).value = str(sel["repeat"]) if sel.get("repeat") else ""
        if "parallel" in sel:
            self.query_one("#parallel", Input).value = str(sel["parallel"]) if sel["parallel"] else ""
        tier = sel.get("tier") or ("smoke" if sel.get("smoke") else None)
        if tier in engine.TIERS:
            self.query_one(f"#tier-{tier}", RadioButton).value = True
        if "force" in sel:
            self.query_one("#force", Checkbox).value = bool(sel["force"])
        if "stop_early" in sel:
            self.query_one("#stop-early", Checkbox).value = bool(sel["stop_early"])
        self.query_one("#filter", Input).value = ""
        self.refresh_models()
        if not quiet:
            self.notify(f"Selected {len(self.selected_models)} model(s) and {len(packs.selected)} pack(s).")

    def action_presets(self):
        labels, packs, repeat, _, _ = self.settings()
        tests = self.current_picks(packs)

        def done(result):
            if result and result[0] == "load":
                self.apply_selection(result[1])
            elif result and result[0] == "saved":
                self.notify(f"Saved preset '{result[1]}'. Also usable as tuieval run --preset {result[1]}")
        self.app.push_screen(PresetsScreen(labels, packs, repeat, tests), done)

    def action_scan(self):
        def done(added):
            if added:
                for label in added:
                    self.selected_models.add(label)
                self.refresh_models()
                self.notify(f"Added {len(added)} model(s). Try the Smoke tier first.")
        self.app.push_screen(ScanScreen(), done)

    @on(Button.Pressed, "#start")
    def action_start(self):
        """Start now, or queue it behind the run or tune that's going (one at a time)."""
        labels, suites, repeat, tier, force = self.settings()
        if not labels or not suites:
            self.notify("Select at least one eval pack and one model.", severity="warning")
            return
        picks = self.current_picks(suites)
        total = self.repeat_total()
        sel = {"models": labels, "packs": suites, "repeat": repeat, "repeat_total": total, "tier": tier, "force": force,
               "tests": picks, "parallel": self.parallel(), "stop_early": self.query_one("#stop-early", Checkbox).value}
        e = self.app.engine
        jobs = e.plan(labels, suites, repeat, tier, True, picks, total=total)
        if not any(j.status == "waiting" for j in jobs):
            reasons = sorted({j.note for j in jobs if j.status == "skipped"})
            self.notify(f"Nothing selected can run: {'; '.join(reasons)}", severity="warning")
            return
        self.app.save_state({k: v for k, v in sel.items() if k != "models"})   # models aren't remembered
        # Packs whose earlier answers a start would set aside (Retest, everything already done, or
        # other questions or settings): the user picks per pack before anything moves.
        rows, rerun = retest_rows(e, labels, suites, repeat, tier, picks, force, total)

        def go(choices):
            if choices is None:
                return
            item = QueuedRun(sel, {k for k, c in choices.items() if c == "zero"},
                             {k for k, c in choices.items() if c == "leave"},
                             {(r.key, what) for r in rows if choices.get(r.key) == "zero" for what, _, _ in r.base.discards},
                             e)
            if not item.jobs:
                self.notify(f"Nothing to run: {item.problem}.", severity="warning")
                return
            self.app.start_or_queue(item)
        def asked(yes=True):
            if not yes:
                return
            if rows:
                self.app.push_screen(RetestScreen(rows, force, rerun), go)
            else:
                go({})
        unseen = self.unseen_models()
        if unseen:   # ticks the filter hides are easy to forget: name them before anything starts
            self.app.push_screen(ConfirmScreen(
                f"Start {len(labels)} model(s)? {len(unseen)} of them the filter hides:\n  "
                + rich_escape("\n  ".join(unseen) + f"\n\nAll selected: {', '.join(labels)}")), asked)
        else:
            asked()

    def action_tune(self):
        e = self.app.engine
        local = [m["label"] for m in e.cfg["models"] if e.serving(m).perf_source != "n/a"]
        labels = [l for l in local if l in self.selected_models]
        if not labels:
            hidden = e.hidden()
            labels = [l for l in local if l not in hidden
                      and e.serving(e.model(l)).perf_source not in ("tuned", "seeded")]
        if not labels:
            self.notify("Tick the models to tune (every local model already has a profile here).",
                        severity="warning")
            return

        def confirmed(yes):
            if yes:
                self.app.start_or_queue(QueuedTune(labels))
        later = (f"\n\n{self.app.busy_text()}: this goes in the queue as #{len(self.app.queue) + 1}."
                 if self.app.is_busy() else "")
        self.app.push_screen(ConfirmScreen(
            f"Tune {', '.join(labels)} on {e.machine().id}? About 8-15 server starts per model "
            f"(~20-30 min each for a large model).{later}"), confirmed)

    def action_agree(self):
        e = self.app.engine
        labels = [m["label"] for m in e.cfg["models"] if m["label"] in self.selected_models]
        if not labels:
            self.app.push_screen(AgreementsScreen())
            return
        if len(labels) != 2:
            self.notify("Tick exactly two models that serve the same weights (or none, to see saved comparisons).",
                        severity="warning")
            return
        a, b = labels
        files = {engine.expand(e.model(x).get("model", "")) for x in labels}
        note = ("" if len(files) == 1 else
                "\n\n[yellow]Their model files differ[/yellow], so the comparison mixes the weights' difference with "
                "the engines'. agree is meant for the same weights on two servers or settings.")
        later = (f"\n\n{self.app.busy_text()}: this goes in the queue as #{len(self.app.queue) + 1}."
                 if self.app.is_busy() else "")

        def confirmed(yes):
            if yes:
                self.app.start_or_queue(QueuedAgree(a, b))
        self.app.push_screen(ConfirmScreen(
            f"Compare {a} (reference) with {b}? Each server in turn walks three built-in texts one token at a time "
            f"(one server at a time, after a memory check): a few minutes per model once it has loaded, longer for "
            f"a slow one. Saved walks are reused.{note}{later}"), confirmed)

    @on(Button.Pressed, "#add")
    def action_add_model(self):
        def done(label):
            if label:
                self.refresh_models(select=label)
                self.notify(f"Added {label}. Try the Smoke tier first.")
        self.app.push_screen(AddModelScreen(), done)

    @on(Button.Pressed, "#results")
    def action_results(self):
        self.app.push_screen(ResultsScreen())

    @on(Button.Pressed, "#quit")
    def quit_pressed(self):
        self.action_quit()

    def on_screen_resume(self):
        self.refresh_bindings()  # "w Runs" appears once there is a run
        self.refresh_machine()
        self.refresh_packs()
        self.refresh_models()
        self.update_estimate()   # the queue hint changes as runs start and end


# ------------------------------------------------------------------ tune
class TuneScreen(Screen):
    """Runs tune.py for some models on this machine and shows its progress."""
    BINDINGS = [
        Binding("c", "cancel", "Cancel", priority=True),
        Binding("w", "runs", "Runs", priority=True),
        Binding("escape", "back", "Setup", priority=True),
        Binding("q", "back", "Back", show=False, priority=True),
    ]
    kind = "Tune"

    def __init__(self, labels):
        super().__init__()
        self.labels = labels
        self.running = True
        self.started = time.time()
        self.current = labels[0]
        self.summary = ""
        self.waiting = None

    def check_action(self, action, parameters):
        return self.running if action == "cancel" else True

    def live_text(self):
        if self.waiting:
            return "Tune waiting for another tuieval window"
        i = self.labels.index(self.current) + 1 if self.current in self.labels else 1
        return f"Tuning {self.current} ({i}/{len(self.labels)}) · {fmt_secs(time.time() - self.started)}"

    def session_line(self):
        what = f"{time.strftime('%H:%M', time.localtime(self.started))}  Tune  {', '.join(self.labels)}"
        if self.running:
            return f"{what}  ● waiting for another tuieval window" if self.waiting else f"{what}  ● running"
        return f"{what}  {self.summary}"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="tune-status")
        yield Log(id="tune-log", max_lines=5000)
        yield Footer()

    def on_mount(self):
        e = self.app.engine
        self.status(f"Tuning {len(self.labels)} model(s) on {e.machine().id}. Each option starts the server, "
                    "runs a fixed built-in workload (short, medium and one long prompt) and keeps what is fastest without changing "
                    "answers. c cancels.")
        self.app.start_tune(self.labels, self.on_engine_event, self.finished)

    def status(self, text):
        self.query_one("#tune-status", Static).update(text)

    def write(self, text):
        self.query_one("#tune-log", Log).write_line(text)

    def on_engine_event(self, kind, **d):
        if self.app.closing:
            return
        if kind.startswith("tune_") or kind in ("model_failed", "tune_model", "model_ready", "server_facts",
                                                 "server_log", "server_stall", "machine_busy", "machine_free"):
            self.app.call_from_thread(self.handle, kind, d)

    def handle(self, kind, d):
        if kind == "machine_busy":
            self.waiting = d["holder"]
            msg = engine.holder_text(d["holder"])
            self.status(f"[yellow]Waiting:[/yellow] {msg}. c cancels.")
            self.write("waiting: " + msg)
            self.notify(f"Waiting: {msg}.", severity="warning", timeout=15)
        elif kind == "machine_free":
            self.waiting = None
            self.started = time.time()
            self.write("the machine is free; starting")
        elif kind == "tune_model":
            self.current = d["label"]
            self.write(f"\n━━ {d['label']}")
        elif kind == "model_ready":
            self.write(f"    ready after {d['load_s']:.0f}s" if d.get("load_s") else "    ready")
        elif kind == "server_stall":
            self.write("    STALL: " + d["message"])
        elif kind == "server_facts":
            self.write("    " + " · ".join(f"{k} {v}" for k, v in d["facts"].items()))
        elif kind == "tune_step" and d.get("start"):
            self.status(f"{d.get('label', '')}: server start {d['start']} of at most {d['max_starts']}")
            self.write(d["message"])
        elif kind == "tune_progress":
            self.write(d["message"])
            self.status(f"{d.get('label', '')}: {d['message'].strip()}")
        elif kind == "server_log":
            self.write("    | " + d["line"][:160])
        elif kind in ("tune_step", "tune_result", "tune_done"):
            self.write(d["message"])
        elif kind == "tune_error":
            self.write(f"[not tuned] {d['label']}: {d['message']}")

    def finished(self, summary):
        self.running = False
        self.summary = summary
        self.status("Done. " + summary + "  Esc goes back.")
        self.write("\n" + summary)
        self.refresh_bindings()
        self.app.refresh_live()
        self.notify(summary + ("" if self.is_current else "  Press w to open it."), timeout=10)
        self.app.session_finished(self)

    def action_cancel(self):
        if self.running:
            def stop():
                self.app.engine.cancel()
                self.status("Cancelling… (stopping the server)")
            self.app.ask_cancel("Cancel the tune? Models already tuned keep their profiles.", stop, confirm=False)

    def action_runs(self):
        self.app.open_sessions()

    def action_back(self):
        if self.running:
            self.notify("Tuning keeps going; the header shows its progress. Press w to come back.")
        self.app.back_to_setup(clear_models=True)


# ------------------------------------------------------------------ agree
class AgreeScreen(Screen):
    """Runs agree.py for two models (one server at a time) and shows its progress, then the comparison."""
    BINDINGS = [
        Binding("c", "cancel", "Cancel", priority=True),
        Binding("w", "runs", "Runs", priority=True),
        Binding("escape", "back", "Setup", priority=True),
        Binding("q", "back", "Back", show=False, priority=True),
    ]
    kind = "Agree"

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b
        self.running = True
        self.started = time.time()
        self.summary = ""
        self.waiting = None
        self.last = ""

    def check_action(self, action, parameters):
        return self.running if action == "cancel" else True

    def live_text(self):
        if self.waiting:
            return "Agree waiting for another tuieval window"
        return f"Agree {self.a} vs {self.b} · {fmt_secs(time.time() - self.started)}"

    def session_line(self):
        what = f"{time.strftime('%H:%M', time.localtime(self.started))}  Agree  {self.a} vs {self.b}"
        if self.running:
            return f"{what}  ● waiting for another tuieval window" if self.waiting else f"{what}  ● running"
        return f"{what}  {self.summary}"

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static(id="agree-status")
        yield Log(id="agree-log", max_lines=5000)
        yield Footer()

    def on_mount(self):
        self.status(f"Comparing {self.a} (reference) with {self.b}: each server walks the built-in texts one token "
                    "at a time, greedy, raw token ids. c cancels.")
        self.app.start_agree(self.a, self.b, self.on_engine_event, self.finished)

    def status(self, text):
        self.query_one("#agree-status", Static).update(text)

    def write(self, text):
        self.query_one("#agree-log", Log).write_line(text)

    def on_engine_event(self, kind, **d):
        if self.app.closing:
            return
        if kind in ("agree_progress", "agree_report", "model_failed", "model_ready", "server_log", "server_stall",
                    "machine_busy", "machine_free", "model_loading"):
            self.app.call_from_thread(self.handle, kind, d)

    def handle(self, kind, d):
        if kind == "machine_busy":
            self.waiting = d["holder"]
            msg = engine.holder_text(d["holder"])
            self.status(f"[yellow]Waiting:[/yellow] {msg}. c cancels.")
            self.write("waiting: " + msg)
        elif kind == "machine_free":
            self.waiting = None
            self.started = time.time()
            self.write("the machine is free; starting")
        elif kind == "model_loading":
            self.write(f"\n━━ {d.get('label', '')}: starting the server")
        elif kind == "model_ready":
            self.write(f"    ready after {d['load_s']:.0f}s" if d.get("load_s") else "    ready")
        elif kind == "server_stall":
            self.write("    STALL: " + d["message"])
        elif kind == "server_log":
            self.write("    | " + d["line"][:160])
        elif kind == "agree_progress":
            if not d.get("progress"):          # position counts update the status line only
                self.write(d["message"])
            self.status(d["message"] + "  c cancels.")
        elif kind == "agree_report":
            self.write("")
            for line in d["lines"]:
                self.write(line)
            self.query_one("#agree-log", Log).scroll_end(animate=False)

    def finished(self, summary):
        self.running = False
        self.summary = summary
        self.status(summary + "  Esc goes back.")
        self.write("\n" + summary)
        self.refresh_bindings()
        self.app.refresh_live()
        self.notify(summary + ("" if self.is_current else "  Press w to open it."), timeout=10)
        self.app.session_finished(self)

    def action_cancel(self):
        if self.running:
            def stop():
                self.app.engine.cancel()
                self.status("Cancelling… (stopping the server)")
            self.app.ask_cancel("Cancel the comparison? A model already walked keeps its saved walk.", stop,
                                confirm=False)

    def action_runs(self):
        self.app.open_sessions()

    def action_back(self):
        if self.running:
            self.notify("The comparison keeps going; the header shows its progress. Press w to come back.")
        self.app.back_to_setup(clear_models=True)


class QueuedAgree:
    kind = "Agree"

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.queued = time.time()
        self.title = f"Agree  {a} vs {b}"

    def line(self):
        return f"{self.title}  [dim]queued {time.strftime('%H:%M', time.localtime(self.queued))}[/dim]"

    def make(self, eng):
        return AgreeScreen(self.a, self.b), None


class AgreementsScreen(ModalScreen):
    """The saved comparisons (results/agreement/*.json): pick one to read its report."""
    BINDINGS = [Binding("escape", "cancel", "Close")]

    def compose(self) -> ComposeResult:
        from . import agree
        self.items = agree.saved(self.app.engine)
        with Vertical(id="agreements"):
            yield Static("[b]Saved comparisons[/b] (tuieval agree). Tick two models in Setup and press g to make one. "
                         "Esc closes.")
            if self.items:
                yield OptionList(*[f"{r['a']}  vs  {r['b']}   [dim]{r.get('date', '')}  top-1 agreement "
                                   f"{r['overall']['top1_agree']:.2%}[/dim]" for r in self.items], id="agree-list")
            else:
                yield Static("[dim]None yet.[/dim]")
            yield Log(id="agree-report", max_lines=400)

    @on(OptionList.OptionHighlighted, "#agree-list")
    def show(self, event):
        from . import agree
        log = self.query_one("#agree-report", Log)
        log.clear()
        for line in agree.report(self.items[event.option_index]):
            log.write_line(line)

    def action_cancel(self):
        self.dismiss(None)


# ------------------------------------------------------------------ add model
class AddModelScreen(ModalScreen):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        e = self.app.engine
        servers = [("Auto (.gguf → llama)", "")] + [(n, n) for n in e.cfg["servers"]]
        with Vertical(id="dialog"):
            yield Label("[b]Add a model[/b]")
            yield Static("[dim]Looking for servers running on this machine…[/dim]", id="detected-label")
            yield OptionList(id="detected")
            yield Label("GGUF path or model id")
            yield Input(placeholder="~/models/Some-Tune-Q4_K_M.gguf  or  org/model-id  or  openrouter:qwen/qwen3-32b",
                        id="model")
            yield Label("Server")
            yield Select(servers, id="server", allow_blank=False, value="")
            yield Label("Label (names the results; lowercase)")
            yield Input(placeholder="derived from the model", id="label")
            with Collapsible(title="More options: vision, thinking, tags", collapsed=True, id="more"):
                yield Checkbox("Can read images (enables vision packs)", id="vision")
                yield Checkbox("Thinking off (adds -nothink to the label)", id="nothink")
                yield Label("Tags (comma-separated, e.g. 27b, moe, q4)")
                yield Input(placeholder="optional", id="tags")
                yield Label("mmproj file (llama vision models only)")
                yield Input(placeholder="optional: ~/models/…-mmproj.gguf", id="mmproj")
            yield Static(id="error")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save", id="save", variant="success")
                yield Button("Cancel", id="cancel")

    def on_mount(self):
        self.found = {}    # model id -> the running server listing it
        self.query_one("#detected", OptionList).display = False
        threading.Thread(target=self._detect, daemon=True).start()

    def _detect(self):
        e = self.app.engine
        try:
            found = engine.detect_servers(engine.detect_ports(e.cfg))
        except Exception:   # detection is a convenience; the dialog works without it
            found = []
        self.app.call_from_thread(self._show_detected, found)

    def _show_detected(self, found):
        from . import onboard
        items = onboard.unregistered(self.app.engine.cfg, found)
        label, ol = self.query_one("#detected-label", Static), self.query_one("#detected", OptionList)
        if not items:
            label.update("[dim]No new models on running servers (LM Studio, Ollama, vLLM…). "
                         "Type a GGUF path, a model id, or openrouter:<model id>.[/dim]" if not found else
                         "[dim]Every model on the running servers is already added.[/dim]")
            return
        self.found = {mid: f for mid, f in items}
        label.update("[b]Running now[/b] [dim](enter picks one)[/dim]")
        ol.add_options([Option(f"{rich_escape(mid)}  [dim]{rich_escape(onboard.where(f))}[/dim]", id=mid)
                        for mid, f in items])
        ol.display = True

    @on(OptionList.OptionSelected, "#detected")
    def detected_picked(self, event):
        self.query_one("#model", Input).value = event.option.id
        self.query_one("#server", Select).value = ""
        self.query_one("#label", Input).focus()

    @on(Input.Changed, "#model")
    def suggest_label(self, event):
        self.query_one("#label", Input).placeholder = engine.slug(event.value) or "derived from the model"

    @on(Button.Pressed, "#save")
    @on(Input.Submitted)
    def save(self):
        get = lambda i: self.query_one(i, Input).value  # noqa: E731
        e, server = self.app.engine, self.query_one("#server", Select).value
        spec = f"{server}:{get('#model').strip()}" if e.cfg["servers"].get(server, {}).get("any_model") \
            else get("#model").strip()
        if e.cfg["servers"].get(spec.partition(":")[0], {}).get("any_model"):
            # A hosted API's model (openrouter:<id>): used this session, not written to models.toml;
            # once it has results it stays listed. Vision, tools and context come from its model list.
            try:
                label = e.resolve(spec)
            except engine.ConfigError as err:
                self.query_one("#error", Static).update(f"[red]{err}[/red]")
                return
            self.dismiss(label)
            return
        server = self.query_one("#server", Select).value or None
        model = get("#model").strip()
        if not server and not model.lower().endswith(".gguf") and not os.path.exists(os.path.expanduser(model)):
            f = self.found.get(model) or next(iter(engine.find_running(e.cfg, model)), None) if model else None
            if f:   # the running server that lists it (added to models.toml if it isn't there yet)
                server = engine.ensure_server(e.models_path, f["url"], f["port"])
                e.reload()
        try:
            label, warnings = engine.add_model(
                self.app.engine.models_path, get("#model"), server,
                get("#label") or None, self.query_one("#vision", Checkbox).value, get("#mmproj") or None,
                False if self.query_one("#nothink", Checkbox).value else None,
                [t.strip() for t in get("#tags").split(",")])
        except engine.ConfigError as err:
            self.query_one("#error", Static).update(f"[red]{err}[/red]")
            return
        for w in warnings:
            self.app.notify(w, severity="warning", timeout=8)
        self.dismiss(label)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self):
        self.dismiss(None)


PICK = "\x00pick:"   # models-list value of the "+ openrouter: any model" row (labels can't contain it)


class RemoteModelScreen(ModalScreen):
    """Pick any model a hosted API serves (e.g. OpenRouter) from its live model list."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    SHOWN = 200

    def __init__(self, server):
        super().__init__()
        self.server, self.catalogue = server, {}

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label(f"[b]Choose a {self.server} model[/b]  [dim]type to filter · ↓ then enter picks · "
                        "enter in the box takes the exact id typed[/dim]")
            yield Input(placeholder="e.g. qwen3  or  deepseek  or  qwen/qwen3-235b-a22b-2507", id="q")
            yield OptionList(id="ids")
            yield Static("[dim]Loading the model list…[/dim]", id="error")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Cancel", id="cancel")

    def on_mount(self):
        self.query_one("#q", Input).focus()
        e = self.app.engine
        def load():
            try:
                cat = e.catalogue(self.server)
                self.app.call_from_thread(self.loaded, cat, None)
            except engine.ConfigError as err:
                self.app.call_from_thread(self.loaded, {}, str(err))
        threading.Thread(target=load, daemon=True).start()

    def loaded(self, cat, err):
        self.catalogue = cat
        self.query_one("#error", Static).update(f"[red]{err}[/red]" if err else "")
        self.fill()

    @staticmethod
    def describe(mid, meta):
        price = meta.get("pricing") or {}
        try:
            cost = f"${float(price['prompt']) * 1e6:.2f}/${float(price['completion']) * 1e6:.2f} per M in/out"
        except (KeyError, TypeError, ValueError):
            cost = ""
        ctx = f"{meta['context_length'] // 1000}k ctx" if meta.get("context_length") else ""
        vision = "vision" if "image" in ((meta.get("architecture") or {}).get("input_modalities") or []) else ""
        extra = "  ".join(x for x in (ctx, cost, vision) if x)
        return f"{mid}  [dim]{extra}[/dim]"

    @on(Input.Changed, "#q")
    def fill(self, *_):
        words = self.query_one("#q", Input).value.strip().lower().split()
        hits = [(mid, meta) for mid, meta in sorted(self.catalogue.items())
                if all(w in f"{mid} {meta.get('name', '')}".lower() for w in words)]
        ids = self.query_one("#ids", OptionList)
        ids.clear_options()
        ids.add_options([Option(self.describe(mid, meta), id=mid) for mid, meta in hits[:self.SHOWN]])
        if self.catalogue:
            more = f", showing {self.SHOWN}; type more to narrow" if len(hits) > self.SHOWN else ""
            self.query_one("#error", Static).update(f"[dim]{len(hits)} of {len(self.catalogue)} models{more}[/dim]")

    @on(OptionList.OptionSelected, "#ids")
    def picked(self, event):
        self.choose(event.option.id)

    @on(Input.Submitted, "#q")
    def typed(self):
        value = self.query_one("#q", Input).value.strip()
        ids = self.query_one("#ids", OptionList)
        if value in self.catalogue or ids.option_count != 1:
            self.choose(value)
        else:   # the filter left exactly one model
            self.choose(ids.get_option_at_index(0).id)

    def choose(self, mid):
        try:
            label = self.app.engine.resolve(f"{self.server}:{mid}")
        except engine.ConfigError as err:
            self.query_one("#error", Static).update(f"[red]{err}[/red]")
            return
        self.dismiss(label)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self):
        self.dismiss(None)


class PresetsScreen(ModalScreen):
    """Load a saved selection, or save the current one (presets.toml)."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, labels, packs, repeat, tests=None):
        super().__init__()
        self.current = (labels, packs, repeat, tests or {})

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label("[b]Presets[/b]  [dim]enter loads the highlighted one[/dim]")
            yield OptionList(id="presets")
            yield Label("Save the current selection as")
            yield Input(placeholder="e.g. nightly", id="name")
            yield Static(id="error")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save", id="save", variant="success")
                yield Button("Close", id="cancel")

    def on_mount(self):
        self.presets = engine.load_presets(self.app.presets_path)
        opts = self.query_one("#presets", OptionList)
        for name, pr in self.presets.items():
            who = ", ".join(pr.get("models", [])) or ("tags " + ", ".join(pr["tags"]) if pr.get("tags") else "all models")
            opts.add_option(f"[b]{name}[/b]  [dim]{', '.join(pr.get('packs', ['all packs']))} · {who}"
                            f"{' · repeat ' + str(pr['repeat']) if pr.get('repeat') else ''}"
                            f"{' · picked tests in ' + ', '.join(pr['tests']) if pr.get('tests') else ''}[/dim]")
        if not self.presets:
            opts.add_option("[dim]No presets yet: select models and packs, then save them here.[/dim]")
            opts.disabled = True

    @on(OptionList.OptionSelected, "#presets")
    def load(self, event):
        name = list(self.presets)[event.option_index]
        labels, packs, repeat, tests = engine.resolve_preset(self.app.engine.cfg, self.presets[name],
                                                             list(self.app.engine.packs))
        self.dismiss(("load", {"models": labels, "packs": packs, "repeat": repeat, "repeat_total": True, "tests": tests}))

    @on(Button.Pressed, "#save")
    @on(Input.Submitted, "#name")
    def save(self):
        name = self.query_one("#name", Input).value.strip()
        labels, packs, repeat, tests = self.current
        err = self.query_one("#error", Static)
        if not name or not engine.LABEL_RE.match(name):
            err.update("[red]Use lowercase letters, digits, '.', '_' or '-'.[/red]")
            return
        if not labels or not packs:
            err.update("[red]Select at least one model and one pack first.[/red]")
            return
        engine.save_preset(self.app.presets_path, name, labels, packs, repeat, tests)
        self.dismiss(("saved", name))

    @on(Button.Pressed, "#cancel")
    def action_cancel(self):
        self.dismiss(None)


class ScanScreen(ModalScreen):
    """GGUFs in the model folders that aren't registered yet; tick and add."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        dirs = ", ".join(self.app.engine.cfg["defaults"].get("model_dirs", ["~/models"]))
        with Vertical(id="dialog", classes="wide"):
            yield Label(f"[b]Unregistered GGUFs[/b] in {dirs}  [dim](model_dirs in models.toml)[/dim]")
            yield SelectionList(id="found")
            yield Static(id="error")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Add selected", id="add", variant="success")
                yield Button("Cancel", id="cancel")

    def on_mount(self):
        self.found = engine.scan_models(self.app.engine.cfg)
        lst = self.query_one("#found", SelectionList)
        for i, f in enumerate(self.found):
            proj = "  [magenta]+ mmproj (vision)[/magenta]" if f["mmproj"] else ""
            lst.add_option(Selection(f"{f['model']}{proj}", i, True))
        if not self.found:
            self.query_one("#error", Static).update("Nothing new found.")

    @on(Button.Pressed, "#add")
    def add(self):
        added, errors = [], []
        for i in self.query_one("#found", SelectionList).selected:
            f = self.found[i]
            try:
                label, _ = engine.add_model(self.app.engine.models_path, f["model"], mmproj=f["mmproj"])
                added.append(label)
            except engine.ConfigError as e:
                errors.append(str(e))
        for e in errors:
            self.app.notify(e, severity="warning", timeout=8)
        self.dismiss(added)

    @on(Button.Pressed, "#cancel")
    def action_cancel(self):
        self.dismiss([])


# ------------------------------------------------------------------ run
def run_title(tier, models, packs):
    models, packs = sorted(models), sorted(packs)
    return (f"Run {tier}  {', '.join(models) if len(models) <= 2 else f'{len(models)} models'} · "
            f"{', '.join(packs) if len(packs) <= 2 else f'{len(packs)} packs'}")


def short_keys(keys, n=4):
    """A few "model/pack" pairs as "model · pack", the rest counted."""
    keys = sorted(keys)
    shown = ", ".join(k.replace("/", " · ", 1) for k in keys[:n])
    return rich_escape(shown + (f" and {len(keys) - n} more" if len(keys) > n else ""))


class QueuedRun:
    """A run waiting its turn. It's planned again when it starts, so it picks up what the runs before
    it finished; it never sets aside answers that weren't confirmed when it was queued. retest: the
    job keys to ask again from zero; leave: the ones left out."""
    kind = "Run"

    def __init__(self, sel, retest, leave, accepted, eng):
        self.sel, self.retest, self.leave, self.accepted = sel, retest, set(leave), accepted
        self.queued = time.time()
        self.replan(eng)

    def replan(self, eng):
        self.jobs, self.problem = self.plan(eng)
        jobs = self.jobs or []
        self.title = run_title(self.sel["tier"], {j.label for j in jobs}, {j.pack.label for j in jobs})
        self.est = eng.estimate_seconds(jobs)[0]

    def keys(self):
        """The "model/pack" pairs it covers."""
        return {f"{m}/{p}" for m in self.sel["models"] for p in self.sel["packs"]} - self.leave

    def deliberate(self):
        """Retest or picked questions: asked again on purpose, never treated as a duplicate."""
        return bool(self.sel.get("force") or self.sel.get("tests"))

    def drop(self, keys, eng):
        """Leave these pairs out (they're already running or queued)."""
        self.leave |= set(keys)
        self.replan(eng)

    def tests(self, eng):
        """The picked tests that are still in their packs (a pack edited while queued drops the rest)."""
        out = {}
        for p, ids in (self.sel.get("tests") or {}).items():
            pk = eng.packs.get(p)
            known = [i for i in ids if pk and any(t["id"] == i for t in pk.tests)]
            if known:
                out[p] = known
        return out

    def line(self):
        return f"{self.title}  [dim]~{fmt_secs(self.est)} · queued {time.strftime('%H:%M', time.localtime(self.queued))}[/dim]"

    def plan(self, eng):
        """(jobs, None), or (None, why it can't run) now."""
        sel = self.sel
        jobs = [j for j in eng.plan(sel["models"], sel["packs"], sel["repeat"], sel["tier"], self.retest,
                                    self.tests(eng), sel.get("stop_early") or None, sel.get("repeat_total", False))
                if j.key not in self.leave]
        waiting = [j for j in jobs if j.status == "waiting"]
        if not waiting:
            return None, "every pack left is already done"
        new = sorted({j.key for j in waiting for what, _, _ in j.discards if (j.key, what) not in self.accepted})
        if new:
            return None, (f"it would now start over {', '.join(new)}, which wasn't confirmed when it was queued. "
                          "Start it again from Setup to see why")
        return jobs, None

    def make(self, eng):
        """(RunScreen, None), or (None, why it can't start) when its turn comes."""
        jobs, problem = self.plan(eng)
        return (RunScreen(jobs, self.sel.get("parallel")), None) if jobs else (None, problem)


class QueuedTune:
    kind = "Tune"

    def __init__(self, labels):
        self.labels = labels
        self.queued = time.time()
        self.title = f"Tune  {', '.join(labels)}"

    def line(self):
        return f"{self.title}  [dim]queued {time.strftime('%H:%M', time.localtime(self.queued))}[/dim]"

    def make(self, eng):
        return TuneScreen(self.labels), None


class ChoiceScreen(ModalScreen):
    """A question with several buttons; dismisses with the picked id (None on esc)."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, question, choices):
        super().__init__()
        self.question, self.choices = question, choices

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label(self.question)
            with Horizontal(classes="dialog-buttons"):
                for cid, label, variant in self.choices:
                    yield Button(label, id=cid, variant=variant)

    @on(Button.Pressed)
    def answer(self, event):
        self.dismiss(event.button.id)

    def action_cancel(self):
        self.dismiss(None)


class RetestRow:
    """A pack whose earlier answers a start could set aside. base: its job resuming; zero: from zero."""

    def __init__(self, base, zero, finished, unfinished, choices, choice):
        self.base, self.zero, self.finished, self.unfinished = base, zero, finished, unfinished
        self.choices, self.choice = choices, choice
        self.key = base.key

    def earlier(self):
        if self.base.discards:
            return ", ".join(f"{n} {what}" for what, n, _ in self.base.discards)
        parts = [f"{self.finished} finished"] * bool(self.finished) + \
                [f"[yellow]{self.unfinished} unfinished[/yellow]"] * bool(self.unfinished)
        return ", ".join(parts)

    def happens(self):
        b = self.base
        if self.choice == "leave":
            return "not run now"
        if self.choice == "continue":
            return "skipped: already done" if b.status == "done" else f"keeps {b.done}, asks the other {b.total - b.done}"
        if b.discards:
            why = "; ".join(sorted({why for _, _, why in b.discards}))
            return f"[yellow]{why}[/yellow]; {sum(n for _, n, _ in b.discards)} → history/"
        what = "picked tests asked again" if self.zero.redo else "asked again"
        return f"{what}; {self.finished + self.unfinished} → history/"


CHOICE_TEXT = {"zero": "[b red]Zero[/b red]", "continue": "[b green]Continue[/b green]", "leave": "[dim]Leave out[/dim]"}


def retest_rows(eng, labels, packs, repeat, tier, picks, force, total=False):
    """(rows, rerun): the packs Start would set earlier answers aside for, or could. rerun: Retest is
    off but everything selected is done, so Start runs it again. A pack whose questions or settings
    changed can't continue (Zero or Leave out); with Retest every pack with answers starts at Zero,
    without it a pack that can resume continues."""
    base = eng.plan(labels, packs, repeat, tier, False, picks, total=total)
    zero = {j.key: j for j in eng.plan(labels, packs, repeat, tier, True, picks, total=total)}
    rerun = not force and not any(j.status == "waiting" for j in base)
    rows = []
    for b in base:
        z = zero[b.key]
        if z.status != "waiting":
            continue
        finished, unfinished = eng.set_aside(z)
        if b.discards:
            rows.append(RetestRow(b, z, finished, unfinished, ["zero", "leave"], "zero"))
        elif (force or rerun) and (finished or unfinished):
            rows.append(RetestRow(b, z, finished, unfinished, ["zero", "continue"],
                                  "zero" if force or b.status == "done" else "continue"))
    return rows, rerun


class RetestScreen(ModalScreen):
    """Start's confirm when earlier answers would be set aside: a choice per model · pack. Dismisses
    with {job key: "zero" | "continue" | "leave"}, or None on cancel."""
    BINDINGS = [Binding("space", "toggle", "Toggle"), Binding("a", "all('zero')", "All from zero"),
                Binding("c", "all('continue')", "All continue"), Binding("escape", "cancel", "Cancel")]

    def __init__(self, rows, force, rerun):
        super().__init__()
        self.rows, self.force, self.rerun = rows, force, rerun

    def compose(self) -> ComposeResult:
        if self.force:
            title = ("[b]Retest: choose what each pack does.[/b] Zero asks every question again; Continue keeps "
                     "what's answered and asks the rest.")
        elif self.rerun:
            title = ("[b]Everything selected has results.[/b] Choose which packs to ask again (Zero) and which "
                     "to keep (Continue).")
        else:
            title = ("[b]These packs can't continue:[/b] their earlier answers ran with other questions or "
                     "settings. Start them from zero, or leave them out (put the setting back in models.toml "
                     "to resume).")
        with Vertical(id="dialog", classes="wide"):
            yield Static(title)
            yield DataTable(id="choices", cursor_type="row", zebra_stripes=True)
            yield Static("[dim]space toggles the highlighted row · a all from zero · c all continue · "
                         "Zero: earlier answers go to results/<model>/history/ (kept, not counted)[/dim]")
            with Horizontal(classes="dialog-buttons"):
                yield Button(self.start_label(), id="start", variant="primary")
                yield Button("Cancel", id="cancel")

    def on_mount(self):
        t = self.query_one(DataTable)
        t.add_column("Choice", key="choice", width=10)
        t.add_column("Model", key="model")
        t.add_column("Pack", key="pack")
        t.add_column("Earlier answers", key="earlier")
        t.add_column("What happens", key="happens")
        for r in self.rows:
            t.add_row(CHOICE_TEXT[r.choice], r.base.label, r.base.pack.label, r.earlier(), r.happens(), key=r.key)
        self.update_start()
        t.focus()

    def redraw(self, r):
        t = self.query_one(DataTable)
        t.update_cell(r.key, "choice", CHOICE_TEXT[r.choice])
        t.update_cell(r.key, "happens", r.happens(), update_width=True)
        self.update_start()

    def start_label(self):
        n = collections.Counter(r.choice for r in self.rows)
        parts = [f"{n[c]} {w}" for c, w in (("zero", "from zero"), ("continue", "continue"), ("leave", "left out"))
                 if n[c]]
        return f"Start ({', '.join(parts)})"

    def update_start(self):
        button = self.query_one("#start", Button)
        button.label = self.start_label()
        button.refresh(layout=True)

    def action_toggle(self):
        t = self.query_one(DataTable)
        if not self.rows:
            return
        r = self.rows[t.cursor_row]
        r.choice = r.choices[(r.choices.index(r.choice) + 1) % len(r.choices)]
        self.redraw(r)

    def action_all(self, choice):
        for r in self.rows:
            if choice in r.choices:
                r.choice = choice
                self.redraw(r)

    def action_cancel(self):
        self.dismiss(None)

    @on(Button.Pressed)
    def answer(self, event):
        self.dismiss({r.key: r.choice for r in self.rows} if event.button.id == "start" else None)


class ConfirmScreen(ModalScreen):
    """Yes or no; No has the focus, so Enter by reflex changes nothing. y: yes; n or Esc: no
    (and no_keys, e.g. the key that opened it, pressed again)."""
    BINDINGS = [Binding("y", "answer(True)", "Yes", show=False), Binding("n", "answer(False)", "No", show=False),
                Binding("escape", "answer(False)", "No", show=False)]

    def __init__(self, question, no_keys=()):
        super().__init__()
        self.question = question
        self.no_keys = no_keys

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Label(self.question)
            with Horizontal(classes="dialog-buttons"):
                yield Button("Yes (y)", id="yes", variant="error")
                yield Button("No (n)", id="no")

    def on_mount(self):
        self.query_one("#no", Button).focus()

    def on_key(self, event):
        if event.key in self.no_keys:
            event.stop()
            self.dismiss(False)

    def action_answer(self, yes):
        self.dismiss(yes)

    @on(Button.Pressed)
    def answer(self, event):
        self.dismiss(event.button.id == "yes")


def _words(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def test_note(t):
    """What a test's row shows after its id: the description's words the id doesn't already say,
    and the category unless the id or description already names it."""
    desc, ids = str(t.get("description") or ""), [w for w in _words(t["id"]) if not re.fullmatch(r"v\d+", w)]
    note = desc
    tokens = list(re.finditer(r"[a-z0-9]+", desc.lower()))
    if set(w.group() for w in tokens) <= set(_words(t["id"])):
        note = ""                                   # the id in other words
    elif len(ids) > 1:                              # "normal entry #1, pretty JSON" for normal-entry-1-v1
        n = 0
        while n < len(tokens) and n < len(ids) and tokens[n].group() == ids[n]:
            n += 1
        if n == len(ids):
            note = desc[tokens[n - 1].end():].strip(" ,;:·-#")
    cat = str(t.get("category") or "")
    said = " ".join(_words(t["id"]) + _words(note))
    if cat and " ".join(_words(cat)) not in said:
        note = f"{note} · {cat}" if note else cat
    return note


class PickTestsScreen(ModalScreen):
    """Pick which tests of one pack run. Dismisses with the ticked ids in pack order (empty = the
    tier's usual tests), or None to keep the current pick."""
    BINDINGS = [Binding("escape", "cancel", "Cancel"),
                Binding("space", "toggle", "Tick", show=False),
                Binding("a", "toggle_shown", "Tick all shown")]

    def __init__(self, pack, chosen):
        super().__init__()
        self.pack, self.chosen, self.shown = pack, set(chosen), []

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label(f"[b]Pick tests: {rich_escape(self.pack.label)}[/b]\n[dim]space ticks · a ticks all shown · "
                        "type to filter, enter to go to the list · none ticked = the tier's usual tests[/dim]")
            yield Input(placeholder="filter by id, description or category", id="pick-filter")
            yield OptionList(id="pick-tests")
            yield Static(id="pick-count")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Use these", id="pick-apply", variant="success")
                yield Button("Clear (usual tests)", id="pick-clear")
                yield Button("Cancel", id="pick-cancel")

    def on_mount(self):
        self.fill("")
        self.query_one("#pick-tests").focus()

    def row(self, t):
        on = t["id"] in self.chosen
        mark = "[b green]\\[✓][/]" if on else "[dim]\\[ ][/dim]"
        tid = f"[b]{rich_escape(t['id'])}[/b]" if on else rich_escape(t["id"])
        note = test_note(t)
        added = self.app.engine.test_dates.text(self.pack.name, t["id"])
        return f"{mark} {diff_badge(t.get('difficulty', 'unrated'))} {tid}" + (f"  [dim]{rich_escape(note)}[/dim]" if note else "") \
            + (f"  [dim]added {added}[/dim]" if added else "")

    def fill(self, text):
        ol = self.query_one("#pick-tests", OptionList)
        ol.clear_options()
        text = text.lower()
        self.shown = [t for t in self.pack.tests
                      if text in " ".join(str(t.get(k, "")) for k in ("id", "description", "category")).lower()]
        ol.add_options([Option(self.row(t), id=t["id"]) for t in self.shown])
        if self.shown:
            ol.highlighted = 0
        self.count()

    def count(self):
        shown = f"  [dim]({len(self.shown)} shown)[/dim]" if len(self.shown) != len(self.pack.tests) else ""
        self.query_one("#pick-count", Static).update(
            (f"[b]{len(self.chosen)}[/b] of {len(self.pack.tests)} ticked" if self.chosen
             else "[dim]None ticked: the tier's usual tests run.[/dim]") + shown)

    def redraw(self, indexes):
        ol = self.query_one("#pick-tests", OptionList)
        for i in indexes:
            ol.replace_option_prompt_at_index(i, self.row(self.shown[i]))
        self.count()

    def action_toggle(self):
        ol = self.query_one("#pick-tests", OptionList)
        if not ol.has_focus or ol.highlighted is None:
            return
        self.chosen.symmetric_difference_update({self.shown[ol.highlighted]["id"]})
        self.redraw([ol.highlighted])

    @on(OptionList.OptionSelected, "#pick-tests")
    def selected(self, event):   # enter on a row ticks it too
        self.chosen.symmetric_difference_update({event.option.id})
        self.redraw([event.option_index])

    def action_toggle_shown(self):
        """Tick every shown test, or untick them all when they're all ticked."""
        if self.query_one("#pick-filter", Input).has_focus:
            return
        ids = {t["id"] for t in self.shown}
        if ids <= self.chosen:
            self.chosen -= ids
        else:
            self.chosen |= ids
        self.redraw(range(len(self.shown)))

    def check_action(self, action, parameters):
        # while typing in the filter, space and a are text
        if action in ("toggle", "toggle_shown") and self.query_one("#pick-filter", Input).has_focus:
            return None
        return True

    @on(Input.Changed, "#pick-filter")
    def filter_changed(self, event):
        self.fill(event.value)

    @on(Input.Submitted, "#pick-filter")
    def to_list(self):
        self.query_one("#pick-tests").focus()

    @on(Button.Pressed, "#pick-apply")
    def apply(self):
        self.dismiss([t["id"] for t in self.pack.tests if t["id"] in self.chosen])

    @on(Button.Pressed, "#pick-clear")
    def clear(self):
        self.dismiss([])

    @on(Button.Pressed, "#pick-cancel")
    def action_cancel(self):
        self.dismiss(None)


class ModelPickScreen(ModalScreen):
    """Pick which models Per question compares. Dismisses with a set of labels (empty = all) or None."""
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, models, counts, chosen):
        super().__init__()
        self.models, self.counts, self.chosen = models, counts, set(chosen)

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label("[b]Compare models[/b]  [dim]space ticks · type to filter · none ticked = all[/dim]")
            yield Input(placeholder="filter by name", id="pick-filter")
            yield SelectionList(id="pick-models")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Compare", id="pick-apply", variant="success")
                yield Button("Clear (all models)", id="pick-clear")
                yield Button("Cancel", id="pick-cancel")

    def on_mount(self):
        self.fill("")
        self.query_one("#pick-models").focus()

    def fill(self, text):
        sl = self.query_one("#pick-models", SelectionList)
        sl.clear_options()
        for m in self.models:
            if text.lower() in m.lower():
                sl.add_option(Selection(f"{m}  [dim]{self.counts.get(m, 0)} questions[/dim]", m, m in self.chosen))
        if sl.option_count:
            sl.highlighted = 0  # otherwise the first space press does nothing

    @on(Input.Changed, "#pick-filter")
    def filter_changed(self, event):
        self.fill(event.value)

    @on(SelectionList.SelectionToggled, "#pick-models")
    def toggled(self, event):
        m = event.selection.value
        self.chosen.symmetric_difference_update({m})

    @on(Button.Pressed, "#pick-apply")
    @on(Input.Submitted, "#pick-filter")
    def apply(self):
        self.dismiss(set(self.chosen))

    @on(Button.Pressed, "#pick-clear")
    def clear(self):
        self.dismiss(set())

    @on(Button.Pressed, "#pick-cancel")
    def action_cancel(self):
        self.dismiss(None)


class SessionsScreen(ModalScreen):
    """The queue (next first), then this session's runs and tunes, newest first; picking a run reopens it."""
    BINDINGS = [Binding("escape", "cancel", "Close"), Binding("w", "cancel", "Close", show=False),
                Binding("delete", "remove", "Remove from queue"),
                Binding("shift+up", "move(-1)", "Earlier"), Binding("shift+down", "move(1)", "Later")]
    QUEUE_ACTIONS = {"remove", "move"}

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Label(id="sessions-title")
            yield OptionList(id="sessions")

    def on_mount(self):
        self.fill()

    def check_action(self, action, parameters):
        return bool(self.app.queue) if action in self.QUEUE_ACTIONS else True

    def fill(self, keep=None):
        """(Re)build the list; keep = the queued item to leave highlighted."""
        app = self.app
        ol = self.query_one("#sessions", OptionList)
        ol.clear_options()
        hint = "enter opens · esc closes"
        if app.queue:
            hint += " · del removes · shift+↑/↓ moves"
            ol.add_option(Option("[b]Queued[/b] [dim](runs top to bottom, one at a time, after the "
                                 "current one)[/dim]", disabled=True))
            for i, item in enumerate(app.queue):
                ol.add_option(Option(f"  ⏳ #{i + 1}  {item.line()}", id=f"q{i}"))
            ol.add_option(Option("[b]This session[/b]", disabled=True))
        for i, sess in reversed(list(enumerate(app.sessions))):
            ol.add_option(Option(sess.session_line(), id=f"s{i}"))
        self.query_one("#sessions-title", Label).update(f"[b]Runs in this session[/b]  [dim]{hint}[/dim]")
        target = f"q{app.queue.index(keep)}" if keep in app.queue else None
        idx = next((k for k in range(ol.option_count) if not ol.get_option_at_index(k).disabled
                    and (target is None or ol.get_option_at_index(k).id == target)), None)
        if idx is not None:
            ol.highlighted = idx
        self.refresh_bindings()

    def highlighted_queue_index(self):
        ol = self.query_one("#sessions", OptionList)
        if ol.highlighted is None:
            return None
        oid = ol.get_option_at_index(ol.highlighted).id or ""
        return int(oid[1:]) if oid.startswith("q") else None

    def action_remove(self):
        i = self.highlighted_queue_index()
        if i is None:
            self.notify("Highlight a queued item (⏳) to remove it.")
            return
        item = self.app.queue.pop(i)
        self.notify(f"Removed from the queue: {item.title}")
        self.app.refresh_live()
        self.fill(self.app.queue[min(i, len(self.app.queue) - 1)] if self.app.queue else None)

    def action_move(self, delta):
        i = self.highlighted_queue_index()
        if i is None:
            return
        q = self.app.queue
        k = i + delta
        if 0 <= k < len(q):
            q[i], q[k] = q[k], q[i]
            self.fill(q[k])

    @on(OptionList.OptionSelected)
    def pick(self, event):
        oid = event.option.id
        if oid.startswith("s"):
            self.dismiss(self.app.sessions[int(oid[1:])])
        else:
            self.notify("Queued: it starts by itself when the ones before it finish.")

    def action_cancel(self):
        self.dismiss(None)


class RunScreen(Screen):
    # priority: these work whichever pane has focus (the text panes would otherwise swallow keys)
    BINDINGS = [
        Binding("k", "skip_model", "Skip model", priority=True),
        Binding("x", "remove_job", "Remove from run", priority=True),
        Binding("c", "cancel_all", "Cancel all", priority=True),
        Binding("f", "toggle_follow", "Pause scroll", priority=True),
        Binding("v", "watch_next", "Next model", priority=True),
        Binding("y", "copy_reasoning", "Copy reasoning", priority=True),
        Binding("n", "new_run", "More evals", priority=True),
        Binding("r", "results", "Results", priority=True),
        Binding("w", "runs", "Runs", priority=True),
        Binding("escape", "back", "Setup", priority=True),
        Binding("q", "back", "Back", show=False, priority=True),
    ]
    kind = "Run"
    LIVE_ONLY = {"skip_model", "remove_job", "cancel_all", "toggle_follow"}
    DONE_ONLY = set()

    def __init__(self, jobs, parallel=None):
        super().__init__()
        self.jobs = jobs
        self.parallel = parallel      # models at a time (None: this machine's parallel_models)
        self.watch = None             # the model whose answers stream (several run at a time)
        self.running = True
        self.follow = True
        self.buf = {"reasoning": [], "answer": []}
        self.buf_lock = threading.Lock()
        self.streamed = {"reasoning": [], "answer": []}   # the watched answer so far, untrimmed (for y)
        self.streamed_whole = False                        # from its start (not joined midway with v)
        self.req_live = {}                    # model label -> its request now: phase, ~tokens, started, last token
        self.started = time.time()
        self.req_started = None
        self.req_tokens = 0
        self.current = ""
        self.req_first = None
        self.stats = []
        self.spr, self.rough = None, set()   # job key -> expected seconds per answer (ETA), rough ones
        self.live = {}                        # job key -> seconds per answer in this session
        self.mem = {}
        self.outcome = ""  # "Finished" or "Cancelled" once the queue is done
        self.ended = None
        self.recent_entries = {}  # Recent results row key -> answer (for AnswerScreen)
        self.waiting = None       # set while another tuieval window holds the machine
        self.failed_packs = {}    # label -> [pack labels] failed, waiting to be reported in one notice
        self.server_logs = {}     # label -> its server log, for failure notices
        self.total = sum(j.total for j in jobs if j.status in ("waiting", "done"))   # done: finished earlier

    def notify_failure(self, label, message, model=False):
        """One notice per failure: what went wrong, which packs it took down, and where to look.
        Packs a failed model never ran are folded into the model's notice."""
        packs = self.failed_packs.pop(label, [])
        if not packs and not model:
            return   # already reported with the model's failure
        message = message.removeprefix(f"{label}: ")
        reason, _, rest = message.partition(" (see ")
        reason = reason.rstrip(".")
        lines = [reason[:1].upper() + reason[1:] + "."]
        if packs:
            shown = " · ".join(packs[:4]) + (f" · and {len(packs) - 4} more" if len(packs) > 4 else "")
            lines.append(f"{'Skipped' if model else 'Failed'} ({len(packs)}): {shown}")
        log = self.server_logs.get(label)
        if log:
            root = self.app.engine.root + os.sep
            home = os.path.expanduser("~") + os.sep
            lines.append("Server log: " + (log[len(root):] if log.startswith(root) else
                                           "~/" + log[len(home):] if log.startswith(home) else log))
        title = f"{label} didn't start" if "while loading" in message or "not found" in message else \
            f"{label} failed" if model else f"{label}: pack failed"
        self.notify("\n".join(lines), title=title, severity="error", timeout=30)

    def check_action(self, action, parameters):
        if action == "watch_next":
            return self.running and self.side_by_side
        if action == "remove_job":   # only while something is left to remove
            return self.running and any(self.app.engine.removable(j) is None for j in self.jobs)
        if action in self.LIVE_ONLY:
            return self.running
        if action in self.DONE_ONLY:
            return not self.running
        return True

    @property
    def side_by_side(self):
        """Several models run at a time in this run."""
        return self.app.engine.models_at_once({j.label for j in self.jobs if j.status != "skipped"}, self.parallel) > 1

    def active(self):
        """Models being loaded or run now, in queue order."""
        return list(dict.fromkeys(j.label for j in self.jobs if j.status in ("loading", "running")))

    def counts(self):
        return (sum(j.done for j in self.jobs), sum(j.passed for j in self.jobs), sum(j.failed for j in self.jobs))

    def live_text(self):
        if self.waiting:
            return f"{self.jobs[0].tier.title()} run waiting for another tuieval window"
        done = self.counts()[0]
        return f"Running {self.jobs[0].tier}: {done:,}/{self.total:,} · {fmt_secs(time.time() - self.started)}"

    def session_line(self):
        what = (f"{time.strftime('%H:%M', time.localtime(self.started))}  "
                + run_title(self.jobs[0].tier, {j.label for j in self.jobs}, {j.pack.label for j in self.jobs}))
        done, passed, failed = self.counts()
        if self.running:
            if self.waiting:
                return f"{what}  ● waiting for another tuieval window"
            return f"{what}  ● running {done:,}/{self.total:,}"
        return f"{what}  {self.outcome} {passed} ✓ {failed} ✗ in {fmt_secs(self.ended - self.started)}"

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="top"):
            yield Static(id="overall")
            yield ProgressBar(id="bar", show_eta=False)
            yield DataTable(id="queue", cursor_type="row", zebra_stripes=True)
        yield Static(id="current")
        with Horizontal(id="done-bar"):
            yield Button("New run  [n]", id="done-new", variant="success")
            yield Button("Results  [r]", id="done-results")
            yield Button("Runs  [w]", id="done-runs")
        with Horizontal(id="streams"):
            with Vertical(classes="stream"):
                yield Label("[b]Reasoning[/b]")
                yield StreamView(id="reasoning")
            with Vertical(classes="stream"):
                yield Label("[b]Answer[/b]")
                yield StreamView(id="answer")
        with TabbedContent(id="tabs"):
            with TabPane("Recent results", id="tab-recent"):
                yield DataTable(id="recent", cursor_type="row", zebra_stripes=True)
            with TabPane("Server log", id="tab-server"):
                yield Log(id="serverlog", max_lines=2000)
            with TabPane("Events", id="tab-events"):
                yield Log(id="events", max_lines=2000)
        yield Footer()

    def on_mount(self):
        self._queue_follow, self._queue_y = True, None   # follow_queue
        q = self.query_one("#queue", DataTable)
        for label, key in (("Model", "model"), ("Eval", "suite"), ("Status", "status"), ("Progress", "progress"),
                           ("✓", "pass"), ("✗", "fail"), ("Time", "time"), ("Note", "note")):
            q.add_column(label, key=key)
        for j in self.jobs:
            ep = self.app.engine.endpoint(j.model)
            name = f"{j.label}  [magenta]{quant_text(ep)}[/magenta] [dim]via {ep['tag']}[/dim]" if ep else j.label
            q.add_row(name, j.pack.label, "", "", "", "", "", "", key=j.key)
            self.update_job(j)
        r = self.query_one("#recent", DataTable)
        for label, key in (("", "mark"), ("Level", "level"), ("Test", "test"), ("Model", "model"), ("Tokens", "tokens"),
                           ("TTFT", "ttft"), ("tok/s", "tps"), ("Secs", "secs"), ("Reason", "reason")):
            r.add_column(label, key=key)
        self.query_one("#bar", ProgressBar).update(total=max(self.total, 1), progress=0)
        self.set_interval(0.1, self.flush_streams)
        self.set_interval(1.0, self.tick)
        self.app.start_run(self.jobs, self.on_engine_event, self.parallel)
        self.tick()

    # -- events from the engine thread
    def on_engine_event(self, kind, **d):
        if self.app.closing:
            return  # the app is shutting down; the UI thread may be waiting on the engine
        if kind in ("request_started", "model_loading") and self.watch not in self.active():
            self.watch = d["job"].label if "job" in d else d["label"]   # follow the next model streaming
        if kind in ("request_started", "server_retry"):   # here, not in handle(): deltas follow at once
            with self.buf_lock:
                self.req_live[d["job"].label if "job" in d else d["label"]] = {
                    "phase": "waiting", "tokens": 0, "started": time.time(), "last": None}
        elif kind == "request_done":
            with self.buf_lock:
                self.req_live.pop(d["job"].label, None)
        if kind == "delta":  # very frequent: buffer, flushed every 100 ms on the UI thread
            with self.buf_lock:
                lv = self.req_live.get(d.get("label"))
                if lv:
                    lv["phase"] = "thinking" if d["stream"] == "reasoning" else "answering"
                    lv["tokens"] += max(1, len(d["text"]) // 4)
                    lv["last"] = time.time()
            if d.get("label", self.watch) != self.watch:
                return       # another model running alongside: v switches to it
            with self.buf_lock:
                self.buf[d["stream"]].append(d["text"])
            return
        self.app.call_from_thread(self.handle, kind, d)

    def flush_streams(self):
        with self.buf_lock:
            parts = {k: "".join(v) for k, v in self.buf.items()}
            for v in self.buf.values():
                v.clear()
        for stream, text in parts.items():
            if text:
                self.streamed[stream].append(text)
                self.query_one(f"#{stream}", StreamView).append(text, self.follow)
                self.req_tokens += max(1, len(text) // 4)
                if self.req_first is None and self.req_started:
                    self.req_first = time.time()

    def event(self, text):
        self.query_one("#events", Log).write_line(time.strftime("%H:%M:%S ") + text)

    def watched(self, kind, d):
        """Whether an event belongs to the streaming model (always, with one model at a time)."""
        label = d["job"].label if "job" in d else d.get("label")
        return label is None or label == self.watch or not self.side_by_side

    def handle(self, kind, d):
        if kind == "request_started" and not self.watched(kind, d):
            pass         # another model running alongside: its rows still show in Recent results
        elif kind == "request_started":
            self.flush_streams()
            self.query_one("#reasoning", StreamView).clear()
            self.query_one("#answer", StreamView).clear()
            self.streamed, self.streamed_whole = {"reasoning": [], "answer": []}, True
            self.req_started, self.req_tokens, self.req_first = time.time(), 0, None
            job = d["job"]
            rep_note = f" · repeat {d['repeat'] + 1}/{job.repeat}" if job.repeat > 1 else ""
            self.current = (f"[b]{rich_escape(job.label)}[/b] · {rich_escape(job.pack.label)} · test "
                            f"{job.done + 1}/{job.total}{rep_note}"
                            f"{'  [magenta]🖼 image[/magenta]' if d['has_image'] else ''}\n"
                            f"{diff_badge(d.get('difficulty', 'unrated'))}  {rich_escape(d['test'])}")
        elif kind == "request_done":
            if self.watched(kind, d):
                self.flush_streams()
            job, r = d["job"], d["record"]
            mark = "[green]✓[/green]" if r["pass"] else "[red]✗[/red]"
            recent = self.query_one("#recent", DataTable)
            # follow new rows unless you're browsing an older one
            at_end = not recent.has_focus or recent.cursor_row >= recent.row_count - 1
            calls = f"  [cyan]→ {r['tool_calls'][0]['name']}()[/cyan]" if r.get("tool_calls") else ""
            row_key = recent.add_row(mark, diff_badge(r.get("difficulty", "unrated")), rich_escape(r["description"][:50]), job.label,
                           str(r.get("completion_tokens") or ""),
                           (f"{r['ttft_s']:.1f}" + (" ⟲" if r.get("cached_tokens") else ""))
                           if r.get("ttft_s") is not None else "",
                           f"{r['gen_tps']:.0f}" if r.get("gen_tps") else "", f"{r['total_s']:.0f}",
                           rich_escape(r["reason"][:90]) + calls
                           + (f"  [red]copy of repeat {r['identical_to_repeat'] + 1}[/red]"
                              if r.get("identical_to_repeat") is not None else ""))
            self.stats.append(r)
            if r.get("total_s"):
                self.live.setdefault(job.key, []).append(r["total_s"])
            self.recent_entries[row_key] = {"model": job.label, "pack": job.pack.name, "record": r,
                                            "pack_fp": job.pack.fingerprint}
            if recent.row_count > 500:
                oldest = next(iter(recent.rows))
                recent.remove_row(oldest)
                self.recent_entries.pop(oldest, None)
            if self.follow and at_end:
                recent.move_cursor(row=recent.row_count - 1)
            if job:
                self.update_job(job)
            if self.watched(kind, d):
                self.req_started = None
            self.update_overall()
        elif kind == "jobs_added":
            q = self.query_one("#queue", DataTable)
            for j in d["jobs"]:
                if j.key not in q.rows:
                    q.add_row(j.label, j.pack.label, "", "", "", "", "", "", key=j.key)
                self.update_job(j)
                self.total += j.total
            self.query_one("#bar", ProgressBar).update(total=max(self.total, 1))
            self.event(f"added to this run: {', '.join(j.key for j in d['jobs'])}")
            self.refresh_bindings()
            self.update_overall()
        elif kind in ("job_started", "job_update", "job_done"):
            job = d["job"]
            self.update_job(job)
            self.refresh_bindings()   # x shows while a pack can still be removed
            if kind == "job_started" and d.get("resumed"):
                earlier = (f" ({fmt_secs(d['earlier_s'])} over {d['sittings']} earlier sitting(s))"
                           if d.get("sittings") else "")
                self.event(f"{job.key}: resuming after {d['resumed']} finished requests{earlier}")
            if kind == "job_done":
                self.event(f"{job.key}: {job.status} {job.note}")
                for screen in self.app.screen_stack:  # a Results screen open during the run picks it up
                    if isinstance(screen, ResultsScreen):
                        screen.reload(f"{job.label} · {job.pack.label} finished; results refreshed.")
                if job.status == "failed":
                    # A model that fails to start fails all its packs at once, followed by model_failed:
                    # collect them so one notice covers the lot instead of one per pack.
                    first = job.label not in self.failed_packs
                    self.failed_packs.setdefault(job.label, []).append(job.pack.label)
                    if first:
                        self.set_timer(1.0, lambda label=job.label, note=job.note: self.notify_failure(label, note))
            self.update_overall()
        elif kind == "machine_busy":
            self.waiting = d["holder"]
            msg = engine.holder_text(d["holder"])
            self.current = f"[yellow]Waiting:[/yellow] {msg}.\n[dim]c cancels.[/dim]"
            self.event("waiting: " + msg)
            self.notify(f"Waiting: {msg}.", severity="warning", timeout=15)
        elif kind == "machine_free":
            self.waiting = None
            self.started = time.time()   # the run's clock starts when it really starts
            self.current = "The other window finished; starting…"
            self.event("the machine is free; starting")
        elif kind == "model_loading":
            self.event(f"{d['label']}: starting server")
            if d.get("log"):
                self.server_logs[d["label"]] = d["log"]
            self.query_one("#serverlog", Log).write_line(self.log_prefix(d) + f"$ {' '.join(d['command'])}")
            if self.watched(kind, d):
                self.current = f"Loading [b]{d['label']}[/b]…"
                self.query_one("#reasoning", StreamView).clear()
                self.query_one("#answer", StreamView).clear()
        elif kind == "model_waiting":
            self.event(f"[yellow]{d['message']}[/yellow]")
        elif kind == "server_log":
            self.query_one("#serverlog", Log).write_line(self.log_prefix(d) + d["line"])
        elif kind == "server_stall":
            self.event(f"[bold red]STALL[/bold red] {d['message']}")
            self.notify(d["message"], severity="error", timeout=30)
        elif kind == "server_facts":
            facts = " · ".join(f"{k} {v}" for k, v in d["facts"].items())
            self.event(f"{d['label']}: {facts}")
            if d["facts"].get("memory_limit") == "live-available":
                self.notify(f"{d['label']} sized itself by the memory free at startup ({facts}). "
                            "Other open apps are costing it speed.", severity="warning", timeout=12)
        elif kind == "model_ready":
            loaded = f" in {d['load_s']:.0f}s" if d.get("load_s") else ""
            self.event(f"{d['label']}: ready as {d['ids']}{loaded}")
            if self.watched(kind, d):
                self.current = f"[b]{d['label']}[/b] ready{loaded}, starting evals…"
        elif kind == "resource":
            self.mem[d["label"]] = d["rss_mb"]
        elif kind == "server_retry":
            self.event(f"[yellow]{d['message']}[/yellow]")
        elif kind == "model_failed":
            self.event(f"{d['label']}: FAILED: {d['message']}")
            if "by user" not in d["message"]:
                self.notify_failure(d["label"], d["message"], model=True)
        elif kind == "prompt_reused":
            label, pack, tokens = d["label"], d["pack"], d["tokens"]
            if d.get("hosted"):
                msg = (f"{label} · {pack}: the provider reused {tokens} cached prompt tokens from an earlier request. "
                       "Hosted APIs cache shared prompt openings and it can't be switched off; the answer is computed "
                       "the same way, but its TTFT is left out of the speed numbers. Marked ⟲ in Recent results.")
            else:
                msg = (f"{label} · {pack}: the server reused {tokens} prompt tokens from an earlier "
                       f"request, so answers aren't computed from scratch. Set request = {{ cache_prompt = false }} "
                       f"(or its equivalent) under [servers.{d['server']}] in models.toml.")
            self.event("[bold yellow]REUSE[/bold yellow] " + msg)
            self.notify(msg, severity="warning", timeout=20)
        elif kind == "identical_answer":
            msg = (f"{d['label']} · {d['pack']} · {rich_escape(d['test'])}: repeat {d['repeat'] + 1} is an exact copy of repeat "
                   f"{d['same'] + 1}, so the server may be returning cached answers rather than fresh ones.")
            self.event("[bold red]COPY[/bold red] " + msg)
            self.notify(msg, severity="error", timeout=20)

        elif kind == "verdicts":
            for h in d["changes"]:
                msg = f"{h['model']} · {h['use_case']}: {h.get('previous') or 'new'} → {h['status']}"
                self.event("verdict " + msg)
                self.notify(msg, title="Verdict", timeout=15,
                            severity="error" if h["status"] == "FAIL" else "information")
        elif kind == "queue_done":
            self.running = False
            self.waiting = None
            self.req_started = None
            self.ended = time.time()
            self.outcome = "Cancelled" if d["cancelled"] else "Finished"
            done = sum(j.status == "done" for j in self.jobs)
            failed = sum(j.status == "failed" for j in self.jobs)
            self.current = (f"[b]{self.outcome}[/b] in {fmt_secs(self.ended - self.started)}: "
                            f"{done} done, {failed} failed.")
            self.event("queue finished")
            self.query_one("#done-bar").display = True
            self.refresh_bindings()
            self.app.refresh_live()
            self.notify(f"Run {self.outcome.lower()}. " +
                        ("Press r for results, n for a new run." if self.is_current else "Press w to open it."),
                        timeout=10)
            self.app.session_finished(self)
        self.refresh_current()

    def log_prefix(self, d):
        return f"[{d['label']}] " if self.side_by_side and d.get("label") else ""

    def update_job(self, j):
        q = self.query_one("#queue", DataTable)
        style = STATUS_STYLE.get(j.status, "")
        elapsed = (j.finished or time.time()) - j.started if j.started else 0
        elapsed += sum(s.get("wall_s") or 0 for s in j.earlier)   # a resumed pack: its earlier sittings too
        # update_width: columns start at their header's width; "12" under ✓ would otherwise show as "1"
        status = f"[{style}]{j.status}[/{style}]" + (self.live_note(j.label) if j.status == "running" else "")
        for col, value in (("status", status),
                           ("progress", f"{j.done}/{j.total}" if j.status != "skipped" or j.done else ""),
                           ("pass", f"[green]{j.passed}[/green]" if j.passed else ""),
                           ("fail", f"[red]{j.failed}[/red]" if j.failed else ""),
                           ("time", fmt_secs(elapsed) if elapsed else ""),
                           ("note", short_note(j.note))):
            q.update_cell(j.key, col, value, update_width=True)

    def live_note(self, label):
        """What a running model's request is doing now, so a slow model doesn't look stuck: waiting for
        its first token, or thinking/answering with ~tokens so far, and how long it's been quiet."""
        with self.buf_lock:
            lv = dict(self.req_live.get(label) or {})
        if not lv:
            return ""
        now = time.time()
        if lv["last"] is None:
            return f" [dim]· waiting {fmt_secs(now - lv['started'])}[/dim]"
        note = f" [dim]· {lv['phase']} ~{lv['tokens']:,} tok[/dim]"
        quiet = now - lv["last"]
        return note + (f" [yellow]· quiet {fmt_secs(quiet)}[/yellow]" if quiet >= self.QUIET_S else "")

    QUIET_S = 30       # a running model's row says how long it's been without a token after this long
    LIVE_ANSWERS = 5   # a pack's own times this session take over from its history after this many

    def eta_seconds(self):
        """(seconds, rough): time left, pack by pack: answers left × seconds per answer. A pack's own
        average this session once it has LIVE_ANSWERS of them, before that its history (Engine.
        seconds_per_answer: this model's past times there, or other models' scaled). Divided by the
        models running side by side. rough: some packs have no history of their own yet."""
        new = [j for j in self.jobs if self.spr is None or (j.key not in self.spr and j.status not in
                                                           ("done", "skipped", "failed"))]
        if new:   # at the start, and for evals added to the run
            spr, borrowed, guessed, _ = self.app.engine.seconds_per_answer(new, waiting_only=False)
            self.spr = {**(self.spr or {}), **spr}
            self.rough |= {k for k, *_ in borrowed} | {k for k, _ in guessed}
        left, rough, models = 0.0, False, set()
        for j in self.jobs:
            if j.status in ("done", "skipped", "failed") or j.done >= j.total:
                continue
            live = self.live.get(j.key, [])
            if len(live) >= self.LIVE_ANSWERS:
                spr = sum(live) / len(live)
            else:
                spr = self.spr.get(j.key, engine.DEFAULT_SECONDS_PER_REQUEST)
                rough |= j.key in self.rough
            left += (j.total - j.done) * spr
            models.add(j.label)
        lanes = max(1, self.app.engine.models_at_once(models, self.parallel))
        return left / lanes, rough

    def update_overall(self):
        done = sum(j.done for j in self.jobs)
        passed = sum(j.passed for j in self.jobs)
        failed = sum(j.failed for j in self.jobs)
        self.query_one("#bar", ProgressBar).update(progress=done)
        elapsed = time.time() - self.started
        eta = ""
        if self.running and self.total > done:
            left, rough = self.eta_seconds()
            eta = f" · ETA {'~' if rough else ''}{fmt_secs(left)}"
        pct = compare.pct(passed / (passed + failed)) if passed + failed else "-"
        recent = self.stats[-50:]
        tps = [r["gen_tps"] for r in recent if r.get("gen_tps")]
        ttfts = [r["ttft_s"] for r in recent if r.get("ttft_s") is not None and not r.get("cached_tokens")]
        speed = ""
        if tps:
            speed += f" · {sorted(tps)[len(tps) // 2]:.0f} tok/s"
        if ttfts:
            speed += f" · TTFT {sorted(ttfts)[len(ttfts) // 2]:.1f}s"
        active = self.active()
        mem = (sum(self.mem.get(l, 0) for l in active) if self.side_by_side and active   # models side by side add up
               else max(self.mem.values()) if self.mem else 0)
        if mem:
            speed += f" · mem {mem / 1024:.1f} GB" if mem >= 1024 else f" · mem {mem:.0f} MB"
        self.query_one("#overall", Static).update(
            f"[b]{done:,} / {self.total:,}[/b] requests · live score [green]{passed} ✓[/green] "
            f"[red]{failed} ✗[/red] ({pct}){speed} · elapsed {fmt_secs(elapsed)}{eta}"
            f"{'' if self.follow else '  [yellow](scroll paused, f to resume)[/yellow]'}")

    def refresh_current(self):
        extra = ""
        if self.req_started:
            now = time.time()
            ttft = f"TTFT {self.req_first - self.req_started:.1f}s · " if self.req_first else "waiting for first token · "
            rate = ""
            if self.req_first and now - self.req_first > 1:
                rate = f" · ~{self.req_tokens / (now - self.req_first):.0f} tok/s"
            extra = f"   [dim]{fmt_secs(now - self.req_started)} · {ttft}~{self.req_tokens} tokens{rate}[/dim]"
        others = [l for l in self.active() if l != self.watch] if self.running and self.side_by_side else []
        if others:
            def where(label):
                j = next((j for j in self.jobs if j.label == label and j.status in ("loading", "running")), None)
                return f"{label} ({j.pack.label} {j.done}/{j.total})" if j and j.status == "running" else f"{label} (loading)"
            extra += f"\n[dim]Also running: {' · '.join(map(where, others))} · v streams the next one[/dim]"
        self.query_one("#current", Static).update(self.current + extra)

    def tick(self):
        for j in self.jobs:
            if j.status in ("running", "loading"):
                self.update_job(j)
        self.update_overall()
        self.refresh_current()
        self.follow_queue()

    def follow_queue(self):
        """Keep the running model's row in view in the queue, unless you scrolled the queue yourself;
        scrolling back to where the running row shows picks the following up again."""
        q = self.query_one("#queue", DataTable)
        keys = [r.key.value for r in q.ordered_rows]
        now = next((i for i, k in enumerate(keys)
                    if any(j.key == k and j.status in ("loading", "running") for j in self.jobs)), None)
        if now is None:
            return
        if self._queue_y is not None and q.scroll_y != self._queue_y:   # you scrolled since we last did
            seen = q.scroll_y <= now < q.scroll_y + max(1, q.scrollable_content_region.height - 1)
            self._queue_follow = seen
        if self._queue_follow:
            q.scroll_to(y=max(0, now - 1), animate=False)
            self._queue_y = max(0, min(now - 1, q.max_scroll_y))
        else:
            self._queue_y = q.scroll_y

    # -- actions
    def action_skip_model(self):
        if not self.running:
            return
        one = self.watch if self.side_by_side and self.watch else None
        names = [one] if one else self.active()
        if not names:
            return

        def skip(yes):
            if not yes or not self.running:
                return
            if one:
                self.app.engine.skip_model(one)
                self.notify(f"Skipping {one}; the others keep going…")
            else:
                self.app.engine.skip_model()
                self.notify("Skipping the current model…")
        self.app.push_screen(ConfirmScreen(
            f"Skip {', '.join(names)}? Answers so far are kept (a later run picks up from them); the rest "
            f"of {'its' if len(names) == 1 else 'their'} questions in this run are skipped.", no_keys=("k",)), skip)

    def action_remove_job(self):
        """Take the highlighted pack out of the run if it hasn't started (the reverse of adding it)."""
        if not self.running:
            return
        q = self.query_one("#queue", DataTable)
        try:
            key = q.coordinate_to_cell_key(q.cursor_coordinate).row_key.value
        except Exception:
            key = None
        job = next((j for j in self.jobs if j.key == key), None)
        if job is None:
            self.notify("Highlight a pack in the queue (click it or use ↑/↓ there), then press x.")
            return
        why = self.app.engine.removable(job)
        if why:
            self.notify(f"{job.label} · {job.pack.label} can't be removed: {why}.")
            return

        def remove(yes):
            if not yes:
                return
            removed = self.app.engine.remove_jobs({job.key})
            if not removed:
                self.notify(f"{job.label} · {job.pack.label} started meanwhile, so it stays (k skips the model).")
                return
            for j in removed:
                q.remove_row(j.key)
                self.total -= j.total
            self.query_one("#bar", ProgressBar).update(total=max(self.total, 1))
            self.event(f"removed from this run: {', '.join(j.key for j in removed)}")
            self.update_overall()
            self.refresh_bindings()
            self.app.refresh_live()
            self.notify(f"Removed from the run: {job.label} · {job.pack.label}.")
        self.app.push_screen(ConfirmScreen(
            f"Remove {job.label} · {job.pack.label} from this run? It hasn't started, so nothing is lost; "
            "Start can add it again later.", no_keys=("x",)), remove)

    def action_watch_next(self):
        """Stream the next model running alongside (from its next answer)."""
        active = self.active()
        if not active or active == [self.watch]:
            self.notify("Only one model is running right now." if active else "No model is running right now.")
            return
        self.watch = active[(active.index(self.watch) + 1) % len(active)] if self.watch in active else active[0]
        with self.buf_lock:
            for v in self.buf.values():
                v.clear()
        self.query_one("#reasoning", StreamView).clear()
        self.query_one("#answer", StreamView).clear()
        self.streamed, self.streamed_whole = {"reasoning": [], "answer": []}, False
        self.req_started = None
        self.current = f"Streaming [b]{self.watch}[/b] from its next answer…"
        self.refresh_current()

    def action_cancel_all(self):
        if not self.running:
            return

        def stop():
            self.app.engine.cancel()
            self.notify("Cancelling: stopping the current request and the model server…")
        self.app.ask_cancel("Cancel the whole run? Finished suites keep their results.", stop, confirm=True)

    def action_toggle_follow(self):
        self.follow = not self.follow
        self.update_overall()

    def action_copy_reasoning(self):
        """The streaming answer's reasoning so far, all of it (the pane drops the oldest text when it's long)."""
        self.flush_streams()
        notify_copied(self.app, "reasoning", "".join(self.streamed["reasoning"]),
                      "" if self.streamed_whole else " (from midway: streaming joined after it began)")

    @on(DataTable.RowSelected, "#recent")
    def recent_selected(self, event):
        keys = [k for k in event.data_table.rows if k in self.recent_entries]
        if event.row_key in self.recent_entries:
            self.app.push_screen(AnswerScreen([self.recent_entries[k] for k in keys], keys.index(event.row_key)))

    @on(Button.Pressed, "#done-results")
    def action_results(self):
        # Works during the run too: finished packs are saved as they end; the one running shows as unfinished.
        # Always opens all your results; a smoke run's own results (kept apart) are one button away.
        main = os.path.abspath(self.app.engine.results_dir)
        smoke = {os.path.abspath(os.path.dirname(os.path.dirname(j.out_path))) for j in self.jobs} - {main}
        self.app.push_screen(ResultsScreen(smoke_dir=smoke.pop() if len(smoke) == 1 else None))

    @on(Button.Pressed, "#done-new")
    def action_new_run(self):
        if self.running:
            self.notify("Pick models and packs, then Start: add them to this run or queue them after it.",
                        timeout=8)
        self.app.back_to_setup(clear_models=True)  # packs and options stay; models are picked afresh
        self.app.screen.query_one("#models").focus()

    @on(Button.Pressed, "#done-runs")
    def action_runs(self):
        self.app.open_sessions()

    def action_back(self):
        if self.running:
            self.notify("The run keeps going; the header shows its progress. Press w to come back.")
        self.app.back_to_setup(clear_models=True)


# ------------------------------------------------------------------ results
class ResultsScreen(Screen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back"), Binding("q", "app.pop_screen", "Back", show=False),
                Binding("w", "runs", "Runs"), Binding("ctrl+r", "refresh", "Refresh"),
                Binding("i", "toggle_notes", "Notes", show=False)]
    SORTS = [("By token gap", "tokens"), ("By time gap", "secs"),
             ("By most tokens", "most"), ("By pack order", "order")]

    def check_action(self, action, parameters):
        return bool(self.app.sessions) if action == "runs" else True

    def action_runs(self):
        self.app.open_sessions()

    FAIL_KINDS = [("Every kind", ""), ("Near misses", "near miss"), ("Partly right", "partly right"),
                  ("Wrong", "wrong"), ("Cut off", "cut off"), ("No answer / format", "no answer / format"),
                  ("Code crashed or hung", "code crashed or hung"), ("Critical", "critical")]

    READINESS_SHOW = [("All models", ""), ("Ready", "ready"), ("Blocked", "blocked"), ("Undecided", "undecided"),
                      ("Not run", "not run")]
    READINESS_LEGEND = ("[dim][bold green]✓[/] pass  [bold red]✗[/] fail (n crit: critical failures)  [yellow]◐[/] "
                        "undecided  · not run  [bold red]⏱[/] too slow on this machine   ↑↓ details · enter: every "
                        "pack · ? how verdicts work[/dim]")

    def __init__(self, results_dir=None, smoke_dir=None):
        """results_dir: which results to show (default: all of them, smoke runs excluded).
        smoke_dir: a smoke run's own results, offered with a button to switch to and back."""
        super().__init__()
        self.results_dir = results_dir
        self.smoke_dir = smoke_dir

    def compose(self) -> ComposeResult:
        from . import pta
        yield Header()
        with Horizontal(id="results-top"):
            yield Static(id="results-info")
            # which machine the answers ran on: shown once answers come from more than one (fill)
            yield Select([("All machines", "")], id="results-machine", allow_blank=False, value="")
            yield Checkbox("Hosted from any machine", True, id="results-hosted-any")
            if self.smoke_dir:
                yield Button("Show this Smoke run's results", id="toggle-smoke")
        with TabbedContent(initial="tab-overview"):
            with TabPane("Overview", id="tab-overview"):
                with VerticalScroll(id="ov-body"):
                    with Horizontal(id="ov-cards"):
                        for kind, caption in (("ready", "pass at least one use case"),
                                              ("undecided", "need more rounds to decide"),
                                              ("blocked", "fail a use case, pass none")):
                            with Vertical(id=f"ov-{kind}", classes=f"card card-{kind}"):
                                yield Static("-", id=f"ov-{kind}-n", classes="card-n")
                                yield Static(f"[dim]{caption}[/dim]")
                        with Vertical(id="ov-reference", classes="card"):
                            yield Static(id="ov-reference-text")
                    yield Static("BEST PER USE CASE", classes="ov-heading")
                    yield Static(id="ov-best")
                    yield Static("READINESS AT A GLANCE", classes="ov-heading", id="ov-readiness-heading")
                    yield DataTable(id="ov-readiness", zebra_stripes=True, cursor_type="row")
                    yield Static("DO NEXT", classes="ov-heading", id="ov-next-heading")
                    yield Static(id="ov-next")
            with TabPane("Leaderboard", id="tab-pta"):
                with Horizontal(id="pta-controls"):
                    yield Select([("All packs", "")], id="pta-pack", allow_blank=False, value="")
                    yield Select([("By accuracy", "accuracy"), ("By score", "score")], id="pta-sort",
                                 allow_blank=False, value="accuracy")
                    yield Select([("Any score", 0)] + [(f"Score ≥ {n}%", n) for n in pta.MIN_SCORES if n],
                                 id="pta-min-score", allow_blank=False,
                                 value=getattr(self.app, "pta_min_score", pta.MIN_SCORE))
                    yield Button("Models: all", id="pta-models")
                yield Static(id="pta-note")
                yield DataTable(id="pta", zebra_stripes=True, cursor_type="cell")
                yield Static(id="pta-left-out")
                yield Static(id="pta-legend")
            with TabPane("Insights", id="tab-insights"):
                with Horizontal(id="ins-controls"):
                    yield Select([], id="ins-ref", prompt="Reference model", allow_blank=True)
                    yield Select([("Cost: tokens", "tokens"), ("Cost: time", "time")], id="ins-cost",
                                 allow_blank=False, value="tokens")
                    yield Button("Models: all", id="ins-models")
                with VerticalScroll(id="ins-body"):
                    yield Static(id="ins-panels")
            with TabPane("Readiness", id="tab-readiness"):
                with Horizontal(id="readiness-controls"):
                    yield Static(id="readiness-kpis")
                    yield Select(self.READINESS_SHOW, id="readiness-show", allow_blank=False, value="")
                yield Static(id="readiness-help")
                yield DataTable(id="readiness", zebra_stripes=True, cursor_type="row")
                yield Static(id="readiness-pane")
                yield Static(self.READINESS_LEGEND, id="readiness-legend")
            with TabPane("Per question", id="tab-per-question"):
                with Horizontal(id="pq-controls"):
                    yield Select([("All packs", "")], id="pq-pack", allow_blank=False, value="")
                    yield Select([("All levels", "")] + [(l.upper(), l) for l in compare.LEVELS + ("unrated",)],
                                 id="pq-level", allow_blank=False, value="")
                    yield Select(self.SORTS, id="pq-sort", allow_blank=False, value="tokens")
                    yield Button("Models: all", id="pq-models")
                    yield Checkbox("Answered by all", False, id="pq-shared")
                    yield Checkbox("Models disagree", False, id="pq-disagree")
                    yield Checkbox("In progress", True, id="pq-partial")
                yield Static(id="pq-compare-title")
                yield DataTable(id="pq-summary", zebra_stripes=True, cursor_type="none")
                yield Static(id="pq-legend")
                yield DataTable(id="per-question", zebra_stripes=True, cursor_type="cell")
            with TabPane("Failures", id="tab-failures"):
                with Horizontal(id="fail-controls"):
                    yield Button("Models: all", id="fail-models")
                    yield Select(self.FAIL_KINDS, id="fail-kind", allow_blank=False, value="")
                    yield Static(id="fail-count")
                yield Static(id="fail-bar")
                yield Static(id="fail-legend")
                yield DataTable(id="failures", zebra_stripes=True, cursor_type="row")
                yield Static(id="fail-pane")
        yield Footer()

    def on_mount(self):
        self.rows, self.infos, self.partial_rows, self.superseded = [], [], [], set()
        if not hasattr(self.app, "pq_models"):
            self.app.pq_models = set()
        if getattr(self.app, "pack_pick", None):   # the pack lists open on All packs again
            self.app.pq_models = self.app.pack_pick["before"]
        self.app.pack_pick = None
        if not hasattr(self.app, "result_sorts"):
            self.app.result_sorts = {}   # table id -> (column name, descending), kept for this session
        self.fill()

    def on_screen_resume(self):
        message = getattr(self, "pending_reload", None)
        if message:
            self.pending_reload = None
            self.call_after_refresh(self.reload, message)

    def action_refresh(self):
        self.reload("Results refreshed.")

    @on(Button.Pressed, "#toggle-smoke")
    def toggle_smoke(self, event):
        """Switch between all your results and the smoke run's own (kept apart in results/smoke/)."""
        showing_smoke = self.results_dir == self.smoke_dir
        self.results_dir = None if showing_smoke else self.smoke_dir
        event.button.label = "Show this Smoke run's results" if showing_smoke else "Show all results"
        self.reload("Showing all your results." if showing_smoke else
                    "Showing this Smoke run's results (they never count toward verdicts).")

    def reload(self, message=None):
        """Re-read the result files (tables keep their tab; cursors go back to the top). Under
        another screen (an open answer, the run) it waits until Results is shown again: tables
        rebuilt while hidden keep header-only column widths."""
        if self.app.screen is not self:
            self.pending_reload = message or "Results refreshed."
            return
        for t in self.query(DataTable):
            t.clear(columns=True)
        self.fill()
        if message:
            self.notify(message, timeout=4)

    def run_banner(self, results_dir):
        """What a run going on now hasn't saved yet (the pack it's on and those still waiting)."""
        s = self.app.active_session
        if not isinstance(s, RunScreen):
            return ""
        same = [j for j in s.jobs if os.path.abspath(os.path.dirname(os.path.dirname(j.out_path)))
                == os.path.abspath(results_dir)]
        running = [f"{j.label} · {j.pack.label} {j.done}/{j.total}" for j in same if j.status in ("running", "loading")]
        waiting = sum(j.status == "waiting" for j in same)
        if not running and not waiting:
            return ""
        return ("\n[cyan]● Run in progress: not in these results yet: "
                + ", ".join(running + ([f"{waiting} waiting"] if waiting else []))
                + ". Answers so far are in Per question (◐). Refreshes when a pack finishes; ctrl+r any time.[/cyan]")

    def fill(self):
        results_dir = self.results_dir or self.app.engine.results_dir
        paths = compare.default_paths(results_dir)
        self.partial_rows = compare.load_partials(results_dir)
        self.superseded = {p for p in compare.default_paths(results_dir) if self.app.engine.superseded(p)}
        info = self.query_one("#results-info", Static)
        banner = self.run_banner(results_dir)
        if not paths:
            info.update("No results yet. Run an eval first." + banner)
            self.rows, self.infos = [], []
            self.readiness_table = {}
            self.fill_overview()
            self.fill_per_question()
            self.fill_pta()
            return
        rows, infos = compare.load(paths)
        rows, self.partial_rows = self.machine_filter(rows, self.partial_rows)
        notes = compare.settings_notes(infos)
        smoke = os.path.abspath(results_dir) != os.path.abspath(self.app.engine.results_dir)
        self.info_text = (f"{len(paths)} {'Smoke ' if smoke else ''}result files in {os.path.relpath(results_dir)}/",
                          banner, notes)
        self.show_info()
        self.rows, self.infos = rows, infos
        self.fill_failures()
        self.fill_per_question()
        self.fill_pta()
        self.fill_readiness(results_dir)
        self.fill_overview()
        self.insights_stale = True
        if self.query_one(TabbedContent).active == "tab-insights":
            self.fill_insights()
        self.sort_tables()

    def show_info(self):
        """The line over the tabs: where the results are from and, folded to one line, the warnings about
        them (i shows them in full)."""
        head, banner, notes = getattr(self, "info_text", ("", "", []))
        open_ = getattr(self.app, "results_notes_open", False)
        text = head
        if notes and open_:
            text += "".join(f"\n[yellow]⚠ {rich_escape(n)}[/yellow]" for n in notes) + "  [dim](i hides)[/dim]"
        elif notes:
            first = notes[0].split(":")[0]
            more = f" and {len(notes) - 1} more" if len(notes) > 1 else ""
            text += f"   [yellow]⚠ {rich_escape(first)}{more}[/yellow] [dim](i shows)[/dim]"
        self.query_one("#results-info", Static).update(text + banner)

    def action_toggle_notes(self):
        self.app.results_notes_open = not getattr(self.app, "results_notes_open", False)
        self.show_info()

    def ran_on(self):
        """(machine, hosted_any) picked under Machine, or None for every machine (kept for the session)."""
        machine, hosted_any = getattr(self.app, "results_ran_on", ("", True))
        return (machine, hosted_any) if machine else None

    def machine_filter(self, rows, partial):
        """The Machine dropdown (every machine these answers ran on; shown when there's more than one, or
        one is picked) and the answers it keeps: (rows, partial rows)."""
        known = compare.machines(rows + partial)
        machine, hosted_any = getattr(self.app, "results_ran_on", ("", True))
        if machine and machine not in known:   # no answers from it here (e.g. smoke results): every machine
            machine = ""
        sel, box = self.query_one("#results-machine", Select), self.query_one("#results-hosted-any", Checkbox)
        options = [("All machines", "")] + [(f"{m} ({n:,} answers)", m) for m, n in known.items()]
        with sel.prevent(Select.Changed):
            if [v for _, v in options] != getattr(self, "machine_values", None):
                self.machine_values = [v for _, v in options]
                sel.set_options(options)
            sel.value = machine
        with box.prevent(Checkbox.Changed):
            box.value = hosted_any
        sel.display = len(known) > 1 or bool(machine)
        box.display = bool(machine)
        if not machine:
            return rows, partial
        return compare.ran_on(rows, machine, hosted_any), compare.ran_on(partial, machine, hosted_any)

    @on(Select.Changed, "#results-machine")
    @on(Checkbox.Changed, "#results-hosted-any")
    def machine_changed(self):
        """A machine picked (or All machines), or hosted models' answers kept or not: every tab follows."""
        self.app.results_ran_on = (self.query_one("#results-machine", Select).value or "",
                                   self.query_one("#results-hosted-any", Checkbox).value)
        if getattr(self, "rows", None) is not None:
            self.reload()

    def fill_failures(self):
        """Every wrong answer, of the models picked (Models: shared with the other tabs), of the kind picked
        (insights.kind: near miss, partly right, wrong, cut off, …)."""
        from . import insights
        f = self.query_one("#failures", DataTable)
        f.clear(columns=True)
        every = {r["model"] for r in self.rows}
        chosen = {m for m in self.app.pq_models if m in every}
        wanted = self.query_one("#fail-kind", Select).value or ""
        rows = [r for r in self.rows if (not chosen or r["model"] in chosen)
                and (r["ok"] or not wanted or insights.kind(r) == wanted)]
        # compare.failures lists the failed rows in order, so they line up with fail_rows
        self.fail_rows = [r for r in rows if not r["ok"]]
        colors = {k: c for k, c, _ in insights.KINDS}
        listed = compare.failures(rows)
        # fit the window: model names trimmed in the middle, tests cut at the end, the reason gets the rest
        # (the pane under the table has it in full)
        models = sorted({m for m, *_ in listed})
        names = trim_names(models, 30)
        if max((cell_len(n) for n in names), default=0) > 36:   # too alike to trim apart: the pane has them in full
            names = [mid_trim(m, 36) for m in models]
        short = dict(zip(models, names))
        test_w = min(36, max((len(t) for _, t, *_ in listed), default=4))
        model_w = max((cell_len(n) for n in short.values()), default=5)
        room = (self.size.width or self.app.size.width) - 4
        reason_w = max(16, room - (model_w + 6 + test_w + 10 + 18) - 2 * 6)
        f.add_column("Model", width=max(5, model_w))
        f.add_column("Level", width=6)
        f.add_column("Test", width=max(4, test_w))
        f.add_column("Answered", width=10)
        f.add_column("Kind", width=18)
        f.add_column("Reason", width=reason_w)
        for i, (model, test, reason, level) in enumerate(listed):
            r = self.fail_rows[i]
            when = dates.day(dates.answered_at(r.get("raw") or {}))
            k = insights.kind(r)
            checks = compare.checks_passed(r)
            label = f"{k} {checks[0]}/{checks[1]}" if checks and k in ("near miss", "partly right", "wrong") else k
            test = test if len(test) <= test_w else test[:test_w - 1] + "…"
            reason = " ".join(reason.split())
            reason = reason if len(reason) <= reason_w else reason[:reason_w - 1] + "…"
            f.add_row(rich_escape(short[model]), diff_badge(level), rich_escape(test), when, f"[{colors[k]}]{label}[/]",
                      rich_escape(reason), key=str(i))
        self.query_one("#fail-models", Button).label = self.models_label(chosen)
        from . import dashboard
        every_fail = collections.Counter(insights.kind(r) for r in self.rows
                                         if not r["ok"] and (not chosen or r["model"] in chosen))
        bar, legend = dashboard.kind_bar(every_fail, [k for k in insights.KINDS if k[0] != "right"],
                                         max(20, (self.size.width or self.app.size.width) - 4), wanted,
                                         action="screen.fail_kind")
        self.query_one("#fail-bar", Static).update(bar)
        self.query_one("#fail-legend", Static).update(legend)
        pane = self.query_one("#fail-pane", Static)
        pane.display = bool(self.fail_rows)
        if self.fail_rows:
            self.show_failure(f.coordinate_to_cell_key((0, 0)).row_key.value if f.row_count else None)
        n = len(self.fail_rows)
        self.query_one("#fail-count", Static).update(
            f"{n} {'' if not wanted else wanted + ' '}failure{'s' * (n != 1)}"
            + (f" of {len(chosen)} model{'s' * (len(chosen) != 1)}" if chosen else ""))
        self.sort_table(f)

    def action_fail_kind(self, kind):
        """A click on a kind under the bar: show only that kind ('' every kind)."""
        self.query_one("#fail-kind", Select).value = kind

    def show_failure(self, key):
        """The pane under Failures: the highlighted failure's test, model and checks, the grader's whole
        reason and the end of the answer."""
        pane = self.query_one("#fail-pane", Static)
        if key is None or not 0 <= int(key) < len(self.fail_rows):
            return
        r = self.fail_rows[int(key)]
        checks = compare.checks_passed(r)
        pane.border_title = rich_escape(f"{r['test']} · {r['model']}" + (f" · {checks[0]} of {checks[1]} checks"
                                                                          if checks else ""))
        answer = " ".join((r.get("output") or "").split())
        tail = ("…" + answer[-240:]) if len(answer) > 240 else answer
        reason = " ".join((r.get("reason") or "").split())
        reason = reason if len(reason) <= 360 else reason[:359] + "…"
        pane.update(f"{rich_escape(reason)}\n"
                    + (f"[dim]answer:[/dim] {rich_escape(tail)}\n" if tail else "")
                    + "[dim]enter: the whole answer, its reasoning and what was checked[/dim]")

    @on(DataTable.RowHighlighted, "#failures")
    def failure_highlighted(self, event):
        if event.row_key is not None:
            self.show_failure(event.row_key.value)

    @on(Select.Changed, "#fail-kind")
    def fail_kind_changed(self):
        if getattr(self, "rows", None) is not None:
            self.fill_failures()

    @on(DataTable.RowSelected, "#failures")
    def failure_selected(self, event):
        # in the order shown, so [ and ] step through them as sorted
        entries = [answer_entry(self.fail_rows[int(r.key.value)]) for r in event.data_table.ordered_rows]
        i = event.cursor_row
        if not entries[i]:
            self.notify("This result is in the old format and has no stored answer.", severity="warning")
            return
        keep = [x for x in entries if x]
        self.app.push_screen(AnswerScreen(keep, keep.index(entries[i]), what="failure"))

    # -- per question: tokens and time for every model on the same question
    @on(Select.Changed, "#pq-level")
    @on(Checkbox.Changed, "#pq-partial")
    @on(Checkbox.Changed, "#pq-shared")
    @on(Checkbox.Changed, "#pq-disagree")
    def per_question_changed(self):
        if getattr(self, "rows", None) is not None:
            self.fill_per_question()

    @on(Select.Changed, "#pq-sort")
    def pq_sort_changed(self):
        """The Sort dropdown takes over from a column sorted by a click."""
        self.app.result_sorts.pop("per-question", None)
        self.per_question_changed()

    @on(DataTable.HeaderSelected)
    def header_selected(self, event):
        """A click on a column name sorts by it; another click on it reverses the order."""
        t, name = event.data_table, column_name(event.label)
        prev = self.app.result_sorts.get(t.id)
        self.app.result_sorts[t.id] = (name, not prev[1] if prev and prev[0] == name else False)
        self.sort_table(t)

    def sort_tables(self):
        """After a table is rebuilt: sort it again by the column picked (if that column is still there)."""
        for t in self.query(DataTable):
            self.sort_table(t)

    def sort_table(self, t):
        name, desc = self.app.result_sorts.get(t.id, (None, False))
        found = None
        for col in t.ordered_columns:
            base = column_name(col.label)
            label = base + SORT_ARROWS[desc] if base == name else base
            if col.label.plain != label:
                text = col.label.copy()   # keeps its styling, e.g. a model's ×n
                if len(text.plain) > len(base):   # right_crop(0) would empty it
                    text.right_crop(len(text.plain) - len(base))
                col.label = text + SORT_ARROWS[desc] if base == name else text
                w = cell_len(label)   # room for the arrow (a column keeps the width it was added with)
                col.content_width = max(col.content_width, w)
                if not col.auto_width:
                    col.width = max(col.width, w)
                t._require_update_dimensions = True
            if base == name:
                found = col
        if found is not None:
            t.sort(found.key, key=lambda cell: sort_key(cell, desc))
        else:
            t.refresh()

    @on(Button.Pressed, "#pq-models")
    @on(Button.Pressed, "#pta-models")
    @on(Button.Pressed, "#ins-models")
    @on(Button.Pressed, "#fail-models")
    def pick_models(self):
        counts = {}
        for t in getattr(self, "pq_all_tests", []):
            for m in t["cells"]:
                counts[m] = counts.get(m, 0) + 1
        models = sorted(counts, key=lambda m: (-counts[m], m))

        def picked(chosen):
            if chosen is not None:
                self.set_models(chosen)
        self.app.push_screen(ModelPickScreen(models, counts, self.app.pq_models), picked)

    def set_models(self, chosen):
        """The models every Results tab compares (none: all of them)."""
        first = chosen and not self.app.pq_models
        self.app.pq_models = chosen  # kept for this session, so reopening Results keeps it
        if first:  # a fair comparison needs the same questions: turn it on (you can untick it)
            with self.query_one("#pq-shared", Checkbox).prevent(Checkbox.Changed):
                self.query_one("#pq-shared", Checkbox).value = True
        # after a picker has closed: a table rebuilt under a modal keeps its header-only widths
        self.call_after_refresh(self.fill_per_question)
        self.call_after_refresh(self.fill_pta)
        self.call_after_refresh(self.fill_failures)
        self.call_after_refresh(self.fill_overview)
        self.insights_stale = True
        if self.query_one(TabbedContent).active == "tab-insights":
            self.call_after_refresh(self.fill_insights)

    def action_pta_remove(self, row):
        """A click on a model's name in the PTA bars: leave it out of every tab (click it again below to bring it back)."""
        shown = [x["model"] for x in getattr(self, "pta_result", {}).get("models", [])]
        if not 0 <= row < len(shown):
            return
        if len(shown) == 1:
            self.notify("That's the last model shown.", severity="warning")
            return
        model = shown[row]
        self.app.pta_removed = [m for m in getattr(self.app, "pta_removed", []) if m != model] + [model]
        self.set_models((self.app.pq_models or set(shown)) - {model})

    def action_pta_restore(self, row):
        removed = self.pta_removed_now()
        if 0 <= row < len(removed):
            self.app.pta_removed.remove(removed[row])
            self.set_models(self.app.pq_models | {removed[row]})

    def action_pta_restore_all(self):
        self.app.pta_removed = []
        self.set_models(set())

    def pta_removed_now(self):
        """Models removed by a click that are still left out (the Models button may have put them back)."""
        return [m for m in getattr(self.app, "pta_removed", []) if self.app.pq_models and m not in self.app.pq_models]

    # -- insights: charts with what to do next (insights.py); built when the tab is first shown
    @on(TabbedContent.TabActivated)
    def tab_activated(self, event):
        if event.pane.id == "tab-insights" and getattr(self, "insights_stale", True):
            self.fill_insights()

    @on(Select.Changed, "#ins-ref")
    @on(Select.Changed, "#ins-cost")
    def insights_changed(self, event):
        if event.select.id == "ins-ref" and event.value != Select.BLANK:
            self.app.insights_ref = event.value   # kept for this session
        if getattr(self, "rows", None) is not None and not getattr(self, "filling_insights", False):
            self.fill_insights()

    def fill_insights(self):
        from . import insights
        e = self.app.engine
        self.insights_stale = False
        rows = [r for r in self.rows if r.get("path") not in self.superseded]
        body = self.query_one("#ins-panels", Static)
        if not rows:
            for old in getattr(self, "ins_cards", []):
                old[0].remove()
            self.ins_cards = []
            body.display = True
            body.update("No finished results yet.")
            return
        sel = self.query_one("#ins-ref", Select)
        every = sorted({r["model"] for r in rows if not r.get("error")})
        wanted = getattr(self.app, "insights_ref", None) or e.cfg["defaults"].get("reference")
        rows, models = insights.prepare(rows, self.app.pq_models, wanted if wanted in every else None)
        ref = insights.default_reference(rows, models, wanted)
        self.filling_insights = True
        try:
            with sel.prevent(Select.Changed):
                sel.set_options([(m, m) for m in every])
                if ref:
                    sel.value = ref
        finally:
            self.filling_insights = False
        chosen = {m for m in self.app.pq_models if m in every}
        self.query_one("#ins-models", Button).label = self.models_label(chosen)
        main = os.path.abspath(self.results_dir or e.results_dir) == os.path.abspath(e.results_dir)
        bases = {m["label"]: m["base"] for m in e.cfg["models"] if m.get("base")}
        by = self.query_one("#ins-cost", Select).value or "tokens"
        width = self.size.width or self.app.size.width
        names = dict(zip(models, trim_names(models, max(20, min(48, width - 88)))))   # charts fit the cards
        out = insights.panels(rows, models, e.packs, ref, bases, by, engine=e if main else None,
                              ran_on=self.ran_on(), names=names)
        body.update("")
        body.display = False
        self.ins_panels = out
        # one card per panel; the cards are kept and refilled (a removed widget goes only later)
        cards = getattr(self, "ins_cards", [])   # [(card, headline, chart, more)]
        while len(cards) > len(out):
            cards.pop()[0].remove()
        new = []
        for _ in range(len(out) - len(cards)):
            parts = (Static(classes="ins-head"), Static(classes="ins-chart"), Static(classes="ins-more"))
            new.append((Vertical(*parts, classes="ins-card"), *parts))
        if new:
            self.query_one("#ins-body", VerticalScroll).mount_all([c[0] for c in new])
        self.ins_cards = cards + new
        for i, p in enumerate(out):
            self.ins_cards[i][0].border_title = f"{i + 1}  {p['title']}"
            self.render_insight(i)

    def render_insight(self, i):
        from . import dashboard
        p = self.ins_panels[i]
        open_ = p["title"] in getattr(self.app, "ins_open", set())
        for w, text in zip(self.ins_cards[i][1:], dashboard.insight_card(p, i, open_, action="screen.ins_toggle")):
            w.update(text)
            w.display = bool(text)

    def on_click(self, event):
        """A click on the Ready, Undecided or Blocked card: Readiness, showing only those models."""
        w = event.widget
        while w is not None and w is not self:
            if w.id in ("ov-ready", "ov-undecided", "ov-blocked"):
                self.query_one(TabbedContent).active = "tab-readiness"
                self.query_one("#readiness-show", Select).value = w.id[3:]
                self.query_one("#readiness", DataTable).focus()
                return
            w = w.parent

    def action_ins_toggle(self, i):
        """Show a card's whole chart, or fold it again (kept for the session)."""
        opened = getattr(self.app, "ins_open", set())
        title = self.ins_panels[i]["title"]
        self.app.ins_open = opened ^ {title}
        self.render_insight(i)

    @on(Select.Changed, "#pta-min-score")
    def pta_min_score_changed(self, event):
        """The minimum score: models below it are left out of the PTA index unless picked (kept for the session)."""
        self.app.pta_min_score = event.value
        if getattr(self, "rows", None) is not None:
            self.fill_pta()

    @on(Select.Changed, "#pta-sort")
    def pta_sort_changed(self):
        """The Sort dropdown orders the bars and the table, taking over from a column sorted by a click."""
        self.app.result_sorts.pop("pta", None)
        if getattr(self, "rows", None) is not None:
            self.fill_pta()

    @on(Select.Changed, "#pta-pack")
    @on(Select.Changed, "#pq-pack")
    def pack_changed(self, event):
        """A pack picked (PTA index or Per question, kept the same in both): compare the models that
        answered every question of it (the Models button can change that); All packs: back to the
        models picked before."""
        if getattr(self, "rows", None) is None:
            return
        e, pack = self.app.engine, event.value or ""
        for other, values in (("#pta-pack", "pta_pack_values"), ("#pq-pack", "pq_pack_values")):
            sel = self.query_one(other, Select)
            if sel is not event.select and sel.value != pack and pack in getattr(self, values, [""]):
                with sel.prevent(Select.Changed):
                    sel.value = pack
        shared = self.query_one("#pq-shared", Checkbox)
        p = self.app.pack_pick or {"before": set(self.app.pq_models), "shared": shared.value}
        before = p["before"]
        if not pack:
            self.app.pack_pick = None
            with shared.prevent(Checkbox.Changed):   # set_models may have ticked it
                shared.value = p["shared"]
            self.set_models(before)
            return
        rows = [r for r in self.rows if r.get("path") not in self.superseded]
        complete = set(compare.complete_models(rows, pack, [t["id"] for t in e.packs[pack].tests]
                                               if pack in e.packs else None))
        self.app.pack_pick = {"pack": pack, "models": complete, "before": before, "shared": p["shared"]}
        if not complete:
            self.notify(f"No model has answered every question of {self.pack_label(pack)} yet: "
                        "the models picked before are kept.", severity="warning", timeout=8)
        self.set_models(complete or before)

    def pack_label(self, pack):
        return self.app.engine.packs[pack].label if pack in self.app.engine.packs else pack

    def models_label(self, chosen):
        """The Models buttons' text: the models a pack pick chose say so."""
        p = self.app.pack_pick
        if chosen and p and chosen == p["models"]:
            return f"Models: {len(chosen)} complete on {self.pack_label(p['pack'])}"
        return f"Models: {len(chosen)} picked" if chosen else "Models: all"

    def fill_pta(self):
        """The PTA index (pta.py) of the picked models (Models button, shared with Per question) on
        the finished results, over the questions all of them answered."""
        from . import dashboard, pta
        e = self.app.engine
        rows = [r for r in self.rows if r.get("path") not in self.superseded]
        packs = sorted({r["suite"] for r in rows})
        sel = self.query_one("#pta-pack", Select)
        options = [("All packs", "")] + [(e.packs[p].label if p in e.packs else p, p) for p in packs]
        if [v for _, v in options] != getattr(self, "pta_pack_values", None):
            self.pta_pack_values = [v for _, v in options]
            current = sel.value
            with sel.prevent(Select.Changed):
                sel.set_options(options)
                sel.value = current if current in self.pta_pack_values else ""
        if sel.value:
            rows = [r for r in rows if r["suite"] == sel.value]
        present = {r["model"] for r in rows}
        chosen = {m for m in self.app.pq_models if m in present}
        self.query_one("#pta-models", Button).label = self.models_label(chosen)
        t = self.query_one("#pta", DataTable)
        t.clear(columns=True)
        if not present:
            self.query_one("#pta-note", Static).update("No finished results to compare yet.")
            self.query_one("#pta-left-out", Static).update("")
            self.query_one("#pta-legend", Static).update("")
            self.pta_shown = False
            return
        # none picked: every model with enough answers and score (pta.index leaves out the rest, and says so).
        # The models a pack picked (all that answered it) aren't a pick by hand: the minimum score applies to them
        pick = self.app.pack_pick
        by_pack = bool(chosen) and bool(pick) and chosen == {m for m in pick["models"] if m in present}
        result = pta.index(rows, sorted(chosen) or None, pta.memory_gb(self.infos),
                           self.query_one("#pta-sort", Select).value or "accuracy",
                           self.query_one("#pta-min-score", Select).value or 0, score_models=by_pack)
        result["ran_on"] = self.ran_on()
        self.pta_result = result
        k = len(result["models"])
        self.query_one("#pta-note", Static).update(
            f"[b]Compared on the {result['questions']} questions all {k} model{'s' * (k != 1)} answered[/b]"
            f"{rich_escape(compare.ran_on_note(*(result['ran_on'] or (None,))))}"
            "[dim]  · ranked by accuracy; tokens and time per answer, shorter is better · ? explains[/dim]"
            if result["questions"] else rich_escape(pta.scope_note(result, sorted(present))))
        removed = [m for m in self.pta_removed_now() if m in present]
        lines = pta.left_out_lines(result)
        if getattr(self.app, "pta_left_out_open", False) or not lines:
            notes = [f"[dim]{rich_escape(line)}[/dim]" for line in lines]
            if lines:
                notes.append("[@click=screen.pta_left_out]fold[/]")
        else:
            counts = []
            if result["left_out"]:
                counts.append(f"{len(result['left_out'])} with too few answers")
            if result.get("low_score"):
                counts.append(f"{len(result['low_score'])} scoring under {result.get('min_score', pta.MIN_SCORE):g}%")
            if result["no_answers"]:
                counts.append(f"{len(result['no_answers'])} with only server errors")
            shared = sum(bool(x["alongside"]) for x in result["models"])
            if shared:
                counts.append(f"{shared} ran alongside other models")
            notes = [f"[dim]Not compared: {', '.join(counts)}.[/dim] [@click=screen.pta_left_out]show which[/]"
                     if counts else f"[dim]{rich_escape(lines[0])}[/dim]"]
        if removed:
            notes.insert(0, "[dim]Hidden:[/dim] " + "  ".join(
                f"[@click=screen.pta_restore({self.pta_removed_now().index(m)})]{rich_escape(m)} ✕[/]" for m in removed)
                + "  [dim]·[/dim]  [@click=screen.pta_restore_all]show all[/]")
        self.query_one("#pta-left-out", Static).update("\n".join(notes))
        self.query_one("#pta-legend", Static).update(dashboard.LEADERBOARD_LEGEND if result["questions"] else "")
        self.pta_shown = bool(result["models"]) and bool(result["questions"])    # to refit on resize
        if not self.pta_shown:
            return
        room = (self.size.width or self.app.size.width) - 3
        wide = room >= 150
        header, table = dashboard.leaderboard(result, wide=wide)
        # the model column takes what the others leave (names trimmed in the middle, the ×n kept)
        widths = [max(cell_len(h), *(Text.from_markup(r[i][0]).cell_len for r in table)) for i, h in enumerate(header)]
        name_room = max(20, room - sum(w + 2 for i, w in enumerate(widths) if i != 1) - 2)
        models = [x["model"] for x in result["models"]]
        tag_w = max(len(pta.repeats(x)) + 1 if x.get("repeats") else 0 for x in result["models"])
        header, table = dashboard.leaderboard(result, wide=wide,
                                              names=dict(zip(models, trim_names(models, max(12, name_room - tag_w)))))
        for i, h in enumerate(header):
            w = max(cell_len(h), *(Text.from_markup(r[i][0]).cell_len for r in table))
            t.add_column(h, width=w, key=h)
        for model, row in zip(models, table):
            t.add_row(*[sort_cell(markup, value) for markup, value in row], key=model)
        self.sort_table(t)

    def action_pta_left_out(self):
        self.app.pta_left_out_open = not getattr(self.app, "pta_left_out_open", False)
        self.fill_pta()

    @on(DataTable.CellSelected, "#pta")
    def pta_cell_selected(self, event):
        """A click (or enter) on a model's name in the Leaderboard hides it from every tab."""
        if event.coordinate.column != 1:
            return
        shown = [x["model"] for x in getattr(self, "pta_result", {}).get("models", [])]
        model = event.cell_key.row_key.value
        if model in shown:
            self.action_pta_remove(shown.index(model))

    def fill_per_question(self):
        # a pack being rerun under new questions or settings: its old result file is on its way out,
        # so it isn't compared (it moves to history/ when the new run of that pack finishes)
        rows = [r for r in self.rows if r.get("path") not in self.superseded]
        if self.query_one("#pq-partial", Checkbox).value and self.partial_rows:
            # a pack being rerun: its new answers replace the saved ones for the same question and repeat
            fresh = {(r["model"], r["test"], r["repeat"]) for r in self.partial_rows}
            rows = [r for r in rows if (r["model"], r["test"], r["repeat"]) not in fresh] + self.partial_rows
        packs = sorted({r["suite"] for r in rows})
        pack_sel = self.query_one("#pq-pack", Select)
        options = [("All packs", "")] + [(self.app.engine.packs[p].label if p in self.app.engine.packs else p, p)
                                         for p in packs]
        if [v for _, v in options] != getattr(self, "pq_pack_values", None):
            self.pq_pack_values = [v for _, v in options]
            current = pack_sel.value
            with pack_sel.prevent(Select.Changed):
                pack_sel.set_options(options)
                pack_sel.value = current if current in self.pq_pack_values else ""
        pack, level = pack_sel.value or "", self.query_one("#pq-level", Select).value or ""
        sort = self.query_one("#pq-sort", Select).value or "tokens"
        all_tests = compare.per_question(rows)
        self.pq_all_tests = all_tests
        chosen = {m for m in self.app.pq_models if any(m in t["cells"] for t in all_tests)}
        self.query_one("#pq-models", Button).label = self.models_label(chosen)
        tests = []
        for t in all_tests:
            if (pack and t["suite"] != pack) or (level and t["difficulty"] != level):
                continue
            if chosen:
                t = compare.with_models(t, chosen)
                if not t["cells"]:
                    continue
            tests.append(t)
        shown = sorted(chosen) if chosen else sorted({m for t in tests for m in t["cells"]})
        if self.query_one("#pq-shared", Checkbox).value:
            tests = [t for t in tests if all(m in t["cells"] for m in shown)]
        if self.query_one("#pq-disagree", Checkbox).value:   # some models got it right, others didn't
            tests = [t for t in tests if len({c["passed"] == c["n"] for c in t["cells"].values()}) > 1]
        self.fill_pq_summary(tests, shown)
        order = {}
        for name, pk in self.app.engine.packs.items():
            for i, t in enumerate(pk.tests):
                order[f"{name}: {t['id']}"] = (name, i)
        if sort in ("tokens", "secs"):
            tests.sort(key=lambda t: -t["spread"][sort])
        elif sort == "most":
            tests.sort(key=lambda t: -max((c["tokens"] or 0) for c in t["cells"].values()))
        else:
            tests.sort(key=lambda t: order.get(t["test"], (t["suite"], 1e9)))
        models = shown
        here = self.app.engine.machine().id
        table = self.query_one("#per-question", DataTable)
        table.clear(columns=True)
        table.add_columns(*self.PQ_FIXED, *(Text.from_markup(
            f"{rich_escape(m)} {repeats_tag([t['cells'][m]['n'] for t in tests if m in t['cells']])}".rstrip())
            for m in models))
        self.pq_tests, self.pq_models = {}, models
        for t in tests:
            cells = []
            best = min((c["tokens"] for c in t["cells"].values() if c["tokens"] and c["passed"]), default=None)
            for m in models:
                c = t["cells"].get(m)
                # a model's column sorts by its tokens
                cells.append(sort_cell(self.pq_cell(c, best, here), c["tokens"] or None) if c else "[dim]-[/dim]")
            spread = t["spread"]["tokens"]
            sp = f"[yellow]{spread:.1f}×[/yellow]" if spread >= 3 else (f"{spread:.1f}×" if len(t["cells"]) > 1 else "")
            desc = t["cells"][next(iter(t["cells"]))]["rows"][0].get("raw", {}).get("description") or t["name"]
            added = self.app.engine.test_dates.get(t["suite"], t["test"].split(": ", 1)[-1])
            added = sort_cell(added[0] if added[1] else f"≤ {added[0]}", added[0]) if added else ""
            table.add_row(rich_escape(desc[:48]), t["suite"], diff_badge(t["difficulty"]), added, sp, *cells, key=t["test"])
            self.pq_tests[t["test"]] = t
        self.sort_table(table)
        self.sort_table(self.query_one("#pq-summary", DataTable))
        self.query_one("#pq-legend", Static).update(
            f"[dim]{len(tests)} questions · cell: result, median tokens, seconds · [/dim][green]bold[/green][dim] fewest "
            "tokens · [/dim][red]cut[/red][dim] hit max_tokens · [/dim][yellow]over[/yellow][dim] ran past it · ◐ pack "
            "unfinished · ×n answers per question · enter: the answers · ? more[/dim]" + ("\n[yellow]Left out, being rerun with other questions or settings: " + ", ".join(
                f"{os.path.basename(os.path.dirname(p))} · {os.path.basename(p)[:-5]}" for p in sorted(self.superseded))
                + ". Only the new run's answers (◐) are shown for these.[/yellow]" if self.superseded else ""))

    def on_resize(self, event):
        """Refit the tables whose model names are trimmed to the window's width."""
        if getattr(self, "pq_summary_args", None):
            self.fill_pq_summary(*self.pq_summary_args)
            self.sort_table(self.query_one("#pq-summary", DataTable))
        if getattr(self, "pta_shown", False):
            self.fill_pta()
        if getattr(self, "readiness_table", None):
            self.render_readiness()
            self.sort_table(self.query_one("#readiness", DataTable))

    def fill_pq_summary(self, tests, models):
        """One row per shown model over the questions they ALL answered, so totals compare fairly;
        with two models, a head-to-head line."""
        table = self.query_one("#pq-summary", DataTable)
        table.clear(columns=True)
        title = self.query_one("#pq-compare-title", Static)
        shared = [t for t in tests if all(m in t["cells"] for m in models)]
        if len(models) < 2:
            table.display = False
            title.update("")
            return
        table.display = True
        if not shared:
            title.update("[yellow]These models have no question in common (with the filters above).[/yellow]")
            table.display = False
            return
        self.pq_summary_args = (tests, models)    # to refit on resize
        rows = compare.compare_models(shared, models)
        # short headings so every column fits; the line above the table says what each one is
        header = ("Model", "Time", "Passed", "Pass rate", "Med tok", "Tokens", "Tok/✓", "Med s", "Prompt t/s",
                  "Gen t/s", "Fewest", "Fastest", "Cut off")
        best = {k: max((r[k] for r in rows if r[k] is not None), default=None)
                for k in ("passed", "pass_rate", "fewest", "fastest", "avg_pp_tps", "avg_gen_tps")}
        low = {k: min(r[k] for r in rows if r[k] is not None) if any(r[k] is not None for r in rows) else None
               for k in ("med_tokens", "total_tokens", "tokens_per_pass", "med_secs", "total_secs")}

        def hi(v, text, key, good):
            ref = best.get(key) if good == "max" else low.get(key)
            return f"[bold green]{text}[/bold green]" if v is not None and v == ref and len(rows) > 1 else text
        tags = {m: repeats_tag([t["cells"][m]["n"] for t in shared]) for m in models}
        cells = []
        for r in rows:
            tt = r["total_secs"]
            cells.append([r["model"],
                          hi(tt, ("-" if not tt else f"{tt:.1f}s" if tt < 60 else fmt_secs(tt)), "total_secs", "min"),
                          hi(r["passed"], f"{r['passed']}/{r['n']}", "passed", "max")
                          + (f" [dim]{r['score']:.0%}[/dim]" if r["passed"] < r["n"] and r["score"] else ""),
                          hi(r["pass_rate"], f"{r['pass_rate']:.0%}", "pass_rate", "max"),
                          hi(r["med_tokens"], f"{r['med_tokens']:,.0f}" if r["med_tokens"] else "-", "med_tokens", "min"),
                          hi(r["total_tokens"], f"{r['total_tokens']:,.0f}", "total_tokens", "min"),
                          hi(r["tokens_per_pass"], f"{r['tokens_per_pass']:,.0f}" if r["tokens_per_pass"] else "-",
                             "tokens_per_pass", "min"),
                          hi(r["med_secs"], f"{r['med_secs']:.1f}" if r["med_secs"] else "-", "med_secs", "min"),
                          hi(r["avg_pp_tps"], f"{r['avg_pp_tps']:,.0f}" if r["avg_pp_tps"] else "-", "avg_pp_tps", "max"),
                          hi(r["avg_gen_tps"], f"{r['avg_gen_tps']:.1f}" if r["avg_gen_tps"] else "-", "avg_gen_tps",
                             "max"),
                          hi(r["fewest"], str(r["fewest"]), "fewest", "max"),
                          hi(r["fastest"], str(r["fastest"]), "fastest", "max"),
                          (f"[red]{r['cut']}[/red]" if r["cut"] else "0")
                          + (f" [yellow]+{r['over']} over[/yellow]" if r.get("over") else "")])
        if all(t["cells"][m]["n"] == 1 for t in shared for m in models):   # one answer each: Passed says it all
            i = header.index("Pass rate")
            header, cells = header[:i] + header[i + 1:], [c[:i] + c[i + 1:] for c in cells]
        table.add_columns(*header)
        tag_w = max(Text.from_markup(tag).cell_len + 1 for tag in tags.values())
        cells = fit_first_column(header, cells, (self.size.width or self.app.size.width) - 3 - tag_w,
                                 floor=24 - tag_w)   # the column's floor counts the ×n too
        table.add_rows([[f"{rich_escape(c[0])} {tags[r['model']]}"] + c[1:] for c, r in zip(cells, rows)])
        line = f"[b]Comparison[/b] over the {len(shared)} questions all {len(models)} answered"
        if len(models) == 2:
            h = compare.head_to_head(shared, *models)
            a, b = models
            line += (f"\n{a} passed [b]{h['only_a']}[/b] that {b} failed; {b} passed [b]{h['only_b']}[/b] that {a} "
                     f"failed; both passed {h['both']}, both failed {h['neither']}. Fewer tokens: {a} on "
                     f"{h['fewer_a']}, {b} on {h['fewer_b']}" + (f" (median {a}/{b} ratio {h['ratio']:.2f}×)"
                                                               if h["ratio"] else "") + ".")
        shared_speed = sorted({c_m for t in shared for c_m, c in t["cells"].items() if c_m in models
                               and any(r.get("alongside") for r in c["rows"])})
        if shared_speed:
            line += (f"\n[yellow]Some answers of {', '.join(shared_speed)} ran alongside other models, which "
                     "shared the machine's speed: compare their times with care.[/yellow]")
        title.update(line + "  [dim]Time / Tokens: each question's median, added up. Med tok / Med s: median "
                     "per answer. Tok/✓: tokens per answer right. Prompt t/s / Gen t/s: all tokens over all the time "
                     "they took (cached prompts left out). Passed: questions right on every repeat, then the score (partial credit, e.g. checks passed) when some failed. Pass rate (with repeats): answers right, repeats included (each question weighs the same). Fewest / Fastest: questions won; ties count for both. "
                     "Cut off: answers that hit max_tokens. ×n beside a name: answers per question.[/dim]")

    @staticmethod
    def pq_cell(c, best, here):
        mark = ("[green]✓[/green]" if c["passed"] == c["n"] else "[red]✗[/red]" if not c["passed"]
                else f"[yellow]{c['passed']}/{c['n']}[/yellow]")
        if c["n"] > 1 and c["passed"] in (0, c["n"]):
            mark += f"[dim]{c['n']}[/dim]"
        if c["passed"] < c["n"] and c.get("score"):   # partial credit: how close it came
            checks = compare.checks_passed(c["rows"][0]) if c["n"] == 1 else None
            mark += f" [yellow]{checks[0]}/{checks[1]}[/yellow]" if checks else f" [yellow]{c['score']:.0%}[/yellow]"
        tok = c["tokens"]
        tok_s = "-" if not tok else (f"{tok / 1000:.1f}k" if tok >= 1000 else f"{tok:.0f}")
        if tok and best and tok == best and c["passed"]:
            tok_s = f"[bold green]{tok_s}[/bold green]"
        secs = "-" if not c["secs"] else f"{c['secs']:.0f}s" if c["secs"] >= 10 else f"{c['secs']:.1f}s"
        remote = any(r.get("machine") not in (None, here) or (r.get("raw") or {}).get("quantization")
                     for r in c["rows"])
        if remote:
            secs = f"[dim]{secs}[/dim]"
        return (f"{mark} {tok_s} {secs}" + (" [red]cut[/red]" if c["truncated"] else "")
                + (" [yellow]over[/yellow]" if c.get("over") else "")
                + (" [cyan]◐[/cyan]" if c["partial"] else ""))

    PQ_FIXED = ("Test", "Pack", "Level", "Added", "×tokens")   # Per question's columns before the models

    @on(DataTable.CellSelected, "#per-question")
    def per_question_selected(self, event):
        col = event.coordinate.column - len(self.PQ_FIXED)
        t = self.pq_tests.get(event.cell_key.row_key.value)
        if not t or not 0 <= col < len(self.pq_models):
            self.notify("Pick a model's cell to open its answers.")
            return
        c = t["cells"].get(self.pq_models[col])
        entries = [x for x in (answer_entry(r) for r in (c or {}).get("rows", [])) if x]
        if not entries:
            self.notify("No stored answer for this model on this question.", severity="warning")
            return
        self.app.push_screen(AnswerScreen(entries, what="repeat"))

    def fill_overview(self):
        """The first tab, answer first: how many models are ready / undecided / blocked, the reference,
        the best model per use case, the strongest models' verdicts and the runs that settle them."""
        from . import dashboard, insights
        e = self.app.engine
        for k, title in (("ready", "✓ Ready"), ("undecided", "◐ Undecided"), ("blocked", "✗ Blocked"),
                         ("reference", "Reference")):
            self.query_one(f"#ov-{k}").border_title = title
        digits = {k: self.query_one(f"#ov-{k}-n", Static) for k in ("ready", "undecided", "blocked")}
        for k in digits:
            self.query_one(f"#ov-{k}").tooltip = f"Click: the {k} models in Readiness"
        ref_text = self.query_one("#ov-reference-text", Static)
        rows = [r for r in self.rows if r.get("path") not in self.superseded and not r.get("error")]
        glance = self.query_one("#ov-readiness", DataTable)
        glance.clear(columns=True)
        if not rows:
            for d in digits.values():
                d.update("-")
            ref_text.update("[dim]-[/dim]")
            self.query_one("#ov-best", Static).update("  [dim]No finished results yet: run something from Setup.[/dim]")
            self.query_one("#ov-next", Static).update("")
            return
        picked = {m for m in self.app.pq_models if any(r["model"] == m for r in rows)}
        rows, models = insights.prepare(rows, picked)
        table = {l: g for l, g in getattr(self, "readiness_table", {}).items() if not picked or l in picked}
        counts = dashboard.kpis(table)
        for k, d in digits.items():   # smoke results: no verdicts
            d.update(f"{counts[k]} model{'' if counts[k] == 1 else 's'}" if table else "-")
        wanted = getattr(self.app, "insights_ref", None) or e.cfg["defaults"].get("reference")
        ref = insights.default_reference(rows, models, wanted)
        if ref:
            mine = [r for r in rows if r["model"] == ref]
            acc = sum(r["ok"] for r in mine) / len(mine)
            room = max(12, (self.size.width or self.app.size.width) // 4 - 6)
            ref_text.update(f"[b]{rich_escape(mid_trim(ref, room))}[/b]\n[b]{100 * acc:.1f}%[/b] right\n"
                            f"[dim]{len({r['test'] for r in mine})} questions answered[/dim]")
        groups, cell, best = insights.use_case_scores(rows, models, e.packs)
        todo = {}
        for g in groups:
            if g not in best:
                names = [n for n, p in e.packs.items() if verdict.use_case_of(p) == g]
                todo[g] = "run " + ", ".join(names[:3]) + (" …" if len(names) > 3 else "")
        width = self.size.width or self.app.size.width
        name_w = max(24, min(44, width - 80))
        lines = dashboard.best_lines(groups, cell, best, trim_names, name_w=name_w, todo=todo)
        self.query_one("#ov-best", Static).update("\n".join(lines) or "  [dim]No use cases with answers yet.[/dim]")
        # the strongest models' verdicts, glyphs only (enter: the model in Readiness)
        self.query_one("#ov-readiness-heading", Static).display = glance.display = bool(table)
        if table:
            ucs = getattr(self, "readiness_groups", [])
            top = sorted(table, key=lambda l: (dashboard.model_rank(table[l]), l))[:8]   # strongest first
            names = trim_names(top, max(24, width - 4 - 11 * len(ucs) - 4))
            glance.add_columns("Model", *ucs)
            for label, name in zip(top, names):
                glance.add_row(rich_escape(name), *[f"[{dashboard.STYLE[v.status]}]{dashboard.GLYPH[v.status]}[/]" if v
                                                    else "[dim]·[/dim]"
                                                    for v in (table[label].get(g, (None, {}))[0] for g in ucs)],
                               key=label)
        plan = insights.certify_plan(e, list(table), insights.ranking(rows, models, None), limit=3, table=table) \
            if table else []
        nxt = dashboard.next_lines(plan, lambda n: e.packs[n].label if n in e.packs else n)
        self.query_one("#ov-next-heading", Static).display = bool(nxt)
        self.query_one("#ov-next", Static).update("\n".join(nxt))

    @on(DataTable.RowSelected, "#ov-readiness")
    def overview_selected(self, event):
        """Enter on a model in the Overview: its verdicts in full, in Readiness."""
        label = event.row_key.value
        self.query_one(TabbedContent).active = "tab-readiness"
        matrix = self.query_one("#readiness", DataTable)
        try:
            matrix.move_cursor(row=matrix.get_row_index(label))
        except Exception:   # filtered out by Show: the matrix stays where it is
            pass
        matrix.focus()

    def fill_readiness(self, results_dir):
        """One row per model, one glyph cell per use case (dashboard.status_cell), a KPI line above and,
        below, what the highlighted model's verdicts rest on. Enter opens every pack's verdict."""
        from . import dashboard
        matrix = self.query_one("#readiness", DataTable)
        help_text = self.query_one("#readiness-help", Static)
        pane = self.query_one("#readiness-pane", Static)
        matrix.clear(columns=True)
        self.readiness_table = {}
        if os.path.abspath(results_dir) != os.path.abspath(self.app.engine.results_dir):
            help_text.update("[yellow]These are smoke-test results; they don't count toward production readiness."
                             "[/yellow]")
            help_text.display = True
            self.query_one("#readiness-kpis", Static).update("")
            pane.display = False
            return
        e, ran_on = self.app.engine, self.ran_on()
        help_text.update(f"[yellow]Verdicts from the answers{compare.ran_on_note(*ran_on)} only: with fewer answers "
                         "a verdict can differ from all machines'.[/yellow]" if ran_on else "")
        help_text.display = bool(ran_on)
        table = verdict.readiness(e, None, ran_on)
        table = {l: g for l, g in table.items() if any(v.status != "NO DATA" for v, _ in g.values())} or table
        self.readiness_table = table
        self.readiness_lat = verdict.latency_table(e, None, table, ran_on)
        self.readiness_here = e.machine().id
        show = self.query_one("#readiness-show", Select).value or ""
        self.query_one("#readiness-kpis", Static).update(dashboard.kpi_line(dashboard.kpis(table), show)
                                                         if table else "[dim]No verdicts yet: run something from Setup.[/dim]")
        present = {g for t in table.values() for g, (v, _) in t.items() if v.status != "NO DATA"}
        section_of = {u: sec for sec, ucs in verdict.sections(e.packs) for u in ucs}
        self.readiness_groups = [u for u in use_case_order(e) if u in present] + sorted(present - set(section_of))
        self.readiness_sections = section_of
        self.render_readiness()

    def render_readiness(self):
        """The matrix from the verdicts fill_readiness worked out (again on a resize: names are trimmed
        to fit, so every use case stays in view)."""
        from . import dashboard
        matrix = self.query_one("#readiness", DataTable)
        pane = self.query_one("#readiness-pane", Static)
        table, groups = self.readiness_table, self.readiness_groups
        cursor = matrix.cursor_row
        matrix.clear(columns=True)
        show = self.query_one("#readiness-show", Select).value or ""
        # two header lines: the section over its first use case (unless it's the same name), then the use case
        matrix.header_height = 2
        heads, prev = [], None
        for g in groups:
            sec = self.readiness_sections.get(g, "")
            top = sec.upper() if sec != prev and sec.casefold() != g.casefold() else ""
            heads.append(Text(f"{top}\n{g}", style="bold"))
            prev = sec
        order = [l for l in sorted(table, key=lambda l: (dashboard.model_rank(table[l]), l))
                 if not show or dashboard.state(table[l]) == show]
        rows = []
        for label in order:
            gs, cells = table[label], []
            for g in groups:
                v, packs = gs.get(g, (None, {}))
                lat = self.readiness_lat.get(label, {}).get(g, {}).get(self.readiness_here)
                slow = lat is not None and lat.status in ("TOO SLOW", "DOESN'T FIT")
                cells.append(sort_cell(dashboard.status_cell(v, packs, slow), dashboard.cell_rank(v, packs)))
            rows.append(cells)
        cell_w = [max([cell_len(g), 6] + [c[i].cell_len for c in rows]) for i, g in enumerate(groups)]
        room = (self.size.width or self.app.size.width) - 4
        names = trim_names(order, max(20, room - sum(w + 2 for w in cell_w) - 2))
        matrix.add_columns(Text("\nModel", style="bold"), *heads)
        for label, name, cells in zip(order, names, rows):
            matrix.add_row(rich_escape(name), *cells, key=label)
        pane.display = matrix.row_count > 0
        if matrix.row_count:
            row = min(max(cursor, 0), matrix.row_count - 1)
            matrix.move_cursor(row=row)
            self.show_readiness(matrix.coordinate_to_cell_key((row, 0)).row_key.value)

    def show_readiness(self, label):
        """The detail pane: one line per use case of this model (what its verdict rests on, what blocks or
        decides it), with p90 time on this machine."""
        from . import dashboard
        gs = getattr(self, "readiness_table", {}).get(label)
        pane = self.query_one("#readiness-pane", Static)
        if gs is None:
            return
        lat = getattr(self, "readiness_lat", {}).get(label, {})
        width = max([len(g) for g in self.readiness_groups] + [8])
        ran = [g for g in self.readiness_groups if g in gs and gs[g][0].status != "NO DATA"]
        lines = [dashboard.detail_line(g, *gs[g], latency=lat.get(g, {}).get(self.readiness_here), width=width)
                 for g in ran]
        if len(ran) < len(self.readiness_groups):
            lines.append(f"[dim] {'Not run'.ljust(width)}   {', '.join(g for g in self.readiness_groups if g not in ran)}[/dim]")
        answered = [dates.answered_at(r.get("raw") or {}) for r in self.rows if r["model"] == label]
        span = dates.span(answered) if answered else ""
        lines.append(f"[dim] {'Answered ' + span + ' · ' if span else ''}enter: every pack's verdict[/dim]")
        pane.update("\n".join(lines))
        pane.border_title = rich_escape(dashboard.detail_title(label, gs))

    @on(DataTable.RowHighlighted, "#readiness")
    def readiness_highlighted(self, event):
        if event.row_key is not None and event.row_key.value is not None:
            self.show_readiness(event.row_key.value)

    @on(DataTable.RowSelected, "#readiness")
    def readiness_selected(self, event):
        label = event.row_key.value
        if label in getattr(self, "readiness_table", {}):
            self.app.push_screen(ReadinessDetailScreen(label, self.readiness_table[label], self.readiness_lat.get(label, {}),
                                                       self.rows, self.readiness_groups))

    @on(Select.Changed, "#readiness-show")
    def readiness_show_changed(self):
        if getattr(self, "readiness_table", None):
            from . import dashboard
            self.query_one("#readiness-kpis", Static).update(
                dashboard.kpi_line(dashboard.kpis(self.readiness_table), self.query_one("#readiness-show", Select).value or ""))
            self.render_readiness()
            self.sort_table(self.query_one("#readiness", DataTable))


class ReadinessDetailScreen(ModalScreen):
    """Every pack's verdict for one model (why, answers right, when) and its p90 time per machine."""
    BINDINGS = [Binding("escape", "app.pop_screen", "Close"), Binding("q", "app.pop_screen", "Close", show=False)]

    def __init__(self, label, use_cases, latency, rows, groups):
        super().__init__()
        self.label, self.use_cases, self.latency, self.rows, self.groups = label, use_cases, latency, rows, groups

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog", classes="wide"):
            yield Static(f"[b]{rich_escape(self.label)}[/b] [dim]· every pack · esc closes[/dim]")
            yield DataTable(id="readiness-packs", zebra_stripes=True, cursor_type="row")
            yield Static("[b]Fast enough?[/b] [dim]p90 seconds per answer against the pack's limit, per machine: "
                         "measured there, or projected from token counts and that machine's tuned speeds.[/dim]")
            yield DataTable(id="readiness-latency", zebra_stripes=True, cursor_type="none")

    def on_mount(self):
        from . import dashboard
        t = self.query_one("#readiness-packs", DataTable)
        t.add_columns("Use case", "Pack", "Verdict", "Answers right", "Answered", "Why")
        right = collections.Counter(r["suite"] for r in self.rows if r["model"] == self.label and r["ok"])
        answered = collections.Counter(r["suite"] for r in self.rows if r["model"] == self.label)
        when = collections.defaultdict(list)
        for r in self.rows:
            if r["model"] == self.label:
                when[r["suite"]].append(dates.answered_at(r.get("raw") or {}))
        for g in self.groups + [g for g in self.use_cases if g not in self.groups]:
            for name, pv in self.use_cases.get(g, (None, {}))[1].items():
                n = answered[name]
                t.add_row(g, name, f"[{dashboard.STYLE[pv.status]}]{dashboard.GLYPH[pv.status]} {pv.status}[/]",
                          f"{right[name]}/{n}" if n else "-", dates.span(when[name]) if when[name] else "-",
                          rich_escape("; ".join(pv.reasons)[:160]))
        lt = self.query_one("#readiness-latency", DataTable)
        machine_ids = sorted({mid for by in self.latency.values() for mid in by})
        lt.add_columns("Use case", *machine_ids)
        for g, by in self.latency.items():
            lt.add_row(g, *[latency_cell(by.get(mid)) for mid in machine_ids])


# ------------------------------------------------------------------ app
class EvalsApp(App):
    TITLE = "tuieval"
    CSS = """
    #pickers { height: 1fr; }
    .picker { width: 1fr; padding: 0 1; }
    .picker SelectionList { height: 1fr; }
    #models-legend { width: 100%; }
    #filter-row { height: 3; }
    #filter { width: 1fr; }
    #show-hidden { width: auto; }
    #model-detail { height: auto; min-height: 3; max-height: 8; padding: 0 1; background: $boost; }
    #tier-row { height: 3; padding: 0 1; }
    #tier-row Label { padding: 1 1 0 0; }
    #tier-row RadioSet { layout: horizontal; width: auto; height: auto; }
    #tier-row RadioButton { width: auto; margin-right: 2; }
    #options, #options2 { height: 3; padding: 0 1; align-vertical: middle; }
    #options Label { padding: 1 1 0 0; }
    #options Input { width: 12; }
    #options #parallel { width: 8; }
    #estimate { padding: 0 2; height: auto; min-height: 2; }
    #buttons { height: 3; padding: 0 1; }
    #buttons Button { margin-right: 2; }
    #top { height: auto; max-height: 45%; }
    #overall { padding: 0 1; }
    #bar { padding: 0 1; width: 100%; }
    #bar Bar { width: 1fr; }
    #queue { height: auto; max-height: 12; }
    #current { height: 3; padding: 0 1; background: $boost; }
    #done-bar { height: 3; padding: 0 1; background: $boost; display: none; }
    #done-bar Button { margin-right: 2; }
    #streams { height: 1fr; }
    .stream { width: 1fr; padding: 0 1; }
    #reasoning { color: $text-muted; }
    StreamView { height: 1fr; border: none; padding: 0; }
    #tabs { height: 12; }
    AddModelScreen, ConfirmScreen, RetestScreen { align: center middle; }
    RetestScreen #start { width: auto; }
    SelectionList > .selection-list--button, SelectionList > .selection-list--button-highlighted {
        color: $panel; background: $panel;
    }
    SelectionList > .selection-list--button-selected, SelectionList > .selection-list--button-selected-highlighted {
        color: $success; background: $panel; text-style: bold;
    }
    Checkbox > .toggle--button { color: $panel; }
    Checkbox.-on > .toggle--button { color: $success; text-style: bold; }
    #dialog { width: 80; height: auto; max-height: 90%; padding: 1 2; border: thick $primary; background: $surface; }
    #dialog.wide { width: 120; }
    #dialog SelectionList, #dialog OptionList { height: auto; max-height: 20; }
    PresetsScreen, ScanScreen, SessionsScreen, ChoiceScreen, PickTestsScreen, HelpScreen { align: center middle; }
    #help-body { height: auto; max-height: 30; }
    #dialog Input, #dialog Select { margin-bottom: 1; }
    .dialog-buttons { height: 3; margin-top: 1; }
    .dialog-buttons Button { margin-right: 2; }
    #results-info { padding: 0 1; height: auto; }
    #ov-body { height: 1fr; }
    #ov-cards { height: 5; margin: 1 0 0 0; }
    .card { width: 1fr; height: 5; border: round $primary; border-title-color: $text; border-title-style: bold;
            padding: 0 1; margin-right: 1; }
    .card-ready:hover, .card-undecided:hover, .card-blocked:hover { border: round $accent; background: $boost; }
    .card-n { text-style: bold; }
    .card-ready .card-n { color: $success; }
    .card-undecided .card-n { color: $warning; }
    .card-blocked .card-n { color: $error; }
    .ov-heading { text-style: bold; color: $text-muted; padding: 1 1 0 1; }
    #ov-best { height: auto; text-wrap: nowrap; text-overflow: ellipsis; }
    #ov-readiness { height: auto; margin: 0 1; }
    #ov-next { height: auto; text-wrap: nowrap; text-overflow: ellipsis; }
    #readiness-controls { height: 3; }
    #readiness-kpis { width: 1fr; padding: 1 1 0 1; }
    #readiness-show { width: 22; }
    #readiness-help { padding: 0 1; height: auto; }
    #tab-readiness { height: 1fr; }
    #readiness { height: 1fr; }
    #readiness-pane { height: auto; max-height: 12; border: round $accent; border-title-color: $text;
                      border-title-style: bold; padding: 0 1; text-wrap: nowrap; text-overflow: ellipsis; }
    #readiness-legend { padding: 0 1; height: 1; }
    ReadinessDetailScreen { align: center middle; }
    #readiness-packs { height: auto; max-height: 24; }
    #readiness-latency { height: auto; max-height: 10; }
    #machine { padding: 0 1; height: auto; }
    #tune-status { padding: 0 1; height: auto; min-height: 2; background: $boost; }
    #tune-log { height: 1fr; }
    #results-top { height: auto; }
    #results-info { width: 1fr; height: auto; }
    #results-top #results-machine { width: 40; }
    #results-top #results-hosted-any { width: auto; }
    #toggle-smoke { width: auto; min-width: 32; }
    #pq-controls { height: 3; }
    #pta-controls { height: 3; }
    #ins-controls { height: 3; }
    #ins-controls Select { width: 40; margin-right: 1; }
    #ins-controls #ins-cost { width: 20; }
    #ins-body { height: 1fr; }
    .ins-card { height: auto; border: round $primary; border-title-color: $text; border-title-style: bold;
                padding: 0 1; margin: 1 1 0 0; }
    .ins-head { margin-bottom: 1; }
    .ins-chart { text-wrap: nowrap; text-overflow: ellipsis; }
    .ins-more { margin-top: 1; }
    #pta-controls Select { width: 28; margin-right: 1; }
    #pta-controls #pta-sort { width: 18; }
    #pta-controls #pta-min-score { width: 18; }
    #pta-note { padding: 1 1 0 1; height: auto; }
    #pta { width: 1fr; height: auto; max-height: 1fr; margin-top: 1; }
    #pta-left-out { height: auto; padding: 1 1 0 1; }
    #pta-legend { height: auto; padding: 1 1 0 1; }
    #pq-controls Checkbox { width: auto; }
    #pq-controls Select { width: 22; margin-right: 1; }
    #pq-models { margin-right: 1; min-width: 20; }
    #fail-controls { height: 3; }
    #fail-models { margin-right: 1; min-width: 20; }
    #fail-kind { width: 28; margin-right: 1; }
    #fail-count { width: auto; padding: 1 1; }
    #fail-bar { height: 1; padding: 0 1; margin-top: 1; }
    #fail-legend { height: auto; padding: 0 1; margin-bottom: 1; link-style: none; link-style-hover: underline; }
    #pta-left-out { link-style: underline; }
    #tab-failures { height: 1fr; }
    #failures { height: 1fr; }
    #fail-pane { height: auto; max-height: 8; border: round $accent; border-title-color: $text;
                 border-title-style: bold; padding: 0 1; }
    #pq-compare-title { padding: 0 1; height: auto; }
    #pq-summary { height: auto; }   /* every picked model, no scrolling: the tab scrolls instead */
    #pq-legend { padding: 0 1; height: auto; }
    /* Tabs must read as tabs, not as a line of text: each tab is a button-like chip on its own band,
       the active one filled with the accent colour. (Textual's default: dimmed words on the background.) */
    Tabs { background: $panel; }
    Tab { color: $foreground 85%; background: $boost; padding: 0 1; margin: 0 1 0 0; }
    Tab:ansi { text-style: not dim; }
    Tab:hover { color: $foreground; background: $primary 40%; }
    Tab.-active { color: $text; background: $accent; text-style: bold; }
    Tab.-active:hover { background: $accent; }
    Underline > .underline--bar { color: $accent; background: $panel; }
    AnswerScreen { align: center middle; }
    #answer-dialog { width: 96%; height: 94%; border: thick $primary; background: $surface; padding: 0 1; }
    #answer-head { height: auto; }
    #answer-grading { height: auto; max-height: 9; background: $boost; }
    #answer-grading-text { height: auto; padding: 0 1; }
    #answer-tabs { height: 1fr; }
    #answer-tabs ContentSwitcher { height: 1fr; }
    #answer-tabs TabPane { height: 1fr; padding: 0; }
    #answer-tabs TabPane > Horizontal { height: 1fr; }
    #answer-tabs TextArea { height: 1fr; border: none; }
    #answer-reasoning { color: $text-muted; }
    """
    BINDINGS = [Binding("ctrl+q", "quit_app", "Quit", show=False), Binding("question_mark", "help", "Help")]

    def action_help(self):
        if not isinstance(self.screen, HelpScreen):
            self.push_screen(HelpScreen(type(self.screen).__name__))

    def __init__(self, engine_kwargs):
        super().__init__()
        self.engine = engine.Engine(**engine_kwargs)
        self.worker = None
        self.closing = False
        self.sessions = []  # RunScreen/TuneScreen started since launch, oldest first; kept until quit
        self.queue = []     # QueuedRun/QueuedTune waiting their turn, next first; dropped on quit
        self._finished_last = None

    @property
    def presets_path(self):
        return os.path.join(os.path.dirname(os.path.abspath(self.engine.models_path)), "presets.toml")

    @property
    def state_path(self):
        return os.path.join(self.engine.log_dir, "tui_state.json")

    def load_state(self):
        try:
            with open(self.state_path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def save_state(self, state):
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(self.state_path, "w") as f:
                json.dump(state, f)
        except OSError:
            pass

    def on_mount(self):
        self.push_screen(SetupScreen())
        for err in self.engine.pack_errors:
            self.notify(err, severity="error", timeout=15)
        self.set_interval(1.0, self.refresh_live)

    # -- sessions: every run and tune started here stays reopenable (w) until the app quits
    def add_session(self, screen, show=True):
        self.sessions.append(screen)
        screen.session_name = f"session-{len(self.sessions)}"
        self.install_screen(screen, screen.session_name)  # installed screens survive being popped
        if show:
            self.push_screen(screen.session_name)
        else:
            self.run_worker(self._mount_behind(screen), exclusive=False)

    async def _mount_behind(self, screen):
        """Start a queued run without taking over the screen you're on: a screen only starts its
        work once mounted, so mount it and step straight back (it keeps going, like after esc)."""
        await self.push_screen(screen.session_name)
        if self.screen is screen:
            self.pop_screen()

    @property
    def active_session(self):
        return next((s for s in self.sessions if s.running), None)

    def is_busy(self):
        """A run or tune owns the model servers (one at a time), or queued ones are about to."""
        return bool(self.active_session or (self.worker and self.worker.is_alive()) or self.queue)

    def busy_text(self):
        s = self.active_session
        what = s.live_text() if s else "The last run is still stopping its server"
        return what + (f" (+{len(self.queue)} queued)" if self.queue else "")

    def taken(self, tier):
        """The "model/pack" pairs of this tier already in the run going (not finished) or in the queue."""
        out = set()
        run = self.active_session
        if isinstance(run, RunScreen) and run.running and run.jobs and run.jobs[0].tier == tier:
            out |= {j.key for j in run.jobs if j.status in ("waiting", "loading", "running")}
        for q in self.queue:
            if q.kind == "Run" and q.sel["tier"] == tier:
                out |= q.keys()
        return out

    # -- the queue: Start or t while something runs adds to it; each item starts when the one before ends
    def start_or_queue(self, item):
        skipped = set()
        if self.is_busy() and item.kind == "Run" and not item.deliberate():
            mine = item.keys()
            skipped = mine & self.taken(item.sel["tier"])
            if skipped == mine:
                self.notify(f"Already running or queued, so nothing was added: {short_keys(skipped)}.", timeout=10)
                return
            if skipped:
                item.drop(skipped, self.engine)
                if not item.jobs:
                    self.notify(f"Nothing new to run: {item.problem}. Already running or queued: "
                                f"{short_keys(skipped)}.", timeout=10)
                    return
        if not self.is_busy():
            screen, problem = item.make(self.engine)
            if problem:
                self.notify(f"Can't start {item.title}: {problem}", severity="warning", timeout=15)
                return
            self.add_session(screen)
            return
        run = self.active_session
        if item.kind == "Run" and isinstance(run, RunScreen) and run.running \
                and item.sel["tier"] != run.jobs[0].tier:
            self.notify(f"The run going is {run.jobs[0].tier.title()} and this is {item.sel['tier'].title()}, "
                        "so it can't join it.", timeout=10)
        elif item.kind == "Run" and isinstance(run, RunScreen) and run.running:
            def picked(choice):
                if choice == "add":
                    self.add_to_run(run, item)
                elif choice == "queue":
                    self.enqueue(item)
            what = short_keys(item.keys(), 6)
            skip = (f"\n\nLeft out, already running or queued: {short_keys(skipped)}." if skipped else "")
            self.push_screen(ChoiceScreen(
                f"A run is going: {run.live_text()}.\n\nAdd {what} to it? Its models run after the ones "
                f"already in it.\nOr queue it as a separate run that starts when this one ends.{skip}",
                [("add", "Add to this run", "success"), ("queue", f"Queue it as #{len(self.queue) + 1}", "primary"),
                 ("keep", "Cancel", "default")]), picked)
            return
        self.enqueue(item)

    def add_to_run(self, run, item):
        jobs, problem = item.plan(self.engine)
        added, why = self.engine.add_jobs(jobs) if jobs else ([], problem)
        if not added:
            if why and why.startswith("everything picked is already in the run"):
                self.notify(f"Not added: {why}.", timeout=10)   # queueing it again would only duplicate it
                return
            self.notify(f"Not added: {why}. Queued it instead.", severity="warning", timeout=10)
            self.enqueue(item)
            return
        run.handle("jobs_added", {"jobs": added})
        models = sorted({j.label for j in added})
        self.notify(f"Added {len(added)} pack run(s) to the run going: {', '.join(models)}. x removes a pack not started yet.", timeout=10)
        self.refresh_live()

    def enqueue(self, item):
        ahead = self.busy_text()
        self.queue.append(item)
        if not self.active_session:   # the last run already ended (its server may still be stopping):
            self.set_timer(0.3, self.start_next)   # nothing else would start the queue
        self.notify(f"Queued #{len(self.queue)}: {item.title}. It starts by itself after: {ahead}. "
                    "w shows the queue.", timeout=10)
        self.refresh_live()
        if isinstance(self.screen, SetupScreen):
            self.screen.update_estimate()

    def session_finished(self, screen):
        """A run or tune ended (finished, failed or cancelled): start the next queued item, if any."""
        self._finished_last = screen
        if self.queue:
            self.set_timer(0.3, self.start_next)

    def start_next(self):
        if self.closing or not self.queue or self.active_session:
            return
        if self.worker and self.worker.is_alive():   # still stopping the last server
            self.set_timer(0.3, self.start_next)
            return
        item = self.queue.pop(0)
        screen, problem = item.make(self.engine)
        if problem:
            self.notify(f"Skipped queued {item.title}: {problem}", severity="error", timeout=30)
            self.start_next()
            self.refresh_sessions_list()
            return
        # show it if you were watching the one that just ended (or are on Setup); otherwise it starts behind
        show = isinstance(self.screen, SetupScreen) or self.screen is self._finished_last
        if show:
            self.back_to_setup()
        self.add_session(screen, show=show)
        more = f" · {len(self.queue)} more queued" if self.queue else ""
        self.notify(f"Started queued {item.title}{more}" + ("" if show else " · w to watch"), timeout=10)
        self.refresh_sessions_list()
        self.refresh_live()

    def refresh_sessions_list(self):
        for sc in self.screen_stack:
            if isinstance(sc, SessionsScreen):
                sc.fill()

    def ask_cancel(self, question, stop, confirm):
        """Cancel the current run or tune; with a queue, also ask whether the queue goes too."""
        if not self.queue:
            if confirm:
                self.push_screen(ConfirmScreen(question), lambda yes: yes and stop())
            else:
                stop()
            return

        def picked(choice):
            if choice == "all":
                self.queue.clear()
                self.refresh_live()
            if choice in ("this", "all"):
                stop()
        n = len(self.queue)
        self.push_screen(ChoiceScreen(
            f"{question}\n\n{n} more queued: {'; '.join(i.title for i in self.queue[:3])}"
            f"{' …' if n > 3 else ''}.\nCancel only this one (the queue goes on), or the queue as well?",
            [("this", "Cancel this one", "warning"), ("all", f"Cancel it and the {n} queued", "error"),
             ("keep", "Keep going", "default")]), picked)

    def queue_loss_text(self):
        if not self.queue:
            return ""
        return (f"\n\nThe {len(self.queue)} queued item(s) are dropped (the queue isn't kept after quitting): "
                + "; ".join(i.title for i in self.queue) + ".")

    def back_to_setup(self, clear_models=False):
        """clear_models: Setup is being shown for a new pick (New run, Back), so no model stays ticked."""
        while len(self.screen_stack) > 2 and not isinstance(self.screen, SetupScreen):
            self.pop_screen()
        if clear_models and isinstance(self.screen, SetupScreen):
            self.screen.clear_models()

    def show_session(self, screen):
        if screen is None or screen is self.screen:
            return
        self.back_to_setup()
        self.push_screen(screen.session_name)

    def open_sessions(self):
        if not self.sessions:
            self.notify("No runs or tunes yet in this session.")
            return
        self.push_screen(SessionsScreen(), self.show_session)

    def refresh_live(self):
        """Header line for a run or tune that's going on behind the current screen."""
        s = self.active_session
        queued = f" · {len(self.queue)} queued" if self.queue else ""
        self.sub_title = f"● {s.live_text()}{queued} · w to watch" if s and s is not self.screen else queued.lstrip(" ·")

    def start_tune(self, labels, on_event, finished):
        """Tune models one after another on a worker thread (tune.py); finished(summary) on the UI thread."""
        from . import tune
        e = self.engine
        e.on_event = on_event
        e._cancel.clear()
        e._skip.clear()

        def work():
            done, failed = [], []
            waited_out = False
            try:
                with e.machine_lock(f"tune: {', '.join(labels)}"):
                    for label in labels:
                        if e._cancel.is_set():
                            break
                        on_event("tune_model", label=label)
                        try:
                            p = tune.tune(e, label, lambda kind, **d: on_event(kind, label=label, **d))
                            ms = p["measured"]
                            gain = f" ({tune.gain_text(ms)})" if tune.gain_text(ms) else ""
                            if p["meta"].get("warnings"):
                                gain += " (warning: it pushes other apps' memory to swap; see the log)"
                            if not p["meta"].get("answer_guard", True):
                                gain += " (answers depend on these settings: rerun its evals here)"
                            done.append(f"{label}{gain}")
                        except (engine.ModelFailed, engine.Cancelled) as ex:
                            failed.append(label)
                            on_event("tune_error", label=label, message=str(ex) or "cancelled")
                        except Exception as ex:  # never leave the screen hanging
                            failed.append(label)
                            on_event("tune_error", label=label, message=f"unexpected error: {ex!r}")
            except engine.Cancelled:
                waited_out = True
            summary = ("Cancelled while waiting for another tuieval window. " if waited_out else "") + \
                (f"Tuned: {', '.join(done)}." if done else "Nothing tuned.") + \
                (f" Not tuned: {', '.join(failed)}." if failed else "")
            if not self.closing:
                self.call_from_thread(finished, summary)
        self.worker = threading.Thread(target=work, name="tune")
        self.worker.start()

    def start_agree(self, a, b, on_event, finished):
        """Compare two models' servers (agree.py) on a worker thread; finished(summary) on the UI thread."""
        from . import agree
        e = self.engine
        e.on_event = on_event
        e._cancel.clear()
        e._skip.clear()

        def work():
            summary = ""
            try:
                with e.machine_lock(f"agree: {a} vs {b}"):
                    res, path = agree.run(e, a, b, agree.corpus(),
                                          emit=lambda **d: on_event("agree_progress", **d))
                    on_event("agree_report", lines=agree.report(res) + [f"saved {os.path.relpath(path, e.root)}"])
                    summary = f"Top-1 agreement {res['overall']['top1_agree']:.2%}" + (
                        f", mean KL {res['overall']['kl_mean']:.4f}" if "kl_mean" in res["overall"] else "") + "."
            except engine.Cancelled:
                summary = "Cancelled."
            except engine.ModelFailed as ex:
                summary = f"Not compared: {ex}"
            except Exception as ex:  # never leave the screen hanging
                summary = f"Not compared: unexpected error: {ex!r}"
            if not self.closing:
                self.call_from_thread(finished, summary)
        self.worker = threading.Thread(target=work, name="agree")
        self.worker.start()

    def start_run(self, jobs, on_event, parallel=None):
        self.engine.on_event = on_event
        # A plain (non-daemon) thread, so quitting can wait for servers to be stopped.
        self.worker = threading.Thread(target=self.engine.run, args=(jobs, parallel), name="engine")
        self.worker.start()

    def on_unmount(self):
        """However the app ends, never leave a model server running."""
        if self.worker and self.worker.is_alive():
            self.closing = True
            self.engine.cancel()
            self.worker.join(90)

    def action_quit_app(self):
        if self.worker and self.worker.is_alive():
            def confirmed(yes):
                if yes:
                    self.queue.clear()   # nothing new may start while it stops
                    self.notify("Stopping the current request and the model server…")
                    self.engine.cancel()
                    # Don't join() here: the engine thread still delivers events to this UI thread.
                    self.set_interval(0.2, lambda: None if self.worker.is_alive() else self.exit())
            self.push_screen(ConfirmScreen("A run is in progress. Stop it and quit?" + self.queue_loss_text()),
                             confirmed)
        else:
            self.exit()


def main(argv=None):
    p = argparse.ArgumentParser(prog="tuieval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", help="models.toml (default: the workspace's)")
    p.add_argument("--packs-dir", help="packs folder (default: the workspace's packs/)")
    p.add_argument("--results-dir")
    p.add_argument("--log-dir")
    a = p.parse_args(argv)
    EvalsApp(dict(models_path=a.models, packs_dir=a.packs_dir, results_dir=a.results_dir,
                  log_dir=a.log_dir)).run()


if __name__ == "__main__":
    main()
