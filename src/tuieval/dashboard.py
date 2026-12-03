"""Glanceable pieces for the Results screen: status cells, KPI counts, smooth bars, the readiness
matrix's order and detail text. Pure functions from data (verdict.readiness, pta.index, …) to Rich
markup, so they are tested without the TUI."""
from rich.markup import escape

# One status vocabulary everywhere: the glyph and colour of a verdict.
GLYPH = {"PASS": "✓", "FAIL": "✗", "INCONCLUSIVE": "◐", "NO DATA": "·"}
STYLE = {"PASS": "bold green", "FAIL": "bold red", "INCONCLUSIVE": "yellow", "NO DATA": "dim"}
STATE_ORDER = ("ready", "undecided", "blocked", "not run")   # best first: undecided may still pass
STATE_LABEL = {"ready": ("✓", "bold green", "ready"), "blocked": ("✗", "bold red", "blocked"),
               "undecided": ("◐", "yellow", "undecided"), "not run": ("·", "dim", "not run")}

EIGHTHS = " ▏▎▍▌▋▊▉█"


def bar(frac, width, style="", empty=""):
    """A bar frac (0..1) of width cells, in eighth-cell steps (▏▎▍▌▋▊▉█), padded to width with spaces
    or `empty` markup style ("" leaves the rest blank). Markup."""
    frac = min(1.0, max(0.0, frac or 0.0))
    eighths = round(frac * width * 8)
    full, part = divmod(eighths, 8)
    text = "█" * full + (EIGHTHS[part] if part else "")
    pad = width - len(text)
    out = f"[{style}]{text}[/]" if style and text else text
    if pad > 0:
        out += f"[{empty}]{'░' * pad}[/]" if empty else " " * pad
    return out


def evidence(packs):
    """A use case's numbers over its packs ({pack: Verdict}): answers, right, critical failures,
    whether every pack is certified, and the 95% interval of the worst pack that ran."""
    ran = [v for v in packs.values() if v.evidence]
    trials = sum(v.evidence["trials"] for v in ran)
    passed = sum(v.evidence["passed"] for v in ran)
    return {"trials": trials, "passed": passed, "accuracy": passed / trials if trials else None,
            "critical": sum(v.evidence["critical_failures"] for v in ran),
            "critical_trials": sum(v.evidence["critical_trials"] for v in ran),
            "certified": bool(ran) and all(v.evidence["certified"] for v in ran),
            "acc_lo": min((v.evidence["acc_lo"] for v in ran), default=None),
            "acc_hi": min((v.evidence["acc_hi"] for v in ran), default=None)}


def status_cell(v, packs, slow=False):
    """A matrix cell: the glyph and the accuracy, or a failure's cause in a word when it failed on
    critical failures (✗ 3 crit). slow: too slow on this machine (⏱). Markup."""
    if v is None or v.status == "NO DATA":
        return "[dim]·[/dim]"
    ev = evidence(packs)
    if v.status == "FAIL" and ev["critical"]:
        text = f"✗ {ev['critical']} crit"
    elif ev["accuracy"] is None:
        text = GLYPH[v.status]
    else:
        text = f"{GLYPH[v.status]} {100 * ev['accuracy']:.0f}%"
    return f"[{STYLE[v.status]}]{text}[/]" + (" [bold red]⏱[/]" if slow else "")


def cell_rank(v, packs):
    """Sort value of a matrix cell: pass > undecided > fail, then accuracy; None (last) for no data."""
    if v is None or v.status == "NO DATA":
        return None
    acc = evidence(packs)["accuracy"] or 0.0
    return {"FAIL": 0, "INCONCLUSIVE": 1, "PASS": 2}[v.status] + acc


def state(use_cases):
    """A model's overall state from {use case: (Verdict, packs)}: ready (passes at least one use case),
    blocked (fails one, passes none), undecided (only undecided ones) or not run."""
    statuses = {v.status for v, _ in use_cases.values()}
    if "PASS" in statuses:
        return "ready"
    if "FAIL" in statuses:
        return "blocked"
    return "undecided" if "INCONCLUSIVE" in statuses else "not run"


def kpis(table):
    """{state: number of models} over verdict.readiness's table, every state present (0 if none)."""
    out = dict.fromkeys(STATE_ORDER, 0)
    for use_cases in table.values():
        out[state(use_cases)] += 1
    return out


def kpi_line(counts, picked=""):
    """One line: ✓ 3 ready   ◐ 29 undecided   ✗ 38 blocked   · 12 not run (the picked state underlined)."""
    parts = []
    for s in STATE_ORDER:
        glyph, style, label = STATE_LABEL[s]
        part = f"[{style}]{glyph} {counts.get(s, 0)}[/] {label}"
        parts.append(f"[u]{part}[/u]" if s == picked else part)
    return "   ".join(parts)


def model_rank(use_cases):
    """Sort key for a model in the matrix, strongest first: more use cases passed, then the accuracy over
    every answer it gave, then fewer failures; models with no answers last."""
    statuses = [v.status for v, _ in use_cases.values()]
    trials = passed = 0
    for _, packs in use_cases.values():
        ev = evidence(packs)
        trials, passed = trials + ev["trials"], passed + ev["passed"]
    return (not trials, -statuses.count("PASS"), -(passed / trials if trials else 0), statuses.count("FAIL"))


def _pct(x):
    return f"{100 * x:.0f}"


def detail_line(use_case, v, packs, latency=None, width=14):
    """One line of the detail pane: what a use case's verdict rests on, or what blocks or decides it."""
    name = escape(use_case[:width].ljust(width))
    if v is None or v.status == "NO DATA":
        return f" {name} [dim]·  not run[/dim]"
    ev = evidence(packs)
    word = "UNDECIDED" if v.status == "INCONCLUSIVE" else v.status
    head = f" {name} [{STYLE[v.status]}]{GLYPH[v.status]} {word}[/]{' ' * (9 - len(word))}"
    acc = (f"{100 * ev['accuracy']:.1f}% right" if ev["accuracy"] is not None else "")
    if v.status == "PASS":
        what = f"{acc} (95% CI {_pct(ev['acc_lo'])}–{_pct(ev['acc_hi'])})"
        if ev["critical_trials"]:
            what += f" · 0 critical in {ev['critical_trials']} trials"
    elif v.status == "FAIL":
        bad = next((pv for pv in packs.values() if pv.status == "FAIL"), v)
        what = escape(bad.reasons[0] if bad.reasons else "")
        if len(packs) > 1:
            what = f"{escape(next(n for n, pv in packs.items() if pv is bad))}: {what}"
    else:
        pending = next((pv for pv in packs.values() if pv.status == "INCONCLUSIVE"), v)
        what = (f"{acc} so far · " if acc else "") + f"[yellow]→[/] {escape(pending.reasons[0] if pending.reasons else '')}"
    lat = ""
    if latency is not None and latency.status in ("OK", "TOO SLOW") and latency.p90_s is not None:
        style = "green" if latency.status == "OK" else "bold red"
        lat = f" · [{style}]p90 {latency.p90_s:.0f}s {'✓' if latency.status == 'OK' else '⏱ too slow'}[/] [dim]{latency.kind}[/dim]"
    elif latency is not None and latency.status == "DOESN'T FIT":
        lat = " · [bold red]doesn't fit here[/]"
    return f"{head}  {what}{lat}"


def detail_title(label, use_cases):
    """The detail pane's title: the model and, in a few words, where it stands."""
    ready = [g for g, (v, _) in use_cases.items() if v.status == "PASS"]
    failed = [g for g, (v, _) in use_cases.items() if v.status == "FAIL"]
    undecided = [g for g, (v, _) in use_cases.items() if v.status == "INCONCLUSIVE"]
    if ready:
        where = "ready for " + ", ".join(ready)
    elif failed:
        where = "not ready for " + ", ".join(failed)
    elif undecided:
        where = "undecided for " + ", ".join(undecided)
    else:
        where = "not run yet"
    return f"{label} · {where}"


def frontier(models, cost="tokens"):
    """Models on the accuracy/cost Pareto front: no other model is at least as accurate and cheaper
    (or as cheap and more accurate). models: pta.index's model dicts (A accuracy %, tokens, total_s)."""
    key = "tokens" if cost == "tokens" else "total_s"
    pts = [(m["model"], m.get("A") or 0, m.get(key)) for m in models if m.get(key) is not None]
    out = set()
    for name, acc, c in pts:
        if not any((a >= acc and cc <= c) and (a > acc or cc < c) for n, a, cc in pts if n != name):
            out.add(name)
    return out


# ---------------------------------------------------------------- Overview
def heat(acc):
    """Colour for an accuracy: green 90%+, yellow 75%+, orange 50%+, red below."""
    return "green" if acc >= 0.9 else "yellow" if acc >= 0.75 else "#ff8c00" if acc >= 0.5 else "red"


def best_lines(groups, cell, best, trim=lambda names, w: names, name_w=34, bar_w=16, todo=None):
    """BEST PER USE CASE: one line per use case: the best model(s), a bar of their accuracy and the
    runner-up with the gap (tie: under 5 points). todo: {use case: what to run} for those nobody has
    answered enough of. trim(names, width): how to shorten model names. Markup lines."""
    gw = max([len(g) for g in groups] + [8])
    lines = []
    for g in groups:
        if g not in best:
            hint = f"   [yellow]→[/] {escape(todo[g])}" if todo and todo.get(g) else ""
            lines.append(f"  [b]{escape(g.ljust(gw))}[/b]  [dim]no model has answered most of it yet[/dim]{hint}")
            continue
        tops, ranked = best[g]
        top = ranked[0][1]
        tied = f" +{len(tops) - 1} tied" if len(tops) > 1 else ""
        who = (trim([tops[0]], name_w - len(tied))[0] + tied).ljust(name_w)
        line = f"  [b]{escape(g.ljust(gw))}[/b]  {escape(who)} {bar(top, bar_w, heat(top))} [b]{100 * top:3.0f}%[/b]"
        rest = [x for x in ranked if x[0] not in tops]
        if rest:
            gap = top - rest[0][1]
            nxt = trim([rest[0][0]], 30)[0]
            line += f"   [dim]next[/dim] {escape(nxt)} {100 * rest[0][1]:.0f}%"
            line += "  [yellow]close[/]" if gap < 0.05 else f" [dim](−{100 * gap:.0f} pts)[/dim]"
        elif len(ranked) == 1:
            line += "   [dim]only model with enough answers[/dim]"
        lines.append(line)
    return lines


def duration(secs):
    secs = int(secs)
    if secs >= 3600:
        return f"{secs // 3600}h{secs % 3600 // 60:02d}m"
    return f"{max(1, secs // 60)} min"


def next_lines(plan, pack_label=lambda n: n, limit=3):
    """DO NEXT: the Certify runs that settle the strongest models' open verdicts (insights.certify_plan),
    numbered, with the answers and time each takes. Markup lines."""
    lines = []
    for i, (m, todo) in enumerate(plan[:limit], 1):
        answers, secs = sum(x[1] for x in todo), sum(x[2] for x in todo)
        packs = ", ".join(pack_label(n) for n, *_ in todo)
        lines.append(f"  [b]{i}.[/b] Certify [b]{escape(m)}[/b] on {escape(packs)}"
                     f"  [dim]~{answers} answers · ~{duration(secs)}[/dim]")
    return lines
