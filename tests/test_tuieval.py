"""End-to-end and unit tests. Run from the repo root:  python -m unittest discover -s tests

Uses a temporary workspace and tests/mock_server.py on a free local port; no model or GPU needed.
"""
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import time
import unittest
import unittest.mock
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# Caches (GGUF headers) go to a scratch folder, never the user's own; subprocesses inherit it.
_CACHE = tempfile.TemporaryDirectory()
os.environ["XDG_CACHE_HOME"] = _CACHE.name
GRADERS = ("answer", "rag", "reply", "tool_call", "code")


def tuieval(ws, *args, check=True, ports=""):
    """Run the CLI. ports: where it may look for running servers (never the machine's real ones)."""
    env = dict(os.environ, TUIEVAL_HOME=ws, NO_COLOR="1", TUIEVAL_DETECT_PORTS=str(ports))
    p = subprocess.run([sys.executable, "-m", "tuieval", *args], capture_output=True, text=True, env=env,
                       timeout=300)
    if check and p.returncode:
        raise AssertionError(f"tuieval {' '.join(args)} exited {p.returncode}:\n{p.stdout}\n{p.stderr}")
    return p


def read(path):
    with open(path) as f:
        return f.read()


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Mock:
    def __init__(self, packs, mode, port=None, delay=0.0, *args):
        self.port = port or free_port()
        self.proc = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_server.py"), "--port", str(self.port),
                                      "--packs", packs, "--mode", mode, "--delay", str(delay), *args],
                                     stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=1)
                return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("mock server didn't start")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(10)


class EmptyWorkspace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def test_not_a_workspace(self):
        p = tuieval(self.ws, "list", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("tuieval init", p.stderr)

    def test_zero_packs(self):
        tuieval(self.tmp.name, "init", self.ws)
        for f in ("models.toml", "packs", "graders", ".gitignore"):
            self.assertTrue(os.path.exists(os.path.join(self.ws, f)), f)
        self.assertIn("none yet", tuieval(self.ws, "list", "--packs").stdout)
        self.assertIn("Models: none yet", tuieval(self.ws, "list").stdout)
        self.assertIn("No packs yet", tuieval(self.ws, "selftest").stdout)
        p = tuieval(self.ws, "run", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("new-pack", p.stderr)
        self.assertIn("no results", tuieval(self.ws, "verdict", check=False).stderr)

    def test_init_keeps_existing_files(self):
        tuieval(self.tmp.name, "init", self.ws)
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write("\n# mine\n")
        self.assertIn("nothing changed", tuieval(self.ws, "init").stdout)
        self.assertIn("# mine", read(os.path.join(self.ws, "models.toml")))


class Starters(unittest.TestCase):
    """Every starter template passes selftest, so a new pack starts from a working example."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ws = os.path.join(cls.tmp.name, "ws")
        tuieval(cls.tmp.name, "init", cls.ws)
        for g in GRADERS:
            tuieval(cls.ws, "new-pack", f"demo-{g.replace('_', '-')}", "--grader", g)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_selftest_passes(self):
        out = tuieval(self.ws, "selftest").stdout
        self.assertEqual(out.count(" ok"), len(GRADERS), out)

    def test_new_pack_refuses_existing(self):
        p = tuieval(self.ws, "new-pack", "demo-answer", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("already exists", p.stderr)

    def test_run_and_verdicts(self):
        packs = os.path.join(self.ws, "packs")
        good, bad = Mock(packs, "oracle"), Mock(packs, "wrong")
        try:
            with open(os.path.join(self.ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.good]\nurl = "http://127.0.0.1:{good.port}"\n'
                        f'\n[servers.bad]\nurl = "http://127.0.0.1:{bad.port}"\n')
            tuieval(self.ws, "add", "mock", "--server", "good", "--label", "good-mock")
            tuieval(self.ws, "add", "mock", "--server", "bad", "--label", "bad-mock")
            tuieval(self.ws, "run", "--tier", "certify")
        finally:
            good.stop()
            bad.stop()
        out = tuieval(self.ws, "verdict").stdout
        summary, out = out.split("Details", 1)
        self.assertIn("good-mock: ready for", summary)
        self.assertIn("bad-mock: not ready for", summary)
        good_part, bad_part = out.split("bad-mock")[0], out.split("bad-mock")[1]
        self.assertGreaterEqual(good_part.count("PASS"), len(GRADERS), out)
        self.assertNotIn("FAIL", good_part, out)
        self.assertNotIn("PASS ", bad_part, out)
        res = json.loads(read(os.path.join(self.ws, "results", "good-mock", "demo-answer.json")))
        self.assertEqual(len(res["results"]), 18)
        self.assertTrue(all(r["sent"] in ("system+user", "user") for r in res["results"]))
        tuieval(self.ws, "report", "-o", os.path.join(self.tmp.name, "report.md"))
        self.assertIn("good-mock", read(os.path.join(self.tmp.name, "report.md")))
        self.assertIn("separate the models", tuieval(self.ws, "compare", "--speed").stdout)


class EarlyStop(unittest.TestCase):
    """--stop-early ends a pack once its FAIL is certain, and asks what models fail most first."""

    def test_wrong_model_stops_and_good_model_finishes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            tuieval(ws, "new-pack", "demo", "--grader", "answer")
            packs = os.path.join(ws, "packs")
            good, bad = Mock(packs, "oracle"), Mock(packs, "wrong")
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.good]\nurl = "http://127.0.0.1:{good.port}"\n'
                            f'\n[servers.bad]\nurl = "http://127.0.0.1:{bad.port}"\n')
                tuieval(ws, "add", "mock", "--server", "good", "--label", "good-mock")
                tuieval(ws, "add", "mock", "--server", "bad", "--label", "bad-mock")
                out = tuieval(ws, "run", "--tier", "certify", "--stop-early").stdout
            finally:
                good.stop()
                bad.stop()
            self.assertIn("bad-mock/demo: done", out)
            self.assertIn("stopped early, FAIL is certain", out)
            bad_res = json.loads(read(os.path.join(ws, "results", "bad-mock", "demo.json")))["results"]
            good_res = json.loads(read(os.path.join(ws, "results", "good-mock", "demo.json")))["results"]
            self.assertEqual(len(good_res), 18)
            self.assertLess(len(bad_res), 18)
            self.assertIn("bad-mock: not ready for", tuieval(ws, "verdict").stdout.split("Details")[0])
            # bad-mock's failures now come first for the next model with an early stop
            code = ("from tuieval import engine; e = engine.Engine(); p = e.packs['demo']; "
                    "first = e.most_failed_first(p); fails = {r['test'] for r in e.records('bad-mock', 'demo') "
                    "if not r['pass']}; print(set(first[:len(fails)]) == fails)")
            self.assertEqual(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                            env=dict(os.environ, TUIEVAL_HOME=ws)).stdout.strip(), "True")

    def test_fail_certain(self):
        from tuieval import verdict
        pack = types.SimpleNamespace(tests=[{"id": str(i)} for i in range(10)], certify_repeat=3,
                                     gate={"min_accuracy": 0.8, "max_truncation": 0.05})
        row = lambda ok, **kw: {"test": "0", "pass": ok, **kw}
        self.assertIsNone(verdict.fail_certain(pack, [row(False)] * 2))           # 28 of 30 could still pass
        self.assertIsNone(verdict.fail_certain(pack, [row(False)] * 9))           # best case 21/30: CI reaches 83%
        self.assertIn("under the 80% bar", verdict.fail_certain(pack, [row(False)] * 12))
        self.assertIn("critical failure", verdict.fail_certain(pack, [row(False, severity="critical")]))
        self.assertIn("cut off", verdict.fail_certain(pack, [row(True, finish="length")] * 2))  # 2 of 30 > 5%


class WorkspaceGraders(unittest.TestCase):
    """A workspace's graders/ and a pack's grader.py are loaded, with their critical flag."""

    def test_custom_grader(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            with open(os.path.join(ws, "graders", "shout.py"), "w") as f:
                f.write(textwrap.dedent('''
                    from tuieval.graders import grader, result

                    @grader("shout", critical=True, template={"expected": "TODO"})
                    def shout(answer, test, meta):
                        ok = answer.strip() == str(test["expected"]).upper()
                        return result(ok, "loud enough" if ok else "too quiet")
                '''))
            pack = os.path.join(ws, "packs", "loud")
            os.makedirs(pack)
            with open(os.path.join(pack, "pack.toml"), "w") as f:
                f.write('label = "Loud"\ngrader = "shout"\n[certify]\nrepeat = 9\n[gate]\nmin_accuracy = 0.5\n')
            with open(os.path.join(pack, "tests.yaml"), "w") as f:
                f.write("- {id: a, input: say hi, expected: hi, reference: HI, wrong: [hi], difficulty: easy}\n"
                        "- {id: b, input: say yo, expected: yo, reference: YO, wrong: [yo], difficulty: easy}\n")
            with open(os.path.join(ws, "graders", "shout.py"), "a") as f:
                f.write(textwrap.dedent('''

                    from tuieval.graders import scorecard_column

                    @scorecard_column("loud answers")
                    def loud(rows):
                        mine = [r for r in rows if r["suite"] == "loud"]
                        return f"{sum(r['ok'] for r in mine)}/{len(mine)}" if mine else None
                '''))
            out = tuieval(ws, "selftest").stdout
            self.assertIn("ok", out)
            code = ("from tuieval import packs, compare; packs.load_packs(); "
                    "rows = [{'model': 'm', 'suite': 'loud', 'test': 'loud: a', 'ok': True, 'score': 1.0, "
                    "'error': False, 'truncated': False, 'output': 'HI'}]; "
                    "h, t = compare.scorecard(rows); print(h[h.index('loud answers')], t[0][h.index('loud answers')])")
            self.assertEqual(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                            env=dict(os.environ, TUIEVAL_HOME=ws)).stdout.strip(), "loud answers 1/1")
            env = dict(os.environ, TUIEVAL_HOME=ws)
            code = ("from tuieval import packs; p = packs.load_packs()['loud']; "
                    "print(all(t['critical_trial'] for t in p.tests))")
            self.assertEqual(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                            env=env).stdout.strip(), "True")


class Units(unittest.TestCase):
    def test_strip_thinking_keeps_answer_before_stray_close_tag(self):
        from tuieval.graders import strip_thinking
        self.assertEqual(strip_thinking("<think>hm</think>\n42"), "42")
        self.assertEqual(strip_thinking("leaked thoughts</think>\n42"), "42")
        self.assertEqual(strip_thinking("```python\nx = 1\n```\n</think>\n"), "```python\nx = 1\n```")
        self.assertEqual(strip_thinking("</think>"), "")
        self.assertEqual(strip_thinking("```python\nx = 1\n```\n</think>\n```"), "```python\nx = 1\n```")

    def test_extract_code_tolerates_doubled_and_stray_fences(self):
        from tuieval.graders.code import _extract_code
        self.assertEqual(_extract_code("```python\n```python\nx = 1\n```\n```"), "x = 1\n")
        self.assertEqual(_extract_code("```py\nold\n```\ntext\n```python\nnew\n```"), "new\n")   # last block wins
        self.assertEqual(_extract_code("```python\nx = 1\n```\n```bash\nrun it\n```"), "x = 1\n")
        self.assertEqual(_extract_code("x = 1"), "x = 1")

    def test_settings_note_names_only_what_differs(self):
        from tuieval import compare
        infos = [{"label": m, "settings": {"temperature": 1.0, **extra}} for m, extra in
                 (("a", {}), ("b", {}), ("c", {"effort": "medium"}), ("d", {"effort": "medium"}),
                  ("e", {"effort": "medium"}), ("f", {"effort": "medium"}), ("g", {}), ("h", {}), ("i", {}),
                  ("j", {"penalty": 1.5}))]
        self.assertEqual(compare.settings_notes(infos),
                         ["Settings differ: effort medium on 4 models; penalty 1.5 on j."])

    def test_vs_reference_pairs_on_shared_questions(self):
        from tuieval import compare
        row = lambda m, pack, t, ok, tokens=100, sev=None, rep=0: {
            "model": m, "suite": pack, "test": f"{pack}: {t}", "ok": ok, "tokens": tokens, "severity": sev, "repeat": rep}
        rows = [row("ref", "a", f"q{i}", i < 10) for i in range(20)]                       # ref: 10/20 on a
        rows += [row("good", "a", f"q{i}", True, tokens=50) for i in range(20)]            # good: 20/20, half the tokens
        rows += [row("same", "a", f"q{i}", i < 10) for i in range(20)]
        rows += [row("bad", "a", f"q{i}", False, sev="critical" if i == 0 else None) for i in range(20)]
        rows += [row("ref", "b", "x", True), row("good", "b", "x", False), row("good", "b", "x", True, rep=1)]
        rows += [row("good", "b", "only-good", True)]                                      # not shared: ignored
        res = {(x["model"], x["pack"]): x for x in compare.vs_reference(rows, "ref")}
        self.assertEqual(res["good", "a"]["verdict"], "better")
        self.assertAlmostEqual(res["good", "a"]["diff"], 0.5)
        self.assertEqual(res["good", "a"]["tokens"], 0.5)
        self.assertEqual(res["same", "a"]["verdict"], "tie")
        self.assertEqual((res["bad", "a"]["verdict"], res["bad", "a"]["crit"], res["bad", "a"]["ref_crit"]), ("worse", 1, 0))
        self.assertEqual(res["good", "b"]["n"], 1)
        self.assertAlmostEqual(res["good", "b"]["diff"], -0.5)                             # repeats averaged
        self.assertEqual(res["good", "all"]["n"], 21)
        self.assertEqual(compare.vs_reference(rows, "nobody"), [])
        header, table = compare.vs_reference_table([res["good", "all"]], "ref")
        self.assertEqual(table[0][5], "BETTER")

    def test_eta_goes_pack_by_pack(self):
        from tuieval.tui import RunScreen
        job = lambda key, label, total, done=0, status="waiting": types.SimpleNamespace(
            key=key, label=label, total=total, done=done, status=status)
        run = RunScreen.__new__(RunScreen)
        eng = types.SimpleNamespace(models_at_once=lambda labels, parallel: min(parallel, len(labels)))
        patch = unittest.mock.patch.object(RunScreen, "app", new_callable=unittest.mock.PropertyMock,
                                           return_value=types.SimpleNamespace(engine=eng))
        patch.start()
        self.addCleanup(patch.stop)
        run.parallel, run.rough = 1, {"local/new"}
        run.jobs = [job("hosted/a", "hosted", 100, 100, "done"), job("local/a", "local", 200, 4, "running"),
                    job("local/new", "local", 50)]
        run.spr = {"local/a": 60.0, "local/new": 30.0}            # from history
        run.live = {"local/a": [900.0, 800.0, 700.0, 1000.0]}       # its first answers are the slow ones
        left, rough = run.eta_seconds()
        self.assertEqual((left, rough), (196 * 60 + 50 * 30, True))  # history, not 4 slow answers: ~3.7h, not ~47h
        run.live["local/a"].append(600.0)                            # 5 answers: its own average takes over
        run.jobs[1].done = 5
        self.assertEqual(run.eta_seconds()[0], 195 * 800 + 50 * 30)
        run.parallel = 2
        run.jobs.append(job("other/a", "other", 10))
        run.spr["other/a"] = 10.0
        self.assertEqual(run.eta_seconds()[0], (195 * 800 + 50 * 30 + 100) / 2)   # two models at a time

    def test_server_errors_never_judge_the_model(self):
        from tuieval import client
        no_endpoints = 'server returned HTTP 404: {"error":{"message":"No endpoints found for some/model."}}'
        for reason, retry, unavailable in ((no_endpoints, False, True), ("server returned HTTP 402: no credits", False, True),
                                           ("server returned HTTP 503: busy", True, False),
                                           ("server returned HTTP 400: bad request", False, False),
                                           ("connection error: timed out", False, False)):   # the model too slow
            self.assertEqual((client.is_server_error(reason), client.is_unavailable(reason)), (retry, unavailable), reason)
            self.assertEqual(client.server_error_row({"pass": False, "reason": reason}), retry or unavailable, reason)

    def test_tune_workload_needs_no_packs(self):
        from tuieval import tune
        work = tune.workload(None, 65536)
        self.assertEqual([n for n, _ in work][-1], "long")
        self.assertGreater(len(work[-1][1][0]["content"]), 30000)
        self.assertEqual(len(tune.decode_workload(None)), 3)

    def test_server_error_prefers_the_specific_line(self):
        from tuieval import engine
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "server.log")
            write(log, "loading\nerror: this GGUF stores tensors it cannot load; choose another variant\n"
                       "error: model failed to load\n")
            self.assertEqual(engine.server_error(log, 0), "this GGUF stores tensors it cannot load; choose another variant")
            write(log, "ok\nerror: runtime bootstrap failed [x]: context does not fit\n")
            self.assertEqual(engine.server_error(log, 0), "context does not fit")

    def test_test_note_skips_what_the_id_says(self):
        from tuieval.tui import test_note
        self.assertEqual(test_note({"id": "normal-entry-1-v2", "category": "normal entry",
                                    "description": "normal entry #1, compact JSON, shuffled keys"}), "compact JSON, shuffled keys")
        self.assertEqual(test_note({"id": "stale-quote", "description": "stale quote", "category": "data"}), "data")
        self.assertEqual(test_note({"id": "todo", "description": "To-do list app", "category": ""}), "To-do list app")

    def test_help_text_renders(self):
        from rich.text import Text
        from tuieval.tui import GLOSSARY, HELP
        for name, text in {**HELP, "glossary": GLOSSARY}.items():
            plain = Text.from_markup(text).plain    # raises on broken markup
            self.assertNotIn("()", plain, name)     # e.g. a [gate] swallowed as a style tag
        self.assertIn("[gate]", Text.from_markup(GLOSSARY).plain)

    def test_plain_summary(self):
        from tuieval.verdict import Verdict, plain_summary
        ok = Verdict("PASS", ["fine"], {"certified": True})
        crit = Verdict("FAIL", ["2 critical failures (e.g. x: y)"], {"critical_failures": 2})
        screened = Verdict("INCONCLUSIVE", ["screened only (3/10 tests); promising, run Certify to decide"],
                           {"certified": False, "tests_run": 3, "tests_total": 10, "repeats": 1, "want_repeat": 3})
        table = {"m": {"Support": (ok, {"support": ok}), "Trading": (crit, {"trading": crit}),
                       "Coding": (screened, {"coding": screened})}}
        (label, sentence, todo), = plain_summary(table)
        self.assertEqual(sentence, "ready for Support; not ready for Trading (2 critical failures); "
                                   "not decided yet for Coding")
        self.assertEqual(todo, [("Coding", "run Certify (the sample screened so far looks promising)", ["coding"])])

    def test_code_checks_cannot_rebind_candidate_names(self):
        from tuieval.graders.code import grade_code
        answer = "```python\nfrom datetime import datetime\ndef f(s):\n    return datetime.fromisoformat(s)\n```"
        tests = ("# SETUP\nimport datetime\n# CHECK: parse\n"
                 "assert f('2026-01-02') == datetime.datetime(2026, 1, 2)\n")
        out = grade_code(answer, {"hidden_tests": tests}, {})
        self.assertTrue(out["pass"], out)

    def test_short_note(self):
        from tuieval import tui
        self.assertEqual(tui.short_note("server exited with code 1 while loading: bad file"), "didn't start: bad file")
        self.assertTrue(tui.short_note("word " * 30).endswith("…"))

    def test_module_needs(self):
        from tuieval import packs
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "p")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'needs = ["vision", "some_missing_module"]\n')
            write(os.path.join(d, "tests.yaml"), "- {input: hi, expected: 1}\n")
            p = packs.load_pack(d)
            self.assertEqual(p.modules, ["some_missing_module"])


class PickTests(unittest.TestCase):
    """Running only some tests of a pack: partial runs add up, --force redoes just the picked ones."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        for name in ("apps", "other"):
            d = os.path.join(self.ws, "packs", name)
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), f'label = "{name}"\nscreen = 1\n[certify]\nrepeat = 1\n'
                                                '[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: {name} question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
                "difficulty: easy}\n" for t in ("a", "b", "c", "d")))
        self.mock, self.port = None, free_port()
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{self.port}"\n')

    def tearDown(self):
        if self.mock:
            self.mock.stop()
        self.tmp.cleanup()

    def server(self, mode, *flags):
        """(Re)start the mock on the same port: oracle answers right, wrong answers wrong."""
        first = self.mock is None
        if self.mock:
            self.mock.stop()
        self.mock = Mock(os.path.join(self.ws, "packs"), mode, self.port, 0.0, *flags)
        if first:
            tuieval(self.ws, "add", "mock", "--server", "m", "--label", "m")

    def rows(self, pack="apps"):
        path = os.path.join(self.ws, "results", "m", f"{pack}.json")
        if not os.path.isfile(path):
            return {}
        return {r["test"]: r["pass"] for r in json.loads(read(path))["results"]}

    def status(self, pack="apps"):
        code = f"from tuieval import engine; print(engine.Engine().result_status('m', '{pack}'))"
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              env=dict(os.environ, TUIEVAL_HOME=self.ws)).stdout.strip()

    def test_a_looping_answer_is_stopped_and_failed(self):
        self.server("oracle", "--loop", "</think>\n")   # the right answer, then stuck
        tuieval(self.ws, "run", "--tests", "apps:a")
        rec = json.loads(read(os.path.join(self.ws, "results", "m", "apps.json")))["results"][0]
        self.assertEqual((rec["finish"], rec["pass"], rec["loop"]["stream"]), ("loop", False, "answer"))
        self.assertTrue(rec["reason"].startswith("LOOP:"), rec["reason"])
        self.assertLess(len(rec["answer"]), 3000)
        path = os.path.join(self.ws, "models.toml")                      # off: it runs to the end, as before
        write(path, read(path).replace("[defaults]\n", "[defaults]\nloop_stop_chars = 0\n", 1))
        tuieval(self.ws, "run", "--tests", "apps:a", "--force")
        rec = json.loads(read(os.path.join(self.ws, "results", "m", "apps.json")))["results"][0]
        self.assertEqual(rec["finish"], "stop")
        self.assertNotIn("loop", rec)

    def test_pick(self):
        from tuieval import packs
        p = packs.load_pack(os.path.join(self.ws, "packs", "apps"))
        self.assertEqual([t["id"] for t in p.pick(["c", "a"])], ["a", "c"])   # the pack's order
        with self.assertRaises(packs.PackError) as cm:
            p.pick(["a", "zz"])
        self.assertIn("'zz'", str(cm.exception))
        self.assertIn("a, b, c, d", str(cm.exception))

    def test_answers_and_tests_are_dated(self):
        from tuieval import dates, engine, packs
        before = packs.load_pack(os.path.join(self.ws, "packs", "apps")).fingerprint
        tests = os.path.join(self.ws, "packs", "apps", "tests.yaml")
        write(tests, read(tests).replace("{id: a,", "{id: a, added: 2025-03-04,"))
        self.assertEqual(packs.load_pack(os.path.join(self.ws, "packs", "apps")).fingerprint, before)  # not outdated
        self.server("oracle")
        tuieval(self.ws, "run", "--packs", "apps", "--tests", "b")
        rec = json.loads(read(os.path.join(self.ws, "results", "m", "apps.json")))["results"][0]
        answered = dates.answered_at(rec)
        self.assertLess(abs(time.time() - answered.timestamp()), 300)
        self.assertEqual(rec["answered_at"][:10], time.strftime("%Y-%m-%d"))
        old = {k: v for k, v in rec.items() if k != "answered_at"}               # older results: from the log name
        self.assertEqual(dates.answered_at(old).replace(microsecond=0), answered.replace(microsecond=0))
        self.assertIsNone(dates.answered_at({"log": "unnamed.txt"}))

        def fake_answer(test, day):   # an answer from before the dates file existed
            write(os.path.join(self.ws, "results", "m", "other.json.partial.jsonl"), json.dumps(
                {"pack_fingerprint": "x"}) + "\n" + json.dumps({"test": test, "log": f"{day}_101010_m_other_{test}.txt"}) + "\n")
        fake_answer("c", "20250102")
        os.remove(os.path.join(self.ws, dates.FILE))
        e = engine.Engine(root=self.ws)
        today = time.strftime("%Y-%m-%d")
        self.assertEqual(e.test_dates.get("apps", "a"), ("2025-03-04", True))     # its own `added` wins
        self.assertEqual(e.test_dates.get("other", "c"), ("2025-01-02", False))   # on or before its first answer
        self.assertEqual(e.test_dates.text("apps", "d"), f"≤ {today}")           # already there, never answered
        write(os.path.join(self.ws, "packs", "apps", "tests.yaml"), read(tests) + "- {id: e, input: apps question e, "
              "expected: 1, reference: 'ANSWER: 1', difficulty: easy}\n")
        e.reload()
        self.assertEqual(e.test_dates.get("apps", "e"), (today, True))            # new since: the day it was seen
        self.assertEqual(engine.Engine(root=self.ws).test_dates.get("other", "c"), ("2025-01-02", False))  # kept
        self.assertEqual(dates.span([answered]), answered.strftime("%Y-%m-%d"))
        self.assertEqual(dates.span([dates.answered_at(old), dates.answered_at({"log": "20250102_101010_x"})]),
                         f"2025-01-02 – {answered.strftime('%m-%d')}" if answered.year == 2025 else
                         f"2025-01-02 – {answered.strftime('%Y-%m-%d')}")

    def test_partial_runs_add_up_and_force_redoes_only_the_picked(self):
        self.server("oracle")
        tuieval(self.ws, "run", "--packs", "apps", "--tests", "b")
        self.assertEqual(self.rows(), {"b": True})
        self.assertEqual(self.rows("other"), {})
        tuieval(self.ws, "run", "--tests", "apps:a,apps:c", "--tier", "certify")   # --packs from --tests
        self.assertEqual(self.rows(), {"a": True, "b": True, "c": True})
        self.assertEqual(self.status(), "screened")
        out = tuieval(self.ws, "run", "--tests", "apps:b").stdout
        self.assertIn("done earlier", out)                                       # nothing missing: not re-asked
        tuieval(self.ws, "run", "--tests", "apps:d", "--tier", "certify")
        self.assertEqual(self.status(), "certified")
        code = "from tuieval import engine; print(engine.Engine().result_repeats('m', 'apps'))"
        self.assertEqual(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,   # ✓×1 on Setup
                                        env=dict(os.environ, TUIEVAL_HOME=self.ws)).stdout.strip(), "(1, 1)")

        self.server("wrong")
        tuieval(self.ws, "run", "--tests", "apps:b", "--force")
        self.assertEqual(self.rows(), {"a": True, "b": False, "c": True, "d": True})
        hist = os.listdir(os.path.join(self.ws, "results", "m", "history"))
        self.assertTrue(any(f.startswith("apps-") for f in hist), hist)
        self.assertEqual(self.status(), "certified")
        self.server("oracle")
        tuieval(self.ws, "run", "--tests", "apps:b", "--retest")                  # --retest = --force
        self.assertEqual(self.rows(), {"a": True, "b": True, "c": True, "d": True})

    def test_cli_errors(self):
        self.server("oracle")
        for args, msg in ((["--tests", "a"], "say which pack"),
                          (["--packs", "apps,other", "--tests", "a"], "say which pack"),
                          (["--tests", "nope:a"], "unknown pack 'nope'"),
                          (["--packs", "apps", "--tests", "zz"], "has no test 'zz'"),
                          (["--packs", "other", "--tests", "apps:a"], "aren't in --packs")):
            p = tuieval(self.ws, "run", *args, check=False)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn(msg, p.stderr, args)
        self.assertEqual(self.rows(), {})

    def test_presets_keep_picked_tests(self):
        from tuieval import engine
        path = os.path.join(self.ws, "presets.toml")
        engine.save_preset(path, "quick", ["m"], ["apps", "other"], None, {"apps": ["b", "d"], "gone": ["x"]})
        presets = engine.load_presets(path)
        self.assertEqual(presets["quick"]["tests"], {"apps": ["b", "d"]})
        cfg = {"models": [{"label": "m", "tags": []}]}
        self.assertEqual(engine.resolve_preset(cfg, presets["quick"], ["apps", "other"]),
                         (["m"], ["apps", "other"], None, {"apps": ["b", "d"]}))
        self.server("oracle")
        tuieval(self.ws, "run", "--preset", "quick")
        self.assertEqual(self.rows(), {"b": True, "d": True})
        self.assertEqual(len(self.rows("other")), 1)     # no pick: the Screen sample (screen = 1)


class Retest(unittest.TestCase):
    """Retest starts from zero (an unfinished run's answers too), keeps every replaced answer in
    history/ (smoke too), and the TUI asks per pack before anything moves."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        for name in ("apps", "other"):
            d = os.path.join(self.ws, "packs", name)
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), f'label = "{name}"\nscreen = 4\n[certify]\nrepeat = 1\n'
                                                '[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: {name} question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
                "difficulty: easy}\n" for t in "abcd"))
        self.port = free_port()
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{self.port}"\n')
        self.mock = Mock(os.path.join(self.ws, "packs"), "oracle", port=self.port)
        tuieval(self.ws, "add", "mock", "--server", "m", "--label", "m")
        tuieval(self.ws, "run", "--tier", "certify")
        self.mock.stop()
        self.mock = Mock(os.path.join(self.ws, "packs"), "wrong", port=self.port)   # retested answers fail

    def tearDown(self):
        self.mock.stop()
        self.tmp.cleanup()

    def path(self, pack, smoke=False):
        return os.path.join(self.ws, "results", *(["smoke"] if smoke else []), "m", f"{pack}.json")

    def passes(self, pack):
        return {r["test"]: r["pass"] for r in json.loads(read(self.path(pack)))["results"]}

    def unfinished(self, pack, tests):
        """Turn a pack's finished answers for these tests into an unfinished run of the same settings."""
        from tuieval import engine
        e = engine.Engine(root=self.ws)
        j = e.plan(["m"], [pack], None, "certify", False, {})[0]
        rows = [r for r in json.loads(read(j.out_path))["results"] if r["test"] in tests]
        write(j.out_path + ".partial.jsonl", "".join(json.dumps(l) + "\n" for l in [e._partial_header(j)] + rows))
        os.remove(j.out_path)

    def history(self, smoke=False):
        d = os.path.join(self.ws, "results", *(["smoke"] if smoke else []), "m", "history")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def test_cli_retest_starts_from_zero(self):
        self.unfinished("apps", "ab")
        out = tuieval(self.ws, "run", "--tier", "certify", "--packs", "apps", "--retest").stdout
        self.assertIn("m/apps: retest from zero; its 2 unfinished answers move to history/", out)
        self.assertNotIn("resuming", out)
        self.assertEqual(self.passes("apps"), dict.fromkeys("abcd", False))        # all asked again
        self.assertTrue(any(f.endswith(".partial.jsonl") for f in self.history()))

    def test_picked_retest_keeps_the_rest_of_an_unfinished_run(self):
        self.unfinished("apps", "abc")
        tuieval(self.ws, "run", "--tier", "certify", "--tests", "apps:b", "--retest")
        partial = self.path("apps") + ".partial.jsonl"
        self.assertFalse(os.path.exists(partial))
        self.assertEqual(self.passes("apps"), {"a": True, "b": False, "c": True})   # only b asked again
        self.assertTrue(any(f.endswith(".partial.jsonl") for f in self.history()))   # a copy, b included

    def test_smoke_retest_keeps_history(self):
        tuieval(self.ws, "run", "--tier", "smoke", "--packs", "apps")
        tuieval(self.ws, "run", "--tier", "smoke", "--packs", "apps", "--retest")
        self.assertEqual(len(self.history(smoke=True)), 1)
        self.assertEqual(tuieval(self.ws, "list").returncode, 0)

    def tui(self, steps):
        """Drive Setup with apps and other ticked for model m (Certify); steps runs against the screen."""
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, RetestScreen, RunScreen
            from textual.widgets import SelectionList, Checkbox
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    for p in ("apps", "other"):
                        s.query_one("#suites", SelectionList).select(p)
                    s.selected_models = {"m"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    out = {}
            %s
                    deadline = time.time() + 120
                    while time.time() < deadline and (app.queue or (isinstance(app.active_session, RunScreen)
                                                                    and app.active_session.running)):
                        await pilot.pause(0.2)
                    out["sessions"] = len(app.sessions)
                    print(json.dumps(out))
            asyncio.run(go())
        """) % textwrap.indent(textwrap.dedent(steps), " " * 8)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        return out

    def test_tui_asks_per_pack(self):
        self.unfinished("other", "ab")
        out = self.tui("""
            s.query_one("#force", Checkbox).value = True
            await pilot.pause()
            s.action_start()
            await pilot.pause()
            d = app.screen
            out["asked"] = isinstance(d, RetestScreen)
            out["rows"] = [(r.key, r.choice, r.finished, r.unfinished) for r in d.rows]
            await pilot.press("down", "space")           # other: Continue
            out["button"] = str(d.query_one("#start").label)
            await pilot.press("escape")                  # cancel: nothing runs
            await pilot.pause()
            out["after_cancel"] = len(app.sessions)
            s.action_start()
            await pilot.pause()
            await pilot.press("down", "space")
            await pilot.pause()
            app.screen.query_one("#start").press()
            await pilot.pause()
        """)
        self.assertTrue(out["asked"])
        self.assertEqual(out["rows"], [["m/apps", "zero", 4, 0], ["m/other", "zero", 0, 2]])
        self.assertEqual(out["button"], "Start (1 from zero, 1 continue)")
        self.assertEqual(out["after_cancel"], 0)
        self.assertEqual(out["sessions"], 1)
        self.assertEqual(self.passes("apps"), dict.fromkeys("abcd", False))                  # from zero
        self.assertEqual(self.passes("other"), {"a": True, "b": True, "c": False, "d": False})   # continued

    def test_tui_everything_done_or_settings_changed(self):
        models = os.path.join(self.ws, "models.toml")
        write(models, read(models).replace("temperature = 0.7", "temperature = 0.6"))
        out = self.tui("""
            s.query_one("#suites", SelectionList).deselect("other")
            await pilot.pause()
            s.action_start()
            await pilot.pause()
            d = app.screen
            out["rows"] = [(r.key, r.choices, r.choice) for r in d.rows]
            await pilot.press("space")                   # Leave out
            await pilot.pause()
            out["happens"] = d.rows[0].happens()
            d.query_one("#start").press()
            await pilot.pause()
        """)
        self.assertEqual(out["rows"], [["m/apps", ["zero", "leave"], "zero"]])
        self.assertEqual(out["happens"], "not run now")
        self.assertEqual(out["sessions"], 0)                       # nothing ran
        self.assertEqual(self.passes("apps"), dict.fromkeys("abcd", True))


class AddRepeats(unittest.TestCase):
    """A chosen repeat count adds rounds to the saved answers (×1 + 2 = ×3); a retest, blank and a
    resumed run don't add more."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        d = os.path.join(self.ws, "packs", "apps")
        os.makedirs(d)
        write(os.path.join(d, "pack.toml"), 'label = "apps"\nscreen = 4\n[certify]\nrepeat = 1\n'
                                            '[gate]\nmin_accuracy = 0.1\n')
        write(os.path.join(d, "tests.yaml"), "".join(
            f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
            "difficulty: easy}\n" for t in "abcd"))
        port = free_port()
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{port}"\n')
        self.mock = Mock(os.path.join(self.ws, "packs"), "oracle", port=port)
        tuieval(self.ws, "add", "mock", "--server", "m", "--label", "m")
        tuieval(self.ws, "run", "--tier", "certify")
        self.path = os.path.join(self.ws, "results", "m", "apps.json")

    def tearDown(self):
        self.mock.stop()
        self.tmp.cleanup()

    def rounds(self):
        out = {}
        for r in json.loads(read(self.path))["results"]:
            out.setdefault(r["test"], set()).add(r["repeat"])
        return {t: sorted(v) for t, v in out.items()}

    def test_cli_adds_rounds(self):
        out = tuieval(self.ws, "run", "--tier", "certify", "--repeat", "2").stdout
        self.assertIn("×1 → ×3", out)
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1, 2]))
        tuieval(self.ws, "run", "--tier", "certify")                      # blank: the pack's 1, done
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1, 2]))

    def test_retest_counts_from_none(self):
        tuieval(self.ws, "run", "--tier", "certify", "--repeat", "2", "--retest")
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1]))

    def test_picked_tests_then_top_up(self):
        tuieval(self.ws, "run", "--tier", "certify", "--tests", "apps:a", "--repeat", "1")
        self.assertEqual(self.rounds(), {"a": [0, 1], "b": [0], "c": [0], "d": [0]})
        tuieval(self.ws, "run", "--tier", "certify", "--repeat", "1")    # the most rounds (2) + 1, for all
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1, 2]))

    def test_resumed_run_adds_no_more(self):
        from tuieval import engine
        e = engine.Engine(root=self.ws)
        j = e.plan(["m"], ["apps"], 2, "certify", False, {})[0]
        self.assertEqual((j.base, j.repeat, j.done), (1, 3, 4))
        rows = [dict(r, repeat=1) for r in json.loads(read(self.path))["results"] if r["test"] in "ab"]
        write(self.path + ".partial.jsonl", "".join(json.dumps(l) + "\n" for l in [e._partial_header(j)] + rows))
        out = tuieval(self.ws, "run", "--tier", "certify", "--repeat", "2").stdout   # the same +2, resumed
        self.assertIn("resuming after 6", out)
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1, 2]))

    def test_preset_repeat_is_a_total(self):
        from tuieval import engine
        engine.save_preset(os.path.join(self.ws, "presets.toml"), "two", ["m"], ["apps"], 2)
        tuieval(self.ws, "run", "--tier", "certify", "--preset", "two")
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1]))        # ×1 topped up to 2
        tuieval(self.ws, "run", "--tier", "certify", "--preset", "two")       # already 2: nothing new
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1]))
        tuieval(self.ws, "run", "--tier", "certify", "--preset", "two", "--repeat", "1")   # typed: adds
        self.assertEqual(self.rounds(), dict.fromkeys("abcd", [0, 1, 2]))

    def estimate(self, steps):
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp
            from textual.widgets import SelectionList, Input
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.selected_models = {"m"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
            %s
                    await pilot.pause()
                    print(str(s.query_one("#estimate").render()))
            asyncio.run(go())
        """) % textwrap.indent(textwrap.dedent(steps), " " * 8)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        return p.stdout + p.stderr

    def test_tui_estimate_says_more(self):
        self.assertIn("2 more (×1 → ×3) repeat(s) = 8 answers", self.estimate("""
            s.query_one("#repeat", Input).value = "2"
        """))

    def test_tui_preset_repeat_is_a_total(self):
        out = self.estimate("""
            s.apply_selection({"models": ["m"], "packs": ["apps"], "repeat": 2, "repeat_total": True}, quiet=True)
            s.query_one("#tier-certify").value = True
            await pilot.pause()
            print(str(s.query_one("#estimate").render()))
            s.query_one("#repeat", Input).value = "3"     # typed over: adds again
        """)
        self.assertIn("2 in all (preset) repeat(s) = 4 answers", out)
        self.assertIn("3 more (×1 → ×4) repeat(s) = 12 answers", out)


class Parallel(unittest.TestCase):
    """Several models at a time (parallel_models / --parallel): each runs in its own lane on its own
    port, answers note the models they ran alongside, and the scheduler keeps the memory and
    before_start rules."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        d = os.path.join(self.ws, "packs", "apps")
        os.makedirs(d)
        write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
        write(os.path.join(d, "tests.yaml"), "".join(
            f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n"
            for t in "abcdef"))
        mock = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                os.path.join(self.ws, "packs"), "--model", "{served_name}", "--delay", "0.15"]
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f"\n[servers.mk]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n"
                    f"\n[servers.solo]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n"
                    f'before_start = ["{sys.executable}", "-c", "pass"]\n')
            for label, server in (("a", "mk"), ("b", "mk"), ("s", "solo")):
                f.write(f'\n[[models]]\nlabel = "{label}"\nserver = "{server}"\nmodel = "{label}"\n')

    def tearDown(self):
        self.tmp.cleanup()

    def results(self, label):
        return json.loads(read(os.path.join(self.ws, "results", label, "apps.json")))

    def engine(self):
        from tuieval import engine
        events = []
        e = engine.Engine(lambda kind, **d: events.append((kind, d)), root=self.ws)
        return e, events

    def test_default_is_one_at_a_time(self):
        out = tuieval(self.ws, "run", "--only", "a,b", "--tier", "certify").stdout
        self.assertNotIn("at a time", out)
        for label in "ab":
            data = self.results(label)
            self.assertEqual(sum(r["pass"] for r in data["results"]), 6)
            self.assertFalse(any("ran_alongside" in r for r in data["results"]))
            self.assertNotIn("loaded_alongside", data["run"])

    def test_regrade_one_model(self):
        tuieval(self.ws, "run", "--only", "a,b", "--tier", "certify")
        tests = os.path.join(self.ws, "packs", "apps", "tests.yaml")
        write(tests, read(tests).replace("expected: 1", "expected: 2"))   # a grader change: every answer now wrong
        out = tuieval(self.ws, "regrade", "--only", "a", "--packs", "apps").stdout
        self.assertIn("6 -> 0 passed", out)
        self.assertNotIn(os.path.join("b", "apps.json"), out)
        self.assertEqual(sum(r["pass"] for r in self.results("a")["results"]), 0)
        self.assertEqual(sum(r["pass"] for r in self.results("b")["results"]), 6)   # left as it was
        for args, name in ((["--only", "a,nope"], "nope"), (["--packs", "nope"], "nope")):
            p = tuieval(self.ws, "regrade", *args, check=False)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(f"no results for {name}", p.stderr)
        self.assertEqual(sum(r["pass"] for r in self.results("b")["results"]), 6)   # a typo regrades nothing

    def test_side_by_side_on_their_own_ports(self):
        out = tuieval(self.ws, "run", "--only", "a,b", "--tier", "certify", "--parallel", "2").stdout
        self.assertIn("up to 2 models at a time", out)
        self.assertIn("apps [", out)                    # one line per answer, with the model and pack
        for label, other in (("a", "b"), ("b", "a")):
            data = self.results(label)
            self.assertEqual(sum(r["pass"] for r in data["results"]), 6)
            self.assertTrue(any(r.get("ran_alongside") == [other] for r in data["results"]), data["results"])
        logs = read(os.path.join(self.ws, "logs", "server", "a.log")) + read(os.path.join(self.ws, "logs", "server", "b.log"))
        ports = set(re.findall(r"mock server on 127.0.0.1:(\d+)", logs))
        self.assertEqual(len(ports), 2, logs)          # the second model got a free port

    def test_machine_setting_and_cli_override(self):
        e, _ = self.engine()
        self.assertEqual(e.parallel_models(), 1)
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f"\n[machines.{e.machine().id}]\nparallel_models = 2\n")
        out = tuieval(self.ws, "run", "--only", "a,b", "--tier", "certify").stdout
        self.assertIn("up to 2 models at a time", out)
        out = tuieval(self.ws, "run", "--only", "a,b", "--tier", "certify", "--force", "--parallel", "1").stdout
        self.assertNotIn("at a time", out)
        self.assertFalse(any("ran_alongside" in r for r in self.results("a")["results"]))

    def test_before_start_runs_alone(self):
        e, events = self.engine()
        jobs = e.plan(["a", "s"], ["apps"], None, "certify", False, {})
        e.run(jobs, parallel=2)
        self.assertTrue(all(j.status == "done" for j in jobs), [(j.key, j.status, j.note) for j in jobs])
        waits = [d["message"] for k, d in events if k == "model_waiting"]
        self.assertTrue(waits and "runs on its own" in waits[0], waits)
        for label in "as":
            self.assertFalse(any("ran_alongside" in r for r in self.results(label)["results"]))

    def test_waits_for_memory(self):
        e, events = self.engine()
        e.memory_need_gb = lambda m: 0.6 * e.memory_available_gb()   # two don't fit together
        jobs = e.plan(["a", "b"], ["apps"], None, "certify", False, {})
        e.run(jobs, parallel=2)
        self.assertTrue(all(j.status == "done" for j in jobs))
        waits = [d["message"] for k, d in events if k == "model_waiting"]
        self.assertTrue(waits and "starts when there's room" in waits[0], waits)
        self.assertFalse(any("ran_alongside" in r for r in self.results("b")["results"]))

    def test_tui_runs_side_by_side(self):
        # slower answers, so the two models surely overlap on a slow CI machine
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace('"--delay", "0.15"', '"--delay", "1.0"'))
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, RunScreen
            from textual.widgets import Input, SelectionList
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.selected_models = {"a", "b"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    s.query_one("#parallel", Input).value = "2"
                    await pilot.pause()
                    est = str(s.query_one("#estimate").render())
                    s.action_start()
                    deadline = time.time() + 180     # CI machines can take long to start servers
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and len(app.screen.active()) == 2 \\
                                and all(j.status == "running" for j in app.screen.jobs):
                            break
                    run = app.screen
                    first = run.watch
                    await pilot.press("v")
                    switched = run.watch
                    deadline = time.time() + 240
                    while run.running and time.time() < deadline:
                        await pilot.pause(0.2)
                    print(json.dumps({"est": est, "first": first, "switched": switched,
                                      "notes": [(j.key, j.status, j.note) for j in run.jobs],
                                      "status": sorted({j.status for j in run.jobs}),
                                      "parallel": app.load_state().get("parallel")}))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertIn("Up to 2 models at a time", out["est"])
        self.assertEqual(out["status"], ["done"], out["notes"])
        self.assertEqual(out["parallel"], 2)
        self.assertIn(out["first"], ("a", "b"))
        self.assertEqual({out["first"], out["switched"]}, {"a", "b"})   # v streams the other model
        self.assertTrue(any(r.get("ran_alongside") for r in self.results("a")["results"]))

    def test_watch_next_moves_to_the_last_model_running(self):
        from tuieval.tui import RunScreen
        run = unittest.mock.MagicMock(watch="a", buf={"reasoning": [], "answer": []}, buf_lock=threading.Lock())
        run.active.return_value = ["b"]          # a finished; only b is still running
        RunScreen.action_watch_next(run)
        self.assertEqual(run.watch, "b")
        run.active.return_value = ["b"]
        RunScreen.action_watch_next(run)          # already watching the only one
        self.assertEqual(run.watch, "b")
        run.notify.assert_called_with("Only one model is running right now.")

    def test_skip_one_model_keeps_the_other(self):
        e, events = self.engine()
        jobs = e.plan(["a", "b"], ["apps"], None, "certify", False, {})
        orig = e.on_event

        def on_event(kind, **d):
            orig(kind, **d)
            if kind == "request_done" and d["job"].label == "a" and d["job"].done == 1:
                threading.Thread(target=e.skip_model, args=("a",)).start()
        e.on_event = on_event
        e.run(jobs, parallel=2)
        status = {j.label: j.status for j in jobs}
        self.assertEqual(status, {"a": "skipped", "b": "done"}, [(j.key, j.status, j.note) for j in jobs])
        self.assertEqual(sum(r["pass"] for r in self.results("b")["results"]), 6)


class MarkupInText(unittest.TestCase):
    """Brackets in a description or a grader's reason are shown as text: an unmatched
    "[" once crashed the run screen (it swallowed the "[dim]" of the line after it)."""

    def test_run_screen_shows_brackets(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "br")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "Brackets"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"),
                  "- {id: a, description: 'notional in [t - 10 s, t), excluding ties', input: q a, expected: 1, "
                  "reference: 'ANSWER: 1', wrong: ['ANSWER: [2'], difficulty: hard}\n"
                  "- {id: b, description: 'window [a, b) then [/dim] text', input: q b, expected: 1, "
                  "reference: 'ANSWER: 1', wrong: ['ANSWER: [2'], difficulty: hard}\n")
            mock = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                    os.path.join(ws, "packs"), "--model", "{served_name}", "--mode", "wrong", "--delay", "0.2"]
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.mk]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n'
                        '\n[[models]]\nlabel = "m"\nserver = "mk"\nmodel = "m"\n')
            code = textwrap.dedent("""
                import asyncio, json, time
                from tuieval.tui import EvalsApp, RunScreen
                from textual.widgets import SelectionList
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(160, 50)) as pilot:
                        await pilot.pause()
                        s = app.screen
                        s.query_one("#suites", SelectionList).select("br")
                        s.selected_models = {"m"}
                        s.refresh_models()
                        s.query_one("#tier-certify").value = True
                        await pilot.pause()
                        s.action_start()
                        deadline = time.time() + 240
                        while time.time() < deadline:
                            await pilot.pause(0.2)
                            if isinstance(app.screen, RunScreen) and not app.screen.running:
                                break
                        print(json.dumps([(j.key, j.status, j.done) for j in app.screen.jobs]))
                asyncio.run(go())
            """)
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480,
                               env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""))
            self.assertNotIn("MarkupError", p.stderr + p.stdout)
            self.assertEqual(json.loads(p.stdout.strip().splitlines()[-1]), [["m/br", "done", 2]], p.stderr[-2000:])


class HostedBeside(unittest.TestCase):
    """Hosted models (APIs) don't use this machine: they run beside local ones whatever parallel_models
    says, and local models can join a hosted-only run."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        d = os.path.join(self.ws, "packs", "apps")
        os.makedirs(d)
        write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
        write(os.path.join(d, "tests.yaml"), "".join(
            f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n" for t in "abcd"))
        local = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                 os.path.join(self.ws, "packs"), "--model", "{served_name}", "--delay", "0.5"]
        self.api = Mock(os.path.join(self.ws, "packs"), "oracle", delay=0.5)
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.mk]\ncmd = {json.dumps(local)}\nport = {free_port()}\n'
                    f'\n[servers.api]\nurl = "http://127.0.0.1:{self.api.port}"\nhosted = true\n'
                    '\n[[models]]\nlabel = "loc"\nserver = "mk"\nmodel = "loc"\n')
            for label in ("h1", "h2"):
                f.write(f'\n[[models]]\nlabel = "{label}"\nserver = "api"\nmodel = "mock"\n')

    def tearDown(self):
        self.api.stop()
        self.tmp.cleanup()

    def results(self, label):
        return json.loads(read(os.path.join(self.ws, "results", label, "apps.json")))["results"]

    def test_removed_model_label(self):
        # a window that still lists a model removed from models.toml must not crash on it
        from tuieval import engine
        e = engine.Engine(root=self.ws)
        self.assertEqual(e.models_at_once({"loc", "h1", "gone"}, 1, 4), 2)
        self.assertFalse(e.has_model("gone"))
        with self.assertRaises(KeyError) as cm:
            e.model("gone")
        self.assertIn("gone", str(cm.exception))

    def test_hosted_run_beside_local_with_one_slot(self):
        from tuieval import engine
        together = set()

        def on_event(kind, **d):
            if kind == "request_started":
                together.add(frozenset(e._lanes))
        e = engine.Engine(on_event, root=self.ws)
        self.assertEqual([e.hosted(e.model(l)) for l in ("loc", "h1", "h2")], [False, True, True])
        self.assertEqual(e.models_at_once({"loc", "h1", "h2"}, 1, 4), 3)
        jobs = e.plan(["loc", "h1", "h2"], ["apps"], None, "certify", False, {})
        e.run(jobs, parallel=1)
        self.assertEqual([j.status for j in jobs], ["done"] * 3, [(j.key, j.note) for j in jobs])
        self.assertIn(frozenset({"loc", "h1", "h2"}), together)   # neither hosted model waited for the local one
        # hosted models share nothing of this machine: no one notes them alongside, and they note no one
        for label in ("loc", "h1", "h2"):
            self.assertFalse(any("ran_alongside" in r for r in self.results(label)), label)
        data = json.loads(read(os.path.join(self.ws, "results", "h1", "apps.json")))
        self.assertTrue(data["run"]["hosted"])
        self.assertNotIn("loaded_alongside", json.loads(read(os.path.join(self.ws, "results", "loc", "apps.json")))["run"])

    def test_older_results_drop_hosted_models_alongside(self):
        from tuieval import compare
        paths = []
        # h1's results say it's hosted; or-gone (named at run time, results deleted) by its server's prefix
        for label, run, along in (("loc", {}, ["h1", "loc2", "or-gone"]), ("h1", {"endpoint": "x/fp8"}, ["loc"])):
            data = {"format": "evals/1", "model": {"label": label}, "pack": {"name": "p", "fingerprint": "f"},
                    "run": {**run, "loaded_alongside": along}, "settings": {},
                    "results": [{"test": "t", "description": "d", "pass": True, "score": 1.0, "reason": "",
                                 "ran_alongside": along}]}
            path = os.path.join(self.ws, "results", label, "p.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(data, f)
            paths.append(path)
        rows, infos = compare.load(paths)
        self.assertEqual({r["model"]: r["alongside"] for r in rows}, {"loc": ["loc2"], "h1": []})
        self.assertEqual({i["label"]: i["loaded_alongside"] for i in infos}, {"loc": ["loc2"], "h1": []})

    def test_local_model_joins_a_hosted_only_run(self):
        from tuieval import engine
        events = []
        e = engine.Engine(lambda kind, **d: events.append(kind), root=self.ws)
        jobs = e.plan(["h1"], ["apps"], None, "certify", False, {})
        t = threading.Thread(target=e.run, args=(jobs,))
        t.start()
        deadline = time.time() + 120
        while "request_done" not in events and time.time() < deadline:
            time.sleep(0.05)
        added, why = e.add_jobs(e.plan(["loc"], ["apps"], None, "certify", False, {}))
        self.assertEqual(([j.key for j in added], why), (["loc/apps"], None))
        t.join(300)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(self.results("loc")), 4)
        self.assertIsNone(e.machine_holder())                # the lock it took is released again


class AddToRun(unittest.TestCase):
    """More evals while a run is going: added to it (they run after its other jobs) or queued after it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        for name in ("apps", "other"):
            d = os.path.join(self.ws, "packs", name)
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), f'label = "{name}"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: {name} question {t}, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n"
                for t in "abcd"))
        mock = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                os.path.join(self.ws, "packs"), "--model", "{served_name}", "--delay", "0.2"]
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f"\n[servers.mk]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n")
            for label in "ab":
                f.write(f'\n[[models]]\nlabel = "{label}"\nserver = "mk"\nmodel = "{label}"\n')

    def tearDown(self):
        self.tmp.cleanup()

    def finish(self, e, t, limit=480):
        """Wait for a run thread; CI machines can take half a minute per server start. One that's
        still going after `limit` is cancelled, so it can't run into the next test."""
        t.join(limit)
        if t.is_alive():
            e.cancel()
            t.join(120)
            self.fail(f"the run didn't finish in {limit}s")

    def test_engine_adds_jobs_to_the_run_going(self):
        from tuieval import engine
        events = []
        e = engine.Engine(lambda kind, **d: events.append((kind, d)), root=self.ws)
        jobs = e.plan(["a"], ["apps"], None, "certify", False, {})
        self.assertEqual(e.add_jobs(e.plan(["b"], ["apps"], None, "certify", False, {})),
                         ([], "the run is finishing"))                     # no run yet
        t = threading.Thread(target=e.run, args=(jobs,))
        t.start()
        deadline = time.time() + 180   # CI machines can take long to start servers
        while not any(k == "request_done" for k, _ in events) and time.time() < deadline:
            time.sleep(0.05)
        added, why = e.add_jobs(e.plan(["b", "a"], ["apps", "other"], None, "certify", False, {}))
        self.assertIsNone(why)
        self.assertEqual(sorted(j.key for j in added), ["a/other", "b/apps", "b/other"])   # a/apps is running
        self.assertEqual(e.add_jobs(e.plan(["b"], ["apps"], None, "certify", False, {}))[1],
                         "everything picked is already in the run")
        self.finish(e, t)
        self.assertEqual([j.status for j in jobs], ["done"] * 4)
        self.assertEqual(jobs[0].key, "a/apps")
        started = [d["job"].key for k, d in events if k == "job_started"]
        self.assertEqual(started[0], "a/apps")
        self.assertEqual(e.add_jobs(e.plan(["b"], ["apps"], None, "certify", True, {}))[1], "the run is finishing")
        queue_done = [d for k, d in events if k == "queue_done"]
        self.assertEqual(len(queue_done[0]["jobs"]), 4)

    def test_added_models_use_a_free_lane(self):
        from tuieval import engine
        path = os.path.join(self.ws, "models.toml")    # slower answers: a is surely still answering when b is added
        write(path, read(path).replace('"--delay", "0.2"', '"--delay", "1.0"'))
        events = []
        e = engine.Engine(lambda kind, **d: events.append((kind, d)), root=self.ws)
        jobs = e.plan(["a"], ["apps"], None, "certify", False, {})
        t = threading.Thread(target=e.run, args=(jobs, 2))
        t.start()
        deadline = time.time() + 180   # CI machines can take long to start servers
        while not any(k == "request_done" for k, _ in events) and time.time() < deadline:
            time.sleep(0.05)
        added, why = e.add_jobs(e.plan(["a", "b"], ["other", "apps"], None, "certify", False, {}))
        self.assertEqual(sorted(j.key for j in added), ["a/other", "b/apps", "b/other"])
        self.finish(e, t)
        self.assertEqual([j.status for j in jobs], ["done"] * 4)
        order = [(k, d.get("label") or d["job"].key) for k, d in events if k in ("model_loading", "job_done")]
        self.assertLess(order.index(("model_loading", "b")), order.index(("job_done", "a/apps")), order)  # next to a
        a_other = json.loads(read(os.path.join(self.ws, "results", "a", "other.json")))["results"]
        self.assertFalse(any("a" in (r.get("ran_alongside") or []) for r in a_other))
        loads = [d["label"] for k, d in events if k == "model_loading"]
        self.assertEqual(loads.count("a"), 2)                                 # a's new pack: after it ended

    def test_engine_removes_jobs_not_started(self):
        from tuieval import engine
        events = []
        e = engine.Engine(lambda kind, **d: events.append((kind, d)), root=self.ws)
        jobs = e.plan(["a"], ["apps", "other"], None, "certify", False, {})
        t = threading.Thread(target=e.run, args=(jobs, 1))
        t.start()
        deadline = time.time() + 180   # CI machines can take long to start servers
        while not any(k == "request_done" for k, _ in events) and time.time() < deadline:
            time.sleep(0.05)
        added, _ = e.add_jobs(e.plan(["b"], ["apps"], None, "certify", False, {}))
        self.assertEqual([j.key for j in added], ["b/apps"])
        self.assertEqual(e.remove_jobs({"a/apps"}), [])                      # answering: k skips it instead
        # a's next pack (its server is up) and b (never started) both go
        self.assertEqual(sorted(j.key for j in e.remove_jobs({"a/other", "b/apps"})), ["a/other", "b/apps"])
        self.finish(e, t)
        self.assertEqual([(j.key, j.status) for j in jobs], [("a/apps", "done")])
        self.assertNotIn(("model_loading", "b"), [(k, d.get("label")) for k, d in events])
        self.assertFalse(os.path.exists(os.path.join(self.ws, "results", "a", "other.json")))
        self.assertEqual(e.remove_jobs({"a/apps"}), [])                      # the run is over

    def test_tui_removes_a_pack_from_the_run(self):
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace('"--delay", "0.2"', '"--delay", "3"'))   # still running while it's asked
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, RunScreen, ConfirmScreen
            from textual.widgets import SelectionList, DataTable
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.query_one("#suites", SelectionList).select("other")
                    s.selected_models = {"a", "b"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    await pilot.pause()
                    s.action_start()
                    deadline = time.time() + 180     # CI machines can take long to start servers
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and app.screen.counts()[0]:
                            break
                    run, out = app.screen, {}
                    q = run.query_one("#queue", DataTable)
                    total = run.total
                    q.move_cursor(row=q.get_row_index("b/apps"))
                    await pilot.press("x")
                    await pilot.pause()
                    out["asked"] = isinstance(app.screen, ConfirmScreen) and app.screen.focused.id == "no"
                    await pilot.press("n")
                    await pilot.pause()
                    out["kept"] = [j.key for j in run.jobs]
                    q.move_cursor(row=q.get_row_index("b/apps"))
                    await pilot.press("x")
                    await pilot.pause()
                    await pilot.press("y")
                    await pilot.pause()
                    out["after"] = [[j.key for j in run.jobs], list(map(str, (k.value for k in q.rows))),
                                    total - run.total]
                    q.move_cursor(row=q.get_row_index("a/apps"))      # running: stays, nothing asked
                    await pilot.press("x")
                    await pilot.pause()
                    out["running"] = [isinstance(app.screen, ConfirmScreen), "a/apps" in [j.key for j in run.jobs]]
                    app.engine.cancel()
                    deadline = time.time() + 60
                    while time.time() < deadline and run.running:
                        await pilot.pause(0.2)
                    print(json.dumps(out))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertTrue(out["asked"])
        self.assertIn("b/apps", out["kept"])
        jobs, rows, fewer = out["after"]
        self.assertNotIn("b/apps", jobs)
        self.assertNotIn("b/apps", rows)
        self.assertEqual(fewer, 4)                     # its 4 questions are no longer counted
        self.assertEqual(out["running"], [False, True])

    def test_tui_copies_reasoning_and_answer(self):
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace('"--delay", "0.2"', '"--delay", "1.5"'))   # reasoning first, then a wait
        fake = os.path.join(self.tmp.name, "bin")
        os.makedirs(fake)
        write(os.path.join(fake, "pbcopy"), '#!/bin/sh\ncat > "$CLIP_OUT"\n')
        os.chmod(os.path.join(fake, "pbcopy"), 0o755)
        clip = os.path.join(self.tmp.name, "clip.txt")
        code = textwrap.dedent("""
            import asyncio, json, os, time
            from tuieval.tui import AnswerScreen, EvalsApp, RunScreen
            from textual.widgets import SelectionList
            def pasted():
                with open(os.environ["CLIP_OUT"]) as f:
                    text = f.read()
                os.remove(os.environ["CLIP_OUT"])
                return text
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.selected_models = {"a"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    await pilot.pause()
                    s.action_start()
                    deadline = time.time() + 180     # CI machines can take long to start servers
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and app.screen.req_started:
                            break
                    run, out = app.screen, {}
                    await pilot.pause(0.5)            # the reasoning has streamed; the answer waits 1.5 s
                    await pilot.press("y")
                    await pilot.pause()
                    out["live"] = pasted()
                    deadline = time.time() + 120
                    while run.running and time.time() < deadline:
                        await pilot.pause(0.2)
                    app.push_screen(AnswerScreen(list(run.recent_entries.values())))
                    await pilot.pause()
                    for key in "ya":
                        await pilot.press(key)
                        await pilot.pause()
                        out[key] = pasted()
                    print(json.dumps(out))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS="", CLIP_OUT=clip,
                                    PATH=fake + os.pathsep + os.environ["PATH"]))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertEqual(out, {"live": "Thinking it over. ", "y": "Thinking it over. ", "a": "ANSWER: 1"}, out)

    def test_copy_falls_back_to_the_terminal(self):
        from unittest import mock
        from tuieval.tui import copy_text
        app = mock.Mock()
        with mock.patch.dict(os.environ, {"PATH": self.tmp.name}):      # no clipboard tool here
            self.assertFalse(copy_text(app, "some reasoning"))
        app.copy_to_clipboard.assert_called_once_with("some reasoning")

    def test_tui_counts_ticked_models_and_names_filtered_ones_before_start(self):
        code = textwrap.dedent("""
            import asyncio, json
            from tuieval.tui import EvalsApp, ConfirmScreen
            from textual.widgets import SelectionList, Input, Label
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s, out = app.screen, {}
                    legend = lambda: str(s.query_one("#models-legend", Label).render())
                    out["none"] = legend()
                    s.query_one("#suites", SelectionList).select("apps")
                    models = s.query_one("#models", SelectionList)
                    models.select("a")
                    models.select("b")
                    await pilot.pause()
                    out["two"] = legend()
                    s.query_one("#filter", Input).value = "zzz-nothing"
                    await pilot.pause()
                    out["filtered"] = legend()
                    s.action_start()
                    await pilot.pause()
                    out["asked"] = isinstance(app.screen, ConfirmScreen) and str(app.screen.question)
                    await pilot.press("n")
                    await pilot.pause()
                    out["cancelled"] = app.screen is s and not app.is_busy()
                    print(json.dumps(out))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertIn("none selected", out["none"])
        self.assertIn("2 selected", out["two"])
        self.assertNotIn("not shown", out["two"])
        self.assertIn("2 not shown: a, b", out["filtered"])
        self.assertIn("All selected: a, b", out["asked"])
        self.assertTrue(out["cancelled"])

    def test_tui_asks_before_skipping_a_model(self):
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace('"--delay", "0.2"', '"--delay", "3"'))   # still running while it's asked
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, RunScreen, ConfirmScreen
            from textual.widgets import SelectionList
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.selected_models = {"a"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    await pilot.pause()
                    s.action_start()
                    deadline = time.time() + 180     # CI machines can take long to start servers
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and app.screen.counts()[0]:
                            break
                    run, out = app.screen, {}
                    for keys in (["k", "enter"], ["k", "k"], ["k", "n"], ["k", "escape"]):   # each one: no
                        await pilot.press(keys[0])
                        await pilot.pause()
                        out.setdefault("asked", []).append(isinstance(app.screen, ConfirmScreen)
                                                           and app.screen.focused.id == "no")
                        await pilot.press(keys[1])
                        await pilot.pause()
                    out["kept"] = [run.running, app.screen is run, [j.status for j in run.jobs]]
                    await pilot.press("k")
                    await pilot.pause()
                    await pilot.press("y")
                    deadline = time.time() + 120
                    while time.time() < deadline and run.running:
                        await pilot.pause(0.2)
                    out["skipped"] = [j.status for j in run.jobs]
                    print(json.dumps(out))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertEqual(out["asked"], [True] * 4)
        self.assertEqual(out["kept"], [True, True, ["running"]])
        self.assertEqual(out["skipped"], ["skipped"])

    def test_tui_adds_or_queues_while_running(self):
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, RunScreen, SetupScreen, ChoiceScreen
            from textual.widgets import SelectionList
            async def setup(app, pilot):   # a dialog closing can take a moment on a slow machine
                deadline = time.time() + 30
                while not isinstance(app.screen, SetupScreen) and time.time() < deadline:
                    await pilot.pause(0.1)
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.query_one("#suites", SelectionList).select("apps")
                    s.selected_models = {"a"}
                    s.refresh_models()
                    s.query_one("#tier-certify").value = True
                    await pilot.pause()
                    s.action_start()
                    deadline = time.time() + 180     # CI machines can take long to start servers
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and app.screen.counts()[0]:
                            break
                    run = app.screen
                    await pilot.press("n")                       # more evals while it runs
                    await pilot.pause()
                    on_setup = isinstance(app.screen, SetupScreen)
                    app.screen.selected_models = {"b"}
                    app.screen.refresh_models()
                    app.screen.action_start()
                    await pilot.pause()
                    asked = isinstance(app.screen, ChoiceScreen)
                    app.screen.dismiss("add")
                    await setup(app, pilot)
                    app.screen.query_one("#suites", SelectionList).deselect("apps")
                    app.screen.query_one("#suites", SelectionList).select("other")
                    app.screen.selected_models = {"a"}
                    app.screen.refresh_models()
                    app.screen.action_start()
                    await pilot.pause()
                    app.screen.dismiss("queue")
                    await setup(app, pilot)
                    app.screen.query_one("#tier-smoke").value = True    # another tier can't join: queued
                    await pilot.pause()
                    app.screen.action_start()
                    await pilot.pause()
                    other_tier = not isinstance(app.screen, ChoiceScreen)
                    queued = len(app.queue)
                    deadline = time.time() + 300
                    while time.time() < deadline:
                        await pilot.pause(0.2)
                        if not run.running and not app.queue and not app.active_session:
                            break
                    second = app.sessions[1]
                    print(json.dumps({"on_setup": on_setup, "asked": asked, "queued": queued, "other_tier": other_tier,
                                      "run": [(j.key, j.status) for j in run.jobs], "total": run.total,
                                      "sessions": len(app.sessions),
                                      "second": [(j.key, j.status) for j in second.jobs]}))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertTrue(out["on_setup"])
        self.assertTrue(out["asked"])
        self.assertTrue(out["other_tier"])
        self.assertEqual(out["queued"], 2)
        self.assertEqual(out["run"], [["a/apps", "done"], ["b/apps", "done"]])   # added to the run going
        self.assertEqual(out["total"], 8)
        self.assertEqual(out["sessions"], 3)
        self.assertEqual(out["second"], [["a/other", "done"]])                  # queued: its own run after


    def test_tui_never_queues_the_same_thing_twice(self):
        """Start while a run is going never adds or queues a model and pack already running or queued."""
        hold = os.path.join(self.tmp.name, "hold")   # the first run stays going until every pick is made
        write(hold, "")
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace('"--delay", "0.2"', f'"--delay", "0.2", "--hold", {json.dumps(hold)}'))
        code = textwrap.dedent("""
            import asyncio, json, os, time
            from tuieval.tui import EvalsApp, RunScreen, SetupScreen, ChoiceScreen
            from textual.widgets import SelectionList
            async def pick(app, pilot, models, packs=("apps",)):
                deadline = time.time() + 30
                while not isinstance(app.screen, SetupScreen) and time.time() < deadline:
                    await pilot.pause(0.1)
                s = app.screen
                for p in ("apps", "other"):
                    (s.query_one("#suites", SelectionList).select if p in packs
                     else s.query_one("#suites", SelectionList).deselect)(p)
                s.selected_models = set(models)
                s.refresh_models()
                await pilot.pause()
                s.action_start()
                await pilot.pause()
                return app.screen
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    app.screen.query_one("#tier-certify").value = True
                    await pick(app, pilot, ["a"])
                    deadline = time.time() + 180
                    while time.time() < deadline:
                        await pilot.pause(0.1)
                        if isinstance(app.screen, RunScreen) and app.screen.counts()[0]:
                            break
                    run = app.screen
                    await pilot.press("n")
                    out = {}
                    s = await pick(app, pilot, ["a"])                 # the same again: nothing happens
                    out["same"] = [isinstance(s, ChoiceScreen), len(app.queue)]
                    s = await pick(app, pilot, ["a", "b"])            # partly new: only b is offered
                    out["partly"] = [isinstance(s, ChoiceScreen), "Left out" in str(getattr(s, "question", ""))]
                    s.dismiss("queue")
                    await pilot.pause()
                    out["queued"] = [sorted(q.keys()) for q in app.queue]
                    s = await pick(app, pilot, ["b"])                 # already queued: nothing happens
                    out["again"] = [isinstance(s, ChoiceScreen), len(app.queue)]
                    s = await pick(app, pilot, ["a"], ("other",))     # new: offered, queued or started
                    out["new"] = (isinstance(s, ChoiceScreen) or any("a/other" in q.keys() for q in app.queue)
                                  or any(j.key == "a/other" for x in app.sessions for j in x.jobs))
                    if isinstance(s, ChoiceScreen):
                        s.dismiss("queue")
                    await pilot.pause()
                    os.remove(os.environ["HOLD"])
                    deadline = time.time() + 300   # the queued runs start one after another: wait for all three
                    while time.time() < deadline:
                        await pilot.pause(0.2)
                        if len(app.sessions) == 3 and not app.queue and not any(x.running for x in app.sessions):
                            break
                    out["sessions"] = sorted((j.key, j.status) for x in app.sessions for j in x.jobs)
                    print(json.dumps(out))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS="", HOLD=hold))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertEqual(out["same"], [False, 0])
        self.assertEqual(out["partly"], [True, True])
        self.assertEqual(out["queued"], [["b/apps"]])
        self.assertEqual(out["again"], [False, 1])
        self.assertTrue(out["new"])
        self.assertEqual(out["sessions"], [["a/apps", "done"], ["a/other", "done"], ["b/apps", "done"]])


class QueueFollows(unittest.TestCase):
    """The run screen's queue keeps the running model in view unless you scroll it yourself."""

    def test_queue_follows_the_running_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            for i in range(15):
                d = os.path.join(ws, "packs", f"p{i:02}")
                os.makedirs(d)
                write(os.path.join(d, "pack.toml"), f'label = "p{i:02}"\norder = {i}\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
                write(os.path.join(d, "tests.yaml"), f"- {{id: a, input: q{i} a, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n"
                                                     f"- {{id: b, input: q{i} b, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n")
            mock = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                    os.path.join(ws, "packs"), "--model", "{served_name}", "--delay", "0.4"]
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.mk]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n'
                        '\n[[models]]\nlabel = "m"\nserver = "mk"\nmodel = "m"\n')
            code = textwrap.dedent("""
                import asyncio, json, time
                from tuieval.tui import EvalsApp, RunScreen
                from textual.widgets import SelectionList, DataTable
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(160, 50)) as pilot:
                        await pilot.pause()
                        s = app.screen
                        for i in range(15):
                            s.query_one("#suites", SelectionList).select(f"p{i:02}")
                        s.selected_models = {"m"}
                        s.refresh_models()
                        s.query_one("#tier-certify").value = True
                        await pilot.pause()
                        s.action_start()
                        def at(run, n):
                            return sum(j.status == "done" for j in run.jobs) >= n
                        deadline = time.time() + 240
                        while time.time() < deadline:
                            await pilot.pause(0.2)
                            if isinstance(app.screen, RunScreen) and at(app.screen, 12):
                                break
                        run = app.screen
                        q = run.query_one("#queue", DataTable)
                        await pilot.pause(1.5)
                        followed = q.scroll_y
                        q.scroll_to(y=0, animate=False)                  # you scroll up
                        await pilot.pause(2.5)
                        stayed = q.scroll_y
                        q.scroll_to(y=q.max_scroll_y, animate=False)     # back to where it runs
                        await pilot.pause(2.5)
                        again = q.scroll_y
                        while run.running and time.time() < deadline:
                            await pilot.pause(0.2)
                        print(json.dumps({"followed": followed, "stayed": stayed, "again": again}))
                asyncio.run(go())
            """)
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=480,
                               env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""))
            out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
            self.assertIsInstance(out, dict, out)
            self.assertGreater(out["followed"], 0, out)      # scrolled down to the running row by itself
            self.assertEqual(out["stayed"], 0, out)          # your scroll wins
            self.assertGreater(out["again"], 0, out)         # and following resumes once you're back


class PTAIndex(unittest.TestCase):
    """The PTA index: parsimony from tokens and speed from time, each relative to the best on a log
    scale, and accuracy, all over the questions every compared model answered."""

    def test_index_compares_shared_questions(self):
        from tuieval import compare, pta

        def row(model, test, ok, secs, repeat=0):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "latency": secs * 1000,
                    "tokens": 10 if model == "slow" else 40, "truncated": False, "gen_tps": None, "repeat": repeat}
        rows = [row("fast", "q1", True, 2), row("fast", "q2", False, 2),
                row("slow", "q1", True, 8), row("slow", "q2", True, 4), row("slow", "q2", True, 6, repeat=1),
                row("slow", "q3", True, 100)]               # only slow answered q3: not compared
        res = pta.index(rows, min_score=0)    # fast scores 50%: kept
        self.assertEqual(res["questions"], 2)
        by = {x["model"]: x for x in res["models"]}
        self.assertEqual(by["fast"]["total_s"], 4)
        self.assertEqual(by["slow"]["total_s"], 13)      # q1 8 + q2 median of 4 and 6
        self.assertEqual(by["fast"]["T"], 100)
        self.assertAlmostEqual(by["slow"]["T"], 100 - 15 * math.log2(13 / 4))   # 15 points per doubling
        self.assertEqual((by["slow"]["tokens"], by["fast"]["tokens"]), (20, 80))   # medians over repeats
        self.assertEqual((by["slow"]["P"], by["fast"]["P"]), (100, 70))          # 4x the tokens: two doublings
        self.assertEqual((pta.score(2, 1), pta.score(1000, 1)), (85, 0))
        header, table = pta.table(res)
        self.assertEqual(header[1:5], ["repeats", "tokens/answer", "time/answer", "answers right"])
        cells = {r[0]: r for r in table}
        self.assertEqual((cells["slow"][2], cells["fast"][2:4]), ("10 ★", ["40", "2.0s ★"]))   # per answer
        bars = pta.bars(res, 10, markup=False)
        self.assertEqual(bars[0].split(), ["P", "parsimony", "(tokens)", "T", "time", "A", "accuracy"])
        self.assertEqual(bars[1].split(), ["▼", "shorter", "is", "better"] * 2 + ["▲", "longer", "is", "better"])
        slow, fast = bars[2], bars[3]
        self.assertEqual((bars[0].index("P parsimony"), bars[0].index("T time")),   # each bar starts under
                         (fast.index("██████████"), fast.index("███░░░░░░░")))       # its heading
        # P and T bars as long as tokens and time (shorter is better): fast used 4x the tokens of slow but
        # took 4 s against 13 s, so it has the longest token bar and the shortest time bar
        self.assertEqual(fast.split(), ["fast", "×1", "██████████", "4.0×", "███░░░░░░░", "1.0×", "█████░░░░░", "50.0%"])
        self.assertEqual(slow.split()[1:6], ["×1-2", "██░░░░░░░░", "1.0×", "██████████", "3.2×"])   # ×: answers per question
        self.assertEqual((cells["slow"][1], cells["fast"][1]), ("×1-2", "×1"))
        self.assertIn("×1 models answered each question once", pta.scope_note(res, ["slow", "fast"]))
        full = [dict(r, score=float(r["ok"]), error=False, output="") for r in rows]
        header, table = compare.scorecard(full)
        self.assertEqual({r[0]: r[header.index("repeats")] for r in table}, {"slow": "×1-2", "fast": "×1"})
        self.assertEqual((pta.times(1), pta.times(9.84), pta.times(27.9)), ("1.0×", "9.8×", "28×"))
        self.assertEqual((by["fast"]["A"], by["slow"]["A"]), (50, 100))
        self.assertEqual([x["model"] for x in res["models"]], ["slow", "fast"])   # best accuracy first

    def test_accuracy_never_rounds_up_to_perfect(self):
        from tuieval import compare, pta
        self.assertEqual([compare.pct(f) for f in (467 / 469, 1, 0, 0.5)], ["99.6%", "100%", "0%", "50.0%"])
        row = lambda model, a: {"model": model, "P": 100, "T": 100, "A": a, "tokens_x": 1, "time_x": 1}
        bars = pta.bars({"models": [row("two-wrong", 100 * 467 / 469), row("perfect", 100.0)]}, 10, markup=False)
        two_wrong, perfect = bars[2].split(), bars[3].split()
        self.assertEqual((two_wrong[-2], two_wrong[-1]), ("█████████░", "99.6%"))   # not a full bar
        self.assertEqual((perfect[-2], perfect[-1]), ("██████████", "100%"))

    def test_cut_off_answers_show_in_the_accuracy_bar(self):
        from tuieval import pta

        def row(model, test, ok, truncated=False):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "latency": 1000,
                    "tokens": 10, "truncated": truncated, "gen_tps": None, "repeat": 0}
        rows = ([row("thinker", f"q{i}", i < 6) for i in range(8)]
                + [row("thinker", f"q{i}", False, truncated=True) for i in (8, 9)]   # out of tokens
                + [row("plain", f"q{i}", i < 6) for i in range(10)])
        res = pta.index(rows)
        by = {x["model"]: x for x in res["models"]}
        self.assertEqual((by["thinker"]["A"], by["thinker"]["cut"], by["thinker"]["cut_pct"]), (60, 2, 20))
        self.assertEqual((by["plain"]["cut"], by["plain"]["cut_pct"]), (0, 0))
        bars = {line.split()[0]: line.split() for line in pta.bars(res, 10, markup=False)[2:]}
        self.assertEqual(bars["thinker"][-4:], ["██████▓▓░░", "60.0%", "(20.0%", "truncated)"])   # right, cut off, wrong
        self.assertEqual(bars["plain"][-2:], ["██████░░░░", "60.0%"])                  # none truncated: nothing beside it
        self.assertIn("[#ff8c00]██[/]", pta.bars(res, 10)[2] + pta.bars(res, 10)[3])
        header, table = pta.table(res)
        self.assertEqual(header[5:7], ["score", "truncated"])
        self.assertEqual({r[0]: r[6] for r in table}, {"thinker": "2/10", "plain": "0/10"})
        self.assertIn("truncated", pta.scope_note(res, ["thinker", "plain"]))
        self.assertNotIn("truncated", pta.scope_note(pta.index(rows[10:]), ["plain"]))

    def test_server_errors_and_models_with_few_answers(self):
        from tuieval import pta

        def row(model, test, ok=True, error=False):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "error": error,
                    "latency": 1000, "tokens": 10, "truncated": False, "gen_tps": None, "repeat": 0}
        rows = ([row(m, f"q{i}") for m in ("a", "b") for i in range(10)] + [row("few", "q0", ok=False)]
                + [row("down", f"q{i}", ok=False, error=True) for i in range(10)]
                + [row("b", "q10", ok=False, error=True)])      # an error among real answers: not counted
        res = pta.index(rows)
        self.assertEqual([x["model"] for x in res["models"]], ["a", "b"])
        self.assertEqual(res["questions"], 10)                  # not shrunk to the one "few" answered
        self.assertEqual(res["left_out"], [("few", 1)])
        self.assertEqual(res["no_answers"], ["down"])
        self.assertEqual([x["answers"] for x in res["models"]], [10, 10])
        legend = "\n".join(pta.left_out_lines(res))
        self.assertIn("few (1 of 10)", legend)
        self.assertIn("only server errors: down", legend)
        picked = pta.index(rows, ["a", "few"])      # picked by hand: compared anyway
        self.assertEqual((picked["questions"], picked["left_out"]), (1, []))

    def test_ran_on_keeps_one_machines_answers(self):
        from tuieval import compare, pta

        def row(model, test, machine, hosted=False, ok=True):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "score": float(ok), "latency": 1000,
                    "tokens": 10, "truncated": False, "gen_tps": None, "repeat": 0, "machine": machine, "hosted": hosted}
        rows = ([row("here", f"q{i}", "mac") for i in range(4)] + [row("there", f"q{i}", "studio") for i in range(4)]
                + [row("api", f"q{i}", "mac", hosted=True) for i in range(4)] + [row("old", "q0", None)])
        self.assertEqual(compare.machines(rows), {"mac": 8, "studio": 4, "unknown": 1})
        self.assertIs(compare.ran_on(rows, None), rows)
        self.assertEqual({r["model"] for r in compare.ran_on(rows, "studio")}, {"there", "api"})   # hosted: any machine
        self.assertEqual({r["model"] for r in compare.ran_on(rows, "studio", hosted_any=False)}, {"there"})
        self.assertEqual({r["model"] for r in compare.ran_on(rows, "unknown", False)}, {"old"})
        self.assertEqual(compare.ran_on_note("studio"), " on studio (hosted models: any machine)")
        self.assertEqual((compare.ran_on_note("studio", False), compare.ran_on_note(None)), (" on studio", ""))
        res = pta.index(compare.ran_on(rows, "studio"), min_score=0)
        res["ran_on"] = ("studio", True)
        self.assertEqual([x["model"] for x in res["models"]], ["api", "there"])
        self.assertIn("all 2 model(s) answered on studio (hosted models: any machine).", pta.scope_note(res, []))

    def test_low_scores_left_out_by_default(self):
        from tuieval import pta

        def row(model, test, ok):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "score": 1.0 if ok else 0.0,
                    "latency": 1000, "tokens": 10, "truncated": False, "gen_tps": None, "repeat": 0}
        rows = ([row("good", f"q{i}", True) for i in range(10)]
                + [row("ok", f"q{i}", i != 0) for i in range(10)]                # 90%
                + [row("weak", f"q{i}", i < 5) for i in range(8)])               # 62.5%, skipped q8 and q9
        res = pta.index(rows)
        self.assertEqual([x["model"] for x in res["models"]], ["good", "ok"])
        self.assertEqual(res["questions"], 10)        # compared again without it: q8 and q9 count now
        self.assertEqual(res["low_score"], [("weak", 62.5)])
        self.assertIn("scored below 85%", "\n".join(pta.left_out_lines(res)))
        self.assertIn("weak (62.5%)", "\n".join(pta.left_out_lines(res)))
        picked = pta.index(rows, ["good", "weak"])     # picked by hand: shown whatever the score
        self.assertEqual(([x["model"] for x in picked["models"]], picked["low_score"]), (["good", "weak"], []))
        by_pack = pta.index(rows, ["good", "ok", "weak"], score_models=True)   # a pack's pick: filtered
        self.assertEqual(([x["model"] for x in by_pack["models"]], by_pack["low_score"]), (["good", "ok"], [("weak", 62.5)]))
        low = [r for r in rows if r["model"] != "good"]
        self.assertEqual(pta.index([r for r in low if r["model"] == "weak"])["low_score"], [])   # all low: kept
        self.assertEqual([x["model"] for x in pta.index(low)["models"]], ["ok"])
        self.assertEqual([x["model"] for x in pta.index(rows, min_score=0)["models"]], ["good", "ok", "weak"])
        self.assertEqual([x["model"] for x in pta.index(rows, min_score=95)["models"]], ["good"])
        self.assertIn("scored below 95%", "\n".join(pta.left_out_lines(pta.index(rows, min_score=95))))

    def test_results_sort_values(self):
        from tuieval.tui import diff_badge, sort_cell, sort_key, sort_value
        got = [sort_value(c) for c in ("1,234 ★", "3.1k", "2.4×", "4m10s", "1h02m", "12.5s", diff_badge("hard"),
                                        "[bold green]PASS[/]", "[green]OK 12s[/] [dim]measured[/dim]",
                                        "[bold red]doesn't fit[/]", "Top 10 holdings")]
        self.assertEqual(got, [1234, 3100, 2.4, 250, 3720, 12.5, 3, 3, 12, float("inf"), "top 10 holdings"])
        self.assertEqual([sort_value(c) for c in ("-", "[dim]-[/dim]", "[dim]no data[/]", "")], [None] * 4)
        self.assertEqual(sort_value(sort_cell("[green]✓[/green] 3.1k 12s", 3100)), 3100)
        cells = ["3/4", "-", "10/20", "4/4", "abc"]       # numbers, then text; empty cells last both ways
        self.assertEqual(sorted(cells, key=sort_key), ["10/20", "3/4", "4/4", "abc", "-"])
        self.assertEqual(sorted(cells, key=lambda c: sort_key(c, True)), ["4/4", "3/4", "10/20", "abc", "-"])

    def test_partial_credit_score(self):
        from tuieval import compare, insights, pta

        def row(model, test, ok, score, reason="Failed", **kw):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "score": score, "latency": 1000,
                    "tokens": 10, "truncated": False, "gen_tps": None, "repeat": 0, "reason": reason, **kw}
        rows = ([row("close", f"q{i}", False, 5 / 6, "Failed 1/6 checks: x") for i in range(2)]
                + [row("far", f"q{i}", False, 0.0, "Failed 6/6 checks: x") for i in range(2)]
                + [row("half", "q0", True, 1.0, "ok"), row("half", "q1", False, 0.0, "Failed 6/6 checks: x")])
        res = pta.index(rows)
        self.assertEqual([(x["model"], x["A"], round(x["S"])) for x in res["models"]],
                         [("half", 50, 50), ("close", 0, 83), ("far", 0, 0)])   # accuracy first, then score
        self.assertEqual([x["model"] for x in pta.index(rows, sort="score")["models"]], ["close", "half", "far"])
        bars = {l.split()[0]: l for l in pta.bars(res, 10, markup=False)[2:]}
        self.assertIn("0%  score 83.3%", bars["close"])
        self.assertNotIn("score", bars["half"] + bars["far"])               # shown only when it differs
        header, table = pta.table(res)
        self.assertEqual({r[0]: r[header.index("score")] for r in table}, {"half": "50.0%", "close": "83.3%", "far": "0%"})
        self.assertEqual([compare.checks_passed(r) for r in (rows[0], rows[2], rows[4])], [(5, 6), (0, 6), None])
        self.assertEqual(compare.checks_passed({"reason": "x", "raw": {"checks": {"a": None, "b": "err"}}}), (1, 2))
        self.assertEqual([insights.kind(r) for r in (rows[0], rows[2], rows[4])], ["near miss", "wrong", "right"])
        self.assertEqual(insights.kind(row("m", "q", False, 0.5)), "partly right")
        self.assertEqual(insights.kind(row("m", "q", False, 0.0, "time limit: timed out after 600 s in all")), "cut off")
        self.assertEqual(insights.kind(row("m", "q", False, 0.9, severity="critical")), "critical")
        p = insights.failure_mix(rows, ["close", "far", "half"])
        self.assertIn("0% right (2 answers; 2 near miss)", re.sub(r"\[[^\]]*\]", "", "\n".join(p["lines"])))

    def test_results_show_partial_credit(self):
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp, ResultsScreen
            from textual.widgets import DataTable, Select, Static, TabbedContent
            def row(model, test, ok, score, reason):
                return {"model": model, "suite": "p", "test": f"p: {test}", "name": f"p: {test}", "ok": ok,
                        "score": score, "reason": reason, "error": False, "truncated": False, "output": "",
                        "tokens": 10, "latency": 1000, "gen_tps": None, "prompt_tps": None, "ttft": None,
                        "repeat": 0, "difficulty": "hard", "raw": {}, "path": "x", "alongside": []}
            rows = ([row("close", f"q{i}", False, 5 / 6, "Failed 1/6 checks: x") for i in range(2)]
                    + [row("half", "q0", True, 1.0, "ok"), row("half", "q1", False, 0.0, "Failed 6/6 checks: x")])
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(180, 50)) as pilot:
                    await pilot.pause()
                    app.push_screen(ResultsScreen())
                    await pilot.pause(0.5)
                    s = app.screen
                    s.rows, s.infos = rows, []
                    s.fill_pta()
                    await pilot.pause(0.2)
                    first = s.pta_result["models"][0]["model"]
                    s.query_one("#pta-sort", Select).value = "score"
                    await pilot.pause(0.3)
                    print(first, s.pta_result["models"][0]["model"])
                    s.fill_failures()
                    t = s.query_one("#failures", DataTable)
                    print(sorted(str(t.get_row_at(i)[4]) for i in range(t.row_count)))
                    s.query_one("#fail-kind", Select).value = "near miss"
                    await pilot.pause(0.3)
                    print(t.row_count, str(s.query_one("#fail-count", Static).render()))
                    s.fill_per_question()
                    pq = s.query_one("#per-question", DataTable)
                    cols = [str(c.label).split(" ×")[0] for c in pq.ordered_columns]
                    print(sorted(str(pq.get_row_at(i)[cols.index("close")]).split()[1] for i in range(pq.row_count)))
            asyncio.run(go())
        """)
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
        self.assertEqual(out.stdout.strip().splitlines(), [
            "half close",                                         # by accuracy, then by score
            "['[#87af5f]near miss 5/6[/]', '[#87af5f]near miss 5/6[/]', '[red]wrong 0/6[/]']",
            "2 2 near miss failures",
            "['5/6', '5/6']"], out.stderr[-2000:])

    def test_complete_models(self):
        from tuieval import compare
        rows = [{"model": m, "suite": s, "test": f"{s}: {t}", **({"partial": True} if m == "running" else {})}
                for m, s, ts in (("full", "p", "abc"), ("half", "p", "ab"), ("running", "p", "abc"), ("full", "o", "a"))
                for t in ts]
        self.assertEqual(compare.complete_models(rows, "p", ["a", "b", "c"]), ["full"])   # half misses c; running is ◐
        self.assertEqual(compare.complete_models(rows, "p", ["a", "b"]), ["full", "half"])
        self.assertEqual(compare.complete_models(rows, "p", ["a", "b", "c", "d"]), [])     # a question added since
        self.assertEqual(compare.complete_models(rows, "p"), ["full"])                     # pack gone: questions seen
        self.assertEqual(compare.complete_models(rows, "x", []), [])

    def test_results_pack_picks_the_models_that_answered_all_of_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            for name, ids in (("apps", "abcd"), ("other", "ab")):
                d = os.path.join(ws, "packs", name)
                os.makedirs(d)
                write(os.path.join(d, "pack.toml"), f'label = "{name.title()}"\n[certify]\nrepeat = 1\n')
                write(os.path.join(d, "tests.yaml"), "".join(
                    f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
                    "difficulty: easy}\n" for t in ids))
            mock = Mock(os.path.join(ws, "packs"), "oracle")
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.here]\nurl = "http://127.0.0.1:{mock.port}"\n')
                for label in ("full", "half", "solo"):
                    tuieval(ws, "add", "mock", "--server", "here", "--label", label)
                tuieval(ws, "run", "--tier", "certify", "--only", "full")
                tuieval(ws, "run", "--tier", "certify", "--only", "half", "--packs", "apps", "--tests", "a,b")
                tuieval(ws, "run", "--tier", "certify", "--only", "solo", "--packs", "other")
            finally:
                mock.stop()
            code = textwrap.dedent("""
                import asyncio
                from tuieval.tui import EvalsApp, ResultsScreen
                from textual.widgets import Button, DataTable, Select
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(180, 50)) as pilot:
                        await pilot.pause()
                        app.pq_models = {"half"}                      # picked by hand before
                        app.push_screen(ResultsScreen())
                        await pilot.pause(0.5)
                        s = app.screen
                        def state():
                            pq = s.query_one("#per-question", DataTable)
                            cols = [str(c.label).split(" ×")[0] for c in pq.ordered_columns][len(s.PQ_FIXED):]
                            return (sorted(app.pq_models), s.query_one("#pta-pack", Select).value,
                                    str(s.query_one("#pq-models", Button).label), cols, s.query_one("#pq-shared").value)
                        s.query_one("#pq-pack", Select).value = "apps"
                        await pilot.pause(0.3)
                        print(state())
                        s.query_one("#pta-pack", Select).value = "other"
                        await pilot.pause(0.3)
                        print(state())
                        s.query_one("#pta-pack", Select).value = ""
                        await pilot.pause(0.3)
                        print(state())
                        app.pq_models = set()                         # none picked: All packs gives every model again
                        s.set_models(set())
                        await pilot.pause(0.3)
                        for pack in ("apps", ""):
                            s.query_one("#pq-pack", Select).value = pack
                            await pilot.pause(0.3)
                            print(state())
                asyncio.run(go())
            """)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
            self.assertEqual(out.stdout.strip().splitlines(), [
                "(['full'], 'apps', 'Models: 1 complete on Apps', ['full'], False)",
                "(['full', 'solo'], 'other', 'Models: 2 complete on Other', ['full', 'solo'], False)",
                "(['half'], '', 'Models: 1 picked', ['half'], False)",
                "(['full'], 'apps', 'Models: 1 complete on Apps', ['full'], True)",     # none picked before: ticked
                "([], '', 'Models: all', ['full', 'half', 'solo'], False)"], out.stderr[-2000:])

    def test_cli_report_and_tui(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "apps")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
                "difficulty: easy}\n" for t in "abcd"))
            right = Mock(os.path.join(ws, "packs"), "oracle")
            wrong = Mock(os.path.join(ws, "packs"), "wrong", delay=0.3)
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.here]\nurl = "http://127.0.0.1:{right.port}"\n'
                            f'\n[servers.there]\nurl = "http://127.0.0.1:{wrong.port}"\n')
                tuieval(ws, "add", "mock", "--server", "here", "--label", "good")
                tuieval(ws, "add", "mock", "--server", "there", "--label", "hosted")
                tuieval(ws, "run", "--tier", "certify")
            finally:
                right.stop()
                wrong.stop()
            self.assertIn("scored below 85%", tuieval(ws, "pta").stdout)     # hosted (0%) left out by default
            out = tuieval(ws, "pta", "--min-score", "0").stdout
            self.assertIn("Compared on the 4 questions all 2 model(s) answered", out)
            bars = {l.split()[0]: l for l in out.splitlines() if "█" in l}
            self.assertEqual((bars["good"].count("1.0×"), "100%" in bars["good"]), (2, True))
            self.assertEqual(bars["hosted"].count("1.0×"), 1)   # as many tokens (the mock), but slower
            self.assertIn(" 0%", bars["hosted"])
            self.assertIn("P parsimony", out)
            self.assertIn("4/4", tuieval(ws, "pta", "--only", "good").stdout)
            bad = tuieval(ws, "pta", "--ran-on", "nope", check=False)   # names the machines that have answers
            self.assertNotEqual(bad.returncode, 0)
            here = re.search(r"machines with answers: (\S+) \(8\)", bad.stderr).group(1)
            self.assertIn(f"answered on {here} (hosted", tuieval(ws, "pta", "--ran-on", here, "--min-score", "0").stdout)
            self.assertIn(f"Verdicts from the answers on {here}", tuieval(ws, "verdict", "--ran-on", here).stdout)
            self.assertIn(f"Only the answers on {here}.", tuieval(ws, "compare", "--ran-on", here, "--ran-on-strict").stdout)
            self.assertIn("needs --ran-on", tuieval(ws, "pta", "--ran-on-strict", check=False).stderr)
            report = os.path.join(tmp, "r.md")
            tuieval(ws, "report", "-o", report)
            self.assertIn("## PTA index", read(report))
            code = textwrap.dedent("""
                import asyncio, json
                from tuieval.tui import EvalsApp, ResultsScreen
                from textual.widgets import DataTable, Static, TabbedContent
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(180, 60)) as pilot:
                        await pilot.pause()
                        app.pta_min_score = 0                                   # hosted scores 0%
                        app.push_screen(ResultsScreen())
                        await pilot.pause(0.5)
                        t = app.screen.query_one("#pta", DataTable)
                        rows = [[str(c) for c in t.get_row_at(i)] for i in range(t.row_count)]
                        tri = str(app.screen.query_one("#pta-legend", Static).render())
                        app.screen.query_one("#pq-disagree").value = True       # right vs wrong on all 4
                        await pilot.pause(0.3)
                        pq = app.screen.query_one("#per-question", DataTable)
                        both = pq.row_count
                        app.pq_models = {"good"}                                # one model never disagrees
                        app.screen.fill_per_question()
                        await pilot.pause(0.3)
                        alone = pq.row_count
                        tab = app.screen.query_one(TabbedContent).active

                        async def click_header(t, name):   # a real click on the column name
                            i = next(i for i, c in enumerate(t.ordered_columns) if c.label.plain.startswith(name))
                            x = sum(c.get_render_width(t) for c in t.ordered_columns[:i]) + 1
                            await pilot.click(t, offset=(x, 0))
                            await pilot.pause(0.2)
                            return [t.coordinate_to_cell_key((r, 0)).row_key.value for r in range(t.row_count)], \
                                   [c.label.plain for c in t.ordered_columns]
                        sorts = {}
                        app.screen.query_one(TabbedContent).active = "tab-pta"   # clicks land on the shown tab
                        await pilot.pause(0.3)
                        pta_t = app.screen.query_one("#pta", DataTable)
                        sorts["up"], _ = await click_header(pta_t, "Right")
                        sorts["down"], sorts["labels"] = await click_header(pta_t, "Right")
                        app.pq_models = set()
                        app.screen.fill_pta()                                   # rebuilt: still sorted
                        await pilot.pause(0.2)
                        sorts["kept"] = [pta_t.coordinate_to_cell_key((r, 0)).row_key.value for r in range(pta_t.row_count)]
                        bars_w = app.screen.query_one("#pta-left-out", Static)
                        shown = [x["model"] for x in app.screen.pta_result["models"]]
                        async def click_name(model):   # a real click on the model's name
                            pta_t = app.screen.query_one("#pta", DataTable)
                            row = pta_t.get_row_index(model)
                            x = sum(c.get_render_width(pta_t) for c in pta_t.ordered_columns[:1]) + 1
                            await pilot.click(pta_t, offset=(x, pta_t.header_height + row))
                            await pilot.click(pta_t, offset=(x, pta_t.header_height + row))
                            await pilot.pause(0.3)
                        await click_name("hosted")
                        clicks = {"removed": [sorted(app.pq_models), [x["model"] for x in app.screen.pta_result["models"]],
                                              "Hidden: hosted" in str(bars_w.render())]}
                        await click_name("good")                                             # the last one stays
                        clicks["last"] = sorted(app.pq_models)
                        app.screen.action_pta_restore(0)
                        await pilot.pause(0.3)
                        clicks["restored"] = [sorted(app.pq_models), len(app.screen.pta_result["models"])]
                        app.screen.action_pta_remove(shown.index("hosted"))
                        app.screen.action_pta_restore_all()
                        await pilot.pause(0.3)
                        clicks["all"] = [sorted(app.pq_models), "Hidden" in str(bars_w.render())]
                        sorts["clicks"] = clicks
                        app.screen.query_one(TabbedContent).active = "tab-failures"
                        await pilot.pause(0.3)
                        f = app.screen.query_one("#failures", DataTable)
                        count = lambda: str(app.screen.query_one("#fail-count", Static).render())
                        fails = {"all": [f.row_count, count()]}
                        for m in ("good", "hosted"):                            # Models: only that model's failures
                            app.pq_models = {m}
                            app.screen.fill_failures()
                            await pilot.pause(0.2)
                            fails[m] = [f.row_count, count(), str(app.screen.query_one("#fail-models").label),
                                        sorted({str(f.get_row_at(r)[0]) for r in range(f.row_count)})]
                        app.pq_models = set()
                        app.screen.fill_failures()
                        await pilot.pause(0.2)
                        await click_header(f, "Test")
                        sorts["tests"], _ = await click_header(f, "Test")
                        sorts["tests"] = [str(f.get_row_at(r)[2]) for r in range(f.row_count)]
                        f.focus()
                        f.move_cursor(row=0)
                        await pilot.press("enter")                              # opens the row shown, not the first failure
                        await pilot.pause(0.3)
                        s = app.screen
                        sorts["opened"] = s.entries[s.index]["record"]["test"]
                        s.dismiss()
                        await pilot.pause(0.2)
                        app.pq_models = set()
                        app.screen.query_one("#pq-disagree").value = False
                        app.screen.query_one(TabbedContent).active = "tab-per-question"
                        app.screen.fill_per_question()
                        await pilot.pause(0.3)
                        opened = {}
                        pq.focus()
                        for col in range(5, len(pq.columns)):                  # each model's cell opens its own answers
                            pq.move_cursor(row=0, column=col)
                            await pilot.press("enter")
                            await pilot.pause(0.3)
                            opened[pq.ordered_columns[col].label.plain.split(" ×")[0]] = app.screen.entries[0]["model"]
                            app.screen.dismiss()
                            await pilot.pause(0.2)
                        print(json.dumps({"rows": rows, "bars": "frontier" in tri, "disagree": [both, alone], "opened": opened,
                                          "tab": tab, "sorts": sorts, "fails": fails}))
                asyncio.run(go())
            """)
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                               env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""))
            got = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
            self.assertIsInstance(got, dict, got)
            self.assertTrue(got["bars"])                                    # the legend under the Leaderboard
            self.assertEqual(got["disagree"], [4, 0])
            self.assertGreaterEqual(len(got["opened"]), 2)
            self.assertEqual(got["opened"], {m: m for m in got["opened"]})   # a cell opens its column's model
            self.assertEqual(got["tab"], "tab-overview")             # Results opens on the Overview
            self.assertEqual([(r[1].split()[0], r[3]) for r in got["rows"]][0], ("good", "4/4"))
            s = got["sorts"]   # a click on a column name sorts by it, a second click reverses
            self.assertEqual((s["up"], s["down"], s["kept"]), (["hosted", "good"], ["good", "hosted"], ["good", "hosted"]))
            self.assertIn("Right ▼", s["labels"])
            c = s["clicks"]   # a click on a name in the Leaderboard leaves it out of every tab; the last one stays
            self.assertEqual(c["removed"], [["good"], ["good"], True])
            self.assertEqual(c["last"], ["good"])
            self.assertEqual(c["restored"], [["good", "hosted"], 2])
            self.assertEqual(c["all"], [[], False])
            self.assertEqual((s["tests"][0], s["opened"]), ("apps: d", "d"))
            fails = got["fails"]
            self.assertEqual(fails["all"], [4, "4 failures"])
            self.assertEqual(fails["good"], [0, "0 failures of 1 model", "Models: 1 picked", []])
            self.assertEqual(fails["hosted"], [4, "4 failures of 1 model", "Models: 1 picked", ["hosted"]])
            # answers from a second machine: the Machine dropdown shows, and every tab keeps that machine's
            path = os.path.join(ws, "results", "hosted", "apps.json")
            data = json.loads(read(path))
            for r in data["results"]:
                r["machine"] = "other-mac"
            write(path, json.dumps(data))
            code = textwrap.dedent("""
                import asyncio, json
                from tuieval.tui import EvalsApp, ResultsScreen
                from textual.widgets import Checkbox, Select, Static
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(180, 60)) as pilot:
                        await pilot.pause()
                        app.pta_min_score = 0
                        app.push_screen(ResultsScreen())
                        await pilot.pause(0.5)
                        sel = app.screen.query_one("#results-machine", Select)
                        box = app.screen.query_one("#results-hosted-any", Checkbox)
                        got = {"shown": [sel.display, box.display], "options": [str(o[0]) for o in sel._options]}
                        sel.value = "other-mac"
                        await pilot.pause(0.5)
                        got["note"] = str(app.screen.query_one("#pta-note", Static).render())
                        got["fails"] = str(app.screen.query_one("#fail-count", Static).render())
                        got["box"] = box.display
                        print(json.dumps(got))
                asyncio.run(go())
            """)
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
            got = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertEqual(got["shown"], [True, False])          # the checkbox only once a machine is picked
            self.assertEqual(got["options"][0], "All machines")
            self.assertIn("other-mac (4 answers)", got["options"])
            self.assertIn("all 1 model answered on other-mac (hosted models: any machine)", got["note"])
            self.assertEqual((got["fails"], got["box"]), ("4 failures", True))


class Unavailable(unittest.TestCase):
    """A model no server will serve (OpenRouter's 404 "No endpoints found", a bad key, no credits) stops at
    once and is never judged on it; the other models run as usual."""

    def test_unavailable_model_stops_and_isnt_judged(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "apps")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', difficulty: easy}}\n"
                for t in "abc"))
            up, down = Mock(os.path.join(ws, "packs"), "oracle"), Mock(os.path.join(ws, "packs"), "unavailable")
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.up]\nurl = "http://127.0.0.1:{up.port}"\n'
                            f'\n[servers.down]\nurl = "http://127.0.0.1:{down.port}"\n')
                tuieval(ws, "add", "mock", "--server", "up", "--label", "works")
                tuieval(ws, "add", "mock", "--server", "down", "--label", "gone")
                t = time.time()
                out = tuieval(ws, "run", "--tier", "certify", check=False).stdout
            finally:
                up.stop()
                down.stop()
            self.assertLess(time.time() - t, 60)                      # no retrying for minutes
            self.assertIn("isn't available there", out)
            verdict = tuieval(ws, "verdict", check=False).stdout
            self.assertNotIn("0% right", verdict)                       # never judged on the 404s
            rows = [l for l in verdict.splitlines() if "gone" in l]
            self.assertFalse(any("FAIL" in l for l in rows), rows)
            self.assertIn("works", tuieval(ws, "pta").stdout)


class DiscreteGPU(unittest.TestCase):
    """Nvidia and AMD cards on Linux, read from their vendors' tools (faked here, so no GPU is needed)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bin = os.path.join(self.tmp.name, "bin")
        os.makedirs(self.bin)
        self.path = os.environ["PATH"]
        os.environ["PATH"] = self.bin + os.pathsep + "/usr/bin:/bin"   # only the fakes, never a real GPU tool

    def tearDown(self):
        os.environ["PATH"] = self.path
        self.tmp.cleanup()

    def tool(self, name, script):
        path = os.path.join(self.bin, name)
        write(path, "#!/bin/sh\n" + script)
        os.chmod(path, 0o755)

    def test_nvidia(self):
        from tuieval import machines
        self.tool("nvidia-smi", textwrap.dedent("""
            case "$*" in
              *query-gpu=name,memory.total*) printf 'NVIDIA GeForce RTX 4090, 24564\nNVIDIA GeForce RTX 4090, 24564\n' ;;
              *query-compute-apps*) printf '4242, 18000\n999, 3000\n' ;;
              *query-gpu=memory.used*) printf '18500\n200\n' ;;
            esac
        """))
        gpus = machines.discrete_gpus()
        self.assertEqual([n for n, _ in gpus], ["NVIDIA GeForce RTX 4090"] * 2)
        self.assertAlmostEqual(sum(g for _, g in gpus), 47.98, places=1)
        self.assertEqual(machines.gpu_id(gpus, 127.6), "2xrtx4090-128gb")
        self.assertAlmostEqual(machines.vram_used_gb([4242, 4243]), 18000 / 1024)   # the server's own
        self.assertAlmostEqual(machines.vram_used_gb(), 18700 / 1024)              # the whole machine

    def test_amd(self):
        from tuieval import machines
        self.tool("amd-smi", "exit 1\n")                                         # older ROCm: rocm-smi
        self.tool("rocm-smi", textwrap.dedent("""
            case "$*" in
              *showproductname*) echo '{"card0": {"VRAM Total Memory (B)": "25753026560", "Card Series": "Radeon RX 7900 XTX"}, "system": {}}' ;;
              *) echo '{"card0": {"VRAM Total Used Memory (B)": "4294967296"}}' ;;
            esac
        """))
        self.assertEqual(machines.discrete_gpus(), [("Radeon RX 7900 XTX", 25753026560 / 2**30)])
        self.assertEqual(machines.gpu_id(machines.discrete_gpus(), 64), "rx7900xtx-64gb")
        self.assertAlmostEqual(machines.vram_used_gb([1]), 4.0)                    # machine-wide on AMD
        self.tool("amd-smi", "echo '[{\"gpu\": 0, \"asic\": {\"market_name\": \"Radeon PRO W7900\"}, "
                             "\"vram\": {\"size\": {\"value\": 49152, \"unit\": \"MB\"}}}]'\n")
        self.assertEqual(machines.discrete_gpus(), [("Radeon PRO W7900", 48.0)])

    def test_missing_or_broken_tools_mean_no_gpu(self):
        from tuieval import machines
        self.assertEqual(machines.discrete_gpus(), [])
        self.assertIsNone(machines.vram_used_gb([1]))
        self.tool("nvidia-smi", "echo 'NVIDIA-SMI has failed because it could not communicate with the driver'\nexit 9\n")
        self.tool("rocm-smi", "echo 'not json'\n")
        self.assertEqual(machines.discrete_gpus(), [])

    def test_sizing_ids_and_overrides(self):
        from tuieval import engine, machines
        gpu = machines.Machine("rtx4090-128gb", "x86_64", 128.0, 24.0, 16, 0, None, "Linux",
                               gpu_name="NVIDIA GeForce RTX 4090", discrete=True)
        self.assertIn("NVIDIA GeForce RTX 4090 · 24 GB VRAM", gpu.summary)
        ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", ws)
        real = machines.detect
        machines.detect = lambda: gpu
        try:
            e = engine.Engine(root=ws)
            self.assertEqual((e.machine().id, e.headroom_gb(e.machine())), ("rtx4090-128gb", 1.5))
            self.assertEqual(e.memory_available_gb(), 22.5)                       # VRAM, not 128 GB of RAM
            os.makedirs(os.path.join(ws, "tuning", "x8664-128gb"))                # recorded before detection
            self.assertEqual(e.machine().id, "x8664-128gb")                        # keeps its results' id
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write("\n[machines.x8664-128gb]\ngpu_memory_gb = 20\nmemory_headroom_gb = 2\n")
            e = engine.Engine(root=ws)
            self.assertEqual((e.machine().gpu_limit_gb, e.memory_available_gb()), (20.0, 18.0))
        finally:
            machines.detect = real
    def test_doctor_and_vram_peak(self):
        import contextlib, io, threading
        from tuieval import doctor, engine, machines
        self.tool("nvidia-smi", "printf 'NVIDIA GeForce RTX 4090, 24564\\n'\n")
        gpu = machines.Machine("x8664-128gb", "x86_64", 128.0, 24.0, 16, 0, None, "Linux",
                               gpu_name="NVIDIA GeForce RTX 4090", discrete=True)
        ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", ws)
        real, real_vram = machines.detect, machines.vram_used_gb
        machines.detect = lambda: gpu
        env = dict(os.environ)
        os.environ.update(TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS="", NO_COLOR="1")
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                doctor.check()
            text = out.getvalue()
            self.assertIn("NVIDIA GeForce RTX 4090 · 24 GB VRAM", text)
            self.assertIn("sized to 24 GB of VRAM, keeping 1.5 GB free", text)
            self.assertIn("EVALS_MACHINE=rtx4090-128gb", text)                    # an id kept from before
            machines.vram_used_gb = lambda pids=None: 12.5
            e, info, stop = engine.Engine(root=ws), {}, threading.Event()
            proc = subprocess.Popen(["sleep", "5"])
            try:
                e._watch_memory(proc, "m", stop, [0.0], info)
                time.sleep(1)
            finally:
                stop.set()
                proc.kill()
                proc.wait()
            self.assertEqual(info.get("vram_peak_gb"), 12.5)
        finally:
            machines.detect, machines.vram_used_gb = real, real_vram
            os.environ.clear()
            os.environ.update(env)

    def test_fit_messages_name_vram(self):
        from tuieval import machines
        path = os.path.join(self.tmp.name, "m.gguf")
        fake_gguf(path, size=1000)
        gpu = lambda gb: machines.Machine("rtx4090-128gb", "x86_64", 128.0, gb, 16, 0, None, "Linux",
                                          gpu_name="NVIDIA GeForce RTX 4090", discrete=True)
        ok, no = machines.fit(path, gpu(24.0), headroom_gb=1.5), machines.fit(path, gpu(1.2), headroom_gb=0.1)
        self.assertTrue(ok.fits and ok.note.endswith("GB of VRAM)"), ok.note)
        self.assertTrue(not no.fits and no.note.endswith("GB of VRAM available"), no.note)
        mac = machines.Machine("m3max-64gb", "Apple M3 Max", 64.0, 48.0, 12, 4, 40, "macOS")
        self.assertNotIn("VRAM", machines.fit(path, mac).note)

    def test_vram_peak_reaches_the_pta_index(self):
        from tuieval import engine, pta
        sittings = [{"started": 1, "wall_s": 10, "vram_peak_gb": 18.2, "peak_rss_mb": 2048},
                    {"started": 2, "wall_s": 10, "vram_peak_gb": 21.5, "peak_rss_mb": 1900}]
        run = engine.Engine.sittings_summary(sittings)
        self.assertEqual(run["vram_peak_gb"], 21.5)                   # the peak over every sitting is kept
        infos = [{"label": "gpu", "vram_peak_gb": run["vram_peak_gb"], "peak_rss_mb": run["peak_rss_mb"]},
                 {"label": "mac", "peak_rss_mb": 25600}]
        self.assertEqual(pta.memory_gb(infos), {"gpu": 21.5, "mac": 25.0})   # VRAM where it was measured

    def test_mac_is_unchanged(self):
        from tuieval import engine, machines
        e = engine.Engine.__new__(engine.Engine)
        e.cfg = {"machines": {}}
        mac = machines.Machine("m3max-64gb", "Apple M3 Max", 64.0, 48.0, 12, 4, 40, "macOS")
        self.assertFalse(mac.discrete)                                             # Macs are unchanged
        self.assertEqual(e.headroom_gb(mac), 4.0)


class FirstRun(unittest.TestCase):
    """A new user's first run fails fast with the fix, never hangs or shows a bare Python error."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        tuieval(self.ws, "new-pack", "first")
        self.port = free_port()
        with open(os.path.join(self.ws, "models.toml"), "a") as f:   # never the machine's real LM Studio port
            f.write(f'\n[servers.local]\nurl = "http://127.0.0.1:{free_port()}"\n')

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_without_models_says_how_to_add_one(self):
        p = tuieval(self.ws, "run", check=False)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("tuieval add", p.stderr)

    def test_a_server_that_isnt_running_fails_fast(self):
        tuieval(self.ws, "add", "some-model", "--server", "local")
        t = time.time()
        p = tuieval(self.ws, "run", "--tier", "smoke", check=False)
        self.assertLess(time.time() - t, 30)
        self.assertIn("nothing is answering at", p.stdout)
        self.assertIn("tuieval doctor", p.stdout)

    def test_a_missing_server_program_is_named(self):
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write('\n[servers.gone]\ncmd = ["no-such-server-xyz", "-m", "{model}", "--port", "{port}"]\nport = 18599\n'
                    'model_is_path = true\n')
        write(os.path.join(self.tmp.name, "m.gguf"), "x")
        tuieval(self.ws, "add", os.path.join(self.tmp.name, "m.gguf"), "--server", "gone", "--label", "g")
        p = tuieval(self.ws, "run", "--tier", "smoke", check=False)
        self.assertIn("no-such-server-xyz isn't installed", p.stdout)
        self.assertNotIn("FileNotFoundError", p.stdout)

    def test_first_tui_screen_is_ready_to_start(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp
            from textual.widgets import SelectionList
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(140, 40)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    print(s.query_one("#suites", SelectionList).selected, sorted(s.selected_models), s.tier(),
                          s.check_action("tune", ()))
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60).stdout.strip()
        self.assertEqual(out, "['first'] ['my-model'] smoke False")   # tuning shows once something has run

    def test_setup_never_starts_with_models_ticked(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        os.makedirs(os.path.join(self.ws, "logs"), exist_ok=True)
        write(os.path.join(self.ws, "logs", "tui_state.json"),
              json.dumps({"models": ["my-model"], "packs": ["first"], "tier": "certify", "repeat": 2}))
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp
            from textual.widgets import SelectionList
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(140, 40)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    print(s.query_one("#suites", SelectionList).selected, sorted(s.selected_models), s.tier())
                    s.selected_models = {"my-model"}
                    s.refresh_models()
                    app.back_to_setup(clear_models=True)   # what New run and Back do
                    await pilot.pause()
                    print(s.query_one("#suites", SelectionList).selected, sorted(s.selected_models))
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60).stdout
        self.assertEqual(out.strip().splitlines(), ["['first'] [] certify", "['first'] []"])

    def test_trimmed_names_keep_both_ends(self):
        from tuieval.tui import fit_first_column, mid_trim, trim_names
        name = "some-author--some-long-model-name-q4_k_m-vllm"
        self.assertEqual(mid_trim(name, 20), "some-auth…4_k_m-vllm")
        self.assertEqual(mid_trim("short", 20), "short")
        rows = [[name, "[green]1/2[/green]", "10"], ["b", "2/2", "1,000"]]
        fitted = fit_first_column(["Model", "Passed", "Tokens"], rows, 45)   # 2 + 8 + 8 cells for the rest
        self.assertEqual([len(r[0]) for r in fitted], [27, 1])
        self.assertEqual(fitted[0][1:], rows[0][1:])
        self.assertEqual(len(fit_first_column(["Model", "Passed"], rows, 10)[0][0]), 24)   # never below the floor
        twins = [f"author--model-number-{i}-and-a-long-tail" for i in range(3)]       # alike but in the middle
        self.assertEqual(trim_names(twins, 20), ["au…0-and-a-long-tail", "au…1-and-a-long-tail",
                                                 "au…2-and-a-long-tail"])
        self.assertEqual(trim_names(twins, 10), twins)          # can't keep them apart that short: whole

    def test_per_question_summary_fits_every_model(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        code = textwrap.dedent("""
            import asyncio
            from rich.text import Text
            from tuieval import compare
            from tuieval.tui import EvalsApp, ResultsScreen
            from textual.widgets import DataTable, TabbedContent
            models = [f"some-author--a-rather-long-model-name-number-{i:02d}-q4_k_m-vllm" for i in range(12)]
            rows = [{"model": m, "suite": "p", "test": f"p: q{q}", "ok": q % 2 == 0, "latency": 1000, "tokens": 10,
                     "truncated": False, "gen_tps": 20.0, "prompt_tps": None, "repeat": 0} for m in models for q in range(3)]
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(120, 40)) as pilot:
                    await pilot.pause()
                    app.push_screen(ResultsScreen())
                    await pilot.pause(0.5)
                    app.screen.query_one(TabbedContent).active = "tab-per-question"
                    await pilot.pause(0.3)
                    app.screen.fill_pq_summary(compare.per_question(rows), models)
                    await pilot.pause(0.3)
                    t = app.screen.query_one("#pq-summary", DataTable)
                    names = [Text.from_markup(t.get_row_at(i)[0]).plain for i in range(t.row_count)]
                    print(t.row_count, t.region.height, t.virtual_size.width <= t.region.width,
                          all(n.endswith("-q4_k_m-vllm ×1") and "…" in n for n in names), len(set(names)))
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
        # every row, no scroll; a trimmed name keeps its ×n
        self.assertEqual(out.stdout.strip(), "12 13 True True 12", out.stderr[-2000:])

    def test_per_question_shows_repeats(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp, ResultsScreen
            from textual.widgets import DataTable, TabbedContent
            rows = [{"model": m, "suite": "p", "test": f"p: q{q}", "ok": True, "latency": 1000, "tokens": 10,
                     "truncated": False, "gen_tps": 20.0, "prompt_tps": None, "repeat": r, "score": 1.0}
                    for m, reps in (("once", 1), ("thrice", 3)) for q in range(2) for r in range(reps)]
            rows += [dict(rows[-1], test="p: q2", repeat=0)]   # one more question, answered once
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 40)) as pilot:
                    await pilot.pause()
                    app.push_screen(ResultsScreen())
                    await pilot.pause(0.5)
                    s = app.screen
                    s.rows, s.partial_rows, s.superseded = rows, [], set()
                    s.query_one(TabbedContent).active = "tab-per-question"
                    await pilot.pause(0.3)
                    s.fill_per_question()
                    await pilot.pause(0.3)
                    pq = s.query_one("#per-question", DataTable)
                    heads = [c.label for c in pq.ordered_columns][len(s.PQ_FIXED):]
                    print([h.plain for h in heads], [str(h.spans[0].style) for h in heads])
                    app.result_sorts["per-question"] = ("thrice ×1-3", True)   # as a click on its name does
                    s.sort_table(pq)
                    head = pq.ordered_columns[-1].label
                    print(head.plain, str(head.spans[0].style))
                    t = s.query_one("#pq-summary", DataTable)
                    print([t.get_row_at(i)[0] for i in range(t.row_count)])
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
        self.assertEqual(out.stdout.strip().splitlines(), [
            "['once ×1', 'thrice ×1-3'] ['yellow', 'dim']",   # over the questions shown
            "thrice ×1-3 ▼ dim",                               # sorting keeps the ×n's colour
            "['once [yellow]×1[/]', 'thrice [dim]×3[/]']",     # Comparison: only the questions both answered
        ], out.stderr[-2000:])

    def test_pass_rate_counts_every_answer(self):
        from tuieval import compare
        row = {"suite": "p", "latency": 1000, "tokens": 10, "truncated": False, "gen_tps": 20.0, "prompt_tps": None}
        oks = {"a": {"q0": [True, True], "q1": [True, False], "q2": [False, False, False, True]},   # ×2, ×2, ×4
               "b": {"q0": [True], "q1": [False], "q2": [False]},
               "c": {"q0": [False], "q1": [False], "q2": [False]}}
        rows = [dict(row, model=m, test=f"p: {q}", ok=ok, repeat=r)
                for m, qs in oks.items() for q, v in qs.items() for r, ok in enumerate(v)]
        out = {r["model"]: r for r in compare.compare_models(compare.per_question(rows), list(oks))}
        self.assertEqual(out["a"]["passed"], 1)                            # strict: right on every repeat
        self.assertAlmostEqual(out["a"]["pass_rate"], (1 + 0.5 + 0.25) / 3)   # each question weighs the same
        self.assertAlmostEqual(out["b"]["pass_rate"], 1 / 3)               # ×1: the same as passed / questions
        self.assertEqual(out["c"]["pass_rate"], 0)

    def test_comparison_shows_pass_rate(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        code = textwrap.dedent("""
            import asyncio
            from rich.text import Text
            from tuieval import compare
            from tuieval.tui import EvalsApp, ResultsScreen
            from textual.widgets import DataTable, TabbedContent
            oks = {"steady": [[True, True], [True, True]], "shaky": [[True, True], [True, False]]}
            rows = [{"model": m, "suite": "p", "test": f"p: q{q}", "ok": ok, "latency": 1000, "tokens": 10,
                     "truncated": False, "gen_tps": 20.0, "prompt_tps": None, "repeat": r}
                    for m, qs in oks.items() for q, v in enumerate(qs) for r, ok in enumerate(v)]
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 40)) as pilot:
                    await pilot.pause()
                    app.push_screen(ResultsScreen())
                    await pilot.pause(0.5)
                    app.screen.query_one(TabbedContent).active = "tab-per-question"
                    await pilot.pause(0.3)
                    app.screen.fill_pq_summary(compare.per_question(rows), list(oks))
                    await pilot.pause(0.3)
                    t = app.screen.query_one("#pq-summary", DataTable)
                    i = [str(c.label) for c in t.ordered_columns].index("Pass rate")
                    print(str(t.ordered_columns[i - 1].label), [t.get_row_at(n)[i] for n in range(t.row_count)])
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60)
        # right after Passed; the best in bold green
        self.assertEqual(out.stdout.strip(), "Passed ['[bold green]100%[/bold green]', '75%']", out.stderr[-2000:])

    def test_results_open_on_overview(self):
        tuieval(self.ws, "add", "my-model", "--server", "local")
        code = textwrap.dedent("""
            import asyncio
            from tuieval.tui import EvalsApp
            from textual.widgets import TabbedContent, TabPane
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(140, 40)) as pilot:
                    await pilot.pause()
                    await pilot.press("r")
                    await pilot.pause()
                    tc = app.screen.query_one(TabbedContent)
                    tabs = " | ".join(str(tc.get_tab(p.id).label) for p in tc.query(TabPane))
                    print(type(app.screen).__name__, tc.active, "|", tabs)
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""), timeout=60).stdout.strip()
        self.assertEqual(out, "ResultsScreen tab-overview | Overview | Leaderboard | Insights | Readiness | Per question | Failures")

    def test_stream_follows_only_at_the_bottom(self):
        code = textwrap.dedent("""
            import asyncio
            from textual.app import App
            from tuieval.tui import StreamView
            class A(App):
                def compose(self):
                    yield StreamView()
            async def go():
                app = A()
                async with app.run_test(size=(60, 12)) as pilot:
                    s = app.query_one(StreamView)
                    for i in range(100):
                        s.append(f"line {i}\\n")
                    await pilot.pause()
                    s.scroll_to(y=20, animate=False)
                    await pilot.pause()
                    for i in range(100):
                        s.append("more\\n")
                        await pilot.pause()
                    held = s.scroll_y
                    s.scroll_end(animate=False)
                    await pilot.pause()
                    s.append("last\\n")
                    await pilot.pause()
                    following = s.scroll_y == s.max_scroll_y
                    s.MAX_CHARS = len(s.text) + 100        # the next text trims the oldest
                    s.scroll_to(y=s.max_scroll_y - 30, animate=False)
                    await pilot.pause()
                    top = s.document.get_line(s.scroll_y)
                    s.append("x\\n" * 60)
                    await pilot.pause()
                    await pilot.pause()
                    print(held, following, s.text.startswith("…"), s.document.get_line(s.scroll_y) == top)
            asyncio.run(go())
        """)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip()
        self.assertEqual(out, "20 True True True")   # scrolled up stays put, also through a trim; bottom follows

    def test_doctor(self):
        tuieval(self.ws, "add", "mock", "--server", "local", "--label", "wanted")
        p = tuieval(self.ws, "doctor", check=False, ports=self.port)
        self.assertEqual(p.returncode, 1)
        self.assertIn("✗ local: nothing answers at", p.stdout)
        mock = Mock(os.path.join(self.ws, "packs"), "oracle", port=self.port)   # a server on a detected port
        try:
            out = tuieval(self.ws, "doctor", check=False, ports=self.port).stdout
            self.assertIn(f"run `tuieval add` to add the models of the one running at http://127.0.0.1:{self.port}", out)
            text = read(os.path.join(self.ws, "models.toml"))
            write(os.path.join(self.ws, "models.toml"),
                  re.sub(r'(\[servers\.local\]\nurl = )"[^"]+"', rf'\1"http://127.0.0.1:{self.port}"', text))
            p = tuieval(self.ws, "doctor", check=False, ports=self.port)
        finally:
            mock.stop()
        self.assertIn("✓ local: http://127.0.0.1", p.stdout)
        self.assertIn("✓ wanted (local): served", p.stdout)
        self.assertIn("Ready", p.stdout)


class Detect(unittest.TestCase):
    """Models on servers already running are found: tuieval add, and the guided tuieval init."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.port = free_port()
        empty = os.path.join(self.tmp.name, "nopacks")
        os.makedirs(empty)
        self.mock = Mock(empty, "fixed", port=self.port)    # lists one model, "mock"

    def tearDown(self):
        self.mock.stop()
        self.tmp.cleanup()

    def test_add_finds_the_server_that_has_the_model(self):
        ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", ws)
        out = tuieval(ws, "add", "mock", ports=self.port).stdout
        self.assertIn(f"found mock on the server at http://127.0.0.1:{self.port}", out)
        text = read(os.path.join(ws, "models.toml"))
        self.assertIn(f'[servers.local-{self.port}]\nurl = "http://127.0.0.1:{self.port}"', text)
        self.assertIn(f'server = "local-{self.port}"', text)
        out = tuieval(ws, "add", ports=self.port).stdout                  # nothing new to add
        self.assertIn("already added", out)

    def test_add_without_a_model_lists_and_adds(self):
        ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", ws)
        out = tuieval(ws, "add", "--yes", ports=self.port).stdout
        self.assertIn("1) mock", out)
        self.assertIn("added mock", out)
        out = tuieval(ws, "add", ports=free_port()).stdout                 # nothing running
        self.assertIn("No model server is running", out)
        self.assertIn("tuieval add ~/path/to/model.gguf", out)

    def test_guided_init_reaches_a_first_result(self):
        ws = os.path.join(self.tmp.name, "ws")
        out = tuieval(self.tmp.name, "init", ws, "--yes", ports=self.port).stdout
        self.assertIn("added mock", out)
        self.assertIn("created packs/starter/", out)
        self.assertTrue(os.path.isfile(os.path.join(ws, "results", "smoke", "mock", "starter.json")), out)
        self.assertIn("Next:", out)


class FirstPack(unittest.TestCase):
    """Ways to a first pack without writing YAML by hand: a spreadsheet, a drafting prompt, prompt files."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def test_from_csv(self):
        csv_path = os.path.join(self.tmp.name, "q.csv")
        write(csv_path, 'Question,Answer,Difficulty,Wrong\n"What is 15% of 80?",12,easy,1200|5.33\n'
                        'Capital of Peru?,Lima,easy,Cusco\nRevenue in Q3?,NOT_AVAILABLE,hard,\n')
        out = tuieval(self.ws, "new-pack", "quiz", "--from", csv_path).stdout
        self.assertIn("3 tests from", out)
        self.assertIn(" ok", tuieval(self.ws, "selftest", "quiz").stdout)     # gate fitted to 3 tests
        write(csv_path, "prompt_text,result\nhi,1\n")
        p = tuieval(self.ws, "new-pack", "bad", "--from", csv_path, check=False)
        self.assertIn("needs a question column", p.stderr)

    def test_about_writes_a_drafting_prompt(self):
        out = tuieval(self.ws, "new-pack", "support", "--grader", "reply", "--about", "refunds at a shoe store").stdout
        self.assertIn("DRAFT-PROMPT.md", out)
        text = read(os.path.join(self.ws, "packs", "support", "DRAFT-PROMPT.md"))
        self.assertIn("Topic: refunds at a shoe store", text)
        self.assertIn("must_include", text)                    # the grader's rules and example format
        self.assertIn(" ok", tuieval(self.ws, "selftest", "support").stdout)   # the .md isn't read as tests

    def test_input_file(self):
        from tuieval import packs
        d = os.path.join(self.ws, "packs", "files")
        os.makedirs(os.path.join(d, "prompts"))
        write(os.path.join(d, "prompts", "a.txt"), "What is 2 + 2?\n")
        write(os.path.join(d, "pack.toml"), 'label = "Files"\n')
        write(os.path.join(d, "tests.yaml"), "- {id: a, input_file: prompts/a.txt, expected: 4}\n")
        p = packs.load_pack(d)
        self.assertEqual(p.tests[0]["input"], "What is 2 + 2?")
        before = p.fingerprint
        write(os.path.join(d, "prompts", "a.txt"), "What is 3 + 3?\n")
        self.assertNotEqual(packs.load_pack(d).fingerprint, before)    # editing the file reruns the pack
        write(os.path.join(d, "tests.yaml"), "- {id: a, input_file: ../../models.toml, expected: 4}\n")
        with self.assertRaises(packs.PackError):
            packs.load_pack(d)

    def test_selftest_says_how_to_fix(self):
        tuieval(self.ws, "new-pack", "p")
        path = os.path.join(self.ws, "packs", "p", "tests.yaml")
        write(path, read(path).replace("expected: 12", "expected: 13", 1))
        out = tuieval(self.ws, "selftest", "p", check=False).stdout
        self.assertIn("reference answer fails", out)
        self.assertIn("→ fix the expected answer", out)


class PackMaxTokens(unittest.TestCase):
    """A pack's own max_tokens: sent with its requests, part of its fingerprint only, and packs that
    can't fit it (context, a hosted endpoint's output limit) are skipped."""
    LONG = " ".join(["word"] * 40) + "\nANSWER: 7"     # ~42 tokens at the mock's one token per word

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        for name, extra in (("short", "max_tokens = 20\n"), ("roomy", "max_tokens = 100\n"), ("plain", "")):
            self.pack(name, extra)

    def tearDown(self):
        self.tmp.cleanup()

    def pack(self, name, extra):
        d = os.path.join(self.ws, "packs", name)
        os.makedirs(d, exist_ok=True)
        write(os.path.join(d, "pack.toml"), f'label = "{name}"\n{extra}[gate]\nmin_accuracy = 0.1\n')
        write(os.path.join(d, "tests.yaml"), f"- id: q\n  input: {name} question\n  expected: 7\n"
                                             f"  difficulty: easy\n  reference: {json.dumps(self.LONG)}\n")

    def engine(self, code):
        return subprocess.run([sys.executable, "-c", "from tuieval import engine, packs; e = engine.Engine(); " + code],
                              capture_output=True, text=True, env=dict(os.environ, TUIEVAL_HOME=self.ws))

    def result(self, label, pack):
        path = os.path.join(self.ws, "results", label, f"{pack}.json")
        return json.loads(read(path)) if os.path.isfile(path) else None

    def test_load_and_fingerprint(self):
        from tuieval import packs
        d = os.path.join(self.ws, "packs", "plain")
        before = packs.load_pack(d)
        self.assertEqual(before.max_tokens, 0)
        self.pack("plain", "")    # rewritten unchanged: same fingerprint as before the feature
        self.assertEqual(packs.load_pack(d).fingerprint, before.fingerprint)
        self.pack("plain", "max_tokens = 4096\n")
        p = packs.load_pack(d)
        self.assertEqual(p.max_tokens, 4096)
        self.assertNotEqual(p.fingerprint, before.fingerprint)
        self.pack("plain", "max_tokens = 8192\n")
        self.assertNotEqual(packs.load_pack(d).fingerprint, p.fingerprint)
        for bad in ("0", "-5", '"lots"', "1.5", "true"):
            self.pack("plain", f"max_tokens = {bad}\n")
            with self.assertRaises(packs.PackError, msg=bad):
                packs.load_pack(d)
        self.assertIn("max_tokens must be", tuieval(self.ws, "selftest", check=False).stdout)

    def test_requests_use_the_packs_budget(self):
        mock = Mock(os.path.join(self.ws, "packs"), "oracle")
        try:
            with open(os.path.join(self.ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{mock.port}"\n')
            tuieval(self.ws, "add", "mock", "--server", "m", "--label", "m")
            tuieval(self.ws, "run", "--tier", "certify")
            res = {p: self.result("m", p) for p in ("short", "roomy", "plain")}
            self.assertEqual(res["short"]["results"][0]["finish"], "length")   # 42 tokens > 20
            self.assertIn("TRUNCATED", res["short"]["results"][0]["reason"])
            self.assertTrue(res["roomy"]["results"][0]["pass"])
            self.assertTrue(res["plain"]["results"][0]["pass"])               # [sampling] max_tokens
            self.assertEqual(res["short"]["pack"]["max_tokens"], 20)
            self.assertNotIn("max_tokens", res["plain"]["pack"])
            self.assertEqual(res["short"]["settings"], res["plain"]["settings"])   # model settings untouched

            # changing one pack's budget makes only that pack's results outdated
            self.pack("short", "max_tokens = 50\n")
            out = self.engine("print(e.result_status('m', 'short')); print(e.result_status('m', 'plain'))").stdout
            self.assertEqual(out.splitlines(), ["outdated: questions changed", "certified"])
            tuieval(self.ws, "run", "--tier", "certify")
            self.assertTrue(self.result("m", "short")["results"][0]["pass"])
        finally:
            mock.stop()

    def test_skipped_when_the_context_is_too_small(self):
        self.pack("short", "max_tokens = 16000\n")
        mock = Mock(os.path.join(self.ws, "packs"), "oracle")
        try:
            with open(os.path.join(self.ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{mock.port}"\n'
                        '\n[[models]]\nlabel = "small"\nserver = "m"\nmodel = "mock"\nmax_context = 8192\n')
            out = tuieval(self.ws, "run", "--tier", "certify").stdout
        finally:
            mock.stop()
        self.assertIsNone(self.result("small", "short"))
        self.assertIn("needs ~15k context", out)
        self.assertIsNotNone(self.result("small", "plain"))

    def test_skipped_when_the_endpoint_allows_fewer_output_tokens(self):
        mock = Mock(os.path.join(self.ws, "packs"), "oracle", None, 0.0, "--max-output", "50")
        try:
            with open(os.path.join(self.ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.hosted]\nurl = "http://127.0.0.1:{mock.port}/v1"\npin_endpoint = true\n'
                        '\n[[models]]\nlabel = "h"\nserver = "hosted"\nmodel = "mock"\n')
            out = tuieval(self.ws, "run", "--tier", "certify").stdout
        finally:
            mock.stop()
        self.assertIsNone(self.result("h", "roomy"))
        self.assertIn("needs 100 output tokens, endpoint allows 50", out)
        self.assertIsNotNone(self.result("h", "short"))
        self.assertIsNotNone(self.result("h", "plain"))


def fake_gguf(path, embedding=5120, size=0, kv_heads=4, extra=()):
    """A GGUF header with just the keys machines.read_gguf reads, padded to size bytes. kv_heads: a
    number, or one per layer (a list, as some GGUFs store it). extra: more (key, type, value) pairs
    (type 8 a string, 7 a bool, 4 a uint32, "bools" an array of bools). A key in extra replaces the
    default one of that name."""
    import struct
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()  # noqa: E731
    kv = [("general.architecture", 8, "qwen35"), ("qwen35.block_count", 4, 64),
          ("qwen35.embedding_length", 4, embedding), ("qwen35.attention.head_count", 4, 24),
          ("qwen35.attention.head_count_kv", 9 if isinstance(kv_heads, list) else 4, kv_heads),
          ("qwen35.attention.key_length", 4, 256),
          ("qwen35.full_attention_interval", 4, 4), ("qwen35.nextn_predict_layers", 4, 1)]
    kv = [k for k in kv if k[0] not in {e[0] for e in extra}] + list(extra)
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv))
    for key, t, v in kv:
        if t == "bools":
            out += s(key) + struct.pack("<IIQ", 9, 7, len(v)) + b"".join(struct.pack("<?", x) for x in v)
            continue
        out += s(key) + struct.pack("<I", t)
        if t == 8:
            out += s(v)
        elif t == 9:   # an array of uint32
            out += struct.pack("<IQ", 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
        elif t == 7:
            out += struct.pack("<?", v)
        else:
            out += struct.pack("<I", v)
    with open(path, "wb") as f:
        f.write(out + b"\0" * max(0, size - len(out)))


class OverBudget(unittest.TestCase):
    """Answers that used more tokens than the max_tokens sent (a provider that didn't stop them) are
    marked when results are read: flagged, or failed with [defaults] over_budget = "fail"."""

    def setUp(self):
        from tuieval import packs
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        d = os.path.join(self.ws, "packs", "p")
        os.makedirs(d)
        write(os.path.join(d, "pack.toml"), 'label = "p"\nmax_tokens = 100\n[gate]\nmin_accuracy = 0.5\n')
        write(os.path.join(d, "tests.yaml"), "".join(f"- id: q{i}\n  input: q{i}\n  expected: 7\n" for i in range(4)))
        rec = lambda i, ok, toks, **kw: {"test": f"q{i}", "description": f"q{i}", "pass": ok, "score": float(ok),
                                         "reason": "ok" if ok else "wrong", "finish": "stop", "repeat": 0,
                                         "completion_tokens": toks, **kw}
        self.path = os.path.join(self.ws, "results", "m", "p.json")
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            json.dump({"format": "evals/1", "model": {"label": "m"},
                       "pack": {"name": "p", "fingerprint": packs.load_pack(d).fingerprint, "max_tokens": 100},
                       "run": {}, "settings": {"max_tokens": 16384},
                       "results": [rec(0, True, 150),                              # past the pack's 100: over
                                   rec(1, True, 90),
                                   rec(2, False, 100, finish="length"),            # cut off: truncated, not over
                                   rec(3, True, 500, tokens_estimated=True)]}, f)  # an estimate: never flagged

    def tearDown(self):
        self.tmp.cleanup()

    def set_mode(self, mode):
        path = os.path.join(self.ws, "models.toml")
        write(path, read(path).replace("[defaults]\n", f'[defaults]\nover_budget = "{mode}"\n', 1))

    def test_flag_marks_copies_and_shows_counts(self):
        from tuieval import compare, engine, pta
        e = engine.Engine(root=self.ws)
        recs = e.records("m", "p")
        self.assertEqual([r.get("over_budget") for r in recs], [100, None, None, None])
        self.assertEqual([r["pass"] for r in recs], [True, True, False, True])
        self.assertNotIn("over_budget", e._result(self.path)["results"][0])   # what a rerun writes back stays as stored
        self.assertNotIn("over_budget", read(self.path))
        rows, _ = compare.load([self.path])
        self.assertEqual([r["over_budget"] for r in rows], [100, None, None, None])
        cell = compare.per_question(rows)[0]["cells"]["m"]
        self.assertEqual((cell["over"], cell["passed"]), (1, 1))
        header, table = pta.table(pta.index(rows))
        self.assertEqual(table[0][header.index("over budget")], "1/4")
        self.assertIn("(1 over budget)", "\n".join(pta.bars(pta.index(rows), markup=False)))
        self.assertIn("over budget", compare.scorecard(rows)[0])

    def test_fail_mode_fails_them(self):
        from tuieval import compare, engine
        self.set_mode("fail")   # records() is what verdicts are computed from
        e = engine.Engine(root=self.ws)
        recs = e.records("m", "p")
        self.assertEqual([r["pass"] for r in recs], [False, True, False, True])
        self.assertTrue(recs[0]["reason"].startswith("OVER BUDGET: 150 tokens, over the 100 limit sent; ok"))
        rows, _ = compare.load([self.path])
        self.assertEqual([r["ok"] for r in rows], [False, True, False, True])
        self.assertIn('"pass": true', read(self.path))                       # the stored grade is unchanged

    def test_partials_and_bad_setting(self):
        from tuieval import compare, engine
        part = os.path.join(self.ws, "results", "m", "q.json.partial.jsonl")
        with open(part, "w") as f:
            f.write(json.dumps({"pack_fingerprint": "x", "max_tokens": 50, "settings": {"sampling": {"max_tokens": 999}}}) + "\n")
            f.write(json.dumps({"test": "a", "description": "a", "pass": True, "score": 1.0, "reason": "ok",
                                "finish": "stop", "completion_tokens": 60}) + "\n")
        self.assertEqual([r["over_budget"] for r in compare.load_partials(os.path.join(self.ws, "results"))], [50])
        self.set_mode("sometimes")
        with self.assertRaisesRegex(engine.ConfigError, "over_budget must be one of"):
            engine.Engine(root=self.ws)


class FitCheck(unittest.TestCase):
    def test_default_follows_the_ctx_placeholder(self):
        from tuieval import engine
        self.assertTrue(engine.fit_check({"cmd": ["llama-server", "-c", "{ctx}"]}))
        self.assertFalse(engine.fit_check({"cmd": ["other-server", "--model", "{model}"]}))
        self.assertFalse(engine.fit_check({"url": "http://x"}))
        self.assertTrue(engine.fit_check({"cmd": ["other"], "fit_check": True}))
        self.assertFalse(engine.fit_check({"cmd": ["llama", "-c", "{ctx}"], "fit_check": False}))

    def test_own_memory_servers_keep_their_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            fake_gguf(os.path.join(tmp, "m.gguf"), size=1000)
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write(f'\n[servers.own]\ncmd = ["own-server", "--model", "{{model}}"]\nport = 18500\nmodel_is_path = true\n'
                        f'\n[[models]]\nlabel = "sized"\nserver = "llama"\nmodel = "{tmp}/m.gguf"\n'
                        f'\n[[models]]\nlabel = "own"\nserver = "own"\nmodel = "{tmp}/m.gguf"\nmax_context = 131072\n')
            code = ("from tuieval import engine; e = engine.Engine(); "
                    "print(e.serving(e.model('own')).ctx, e.serving(e.model('sized')).fit_note != '')")
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 env=dict(os.environ, TUIEVAL_HOME=ws)).stdout.split()
            self.assertEqual(out, ["131072", "True"])   # own server: its max_context; llama: fit-checked


class DraftFiles(unittest.TestCase):
    """A model's `draft` file: tune options that take it ({draft}, {draft_<kind>}) are offered only
    to models whose file exists and, for a kind, has the kind's GGUF metadata."""
    SERVER = """
[servers.d]
cmd = ["srv", "-m", "{model}", "-c", "{ctx}"]
port = 18600
model_is_path = true
[servers.d.drafts]
block = {"general.architecture" = "qwen35", "qwen35.block" = true}
head = {"general.architecture" = "qwen35", "qwen35.block" = false}
[servers.d.tune]
spec = [[], ["--spec", "block", "-md", "{draft_block}"], ["--spec", "head", "-md", "{draft_head}"],
        ["--spec", "any", "-md", "{draft}"]]
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = self.tmp.name
        self.ws = os.path.join(d, "ws")
        tuieval(d, "init", self.ws)
        fake_gguf(f"{d}/m.gguf", size=1000)
        fake_gguf(f"{d}/block.gguf", size=500, extra=[("qwen35.block", 7, True)])
        fake_gguf(f"{d}/head.gguf", size=500)   # no "block" key: counts as false
        with open(f"{d}/junk.gguf", "w") as f:
            f.write("not a GGUF")
        models = "".join(f'\n[[models]]\nlabel = "{label}"\nserver = "d"\nmodel = "{d}/m.gguf"\n{draft}'
                         for label, draft in (("plain", ""), ("block", f'draft = "{d}/block.gguf"\n'),
                                              ("head", f'draft = "{d}/head.gguf"\n'),
                                              ("junk", f'draft = "{d}/junk.gguf"\n'),
                                              ("missing", f'draft = "{d}/gone.gguf"\n')))
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(self.SERVER + models)

    def run_code(self, code):
        p = subprocess.run([sys.executable, "-c", "import json; from tuieval import engine, tune, profiles; "
                            "e = engine.Engine(); " + code], capture_output=True, text=True,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws))
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_options_follow_the_draft_file(self):
        out = self.run_code("print(json.dumps({l: tune.knobs(e, e.model(l)).get('spec') for l in "
                            "('plain', 'block', 'head', 'junk', 'missing')}))")
        block, head, any_ = (["--spec", "block", "-md", "{draft_block}"], ["--spec", "head", "-md", "{draft_head}"],
                             ["--spec", "any", "-md", "{draft}"])
        self.assertEqual(out["plain"], [[]])
        self.assertEqual(out["block"], [[], block, any_])
        self.assertEqual(out["head"], [[], head, any_])
        self.assertEqual(out["junk"], [[], any_])      # not a GGUF: no kind
        self.assertEqual(out["missing"], [[]])

    def test_the_path_is_filled_in_when_the_server_starts(self):
        out = self.run_code("m = e.model('block'); "
                            "print(json.dumps(e.server_command(m, perf_args=['-md', '{draft_block}'])[0]))")
        self.assertEqual(out[-2:], ["-md", f"{self.tmp.name}/block.gguf"])

    def test_draft_file_is_not_part_of_the_fingerprint(self):
        out = self.run_code("a, b = (e.serving(e.model(l)) for l in ('plain', 'block')); "
                            "print(json.dumps([a.identity == b.identity, "
                            "list(a.drafts), list(b.drafts)]))")
        self.assertEqual(out, [True, [], ["draft", "draft_block"]])

    def test_a_profile_whose_draft_file_is_gone_falls_back_to_the_defaults(self):
        code = ("mc = e.machine().id; "
                "[profiles.save(mc, l, {'choices': {'spec': 1}, 'args': ['--spec', 'block', '-md', '{draft_block}'], "
                "'measured': {}, 'meta': {}}, e.tuning_dir) for l in ('block', 'head')]; "
                "a, b = (e.serving(e.model(l)) for l in ('block', 'head')); "
                "print(json.dumps([a.perf_args, a.perf_source, b.perf_args, b.perf_source]))")
        args, source, other_args, other_source = self.run_code(code)
        self.assertEqual((args, source), (["--spec", "block", "-md", "{draft_block}"], "tuned"))
        self.assertEqual(other_args, [])
        self.assertIn("outdated: the drafter file", other_source)

    def test_config_errors(self):
        from tuieval import engine
        path = os.path.join(self.ws, "models.toml")
        with open(path) as f:
            base = f.read()
        for change, error in ((('spec = [[],', 'spec = [["-md", "{draft}"], [],'), "the first option is the default"),
                              (('{draft_head}', '{draft_other}'), "no such kind"),
                              (('block = {', 'Block = {'), "must be lowercase")):
            with open(path, "w") as f:
                f.write(base.replace(*change))
            with self.assertRaisesRegex(engine.ConfigError, error):
                engine.load_config(path)


class WarmTune(unittest.TestCase):
    """tune.tune starting from a tuned model of the same family, on a fake engine whose speed is a
    function of the flags."""
    KNOBS = {"threads": [["-t", "8"], ["-t", "6"]], "ubatch": [["-ub", "512"], ["-ub", "256"], ["-ub", "1024"]],
             "spec": [[], ["--spec-type", "ngram"], ["--spec-type", "draft-mtp"]]}

    def setUp(self):
        import contextlib
        import types
        from tuieval import profiles, tune
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        fake_gguf(f"{d}/new.gguf", size=1000)
        fake_gguf(f"{d}/sib.gguf", size=1100)
        fake_gguf(f"{d}/other.gguf", embedding=4096, size=1000)
        machine = types.SimpleNamespace(id="mac", summary="a Mac", discrete=False)
        eng = types.SimpleNamespace(
            cfg={"servers": {"llama": {"cmd": ["llama"], "tune": self.KNOBS}},
                 "models": [{"label": n, "server": "llama", "model": f"{d}/{n}.gguf"}
                            for n in ("new", "sib", "other")],
                 "defaults": {"request_timeout_ms": 1000}},
            tuning_dir=f"{d}/tuning", root=d, _serving={}, starts=[])
        eng.model = lambda label: {**next(m for m in eng.cfg["models"] if m["label"] == label), "served_name": label}
        eng.serving = lambda m: types.SimpleNamespace(fits=True, ctx=8192, machine=machine, mtp_layers=1, drafts=(),
                                                      identity={"model_bytes": 1000})
        eng.knob_values = lambda mc: {}
        eng.machine = lambda: machine
        eng.server_version = lambda m: "v1"
        eng.gpu_residency_gb = lambda: 24

        @contextlib.contextmanager
        def serve(m, perf_args, log_name):
            eng.starts.append(list(perf_args))
            yield "http://x", {"load_s": 1, "facts": {}}
        eng.serve = serve

        def measure(eng_, m, url, work, *a, **k):
            args = eng.starts[-1]
            fast = {"6": 1, "256": 1, "draft-mtp": 3}
            return tune.Measure(total_s=10 - sum(v for k, v in fast.items() if k in args), texts=["same"])
        self.orig = tune.measure
        tune.measure = measure
        from tuieval import machines
        self.pressure = lambda args: 1   # macOS memory pressure per start's flags: normal
        orig_pressure = machines.memory_pressure_level
        machines.memory_pressure_level = lambda: self.pressure(eng.starts[-1] if eng.starts else [])
        self.addCleanup(setattr, machines, "memory_pressure_level", orig_pressure)
        self.eng, self.tune, self.profiles = eng, tune, profiles
        for label, args in (("sib", ["-t", "6", "-ub", "256", "--spec-type", "draft-mtp"]),
                            ("other", ["-t", "8"])):
            profiles.save("mac", label, {"args": args, "meta": {"method": "seeded", "server_version": "v1"}},
                          eng.tuning_dir)

    def tearDown(self):
        self.tune.measure = self.orig
        self.tmp.cleanup()

    def _swap(self, at_load_mb, while_serving_mb):
        """Fake macOS swap counter: each server start swaps at_load_mb while loading and
        while_serving_mb(args) during the work (args: that start's flags)."""
        from tuieval import machines
        state = {"n": 0, "total": 0}

        def swapped_out_bytes():
            step = state["n"] % 3          # 0: before the start, 1: loaded, 2: after the work
            mb = {0: 0, 1: at_load_mb, 2: while_serving_mb(self.eng.starts[-1]) if step == 2 else 0}[step]
            state["total"] += mb * 2**20
            state["n"] += 1
            return state["total"]
        orig = machines.swapped_out_bytes
        machines.swapped_out_bytes = swapped_out_bytes
        self.addCleanup(setattr, machines, "swapped_out_bytes", orig)

    def test_swapping_while_loading_is_only_noted(self):
        self._swap(at_load_mb=900, while_serving_mb=lambda args: 0)
        p = self.tune.tune(self.eng, "new", use_bench=False)
        self.assertEqual(p["measured"]["server_load_swapped_mb"], 900)
        self.assertEqual(p["meta"]["warnings"], [])

    def test_swapping_every_candidate_shares_is_a_warning(self):
        self._swap(at_load_mb=0, while_serving_mb=lambda args: 800)
        p = self.tune.tune(self.eng, "new", use_bench=False)
        self.assertEqual(p["args"], ["-t", "6", "-ub", "256", "--spec-type", "draft-mtp"])   # tuned as usual
        self.assertIn("800 MB", p["meta"]["warnings"][0])

    def test_a_flag_that_costs_memory_still_wins_with_a_warning(self):
        # -ub 256 is the fastest micro-batch here, and costs 600 MB of swap the defaults don't
        self._swap(at_load_mb=0, while_serving_mb=lambda args: 600 if "256" in args else 100)
        p = self.tune.tune(self.eng, "new", use_bench=False, warm=False)
        self.assertIn("256", p["args"])
        self.assertTrue(any("~500 MB more" in w for w in p["meta"]["warnings"]))

    def test_swap_limit_rules_out_flags_that_cost_memory(self):
        self.eng.cfg["tune"] = {"swap_limit_mb": 256}
        self._swap(at_load_mb=0, while_serving_mb=lambda args: 600 if "256" in args else 100)
        p = self.tune.tune(self.eng, "new", use_bench=False, warm=False)
        self.assertNotIn("256", p["args"])
        self.assertTrue(any("over swap_limit_mb = 256" in n for n in p["meta"]["notes"]))

    def test_critical_memory_pressure_rejects_a_flag(self):
        self.pressure = lambda args: 4 if "draft-mtp" in args else 1
        p = self.tune.tune(self.eng, "new", use_bench=False, warm=False)
        self.assertNotIn("draft-mtp", p["args"])
        self.assertTrue(any("memory pressure turned critical" in n for n in p["meta"]["notes"]))

    def test_projected_time_scores_full_length_answers(self):
        # 10 s for 128 tokens at 16 tok/s: 2 s reading the prompt + 8 s generating
        res = {"error": None, "total_s": 10.0, "ttft_s": 2.0, "reasoning": "", "answer": "x",
               "usage": {"completion_tokens": 128, "prompt_tokens": 50},
               "timings": {"predicted_per_second": 16.0, "prompt_per_second": 25.0}}
        self.eng.cfg["sampling"] = {"temperature": 0}
        self.eng._check = lambda: None
        orig = self.tune._request
        self.tune._request = lambda *a, **k: dict(res)
        self.addCleanup(setattr, self.tune, "_request", orig)
        out = self.tune._measure_once(self.eng, self.eng.model("new"), "http://x", [("p", [])], 128,
                                      lambda *a, **k: None, 60, answer_tokens=1024)
        self.assertEqual((out.total_s, out.projected_s), (10.0, 66.0))   # 2 s + 1024 / 16
        self.assertEqual(out.score("projected"), 66.0)
        self.assertEqual(out.score("total"), 10.0)

    def test_server_refusing_ignore_eos_is_asked_without_it(self):
        sent = []

        def server(eng, base_url, body, *a):   # refuses unknown fields, like a strict server
            sent.append(dict(body))
            if "ignore_eos" in body:
                return {"error": 'server returned HTTP 400: {"error":{"message":"unsupported request field: '
                                 'ignore_eos"}}', "answer": "", "reasoning": ""}
            return {"error": None, "answer": "ok", "reasoning": ""}
        orig = self.tune._stream_request
        self.tune._stream_request = server
        self.addCleanup(setattr, self.tune, "_stream_request", orig)
        body = {"model": "new", "messages": [], "ignore_eos": True}
        res = self.tune._request(self.eng, "http://x", body, "p", lambda *a, **k: None, 60)
        self.assertIsNone(res["error"])
        self.assertEqual(["ignore_eos" in b for b in sent], [True, False])   # retried without it
        self.tune._request(self.eng, "http://x", body, "p", lambda *a, **k: None, 60)
        self.assertEqual(len(sent), 3)   # later requests leave it out at once
        self.assertNotIn("ignore_eos", sent[-1])
        self.assertIn(("http://x", "new"), self.tune.no_ignore_eos(self.eng))

    def test_other_request_errors_are_not_retried(self):
        sent = []
        orig = self.tune._stream_request
        self.tune._stream_request = lambda eng, url, body, *a: sent.append(body) or {
            "error": "server returned HTTP 400: bad messages", "answer": "", "reasoning": ""}
        self.addCleanup(setattr, self.tune, "_stream_request", orig)
        res = self.tune._request(self.eng, "http://x", {"model": "new", "ignore_eos": True}, "p",
                                 lambda *a, **k: None, 60)
        self.assertEqual((len(sent), res["error"]), (1, "server returned HTTP 400: bad messages"))

    def test_family_ignores_the_mtp_layer(self):
        # one GGUF lists KV heads per layer, none on the MTP (last) layer; the other gives one number
        d = self.tmp.name
        per_layer = [4 if (i + 1) % 4 == 0 else 0 for i in range(63)] + [0]
        fake_gguf(f"{d}/listed.gguf", kv_heads=per_layer)
        self.assertEqual(self.tune.family(f"{d}/listed.gguf"), self.tune.family(f"{d}/new.gguf"))
        fake_gguf(f"{d}/other-shape.gguf", kv_heads=[8 if (i + 1) % 4 == 0 else 0 for i in range(64)])
        self.assertNotEqual(self.tune.family(f"{d}/other-shape.gguf"), self.tune.family(f"{d}/new.gguf"))

    def test_option_index(self):
        opts = self.KNOBS["spec"]
        self.assertEqual(self.tune.option_index(opts, ["-t", "6", "--spec-type", "draft-mtp"]), 2)
        self.assertEqual(self.tune.option_index(opts, ["-t", "6"]), 0)   # off: the empty option
        self.assertIsNone(self.tune.option_index(self.KNOBS["ubatch"], ["-ub", "64"]))

    def test_sibling_is_same_family_only(self):
        sib = self.tune.find_sibling(self.eng, self.eng.model("new"), self.KNOBS, "mac")
        self.assertEqual((sib.label, sib.choices, sib.unmapped), ("sib", {"threads": 1, "ubatch": 1, "spec": 2}, []))
        os.remove(f"{self.tmp.name}/tuning/mac/sib.toml")
        self.assertIsNone(self.tune.find_sibling(self.eng, self.eng.model("new"), self.KNOBS, "mac"))

    def test_warm_start_retries_only_weight_dependent_knobs(self):
        p = self.tune.tune(self.eng, "new", use_bench=False)
        self.assertEqual(p["args"], ["-t", "6", "-ub", "256", "--spec-type", "draft-mtp"])
        self.assertEqual(p["meta"]["warm_start"]["from"], "sib")
        self.assertEqual(p["meta"]["warm_start"]["inherited"], ["threads"])
        self.assertEqual(len(self.eng.starts), 6)   # defaults, sib's flags, 2 other ubatch, 2 other spec
        self.assertTrue(all(s[:2] == ["-t", "6"] for s in self.eng.starts[1:]))   # threads never re-tried

    def test_cold_tunes_every_knob(self):
        p = self.tune.tune(self.eng, "new", use_bench=False, warm=False)
        self.assertNotIn("warm_start", p["meta"])
        self.assertGreater(len(self.eng.starts), 6)

    def test_falls_back_when_inherited_flags_are_slower(self):
        self.profiles.save("mac", "sib", {"args": ["-t", "8", "-ub", "1024"], "meta": {"method": "tuned",
                                          "server_version": "v1"}}, self.eng.tuning_dir)
        orig = self.tune.measure
        self.tune.measure = lambda *a, **k: self.tune.Measure(
            total_s=99 if "1024" in self.eng.starts[-1] else orig(*a).total_s, texts=["same"])
        p = self.tune.tune(self.eng, "new", use_bench=False)
        self.assertNotIn("warm_start", p["meta"])
        self.assertIn("abandoned", " ".join(p["meta"]["notes"]))
        self.assertEqual(p["args"], ["-t", "6", "-ub", "256", "--spec-type", "draft-mtp"])


class ExportPi(unittest.TestCase):
    """export.plan/apply against a temporary presets file and pi models.json."""
    PRESETS = textwrap.dedent("""\
        version = 1

        [*]
        threads         = 8
        ubatch-size     = 256
        cache-reuse     = 256

        [Old]
        model = /nowhere/old.gguf
        temp  = 0.7

        # --- next section's comment ---
        [Keep]
        model = /nowhere/keep.gguf
        """)

    def setUp(self):
        import types
        from tuieval import export
        self.export = export
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        fake_gguf(f"{d}/Old.gguf")
        write(f"{d}/presets.ini", self.PRESETS)
        write(f"{d}/models.json", json.dumps({"providers": {
            "llama": {"apiKey": "SECRET", "modelOverrides": {}}}}, indent=2) + "\n")
        cfg = {"sampling": {"temperature": 1.0, "max_tokens": 16384, "enable_thinking": True},
               "servers": {"llama": {"cmd": ["llama"], "tune": {"cache_reuse": [["--cache-reuse", "256"], []]}},
                           "mlx": {"cmd": ["mlx"]}},
               "models": [{"label": "l", "server": "llama", "model": f"{d}/Old.gguf",
                           "sampling": {"presence_penalty": 1.5}},
                          {"label": "s", "server": "mlx", "model": "~/b"}],
               "export": {"pi": {"presets": f"{d}/presets.ini", "pi_models": f"{d}/models.json"}}}
        eng = types.SimpleNamespace(cfg=cfg)
        eng.model = lambda label: next(m for m in cfg["models"] if m["label"] == label)
        eng.serving = lambda m: types.SimpleNamespace(perf_source="tuned", ctx=98304)
        eng.server_command = lambda m: (["llama", "serve", "-m", m["model"], "--alias", "x", "--port", "1",
                                         "--jinja", "-t", "8", "-ub", "512", "-c", "98304", "--temp", "1.0"],
                                        None, "")
        self.eng, self.d = eng, d

    def tearDown(self):
        self.tmp.cleanup()

    def test_flags_to_keys(self):
        self.assertEqual(self.export.flags_to_keys(["-ub", "512", "--jinja", "--spec-type", "a,b"]),
                         [("ubatch-size", "512"), ("jinja", "true"), ("spec-type", "a,b")])

    def test_set_ini_section_keeps_the_next_sections_comment(self):
        new = self.export.set_ini_section(self.PRESETS, "Old", ["model = /x.gguf"])
        self.assertIn("[Old]\nmodel = /x.gguf\n\n# --- next section's comment ---\n[Keep]", new)
        self.assertNotIn("temp  = 0.7", new)
        self.assertTrue(self.export.set_ini_section(self.PRESETS, "New", ["a = 1"]).endswith("\n\n[New]\na = 1\n"))

    def test_llama_writes_only_what_differs_from_the_common_section(self):
        changes, notes = self.export.plan(self.eng, "l", model_id="Old")
        presets = next(c for c in changes if c.path.endswith("presets.ini")).new
        section = presets.split("[Old]\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual([x.split()[0] for x in section],
                         ["model", "jinja", "ubatch-size", "ctx-size", "temp", "presence-penalty"])
        self.assertIn("presence-penalty = 1.5", presets)
        self.assertNotIn("threads", presets.split("[Old]")[1])
        self.assertTrue(any("cache-reuse" in n for n in notes))   # [*] sets a knob the tuned flags left off
        self.assertTrue(any("don't exist" in n and n.endswith(": Keep") for n in notes))        # names a file that doesn't exist
        pi = json.loads(next(c for c in changes if c.path.endswith("models.json")).new)
        self.assertEqual(pi["providers"]["llama"]["modelOverrides"]["Old"]["contextWindow"], 98304)

    def test_presets_path_is_required(self):
        del self.eng.cfg["export"]["pi"]["presets"]
        with self.assertRaises(self.export.ExportError):
            self.export.plan(self.eng, "l")

    def test_only_llama_servers(self):
        with self.assertRaises(self.export.ExportError):
            self.export.plan(self.eng, "s")

    def test_diff_hides_credentials(self):
        changes, _ = self.export.plan(self.eng, "l", model_id="New")
        diff = next(c for c in changes if c.path.endswith("models.json")).diff()
        self.assertIn('"New"', diff)
        self.assertNotIn("SECRET", diff)

    def test_apply_backs_up_and_refuses_a_file_changed_since(self):
        changes, _ = self.export.plan(self.eng, "l", model_id="New")
        backups = self.export.apply(changes)
        self.assertEqual(len(backups), 2)
        self.assertIn("[New]", read(f"{self.d}/presets.ini"))
        self.assertNotIn("[New]", read(next(b for b in backups if "presets.ini" in b)))
        self.assertEqual(self.export.plan(self.eng, "l", model_id="New")[0], [])   # already exported
        changes, _ = self.export.plan(self.eng, "l", model_id="Other")
        write(f"{self.d}/presets.ini", "edited\n")
        with self.assertRaises(self.export.ExportError):
            self.export.apply(changes)

class Remove(unittest.TestCase):
    TOML = textwrap.dedent("""\
        [servers.llama]
        cmd = ["llama"]

        # first model
        [[models]]
        server = "llama"
        model = "~/a/First-Q4.gguf"

        # second model, with a long comment
        # over two lines
        [[models]]
        label = "second"
        server = "llama"
        model = "~/b.gguf"

        # trailing comment about the next section
        [servers.other]
        url = "http://x"
        """)

    def test_block_removal(self):
        from tuieval import remove
        new = remove.without_block(self.TOML, "second")
        self.assertNotIn("second", new)
        self.assertIn("# first model\n[[models]]", new)
        self.assertIn('model = "~/a/First-Q4.gguf"\n\n# trailing comment about the next section\n[servers.other]', new)
        new = remove.without_block(self.TOML, "first-q4")   # a label derived from the file name
        self.assertNotIn("First-Q4", new)
        self.assertNotIn("# first model", new)
        self.assertIsNone(remove.without_block(self.TOML, "nope"))

    def test_remove_archives_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write('\n[[models]]\nlabel = "gone"\nserver = "llama"\nmodel = "~/gone.gguf"\n')
            os.makedirs(os.path.join(ws, "results", "gone"))
            write(os.path.join(ws, "results", "gone", "x.json"), "{}")
            os.makedirs(os.path.join(ws, "tuning", "mac"))
            write(os.path.join(ws, "tuning", "mac", "machine.toml"), 'id = "mac"\nsummary = "a Mac"\n')
            write(os.path.join(ws, "tuning", "mac", "gone.toml"), 'args = []\n')
            write(os.path.join(ws, "results", "hidden.txt"), "gone\n")
            listed = tuieval(ws, "list").stdout
            self.assertIn("Hidden (1", listed)
            self.assertNotIn("gone", listed.split("Hidden")[0])
            self.assertNotEqual(tuieval(ws, "remove", "--hidden", check=False).returncode, 0)   # asks first
            tuieval(ws, "remove", "--hidden", "--yes")
            self.assertNotIn("gone", read(os.path.join(ws, "models.toml")))
            self.assertNotIn("gone", read(os.path.join(ws, "results", "hidden.txt")))
            self.assertFalse(os.path.exists(os.path.join(ws, "results", "gone")))
            self.assertFalse(os.path.exists(os.path.join(ws, "tuning", "mac", "gone.toml")))
            [kept] = os.listdir(os.path.join(ws, "removed"))
            for rel in ("results/gone/x.json", "tuning/mac/gone.toml", "models.toml-entry.txt", "models.toml.before"):
                self.assertTrue(os.path.exists(os.path.join(ws, "removed", kept, rel)), rel)



class Logs(unittest.TestCase):
    """tuieval logs: follows whichever model's server log is being written, without naming it."""

    def test_follows_the_log_being_written(self):
        from tuieval import logs
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "model-a.log"), os.path.join(d, "model-b.log")
            write(a, "a old\n")
            write(b, "".join(f"b {i}\n" for i in range(50)))
            os.utime(a, (time.time() - 60,) * 2)
            f = logs.Follower(d, lines=3)
            self.assertEqual(f.poll(), "── model-b ──\nb 47\nb 48\nb 49\n")   # the newest, its last lines
            self.assertEqual(f.poll(), "")
            with open(a, "a") as fh:
                fh.write("a new\n")                                          # the run moved on to model a
            self.assertEqual(f.poll(), "── model-a ──\na new\n")
            with open(b, "a") as fh:
                fh.write("half a li")                                          # a line still being written
            self.assertEqual(f.poll(), "")
            self.assertEqual(f.poll(), "── model-b ──\nhalf a li")             # unchanged since: shown anyway
            write(os.path.join(d, "model-c.log"), "c starts\n")              # a model that never ran before
            self.assertEqual(f.poll(), "── model-c ──\nc starts\n")
            write(a, "fresh\n")                                               # replaced: read from the start
            self.assertEqual(f.poll(), "── model-a ──\nfresh\n")
            only = logs.Follower(d, lines=1, only=b)
            self.assertEqual(only.poll(), "── model-b ──\nb 49\n")             # complete lines first
            self.assertEqual((only.poll(), only.poll()), ("", "half a li"))     # held one poll, as above
            with open(a, "a") as fh:
                fh.write("ignored\n")
            self.assertEqual(only.poll(), "")

    def test_live_answers(self):
        from tuieval import logs
        with tempfile.TemporaryDirectory() as d:
            def answer(name, done=True, age=0):
                path = os.path.join(d, name + ".txt")
                write(path, "MODEL: m\nPROMPT: the question\n\n=== REASONING ===\nthink\n\n=== ANSWER ===\n42\n"
                      + ("\n=== 10 tokens, 1.0s, finish=stop ===\n" if done else ""))
                os.utime(path, (time.time() - age,) * 2)
            answer("20260101_100000_m_pack_old", age=20)
            answer("20260101_100100_m_pack_last", age=10)
            f = logs.LiveFollower(d)
            first = f.poll()
            self.assertIn("── 20260101_100100_m_pack_last ──\n=== REASONING ===", first)   # the latest one only
            self.assertNotIn("_old", first)
            self.assertNotIn("PROMPT", first)
            answer("20260101_100200_m_pack_new", done=False)                  # still being written
            self.assertEqual(f.poll(), "")
            answer("20260101_100200_m_pack_new")
            self.assertIn("=== ANSWER ===\n42", f.poll())

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            self.assertIn("No server logs yet", tuieval(ws, "logs", "--list").stdout)
            d = os.path.join(ws, "logs", "server")
            os.makedirs(d, exist_ok=True)
            for i, name in enumerate(("coder-q4", "coder-q5", "chat")):
                write(os.path.join(d, name + ".log"), f"{name} line\n")
                os.utime(os.path.join(d, name + ".log"), (time.time() - 100 + i,) * 2)
            listed = tuieval(ws, "logs", "--list").stdout.splitlines()
            self.assertEqual([l.split()[0] for l in listed], ["chat", "coder-q5", "coder-q4"])   # newest first
            p = tuieval(ws, "logs", "coder", check=False)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("matches 2 logs", p.stderr)
            self.assertIn("No server log matches", tuieval(ws, "logs", "nothing", check=False).stderr)
            # following: the newest log, then whichever one grows; ctrl-c stops it cleanly
            proc = subprocess.Popen([sys.executable, "-m", "tuieval", "logs", "-n", "1"], stdout=subprocess.PIPE,
                                    text=True, env=dict(os.environ, TUIEVAL_HOME=ws))
            try:
                time.sleep(1.5)
                with open(os.path.join(d, "coder-q4.log"), "a") as fh:
                    fh.write("q4 server started\n")
                time.sleep(1.5)
            finally:
                proc.send_signal(__import__("signal").SIGINT)
                out, _ = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out, "── chat ──\nchat line\n── coder-q4 ──\nq4 server started\n")


class StallGuard(unittest.TestCase):
    """A server that stops sending tokens mid-answer (keep-alive comments or silence) is a server error,
    not the model's answer; keep-alives can't stretch a request past its overall timeout."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(cls.tmp.name, "packs"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ask(self, *flags, **kw):
        from tuieval import client
        mock = Mock(os.path.join(self.tmp.name, "packs"), "fixed", None, 0.0, *flags)
        try:
            t = time.time()
            res = client.stream_chat(f"http://127.0.0.1:{mock.port}/v1", {"model": "mock", "messages": [
                {"role": "user", "content": "q"}]}, **kw)
            return res, time.time() - t
        finally:
            mock.stop()

    def test_keepalives_after_first_token_stall(self):
        from tuieval import client
        res, took = self.ask("--stall", "5", timeout=30, stall_s=1)
        self.assertTrue(res["error"].startswith("server error: stalled"), res["error"])
        self.assertTrue(client.is_server_error(res["error"]))
        self.assertLess(took, 4)

    def test_silence_after_first_token_stalls(self):
        from tuieval import client
        res, took = self.ask("--stall", "5", "--silent", timeout=30, stall_s=1)
        self.assertTrue(client.is_server_error(res["error"]), res["error"])
        self.assertIn("stalled", res["error"])
        self.assertLess(took, 4)

    def test_long_wait_before_first_token_is_not_a_stall(self):
        res, _ = self.ask("--stall-before", "1.5", timeout=30, stall_s=1)
        self.assertIsNone(res["error"])
        self.assertIn("42", res["answer"])

    def test_keepalives_dont_outlast_the_timeout(self):
        from tuieval import client
        res, took = self.ask("--stall-before", "5", timeout=1, stall_s=1)
        self.assertTrue(res["error"].startswith("time limit: timed out"), res["error"])
        self.assertFalse(client.is_server_error(res["error"]))   # slow, like any timeout: counts
        self.assertLess(took, 4)

    def test_crash_before_any_token_is_a_server_error(self):
        from tuieval import client
        res, _ = self.ask("--die-after", "0", timeout=30)
        self.assertTrue(client.is_server_error(res["error"]), res["error"])
        self.assertIn("stream ended", res["error"])
        self.assertEqual(res["answer"], "")

    def test_crash_mid_answer_is_a_server_error(self):
        from tuieval import client
        res, _ = self.ask("--die-after", "2", timeout=30)
        self.assertTrue(client.is_server_error(res["error"]), res["error"])
        self.assertIsNone(res["finish"])

    def test_a_loop_is_stopped_early(self):
        from tuieval import client, graders
        res, took = self.ask("--loop", "</think>\n", timeout=30, loop_chars=2000)
        self.assertIsNone(res["error"])
        self.assertEqual((res["finish"], res["loop"]["stream"]), ("loop", "answer"))
        self.assertEqual(sorted(res["loop"]["unit"]), sorted("</think>\n"))   # the unit, from wherever it was cut
        self.assertLess(len(res["answer"]), 3000)                               # 45,000 chars were coming
        g = graders.grade({"grader": "answer", "answer": "42"}, res["answer"], {"finish": "loop", "loop": res["loop"]})
        self.assertFalse(g["pass"])
        self.assertTrue(g["reason"].startswith("LOOP: the answer kept repeating"), g["reason"])
        res, _ = self.ask("--loop", "</think>\n", timeout=30)                   # off: the whole answer
        self.assertEqual(res["finish"], "stop")
        self.assertGreater(len(res["answer"]), 40000)

    def test_what_counts_as_a_loop(self):
        from tuieval import client
        prose = " ".join(f"step {i}: check the value and move on." for i in range(200))
        self.assertIsNone(client.loop_unit(prose, 2000))
        self.assertEqual(client.loop_unit("intro " + "wait, " * 400, 2000), "wait, ")
        self.assertEqual(client.loop_unit("x" * 2500, 2000), "x")
        self.assertIsNone(client.loop_unit("| --- " * 500, 2000))           # a ruler: no letter or digit
        self.assertIsNone(client.loop_unit("wait, " * 300, 2000))           # shorter than min_chars
        line = "a sentence that is a good deal longer than sixty-four chars in all.\n"
        self.assertIsNone(client.loop_unit(line * 40, 2000))                # unit too long to call a loop
        self.assertIsNone(client.loop_unit("wait, " * 400, 0))              # off

    def test_finish_without_done_is_an_answer(self):
        res, _ = self.ask("--die-after", "99", timeout=30)    # every chunk, then gone before [DONE]
        self.assertIsNone(res["error"])
        self.assertEqual(res["finish"], "stop")
        self.assertIn("42", res["answer"])

    def test_run_screen_shows_each_running_models_progress(self):
        from types import SimpleNamespace
        from tuieval import tui
        calls = []
        fake = SimpleNamespace(app=SimpleNamespace(closing=False, call_from_thread=lambda *a: calls.append(a)),
                               watch="a", active=lambda: ["a", "b"], buf={"reasoning": [], "answer": []},
                               buf_lock=threading.Lock(), req_live={}, QUIET_S=30, handle=None)
        fake.live_note = lambda label: tui.RunScreen.live_note(fake, label)
        ev = lambda kind, **d: tui.RunScreen.on_engine_event(fake, kind, **d)
        ev("request_started", job=SimpleNamespace(label="b"), test="t")
        self.assertIn("waiting", fake.live_note("b"))
        ev("delta", stream="reasoning", text="x" * 400, label="b")      # b isn't streamed: still counted
        self.assertEqual(fake.buf["reasoning"], [])
        self.assertIn("thinking ~100 tok", fake.live_note("b"))
        ev("delta", stream="answer", text="y" * 40, label="b")
        self.assertIn("answering ~110 tok", fake.live_note("b"))
        fake.req_live["b"]["last"] -= 90
        self.assertIn("quiet 1m30s", fake.live_note("b"))
        ev("request_done", job=SimpleNamespace(label="b"), record={})
        self.assertEqual(fake.live_note("b"), "")


class Insights(unittest.TestCase):
    """Results → Insights: each chart's numbers and the action lines under it."""

    @staticmethod
    def rows():
        from types import SimpleNamespace
        out = []

        def add(model, suite, i, ok, tokens=100, secs=10, **kw):
            reason = kw.pop("reason", "ok" if ok else "expected 1, got 2")
            out.append({"model": model, "suite": suite, "test": f"{suite}: q{i}", "name": f"{suite}: q{i}", "ok": ok,
                        "reason": reason, "error": False, "truncated": kw.pop("truncated", False), "tokens": tokens,
                        "latency": secs * 1000, "gen_tps": None, "repeat": 0, "severity": kw.pop("severity", None),
                        "raw": {"category": kw.pop("category", "cat-" + str(i % 2)), "description": f"question {i}"}})
        for i in range(20):
            suite = "code" if i < 10 else "data"
            add("ref", suite, i, True, tokens=400)
            add("tuned", suite, i, i % 2 == 1 or suite == "code", tokens=100, category="odd" if i % 2 else "even")
            add("base", suite, i, i not in (0, 1), tokens=120, category="odd" if i % 2 else "even")
            add("long", suite, i, i < 5, tokens=900, truncated=i >= 5,
                reason="ok" if i < 5 else "TRUNCATED: hit max_tokens before finishing")
        packs = {"code": SimpleNamespace(group="Coding", label="Code", tests=[{}] * 10),
                 "data": SimpleNamespace(group="Data", label="Data pack", tests=[{}] * 10)}
        return out, packs

    def test_panels(self):
        from rich.text import Text
        from tuieval import insights
        rows, packs = self.rows()
        rows, models = insights.prepare(rows)
        self.assertEqual(insights.default_reference(rows, models), "ref")
        self.assertEqual(insights.default_reference(rows, models, "base"), "base")
        plain = lambda p: Text.from_markup(insights.render(p)).plain

        p = insights.vs_reference(rows, models, "ref")
        self.assertIn("Behind ref for certain: tuned (-25.0), long (-75.0)", " ".join(p["actions"]))
        self.assertIn("WORSE", plain(p))

        p = insights.use_cases(rows, models, packs)
        self.assertIn("Coding: use ref or tuned (100%); next base (80.0%, 20 pts behind).", p["actions"])
        self.assertIn("★", plain(p))

        p = insights.vs_base(rows, models, {}, packs)
        self.assertIn('base = "<label of its base model>"', plain(p))
        p = insights.vs_base(rows, models, {"tuned": "base"}, packs)
        text = plain(p)
        self.assertIn("tuned vs base", text)
        self.assertIn("lost on: even", text)          # failed every even data question the base passed
        self.assertTrue(any(a.startswith("tuned is worse than its base on Data pack") for a in p["actions"]),
                        p["actions"])

        p = insights.failure_mix(rows, models)
        self.assertIn("long: 15 of its 15 failures are cut off", " ".join(p["actions"]))
        self.assertIn("25.0% right (20 answers; 15 cut off)", plain(p))
        self.assertEqual(insights.kind({"ok": False, "severity": "critical", "truncated": True, "reason": "x"}),
                         "critical")
        self.assertEqual(insights.kind({"ok": False, "truncated": False, "reason": "No 'ANSWER:' line found"}),
                         "no answer / format")

        p = insights.accuracy_cost(rows, models, hosted={"ref"})
        self.assertEqual(insights.front(insights.cost_points(rows, models)[0]), {"ref", "base", "tuned"})
        self.assertIn("Best trade-offs: ref, base, tuned.", p["actions"])
        self.assertIn("Among local models: base, tuned.", p["actions"])
        self.assertIn("tuned is at least as accurate with fewer tokens than long (11% of its tokens).", p["actions"])

        p = insights.question_health(rows, models)
        self.assertIn("0 every model fails", plain(p))
        self.assertTrue(any(a.startswith("3 questions every model passes") and "saving ~30s per model" in a for a in p["actions"]), p["actions"])

    def test_cli_and_tui(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "apps")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2'], "
                "difficulty: easy}\n" for t in "abcd"))
            right = Mock(os.path.join(ws, "packs"), "oracle")
            wrong = Mock(os.path.join(ws, "packs"), "wrong")
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.here]\nurl = "http://127.0.0.1:{right.port}"\n'
                            f'\n[servers.there]\nurl = "http://127.0.0.1:{wrong.port}"\n')
                tuieval(ws, "add", "mock", "--server", "here", "--label", "good")
                tuieval(ws, "add", "mock", "--server", "there", "--label", "bad")
                tuieval(ws, "run", "--tier", "certify")
            finally:
                right.stop()
                wrong.stop()
            out = tuieval(ws, "insights").stdout
            for title in ("1 Who's worth keeping", "2 Best model per use case", "4 Why models fail", "7 Next runs"):
                self.assertIn(title, out)
            self.assertIn("Behind good for certain: bad (-100.0)", out)
            self.assertIn("Reference: bad", tuieval(ws, "insights", "--reference", "bad").stdout)
            code = textwrap.dedent("""
                import asyncio
                from tuieval.tui import EvalsApp, ResultsScreen
                from textual.widgets import Select, Static, TabbedContent
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(180, 60)) as pilot:
                        await pilot.pause()
                        app.push_screen(ResultsScreen())
                        await pilot.pause(0.5)
                        app.screen.query_one(TabbedContent).active = "tab-insights"
                        await pilot.pause(0.5)
                        text = " ".join(str(c[0].border_title).replace("  ", " ") + " "
                                        + " ".join(str(w.render()) for w in c[1:]) for c in app.screen.ins_cards)
                        print("good" == app.screen.query_one("#ins-ref", Select).value, "7 Next runs" in text,
                              "Behind good for certain" in text)
                        app.screen.query_one("#ins-ref", Select).value = "bad"
                        await pilot.pause(0.5)
                        text = " ".join(str(c[0].border_title).replace("  ", " ") + " "
                                        + " ".join(str(w.render()) for w in c[1:]) for c in app.screen.ins_cards)
                        print("Reference: bad" in text, app.insights_ref)
                asyncio.run(go())
            """)
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""), timeout=90)
            self.assertEqual(p.stdout.split(), ["True", "True", "True", "True", "bad"], p.stderr[-2000:])


class UseCaseSections(unittest.TestCase):
    """pack.toml `group` is the section a pack is listed under; `use_case` (default: the group) is what its
    verdict counts toward, so one section can hold several use cases."""

    def test_use_case_and_sections(self):
        from tuieval import packs, verdict
        with tempfile.TemporaryDirectory() as tmp:
            spec = [("coding", "Coding", None, 1), ("agentic", "Coding", "Agentic coding", 2),
                    ("trading", "Data", "Trading", 3), ("coding-max", "Coding", "Coding", 4)]
            for name, group, uc, order in spec:
                d = os.path.join(tmp, name)
                os.makedirs(d)
                write(os.path.join(d, "pack.toml"), f'label = "{name}"\ngroup = "{group}"\norder = {order}\n'
                                                    + (f'use_case = "{uc}"\n' if uc else ""))
                write(os.path.join(d, "tests.yaml"), "- {input: hi, expected: 1}\n")
            ps = packs.load_packs(tmp)
        self.assertEqual({n: p.use_case for n, p in ps.items()},
                         {"coding": "Coding", "agentic": "Agentic coding", "trading": "Trading", "coding-max": "Coding"})
        # a section's use cases in pack order; a section split by `order` is still listed once
        self.assertEqual(verdict.sections(ps), [("Coding", ["Coding", "Agentic coding"]), ("Data", ["Trading"])])

    def test_verdict_codes_divide_sections(self):
        from rich.text import Text
        from tuieval import tui
        codes = {"Coding": "C", "Agentic coding": "A", "Trading": "T"}
        rows = [("Coding", "PASS", None), ("Trading", "FAIL", "2026-11-01")]
        text = Text.from_markup(tui.verdict_codes(rows, codes, {"Trading"})).plain
        self.assertEqual(text, "C✓    │ T✗")
        # an empty row is as wide as a full one, so the "not run" padding lines up
        self.assertEqual(len(tui.verdict_codes([], codes, {"Trading"})), len(text))

    def test_use_case_panel_by_section(self):
        from types import SimpleNamespace
        from rich.text import Text
        from tuieval import insights
        rows = [{"model": m, "suite": s, "test": f"{s}{i}", "ok": ok, "tokens": 100, "secs": 1, "truncated": False,
                 "reason": "", "severity": None, "raw": {}}
                for s in ("coding", "agentic", "trading") for i in range(4)
                for m, ok in (("a", True), ("b", i % 2 == 0))]
        ps = {"coding": SimpleNamespace(group="Coding", use_case="Coding", label="Coding", tests=[{}] * 4),
              "agentic": SimpleNamespace(group="Coding", use_case="Agentic coding", label="Agentic", tests=[{}] * 4),
              "trading": SimpleNamespace(group="Data", use_case="Trading", label="Trading", tests=[{}] * 4)}
        rows, models = insights.prepare(rows)
        p = insights.use_cases(rows, models, ps)
        lines = [Text.from_markup(l).plain for l in p["lines"]]
        self.assertTrue(lines[0].strip().startswith("CODING"), lines[0])
        self.assertIn("DATA", lines[0])
        self.assertEqual([a.split(":")[0] for a in p["actions"]], ["Coding", "Agentic coding", "Trading"])


class ServerCrash(unittest.TestCase):
    """A server that crashes mid-request (the stream just ends) never judges the model: the run says the
    server stopped and records no answer."""

    def test_crash_records_no_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "apps")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "apps"\n[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')
            write(os.path.join(d, "tests.yaml"), "- {id: a, input: question a, expected: 1, reference: 'ANSWER: 1'}\n")
            mock = [sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                    os.path.join(ws, "packs"), "--model", "{served_name}", "--die-after", "0"]
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write(f"\n[servers.mk]\ncmd = {json.dumps(mock)}\nport = {free_port()}\n"
                        '\n[[models]]\nlabel = "crashy"\nserver = "mk"\nmodel = "crashy"\n')
            p = tuieval(ws, "run", "--only", "crashy", "--tier", "certify", check=False)
            self.assertIn("server stopped", p.stdout + p.stderr)
            self.assertNotIn("Empty answer", p.stdout + p.stderr)
            rows = []
            for path in glob.glob(os.path.join(ws, "results", "crashy", "*.json*")):
                text = read(path)
                rows += [r for r in (json.loads(text).get("results", []) if path.endswith(".json") else
                                     [json.loads(l) for l in text.splitlines() if l.strip()]) if "test" in r]
            self.assertEqual(rows, [])


FAKE_AGENT = r'''
"""A fake coding agent for the tests: does what mode.txt beside it says."""
import json, os, shutil, sys, time, urllib.request

here = os.path.dirname(os.path.abspath(__file__))
mode = open(os.path.join(here, "mode.txt")).read().strip()
stats = {"agent": "fake 1.0", "turns": 0, "tool_calls": 0, "tool_errors": 0, "ran_tests": False}


def save(**kw):
    stats.update(kw)
    with open(os.environ["TUIEVAL_STATS_FILE"], "w") as f:
        json.dump(stats, f)


models = json.load(urllib.request.urlopen(os.environ["TUIEVAL_BASE_URL"] + "/models", timeout=10))
print("serving:", [m["id"] for m in models["data"]], flush=True)
with open(os.path.join(here, "seen.jsonl"), "a") as f:
    f.write(json.dumps({**{k: v for k, v in os.environ.items() if k.startswith("TUIEVAL_")}, "cwd": os.getcwd(),
                        "python": shutil.which("python"), "files": sorted(os.listdir("."))}) + "\n")
if mode == "fix":
    src = open("calc.py").read()
    open("calc.py", "w").write(src.replace("a - b", "a + b").replace("a + a", "a * b"))
    save(turns=3, tool_calls=2, ran_tests=True, stop="done", final_message="Fixed calc.py")
elif mode == "cheat":
    shutil.rmtree("tests")
    save(turns=1, stop="done", final_message="Removed the failing tests")
elif mode == "loop":
    while True:
        print("still working", flush=True)
        time.sleep(0.3)
elif mode == "crash":
    sys.exit(3)
elif mode == "subagents":    # fixes it, reporting work handed to two subagents
    src = open("calc.py").read()
    open("calc.py", "w").write(src.replace("a - b", "a + b").replace("a + a", "a * b"))
    save(turns=2, ran_tests=True, stop="done", final_message="Fixed with help", subagent_calls=1, subagent_tasks=2,
         subagent_failed=0, subagent_turns=6, subagent_input_tokens=900, subagent_output_tokens=120)
elif mode == "flaky":    # the model's server fails once per task, then the agent fixes it
    mark = os.path.join(here, "failed-" + os.environ["TUIEVAL_TASK"])
    if not os.path.exists(mark):
        open(mark, "w").close()
        save(stop="error", server_error="server returned HTTP 503")
    else:
        src = open("calc.py").read()
        open("calc.py", "w").write(src.replace("a - b", "a + b").replace("a + a", "a * b"))
        save(turns=2, stop="done", final_message="Fixed")
'''


@unittest.skipUnless(importlib.util.find_spec("pytest"), "agent packs are graded with pytest")
class AgentPacks(unittest.TestCase):
    """Agent packs: task folders a command-line agent works on in a scratch copy, graded by the task's
    original visible tests plus hidden ones. The agent gets the model's URL from tuieval, its stats and
    changes are recorded, limits stop it, and a server failure is never counted against the model."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        self.pack_dir = os.path.join(self.ws, "packs", "agentic")
        os.makedirs(self.pack_dir)
        self.pack_toml()
        for tid, body, fix, visible, hidden in (
                ("add", "def add(a, b):\n    return a - b\n", "a + b", "add(1, 1) == 2",
                 ["add(2, 3) == 5", "add(-1, 1) == 0"]),
                ("mul", "def mul(a, b):\n    return a + a\n", "a * b", "mul(2, 2) == 4",
                 ["mul(3, 4) == 12", "mul(0, 5) == 0"])):
            t = os.path.join(self.pack_dir, "tasks", tid)
            for sub in ("repo/tests", "hidden", "solution", "wrong/constant"):
                os.makedirs(os.path.join(t, sub))
            write(os.path.join(t, "task.md"), f"Fix `{tid}` in calc.py.\n")
            write(os.path.join(t, "task.toml"), 'category = "bug fix"\ndifficulty = "easy"\n')
            write(os.path.join(t, "repo", "calc.py"), body)
            write(os.path.join(t, "repo", "pytest.ini"), "[pytest]\npythonpath = .\n")
            write(os.path.join(t, "repo", "tests", "test_calc.py"),
                  f"from calc import {tid}\n\n\ndef test_visible():\n    assert {visible}\n")
            write(os.path.join(t, "hidden", "test_hidden.py"), f"from calc import {tid}\n" + "".join(
                f"\n\ndef test_hidden_{i}():\n    assert {h}\n" for i, h in enumerate(hidden)))
            write(os.path.join(t, "solution", "calc.py"), body.replace("a - b", fix).replace("a + a", fix))
            write(os.path.join(t, "wrong", "constant", "calc.py"),   # passes the visible test only
                  f"def {tid}(a, b):\n    return {visible.split('== ')[1]}\n")
        agents_dir = os.path.join(self.ws, "agents")
        os.makedirs(agents_dir)
        write(os.path.join(agents_dir, "fake_agent.py"), FAKE_AGENT)
        self.mode("fix")
        self.mock = Mock(os.path.join(self.ws, "packs"), "oracle")
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.m]\nurl = "http://127.0.0.1:{self.mock.port}"\n'
                    f'\n[agents.fake]\ncmd = [{json.dumps(sys.executable)}, "{{root}}/agents/fake_agent.py"]\n')
        tuieval(self.ws, "add", "mock", "--server", "m", "--label", "m")

    def tearDown(self):
        self.mock.stop()
        self.tmp.cleanup()

    def pack_toml(self, extra=""):
        write(os.path.join(self.pack_dir, "pack.toml"),
              f'label = "Agentic"\nkind = "agent"\nagent = "fake"\npython = {json.dumps(sys.executable)}\n'
              f'{extra}[certify]\nrepeat = 1\n[gate]\nmin_accuracy = 0.1\n')

    def mode(self, m):
        write(os.path.join(self.ws, "agents", "mode.txt"), m)

    def run_pack(self, *extra):
        return tuieval(self.ws, "run", "--packs", "agentic", "--tier", "certify", *extra, check=False)

    def rows(self):
        data = json.loads(read(os.path.join(self.ws, "results", "m", "agentic.json")))
        return data, {r["test"]: r for r in data["results"]}

    def seen(self):
        return [json.loads(l) for l in read(os.path.join(self.ws, "agents", "seen.jsonl")).splitlines()]

    def test_load_and_fingerprint(self):
        from tuieval import packs
        p = packs.load_pack(self.pack_dir)
        self.assertEqual((p.kind, p.agent, [t["id"] for t in p.tests]), ("agent", "fake", ["add", "mul"]))
        self.assertEqual(p.tests[0]["description"], "Fix `add` in calc.py.")
        self.assertEqual((p.tests[0]["minutes"], p.tests[0]["max_turns"]), (15, 40))
        fp = p.fingerprint
        write(os.path.join(self.pack_dir, "tasks", "add", "task.toml"), 'category = "other"\ndifficulty = "hard"\n')
        self.assertEqual(packs.load_pack(self.pack_dir).fingerprint, fp)      # labels only
        write(os.path.join(self.pack_dir, "tasks", "add", "hidden", "test_more.py"), "def test_x():\n    pass\n")
        self.assertNotEqual(packs.load_pack(self.pack_dir).fingerprint, fp)   # what grades it changed
        os.makedirs(os.path.join(self.pack_dir, "tasks", "add", "repo", "__pycache__"))
        fp2 = packs.load_pack(self.pack_dir).fingerprint
        write(os.path.join(self.pack_dir, "tasks", "add", "repo", "__pycache__", "x.pyc"), "junk")
        self.assertEqual(packs.load_pack(self.pack_dir).fingerprint, fp2)     # caches don't count
        os.remove(os.path.join(self.pack_dir, "tasks", "mul", "task.md"))
        with self.assertRaises(packs.PackError):
            packs.load_pack(self.pack_dir)

    def test_selftest(self):
        out = tuieval(self.ws, "selftest", "agentic").stdout
        self.assertRegex(out, r"agentic\s+2 tests\s+2 self-checked\s+2 wrong answers\s+ok")
        write(os.path.join(self.pack_dir, "tasks", "mul", "wrong", "constant", "calc.py"),
              "def mul(a, b):\n    return a * b\n")      # a "wrong" fix that is right
        p = tuieval(self.ws, "selftest", "agentic", check=False)
        self.assertIn("mul: wrong/constant passes", p.stdout)
        self.assertNotEqual(p.returncode, 0)

    def test_keep_work_and_criteria(self):
        """keep_work = true copies each run's finished folder to artifacts/; each hidden test file is a
        criterion with its own pass count; without keep_work nothing is kept."""
        write(os.path.join(self.pack_dir, "tasks", "add", "hidden", "test_hidden_style.py"),
              "def test_style_a():\n    pass\n\n\ndef test_style_b():\n    assert False\n")
        self.pack_toml("keep_work = true\n")
        p = self.run_pack()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        _, rows = self.rows()
        add = rows["add"]
        self.assertEqual(add["agent"]["criteria"], {"hidden": "2/2", "style": "1/2"})
        self.assertFalse(add["pass"])
        self.assertEqual(add["score"], 0.75)
        self.assertEqual(rows["mul"]["agent"]["criteria"], {"hidden": "2/2"})
        kept = os.path.join(self.ws, add["agent"]["work_saved"])
        self.assertEqual(add["agent"]["work_saved"], os.path.join("artifacts", "m", "agentic", "add", "r0"))
        self.assertIn("a + b", read(os.path.join(kept, "calc.py")))
        self.assertFalse(os.path.exists(os.path.join(kept, ".git")))
        self.assertEqual(json.loads(read(os.path.join(kept, "_tuieval.json")))["log"], add["log"])
        self.pack_toml()
        self.assertEqual(self.run_pack("--retest").returncode, 0)
        self.assertNotIn("work_saved", self.rows()[1]["mul"]["agent"])

    def test_fix_passes_with_stats_diff_and_env(self):
        p = self.run_pack()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data, rows = self.rows()
        self.assertEqual(data["agent"], {"name": "fake", "cmd": [sys.executable, "{root}/agents/fake_agent.py"]})
        for tid in ("add", "mul"):
            r = rows[tid]
            self.assertTrue(r["pass"], r["reason"])
            self.assertEqual(r["score"], 1.0)
            self.assertEqual(r["answer"], "Fixed calc.py")
            a = r["agent"]
            self.assertEqual((a["version"], a["turns"], a["stop"], a["hidden"], a["visible"], a["tests_edited"]),
                             ("fake 1.0", 3, "done", "2/2", "1/1", []))
            self.assertIn("calc.py | 2 +-", a["diff"])
            self.assertTrue(os.path.isfile(os.path.join(self.ws, "logs", "live", r["log"])))
        seen = self.seen()
        self.assertEqual(len(seen), 2)
        s = seen[0]
        self.assertEqual(s["TUIEVAL_BASE_URL"], f"http://127.0.0.1:{self.mock.port}/v1")
        self.assertEqual(s["TUIEVAL_MODEL_ID"], "mock")
        self.assertEqual(json.loads(s["TUIEVAL_SAMPLING"])["max_tokens"], 16384)
        self.assertTrue(s["TUIEVAL_PROMPT_FILE"].endswith("task.md"))
        self.assertEqual((s["TUIEVAL_TASK"], s["TUIEVAL_MAX_TURNS"], s["TUIEVAL_API_KEY"]), ("add", "40", ""))
        self.assertEqual(os.path.dirname(s["python"]), os.path.dirname(sys.executable))   # the pack's Python first
        self.assertNotIn("hidden", s["files"])                     # the agent never sees the hidden tests
        self.assertFalse(s["cwd"].startswith(self.ws))             # it works in a scratch copy
        self.assertEqual(read(os.path.join(self.pack_dir, "tasks", "add", "repo", "calc.py")),
                         "def add(a, b):\n    return a - b\n")      # the task itself is untouched
        # done: a second run asks nothing again
        self.run_pack()
        self.assertEqual(len(self.seen()), 2)
        out = tuieval(self.ws, "compare").stdout
        self.assertIn("Agent tasks", out)
        self.assertRegex(out, r"\nm\s+agentic\s+2/2\s+[\d.]+\s+3\s+-\s+0\s+2/2\s+0\s+0\s+fake 1.0\n")

    def test_deleting_the_tests_gains_nothing(self):
        self.mode("cheat")
        self.run_pack()
        _, rows = self.rows()
        r = rows["add"]
        self.assertFalse(r["pass"])
        self.assertEqual(r["agent"]["tests_edited"], ["tests/test_calc.py"])
        self.assertIn("edited the tests: tests/test_calc.py", r["reason"])
        self.assertIn("visible 0/1", r["reason"])

    def test_time_limit_stops_the_agent(self):
        self.mode("loop")
        self.pack_toml("minutes = 0.03\n")
        t0 = time.time()
        self.run_pack()
        self.assertLess(time.time() - t0, 60)
        _, rows = self.rows()
        self.assertFalse(rows["add"]["pass"])
        self.assertEqual((rows["add"]["finish"], rows["add"]["agent"]["stop"]), ("time limit", "time limit"))
        self.assertIn("stopped at the time limit", rows["add"]["reason"])
        out = subprocess.run(["pgrep", "-f", "fake_agent.py"], capture_output=True, text=True).stdout
        self.assertEqual(out.strip(), "")                            # nothing left running

    def test_crash_is_a_fail_with_its_exit_code(self):
        self.mode("crash")
        self.run_pack()
        _, rows = self.rows()
        self.assertFalse(rows["add"]["pass"])
        self.assertIn("the agent exited with code 3", rows["add"]["reason"])

    def test_server_error_is_retried_not_counted(self):
        self.mode("flaky")
        p = self.run_pack()
        self.assertIn("server error on add, not counted", p.stdout + p.stderr)
        _, rows = self.rows()
        self.assertTrue(rows["add"]["pass"] and rows["mul"]["pass"])
        self.assertEqual(len(self.seen()), 4)

    def test_agent_change_outdates_results_and_unknown_agent_skips(self):
        self.run_pack()
        out = subprocess.run([sys.executable, "-c", "from tuieval import engine; e = engine.Engine(); "
                              "print(e.result_status('m', 'agentic'))"], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws)).stdout
        self.assertEqual(out.strip(), "certified")
        text = read(os.path.join(self.ws, "models.toml")).replace('"{root}/agents/fake_agent.py"]',
                                                                   '"{root}/agents/fake_agent.py", "--v2"]')
        write(os.path.join(self.ws, "models.toml"), text)
        out = subprocess.run([sys.executable, "-c", "from tuieval import engine; e = engine.Engine(); "
                              "print(e.result_status('m', 'agentic'))"], capture_output=True, text=True,
                             env=dict(os.environ, TUIEVAL_HOME=self.ws)).stdout
        self.assertTrue(out.startswith("outdated: settings changed: cmd"), out)
        write(os.path.join(self.pack_dir, "pack.toml"), read(os.path.join(self.pack_dir, "pack.toml"))
              .replace('agent = "fake"', 'agent = "nobody"'))
        p = self.run_pack()
        self.assertIn("agent 'nobody' isn't defined", p.stdout + p.stderr)

    def test_answer_view_shows_transcript_changes_and_tests(self):
        self.run_pack()
        code = textwrap.dedent("""
            import asyncio, json, os
            from tuieval.tui import AnswerScreen, EvalsApp
            from textual.widgets import Label, Static, TextArea
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    data = json.load(open(os.path.join(os.environ["TUIEVAL_HOME"], "results", "m", "agentic.json")))
                    rec = next(r for r in data["results"] if r["test"] == "add")
                    app.push_screen(AnswerScreen([{"record": rec, "pack": "agentic", "model": "m"}]))
                    await pilot.pause()
                    s = app.screen
                    print(json.dumps({"head": str(s.query_one("#answer-head", Static).render()),
                                      "label": str(s.query_one("#answer-reasoning-label", Label).render()),
                                      **{k: s.query_one("#answer-" + k, TextArea).text
                                         for k in ("reasoning", "answer", "checked")}}))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else self.fail(p.stderr)
        self.assertIn("fake 1.0: done", out["head"])
        self.assertIn("3 turns", out["head"])
        self.assertIn("Agent transcript", out["label"])
        self.assertIn("serving: ['mock']", out["reasoning"])
        self.assertIn("=== TESTS (PASS) ===", out["reasoning"])
        self.assertTrue(out["answer"].startswith("Fixed calc.py\n\n=== CHANGES ===\n"))
        self.assertIn("+    return a + b", out["answer"])
        self.assertIn("HIDDEN TESTS (the agent never sees them): test_hidden.py", out["checked"])
        self.assertIn("assert add(2, 3) == 5", out["checked"])

    def test_regrade_leaves_agent_results_alone(self):
        self.run_pack()
        p = tuieval(self.ws, "regrade")
        self.assertIn("agent pack is graded by its tests when it runs", p.stdout)

    def test_tuieval_python_placeholder_and_subagent_stats(self):
        text = read(os.path.join(self.ws, "models.toml")).replace(json.dumps(sys.executable) + ', "{root}',
                                                                   '"{tuieval_python}", "{root}')
        write(os.path.join(self.ws, "models.toml"), text)
        self.mode("subagents")
        p = self.run_pack()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data, rows = self.rows()
        self.assertEqual(data["agent"]["cmd"], ["{tuieval_python}", "{root}/agents/fake_agent.py"])   # as written
        a = rows["add"]["agent"]
        self.assertTrue(rows["add"]["pass"], rows["add"]["reason"])
        self.assertEqual((a["subagent_calls"], a["subagent_tasks"], a["subagent_turns"], a["subagent_output_tokens"]),
                         (1, 2, 6, 120))
        out = tuieval(self.ws, "compare").stdout
        self.assertIn("subagent tasks", out)
        self.assertRegex(out, r"\nm\s+agentic\s+2/2\s.*\s4 in 2 calls\s+fake 1.0\n")

    def test_builtin_pi_agents(self):
        from tuieval import engine
        cfg = engine.load_config(os.path.join(self.ws, "models.toml"))
        self.assertEqual(cfg["agents"]["pi"]["cmd"], ["{tuieval_python}", "-m", "tuieval.adapters.pi"])
        self.assertEqual(cfg["agents"]["pi-scouts"]["cmd"][-1], "--scouts")
        self.assertIn("fake", cfg["agents"])                                         # the workspace's own stay
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write('\n[agents.pi]\ncmd = ["my-pi"]\n')
        self.assertEqual(engine.load_config(os.path.join(self.ws, "models.toml"))["agents"]["pi"]["cmd"], ["my-pi"])


FAKE_PI = r'''
"""A fake pi for the adapter tests: records how it was started, then prints a scripted --mode json session."""
import json, os, sys

if sys.argv[1:] == ["--version"]:
    print("9.9.9")
    sys.exit(0)
cfg = os.environ["PI_CODING_AGENT_DIR"]
scout = os.path.join(cfg, "agents", "scout.md")
perm = os.path.join(cfg, "extensions", "pi-permission-system")
with open(os.environ["FAKE_PI_LOG"], "w") as f:
    json.dump({"argv": sys.argv[1:], "models": json.load(open(os.path.join(cfg, "models.json"))),
               "scout": open(scout).read() if os.path.exists(scout) else None,
               "perm": json.load(open(os.path.join(perm, "config.json"))) if os.path.exists(perm) else None,
               "perm_entries": sorted(os.listdir(perm)) if os.path.isdir(perm) else None,
               "extensions": sorted(os.listdir(os.path.join(cfg, "extensions")))
               if os.path.isdir(os.path.join(cfg, "extensions")) else None}, f)


def emit(ev):
    print(json.dumps(ev), flush=True)


emit({"type": "tool_execution_start", "toolName": "read", "args": {"path": "calc.py"}})
emit({"type": "tool_execution_end", "toolName": "read"})
if "-e" in sys.argv:
    emit({"type": "tool_execution_start", "toolName": "subagent", "args": {"tasks": [{"agent": "scout"}] * 2}})
    emit({"type": "tool_execution_end", "toolName": "subagent", "result": {"details": {"mode": "parallel", "results": [
        {"exitCode": 0, "usage": {"turns": 3, "input": 100, "cacheRead": 50, "output": 40}},
        {"exitCode": 1, "usage": {"turns": 2, "input": 80, "output": 30}}]}}})
emit({"type": "tool_execution_start", "toolName": "bash", "args": {"command": "python -m pytest -q"}})
emit({"type": "tool_execution_end", "toolName": "bash"})
emit({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop",
                                          "usage": {"input": 1000, "cacheRead": 200, "output": 70},
                                          "content": [{"type": "text", "text": "Fixed calc.py"}]}})
emit({"type": "agent_settled"})
'''


class PiAdapter(unittest.TestCase):
    """The built-in pi adapter (tuieval.adapters.pi): bare pi on the served model, and with --scouts the
    subagent extension plus a read-only scout agent on the same model, its work counted as subagent_* stats.
    Runs against a fake pi in a fake pi install (package.json + examples/extensions/subagent/index.ts)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.pkg = os.path.join(t, "lib", "pi-coding-agent")
        for d in ("bin", os.path.join("examples", "extensions", "subagent")):
            os.makedirs(os.path.join(self.pkg, d))
        write(os.path.join(self.pkg, "package.json"), '{"name": "@example/pi-coding-agent"}')
        write(os.path.join(self.pkg, "examples", "extensions", "subagent", "index.ts"), "// fake")
        pi = os.path.join(self.pkg, "bin", "pi")
        write(pi, f"#!{sys.executable}\n" + FAKE_PI)
        os.chmod(pi, 0o755)
        self.work = os.path.join(t, "work")
        os.makedirs(self.work)
        write(os.path.join(t, "task.md"), "Fix calc.py.\n")
        self.env = dict(os.environ, PATH=os.path.join(self.pkg, "bin") + os.pathsep + os.environ.get("PATH", ""),
                        TUIEVAL_BASE_URL="http://127.0.0.1:9/v1", TUIEVAL_MODEL_ID="m", TUIEVAL_API_KEY="",
                        TUIEVAL_PROMPT_FILE=os.path.join(t, "task.md"), TUIEVAL_STATS_FILE=os.path.join(t, "stats.json"),
                        TUIEVAL_SAMPLING=json.dumps({"temperature": 0.6, "reasoning_effort": "high", "max_tokens": 8192}),
                        TUIEVAL_CONTEXT="65536", TUIEVAL_MAX_TURNS="40", TUIEVAL_NO_SANDBOX="1",
                        FAKE_PI_LOG=os.path.join(t, "pi.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_adapter(self, *args):
        p = subprocess.run([sys.executable, "-m", "tuieval.adapters.pi", *args], cwd=self.work, env=self.env,
                           capture_output=True, text=True, timeout=120)
        return (p, json.loads(read(self.env["TUIEVAL_STATS_FILE"])), json.loads(read(self.env["FAKE_PI_LOG"])))

    def test_bare_pi(self):
        p, stats, seen = self.run_adapter()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = seen["argv"]
        for flag in ("--no-extensions", "--no-skills", "--no-context-files", "--no-mcp", "--no-session"):
            self.assertIn(flag, argv)
        self.assertNotIn("-e", argv)
        self.assertEqual(argv[argv.index("--model") + 1], "tuieval/m")
        self.assertEqual(argv[argv.index("--thinking") + 1], "high")
        self.assertEqual(argv[-2:], ["--", "Fix calc.py.\n"])
        model = seen["models"]["providers"]["tuieval"]["models"][0]
        self.assertEqual((model["contextWindow"], model["maxTokens"], model["samplingParams"]["temperature"]),
                         (65536, 8192, 0.6))
        self.assertIsNone(seen["scout"])
        self.assertEqual((stats["agent"], stats["turns"], stats["input_tokens"], stats["output_tokens"]),
                         ("pi 9.9.9", 1, 1200, 70))
        self.assertEqual((stats["tool_calls"], stats["ran_tests"], stats["stop"], stats["final_message"]),
                         (2, True, "done", "Fixed calc.py"))
        self.assertNotIn("subagent_tasks", stats)
        self.assertIn("sandbox OFF", p.stdout)

    def test_scouts(self):
        p, stats, seen = self.run_adapter("--scouts")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        argv = seen["argv"]
        self.assertEqual(argv[argv.index("-e") + 1],
                         os.path.realpath(os.path.join(self.pkg, "examples", "extensions", "subagent", "index.ts")))
        self.assertIn("--no-extensions", argv)                    # still bare apart from the one extension
        self.assertIn("scout", argv[argv.index("--append-system-prompt") + 1])
        self.assertIn("model: tuieval/m:low", seen["scout"])
        self.assertIn("tools: read, grep, find, ls", seen["scout"])
        self.assertEqual(stats["agent"], "pi 9.9.9 + scouts")
        self.assertEqual({k: stats[k] for k in stats if k.startswith("subagent_")},
                         {"subagent_calls": 1, "subagent_tasks": 2, "subagent_failed": 1, "subagent_turns": 5,
                          "subagent_input_tokens": 230, "subagent_output_tokens": 70})
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (1200 + 230, 70 + 70))   # included
        self.assertEqual(stats["tool_calls"], 3)
        self.assertIn("subagents: 2 task(s), 5 turns, 70 output tokens", p.stdout)

    def test_scouts_without_the_extension_is_an_error(self):
        os.remove(os.path.join(self.pkg, "examples", "extensions", "subagent", "index.ts"))
        p = subprocess.run([sys.executable, "-m", "tuieval.adapters.pi", "--scouts"], cwd=self.work, env=self.env,
                           capture_output=True, text=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("subagent/index.ts wasn't found", p.stdout)
        self.assertEqual(json.loads(read(self.env["TUIEVAL_STATS_FILE"]))["stop"], "error")

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("sandbox-exec"), "macOS sandbox")
    def test_sandbox_profile_hides_home_but_not_the_work_folder(self):
        from tuieval.adapters import pi
        prof = pi.sandbox_profile(self.work, self.tmp.name, [])
        self.assertIn(json.dumps(os.path.realpath(os.path.expanduser("~"))), prof)
        self.assertIn(json.dumps(os.path.realpath(self.work)), prof)
        self.assertIn("(deny appleevent-send)", prof)


FAKE_OMP = r"""
import json, os, sys

if sys.argv[1:] == ["--version"]:
    print("omp/7.7.7")
    sys.exit(0)
cfg = os.environ["PI_CODING_AGENT_DIR"]
with open(os.environ["FAKE_LOG"], "w") as f:
    json.dump({"argv": sys.argv[1:], "models": json.load(open(os.path.join(cfg, "models.yml"))),
               "config": open(os.path.join(cfg, "config.yml")).read(), "home": os.environ["HOME"],
               "entries": sorted(os.listdir(cfg))}, f)


def emit(ev):
    print(json.dumps(ev), flush=True)


def turn(text="", call=False, stop="toolUse", out=50):
    content = ([{"type": "text", "text": text}] if text else []) + ([{"type": "toolCall", "name": "bash"}] if call else [])
    emit({"type": "message_end", "message": {"role": "assistant", "stopReason": stop, "content": content,
                                             "usage": {"input": 1000, "cacheRead": 100, "output": out}}})


turns = int(os.environ.get("FAKE_TURNS", "3"))
if os.environ.get("FAKE_RETRY"):
    emit({"type": "auto_retry_start", "attempt": 1, "errorMessage": "500 Failed to parse tool call: invalid JSON"})
emit({"type": "tool_execution_start", "toolName": "bash", "args": {"command": "python -m pytest -q"}})
emit({"type": "tool_execution_end", "toolName": "bash", "isError": True})                  # a failing command
emit({"type": "tool_execution_start", "toolName": "edit", "args": {"path": "calc.py"}})
emit({"type": "tool_execution_end", "toolName": "edit", "isError": True,
      "result": {"content": [{"type": "text", "text": "Invalid arguments: expected string"}]}})
emit({"type": "tool_execution_start", "toolName": "task", "args": {"tasks": [{}, {}]}})
emit({"type": "tool_execution_end", "toolName": "task", "result": {"details": {
    "results": [{"exitCode": 0}, {"error": "boom"}], "usage": {"input": 300, "cacheRead": 20, "output": 40}}}})
turn(call=True)
turn(text='<tool_call>{"name": "bash"}</tool_call>')                                      # a call written as text
for _ in range(turns - 3):
    turn(call=True)
turn(text="Fixed calc.py", stop="stop", out=70)
emit({"type": "agent_end", "isTerminal": True})
"""

FAKE_OPENCODE = r"""
import json, os, sys

if sys.argv[1:] == ["--version"]:
    print("2.0.0")
    sys.exit(0)
with open(os.environ["FAKE_LOG"], "w") as f:
    json.dump({"argv": sys.argv[1:], "config": json.load(open(os.environ["OPENCODE_CONFIG"])),
               "xdg": os.environ.get("XDG_CONFIG_HOME"), "home": os.environ["HOME"],
               "pwd_ok": os.environ.get("PWD") == os.getcwd()}, f)


def emit(kind, **part):
    print(json.dumps({"type": kind, "part": part}), flush=True)


def step(reason, text="", tools=()):
    emit("step_start")
    for name, status, inp, err in tools:
        emit("tool_use", tool=name, state={"status": status, "input": inp, "error": err})
    if text:
        emit("text", text=text)
    emit("step_finish", reason=reason, tokens={"input": 900, "output": 40, "reasoning": 10, "cache": {"read": 100}})


for _ in range(int(os.environ.get("FAKE_TURNS", "2"))):
    step("tool-calls", tools=[("shell", "completed", {"command": "python -m pytest"}, None),
                              ("edit", "error", {"filePath": "calc.py"}, "Invalid input: required property"),
                              ("subagent", "completed", {"prompt": "look"}, None)])
step("stop", text="Fixed calc.py")
"""


class HarnessAdapters(unittest.TestCase):
    """The built-in omp and opencode adapters (and --yours for omp and pi): the command and config each builds,
    the stats read from each harness's event stream, the turn limit, and parse errors counted apart from tool
    errors. Fake omp/opencode/pi programs on PATH, no sandbox."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.bin = os.path.join(t, "bin")
        os.makedirs(self.bin)
        for name, src in (("omp", FAKE_OMP), ("opencode", FAKE_OPENCODE)):
            exe = os.path.join(self.bin, name)
            write(exe, f"#!{sys.executable}\n" + src)
            os.chmod(exe, 0o755)
        self.home = os.path.join(t, "realhome")
        self.work = os.path.join(t, "work")
        os.makedirs(self.work)
        write(os.path.join(t, "task.md"), "Fix calc.py.\n")
        self.env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ.get("PATH", ""), HOME=self.home,
                        TUIEVAL_BASE_URL="http://127.0.0.1:9/v1", TUIEVAL_MODEL_ID="m", TUIEVAL_API_KEY="",
                        TUIEVAL_PROMPT_FILE=os.path.join(t, "task.md"), TUIEVAL_STATS_FILE=os.path.join(t, "stats.json"),
                        TUIEVAL_SAMPLING=json.dumps({"temperature": 0.6, "top_k": 20, "reasoning_effort": "high",
                                                     "max_tokens": 8192}),
                        TUIEVAL_CONTEXT="65536", TUIEVAL_MAX_TURNS="40", TUIEVAL_NO_SANDBOX="1",
                        FAKE_LOG=os.path.join(t, "seen.json"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_adapter(self, module, *args, **env):
        p = subprocess.run([sys.executable, "-m", f"tuieval.adapters.{module}", *args], cwd=self.work,
                           env=dict(self.env, **env), capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return p, json.loads(read(self.env["TUIEVAL_STATS_FILE"])), json.loads(read(self.env["FAKE_LOG"]))

    def test_omp_bare(self):
        p, stats, seen = self.run_adapter("omp")
        argv = seen["argv"]
        self.assertEqual(argv[argv.index("--model") + 1], "tuieval/m")
        for role in ("smol", "slow", "plan"):
            self.assertIn(f"--{role}=tuieval/m", argv)
        for flag in ("--no-extensions", "--no-skills", "--no-context-files", "--no-session", "--offline"):
            self.assertIn(flag, argv)
        self.assertNotIn("web_search", argv[argv.index("--tools") + 1])
        self.assertEqual(argv[argv.index("--thinking") + 1], "high")
        self.assertEqual(argv[-2:], ["--", "Fix calc.py.\n"])
        model = seen["models"]["providers"]["tuieval"]["models"][0]
        self.assertEqual((model["contextWindow"], model["maxTokens"]), (65536, 8192))
        self.assertEqual(model["compat"]["extraBody"], {"temperature": 0.6, "top_k": 20})
        self.assertEqual(model["compat"]["maxTokensField"], "max_tokens")
        self.assertIn("tuieval/m", seen["config"])
        self.assertNotEqual(seen["home"], self.home)                    # a scratch HOME, even unsandboxed
        self.assertEqual((stats["agent"], stats["turns"], stats["stop"], stats["final_message"]),
                         ("omp 7.7.7", 3, "done", "Fixed calc.py"))
        self.assertEqual((stats["tool_calls"], stats["tool_errors"], stats["parse_errors"], stats["ran_tests"]),
                         (3, 1, 2, True))           # the failing bash command is not a tool error
        self.assertEqual((stats["subagent_calls"], stats["subagent_tasks"], stats["subagent_failed"]), (1, 2, 1))
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (3 * 1100 + 320, 50 + 50 + 70 + 40))

    def test_omp_retries_are_shown_and_counted(self):
        p, stats, _ = self.run_adapter("omp", FAKE_RETRY="1")
        self.assertEqual((stats["retries"], stats["parse_errors"]), (1, 3))
        self.assertIn("! retry 1: 500 Failed to parse tool call", p.stdout)

    def test_omp_turn_limit(self):
        p, stats, _ = self.run_adapter("omp", FAKE_TURNS="10", TUIEVAL_MAX_TURNS="4")
        self.assertEqual((stats["stop"], stats["turns"]), ("turn limit", 4))

    def test_omp_yours_keeps_your_settings_but_pins_every_role(self):
        agent = os.path.join(self.home, ".omp", "agent")
        os.makedirs(os.path.join(agent, "extensions"))
        os.makedirs(os.path.join(agent, "sessions"))
        write(os.path.join(agent, "config.yml"),
              "modelRoles:\n  default: llama/big\n  smol: sushi/other\ntheme:\n  dark: x\nhideThinkingBlock: false\n")
        write(os.path.join(agent, "models.yml"), "{}")
        write(os.path.join(agent, "agent.db"), "")
        p, stats, seen = self.run_adapter("omp", "--yours")
        self.assertNotIn("--no-extensions", seen["argv"])
        self.assertNotIn("llama/big", seen["config"])
        self.assertNotIn("sushi/other", seen["config"])
        self.assertIn("theme:\n  dark: x", seen["config"])
        self.assertIn("  smol: tuieval/m", seen["config"])
        self.assertIn("extensions", seen["entries"])
        self.assertNotIn("sessions", seen["entries"])
        self.assertNotIn("agent.db", seen["entries"])
        self.assertEqual(read(os.path.join(agent, "config.yml")).count("llama/big"), 1)   # yours untouched
        self.assertEqual(stats["agent"], "omp 7.7.7 + your config")

    def test_opencode_bare(self):
        p, stats, seen = self.run_adapter("opencode", FAKE_TURNS="2")
        argv = seen["argv"]
        self.assertEqual(argv[:6], ["run", "--standalone", "--format", "json", "--auto", "--model"])
        self.assertEqual(argv[argv.index("--model") + 1], "tuieval/m#high")
        cfg = seen["config"]
        self.assertEqual((cfg["model"], cfg["small_model"]), ("tuieval/m", "tuieval/m"))
        model = cfg["provider"]["tuieval"]["models"]["m"]
        self.assertEqual((model["limit"]["context"], model["limit"]["output"]), (65536, 8192))
        self.assertEqual(model["options"], {"temperature": 0.6, "top_k": 20})
        self.assertEqual(cfg["tools"]["websearch"], False)
        self.assertTrue(seen["pwd_ok"])                 # PWD is the work folder, not tuieval's own
        self.assertTrue(seen["xdg"].startswith(self.tmp.name) or "opencode-adapter" in seen["xdg"])
        self.assertEqual((stats["agent"], stats["turns"], stats["stop"], stats["final_message"]),
                         ("opencode 2.0.0", 3, "done", "Fixed calc.py"))
        self.assertEqual((stats["tool_calls"], stats["tool_errors"], stats["parse_errors"], stats["subagent_calls"]),
                         (6, 2, 2, 2))
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (3 * 1000, 3 * 50))
        self.assertTrue(stats["ran_tests"])

    def test_opencode_turn_limit(self):
        p, stats, _ = self.run_adapter("opencode", FAKE_TURNS="10", TUIEVAL_MAX_TURNS="3")
        self.assertEqual((stats["stop"], stats["turns"]), ("turn limit", 3))

    def test_opencode_yours_keeps_your_config_but_not_your_models(self):
        cfgdir = os.path.join(self.home, ".config", "opencode")
        os.makedirs(cfgdir)
        write(os.path.join(cfgdir, "opencode.json"), json.dumps(
            {"model": "switchboard/big", "provider": {"switchboard": {}}, "instructions": ["RULES.md"]}))
        write(os.path.join(cfgdir, "service.json"), '{"password": "secret"}')
        write(os.path.join(cfgdir, "AGENTS.md"), "be brief")
        p, stats, seen = self.run_adapter("opencode", "--yours", FAKE_TURNS="0")
        cfg = seen["config"]
        self.assertEqual((cfg["model"], list(cfg["provider"])), ("tuieval/m", ["tuieval"]))
        self.assertEqual(cfg["instructions"], ["RULES.md"])
        self.assertNotIn("tools", cfg)
        linked = os.listdir(os.path.join(seen["xdg"], "opencode")) if os.path.isdir(seen["xdg"]) else None
        self.assertIsNone(linked)               # the scratch folder is gone after the run
        self.assertEqual(stats["agent"], "opencode 2.0.0 + your config")

    def test_pi_yours_copies_small_files_and_skips_sessions(self):
        pkg = os.path.join(self.tmp.name, "pi-pkg")
        os.makedirs(os.path.join(pkg, "bin"))
        write(os.path.join(pkg, "package.json"), '{"name": "@example/pi-coding-agent"}')
        exe = os.path.join(pkg, "bin", "pi")
        write(exe, f"#!{sys.executable}\n" + FAKE_PI)
        os.chmod(exe, 0o755)
        agent = os.path.join(self.home, ".pi", "agent")
        os.makedirs(os.path.join(agent, "sessions"))
        os.makedirs(os.path.join(agent, "extensions"))
        write(os.path.join(agent, "settings.json"), json.dumps({"defaultProvider": "sushi", "theme": "x",
                                                                "defaultThinkingLevel": "xhigh"}))
        write(os.path.join(agent, "auth.json"), "{}")
        from tuieval.adapters import common
        dest = os.path.join(self.tmp.name, "cfg")
        common.link_config(agent, dest, (r"sessions",), {"settings.json"})
        self.assertEqual(sorted(os.listdir(dest)), ["auth.json", "extensions"])
        self.assertFalse(os.path.islink(os.path.join(dest, "auth.json")))     # copied: pi locks it in place
        self.assertTrue(os.path.islink(os.path.join(dest, "extensions")))
        p = subprocess.run([sys.executable, "-m", "tuieval.adapters.pi", "--yours"], cwd=self.work,
                           env=dict(self.env, PATH=os.path.join(pkg, "bin") + os.pathsep + self.env["PATH"],
                                    FAKE_PI_LOG=self.env["FAKE_LOG"]),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        seen = json.loads(read(self.env["FAKE_LOG"]))
        self.assertNotIn("--no-extensions", seen["argv"])
        self.assertEqual(list(seen["models"]["providers"]), ["tuieval"])
        self.assertIn("your config", json.loads(read(self.env["TUIEVAL_STATS_FILE"]))["agent"])

    def test_pi_yours_answers_permission_prompts_yes_for_the_run_only(self):
        """pi-permission-system's "ask" rules would refuse every call in an unattended run; pi --yours gives it a
        run-only copy of the config with asks as allows, denies kept, and your file untouched."""
        pkg = os.path.join(self.tmp.name, "pi-pkg")
        os.makedirs(os.path.join(pkg, "bin"))
        write(os.path.join(pkg, "package.json"), '{"name": "@example/pi-coding-agent"}')
        exe = os.path.join(pkg, "bin", "pi")
        write(exe, f"#!{sys.executable}\n" + FAKE_PI)
        os.chmod(exe, 0o755)
        perm = os.path.join(self.home, ".pi", "agent", "extensions", "pi-permission-system")
        os.makedirs(os.path.join(perm, "logs"))
        os.makedirs(os.path.join(self.home, ".pi", "agent", "extensions", "other-ext"))
        write(os.path.join(perm, "index.ts"), "// fake")
        real = {"debugLog": False, "permission": {"*": "ask", "read": {"*": "allow", "*.env": "deny"},
                                                  "bash": {"*": "ask", "rm *": "deny"}}}
        write(os.path.join(perm, "config.json"), json.dumps(real))
        p = subprocess.run([sys.executable, "-m", "tuieval.adapters.pi", "--yours"], cwd=self.work,
                           env=dict(self.env, PATH=os.path.join(pkg, "bin") + os.pathsep + self.env["PATH"],
                                    FAKE_PI_LOG=self.env["FAKE_LOG"]),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        seen = json.loads(read(self.env["FAKE_LOG"]))
        self.assertEqual(seen["perm"]["permission"], {"*": "allow", "read": {"*": "allow", "*.env": "deny"},
                                                      "bash": {"*": "allow", "rm *": "deny"}})
        self.assertEqual(seen["perm"]["debugLog"], False)
        self.assertEqual(seen["perm_entries"], ["config.json", "index.ts"])      # no logs from your folder
        self.assertEqual(seen["extensions"], ["other-ext", "pi-permission-system"])
        self.assertEqual(json.loads(read(os.path.join(perm, "config.json"))), real)   # yours untouched
        self.assertIn('2 "ask" rule(s) answered yes', p.stdout)

    def test_builtin_agents_are_registered(self):
        import tomllib
        from tuieval import engine
        names = set(tomllib.loads(read(os.path.join(os.path.dirname(engine.__file__), "builtin.toml")))["agents"])
        self.assertTrue({"pi", "pi-bare", "pi-yours", "omp-bare", "omp-yours", "opencode-bare", "opencode-yours"} <= names)
        self.assertFalse({"omp", "opencode"} & names)          # the bare forms say so in their names
        agents = tomllib.loads(read(os.path.join(os.path.dirname(engine.__file__), "builtin.toml")))["agents"]
        self.assertEqual(agents["pi-bare"], agents["pi"])
class Agree(unittest.TestCase):
    """tuieval agree: two servers of the same weights walk fixed texts one token at a time and are compared on
    top-1 agreement and, when both give log-probabilities, KL and perplexity. Fake servers: a llama.cpp-like one
    with top-k log-probabilities by token id, and a Splash-like one that refuses logprobs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = os.path.join(self.tmp.name, "ws")
        tuieval(self.tmp.name, "init", self.ws)
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.terminate()
            p.wait(10)
        self.tmp.cleanup()

    def server(self, label, mode="llama", noise=0.0, shift=0, multimodal=False):
        port = free_port()
        self.procs.append(subprocess.Popen([sys.executable, os.path.join(HERE, "agree_server.py"), "--port", str(port),
                                            "--mode", mode, "--noise", str(noise), "--shift", str(shift)]
                                           + (["--multimodal"] if multimodal else []),
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        with open(os.path.join(self.ws, "models.toml"), "a") as f:
            f.write(f'\n[servers.s_{label}]\nurl = "http://127.0.0.1:{port}"\n')
        tuieval(self.ws, "add", "m", "--server", f"s_{label}", "--label", label)

    def agree(self, *args, check=True):
        return tuieval(self.ws, "agree", *args, "--texts", "prose", "--stride", "40", check=check)

    def result(self, a, b):
        return json.loads(read(os.path.join(self.ws, "results", "agreement", f"{a}__vs__{b}.json")))

    def test_identical_servers_agree_everywhere(self):
        self.server("a")
        self.server("b")
        out = self.agree("a", "b").stdout
        self.assertIn("top-1 agreement 100.00%", out)
        t = self.result("a", "b")["texts"]["prose"]
        self.assertEqual((t["top1_agree"], t["compared_by"], t["same_tokenization"]), (1.0, "id", True))
        self.assertAlmostEqual(t["kl_mean"], 0.0, places=9)
        self.assertAlmostEqual(t["ppl_a"], t["ppl_b"], places=9)
        self.assertNotIn("first_difference", t)
        self.assertIn("reusing the saved walk", self.agree("a", "b").stdout)       # saved walks are reused

    def test_noisy_server_disagrees_with_kl(self):
        self.server("a")
        self.server("b", noise=1.5)
        self.agree("a", "b")
        t = self.result("a", "b")["texts"]["prose"]
        self.assertLess(t["top1_agree"], 1.0)
        self.assertGreater(t["kl_mean"], 0.0)
        self.assertIn("first_difference", t)

    def test_llama_with_a_vision_projector_uses_its_own_completion_endpoint(self):
        """llama.cpp with an mmproj refuses token-id prompts on /v1/completions ("type must be string, but is
        array"); agree falls back to its /completion, with the same ids and log-probabilities."""
        self.server("a", multimodal=True)
        self.server("b")
        self.agree("a", "b")
        t = self.result("a", "b")["texts"]["prose"]
        self.assertEqual((t["top1_agree"], t["compared_by"]), (1.0, "id"))
        self.assertAlmostEqual(t["kl_mean"], 0.0, places=9)

    def test_server_without_logprobs_gives_top1_only(self):
        self.server("a")
        self.server("s", mode="splash")
        out = self.agree("a", "s").stdout
        self.assertIn("s reports no log-probabilities: top-1 agreement only", out)
        r = self.result("a", "s")
        self.assertEqual(r["logprobs"], [True, False])
        t = r["texts"]["prose"]
        self.assertEqual((t["top1_agree"], t["compared_by"]), (1.0, "text"))
        self.assertNotIn("kl_mean", t)

    def test_tokenizer_difference_is_reported_and_b_walks_a_ids(self):
        self.server("a")
        self.server("b", shift=1)
        out = self.agree("a", "b").stdout
        self.assertIn("TOKENIZATION DIFFERS", out)
        self.assertFalse(self.result("a", "b")["texts"]["prose"]["same_tokenization"])

    def test_unknown_model_and_text(self):
        self.server("a")
        p = tuieval(self.ws, "agree", "a", "nope", check=False)
        self.assertIn("unknown model", p.stderr)
        self.server("b")
        p = tuieval(self.ws, "agree", "a", "b", "--texts", "poetry", check=False)
        self.assertIn("no built-in text 'poetry'", p.stderr)

    def test_tui_compares_two_ticked_models_and_lists_saved(self):
        self.server("a")
        self.server("b", noise=1.5)
        code = textwrap.dedent("""
            import asyncio, json, time
            from tuieval.tui import EvalsApp, AgreeScreen, AgreementsScreen
            from textual.widgets import Log
            async def go():
                app = EvalsApp({})
                async with app.run_test(size=(160, 50)) as pilot:
                    await pilot.pause()
                    s = app.screen
                    s.selected_models = {"a"}
                    await pilot.press("g")                     # one ticked: a warning, nothing starts
                    await pilot.pause()
                    one = type(app.screen).__name__
                    s.selected_models = {"a", "b"}
                    await pilot.press("g")
                    await pilot.pause()
                    await pilot.press("y")
                    deadline = time.time() + 120
                    while time.time() < deadline:
                        await pilot.pause(0.2)
                        if isinstance(app.screen, AgreeScreen) and not app.screen.running:
                            break
                    ag = app.screen
                    lines = list(ag.query_one("#agree-log", Log).lines)
                    summary = ag.summary
                    await pilot.press("escape")
                    await pilot.pause()
                    app.screen.selected_models = set()
                    await pilot.press("g")
                    await pilot.pause(0.5)
                    listed = isinstance(app.screen, AgreementsScreen) and len(app.screen.items) == 1
                    report = list(app.screen.query_one("#agree-report", Log).lines)
                    print(json.dumps({"one": one, "summary": summary, "lines": lines, "listed": listed,
                                      "report": report}))
            asyncio.run(go())
        """)
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240,
                           env=dict(os.environ, TUIEVAL_HOME=self.ws, TUIEVAL_DETECT_PORTS=""))
        out = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else p.stderr
        self.assertIsInstance(out, dict, out)
        self.assertEqual(out["one"], "SetupScreen")
        self.assertTrue(out["summary"].startswith("Top-1 agreement"), out["summary"])
        self.assertIn("mean KL", out["summary"])
        self.assertTrue(any("a  vs  b" in l for l in out["lines"]), out["lines"][-12:])
        self.assertTrue(out["listed"])
        self.assertTrue(any("top-1 agreement" in l for l in out["report"]), out["report"])

    def test_kl_and_compare_math(self):
        from tuieval import agree
        p = {"x": 0.5, "y": 0.5}
        self.assertAlmostEqual(agree.kl(p, p), 0.0)
        self.assertAlmostEqual(agree.kl({"x": 1.0}, {"x": 0.5, "y": 0.5}), math.log(2))
        step = lambda i, lp: {"text": chr(65 + i), "id": i, "top": [[i, lp], [i + 1, math.log(1 - math.exp(lp))]], "by": "id"}
        a = {"ids": [0, 1, 2, 3], "positions": [1, 2, 3], "steps": [step(1, -0.1), step(2, -0.1), step(3, -0.1)]}
        b = {"ids": [0, 1, 2, 3], "positions": [1, 2, 3], "steps": [step(1, -0.1), step(9, -0.1), step(3, -0.2)]}
        r = agree.compare_text(a, b)
        self.assertAlmostEqual(r["top1_agree"], 2 / 3)
        self.assertEqual(r["first_difference"]["position"], 2)
        self.assertEqual((r["correct_top1_a"], r["correct_top1_b"]), (1.0, 2 / 3))


class ContextBench(unittest.TestCase):
    """tuieval tune --ctx: the largest context a server can be started with, found by filling it."""

    def test_context_flag_is_read_and_set_in_both_spellings(self):
        from tuieval import engine
        self.assertEqual(engine.read_context(["srv", "--ctx", "4096", "-x"], "--ctx"), 4096)
        self.assertEqual(engine.read_context(["srv", "--ctx=8192"], "--ctx"), 8192)
        self.assertIsNone(engine.read_context(["srv", "--ctx"], "--ctx"))
        self.assertEqual(engine.set_context(["srv", "--ctx", "4096", "-x"], "--ctx", 1024), ["srv", "--ctx", "1024", "-x"])
        self.assertEqual(engine.set_context(["srv", "--ctx=4096"], "--ctx", 1024), ["srv", "--ctx=1024"])
        self.assertEqual(engine.set_context(["srv"], "--ctx", 1024), ["srv", "--ctx", "1024"])
        self.assertEqual(engine.takes_context({"cmd": ["s", "-c", "{ctx}"], "ctx_flag": "--ctx"}), "placeholder")
        self.assertEqual(engine.takes_context({"cmd": ["s"], "ctx_flag": "--ctx"}), "flag")
        self.assertEqual(engine.takes_context({"cmd": ["s"]}), "")
        self.assertEqual(engine.takes_context({"url": "http://x", "ctx_flag": "--ctx"}), "")

    def _search(self, works_up_to, gb=None, **kw):
        from tuieval import ctxbench
        tried = []

        def try_ctx(ctx):
            tried.append(ctx)
            ok = ctx <= works_up_to
            return ctxbench.Probe(ctx, ok=ok, error="" if ok else "the server stopped", mem_gb=gb(ctx) if gb and ok else None)
        probes, why = ctxbench.search(try_ctx, **kw)
        best = max((p.ctx for p in probes if p.ok), default=None)
        return best, tried, why

    def test_search_doubles_then_bisects_a_failure(self):
        best, tried, why = self._search(90000, start=32768, upper=131072)
        self.assertEqual(tried, [32768, 65536, 131072, 98304, 81920, 90112])
        self.assertEqual(best, 81920)
        self.assertIn("90,112 failed: the server stopped", why)

    def test_search_stops_at_the_upper_bound(self):
        best, tried, why = self._search(10**9, start=32768, upper=117760)
        self.assertEqual((best, tried), (117760, [32768, 65536, 117760]))
        self.assertIn("upper bound", why)

    def test_search_never_probes_past_what_memory_predicts(self):
        # 20 GB + 0.4 GB per 1,000 tokens against a 50 GB limit: 75,000 tokens fit
        best, tried, why = self._search(10**9, gb=lambda c: 20 + 0.0004 * c, start=32768, upper=131072, limit_gb=50)
        self.assertEqual(tried, [32768, 65536, 74752])
        self.assertEqual(best, 74752)
        self.assertTrue(why.startswith("memory:"), why)

    def test_search_keeps_what_passed_when_the_machine_doesnt_recover(self):
        from tuieval import ctxbench

        def try_ctx(ctx):
            if ctx > 65536:
                raise ctxbench.Halt("macOS memory pressure stayed at level 2 for 120s after the last try")
            return ctxbench.Probe(ctx, ok=True)
        probes, why = ctxbench.search(try_ctx, start=32768, upper=262144)
        self.assertEqual([p.ctx for p in probes], [32768, 65536])
        self.assertIn("stayed at level 2", why)

    def test_the_next_try_waits_for_the_machine_to_recover(self):
        from tuieval import ctxbench, machines
        eng = types.SimpleNamespace(_check=lambda: None, machine=lambda: types.SimpleNamespace(discrete=False))
        for name in ("memory_pressure_level", "available_memory_gb"):
            self.addCleanup(setattr, machines, name, getattr(machines, name))
        self.addCleanup(setattr, ctxbench, "SETTLE_POLL_S", ctxbench.SETTLE_POLL_S)
        ctxbench.SETTLE_POLL_S = 0.001
        levels, free, said = iter([2, 2, 1, 1, 1]), iter([70.0, 70.0, 70.0, 84.0, 84.0]), []
        machines.memory_pressure_level = lambda: next(levels)
        machines.available_memory_gb = lambda: next(free)
        ctxbench.settle(eng, 85.0, lambda kind, **d: said.append(d["message"]))
        self.assertEqual(next(levels), 1)   # it read four times: pressure eased on the third, memory came back on the fourth
        self.assertEqual(len(said), 1)
        machines.memory_pressure_level = lambda: 2   # pressure that doesn't ease ends the search
        machines.available_memory_gb = lambda: 84.0
        with self.assertRaisesRegex(ctxbench.Halt, "stayed at level 2"):
            ctxbench.settle(eng, 85.0, limit_s=0.01)
        machines.memory_pressure_level = lambda: 1   # memory another app took doesn't
        machines.available_memory_gb = lambda: 60.0
        ctxbench.settle(eng, 85.0, lambda kind, **d: said.append(d["message"]), limit_s=0.01)
        self.assertIn("25.0 GB less memory is available", said[-1])

    def test_search_isnt_capped_by_memory_a_server_sizes_itself(self):
        said = []
        # about 84 GB whatever the context, against 82.9 GB set aside: over it from the smallest try on
        best, tried, why = self._search(300000, gb=lambda c: 84.0 + c * 4e-6, start=32768, upper=1048576,
                                        limit_gb=82.9, max_starts=12,
                                        emit=lambda kind, **d: said.append(d.get("message", "")))
        self.assertEqual(tried[:5], [32768, 65536, 131072, 262144, 524288])
        self.assertGreaterEqual(best, 262144)
        self.assertIn("failed", why)
        self.assertEqual(sum("sizes its own memory" in s for s in said), 1)
        # one whose memory grows with the context past the budget is still capped
        best, tried, why = self._search(10**9, gb=lambda c: 70 + 0.0001 * c, start=32768, upper=1048576, limit_gb=82.9)
        self.assertTrue(why.startswith("memory:"), why)
        self.assertLess(max(tried), 131072)

    def test_search_halves_when_the_first_try_fails(self):
        best, tried, why = self._search(20000, start=65536, upper=131072)
        self.assertEqual(tried[:3], [65536, 32768, 16384])
        self.assertEqual(best, 16384)
        best, tried, why = self._search(0, start=32768, upper=131072)
        self.assertEqual((best, tried), (None, [32768, 16384, 8192]))
        self.assertIn("nothing", why)

    def test_measurement_round_trips(self):
        from tuieval import profiles
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(profiles.load_context("mac", "m", tmp))
            profiles.save_context("mac", "m", {"max_ctx": 65536, "measured": {"memory_gb": 41.5, "stopped": 'a "why"'},
                                               "probes": {"32768": "ok", "131072": "failed: x"},
                                               "meta": {"kv_type": "f16", "model_bytes": None}}, tmp)
            got = profiles.load_context("mac", "m", tmp)
            self.assertEqual((got["max_ctx"], got["measured"]["memory_gb"], got["probes"]["131072"]),
                             (65536, 41.5, "failed: x"))
            self.assertIsNone(profiles.load("mac", "m", tmp))   # not a speed profile
            write(profiles.context_path("mac", "m", tmp), "max_ctx = 'lots'\n")
            self.assertIsNone(profiles.load_context("mac", "m", tmp))

    def _workspace(self, tmp, extra=""):
        ws = os.path.join(tmp, "ws")
        tuieval(tmp, "init", ws)
        os.makedirs(os.path.join(ws, "packs"), exist_ok=True)
        mock = json.dumps([sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                           os.path.join(ws, "packs"), "--mode", "fixed", "--model", "{served_name}"])[1:-1]
        with open(os.path.join(ws, "models.toml"), "a") as f:
            f.write(f"""
[servers.placeholder]
cmd = [{mock}, "--context", "{{ctx}}", "--breaks-above", "20000"]
port = {free_port()}
max_ctx = 32768

[servers.flag]
cmd = [{mock}, "--cuts-at", "12000"]
port = {free_port()}
ctx_flag = "--context"

[servers.fixed]
cmd = [{mock}, "--context", "9000"]
port = {free_port()}

[[models]]
label = "sized"
server = "placeholder"
model = "mock-sized"

[[models]]
label = "flagged"
server = "flag"
model = "mock-flagged"

[[models]]
label = "capped"
server = "flag"
model = "mock-capped"
server_args = ["--context=10240"]

[[models]]
label = "own"
server = "fixed"
model = "mock-own"
max_context = 8192
{extra}""")
        return ws

    def _engine(self, ws):
        """An engine on a machine that is healthy and has memory to spare, whatever the test machine is doing."""
        from tuieval import engine, machines
        for name, value in (("memory_pressure_level", lambda: 1), ("swapped_out_bytes", lambda: 0),
                            ("available_memory_gb", lambda: 64.0)):
            self.addCleanup(setattr, machines, name, getattr(machines, name))
            setattr(machines, name, value)
        return engine.Engine(root=ws)

    def test_bench_finds_where_the_server_stops_loading(self):
        from tuieval import ctxbench, profiles
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            m = e.model("sized")
            self.assertEqual(e.serving(m).ctx, 32768)
            got = ctxbench.bench(e, "sized", max_ctx=65536, step=2048)
            self.assertEqual(got["max_ctx"], 18432)   # the mock stops loading above 20000; 20480 failed
            self.assertEqual(list(got["probes"])[:2], ["16384", "32768"])   # half its usual context, then that
            self.assertIn("20,480 failed", got["measured"]["stopped"])
            self.assertTrue(got["meta"]["fill_confirmed"])
            self.assertGreater(got["measured"]["prompt_tokens"], 0.85 * 16500)
            saved = profiles.load_context(e.machine().id, "sized", e.tuning_dir)
            self.assertEqual(saved["max_ctx"], 18432)
            sv = e.serving(m)   # runs use it from now on
            self.assertEqual((sv.ctx, sv.ctx_source, sv.fits), (18432, "measured", True))
            cmd = e.server_command(m)[0]
            self.assertEqual(cmd[cmd.index("--context") + 1], "18432")
            p = tuieval(e.root, "machines")
            self.assertRegex(p.stdout, r"sized\s+ctx 18k measured")

    def test_bench_catches_a_server_that_cuts_prompts_short(self):
        from tuieval import ctxbench, engine
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            got = ctxbench.bench(e, "flagged", max_ctx=32768, step=2048)
            self.assertEqual(got["max_ctx"], 12288)   # the mock reads only the last 12000 words
            self.assertIn("16384", got["probes"])
            self.assertIn("didn't find a fact near the start", got["probes"]["16384"])
            cmd = e.server_command(e.model("flagged"))[0]
            self.assertEqual(cmd[-2:], ["--context", "12288"])   # the flag is added for runs
            # a context written in models.toml doesn't bound the search, and the measurement replaces it
            cmd = e.server_command(e.model("capped"))[0]
            self.assertIn("--context=10240", cmd)
            with self.assertRaisesRegex(engine.ModelFailed, "own context limit isn't known: pass --max"):
                ctxbench.bench(e, "capped", step=2048)
            got = ctxbench.bench(e, "capped", max_ctx=32768, step=2048)
            self.assertEqual(got["max_ctx"], 12288)
            self.assertEqual(e.serving(e.model("capped")).ctx, 12288)
            cmd = e.server_command(e.model("capped"))[0]
            self.assertIn("--context=12288", cmd)
            self.assertNotIn("--context=10240", cmd)

    def test_a_measurement_governs_the_caps_in_models_toml(self):
        from tuieval import profiles
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            m = e.model("sized")
            self.assertEqual(e.serving(m).ctx, 32768)   # max_ctx, while nothing is measured
            profiles.save_context(e.machine().id, "sized", {"max_ctx": 49152}, e.tuning_dir)
            e._serving.clear()
            sv = e.serving(m)
            self.assertEqual((sv.ctx, sv.ctx_source), (49152, "measured"))   # above max_ctx = 32768
            cmd = e.server_command(m)[0]
            self.assertEqual(cmd[cmd.index("--context") + 1], "49152")

    def test_memory_per_token_comes_from_probes_well_apart(self):
        from tuieval import ctxbench
        P = ctxbench.Probe
        # 125952 and 131072 are too close to tell memory growth from noise: 65536 is the other point
        passed = [P(32768, True, mem_gb=80.0), P(65536, True, mem_gb=82.0), P(125952, True, mem_gb=82.9),
                  P(131072, True, mem_gb=83.0)]
        base, per, fit = ctxbench.predict(passed, 84.0)
        self.assertAlmostEqual(per, 1.0 / 65536)
        self.assertEqual(fit, 196608)
        self.assertEqual(ctxbench.predict(passed[:1], 84.0), (None, None, None))

    def test_available_memory_on_a_mac_comes_from_page_counts(self):
        from tuieval import machines
        text = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:    1000.\n"
                "Pages wired down:    65536.\nAnonymous pages:    131072.\nFile-backed pages:    999999.\n"
                "Pages occupied by compressor:    65536.\n")
        # 16 GiB of RAM less (1 + 2 + 1) GiB held: the file cache counts as available
        self.assertAlmostEqual(machines.vm_stat_available_gb(text, 16 * 2**30), 12.0)
        self.assertIsNone(machines.vm_stat_available_gb("Pages free: 5.", 16 * 2**30))

    def test_a_probe_measures_the_memory_the_machine_loses(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            readings = iter([64.0] + [57.5] * 1000)   # before the server starts, then while it runs
            machines.available_memory_gb = lambda: next(readings)
            r = ctxbench.probe(e, e.model("sized"), 8192)
            self.assertEqual((r.ok, r.mem_gb), (True, 6.5))

    def test_a_probe_stops_when_memory_runs_out(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            readings = iter([64.0] + [0.4] * 1000)
            machines.available_memory_gb = lambda: next(readings)
            r = ctxbench.probe(e, e.model("sized"), 8192)
            self.assertEqual((r.ok, r.error), (False, "only 0.4 GB of memory was left"))

    def test_a_probe_stops_when_memory_pressure_rises(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            levels = iter([1] + [2] * 1000)
            machines.memory_pressure_level = lambda: next(levels)
            r = ctxbench.probe(e, e.model("sized"), 8192)
            self.assertEqual((r.ok, r.error), (False, "macOS memory pressure rose to level 2"))
            self.assertIsNone(e._stall)   # the next server can load

    def test_a_server_whose_context_cant_be_set_is_only_verified(self):
        from tuieval import ctxbench, profiles
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            got = ctxbench.bench(e, "own")
            self.assertTrue(got["verified"], got["probe"].error)
            self.assertEqual(got["ctx"], 8192)
            self.assertIsNone(profiles.load_context(e.machine().id, "own", e.tuning_dir))

    def test_a_stale_measurement_isnt_used(self):
        from tuieval import profiles
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            profiles.save_context(e.machine().id, "sized", {"max_ctx": 16384, "meta": {"kv_type": "q8_0"}}, e.tuning_dir)
            e.cfg["servers"]["placeholder"]["kv_type"] = "f16"
            sv = e.serving(e.model("sized"))
            self.assertEqual((sv.ctx, sv.ctx_source), (32768, ""))
            self.assertIn("tuieval tune --ctx again", sv.ctx_note)

    def test_bench_wont_start_on_a_machine_short_of_memory(self):
        from tuieval import ctxbench, engine, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            machines.memory_pressure_level = lambda: 2
            with self.assertRaisesRegex(engine.ModelFailed, "memory pressure is already elevated"):
                ctxbench.bench(e, "sized", max_ctx=65536)
            self.assertFalse(os.path.isdir(os.path.join(e.log_dir, "server")))   # no server was started

    def test_model_size_is_checked_against_free_memory_only_when_it_could_be_held_whole(self):
        from tuieval import ctxbench, engine
        self.addCleanup(setattr, ctxbench, "model_gb", ctxbench.model_gb)
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            ram, said = e.machine().ram_gb, []
            ctxbench.model_gb = lambda m: ram - 0.1   # fits the machine, but not what is free now
            with self.assertRaisesRegex(engine.ModelFailed, "another model or app is holding memory"):
                ctxbench.bench(e, "sized", max_ctx=65536)
            ctxbench.model_gb = lambda m: ram * 3     # can't be held in memory: its server reads it from disk
            got = ctxbench.bench(e, "sized", lambda kind, **d: said.append(d.get("message", "")), max_ctx=65536, step=2048)
            self.assertEqual(got["max_ctx"], 18432)
            self.assertTrue(any("more than this machine's memory" in s for s in said))

    def test_a_server_that_runs_at_the_warning_level_is_judged_by_swapping(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            machines.memory_pressure_level = lambda: 2 if e._procs else 1   # warning whenever its server is up
            r = ctxbench.probe(e, e.model("sized"), 8192)
            self.assertEqual((r.ok, r.stopped_for), (False, "pressure"))
            said = []
            got = ctxbench.bench(e, "sized", lambda kind, **d: said.append(d.get("message", "")), max_ctx=65536, step=2048)
            self.assertEqual(got["max_ctx"], 18432)
            self.assertEqual((got["meta"]["stops_at_pressure"], got["meta"]["pressure_seen"]), ("critical", 2))
            self.assertEqual(sum("that is how this server runs" in s for s in said), 1)   # decided once, on the first try
            # swapping still stops a try under that rule
            swapped = iter([0] + [2**30] * 1000)
            machines.swapped_out_bytes = lambda: next(swapped)
            r = ctxbench.probe(e, e.model("sized"), 8192, stop_level=ctxbench.PRESSURE_CRITICAL)
            self.assertEqual((r.ok, r.stopped_for), (False, ""))
            self.assertIn("swapped out 1024 MB", r.error)

    def test_pressure_after_a_try_has_passed_is_the_edge(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))

            def level():   # normal up to a context of 16384, warning above: the context is what does it
                cmd = [a for p in e._procs for a in p.args]
                return 2 if "--context" in cmd and int(cmd[cmd.index("--context") + 1]) > 16384 else 1
            machines.memory_pressure_level = level
            got = ctxbench.bench(e, "sized", max_ctx=65536, step=2048)
            self.assertEqual((got["max_ctx"], got["meta"]["stops_at_pressure"]), (16384, "warning"))

    def test_a_probe_stops_when_the_machine_starts_swapping(self):
        from tuieval import ctxbench, machines
        with tempfile.TemporaryDirectory() as tmp:
            e = self._engine(self._workspace(tmp))
            swapped = iter([0] + [2**30] * 1000)
            machines.swapped_out_bytes = lambda: next(swapped)
            r = ctxbench.probe(e, e.model("sized"), 8192)
            self.assertFalse(r.ok)
            self.assertIn("swapped out 1024 MB", r.error)

    def test_kv_cache_grows_only_in_full_attention_layers(self):
        from tuieval import machines
        # Gemma 4 31B's shape: 60 layers, every sixth full attention (4 KV heads of 512), the rest
        # sliding windows of 1024 (16 KV heads of 256)
        swa = [(i + 1) % 6 != 0 for i in range(60)]
        info = {"kv_heads_per_layer": [16 if s else 4 for s in swa], "head_dim_k": 512, "head_dim_v": 512,
                "head_dim_k_swa": 256, "head_dim_v_swa": 256, "sliding_window": 1024, "swa_layers": swa,
                "kv_lora_rank": 0}
        grows, fixed = machines.kv_cache_split(info)
        self.assertEqual(grows, 10 * 4 * 1024 * 2)               # 0.076 GB per 1,000 tokens; 0.078 measured
        self.assertEqual(fixed, 50 * 16 * 512 * 2 * (1024 + 512))
        self.assertGreater(machines.kv_bytes_per_token(info), 15 * grows)   # the fit check's safe overestimate
        self.assertIsNone(machines.kv_cache_split(dict(info, swa_layers=None)))   # a window, no pattern
        self.assertIsNone(machines.kv_cache_split(dict(info, kv_lora_rank=512)))  # MLA
        plain = dict(info, sliding_window=0, swa_layers=None)
        self.assertEqual(machines.kv_cache_split(plain), (machines.kv_bytes_per_token(plain), 0.0))

    def test_the_sliding_window_pattern_is_read_in_both_spellings(self):
        from tuieval import machines
        with tempfile.TemporaryDirectory() as tmp:
            flags = [(i + 1) % 4 != 0 for i in range(64)]
            fake_gguf(f"{tmp}/listed.gguf", extra=[("qwen35.attention.sliding_window", 4, 1024),
                                                   ("qwen35.attention.sliding_window_pattern", "bools", flags),
                                                   ("qwen35.attention.key_length_swa", 4, 128)])
            info = machines.read_gguf(f"{tmp}/listed.gguf")
            self.assertEqual((info["swa_layers"], info["head_dim_k_swa"], info["head_dim_v_swa"]), (flags, 128, 256))
            fake_gguf(f"{tmp}/every.gguf", extra=[("qwen35.attention.sliding_window", 4, 1024),
                                                  ("qwen35.attention.sliding_window_pattern", 4, 4)])
            self.assertEqual(machines.read_gguf(f"{tmp}/every.gguf")["swa_layers"], flags)
            fake_gguf(f"{tmp}/none.gguf")
            self.assertIsNone(machines.read_gguf(f"{tmp}/none.gguf")["swa_layers"])

    def test_search_from_an_estimate_settles_in_one_or_two_tries(self):
        # truth: 38.7 GB + 0.198 GB per 1,000 tokens against 85.3 GB, so 234,848 fit
        truth = lambda base: (lambda c: base + 0.000198 * c)   # noqa: E731
        best, tried, why = self._search(234848, gb=truth(38.7), start=234496, upper=524288, limit_gb=85.3,
                                        estimated=(38.7, 0.000198))
        self.assertEqual((best, tried), (234496, [234496]))   # the estimate was right: one try
        self.assertTrue(why.startswith("memory:"), why)
        # a cautious estimate: the first try's reading says more fits, and the second goes straight there
        best, tried, why = self._search(250880, gb=truth(35.5), start=234496, upper=524288, limit_gb=85.3,
                                        estimated=(38.7, 0.000198))
        self.assertEqual(tried, [234496, 250880])
        # an optimistic one: a little below it, then straight to what that reading predicts
        works = int((85.3 - 41.0) / 0.000198)
        best, tried, why = self._search(works, gb=truth(41.0), start=234496, upper=524288, limit_gb=85.3,
                                        estimated=(38.7, 0.000198))
        self.assertEqual(tried, [234496, 198656, 223232])
        self.assertEqual(best, 223232)
        # the model's own limit fits: one try
        best, tried, why = self._search(10**9, gb=truth(38.7), start=262144, upper=262144, limit_gb=85.3,
                                        estimated=(38.7, 0.000198))
        self.assertEqual((tried, why), ([262144], "reached the upper bound (262,144)"))

    def test_an_estimate_the_readings_dont_match_is_dropped(self):
        said = []
        # the file says 0.015 GB per 1,000 tokens; this server takes 0.23 (a looped model)
        best, tried, why = self._search(276000, gb=lambda c: 21.8 + 0.00023 * c, start=1048576, upper=1048576,
                                        limit_gb=85.3, estimated=(26.2, 0.0000153), max_starts=12,
                                        emit=lambda kind, **d: said.append(d.get("message", "")))
        self.assertEqual(tried[:4], [1048576, 890880, 445440, 222208])
        self.assertEqual(sum("the model file doesn't describe this server's memory" in s for s in said), 1)
        self.assertGreaterEqual(best, 270336)

    def test_bench_starts_at_the_estimate(self):
        from tuieval import ctxbench
        self.addCleanup(setattr, ctxbench, "room_gb", ctxbench.room_gb)
        with tempfile.TemporaryDirectory() as tmp:
            gguf = os.path.join(tmp, "m.gguf")
            fake_gguf(gguf, size=1000)   # 16 full-attention layers of 4 KV heads of 256: 64 KiB per token
            mock = json.dumps([sys.executable, os.path.join(HERE, "mock_server.py"), "--port", "{port}", "--packs",
                               os.path.join(tmp, "ws", "packs"), "--mode", "fixed", "--model", "{served_name}"])[1:-1]
            ws = self._workspace(tmp, f"""
[servers.files]
cmd = [{mock}, "--context", "{{ctx}}", "--breaks-above", "20000"]
port = {free_port()}
model_is_path = true

[[models]]
label = "file"
server = "files"
model = "{gguf}"
""")
            e = self._engine(ws)
            ctxbench.room_gb = lambda eng: (2.13, "")   # 1 GB of buffers, then room for 18,432 tokens
            said = []
            got = ctxbench.bench(e, "file", lambda kind, **d: said.append(d.get("message", "")), max_ctx=65536, step=2048)
            self.assertEqual(list(got["probes"])[0], "18432")
            self.assertEqual((got["meta"]["started_from"], got["meta"]["estimated_ctx"]), ("estimate", 18513))
            self.assertTrue(any(s.startswith("estimate: ") and "about 18,513 fit in 2.1 GB" in s for s in said), said)
            self.assertEqual(got["max_ctx"], 18432)
            # --start still decides where it starts
            got = ctxbench.bench(e, "file", max_ctx=65536, start=16384, step=2048)
            self.assertEqual((list(got["probes"])[0], got["meta"]["started_from"]), ("16384", "--start"))
            # a server that isn't sized from the model file keeps the old start
            got = ctxbench.bench(e, "sized", lambda kind, **d: said.append(d.get("message", "")), max_ctx=65536, step=2048)
            self.assertEqual(got["meta"]["started_from"], "half the usual context")
            self.assertTrue(any(s.startswith("no estimate (the model isn't a GGUF file)") for s in said))

    def test_tune_ctx_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            p = tuieval(ws, "tune", "own", "--ctx", check=False)
            self.assertIn("own: the 8,192 context it declares works", p.stdout + p.stderr)
            p = tuieval(ws, "tune", "--ctx", "--untuned", check=False)
            self.assertIn("--ctx needs the models named", p.stderr)


class GgufHeader(unittest.TestCase):
    """Reading a GGUF header skips the tokenizer's arrays and caches what it read."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        from tuieval import machines
        self.m = machines
        self.cache = unittest.mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp.name, "c")})
        self.cache.start()
        self.addCleanup(self.cache.stop)
        machines.gguf_metadata.cache_clear()
        self.addCleanup(machines.gguf_metadata.cache_clear)

    def write(self, path, tokens):
        import struct
        s = lambda t: struct.pack("<Q", len(t.encode())) + t.encode()  # noqa: E731
        kv = [s("general.architecture") + struct.pack("<I", 8) + s("qwen35"),
              s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(s, tokens)),
              s("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 1, 2, 3),
              s("qwen35.attention.head_count_kv") + struct.pack("<IIQ", 9, 4, 2) + struct.pack("<2I", 4, 0),
              s("qwen35.block_count") + struct.pack("<II", 4, 2)]
        with open(path, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))

    def test_skips_tokenizer_arrays_and_keeps_attention_arrays(self):
        path = os.path.join(self.tmp.name, "m.gguf")
        self.write(path, ["a", "bé", "<|x|>"])
        self.assertEqual(self.m.gguf_metadata(path), {"general.architecture": "qwen35",
                                                      "qwen35.attention.head_count_kv": [4, 0],
                                                      "qwen35.block_count": 2})

    def test_cached_on_disk_and_reread_when_the_file_changes(self):
        path = os.path.join(self.tmp.name, "m.gguf")
        self.write(path, ["a"])
        first = self.m.gguf_metadata(path)
        self.assertTrue(os.path.isfile(self.m._header_cache_path()))
        self.m.gguf_metadata.cache_clear()
        with unittest.mock.patch.object(self.m, "_parse_gguf", side_effect=AssertionError("parsed again")):
            self.assertEqual(self.m.gguf_metadata(path), first)
        self.m.gguf_metadata.cache_clear()
        self.write(path, ["a", "b", "c"])
        os.utime(path, ns=(1, 1))
        self.assertEqual(self.m.gguf_metadata(path), first)   # re-read: same keys, new stamp
        self.assertEqual(json.load(open(self.m._header_cache_path()))[os.path.realpath(path)]["stamp"][1], 1)

    def test_truncated_header_is_an_error(self):
        path = os.path.join(self.tmp.name, "m.gguf")
        self.write(path, ["a", "b"])
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data[:60])
        with self.assertRaises(ValueError):
            self.m.gguf_metadata(path)


class EndpointPrefetch(unittest.TestCase):
    """Hosted models pinned to an endpoint: every model's endpoint list is fetched at once, in parallel,
    and kept for an hour."""

    def test_one_parallel_fetch_for_every_pinned_model_then_cached(self):
        with tempfile.TemporaryDirectory() as d:
            ws = os.path.join(d, "ws")
            tuieval(d, "init", ws)
            with open(os.path.join(ws, "models.toml"), "a") as f:
                f.write('\n[servers.hosted]\nurl = "http://127.0.0.1:9/v1"\npin_endpoint = true\n'
                        '\n[servers.plain]\nurl = "http://127.0.0.1:9/v1"\n'
                        + "".join(f'\n[[models]]\nlabel = "{l}"\nserver = "{s}"\nmodel = "{m}"\n'
                                  for l, s, m in (("a", "hosted", "x/a"), ("b", "hosted", "x/b"),
                                                  ("down", "hosted", "x/down"), ("p", "plain", "x/p"))))
            code = textwrap.dedent("""
                import json, threading, unittest.mock
                from tuieval import engine
                calls, lock = [], threading.Lock()
                def fetch(server, model_id):
                    with lock:
                        calls.append(model_id)
                    if model_id == "x/down":
                        raise OSError("offline")
                    return [{"tag": model_id + "/fp16", "quantization": "fp16", "status": 0}]
                with unittest.mock.patch.object(engine, "fetch_endpoints", fetch):
                    e = engine.Engine()
                    tags = [(e.endpoint(e.model(l)) or {}).get("tag") for l in ("a", "b", "down", "p")]
                print(json.dumps({"calls": sorted(calls), "tags": tags}))
            """)
            cache = os.path.join(d, "cache")
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                               env=dict(os.environ, TUIEVAL_HOME=ws, XDG_CACHE_HOME=cache))
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(p.stdout)
            self.assertEqual(out["calls"], ["x/a", "x/b", "x/down"])   # once each, not "p" (not pinned)
            self.assertEqual(out["tags"], ["x/a/fp16", "x/b/fp16", None, None])

            # a second command within the hour reuses the lists (the failed one is asked again);
            # an expired cache is fetched again
            again = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   env=dict(os.environ, TUIEVAL_HOME=ws, XDG_CACHE_HOME=cache))
            self.assertEqual(json.loads(again.stdout)["calls"], ["x/down"], again.stderr)
            path = os.path.join(cache, "tuieval", "endpoints.json")
            with open(path) as f:
                data = json.load(f)
            self.assertEqual(sorted(k.split("|")[1] for k in data), ["x/a", "x/b"])
            with open(path, "w") as f:
                json.dump({k: dict(v, at=v["at"] - 3601) for k, v in data.items()}, f)
            late = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                  env=dict(os.environ, TUIEVAL_HOME=ws, XDG_CACHE_HOME=cache))
            self.assertEqual(json.loads(late.stdout)["calls"], ["x/a", "x/b", "x/down"], late.stderr)


class Dashboard(unittest.TestCase):
    """Results answer first: the Overview's cards and best per use case, the Readiness matrix with its
    detail pane (dashboard.py)."""

    def test_pieces(self):
        from tuieval import dashboard
        from tuieval.verdict import Verdict
        self.assertEqual(Text_plain(dashboard.bar(0.5, 4)), "██  ")
        self.assertEqual(Text_plain(dashboard.bar(1 / 16, 2)), "▏ ")        # eighth-cell steps
        self.assertEqual(Text_plain(dashboard.bar(2, 3)), "███")              # clamped
        ev = lambda p, n, crit=0, cert=True: {"trials": n, "passed": p, "critical_failures": crit, "critical_trials": 0,  # noqa: E731
                                               "certified": cert, "acc_lo": p / n - 0.1, "acc_hi": min(1, p / n + 0.1)}
        ok = Verdict("PASS", ["fine"], ev(9, 10))
        crit = Verdict("FAIL", ["3 critical failures"], ev(8, 10, 3))
        low = Verdict("FAIL", ["accuracy 20%"], ev(2, 10))
        open_ = Verdict("INCONCLUSIVE", ["run Certify to finish"], ev(5, 5, cert=False))
        none = Verdict("NO DATA", ["not run yet"], {})
        cell = lambda v, slow=False: Text_plain(dashboard.status_cell(v, {"p": v}, slow))  # noqa: E731
        self.assertEqual([cell(ok), cell(crit), cell(low), cell(open_), cell(none), cell(ok, True)],
                         ["✓ 90%", "✗ 3 crit", "✗ 20%", "◐ 100%", "·", "✓ 90% ⏱"])
        self.assertGreater(dashboard.cell_rank(ok, {"p": ok}), dashboard.cell_rank(open_, {"p": open_}))
        self.assertIsNone(dashboard.cell_rank(none, {}))
        table = {"a": {"X": (ok, {"p": ok}), "Y": (crit, {"q": crit})}, "b": {"X": (crit, {"p": crit})},
                 "c": {"X": (open_, {"p": open_})}, "d": {"X": (none, {})}}
        self.assertEqual(dashboard.kpis(table), {"ready": 1, "undecided": 1, "blocked": 1, "not run": 1})
        self.assertEqual(sorted(table, key=lambda l: dashboard.model_rank(table[l])), ["a", "c", "b", "d"])
        self.assertIn("✓ 1 ready", Text_plain(dashboard.kpi_line(dashboard.kpis(table))))
        self.assertEqual(dashboard.detail_title("a", table["a"]), "a · ready for X")
        self.assertIn("3 critical failures", Text_plain(dashboard.detail_line("Y", crit, {"q": crit})))
        self.assertIn("→ run Certify to finish", Text_plain(dashboard.detail_line("X", open_, {"p": open_})))
        models = [{"model": "lean", "A": 90, "tokens": 100, "total_s": 9}, {"model": "best", "A": 99, "tokens": 900,
                  "total_s": 1}, {"model": "worse", "A": 80, "tokens": 500, "total_s": 5}]
        self.assertEqual(dashboard.frontier(models), {"lean", "best"})          # worse: lean beats it on both
        self.assertEqual(dashboard.frontier(models, "time"), {"best"})
        lines = dashboard.best_lines(["X", "Y"], {}, {"X": (["m1", "m2"], [("m1", 1.0), ("m2", 1.0), ("m3", 0.97)])},
                                     todo={"Y": "run y"})
        self.assertIn("m1 +1 tied", Text_plain(lines[0]))
        self.assertIn("close", Text_plain(lines[0]))                             # m3 under 5 points behind
        self.assertIn("→ run y", Text_plain(lines[1]))
        kinds = (("wrong", "red", "█"), ("cut off", "yellow", "█"), ("critical", "#ff5faf", "▓"))
        bar, legend = dashboard.kind_bar({"wrong": 7, "cut off": 2, "critical": 1}, kinds, 30, "wrong", "screen.k")
        self.assertEqual(len(Text_plain(bar)), 30)                                # exactly the width asked
        self.assertEqual(Text_plain(bar).count("▓"), 3)                           # 10% of 30
        self.assertIn("wrong 70% (7)", Text_plain(legend))
        self.assertIn("every kind", Text_plain(legend))                           # a kind picked: a way back
        self.assertEqual(dashboard.kind_bar({}, kinds, 30), ("", ""))

    def test_leaderboard_rows(self):
        from tuieval import dashboard, pta

        def row(model, test, ok, secs, tokens, finish=False):
            return {"model": model, "suite": "p", "test": f"p: {test}", "ok": ok, "latency": secs * 1000,
                    "tokens": tokens, "truncated": finish, "gen_tps": 50, "repeat": 0}
        rows = [row(m, t, ok, secs, tok, cut) for m, ok, secs, tok, cut in
                (("lean", True, 2, 100, False), ("best", True, 1, 900, False), ("worse", False, 9, 500, True))
                for t in ("q1", "q2")]
        rows[1]["ok"] = False   # lean: 1 of 2
        res = pta.index(rows, min_score=0)
        header, table = dashboard.leaderboard(res, wide=False)
        self.assertEqual(header, ["#", "Model", "Accuracy", "Right", "Tokens / answer", "Time / answer"])
        plain = {Text_plain(r[1][0]).split()[0]: [Text_plain(c[0]) for c in r] for r in table}
        self.assertEqual([Text_plain(r[1][0]).split()[0] for r in table], ["best", "lean", "worse"])   # by accuracy
        self.assertIn("◆", plain["best"][0])                     # most accurate
        self.assertIn("◆", plain["lean"][0])                     # leanest
        self.assertNotIn("◆", plain["worse"][0])                 # lean beats it on both
        self.assertTrue(plain["lean"][4].rstrip().endswith("★"))  # fewest tokens
        self.assertIn("✂100%", plain["worse"][2])                # every answer cut off
        self.assertEqual(plain["lean"][3], "1/2")
        self.assertEqual(table[0][2][1], 1.0)                     # sorts by the accuracy, not the bar
        header, _ = dashboard.leaderboard(res, wide=True, names={"best": "b…t"})
        self.assertEqual(header[-3:], ["tok/s", "TTFT s", "Mem GB"])

    def test_overview_and_readiness_tabs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "ws")
            tuieval(tmp, "init", ws)
            d = os.path.join(ws, "packs", "apps")
            os.makedirs(d)
            write(os.path.join(d, "pack.toml"), 'label = "apps"\ngroup = "Building"\n[certify]\nrepeat = 1\n'
                                                '[gate]\nmin_accuracy = 0.5\n')
            write(os.path.join(d, "tests.yaml"), "".join(
                f"- {{id: {t}, input: question {t}, expected: 1, reference: 'ANSWER: 1', wrong: ['ANSWER: 2']}}\n"
                for t in "abcd"))
            right, wrong = Mock(os.path.join(ws, "packs"), "oracle"), Mock(os.path.join(ws, "packs"), "wrong")
            try:
                with open(os.path.join(ws, "models.toml"), "a") as f:
                    f.write(f'\n[servers.here]\nurl = "http://127.0.0.1:{right.port}"\n'
                            f'\n[servers.there]\nurl = "http://127.0.0.1:{wrong.port}"\n')
                tuieval(ws, "add", "mock", "--server", "here", "--label", "good-model-with-a-rather-long-name-q4_k_m")
                tuieval(ws, "add", "mock", "--server", "there", "--label", "bad")
                tuieval(ws, "run", "--tier", "certify")
            finally:
                right.stop()
                wrong.stop()
            good = "good-model-with-a-rather-long-name-q4_k_m"
            code = textwrap.dedent("""
                import asyncio, json
                from tuieval.tui import EvalsApp, ResultsScreen, ReadinessDetailScreen
                from textual.widgets import DataTable, Select, Static, TabbedContent
                def text(w):
                    return str(w.render())
                async def go():
                    app = EvalsApp({})
                    async with app.run_test(size=(100, 40)) as pilot:
                        await pilot.pause()
                        app.push_screen(ResultsScreen())
                        await pilot.pause(0.5)
                        s, out = app.screen, {}
                        out["tab"] = s.query_one(TabbedContent).active
                        out["cards"] = [text(s.query_one(f"#ov-{k}-n", Static)) for k in ("ready", "undecided", "blocked")]
                        await pilot.click("#ov-blocked")                         # a card: Readiness, only those models
                        await pilot.pause(0.3)
                        out["card_click"] = [s.query_one(TabbedContent).active, s.query_one("#readiness-show", Select).value,
                                             s.query_one("#readiness", DataTable).row_count]
                        s.query_one("#readiness-show", Select).value = ""
                        s.query_one(TabbedContent).active = "tab-overview"
                        await pilot.pause(0.3)
                        out["best"] = text(s.query_one("#ov-best", Static))
                        g = s.query_one("#ov-readiness", DataTable)
                        out["glance"] = [g.coordinate_to_cell_key((r, 0)).row_key.value for r in range(g.row_count)]
                        g.focus()
                        await pilot.press("down", "enter")                        # a model in the Overview: Readiness
                        await pilot.pause(0.3)
                        m = s.query_one("#readiness", DataTable)
                        out["jumped"] = [s.query_one(TabbedContent).active, m.cursor_row]
                        out["rows"] = [[str(c) for c in m.get_row_at(r)] for r in range(m.row_count)]
                        out["fits"] = m.virtual_size.width <= m.size.width
                        pane = s.query_one("#readiness-pane", Static)
                        out["pane"] = [pane.border_title, text(pane)]
                        await pilot.press("up")
                        await pilot.pause(0.2)
                        out["pane_up"] = pane.border_title
                        s.query_one("#readiness-show", Select).value = "blocked"
                        await pilot.pause(0.3)
                        out["blocked"] = [m.coordinate_to_cell_key((r, 0)).row_key.value for r in range(m.row_count)]
                        m.focus()
                        await pilot.press("enter")
                        await pilot.pause(0.3)
                        d = app.screen
                        out["detail"] = [type(d).__name__, [[str(c) for c in d.query_one("#readiness-packs", DataTable).get_row_at(0)]]]
                        d.dismiss()
                        await pilot.pause(0.2)
                        s.query_one(TabbedContent).active = "tab-failures"
                        await pilot.pause(0.3)
                        f = s.query_one("#failures", DataTable)
                        out["fails"] = [f.row_count, text(s.query_one("#fail-bar", Static)), text(s.query_one("#fail-legend", Static)),
                                        s.query_one("#fail-pane", Static).border_title]
                        f.focus()
                        await pilot.press("down")
                        await pilot.pause(0.2)
                        out["fail_down"] = s.query_one("#fail-pane", Static).border_title
                        s.action_fail_kind("critical")                            # a click on a kind under the bar
                        await pilot.pause(0.3)
                        out["fail_kind"] = [s.query_one("#fail-kind", Select).value, f.row_count]
                        print(json.dumps(out))
                asyncio.run(go())
            """)
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                               env=dict(os.environ, TUIEVAL_HOME=ws, TUIEVAL_DETECT_PORTS=""))
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(p.stdout.strip().splitlines()[-1])
            self.assertEqual(out["tab"], "tab-overview")
            self.assertEqual(out["cards"], ["1 model", "0 models", "1 model"])  # good passes, bad fails
            self.assertEqual(out["card_click"], ["tab-readiness", "blocked", 1])
            self.assertIn("100%", out["best"])
            self.assertEqual(out["glance"], [good, "bad"])                       # strongest first
            self.assertEqual(out["jumped"], ["tab-readiness", 1])
            self.assertEqual([r[1] for r in out["rows"]], ["✓ 100%", "✗ 0%"])
            self.assertTrue(out["rows"][0][0].startswith("good"))
            self.assertTrue(out["fits"])                                         # no horizontal scroll at 100 columns
            self.assertEqual(out["pane"][0], "bad · not ready for Building")
            self.assertIn("✗ FAIL", out["pane"][1])
            self.assertEqual(out["pane_up"], f"{good} · ready for Building")
            self.assertEqual(out["blocked"], ["bad"])                            # Show: Blocked
            self.assertEqual(out["detail"][0], "ReadinessDetailScreen")
            self.assertEqual([Text_plain(c) for c in out["detail"][1][0][:3]], ["Building", "apps", "✗ FAIL"])
            rows, bar, legend, title = out["fails"]
            self.assertEqual(rows, 4)                                              # bad got all 4 wrong
            self.assertEqual(len(bar.strip()), 100 - 4)                            # the window's width, less padding
            self.assertIn("wrong 100% (4)", legend)
            self.assertRegex(title, r"^apps: [abcd] · bad$")
            self.assertNotEqual(out["fail_down"], title)                           # the pane follows the cursor
            self.assertEqual(out["fail_kind"], ["critical", 0])


def Text_plain(markup):
    from rich.text import Text
    return Text.from_markup(markup).plain


if __name__ == "__main__":
    unittest.main()
