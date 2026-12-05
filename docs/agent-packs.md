# Agent packs

An ordinary pack sends one prompt and grades one answer. That ranks models fairly, but it can't show how a model does inside a coding agent: reading files, editing them, running the tests, reacting to failures and deciding when it's done. An **agent pack** tests that.

Each test is a small project with a task. tuieval serves the model as for any other pack, hands a scratch copy of the project to a command-line agent you choose, and grades what the agent leaves behind with tests. Results show up beside your other packs.

## How a task runs

1. **Copy the project.** The task's `repo/` is copied to a scratch folder and committed to git, so the agent's changes can be shown as a diff.
2. **Run the agent.** Its command runs in that folder. Every line it prints shows live in the run screen.
3. **Stop it at the time limit.** The agent is stopped at the task's time limit (`minutes`). It keeps to the turn limit (`max_turns`) itself.
4. **Grade the folder** with pytest. Two sets of tests run:
   - the task's **original** visible tests. If the agent edits or deletes them, it gains nothing, and the edit is recorded;
   - its **hidden** tests, which the agent never sees.

   The task passes when every test passes. Its score is the share of hidden tests passed, so a near miss is visible.

Server failures never count against the model. If the model's server stops, or the agent reports that the server failed, the task is asked again. If the server keeps failing, the pack stops, like any pack whose server keeps failing.

## The pack

```
packs/agentic-coding/
  pack.toml
  tasks/
    fix-fees/
      task.md          the instruction the agent gets
      task.toml        optional: description, category, difficulty, minutes, max_turns, visible_tests
      repo/            the project the agent works on, with its visible tests (tests/ by default)
      hidden/          tests the agent never sees, copied in only for grading
      solution/        optional: a reference fix, copied over repo/ (a .delete file lists files to remove)
      wrong/<name>/    optional: plausible wrong fixes that must fail
```

```toml
# pack.toml
label = "Agentic coding"
group = "Coding"
kind = "agent"            # task folders run by an agent
agent = "my-agent"        # optional: which [agents.<name>]; default: [defaults] agent
python = "agentic/.venv/bin/python"   # optional: the Python the tasks run with (relative to the workspace)
minutes = 15              # optional: default time limit per task
max_turns = 40            # optional: default turn limit per task
min_context = 32768       # optional: context a model needs for this pack (default 32768)
keep_work = true          # optional: keep each run's finished folder in artifacts/ (default false)

[certify]
repeat = 1
[gate]
min_accuracy = 0.0
```

```toml
# tasks/fix-fees/task.toml
description = "Fees counted twice"
category = "bug fix"
difficulty = "medium"
minutes = 15
max_turns = 40
```

- **Python:** the pack's Python must have pytest installed, plus whatever the tasks import. Without a `python` setting, tuieval's own interpreter is used (`pipx inject tuieval pytest` adds pytest to a pipx install).
- **Fingerprint:** it covers each task's `task.md`, its limits and every file under `repo/` and `hidden/`. Editing any of them reruns that pack. The description, category and difficulty are labels only.
- **Criteria:** each hidden test file is one criterion: `hidden/test_hidden_numbers.py` is `numbers`. A result
  records each criterion's passed/total (`agent.criteria`), beside the overall score (the share of hidden tests
  passed). A task can check several aspects of quality this way, such as correctness, scope or a report's facts,
  and give partial credit for each. Tests a criterion shares go in `hidden/conftest.py`.
- **Kept work:** with `keep_work = true`, each run's finished work folder is copied to
  `artifacts/<label>/<pack>/<task>/r<repeat>/` (without `.git`, caches and virtual environments; files over 5 MB
  and anything past 50 MB are listed in `_omitted.txt` instead), so you can review what an agent made, not just
  whether it passed. The result row names the folder (`agent.work_saved`).
- **Selftest:** `tuieval selftest <pack>` checks three things for every task: the untouched `repo/` fails, `solution/` passes, and every `wrong/<name>/` fails. A task that passes untouched, or a wrong fix that passes, can't tell good agents from bad ones.

## The agent

Define the agent in `models.toml`. Its command is any program; `{root}` is your workspace.

```toml
[agents.my-agent]
cmd = ["python3", "{root}/agents/my_agent.py"]

[defaults]
agent = "my-agent"
```

The agent's name and command are part of an agent pack's settings, so changing the command reruns the pack. The agent's version isn't: each answer records it, and `tuieval compare` marks a pack that ran on more than one version as MIXED.

### Built in: pi, omp and opencode

Agents come built in for [pi](https://github.com/earendil-works/pi), [omp](https://github.com/can1357/oh-my-pi) (oh-my-pi) and [opencode](https://opencode.ai). Name one in a pack (`agent = "omp-bare"`) or in `[defaults]`; the program must be on your PATH. An `[agents.<name>]` of your own replaces the built-in one.

| Agent | What it runs |
|---|---|
| `pi-bare` (or `pi`, its name since 0.3.0) | bare pi on the model tuieval serves |
| `pi-scouts` | the same, plus pi's subagent tool and a read-only `scout` agent on the same model |
| `omp-bare` | omp in print mode: every model role (default, smol, slow, plan) is the served model; no extensions, skills, rules, context files, LSP or web search; its subagent tool (`task`) stays |
| `opencode-bare` | `opencode run` with a private server: `model` and `small_model` are the served model; the web, media and question tools are off; its subagent tool stays |
| `pi-yours`, `omp-yours`, `opencode-yours` | the same harness with **your own config**: extensions, packages, skills, context files and settings, with the served model as the only model |

- **Bare and yours:** every harness comes in two forms. `<name>-bare` is the harness alone; `<name>-yours` is the harness with your own config.
- **Comparing harnesses:** the bare agents make the comparison fair: each sees only the served model, with none of your setup, and each harness's own tools stay on except web access (the tasks are offline, and pi has none). The `-yours` agents measure the harness as you actually use it. Packs whose `tasks/` link to one pack's tasks, each naming another agent, run the same tasks in every harness.
- **Your config, read-only:** a `-yours` agent builds a scratch config folder from yours (`~/.pi/agent`, `~/.omp/agent`, `~/.config/opencode`). Small files are copied, and folders such as installed packages are linked. Sessions, databases, backups and opencode's `service.json` are never brought in. The model settings are replaced. The sandbox lets the harness read your config but write only the scratch folder, so a run can't change your setup.
- **Permission prompts:** nobody can answer a prompt in an unattended run, so when your pi config includes the pi-permission-system extension, `pi-yours` gives it a run-only copy of its config in which every `ask` is `allow`, as if you answered yes; its `deny` rules stay. Your file is not changed; the transcript says how many rules were answered yes.
- **Parse errors:** every built-in adapter counts `parse_errors`: tool calls the harness couldn't use because of their format, such as invalid arguments or an unknown tool, and turns where the model wrote a tool call as text. Those are integration problems between a model's chat template and a harness, so they're kept apart from `tool_errors`.
- **Tokens:** pi and omp report tokens per response; subagent tokens are added for `pi-scouts` and omp's `task` tool. opencode's run stream doesn't report its subagents' tokens, so `subagent_calls` counts the calls and the totals leave their tokens out.
- **Turn limits:** pi and omp stop at the task's `max_turns`. opencode has no limit of its own, so its adapter counts responses and stops it.

```toml
# what they are (builtin.toml); {tuieval_python} is the Python tuieval runs with
[agents.pi]
cmd = ["{tuieval_python}", "-m", "tuieval.adapters.pi"]

[agents.pi-scouts]
cmd = ["{tuieval_python}", "-m", "tuieval.adapters.pi", "--scouts"]
```

- **Bare pi:** pi gets a scratch config folder with one provider, the model tuieval serves, using its context size and sampling. It runs with no extensions, skills, context files, prompt templates, themes, MCP or saved session, so your own pi setup never changes a result. The model's `reasoning_effort` becomes pi's thinking level.
- **Sandboxed on macOS (every built-in agent):** the harness and everything it runs can't read your home folder (apart from the harness's own install when it lives there, such as omp in `~/.bun`) or the temp folders, apart from the task's work folder, the adapter's scratch folder and the pack's Python. They can write only the work folder and the scratch folder. So the model can't look up hidden tests or reference fixes, or leave notes for the next model. `TUIEVAL_NO_SANDBOX=1` turns this off, and the run line then says `sandbox OFF`. Other systems have no sandbox.
- **Scouts:** `pi-scouts` adds pi's example subagent extension, found next to the pi on your PATH, and one agent, `scout`, with read-only tools (`read`, `grep`, `find`, `ls`) on the same model at thinking `low`.
  - The lead gets one line saying the tool exists; the task text is unchanged, and whether to delegate is the lead's own choice.
  - Scouts run inside the same sandbox.
  - Their turns and tokens are counted in the task's totals and reported as `subagent_*` stats.
  - The turn limit counts the lead's turns only.
- **Comparing:** a pack whose `tasks/` is a link to another pack's tasks runs the same tasks with another agent. So `agentic-coding` with `agent = "pi"` beside `agentic-coding-scouts` with `agent = "pi-scouts"` shows each model with and without scouts.

Most agents need a small **adapter**: a script that reads what tuieval provides, starts the agent with it, and writes the stats file. pi, Aider, Codex CLI, OpenCode and similar agents can all be wrapped this way. The adapter gets everything from its environment:

| Variable | Contents |
|---|---|
| `TUIEVAL_BASE_URL` | OpenAI-compatible URL of the model (ends in `/v1`) |
| `TUIEVAL_MODEL_ID` | the model name to send |
| `TUIEVAL_API_KEY` | the API key for hosted models; empty for local ones |
| `TUIEVAL_PROMPT_FILE` | the task's instruction |
| `TUIEVAL_SAMPLING` | the model's sampling settings as JSON (temperature, top_p, max_tokens, reasoning_effort, …) |
| `TUIEVAL_CONTEXT` | the model's context size in tokens, if known |
| `TUIEVAL_MAX_TURNS` | the task's turn limit |
| `TUIEVAL_TASK` | the task's id |
| `TUIEVAL_STATS_FILE` | where to write the stats (below) |

- **Working folder:** the scratch copy of the task.
- **PATH:** starts with the pack's Python, so `python` and `pytest` work.
- **Exit code:** ignored. Only the tests decide.

**Stats file.** It's optional; without it, tuieval records only the time taken. Any of these keys may be written:

```json
{"agent": "my-agent 1.4.2", "turns": 14, "input_tokens": 182340, "output_tokens": 9120,
 "tool_calls": 22, "tool_errors": 1, "ran_tests": true, "stop": "done",
 "final_message": "Fixed: the ledger subtracted the fee twice."}
```

- **`tool_errors`:** count failed edits and malformed tool calls, not commands that exit nonzero.
- **`stop`:** `done`, `turn limit` or `error`.
- **`server_error`:** if the model's server failed rather than the model, write this key with the error text. The task isn't counted and is asked again.
- **`subagent_calls`, `subagent_tasks`, `subagent_failed`, `subagent_turns`, `subagent_input_tokens`, `subagent_output_tokens`:** work the agent handed to subagents. Count those tokens in `input_tokens` and `output_tokens` too.

A minimal adapter:

```python
#!/usr/bin/env python3
import json, os, subprocess

prompt = open(os.environ["TUIEVAL_PROMPT_FILE"]).read()
proc = subprocess.run(["my-agent", "--base-url", os.environ["TUIEVAL_BASE_URL"],
                       "--model", os.environ["TUIEVAL_MODEL_ID"], "--max-turns", os.environ["TUIEVAL_MAX_TURNS"],
                       "--print", prompt], capture_output=True, text=True)
print(proc.stdout)                      # shows in the run screen and the transcript
with open(os.environ["TUIEVAL_STATS_FILE"], "w") as f:
    json.dump({"agent": "my-agent", "stop": "done" if proc.returncode == 0 else "error",
               "final_message": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""}, f)
```

For a live view in the run screen, print a line per turn and tool call as they happen rather than at the end.

## Results

Agent tasks appear wherever other answers do: Per question, Failures, the scorecard and the PTA index.

- **Answer view:**
  - the agent's stats: version, turns, tokens, tool errors, and whether it ran the tests;
  - its final message and its changes as a diff;
  - the full transcript, with the test output;
  - under **What's checked**, the visible and hidden tests.
- **Criteria and kept work:** a result row has `agent.criteria` (passed/total per hidden test file) and, for packs with `keep_work`, `agent.work_saved`.
- **`tuieval compare`:** adds an **Agent tasks** table per model and pack. It shows tasks passed, median minutes and turns, output tokens, tool errors, how often the tests were run, limits hit, tests edited, and the agent version. When an agent reports subagent stats, a **subagent tasks** column shows how many tasks it handed out, in how many calls.

`tuieval regrade` leaves agent results alone: they're graded when they run, so retest the pack instead.

## Safety

⚠️ The agent runs commands as you, with your permissions. It works in a scratch folder, but apart from the built-in agents' macOS sandbox, nothing stops it from reaching outside that folder. Run agent packs in a container or VM with no credentials in the environment. The hidden tests and reference fixes live in your pack folder, so an agent that searched your disk could find them. The transcript would show it.
