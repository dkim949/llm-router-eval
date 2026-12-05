# AGENTS.md

This file is the source of truth for coding agents in this repo. Keep it short.

## Purpose

Estimate how a new LLM routing policy would perform using only logs from an old policy, without running that new policy live. Week 1 does this on a synthetic table shaped like RouterBench, where the full-table value is known.

## Setup, run, test

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run router-eval
uv run pytest
uv run ruff check .
uv run ruff format .
uv run python scripts/build_report.py
```

`.pre-commit-config.yaml` runs ruff.

## Code style

- Ruff is the linter and formatter (line length 88, Python 3.12).
- Library code stays in `src/router_eval/`. Estimators are NumPy, in `estimators.py`.
- Prefer a small change over a new framework. Match the file you are editing.
- Do not add notebooks or exploratory notes. The data card is `docs/data.md`. The results page is `reports/ope_bias_variance.md`.

## Folder map

- `src/router_eval/` — data table, logging simulator, OPE estimators, T-learner
- `scripts/download_routerbench.py` — local download only; the dataset is not committed
- `scripts/build_report.py` — bias/variance report and figures
- `tests/` — pytest, including a hand-derived check of each estimator
- `docs/data.md` — data card (source, license, size, assumption diagnostics)
- `docs/hypotheses.md` — the claims week 1 is set up to test
- `reports/` — the short results page and the figures it uses
- `data/` — local downloads; gitignored except `data/README.md`
- `.claude/skills/` — canonical skills
- `.agents/skills/` — same skills for Codex, via symlink
- `.claude/agents/` — canonical subagent definitions
- `.codex/` — Codex project config and agent pointers
- `.cursor/rules/` — Cursor rule that points back here

## Rules

- No secrets in git, docs, or commit messages. This project does not call a paid model API.
- Public or synthetic data only. Do not commit RouterBench or any other downloaded table. Record source and license in `docs/data.md`.
- Small diffs. Do not rewrite unrelated files.
- Run `uv run pytest` and `uv run ruff check .` before you finish.
- Commit messages in English.

## Skills and subagents

Add a skill at `.claude/skills/<name>/SKILL.md`. Do not paste a second copy. See `.claude/skills/README.md` and `.agents/skills/README.md`.

The example subagent is `.claude/agents/reviewer.md`. See `.claude/agents/README.md`.

## Codex

Codex reads this file from the repo root. Project config is `.codex/config.toml` (an example MCP server, disabled, with no keys). Codex loads that file only when you trust the project.

Repo skills are `.agents/skills/`. `ope-estimators` symlinks to `.claude/skills/ope-estimators`. Codex follows symlinked skill folders.

Custom agents are `.codex/agents/*.toml`. `reviewer.toml` points at `.claude/agents/reviewer.md` because a symlink would not parse as TOML.
