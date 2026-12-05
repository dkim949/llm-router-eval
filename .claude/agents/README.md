Add a subagent as `.claude/agents/<name>.md`.

Frontmatter needs `name`, `description`, and `tools`. `reviewer.md` is the example: read-only, focused on correctness, security, and missing tests.

This markdown file is the canonical copy. Codex points at it from `.codex/agents/reviewer.toml` instead of restating the instructions.
