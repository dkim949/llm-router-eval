Codex project agents are TOML files here (`name`, `description`, `developer_instructions`).

`reviewer.toml` only points at `.claude/agents/reviewer.md`. A symlink of that markdown file would not parse as TOML, so the instructions stay in one place.
