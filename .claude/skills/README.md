Add a skill as `.claude/skills/<name>/SKILL.md`.

The frontmatter needs `name` and `description`. Say when to use the skill, and when not to. Keep the body to a few steps.

Other agents can use the same skill. Do not copy it. Codex reads `.agents/skills/ope-estimators`, which is a symlink to `ope-estimators/` here. Link any new skill the same way.
