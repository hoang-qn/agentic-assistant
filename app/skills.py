"""Local, declarative agent skills with explicit tool allowlists."""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    triggers: tuple[str, ...]
    tools: frozenset[str]
    instructions: str


def load_skills(directory: Path) -> tuple[Skill, ...]:
    skills: list[Skill] = []
    if not directory.is_dir():
        return ()
    for path in sorted(directory.glob("*/SKILL.md")):
        raw = path.read_text(encoding="utf-8")
        parts = raw.split("---", 2)
        if len(parts) != 3 or parts[0].strip():
            raise ValueError(f"Invalid skill frontmatter: {path}")
        fields: dict[str, str] = {}
        for line in parts[1].splitlines():
            if not line.strip():
                continue
            key, separator, value = line.partition(":")
            if not separator or key.strip() not in {"name", "description", "triggers", "tools"}:
                raise ValueError(f"Invalid skill metadata: {path}")
            fields[key.strip()] = value.strip()
        if not fields.get("name") or not fields.get("description"):
            raise ValueError(f"Missing skill metadata: {path}")
        if fields["name"] != path.parent.name or any(
            character not in "abcdefghijklmnopqrstuvwxyz0123456789_"
            for character in fields["name"]
        ):
            raise ValueError(f"Invalid skill name: {path}")
        tools = frozenset(
            value.strip() for value in fields.get("tools", "").split(",") if value.strip()
        )
        triggers = tuple(
            value.strip().casefold()
            for value in fields.get("triggers", "").split(",")
            if value.strip()
        )
        instructions = parts[2].strip()
        if not instructions or len(instructions) > 12_000:
            raise ValueError(f"Invalid skill instructions: {path}")
        skills.append(Skill(fields["name"], fields["description"], triggers, tools, instructions))
    return tuple(skills)


def select_skill(message: str, skills: tuple[Skill, ...]) -> Skill | None:
    query = message.casefold()
    explicit = query.strip().removeprefix("/skill ").split(maxsplit=1)[0]
    if query.strip().startswith("/skill "):
        return next((skill for skill in skills if skill.name == explicit), None)
    def matches(trigger: str) -> bool:
        return bool(re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", query))

    ranked = sorted(
        ((sum(matches(trigger) for trigger in skill.triggers), skill) for skill in skills),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[0][1] if ranked and ranked[0][0] > 0 else None


def allowed_tools(skill: Skill, tools: list) -> list:
    """A skill can only remove tools already registered by the application."""

    return [tool for tool in tools if getattr(tool, "name", None) in skill.tools]
