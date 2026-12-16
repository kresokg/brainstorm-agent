"""Turn the chosen idea into a one-page buildable spec."""

from __future__ import annotations

import re
from pathlib import Path

from .llm import LLM
from .memory import home_dir
from .models import Idea, Spec

SPEC_SYSTEM = """You write a one-page spec for a small developer automation that one person will build.
Be concrete: real file names, commands, config keys. Prefer the developer's existing stack.
The first milestone must be usable within a day."""


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "idea"


def write_spec(llm: LLM, idea: Idea, goal: str, context: str, evidence: str) -> tuple[Spec, Path]:
    crit = ""
    if idea.critique:
        c = idea.critique
        crit = f"\nEffort estimate: {c.effort_days:g} days\nKnown issues: {'; '.join(c.issues)}\nExisting tool: {c.existing_tool or 'none'}"
    prompt = (
        f"# Developer's goal\n{goal}\n\n# About them\n{context or '(not given)'}\n\n# Evidence\n{evidence[:3000]}\n\n"
        f"# Chosen idea\n{idea.title}\n{idea.pitch}\nMotivation: {idea.trigger}{crit}"
    )
    spec = llm.parse(Spec, SPEC_SYSTEM, prompt, smart=True, effort="high")
    path = home_dir() / "specs" / f"{slug(spec.name)}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(spec, idea))
    return spec, path


def render(spec: Spec, idea: Idea) -> str:
    def bullets(xs: list[str]) -> str:
        return "\n".join(f"- {x}" for x in xs) or "- (none)"

    steps = "\n".join(f"{n}. {s}" for n, s in enumerate(spec.steps, 1))
    return f"""# {spec.name}

{spec.summary}

_Idea `{idea.id}` · Elo {idea.elo:.0f} · from the `{idea.persona or 'unknown'}` generator_

## Why
{idea.trigger}

## Inputs
{bullets(spec.inputs)}

## Outputs
{bullets(spec.outputs)}

## Stack
{spec.stack}

## Steps
{steps}

## Edge cases
{bullets(spec.edge_cases)}

## First milestone
{spec.first_milestone}
"""
