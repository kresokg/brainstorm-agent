"""Parallel generators. Each persona uses a different ideation technique plus verbalized sampling.

Verbalized sampling (arXiv 2510.01171): ask for several candidates *with their probabilities* and
explicitly sample from the tails, which counters mode collapse (the same few ideas every time).
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

from .llm import LLM, BudgetExceeded, RefusedError
from .models import Idea, IdeaBatch

PERSONAS: dict[str, str] = {
    "evidence": (
        "You are a pragmatic automation engineer. Work strictly from the evidence: every idea must automate "
        "a specific repeated command sequence, commit pattern or TODO cluster from the evidence list, and its "
        "trigger must quote that evidence."
    ),
    "scamper": (
        "You use SCAMPER on the developer's current workflow: Substitute, Combine, Adapt, Modify, "
        "Put to another use, Eliminate, Reverse. Name the SCAMPER move in each trigger."
    ),
    "reverse": (
        "You use reverse brainstorming: first imagine how to make this developer's day as slow, error-prone "
        "and interrupt-driven as possible, then invert each saboteur move into a small tool that prevents it."
    ),
    "roles": (
        "You use role storming. Generate ideas from the viewpoint of a new hire on day one, an SRE at 3 AM, "
        "a reviewer with 15 open PRs, and a future maintainer reading this repo in two years."
    ),
    "lazy": (
        "You are a 10x lazier developer. You refuse to do anything twice. Propose the smallest script, alias, "
        "hook or bot that would let you never do each annoying thing again. Prefer tiny, boring, robust tools."
    ),
}

SYSTEM_SUFFIX = """
Constraints for every idea:
- A small automation or mini app one developer can build in a weekend or less.
- Concrete: name the inputs, the action and where it runs (CLI, git hook, cron, editor, bot).
- Not something the developer already has (see the list of known ideas).

Verbalized sampling: for each idea, estimate the probability that a typical assistant would suggest it
for this request. Sample from the full distribution: at least half of your ideas must have probability below 0.10.
Unusual-but-useful beats obvious.
"""


def idea_id(title: str) -> str:
    return hashlib.sha1(title.lower().strip().encode()).hexdigest()[:8]


def build_prompt(goal: str, context: str, evidence: str, known: list[str], taste: str, n: int) -> str:
    parts = [f"# Goal\n{goal}"]
    if context:
        parts.append(f"# About the developer\n{context}")
    parts.append(f"# Evidence mined from their machine (redacted)\n{evidence}")
    if taste:
        parts.append(f"# Their taste\n{taste}")
    if known:
        parts.append("# Known ideas (do not repeat these)\n" + "\n".join(f"- {t}" for t in known[:80]))
    parts.append(f"Generate {n} ideas.")
    return "\n\n".join(parts)


def generate(
    llm: LLM,
    goal: str,
    context: str,
    evidence: str,
    known: list[str],
    taste: str,
    per_persona: int = 8,
    personas: list[str] | None = None,
    log=print,
) -> list[Idea]:
    names = personas or list(PERSONAS)
    prompt = build_prompt(goal, context, evidence, known, taste, per_persona)

    def run(name: str) -> list[Idea]:
        try:
            batch = llm.parse(IdeaBatch, PERSONAS[name] + "\n" + SYSTEM_SUFFIX, prompt, smart=True, effort="medium")
        except (BudgetExceeded, RefusedError, ValueError) as e:
            log(f"  generator '{name}' skipped: {e}")
            return []
        return [
            Idea(id=idea_id(g.title), title=g.title, pitch=g.pitch, trigger=g.trigger, persona=name,
                 probability=max(0.0, min(1.0, g.probability)))
            for g in batch.ideas
        ]

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        results = list(pool.map(run, names))
    ideas: dict[str, Idea] = {}
    for batch in results:
        for i in batch:
            ideas.setdefault(i.id, i)
    return list(ideas.values())
