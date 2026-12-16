"""The full brainstorming run: mine -> generate -> dedupe -> steer -> critique -> tournament -> evolve -> shortlist."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import critic, dedup, generate, tournament
from .llm import LLM, BudgetExceeded
from .memory import Memory
from .models import Idea


@dataclass
class RunConfig:
    goal: str
    context: str = ""
    evidence: str = "(no local evidence collected)"
    per_persona: int = 8
    personas: list[str] | None = None
    rounds: int | None = None
    top_k: int = 4
    evolve_n: int = 3
    prior_art: bool = True
    steer: Callable[[list[Idea]], list[Idea]] | None = None  # interactive checkpoint, or None to skip


@dataclass
class RunResult:
    ranked: list[Idea]
    generated: int
    duplicates: int
    cost_usd: float
    calls: int
    stopped_early: bool = False
    notes: list[str] = field(default_factory=list)


def run(llm: LLM, mem: Memory | None, cfg: RunConfig, log=print) -> RunResult:
    known = mem.known_titles() if mem else []
    taste = mem.taste_examples() if mem else ""
    stopped = False

    log("1/6 generating ideas in parallel")
    ideas = generate.generate(llm, cfg.goal, cfg.context, cfg.evidence, known, taste, cfg.per_persona, cfg.personas, log)
    generated = len(ideas)
    if not ideas:
        return RunResult([], 0, 0, llm.spent_usd, llm.calls, True, ["no ideas generated"])

    log(f"2/6 removing near-duplicates from {generated} ideas")
    ideas, dups = dedup.dedupe(ideas)
    log(f"  kept {len(ideas)}, dropped {dups}")

    if cfg.steer:
        ideas = cfg.steer(ideas)

    played: set[frozenset] = set()
    judge = tournament.Judge(llm, cfg.goal, cfg.evidence, taste)
    try:
        log("3/6 critiquing (feasibility, prior art, edge cases)")
        ideas = critic.critique_all(llm, ideas, cfg.goal, critic.PriorArt(cfg.prior_art), log)

        rounds = cfg.rounds or tournament.default_rounds(len(ideas))
        log(f"4/6 Swiss tournament, {rounds} rounds, every match judged twice")
        tournament.swiss(judge, ideas, rounds, played, log)

        if cfg.evolve_n > 0:
            log("5/6 evolving the top ideas")
            top = sorted(ideas, key=lambda i: -i.elo)[: cfg.top_k]
            children = [c for c in tournament.evolve(llm, top, cfg.goal, cfg.evidence, cfg.evolve_n)
                        if c.id not in {i.id for i in ideas}]
            children = critic.critique_all(llm, children, cfg.goal, critic.PriorArt(False), log)
            ideas += children
            tournament.swiss(judge, ideas, 2, played, log)

        log(f"6/6 final debates among the top {cfg.top_k}")
        tournament.debate_top(judge, ideas, cfg.top_k, played, log)
    except BudgetExceeded:
        stopped = True
        log(f"  budget of ${llm.budget_usd:.2f} reached; ranking with what has been played")

    ranked = sorted(ideas, key=lambda i: -i.elo)
    return RunResult(ranked, generated, dups, llm.spent_usd, llm.calls, stopped)


def baseline(llm: LLM, goal: str, n: int = 10) -> list[Idea]:
    """Plain single prompt: what you'd get by just asking. Used by the Phase 0 bench."""
    from .models import IdeaBatch

    batch = llm.parse(
        IdeaBatch,
        "You are a helpful assistant.",
        f"Brainstorm {n} small automation ideas (scripts or mini apps) for this developer.\n\n{goal}",
        smart=True,
        effort="medium",
    )
    return [Idea(id=generate.idea_id(g.title), title=g.title, pitch=g.pitch, trigger=g.trigger) for g in batch.ideas[:n]]
