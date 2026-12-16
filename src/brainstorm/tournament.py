"""Swiss-style Elo tournament with order-swapped judging, plus evolution of the top ideas.

Follows the tournament design (arXiv 2502.18864): ideas start at Elo 1200, play pairwise matches,
the strongest get debated by a stronger model, and the top ideas are evolved and sent back to compete.
LLM judges favor the first option and are only ~53% aligned with experts (arXiv 2409.04109), so every
match is judged twice with the order swapped and a split decision counts as a draw.
"""

from __future__ import annotations

import itertools
import math
from concurrent.futures import ThreadPoolExecutor

from .generate import idea_id
from .llm import LLM, BudgetExceeded, RefusedError
from .models import EvolvedBatch, Idea, MatchVerdict

K = 32.0

JUDGE_SYSTEM = """You judge which of two automation ideas this specific developer should build first.
Score on, in order of weight:
1. Time saved = how often the pain happens x minutes saved each time (use the evidence when it applies).
2. Feasibility of a useful first version in a weekend.
3. Not already solved by an existing tool they could just install.
4. Grounded in their real work rather than generic.
Ignore writing quality and length. Reply with the winner as 'A' or 'B'."""

EVOLVE_SYSTEM = """You evolve the strongest ideas from a brainstorming tournament.
Make new ideas by: combining two ideas into one tool, simplifying an idea to its most useful 20%,
grounding an idea more tightly in the evidence, or making an infeasible part feasible.
Each new idea must be meaningfully different from its parents and still weekend-sized."""


def expected(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def update_elo(a: Idea, b: Idea, score_a: float, k: float = K) -> None:
    ea = expected(a.elo, b.elo)
    a.elo += k * (score_a - ea)
    b.elo += k * ((1 - score_a) - (1 - ea))
    a.matches += 1
    b.matches += 1


def swiss_pairs(ideas: list[Idea], played: set[frozenset], max_steps: int = 20000) -> list[tuple[Idea, Idea]]:
    """Pair ideas with similar ratings that have not met yet (backtracking search).

    Falls back to nearest-rating pairing, allowing rematches, when no rematch-free pairing is found.
    With an odd count, the lowest-rated idea sits out the round.
    """
    pool = sorted(ideas, key=lambda i: -i.elo)
    if len(pool) % 2:
        pool = pool[:-1]
    steps = 0

    def solve(rest: list[Idea]) -> list[tuple[Idea, Idea]] | None:
        nonlocal steps
        if not rest:
            return []
        a = rest[0]
        for j in range(1, len(rest)):
            steps += 1
            if steps > max_steps:
                return None
            b = rest[j]
            if frozenset((a.id, b.id)) in played:
                continue
            tail = solve(rest[1:j] + rest[j + 1:])
            if tail is not None:
                return [(a, b)] + tail
        return None

    found = solve(pool)
    if found is not None:
        return found
    return [(pool[k], pool[k + 1]) for k in range(0, len(pool), 2)]


def _describe(i: Idea) -> str:
    s = f"{i.title}\n{i.pitch}\nMotivation: {i.trigger}"
    if i.critique:
        s += f"\nEffort: ~{i.critique.effort_days:g} days."
        if i.critique.existing_tool:
            s += f" Existing tool: {i.critique.existing_tool}."
        if i.critique.issues:
            s += " Known issues: " + "; ".join(i.critique.issues[:3])
    return s


class Judge:
    def __init__(self, llm: LLM, goal: str, evidence: str, taste: str):
        self.llm, self.goal, self.evidence, self.taste = llm, goal, evidence, taste

    def _one(self, first: Idea, second: Idea, smart: bool) -> str | None:
        prompt = f"# Developer's goal\n{self.goal}\n\n# Evidence from their machine\n{self.evidence[:3000]}\n"
        if self.taste:
            prompt += f"\n# Their past choices (match their taste)\n{self.taste}\n"
        prompt += f"\n# Idea A\n{_describe(first)}\n\n# Idea B\n{_describe(second)}\n"
        try:
            v = self.llm.parse(MatchVerdict, JUDGE_SYSTEM, prompt, smart=smart, effort="low" if smart else "medium", max_tokens=4000)
        except (RefusedError, ValueError):
            return None
        w = v.winner.strip().upper()[:1]
        return w if w in ("A", "B") else None

    def match(self, a: Idea, b: Idea, smart: bool = False) -> float | None:
        """Score for `a` (1 win, 0.5 draw, 0 loss), judged twice with the order swapped. None if no verdict."""
        v1 = self._one(a, b, smart)  # a shown first
        v2 = self._one(b, a, smart)  # b shown first
        votes = []
        if v1:
            votes.append(1.0 if v1 == "A" else 0.0)
        if v2:
            votes.append(1.0 if v2 == "B" else 0.0)
        if not votes:
            return None
        return sum(votes) / len(votes)


def play_round(judge: Judge, pairs: list[tuple[Idea, Idea]], played: set[frozenset], smart: bool = False) -> int:
    def run(p):
        return p, judge.match(*p, smart=smart)

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for (a, b), score in pool.map(run, pairs):
            played.add(frozenset((a.id, b.id)))
            if score is not None:
                update_elo(a, b, score)
                done += 1
    return done


def swiss(judge: Judge, ideas: list[Idea], rounds: int, played: set[frozenset], log=print) -> None:
    for r in range(rounds):
        try:
            n = play_round(judge, swiss_pairs(ideas, played), played)
        except BudgetExceeded:
            log("  budget reached: stopping the tournament early")
            raise
        log(f"  round {r + 1}/{rounds}: {n} matches")


def debate_top(judge: Judge, ideas: list[Idea], top_k: int, played: set[frozenset], log=print) -> None:
    """Round robin among the top ideas, judged by the stronger model."""
    top = sorted(ideas, key=lambda i: -i.elo)[:top_k]
    pairs = list(itertools.combinations(top, 2))
    n = play_round(judge, pairs, played, smart=True)
    log(f"  final debates among top {len(top)}: {n} matches")


def evolve(llm: LLM, top: list[Idea], goal: str, evidence: str, n: int = 3) -> list[Idea]:
    parents = "\n\n".join(f"## {i.title}\n{i.pitch}\nMotivation: {i.trigger}" for i in top)
    prompt = f"# Goal\n{goal}\n\n# Evidence\n{evidence[:3000]}\n\n# Top ideas so far\n{parents}\n\nCreate {n} evolved ideas."
    batch = llm.parse(EvolvedBatch, EVOLVE_SYSTEM, prompt, smart=True, effort="medium")
    mean = sum(i.elo for i in top) / max(len(top), 1)
    out = []
    for e in batch.ideas[:n]:
        out.append(Idea(id=idea_id(e.title), title=e.title, pitch=e.pitch, trigger=f"{e.trigger} ({e.how})",
                        persona="evolution", elo=(mean + 1200) / 2, generation=1))
    return out


def default_rounds(n: int) -> int:
    return max(2, min(5, math.ceil(math.log2(max(n, 2)))))
