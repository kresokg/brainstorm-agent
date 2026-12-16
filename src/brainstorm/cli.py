"""Command line interface: `brainstorm run`, `mine`, `backlog`, `pick`, `reject`, `bench ...`."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from . import miner
from .dedup import duplicate_share
from .llm import LLM
from .memory import Memory, home_dir
from .models import Idea
from .pipeline import RunConfig, baseline, run
from .spec import write_spec


def _ask(prompt: str, default: str = "") -> str:
    try:
        ans = input(prompt).strip()
    except EOFError:
        return default
    return ans or default


def _yes(prompt: str, assume: bool) -> bool:
    if assume:
        return True
    return _ask(prompt + " [y/N] ").lower() in {"y", "yes"}


# ---------------- evidence ----------------

def _collect_evidence(args) -> miner.Evidence:
    hist = [Path(p).expanduser() for p in args.history] if args.history else None
    repos = [Path(p).expanduser() for p in args.repos] if args.repos else None
    return miner.mine(hist, repos)


def _show_evidence(ev: miner.Evidence) -> None:
    print("Sources read locally:")
    for s in ev.sources or ["(none found)"]:
        print(f"  {s}")
    print(f"\nPatterns found ({len(ev.patterns)}). Review these patterns for sensitive data before sharing them.\n")
    print(ev.to_prompt())


def cmd_mine(args) -> int:
    _show_evidence(_collect_evidence(args))
    return 0


# ---------------- run ----------------

def _interview(args) -> tuple[str, str]:
    goal = args.goal
    context = args.context or ""
    if not goal:
        print("A few questions first (Enter to skip any).\n")
        goal = _ask("What do you want ideas for? [automation ideas for my daily dev work] ",
                    "Small automation scripts and mini apps that save me time in my daily dev work")
        pains = _ask("What wasted your time this week? ")
        stack = _ask("Your stack, OS and shell? ")
        avoid = _ask("Anything to avoid (languages, services, paid tools)? ")
        context = "\n".join(x for x in [f"Recent pains: {pains}" if pains else "", f"Stack: {stack}" if stack else "",
                                         f"Avoid: {avoid}" if avoid else "", context] if x)
    return goal, context


def _steer(ideas: list[Idea]) -> list[Idea]:
    print("\nSteering checkpoint. Ideas after de-duplication:\n")
    for n, i in enumerate(ideas, 1):
        print(f"  {n:>2}. [{i.persona}] {i.title}")
    print("\nType '+N' to boost, '-N' to drop (several allowed, e.g. '+3 -7 -12'), '-persona' to drop a whole generator,")
    raw = _ask("or press Enter to continue: ")
    drop: set[int] = set()
    for tok in raw.split():
        sign, val = tok[0], tok[1:]
        if sign not in "+-" or not val:
            continue
        if val.isdigit() and 1 <= int(val) <= len(ideas):
            if sign == "+":
                ideas[int(val) - 1].elo = 1300.0
            else:
                drop.add(int(val) - 1)
        elif sign == "-":
            drop |= {k for k, i in enumerate(ideas) if i.persona == val}
    kept = [i for k, i in enumerate(ideas) if k not in drop]
    print(f"  {len(kept)} ideas go to the tournament.\n")
    return kept


def _print_shortlist(ranked: list[Idea], n: int = 5) -> None:
    print("\nShortlist:\n")
    for k, i in enumerate(ranked[:n], 1):
        c = i.critique
        meta = f"Elo {i.elo:.0f}"
        if c:
            meta += f" · ~{c.effort_days:g} days"
            if c.existing_tool:
                meta += f" · see also: {c.existing_tool}"
        print(f"  {k}. {i.title}  [{i.id}]  ({meta})")
        print(f"     {i.pitch}")
        if i.trigger:
            print(f"     why: {i.trigger}")
        print()


def cmd_run(args) -> int:
    mem = Memory()
    goal, context = _interview(args)
    evidence_text = "(no local evidence collected)"
    if not args.no_mine:
        ev = _collect_evidence(args)
        _show_evidence(ev)
        if _yes("\nSend these patterns to the model provider?", args.yes):
            evidence_text = ev.to_prompt()
        else:
            print("Continuing without local evidence.")
    llm = LLM(budget_usd=args.budget)
    cfg = RunConfig(
        goal=goal, context=context, evidence=evidence_text, per_persona=args.per_persona,
        rounds=args.rounds, top_k=args.top_k, evolve_n=args.evolve, prior_art=not args.no_prior_art,
        steer=None if (args.no_steer or args.yes or not sys.stdin.isatty()) else _steer,
    )
    session = mem.start_session(goal, context)
    print(f"\nRunning with a budget of ${args.budget:.2f}\n")
    res = run(llm, mem, cfg)
    mem.save_ideas(session, res.ranked, ranked=True)
    for i in res.ranked[:5]:
        mem.set_status(i.id, "shortlisted")
    mem.finish_session(session, res.cost_usd)
    print(f"\n{res.generated} ideas generated, {res.duplicates} duplicates removed, "
          f"{len(res.ranked)} ranked. {res.calls} API calls, ${res.cost_usd:.2f}"
          + (" (stopped early at the budget)" if res.stopped_early else ""))
    _print_shortlist(res.ranked)
    path = mem.export_markdown()
    print(f"Backlog: {path}")
    if args.yes or not sys.stdin.isatty():
        print("Pick one later with: brainstorm pick <id>")
        return 0
    while True:
        ans = _ask("Pick a number to write its spec, 'xN' to reject one, Enter to finish: ")
        if not ans:
            break
        if ans.lower().startswith("x") and ans[1:].isdigit():
            k = int(ans[1:]) - 1
            if 0 <= k < len(res.ranked):
                mem.set_status(res.ranked[k].id, "rejected")
                print(f"  rejected '{res.ranked[k].title}'")
        elif ans.isdigit() and 1 <= int(ans) <= len(res.ranked):
            idea = res.ranked[int(ans) - 1]
            mem.set_status(idea.id, "picked")
            spec_llm = LLM(budget_usd=max(llm.remaining(), 0.25))
            _, spath = write_spec(spec_llm, idea, goal, context, evidence_text)
            print(f"  spec written: {spath}")
    mem.export_markdown()
    return 0


# ---------------- backlog ----------------

def cmd_backlog(args) -> int:
    path = Memory().export_markdown()
    print(path.read_text())
    return 0


def cmd_pick(args) -> int:
    mem = Memory()
    idea = mem.get(args.id)
    if not idea:
        print(f"No idea with id {args.id}")
        return 1
    mem.set_status(idea.id, "picked")
    row = mem.db.execute("SELECT s.goal, s.context FROM ideas i JOIN sessions s ON s.id = i.session_id WHERE i.id = ?",
                         (idea.id,)).fetchone()
    _, path = write_spec(LLM(budget_usd=args.budget), idea, row["goal"], row["context"], "(see the idea's motivation)")
    mem.export_markdown()
    print(f"Spec written: {path}")
    return 0


def cmd_reject(args) -> int:
    mem = Memory()
    ok = mem.set_status(args.id, "rejected")
    mem.export_markdown()
    print("Rejected." if ok else f"No idea with id {args.id}")
    return 0 if ok else 1


# ---------------- bench (Phase 0) ----------------

def cmd_bench(args) -> int:
    mem = Memory()
    if args.action == "add":
        pid = mem.bench_add(" ".join(args.text))
        print(f"Added problem {pid}.")
    elif args.action == "list":
        for r in mem.bench_problems():
            print(f"{r['id']}. {r['problem']}")
    elif args.action in ("baseline", "agent"):
        for r in mem.bench_problems():
            llm = LLM(budget_usd=args.budget)
            print(f"\n[{args.action}] problem {r['id']}: {r['problem']}")
            if args.action == "baseline":
                ideas = baseline(llm, r["problem"])
            else:
                cfg = RunConfig(goal=r["problem"], prior_art=not args.no_prior_art)
                ideas = run(llm, None, cfg).ranked[:10]
            mem.bench_save(r["id"], args.action, [(i.title, i.pitch) for i in ideas], llm.spent_usd)
            print(f"  {len(ideas)} ideas, ${llm.spent_usd:.2f}")
    elif args.action == "rate":
        rows = list(mem.bench_ideas(unrated_only=True))
        random.shuffle(rows)  # blind: systems mixed, never labeled
        problems = {r["id"]: r["problem"] for r in mem.bench_problems()}
        print(f"{len(rows)} ideas to rate. y = I'd build it, n = I wouldn't, s = skip, q = quit.\n")
        for r in rows:
            print(f"Problem: {problems.get(r['problem_id'], '?')}\n  {r['title']}: {r['pitch']}")
            a = _ask("  build it? [y/n/s/q] ").lower()
            if a == "q":
                break
            if a in ("y", "n"):
                mem.bench_rate(r["id"], a == "y")
    elif args.action == "report":
        rows = mem.bench_ideas()
        for system in ("baseline", "agent"):
            s = [r for r in rows if r["system"] == system]
            if not s:
                continue
            rated = [r for r in s if r["useful"] is not None]
            useful = sum(r["useful"] for r in rated)
            by_problem: dict[int, list[str]] = {}
            for r in s:
                by_problem.setdefault(r["problem_id"], []).append(f"{r['title']}: {r['pitch']}")
            dup = sum(duplicate_share(v) for v in by_problem.values()) / max(len(by_problem), 1)
            cost = sum(r["cost_usd"] for r in s) / max(len(by_problem), 1)
            print(f"{system:>8}: {useful}/{len(rated)} rated ideas useful · {dup:.0%} near-duplicates · ${cost:.2f} per problem")
    return 0


# ---------------- main ----------------

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="brainstorm", description="Brainstorming agent for developer automation ideas.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def evidence_flags(sp):
        sp.add_argument("--history", nargs="*", help="Shell history files (default: $HISTFILE, ~/.zsh_history, ~/.bash_history, fish)")
        sp.add_argument("--repos", nargs="*", help="Repos or folders containing repos to scan (default: current directory)")

    sp = sub.add_parser("run", help="Run a brainstorming session")
    sp.add_argument("--goal", help="What you want ideas for (skips the interview)")
    sp.add_argument("--context", help="Extra context about you and your stack")
    sp.add_argument("--budget", type=float, default=1.0, help="Max spend in USD for this run (default 1.00)")
    sp.add_argument("--per-persona", type=int, default=8, help="Ideas per generator (5 generators)")
    sp.add_argument("--rounds", type=int, help="Swiss rounds (default: log2 of idea count, 2 to 5)")
    sp.add_argument("--top-k", type=int, default=4, help="Ideas in the final debate")
    sp.add_argument("--evolve", type=int, default=3, help="Evolved ideas to add (0 to skip)")
    sp.add_argument("--no-mine", action="store_true", help="Skip local evidence mining")
    sp.add_argument("--no-prior-art", action="store_true", help="Skip the GitHub prior-art search")
    sp.add_argument("--no-steer", action="store_true", help="Skip the steering checkpoint")
    sp.add_argument("-y", "--yes", action="store_true", help="Non-interactive: send evidence without asking, no checkpoint")
    evidence_flags(sp)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("mine", help="Preview the local evidence (nothing is sent)")
    evidence_flags(sp)
    sp.set_defaults(func=cmd_mine)

    sp = sub.add_parser("backlog", help="Export and print the idea backlog")
    sp.set_defaults(func=cmd_backlog)

    sp = sub.add_parser("pick", help="Pick an idea and write its spec")
    sp.add_argument("id")
    sp.add_argument("--budget", type=float, default=0.5)
    sp.set_defaults(func=cmd_pick)

    sp = sub.add_parser("reject", help="Reject an idea so it never comes back")
    sp.add_argument("id")
    sp.set_defaults(func=cmd_reject)

    sp = sub.add_parser("bench", help="Phase 0 test bench: compare the agent with a plain prompt")
    sp.add_argument("action", choices=["add", "list", "baseline", "agent", "rate", "report"])
    sp.add_argument("text", nargs="*", help="Problem text for 'add'")
    sp.add_argument("--budget", type=float, default=1.0, help="Max spend per problem")
    sp.add_argument("--no-prior-art", action="store_true")
    sp.set_defaults(func=cmd_bench)

    args = p.parse_args(argv)
    home_dir()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
