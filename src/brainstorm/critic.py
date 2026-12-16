"""Grounder: prior-art search plus a feasibility critique that revises each idea."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .llm import LLM, BudgetExceeded, RefusedError
from .models import Critique, Idea

CRITIC_SYSTEM = """You are the Grounder in a Free Thinker vs. Grounder pair. Be specific and skeptical, not negative.
For the idea, check:
1. Feasibility: can one developer ship a useful first version in a weekend?
2. Prior art: does a well-known tool already do this (CLI tools, git built-ins, editor plugins, GitHub features)?
   Use the search results given, plus your own knowledge. Only name a tool you are confident exists.
3. Edge cases and risks: data loss, secrets, flaky detection, platform differences.
Then rewrite the pitch so the idea is buildable and addresses the issues. If an existing tool covers most of it,
reframe it as configuring or wrapping that tool."""

_STOP = set("a an the and or for to of in on with by from your auto automatic tool script bot app mini smart".split())


def _github_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok
    if shutil.which("gh"):
        try:
            out = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=10).stdout.strip()
            return out or None
        except (OSError, subprocess.TimeoutExpired):
            return None
    return None


def keywords(title: str, n: int = 4) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9-]+", title.lower()) if w not in _STOP]
    return " ".join(words[:n])


class PriorArt:
    """GitHub repository search. Only idea-title keywords are sent, never evidence or history."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.token = _github_token() if enabled else None
        # Search API limits: 30/min authenticated, 10/min anonymous.
        self.gap = 2.1 if self.token else 6.1
        self._last = 0.0

    def search(self, title: str) -> str:
        if not self.enabled:
            return ""
        q = keywords(title)
        if not q:
            return ""
        wait = self._last + self.gap - time.time()
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": q, "sort": "stars", "order": "desc", "per_page": 3}
        )
        req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "brainstorm-agent"})
        if self.token:
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                items = json.load(r).get("items", [])
        except Exception:
            return ""
        return "\n".join(
            f"- {it['full_name']} ({it.get('stargazers_count', 0)} stars): {(it.get('description') or '')[:140]}"
            for it in items
        )


def critique_all(llm: LLM, ideas: list[Idea], goal: str, prior_art: PriorArt, log=print) -> list[Idea]:
    """Search prior art sequentially (rate limits), then critique in parallel with the fast model."""
    found: dict[str, str] = {}
    if prior_art.enabled:
        log(f"  prior-art search on GitHub for {len(ideas)} ideas{'' if prior_art.token else ' (no GitHub token: slower)'}")
        for i in ideas:
            found[i.id] = prior_art.search(i.title)

    def run(i: Idea) -> Idea:
        prompt = f"# Developer's goal\n{goal}\n\n# Idea\n{i.title}\n{i.pitch}\nMotivation: {i.trigger}\n"
        if found.get(i.id):
            prompt += f"\n# GitHub search results for '{keywords(i.title)}'\n{found[i.id]}\n"
        try:
            c = llm.parse(Critique, CRITIC_SYSTEM, prompt, smart=False, effort="medium", max_tokens=4000)
        except (BudgetExceeded, RefusedError, ValueError) as e:
            log(f"  critique skipped for '{i.title}': {e}")
            return i
        i.critique = c
        if c.revised_pitch:
            i.pitch = c.revised_pitch
        return i

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(run, ideas))
