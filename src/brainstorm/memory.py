"""Local memory: ideas, scores, picks and rejections across sessions (SQLite), plus a readable ideas.md."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

from .models import Critique, Idea


def home_dir() -> Path:
    d = Path(os.environ.get("BRAINSTORM_HOME", Path.home() / ".brainstorm")).expanduser()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    started REAL NOT NULL,
    cost_usd REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS ideas (
    id TEXT PRIMARY KEY,
    session_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    pitch TEXT NOT NULL,
    trigger TEXT NOT NULL DEFAULT '',
    persona TEXT NOT NULL DEFAULT '',
    elo REAL NOT NULL DEFAULT 1200,
    rank INTEGER,
    status TEXT NOT NULL DEFAULT 'candidate',  -- candidate | shortlisted | picked | rejected | built
    critique TEXT,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS bench_problems (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bench_ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id INTEGER NOT NULL,
    system TEXT NOT NULL,             -- baseline | agent
    title TEXT NOT NULL,
    pitch TEXT NOT NULL,
    useful INTEGER,                   -- NULL = not rated, 1 = would build, 0 = would not
    cost_usd REAL NOT NULL DEFAULT 0
);
"""


class Memory:
    def __init__(self, path: Path | None = None):
        self.path = path or home_dir() / "brainstorm.db"
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ----- sessions -----
    def start_session(self, goal: str, context: str = "") -> int:
        cur = self.db.execute("INSERT INTO sessions (goal, context, started) VALUES (?, ?, ?)", (goal, context, time.time()))
        self.db.commit()
        return cur.lastrowid

    def finish_session(self, session_id: int, cost: float) -> None:
        self.db.execute("UPDATE sessions SET cost_usd = ? WHERE id = ?", (cost, session_id))
        self.db.commit()

    # ----- ideas -----
    def save_ideas(self, session_id: int, ideas: list[Idea], ranked: bool = False) -> None:
        for rank, i in enumerate(ideas, 1):
            self.db.execute(
                """INSERT OR REPLACE INTO ideas (id, session_id, title, pitch, trigger, persona, elo, rank, status, critique, created)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT status FROM ideas WHERE id = ?), 'candidate'), ?, ?)""",
                (i.id, session_id, i.title, i.pitch, i.trigger, i.persona, i.elo, rank if ranked else None, i.id,
                 i.critique.model_dump_json() if i.critique else None, time.time()),
            )
        self.db.commit()

    def set_status(self, idea_id: str, status: str) -> bool:
        cur = self.db.execute("UPDATE ideas SET status = ? WHERE id = ?", (status, idea_id))
        self.db.commit()
        return cur.rowcount > 0

    def get(self, idea_id: str) -> Idea | None:
        r = self.db.execute("SELECT * FROM ideas WHERE id = ?", (idea_id,)).fetchone()
        return _row_to_idea(r) if r else None

    def by_status(self, status: str, limit: int = 20) -> list[Idea]:
        rows = self.db.execute("SELECT * FROM ideas WHERE status = ? ORDER BY created DESC LIMIT ?", (status, limit)).fetchall()
        return [_row_to_idea(r) for r in rows]

    def known_titles(self, limit: int = 200) -> list[str]:
        rows = self.db.execute("SELECT title FROM ideas ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [r["title"] for r in rows]

    def taste_examples(self, limit: int = 6) -> str:
        """Past picks and rejections, used to calibrate the judge and steer the generators."""
        picks = self.by_status("picked", limit) + self.by_status("built", limit)
        rejects = self.by_status("rejected", limit)
        if not picks and not rejects:
            return ""
        out = []
        if picks:
            out.append("Ideas this developer picked before (they like these):")
            out += [f"- {i.text()}" for i in picks[:limit]]
        if rejects:
            out.append("Ideas this developer rejected before (they dislike these):")
            out += [f"- {i.text()}" for i in rejects[:limit]]
        return "\n".join(out)

    def export_markdown(self, path: Path | None = None) -> Path:
        path = path or home_dir() / "ideas.md"
        rows = self.db.execute(
            """SELECT i.*, s.goal FROM ideas i JOIN sessions s ON s.id = i.session_id
               WHERE i.status != 'candidate' OR i.rank IS NOT NULL
               ORDER BY CASE i.status WHEN 'picked' THEN 0 WHEN 'built' THEN 1 WHEN 'shortlisted' THEN 2
                        WHEN 'candidate' THEN 3 ELSE 4 END, i.elo DESC"""
        ).fetchall()
        lines = ["# Idea backlog", "", "Use `brainstorm pick` or `brainstorm reject` to change the status of an idea.", ""]
        lines += ["| ID | Status | Elo | Idea | Effort (days) | Existing tool |", "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            c = Critique.model_validate_json(r["critique"]) if r["critique"] else None
            effort = f"{c.effort_days:g}" if c else ""
            existing = (c.existing_tool or "") if c else ""
            idea = f"**{r['title']}**: {r['pitch']}".replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{r['id']}` | {r['status']} | {r['elo']:.0f} | {idea} | {effort} | {existing.replace('|', '/')} |")
        path.write_text("\n".join(lines) + "\n")
        return path

    # ----- bench -----
    def bench_add(self, problem: str) -> int:
        cur = self.db.execute("INSERT INTO bench_problems (problem) VALUES (?)", (problem,))
        self.db.commit()
        return cur.lastrowid

    def bench_problems(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM bench_problems ORDER BY id").fetchall()

    def bench_save(self, problem_id: int, system: str, ideas: list[tuple[str, str]], cost: float) -> None:
        self.db.execute("DELETE FROM bench_ideas WHERE problem_id = ? AND system = ?", (problem_id, system))
        per = cost / max(len(ideas), 1)
        for title, pitch in ideas:
            self.db.execute(
                "INSERT INTO bench_ideas (problem_id, system, title, pitch, cost_usd) VALUES (?, ?, ?, ?, ?)",
                (problem_id, system, title, pitch, per),
            )
        self.db.commit()

    def bench_ideas(self, unrated_only: bool = False) -> list[sqlite3.Row]:
        q = "SELECT * FROM bench_ideas" + (" WHERE useful IS NULL" if unrated_only else "")
        return self.db.execute(q).fetchall()

    def bench_rate(self, row_id: int, useful: bool) -> None:
        self.db.execute("UPDATE bench_ideas SET useful = ? WHERE id = ?", (int(useful), row_id))
        self.db.commit()


def _row_to_idea(r: sqlite3.Row) -> Idea:
    return Idea(
        id=r["id"], title=r["title"], pitch=r["pitch"], trigger=r["trigger"], persona=r["persona"], elo=r["elo"],
        critique=Critique.model_validate(json.loads(r["critique"])) if r["critique"] else None,
    )
