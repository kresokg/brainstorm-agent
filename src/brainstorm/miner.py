"""Local evidence mining. Plain code, no LLM: raw history never leaves the machine.

Finds:
- command sequences you repeat (shell history: zsh, bash, fish)
- commands you run most
- recurring commit-message patterns (git log)
- TODO / FIXME / HACK markers (git grep)
Only the redacted patterns are handed to the model.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .redact import redact

# Commands too generic to be interesting on their own.
NOISE = {"ls", "cd", "pwd", "clear", "exit", "history", "ll", "la", "cat", "less", "vim", "nvim", "code", "echo", "z", "man"}


@dataclass
class HistoryEntry:
    cmd: str
    ts: int | None = None


@dataclass
class Pattern:
    kind: str  # "sequence" | "command" | "commit" | "todo"
    text: str
    count: int
    days: int = 0
    examples: list[str] = field(default_factory=list)

    def line(self) -> str:
        extra = f" on {self.days} different days" if self.days else ""
        ex = f" (e.g. {self.examples[0]})" if self.examples else ""
        return f"- [{self.kind}] {self.text} x{self.count}{extra}{ex}"


@dataclass
class Evidence:
    patterns: list[Pattern] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def to_prompt(self, limit: int = 40) -> str:
        if not self.patterns:
            return "(no local evidence collected)"
        lines = [p.line() for p in self.patterns[:limit]]
        return "\n".join(lines)


# ---------------- shell history ----------------

def default_history_files() -> list[Path]:
    home = Path.home()
    candidates = []
    if os.environ.get("HISTFILE"):
        candidates.append(Path(os.environ["HISTFILE"]))
    candidates += [
        home / ".zsh_history",
        home / ".bash_history",
        home / ".local/share/fish/fish_history",
    ]
    seen, out = set(), []
    for c in candidates:
        if c.exists() and c not in seen:
            seen.add(c)
            out.append(c)
    return out


_ZSH_EXT = re.compile(r"^: (\d+):\d+;(.*)$")


def parse_history(text: str, kind: str | None = None) -> list[HistoryEntry]:
    """Parse zsh (plain or extended), bash (optionally with #timestamps) or fish history."""
    lines = text.splitlines()
    if kind is None:
        if any(l.startswith("- cmd: ") for l in lines[:50]):
            kind = "fish"
        elif any(_ZSH_EXT.match(l) for l in lines[:50]):
            kind = "zsh"
        else:
            kind = "bash"
    entries: list[HistoryEntry] = []
    if kind == "fish":
        current: HistoryEntry | None = None
        for l in lines:
            if l.startswith("- cmd: "):
                current = HistoryEntry(l[7:].strip())
                entries.append(current)
            elif l.strip().startswith("when:") and current is not None:
                try:
                    current.ts = int(l.split(":", 1)[1])
                except ValueError:
                    pass
        return entries
    if kind == "zsh":
        buf: HistoryEntry | None = None
        for l in lines:
            m = _ZSH_EXT.match(l)
            if m:
                buf = HistoryEntry(m.group(2), int(m.group(1)))
                entries.append(buf)
            elif buf is not None and buf.cmd.endswith("\\"):
                buf.cmd = buf.cmd[:-1] + "\n" + l  # multi-line command
            elif l.strip():
                buf = HistoryEntry(l)
                entries.append(buf)
        return entries
    ts = None
    for l in lines:
        if re.fullmatch(r"#\d{9,}", l.strip()):
            ts = int(l.strip()[1:])
            continue
        if l.strip():
            entries.append(HistoryEntry(l, ts))
            ts = None
    return entries


def read_history(paths: list[Path] | None = None) -> tuple[list[HistoryEntry], list[str]]:
    paths = paths if paths is not None else default_history_files()
    entries: list[HistoryEntry] = []
    used = []
    for p in paths:
        try:
            raw = p.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            continue
        kind = "fish" if "fish" in p.name else None
        entries += parse_history(raw, kind)
        used.append(str(p))
    return entries, used


_PLACEHOLDERS = [
    (re.compile(r"^https?://\S+$"), "<url>"),
    (re.compile(r"^[~./].*|.*/.*"), "<path>"),
    (re.compile(r"^\d+(\.\d+)*$"), "<n>"),
    (re.compile(r"^[0-9a-f]{7,40}$"), "<sha>"),
]


def normalize(cmd: str) -> str:
    """Reduce a command to its shape: program, subcommand and flags; arguments become placeholders."""
    cmd = redact(cmd.strip().split("\n")[0])
    # only the first command of a pipeline/chain defines the shape here
    cmd = re.split(r"\s*(?:\|\||&&|;|\|)\s*", cmd)[0]
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    while toks and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[0]):
        toks = toks[1:]  # leading env assignments
    if toks and toks[0] in {"sudo", "time", "noglob", "command"}:
        toks = toks[1:]
    if not toks:
        return ""
    out = [toks[0]]
    for t in toks[1:6]:
        if t.startswith("-"):
            out.append(t.split("=")[0])
            continue
        for pat, ph in _PLACEHOLDERS:
            if pat.match(t):
                t = ph
                break
        else:
            if len(out) > 2 or " " in t or len(t) > 24:
                t = "<arg>"
        out.append(t)
    return " ".join(out)


def _day(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


SESSION_GAP = 30 * 60  # seconds; a longer pause starts a new work session


def find_sequences(entries: list[HistoryEntry], min_count: int = 3, max_len: int = 4) -> list[Pattern]:
    """Repeated runs of 2..max_len consecutive commands within one work session, ignoring noise commands."""
    norm = [(normalize(e.cmd), e) for e in entries]
    norm = [(n, e) for n, e in norm if n and n.split()[0] not in NOISE]
    counts: Counter[tuple[str, ...]] = Counter()
    days: dict[tuple[str, ...], set] = defaultdict(set)
    examples: dict[tuple[str, ...], list[str]] = {}
    for n in range(2, max_len + 1):
        for i in range(len(norm) - n + 1):
            window = norm[i : i + n]
            key = tuple(w[0] for w in window)
            if len(set(key)) == 1:
                continue  # same command repeated is not a workflow
            ts = [w[1].ts for w in window]
            if all(t is not None for t in ts) and any(b - a > SESSION_GAP for a, b in zip(ts, ts[1:])):
                continue  # spans two work sessions
            counts[key] += 1
            d = _day(window[0][1].ts)
            if d:
                days[key].add(d)
            examples.setdefault(key, [redact(" && ".join(w[1].cmd.split("\n")[0] for w in window))[:200]])
    pats = [
        Pattern("sequence", " -> ".join(k), c, len(days[k]), examples[k])
        for k, c in counts.items()
        if c >= min_count
    ]
    # Prefer longer sequences: drop a sequence if a longer one containing it has nearly the same count.
    pats.sort(key=lambda p: (-p.text.count("->"), -p.count))
    kept: list[Pattern] = []
    for p in pats:
        if any(p.text in k.text and k.count >= p.count * 0.8 for k in kept):
            continue
        kept.append(p)
    kept.sort(key=lambda p: (-(p.days or 0), -p.count * (p.text.count("->") + 1)))
    return kept


def top_commands(entries: list[HistoryEntry], n: int = 15) -> list[Pattern]:
    c = Counter(normalize(e.cmd) for e in entries)
    out = []
    for cmd, count in c.most_common(n * 3):
        if not cmd or cmd.split()[0] in NOISE or len(cmd.split()) < 2:
            continue
        out.append(Pattern("command", cmd, count))
        if len(out) >= n:
            break
    return out


# ---------------- git ----------------

def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _commit_shape(subject: str) -> str:
    s = redact(subject).lower()
    s = re.sub(r"\b[0-9a-f]{7,40}\b", "<sha>", s)
    s = re.sub(r"v?\d+(\.\d+)+", "<version>", s)
    s = re.sub(r"#\d+|\b\d+\b", "<n>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return " ".join(s.split()[:4])


def commit_patterns(repos: list[Path], since_days: int = 90, min_count: int = 3) -> list[Pattern]:
    c: Counter[str] = Counter()
    ex: dict[str, str] = {}
    for repo in repos:
        for subj in _git(repo, "log", f"--since={since_days}.days", "--pretty=%s", "--no-merges").splitlines():
            shape = _commit_shape(subj)
            if not shape:
                continue
            c[shape] += 1
            ex.setdefault(shape, redact(subj)[:120])
    return [Pattern("commit", s, n, examples=[ex[s]]) for s, n in c.most_common(20) if n >= min_count]


def todo_patterns(repos: list[Path], limit: int = 15) -> list[Pattern]:
    out = []
    for repo in repos:
        res = _git(repo, "grep", "-n", "-I", "-E", r"(TODO|FIXME|HACK)\b")
        lines = res.splitlines()
        if not lines:
            continue
        out.append(Pattern("todo", f"{len(lines)} TODO/FIXME/HACK markers in {repo.name}", len(lines),
                           examples=[redact(lines[0])[:160]]))
        for l in lines[:limit]:
            out.append(Pattern("todo", redact(l)[:160], 1))
    return out[:limit]


def find_repos(roots: list[Path], max_depth: int = 2) -> list[Path]:
    repos = []
    for root in roots:
        root = root.expanduser()
        if (root / ".git").exists():
            repos.append(root)
            continue
        if max_depth <= 0 or not root.is_dir():
            continue
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir() and not child.name.startswith("."):
                    repos += find_repos([child], max_depth - 1)
        except OSError:
            pass
    return repos


# ---------------- entry point ----------------

def mine(history_paths: list[Path] | None = None, repo_roots: list[Path] | None = None) -> Evidence:
    ev = Evidence()
    entries, used = read_history(history_paths)
    ev.sources += used
    if entries:
        ev.patterns += find_sequences(entries)[:20]
        ev.patterns += top_commands(entries)[:10]
    repos = find_repos(repo_roots or [Path.cwd()])
    if repos:
        ev.sources += [str(r) for r in repos]
        ev.patterns += commit_patterns(repos)[:10]
        ev.patterns += todo_patterns(repos)[:10]
    for p in ev.patterns:
        p.text = redact(p.text)
    return ev
