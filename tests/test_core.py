import itertools

import pytest

from brainstorm import dedup, miner, tournament
from brainstorm.models import Idea
from brainstorm.redact import redact


@pytest.mark.parametrize(("command", "secret"), [
    ("export GITHUB_TOKEN={}", "ghp_" + "x" * 36),
    ("curl -H 'Authorization: Bearer {}' https://example.test", "abc.def.ghi1234567"),
    ("git clone https://user:{}@example.test/a/b.git", "example-pass"),
    ("git clone https://{}@example.test/a/b.git", "example-token"),
    ("psql --password={}", "example-pass"),
    ("psql --password '{}'", "two words"),
    ("SERVICE_API_KEY={} python app.py", "sk-" + "x" * 24),
    ("aws configure set aws_secret_access_key {}", "AKIA" + "A" * 16),
    ("mysql -u root -p{}", "example-pass"),
])
def test_redact_removes_secrets(command, secret):
    assert secret not in redact(command.format(secret))


def test_redact_keeps_normal_commands():
    assert redact("git push origin main") == "git push origin main"


def test_parse_zsh_bash_fish():
    zsh = ": 1700000000:0;git pull\n: 1700000100:0;npm test\n"
    assert [e.cmd for e in miner.parse_history(zsh)] == ["git pull", "npm test"]
    assert miner.parse_history(zsh)[0].ts == 1700000000
    bash = "#1700000000\ngit pull\nnpm test\n"
    entries = miner.parse_history(bash)
    assert [e.cmd for e in entries] == ["git pull", "npm test"] and entries[0].ts == 1700000000
    fish = "- cmd: git pull\n  when: 1700000000\n- cmd: npm test\n  when: 1700000001\n"
    assert [e.cmd for e in miner.parse_history(fish, "fish")] == ["git pull", "npm test"]


def test_normalize_shapes():
    assert miner.normalize("git checkout -b feature/abc-123") == "git checkout -b <path>"
    assert miner.normalize("FOO=1 sudo docker compose up -d") == "docker compose up -d"
    assert miner.normalize("kubectl logs pod-xyz | grep error") == "kubectl logs pod-xyz"


def test_find_sequences_detects_repeated_workflow():
    day = 86400
    cmds = []
    for d in range(5):
        cmds += [("git pull", d), ("npm install", d), ("npm test", d), ("ls", d), (f"vim file{d}.py", d)]
    entries = [miner.HistoryEntry(c, 1700000000 + d * day + k) for k, (c, d) in enumerate(cmds)]
    seqs = miner.find_sequences(entries)
    assert seqs, "expected a repeated sequence"
    top = seqs[0]
    assert "git pull -> npm install -> npm test" in top.text
    assert top.days == 5


def _idea(title, pitch="", p=0.5, elo=1200.0):
    return Idea(id=title[:8], title=title, pitch=pitch, probability=p, elo=elo)


def test_dedupe_merges_near_duplicates():
    ideas = [
        _idea("Branch cleanup", "Delete local git branches that are already merged into main", 0.6),
        _idea("Merged branch cleaner", "Delete local git branches already merged into main automatically", 0.2),
        _idea("Flaky test tracker", "Rank CI tests that fail then pass on retry", 0.3),
    ]
    kept, dropped = dedup.dedupe(ideas)
    assert dropped == 1 and len(kept) == 2
    assert any(i.title == "Merged branch cleaner" for i in kept)  # least probable survives


def test_elo_update_and_symmetry():
    a, b = _idea("a"), _idea("b")
    tournament.update_elo(a, b, 1.0)
    assert a.elo > 1200 > b.elo
    assert abs((a.elo - 1200) + (b.elo - 1200)) < 1e-9
    c, d = _idea("c"), _idea("d")
    tournament.update_elo(c, d, 0.5)
    assert c.elo == d.elo == 1200


def test_swiss_pairs_avoid_rematches():
    ideas = [_idea(f"idea{i}", elo=1200 + i) for i in range(6)]
    played = set()
    first = tournament.swiss_pairs(ideas, played)
    played |= {frozenset((a.id, b.id)) for a, b in first}
    second = tournament.swiss_pairs(ideas, played)
    assert len(first) == len(second) == 3
    assert not ({frozenset((a.id, b.id)) for a, b in second} & {frozenset((a.id, b.id)) for a, b in first})


def test_sharing_requires_explicit_consent(monkeypatch):
    from brainstorm.cli import _yes

    def closed_input(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", closed_input)
    assert not _yes("Share?", False)
    assert _yes("Share?", True)
    for answer in ["", "no", "yesterday"]:
        monkeypatch.setattr("builtins.input", lambda prompt: answer)
        assert not _yes("Share?", False)
    monkeypatch.setattr("builtins.input", lambda prompt: "Yes")
    assert _yes("Share?", False)


def test_secrets_redacted_before_normalization():
    assert "private" not in miner.normalize("tool --token 'private value'")
    assert "private" not in miner._commit_shape("update --password 'private value'")
