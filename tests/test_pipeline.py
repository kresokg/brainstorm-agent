"""End-to-end pipeline with a fake LLM: no network, no API key."""

import random

from brainstorm import pipeline
from brainstorm.llm import LLM, BudgetExceeded
from brainstorm.memory import Memory
from brainstorm.models import Critique, EvolvedBatch, EvolvedIdea, GeneratedIdea, IdeaBatch, MatchVerdict, Spec

TOPICS = ["branch cleanup", "flaky test radar", "env drift check", "port killer", "standup notes",
          "docker disk janitor", "pr review queue", "cert expiry watch", "log summarizer", "todo harvester"]


class FakeLLM(LLM):
    def __init__(self, budget=100.0):
        super().__init__(budget_usd=budget, client=object())
        self.rng = random.Random(0)

    def parse(self, schema, system, prompt, *, smart=True, effort="medium", max_tokens=16000):
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded("budget")
        with self._lock:
            self.spent_usd += 0.01
            self.calls += 1
        if schema is IdeaBatch:
            persona = system[:20]
            return IdeaBatch(ideas=[GeneratedIdea(title=f"{t} ({persona[:6]})" if self.rng.random() < .5 else t,
                                                  pitch=f"A tool for {t}", trigger="evidence", probability=self.rng.random())
                                    for t in self.rng.sample(TOPICS, 6)])
        if schema is Critique:
            return Critique(feasible=True, issues=["edge"], existing_tool="", revised_pitch="", effort_days=1)
        if schema is MatchVerdict:
            # prefer ideas mentioning 'flaky' to check the ranking moves
            a, b = prompt.split("# Idea A")[1].split("# Idea B")
            w = "A" if "flaky" in a and "flaky" not in b else "B" if "flaky" in b and "flaky" not in a else self.rng.choice("AB")
            return MatchVerdict(reasoning="", winner=w)
        if schema is EvolvedBatch:
            return EvolvedBatch(ideas=[EvolvedIdea(title=f"evolved {k}", pitch="combo", trigger="x", how="combined")
                                       for k in range(3)])
        if schema is Spec:
            return Spec(name="Flaky radar", summary="s", inputs=["ci"], outputs=["report"], steps=["a"], edge_cases=["b"],
                        stack="python", first_milestone="m")
        raise AssertionError(schema)


def test_full_run(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINSTORM_HOME", str(tmp_path))
    mem = Memory()
    llm = FakeLLM()
    cfg = pipeline.RunConfig(goal="save time", prior_art=False)
    res = pipeline.run(llm, mem, cfg, log=lambda *a: None)
    assert res.ranked and res.generated >= len(res.ranked) - 3
    assert "flaky" in res.ranked[0].title
    assert all(i.matches > 0 for i in res.ranked)
    sid = mem.start_session("save time")
    mem.save_ideas(sid, res.ranked, ranked=True)
    mem.set_status(res.ranked[1].id, "rejected")
    assert "rejected" in mem.taste_examples()
    assert "Idea backlog" in mem.export_markdown().read_text()


def test_budget_stops_early(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINSTORM_HOME", str(tmp_path))
    llm = FakeLLM(budget=0.2)
    res = pipeline.run(llm, None, pipeline.RunConfig(goal="g", prior_art=False), log=lambda *a: None)
    assert res.stopped_early
    assert res.ranked
