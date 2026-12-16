"""Data shapes shared across the pipeline. Pydantic models double as structured-output schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ---------- structured model outputs ----------

class GeneratedIdea(BaseModel):
    title: str = Field(description="Short name, under 8 words")
    pitch: str = Field(description="One or two sentences: what it does and for whom")
    trigger: str = Field(description="The concrete pain or evidence that motivates it")
    probability: float = Field(description="Estimated probability that a typical assistant would suggest this idea, 0 to 1")


class IdeaBatch(BaseModel):
    ideas: list[GeneratedIdea]


class Critique(BaseModel):
    feasible: bool = Field(description="Can one developer build a first version in a weekend?")
    issues: list[str] = Field(description="Concrete problems: edge cases, risks, unclear scope")
    existing_tool: str = Field(description="Name of an existing tool that already solves this, or empty string")
    revised_pitch: str = Field(description="An improved pitch that addresses the issues; if an existing tool covers it, reframe as 'configure/wrap X'")
    effort_days: float = Field(description="Rough effort for a first version, in days")


class MatchVerdict(BaseModel):
    reasoning: str = Field(description="Two or three sentences comparing the ideas")
    winner: str = Field(description="'A' or 'B'")


class EvolvedIdea(BaseModel):
    title: str
    pitch: str
    trigger: str
    how: str = Field(description="Which parent ideas were combined, simplified or grounded, and how")


class EvolvedBatch(BaseModel):
    ideas: list[EvolvedIdea]


class Spec(BaseModel):
    name: str
    summary: str
    inputs: list[str]
    outputs: list[str]
    steps: list[str] = Field(description="Ordered implementation steps")
    edge_cases: list[str]
    stack: str
    first_milestone: str = Field(description="The smallest version worth using")


# ---------- internal state ----------

class Idea(BaseModel):
    id: str
    title: str
    pitch: str
    trigger: str = ""
    persona: str = ""
    probability: float = 0.5
    elo: float = 1200.0
    matches: int = 0
    critique: Critique | None = None
    cluster: int | None = None
    generation: int = 0

    def text(self) -> str:
        return f"{self.title}: {self.pitch}"
