"""Models for the memory consolidation node"""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ...state import StepTokenUsage


class Insight(BaseModel):
    """A lesson drawn from several of the day's memories."""

    content: str = Field(description="One sentence saying what happened and why, or what it means")
    importance: float = Field(description="Importance score (1-10)", ge=1.0, le=10.0)
    evidence: list[int] = Field(description="Numbers of the two or more memories it rests on")


class ConsolidationOutput(BaseModel):
    """What one night's reflection produces."""

    duplicates: list[list[int]] = Field(
        default_factory=list,
        description="Groups of memory numbers that record the very same event; usually empty",
    )
    insights: list[Insight] = Field(default_factory=list, description="One to three insights")


@dataclass
class ConsolidationReport:
    """What one consolidation did, for logs and the gym."""

    memories_in: int = 0
    memories_written: int = 0
    insights: list[str] = field(default_factory=list)
    # Zero model calls is a normal night: nothing to reflect on, or no budget left.
    usage: StepTokenUsage = field(default_factory=StepTokenUsage)
