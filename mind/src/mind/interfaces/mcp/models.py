"""MCP protocol models - requests, responses, configuration"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from mind.apis.langchain_llm import LangChainModel
from mind.cognitive_architecture.dimension_catalogue import DimensionCatalogue
from mind.cognitive_architecture.memory.retrieval import RetrievalWeights
from mind.cognitive_architecture.remark_catalogue import RemarkCatalogue
from mind.cognitive_architecture.state import PipelineState, StepTokenUsage
from mind.cognitive_architecture.working_memory import WorkingMemory
from mind.constants import (
    CONSOLIDATION_TOKEN_CEILING_PER_DAY,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MEMORY_STORAGE_PATH,
)

# === Configuration Models ===


class MindConfig(BaseModel):
    """Configuration for creating a new mind - traits, LLM, memory, personality only.

    The driven entity (entity_id FK) is a top-level create_mind argument, not config:
    config is pure cognitive configuration, deliberately independent of which entity
    the mind drives.
    """

    traits: list[str]

    # LLM configuration — follows the pipeline's DEFAULT_SMALL_MODEL.
    llm_model: str = LangChainModel.CLAUDE_HAIKU

    # Memory configuration. The defaults live in mind.constants so there is a single
    # named source for them: relink_mind/forget_mind need to name the default storage
    # path without default-constructing a MindConfig, which is the very pattern that
    # made a client-set path unreachable in the first place (NPC-1023).
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    memory_storage_path: str = DEFAULT_MEMORY_STORAGE_PATH

    # Per-mind override of the memory retrieval weights. None uses the shipped
    # defaults (Park's equal weights). Additive with a default, so existing
    # create_mind payloads are unaffected; the simulation-side serializer needs
    # no change until something actually wants to set it. This is the per-NPC
    # door NPC-406 walks through.
    retrieval_weights: RetrievalWeights | None = None

    # Initial state
    initial_working_memory: WorkingMemory | None = None

    # Seed memories, written with NO importance rating and NO timestamp. They
    # have never been through reflection, so nothing has rated them, and the
    # retrieval scorer abstains on both dimensions rather than voting a
    # fabricated midpoint. Batch-rating them at create_mind is a possible later
    # refinement (NPC-400 open question D-2, option C); it is off the per-cycle
    # token budget but was not needed to make retrieval correct.
    initial_long_term_memories: list[str] = Field(default_factory=list)

    # Personality dimensions (numeric trait dimensions from substrate, 0.0-1.0)
    personality_dimensions: dict[str, Annotated[float, Field(ge=0.0, le=1.0)]] = Field(
        default_factory=dict
    )

    # The simulation's wire remarks (NPC-1916). Stable world vocabulary, so it
    # rides the create_mind payload once rather than every observation. Absent
    # when the simulation has no grammar installed; then a conversational turn's
    # utterance_element is optional. An unknown contract_version degrades to
    # None with a warning (see RemarkCatalogue.parse_or_degrade).
    remark_catalogue: RemarkCatalogue | None = None

    @field_validator("remark_catalogue", mode="before")
    @classmethod
    def _degrade_unknown_catalogue(cls, value):
        return RemarkCatalogue.parse_or_degrade(value)

    # The simulation's graded dimensions (NPC-2312): the band table of each, so
    # a mind that writes its own words knows what its numbers mean. Stable world
    # vocabulary, so it rides create_mind once. Absent for an older simulation;
    # then the parameter is only as binding as the simulation's own spec says. An
    # unknown contract_version degrades to None with a warning (see
    # DimensionCatalogue.parse_or_degrade); a malformed table refuses create_mind.
    dimensions: DimensionCatalogue | None = None

    @field_validator("dimensions", mode="before")
    @classmethod
    def _degrade_unknown_dimensions(cls, value):
        return DimensionCatalogue.parse_or_degrade(value)


# === Protocol: Simulation → Mind ===


class DecisionTelemetry(BaseModel):
    """What one decide_action call cost, as measured on the mind side.

    Rides the success response so the simulation can build a per-decision cost
    ledger. Deliberately has no "zero means missing" field: when nothing was
    reported, `provenance` says so explicitly and the counts are to be read as
    unknown rather than as free.
    """

    # "metered"    -- at least one round-trip reported usage; counts are real.
    # "unreported" -- calls were made but every one came back silent.
    provenance: str

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_prompt_tokens: int

    # Tokens written into the provider's prompt cache this decision. Anthropic
    # bills cache writes at a 1.25x premium; without this the first-call cost of
    # caching is invisible on the cost ledger.
    cache_write_tokens: int

    # False means "no provider told us about cache reads", which is a different
    # fact from cached_prompt_tokens == 0 ("told us, and there were none").
    cache_reporting: bool

    model_calls: int
    unreported_calls: int

    # Requested model slug, not necessarily the one the provider served.
    model: str

    # Mind-side pipeline wall time. Excludes transport and queueing, which only
    # the client can see.
    server_ms: int

    per_step: dict[str, StepTokenUsage] = Field(default_factory=dict)
    per_step_ms: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def from_pipeline_state(cls, result: PipelineState, model: str) -> "DecisionTelemetry":
        """Fold a completed pipeline's per-step usage into one decision record."""
        return cls.from_step_usage(
            result.tokens_used,
            per_step_ms=dict(result.time_ms),
            server_ms=sum(result.time_ms.values()),
            model=model,
        )

    @classmethod
    def from_step_usage(
        cls,
        per_step: dict[str, StepTokenUsage],
        *,
        per_step_ms: dict[str, int],
        server_ms: int,
        model: str,
    ) -> "DecisionTelemetry":
        """Fold per-step usage into one decision record.

        The one fold behind both the success path (usage from a completed
        PipelineState) and the failure paths (usage from the round-trip ledger,
        where per-step timings do not exist and ``server_ms`` is wall time).
        """
        folded = StepTokenUsage()
        for step_usage in per_step.values():
            folded = folded.merged_with(step_usage)

        # Unreported iff calls were made and not one of them reported usage. An
        # empty mapping (no LLM step ran at all, or the state never reached
        # one) is also unreported: we cannot claim a measurement we never took.
        metered = folded.model_calls > 0 and not folded.is_fully_unreported()

        return cls(
            provenance="metered" if metered else "unreported",
            prompt_tokens=folded.prompt_tokens,
            completion_tokens=folded.completion_tokens,
            total_tokens=folded.total_tokens,
            cached_prompt_tokens=folded.cached_prompt_tokens,
            cache_write_tokens=folded.cache_write_tokens,
            cache_reporting=folded.cache_reporting,
            model_calls=folded.model_calls,
            unreported_calls=folded.unreported_calls,
            model=model,
            server_ms=server_ms,
            per_step=dict(per_step),
            per_step_ms=per_step_ms,
        )


# === MCP Tool Response Models ===


class MindStateResponse(BaseModel):
    """Mind state for resources"""

    entity_id: str
    traits: list[str]
    working_memory: WorkingMemory
    daily_memories_count: int
    long_term_memory_count: int
    active_conversations: list[str]  # List of interaction_ids


class ConsolidationResponse(BaseModel):
    """Memory consolidation result with token spend payload (NPC-2728).

    The token fields let the simulation read consolidation cost off the wire
    rather than guessing, and budget_ceiling is the authoritative source for
    the daily cap so the simulation never needs its own copy of the constant.
    """

    status: str
    consolidated_count: int

    # Token spend for this consolidation call.
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    # Budget accounting against the unified daily ceiling.
    budget_ceiling: int = Field(default=CONSOLIDATION_TOKEN_CEILING_PER_DAY)
    budget_remaining: int = Field(default=CONSOLIDATION_TOKEN_CEILING_PER_DAY)
    budget_exceeded: bool = False


MindInfoStatus = Literal[
    "created",
    "released",
    "relinked",
    "forgotten",
    "prewarmed",
    "unsupported",
    "not_found",
]


class MindInfoResponse(BaseModel):
    """Create/cleanup/prewarm result"""

    status: MindInfoStatus
    mind_id: str  # PK: the mind's own identifier
    entity_id: str | None = None  # FK: the driven entity (None for lifecycle ops like cleanup)
    message: str | None = None
