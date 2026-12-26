"""Models for the reflection node"""

from pydantic import BaseModel, Field

from mind.cognitive_architecture.actions import Action
from mind.cognitive_architecture.place_query import PlaceQueryRequest
from mind.cognitive_architecture.working_memory import NewMemory, WorkingMemory


class ReflectionOutput(BaseModel):
    # Both products of one reflection. A comment, not a docstring: pydantic puts a
    # docstring in the JSON schema, so it would be sent to the model on every call.
    #
    # Field order is load-bearing: the model emits the working-memory update
    # BEFORE the action, so the action is generated conditioned on the assessment
    # it just wrote. Flat rather than nested -- a nested schema costs extra
    # format-instruction tokens for no gain and makes partial salvage harder.

    updated_working_memory: WorkingMemory = Field(
        description="Updated working memory incorporating current situation, goals, emotional state, and events"
    )
    new_memories: list[NewMemory] = Field(
        default_factory=list,
        description="New memories to store from this experience (can be empty if nothing significant)",
    )
    chosen_action: Action = Field(description="Selected action to execute")
    query: PlaceQueryRequest | None = Field(
        default=None,
        description=(
            "Optional typed domain query, independent of chosen_action. The current place "
            "handler searches this NPC's own remembered places; answers arrive next cycle "
            "in the generic query_result observation."
        ),
    )
