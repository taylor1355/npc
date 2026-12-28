"""Reflection node implementation.

One LLM call that does what cognitive_update and action_selection used to do in
two: update working memory, form new memories, and choose an action. Merging
them removes a full round-trip and the ~1,000-1,900 tokens per cycle the two
prompts duplicated (world knowledge, recent events, personality, format
scaffolding), and lets the static half of the prompt be served from the
provider's cache (NPC-1319).
"""

from pathlib import Path
from typing import cast

from json_repair import loads as json_repair_loads
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from pydantic import ValidationError

from mind.cognitive_architecture.actions import Action, ActionType
from mind.cognitive_architecture.actions.models import normalize_remark_reply
from mind.cognitive_architecture.nodes.base import LLMNode, entity_tag
from mind.cognitive_architecture.nodes.formatting import (
    format_conversation_histories,
    format_goal_options,
    format_personality,
    format_recent_events,
    format_substrate_goal,
    format_terseness_instruction,
)
from mind.cognitive_architecture.nodes.formatting import (
    format_interaction_status as _format_interaction_status,
)
from mind.cognitive_architecture.observations import MindEvent, MindEventType
from mind.cognitive_architecture.place_query import PlaceQueryRequest
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import (
    FormedMemory,
    NewMemory,
    WorkingMemory,
)
from mind.knowledge import KnowledgeBase, KnowledgeFile
from mind.logging_config import get_logger

from .models import ReflectionOutput

logger = get_logger()

# Splits prompt.md into the cacheable static prefix (everything up to and
# including this line) and the per-call dynamic suffix. Exactly one occurrence
# is required; the prompt-contract test pins that.
CACHE_BREAKPOINT_MARKER = (
    "<!-- CACHE BREAKPOINT: nothing above this line may vary between calls -->"
)


# Reply length is most of a decision's latency: this cut a Haiku reply from about 550
# tokens to 360 and its median time from 4.1 s to 2.9 s (NPC-2616). Dynamic suffix only.
TACTICAL_BREVITY_INSTRUCTION = (
    "This is a quick tactical moment, not a long reflection. Keep each working-memory field "
    "to one short sentence or at most two short list items, but still store memories: when "
    "the newest line or event tells you something (a fact, a request, where someone is "
    "going) or something happens to a person you know, add one single-sentence memory of it "
    "with the names and details. Earlier lines and events are already stored. Add nothing "
    "for greetings, goodbyes, invitations to talk, or your own movements, waiting and plans."
)


def _format_remark_catalogue(state: PipelineState) -> str:
    """The "Remarks You Can Name" block, or "" when no remark turn is possible.

    Present only with a catalogue, a live interaction, and an interaction that
    advertises the remark parameter: the same condition under which Action
    validation REQUIRES utterance_element, so the list is shown exactly when
    naming one is owed (NPC-1916, Decision 3). The catalogue renders the lines;
    it owns the vocabulary.
    """
    catalogue = state.remark_catalogue
    observation = state.observation
    if catalogue is None or observation is None or not observation.is_interacting():
        return ""
    if not catalogue.applies_to(observation.status.act_parameter_hints()):
        return ""
    return "\n\n### Remarks You Can Name\n" + catalogue.prompt_block()


def _format_dimension_calibration(state: PipelineState) -> str:
    """The "How Your Words Are Weighed" block, or "" when no dimension applies.

    Shown under the same condition Action validation REQUIRES the dimension
    parameter -- a catalogue, a live interaction, and an interaction advertising
    the parameter -- so the calibration is in front of the model exactly when a
    value is owed (NPC-2312). The catalogue renders the text; it owns the
    vocabulary.
    """
    dimensions = state.dimensions
    observation = state.observation
    if dimensions is None or observation is None or not observation.is_interacting():
        return ""
    block = dimensions.prompt_block(observation.status.act_parameter_hints())
    return "\n\n### How Your Words Are Weighed\n" + block if block else ""


class ReflectionNode(LLMNode):
    """Updates cognitive state and selects an action in a single call.

    Named for the conscious rung of the cognition-escalation ladder: this node
    is one full pass of deliberate reflection over the substrate's state.
    """

    step_name = "reflection"

    def __init__(self, llm: BaseChatModel):
        raw = (Path(__file__).parent / "prompt.md").read_text(encoding="utf-8")
        if raw.count(CACHE_BREAKPOINT_MARKER) != 1:
            raise ValueError(
                f"prompt.md must contain exactly one cache-breakpoint marker, "
                f"found {raw.count(CACHE_BREAKPOINT_MARKER)}"
            )
        static_text, dynamic_text = raw.split(CACHE_BREAKPOINT_MARKER)
        dynamic_prompt = PromptTemplate.from_template(dynamic_text)

        super().__init__(llm, dynamic_prompt, output_model=ReflectionOutput, max_retries=2)

        # The static prefix is formatted exactly ONCE, here: its two variables
        # (world knowledge, format instructions) are fixed at construction, so
        # the bytes are identical across every call and every NPC -- the
        # property the provider cache keys on. build_static_prefix raises if a
        # dynamic variable leaked above the breakpoint. Assigned after
        # super().__init__ because format instructions need the parser it sets
        # up.
        world_knowledge = KnowledgeBase.get(
            [
                KnowledgeFile.NEEDS,
                KnowledgeFile.INTERACTIONS,
                KnowledgeFile.MOVEMENT,
                KnowledgeFile.ACTIVITY,
            ]
        )
        # The marker is the SPLIT POINT only -- it is not appended to the
        # sent bytes, so no implementation-detail string reaches the model
        # (review nit, PR #31). Cache identity is unaffected: the prefix is
        # still byte-identical across calls.
        self.static_prefix = LLMNode.build_static_prefix(
            static_text,
            world_knowledge=world_knowledge,
            format_instructions=self.get_format_instructions(),
        )
        self.cache_control = True

    def prepare_output(self, data, state):
        """Fill what the named remark already fixes before validation (validation is pure)."""
        if not isinstance(data, dict) or "chosen_action" not in data:
            return data
        return {**data, "chosen_action": normalize_remark_reply(data["chosen_action"], state)}

    async def process(self, state: PipelineState) -> PipelineState:
        """Reflect once: update working memory, form memories, choose an action"""

        # Format memories for prompt
        memories_text = "\n".join([str(m) for m in state.retrieved_memories])
        if not memories_text:
            memories_text = "No relevant memories found."

        # Shared helpers keep these renderings identical across the pipeline
        personality_text, dims_text = format_personality(
            state.personality_traits, state.personality_dimensions
        )

        # Format available actions
        actions_text = "\n".join([f"- {str(action)}" for action in state.available_actions])

        goal_obs = state.observation.goal if state.observation else None

        # Dynamic suffix only (the static prefix must stay byte-identical). Empty
        # unless a conversation is active AND wits is strained, so a fresh or
        # unreported mind renders exactly the prompt it always did.
        terseness = format_terseness_instruction(state.wits) if state.conversation_histories else ""
        terseness_text = f"\n\n{terseness}" if terseness else ""

        working_memory_text = str(state.working_memory)
        if state.wakeup_delta_digest:
            working_memory_text = f"{state.wakeup_delta_digest}\n{working_memory_text}"

        output = cast(
            ReflectionOutput,
            await self.call_llm(
                state,
                # Salvage instead of raise: a parse failure must not cost the whole
                # cycle (the old cognitive_update path lost action, memory write,
                # and telemetry together -- NPC-1195).
                on_exhausted=lambda raw, error: self._salvage(state, raw, error),
                working_memory=working_memory_text,
                personality_traits=personality_text,
                personality_dimensions=dims_text,
                # Ground the "am I interacting?" belief in the fresh observation so
                # a stale working-memory belief gets corrected this cycle (NPC-688).
                interaction_status=_format_interaction_status(state.observation),
                conversation_histories=format_conversation_histories(
                    state.conversation_histories,
                    state.observation.entity_id,
                    state.conversation_partners,
                    # The handles the validator and the wire translation resolve
                    # against, derived from the same snapshot (NPC-2021).
                    annotate_handles=True,
                    dimensions=state.dimensions,
                ),
                terseness_instruction=terseness_text,
                # Dynamic suffix only; "" outside a remark-speaking interaction.
                remark_catalogue=_format_remark_catalogue(state),
                dimension_calibration=_format_dimension_calibration(state),
                substrate_goal=format_substrate_goal(goal_obs),
                goal_options=format_goal_options(goal_obs),
                retrieved_memories=memories_text,
                recent_events=format_recent_events(state.recent_events),
                observation_text=str(state.observation),
                available_actions=actions_text,
                brevity_instruction=(
                    f"\n\n{TACTICAL_BREVITY_INSTRUCTION}"
                    if state.deliberation == "tactical"
                    else ""
                ),
            ),
        )

        # Update state with new working memory
        state.working_memory = output.updated_working_memory

        # Add new memories to daily buffer, stamped with the circumstances they
        # were FORMED under (NPC-1476). This is the single append site - the
        # _salvage path flows through this same line - and the observation here
        # is live and fully populated, which is exactly what consolidation
        # cannot say for itself a whole day later.
        # PipelineState.observation is a required field; only `status` inside it
        # is optional, and FormedMemory.stamp is what handles that.
        state.daily_memories.extend(
            FormedMemory.stamp(
                memory,
                state.observation.status,
                formed_at_time=state.observation.current_simulation_time,
            )
            for memory in output.new_memories
        )

        state.chosen_action = output.chosen_action
        # A sibling output, not an action parameter. The simulation queues it as
        # one-cycle attention work even when the chosen action is WAIT or is
        # later refused by its own apply boundary.
        state.query = output.query

        # Create ACTION_CHOSEN event
        action_event = MindEvent(
            timestamp=state.observation.current_simulation_time,
            event_type=MindEventType.ACTION_CHOSEN,
            # memory_parameters, not parameters: this event renders into LATER
            # prompts, where a handle would name a different place or message and
            # a real id would put a UUID in the prompt (NPC-1643, NPC-2021).
            payload={
                "action": output.chosen_action.action,
                "parameters": output.chosen_action.memory_parameters(state),
            },
        )
        state.recent_events.append(action_event)

        # Log updated working memory as a single record so the simulation's
        # Events tab shows one entry per thought instead of one per field
        tag = entity_tag(state)
        wm = output.updated_working_memory
        logger.debug(
            f"{tag} Updated working memory:\n"
            f"  Situation: {wm.situation_assessment}\n"
            f"  Active goals: {wm.active_goals}\n"
            f"  Current plan: {wm.current_plan}\n"
            f"  Emotional state: {wm.emotional_state}"
        )

        # Log new memories as a single record for the same reason
        memory_lines = "".join(
            f"\n  [importance={mem.importance}] {mem.content}" for mem in output.new_memories
        )
        logger.debug(f"{tag} Storing {len(output.new_memories)} new memories{memory_lines}")

        # Log action selection
        logger.debug(f"{tag} Evaluated {len(state.available_actions)} available actions")
        logger.debug(f"{tag} Selected: {output.chosen_action}")

        return state

    def _salvage(self, state: PipelineState, raw: str | None, error: Exception) -> ReflectionOutput:
        """Rescue whatever validates from the last raw response, part by part.

        Each field is salvaged independently, so a malformed action does not
        discard a good working-memory update and vice versa. The floors: the
        working memory falls back to the CURRENT one, never an empty one (an
        empty WorkingMemory validates trivially and would silently wipe the
        NPC's mind), and the action falls back to WAIT, which passes every
        branch of the pipeline's downstream re-validation.
        """
        data = json_repair_loads(raw) if raw else None
        if not isinstance(data, dict):
            data = {}

        salvaged_wm: WorkingMemory | None = None
        try:
            candidate = WorkingMemory.model_validate(data.get("updated_working_memory"))
            if str(candidate) != "No working memory":
                salvaged_wm = candidate
        except ValidationError:
            pass

        salvaged_memories: list[NewMemory] = []
        entries = data.get("new_memories")
        if isinstance(entries, list):
            for entry in entries:
                try:
                    salvaged_memories.append(NewMemory.model_validate(entry))
                except ValidationError:
                    continue

        salvaged_action: Action | None = None
        try:
            salvaged_action = Action.model_validate(
                normalize_remark_reply(data.get("chosen_action"), state),
                context={"state": state},
            )
        except ValidationError:
            pass

        salvaged_query: PlaceQueryRequest | None = None
        if data.get("query") is not None:
            try:
                salvaged_query = PlaceQueryRequest.model_validate(data.get("query"))
            except ValidationError as query_error:
                logger.warning(
                    f"{entity_tag(state)} Unsupported or malformed domain query was dropped: "
                    f"{query_error}"
                )
                pass

        logger.warning(
            f"{entity_tag(state)} Reflection failed after retries; salvaged "
            f"working_memory={'yes' if salvaged_wm is not None else 'no (kept current)'}, "
            f"{len(salvaged_memories)} memories, "
            f"action={'yes' if salvaged_action is not None else 'no (falling back to wait)'}: "
            f"{error}"
        )

        if salvaged_wm is None:
            salvaged_wm = state.working_memory
        if salvaged_action is None:
            # model_construct bypasses validation - WAIT is always safe
            salvaged_action = Action.model_construct(action=ActionType.WAIT, parameters={})

        return ReflectionOutput.model_construct(
            updated_working_memory=salvaged_wm,
            new_memories=salvaged_memories,
            chosen_action=salvaged_action,
            query=salvaged_query,
        )
