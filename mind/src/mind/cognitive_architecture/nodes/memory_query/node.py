"""Memory query generation node"""

from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from mind.cognitive_architecture.nodes.base import LLMNode, entity_tag
from mind.cognitive_architecture.nodes.query_context import SOCIAL_INTERACTIONS, searchable_events
from mind.cognitive_architecture.observations import MindEvent, MindEventType
from mind.cognitive_architecture.state import PipelineState
from mind.logging_config import get_logger

from .models import MAX_QUERIES, MemoryQueryOutput

logger = get_logger()

# The search needs the present moment, not the whole history reflection reads.
MAX_TRANSCRIPT_LINES = 6
MAX_EVENT_LINES = 6


def _refused_by_a_thing(event: MindEvent) -> bool:
    """A busy apple or an occupied bed, which the model would spend a query on regardless."""
    return (
        event.event_type == MindEventType.INTERACTION_BID_REJECTED
        and event.payload.get("interaction_name") not in SOCIAL_INTERACTIONS
    )


def _format_moment(state: PipelineState) -> str:
    """What was just said and what just happened, as prompt sections, or "" when neither.

    Each section brings its own instruction, so a turn with no conversation and no events
    renders exactly the prompt it would without them.
    """
    own_id = state.observation.entity_id
    lines = [
        f"{'You' if m.speaker_id == own_id else m.speaker_name}: {m.message}"
        for messages in state.conversation_histories.values()
        for m in messages
        if not m.is_system
    ][-MAX_TRANSCRIPT_LINES:]
    events = [
        str(event)
        for event in searchable_events(state.recent_events)
        if not _refused_by_a_thing(event)
    ][-MAX_EVENT_LINES:]

    sections = ""
    if lines:
        sections += (
            "\n\n### Conversation So Far\n" + "\n".join(lines) + "\n\n"
            "Write exactly two queries for this conversation: a short phrase for what the last "
            "line is about (its things and events), and one naming the person who said it. Write "
            "every other query as if nobody had spoken, from the person's needs and goals, the "
            "others in view and the surroundings."
        )
    if events:
        sections += (
            "\n\n### What Just Happened\n" + "\n".join(events) + "\n\n"
            "Give one query to the latest of these if it matters to the person now."
        )
    return sections


class MemoryQueryNode(LLMNode):
    """Generates diverse queries to search long-term memory"""

    step_name = "memory_query"

    def __init__(self, llm: BaseChatModel):
        # Load prompt template
        prompt_path = Path(__file__).parent / "prompt.md"
        prompt = PromptTemplate.from_template(prompt_path.read_text(encoding="utf-8"))

        super().__init__(llm, prompt, output_model=MemoryQueryOutput, max_retries=2)

    def prepare_output(self, data, state):
        """Read the queries out of the near-miss shapes models actually send.

        The search needs a handful of phrases, so a bare list, one phrase, items
        wrapped in objects, or a sixth query are all usable answers. Re-asking
        for them cost a full round-trip on about half of all cycles, and a model
        that repeated the shape three times lost the NPC its whole decision.
        Anything holding no phrase is returned unchanged for validation to refuse.
        """
        raw = data.get("queries") if isinstance(data, dict) else data
        items = raw if isinstance(raw, list) else [raw]
        queries: list[str] = []
        for item in items:
            values = item.values() if isinstance(item, dict) else [item]
            phrase = next((v.strip() for v in values if isinstance(v, str) and v.strip()), None)
            if phrase is not None and phrase not in queries:
                queries.append(phrase)
        if not queries or (isinstance(raw, str) and not isinstance(data, dict)):
            # Bare prose is not a query list, whatever json_repair made of it.
            return data
        return {"queries": queries[:MAX_QUERIES]}

    async def process(self, state: PipelineState) -> PipelineState:
        """Generate memory queries from observation"""
        output = await self.call_llm(
            state,
            working_memory=str(state.working_memory),
            observation=str(state.observation),
            moment=_format_moment(state),
            format_instructions=self.get_format_instructions(),
        )

        state.memory_queries = output.queries
        logger.debug(
            f"{entity_tag(state)} Generated {len(output.queries)} memory queries: {output.queries}"
        )
        return state
