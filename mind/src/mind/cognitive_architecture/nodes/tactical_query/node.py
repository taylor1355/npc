"""Memory queries written from the observation itself, with no LLM call.

On a tactical turn this replaces ``MemoryQueryNode``. The search embeds each phrase, so
what matters is that the phrases name the goal, people, place and events of the moment,
all of which the observation already states in words. That saves a full round-trip, about
half of a decision's latency (NPC-2616).
"""

from collections.abc import Iterator

from mind.cognitive_architecture.nodes.base import Node, entity_tag
from mind.cognitive_architecture.nodes.memory_query.models import MAX_QUERIES
from mind.cognitive_architecture.observations import MindEvent, MindEventType, Observation
from mind.cognitive_architecture.state import PipelineState
from mind.logging_config import get_logger

logger = get_logger()

MAX_QUERY_ENTITIES = 3
MAX_QUERY_CHARS = 200

# Events whose rendering says what happened in words. The rest are left out: the mind's own
# choices and bid bookkeeping would search for the machinery, and a conversation update
# carries only an id (the heard line is read from the typed transcript instead).
_QUERYABLE_EVENTS = frozenset(
    {
        MindEventType.DEED_PERCEIVED,
        MindEventType.ERROR,
        MindEventType.INTERACTION_BID_REJECTED,
        MindEventType.INTERACTION_CANCELED,
        MindEventType.INTERACTION_FINISHED,
        MindEventType.INTERACTION_STARTED,
    }
)


def _goal_phrase(state: PipelineState) -> str:
    """What the person is after: the substrate's goal, else their own, else a pressing need."""
    observation = state.observation
    goal = observation.goal
    if goal is not None:
        if goal.active_goal is not None:
            return goal.active_goal.label
        if goal.goals:
            return max(goal.goals, key=lambda summary: summary.urgency).label
    if state.working_memory.active_goals:
        return state.working_memory.active_goals[0]
    if observation.needs is not None and observation.needs.needs:
        need, _ = min(observation.needs.needs.items(), key=lambda item: item[1])
        return f"satisfying {need}"
    return ""


def _heard_phrase(state: PipelineState) -> str:
    """The latest line someone else said in a live conversation."""
    for messages in reversed(list(state.conversation_histories.values())):
        for message in reversed(messages):
            if not message.is_system and message.speaker_id != state.observation.entity_id:
                return f"{message.speaker_name}: {message.message}"
    return ""


def _event_phrase(events: list[MindEvent]) -> str:
    latest = next((e for e in reversed(events) if e.event_type in _QUERYABLE_EVENTS), None)
    return str(latest) if latest is not None else ""


def _entities_phrase(observation: Observation) -> str:
    """The nearest visible things, by display name."""
    if observation.vision is None:
        return ""
    entities = list(observation.vision.visible_entities)
    if observation.status is not None:
        x, y = observation.status.position
        entities.sort(key=lambda e: max(abs(e.position[0] - x), abs(e.position[1] - y)))
    names = dict.fromkeys(e.display_name.strip() for e in entities if e.display_name.strip())
    return ", ".join(list(names)[:MAX_QUERY_ENTITIES])


def _place_phrase(observation: Observation) -> str:
    name = observation.status.current_zone_name if observation.status is not None else None
    return f"at {name}" if name else ""


def _phrases(state: PipelineState) -> Iterator[str]:
    yield _goal_phrase(state)
    yield _heard_phrase(state)
    yield _event_phrase(state.recent_events)
    yield _entities_phrase(state.observation)
    yield _place_phrase(state.observation)
    # Only reached for when the observation named nothing to search for.
    yield state.working_memory.situation_assessment


def synthesize_tactical_queries(state: PipelineState) -> list[str]:
    """Up to ``MAX_QUERIES`` distinct phrases, most decision-relevant first.

    Empty when the state names nothing at all, in which case nothing is retrieved.
    """
    phrases = (" ".join(phrase.split())[:MAX_QUERY_CHARS] for phrase in _phrases(state))
    return list(dict.fromkeys(phrase for phrase in phrases if phrase))[:MAX_QUERIES]


class TacticalQueryNode(Node):
    """Synthesizes memory queries deterministically from the current state"""

    step_name = "tactical_query"

    async def process(self, state: PipelineState) -> PipelineState:
        state.memory_queries = synthesize_tactical_queries(state)
        logger.debug(
            f"{entity_tag(state)} Synthesized {len(state.memory_queries)} memory queries: "
            f"{state.memory_queries}"
        )
        return state
