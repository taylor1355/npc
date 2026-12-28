"""What each query step is shown of the moment, and how deep a tactical turn searches."""

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from mind.cognitive_architecture.nodes.memory_query.models import MAX_QUERIES
from mind.cognitive_architecture.nodes.memory_query.node import (
    MAX_EVENT_LINES,
    MAX_TRANSCRIPT_LINES,
    MemoryQueryNode,
)
from mind.cognitive_architecture.nodes.memory_retrieval.node import MemoryRetrievalNode
from mind.cognitive_architecture.nodes.tactical_query import synthesize_tactical_queries
from mind.cognitive_architecture.observations import (
    ConversationMessage,
    MindEvent,
    MindEventType,
    Observation,
)
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import WorkingMemory
from mind.constants import DEFAULT_MEMORIES_PER_QUERY, DEFAULT_TACTICAL_MEMORIES_PER_QUERY

BOOKKEEPING = [
    MindEvent(timestamp=600, event_type=kind, payload={"interaction_name": "chat"})
    for kind in (
        MindEventType.INTERACTION_STARTED,
        MindEventType.INTERACTION_FINISHED,
        MindEventType.INTERACTION_BID_PENDING,
        MindEventType.ACTION_CHOSEN,
    )
]


def make_state(*, events=(), histories=None, situation="", **observation) -> PipelineState:
    return PipelineState(
        observation=Observation.model_validate(
            {"entity_id": "wren", "current_simulation_time": 600, **observation}
        ),
        recent_events=list(events),
        conversation_histories=histories or {},
        working_memory=WorkingMemory(situation_assessment=situation),
    )


def said(speaker, text, **fields) -> ConversationMessage:
    return ConversationMessage(
        speaker_id=speaker, speaker_name=speaker.title(), message=text, id=text, **fields
    )


def error(message) -> MindEvent:
    return MindEvent(timestamp=600, event_type=MindEventType.ERROR, payload={"message": message})


def thing(name, x, **interactions) -> dict:
    return {
        "entity_id": f"id_{name}",
        "display_name": name,
        "position": [x, 0],
        "interactions": {key: {"description": text} for key, text in interactions.items()},
    }


def seeing(*things) -> dict:
    return {"status": {"position": [0, 0]}, "vision": {"visible_entities": list(things)}}


async def deep_prompt(state) -> str:
    llm = AsyncMock()
    llm.ainvoke.return_value = AIMessage(content=json.dumps({"queries": ["q"]}))
    await MemoryQueryNode(llm).process(state)
    content = llm.ainvoke.await_args.args[0][0].content
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


class TestDeepPrompt:
    async def test_it_shows_what_was_said_and_what_happened(self):
        prompt = await deep_prompt(
            make_state(
                histories={
                    "t": [
                        said("petra", "Six {coins} for the blanket"),
                        said("wren", "Too dear"),
                        said("system", "Petra waits", is_system=True),
                    ]
                },
                events=[*BOOKKEEPING, error("The stall is shut")],
            )
        )
        assert "Petra: Six {coins} for the blanket\nYou: Too dear\n" in prompt
        assert "### What Just Happened\nError: The stall is shut\n" in prompt
        assert "Petra waits" not in prompt
        assert "chat" not in prompt

    async def test_without_either_the_prompt_is_unchanged(self):
        quiet = await deep_prompt(make_state())
        assert "Conversation So Far" not in quiet
        assert "What Just Happened" not in quiet
        assert "\n\nThe queries should:" in quiet
        assert await deep_prompt(make_state(events=BOOKKEEPING)) == quiet
        silent = {"t": [said("system", "Petra waits", is_system=True)]}
        assert await deep_prompt(make_state(histories=silent)) == quiet

    @pytest.mark.parametrize(("interaction", "shown"), [("chat", True), ("eat", False)])
    async def test_a_refusal_is_shown_only_when_a_person_refused_to_talk(self, interaction, shown):
        refusal = MindEvent(
            timestamp=600,
            event_type=MindEventType.INTERACTION_BID_REJECTED,
            payload={"interaction_name": interaction, "reason": "Not now"},
        )
        assert ("Not now" in await deep_prompt(make_state(events=[refusal]))) is shown

    async def test_only_the_latest_lines_and_events_are_shown(self):
        prompt = await deep_prompt(
            make_state(
                histories={"t": [said("dave", f"line-{i}.") for i in range(20)]},
                events=[error(f"event-{i}.") for i in range(20)],
            )
        )
        assert [i for i in range(20) if f"line-{i}." in prompt] == list(
            range(20 - MAX_TRANSCRIPT_LINES, 20)
        )
        assert [i for i in range(20) if f"event-{i}." in prompt] == list(
            range(20 - MAX_EVENT_LINES, 20)
        )


class TestTwoConversations:
    async def test_the_newest_line_wins_whichever_conversation_it_is_in(self):
        state = make_state(
            histories={
                "opened_first": [said("petra", "Six coins", timestamp=599)],
                "opened_later": [said("dave", f"old-{i}", timestamp=500 + i) for i in range(9)],
            }
        )
        assert "Petra: Six coins\n\nWrite" in await deep_prompt(state)
        assert synthesize_tactical_queries(state) == ["Petra: Six coins"]


class TestAffordanceQueries:
    def test_the_two_nearest_distinct_offers_are_searched_for(self):
        state = make_state(
            **seeing(
                thing("Well", 9, draw="Draw water"),
                thing("Fence", 3, mend="Mend the fence"),
                thing("Bush", 1, pick="Pick berries"),
                thing("Bush", 2, pick="Pick berries"),
            )
        )
        assert synthesize_tactical_queries(state) == [
            "Bush, Fence, Well",
            "Pick berries",
            "Mend the fence",
        ]

    def test_an_offer_beyond_the_nearest_things_is_not(self):
        far = thing("Well", 9, draw="Draw water")
        state = make_state(**seeing(*(thing(f"Rock {i}", i) for i in range(3)), far))
        assert "Draw water" not in synthesize_tactical_queries(state)

    def test_talk_and_offers_with_no_usable_text_are_skipped(self):
        tess = thing("Tess", 1, conversation="Talk with Tess", chat="Chat", hug="  ", wave=None)
        tess["interactions"]["nod"] = {}
        assert synthesize_tactical_queries(make_state(**seeing(tess))) == ["Tess"]

    def test_offers_outrank_the_old_situation_within_the_budget(self):
        state = make_state(
            goal={"active_goal": {"label": "Eat", "urgency": 0.8}},
            histories={"t": [said("dave", "Hello")]},
            situation="Lost",
            **seeing(thing("Hearth", 1, light="Light a fire", sweep="Sweep up")),
        )
        queries = synthesize_tactical_queries(state)
        assert queries == ["Eat", "Dave: Hello", "Hearth", "Light a fire", "Sweep up"]
        assert len(queries) == MAX_QUERIES

    def test_starting_or_finishing_something_does_not_hide_a_real_event(self):
        state = make_state(events=[error("Too far"), *BOOKKEEPING])
        assert synthesize_tactical_queries(state) == ["Error: Too far"]
        assert synthesize_tactical_queries(make_state(events=BOOKKEEPING)) == []


class TestSearchDepth:
    @pytest.mark.parametrize(
        ("deliberation", "expected"),
        [
            ("tactical", DEFAULT_TACTICAL_MEMORIES_PER_QUERY),
            ("deep", DEFAULT_MEMORIES_PER_QUERY),
        ],
    )
    async def test_only_a_tactical_turn_searches_deeper(self, deliberation, expected):
        state = make_state()
        state.deliberation = deliberation
        state.memory_queries = ["Lost"]
        store = AsyncMock()
        store.search.return_value = []
        await MemoryRetrievalNode(store).process(state)
        assert [call.args[0].top_k for call in store.search.await_args_list] == [expected]
