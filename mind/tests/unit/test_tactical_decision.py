"""The one-call decision path, its query synthesis, and pre-warming (CE05, NPC-2616)."""

import json
import threading
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from mind.cognitive_architecture.nodes.memory_query.models import MAX_QUERIES
from mind.cognitive_architecture.nodes.reflection.node import TACTICAL_BREVITY_INSTRUCTION
from mind.cognitive_architecture.nodes.tactical_query import synthesize_tactical_queries
from mind.cognitive_architecture.nodes.tactical_query.node import MAX_QUERY_CHARS
from mind.cognitive_architecture.observations import (
    ConversationMessage,
    MindEvent,
    MindEventType,
    Observation,
)
from mind.cognitive_architecture.pipeline import CognitivePipeline
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import WorkingMemory
from mind.interfaces.mcp.server import MCPServer

QUERIES = json.dumps({"queries": ["asked by the model"]})
REFLECTION = json.dumps(
    {
        "updated_working_memory": {"situation_assessment": "calm", "emotional_state": "ok"},
        "new_memories": [],
        "chosen_action": {"action": "wait", "parameters": {}},
    }
)


def make_state(
    *, deliberation="tactical", events=(), histories=None, working_memory=None, **observation
) -> PipelineState:
    return PipelineState(
        observation=Observation.model_validate(
            {"entity_id": "wren", "current_simulation_time": 600, **observation}
        ),
        deliberation=deliberation,
        recent_events=list(events),
        conversation_histories=histories or {},
        working_memory=working_memory or WorkingMemory(),
    )


def entity(name, x) -> dict:
    return {"entity_id": f"id_{name}", "display_name": name, "position": [x, 0]}


def event(kind, **payload) -> MindEvent:
    return MindEvent(timestamp=600, event_type=kind, payload=payload)


def said(speaker, text, number, **fields) -> ConversationMessage:
    return ConversationMessage(
        speaker_id=speaker, speaker_name=speaker.title(), message=text, id=str(number), **fields
    )


STATUS = {"position": [0, 0], "current_zone_id": "zone_9f", "current_zone_name": "The Hearth"}


class TestQuerySynthesis:
    def test_goal_speech_event_entities_and_place_are_all_searched_for(self):
        state = make_state(
            status=STATUS,
            goal={"active_goal": {"label": "Find food", "urgency": 0.8}},
            vision={"visible_entities": [entity("Berry Bush", 2)]},
            events=[event(MindEventType.INTERACTION_CANCELED, interaction_name="harvest")],
            histories={"talk_1": [said("dave", "The bridge is out", 1)]},
        )
        assert synthesize_tactical_queries(state) == [
            "Find food",
            "Dave: The bridge is out",
            "Interaction canceled: harvest",
            "Berry Bush",
            "at The Hearth",
        ]

    def test_only_the_nearest_distinct_entities_are_named(self):
        names = [("Well", 9), ("Tess", 1), ("Bush", 2), ("Bush", 3), ("Oven", 4)]
        state = make_state(
            status={"position": [0, 0]}, vision={"visible_entities": [entity(*n) for n in names]}
        )
        assert synthesize_tactical_queries(state) == ["Tess, Bush, Oven"]

    @pytest.mark.parametrize(
        ("inputs", "expected"),
        [
            (
                {
                    "goal": {
                        "goals": [
                            {"label": "Rest", "urgency": 0.2},
                            {"label": "Eat", "urgency": 0.9},
                        ]
                    },
                },
                "Eat",
            ),
            ({"working_memory": WorkingMemory(active_goals=["Mend the fence"])}, "Mend the fence"),
            ({"needs": {"needs": {"energy": 80.0, "hunger": 12.0}}}, "satisfying hunger"),
        ],
        ids=["most urgent goal", "own goal", "lowest need"],
    )
    def test_without_an_active_goal_the_next_best_motive_is_used(self, inputs, expected):
        assert synthesize_tactical_queries(make_state(**inputs))[0] == expected

    def test_own_speech_and_system_lines_are_not_what_was_heard(self):
        state = make_state(
            histories={
                "talk_1": [
                    said("dave", "Any bread left?", 1),
                    said("wren", "None", 2),
                    said("system", "Dave waits", 3, is_system=True),
                ]
            }
        )
        assert synthesize_tactical_queries(state) == ["Dave: Any bread left?"]

    def test_bookkeeping_events_are_passed_over_for_the_last_real_one(self):
        state = make_state(
            events=[
                event(MindEventType.INTERACTION_CANCELED, interaction_name="cook"),
                event(MindEventType.ACTION_CHOSEN, action="wait"),
                event(MindEventType.INTERACTION_BID_PENDING, bid_id="bid_77"),
            ]
        )
        assert synthesize_tactical_queries(state) == ["Interaction canceled: cook"]

    def test_long_text_is_bounded(self):
        state = make_state(histories={"t": [said("dave", "word " * 500, 1)]})
        assert len(synthesize_tactical_queries(state)[0]) <= MAX_QUERY_CHARS

    def test_the_query_budget_matches_the_model_written_one(self):
        state = make_state(
            status=STATUS,
            goal={"active_goal": {"label": "Eat", "urgency": 0.8}},
            vision={"visible_entities": [entity("Bush", 2)]},
            events=[event(MindEventType.ERROR, message="Too far")],
            histories={"t": [said("dave", "Hello", 1)]},
            working_memory=WorkingMemory(situation_assessment="Lost"),
        )
        queries = synthesize_tactical_queries(state)
        assert len(queries) == MAX_QUERIES
        assert "Lost" not in queries

    def test_a_state_that_names_nothing_yields_no_queries(self):
        assert synthesize_tactical_queries(make_state()) == []


class ScriptedModel(BaseChatModel):
    """Answers each prompt by which node sent it, and records the prompts."""

    model_name: str = "claude-subscription/haiku"
    _prompts: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        content = messages[0].content
        text = content if isinstance(content, str) else "".join(b["text"] for b in content)
        self._prompts.append(text)
        reply = QUERIES if "Memory Query Generation Prompt" in text else REFLECTION
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class WarmableModel(ScriptedModel):
    failure: Exception | None = None
    _warmed: list[str] = PrivateAttr(default_factory=list)
    _called: threading.Event = PrivateAttr(default_factory=threading.Event)

    def prewarm(self, system_prompt: str) -> bool:
        self._warmed.append(system_prompt)
        self._called.set()
        if self.failure:
            raise self.failure
        return True


def make_pipeline(llm) -> CognitivePipeline:
    store = AsyncMock()
    store.search.return_value = []
    return CognitivePipeline(llm, store)


class TestPipelineRouting:
    async def test_a_tactical_turn_makes_one_call(self):
        llm = ScriptedModel()
        pipeline = make_pipeline(llm)
        state = make_state(goal={"active_goal": {"label": "Find food", "urgency": 0.8}})

        result = await pipeline.process(state)

        assert len(llm._prompts) == 1
        assert result.memory_queries == ["Find food"]
        assert pipeline.memory_store.search.await_args.args[0].query == "Find food"
        assert set(result.time_ms) == {"tactical_query", "memory_retrieval", "reflection"}
        assert result.chosen_action.action == "wait"

    async def test_a_deep_turn_lets_the_model_write_the_queries(self):
        llm = ScriptedModel()
        result = await make_pipeline(llm).process(make_state(deliberation="deep"))

        assert len(llm._prompts) == 2
        assert result.memory_queries == ["asked by the model"]

    async def test_only_a_tactical_turn_is_asked_to_be_brief(self):
        llm = ScriptedModel()
        pipeline = make_pipeline(llm)
        await pipeline.process(make_state())
        await pipeline.process(make_state(deliberation="deep"))

        tactical, _, deep = llm._prompts
        assert TACTICAL_BREVITY_INSTRUCTION in tactical
        assert TACTICAL_BREVITY_INSTRUCTION not in deep
        assert TACTICAL_BREVITY_INSTRUCTION not in pipeline.reflection_node.static_prefix


class TestPrewarm:
    def test_it_warms_with_exactly_the_prefix_the_call_will_send(self):
        llm = WarmableModel()
        pipeline = make_pipeline(llm)
        assert pipeline.prewarm() is True
        assert llm._warmed == [pipeline.reflection_node.static_prefix]
        assert llm._prompts == []

    def test_a_provider_with_nothing_to_warm_says_so(self):
        assert make_pipeline(ScriptedModel()).prewarm() is False

    async def test_a_decision_warms_for_itself(self):
        llm = WarmableModel()
        await make_pipeline(llm).process(make_state())
        assert llm._called.wait(5)

    async def test_a_failure_to_warm_never_costs_the_decision(self):
        llm = WarmableModel(failure=RuntimeError("no CLI"))
        pipeline = make_pipeline(llm)
        assert pipeline.prewarm() is False
        assert (await pipeline.process(make_state())).chosen_action is not None


class TestTools:
    @pytest.fixture
    async def server(self, monkeypatch, tmp_path):
        self.llm = WarmableModel()
        monkeypatch.setattr("mind.interfaces.mcp.mind.get_llm", lambda *a, **k: self.llm)
        server = MCPServer()
        config = {"traits": [], "memory_storage_path": str(tmp_path)}
        await self.call(server, "create_mind", mind_id="m", entity_id="wren", config=config)
        return server

    @staticmethod
    async def call(server, tool, **arguments) -> dict:
        return json.loads((await server.mcp.call_tool(tool, arguments))[0].text)

    async def test_decide_action_defaults_to_deep_and_accepts_tactical(self, server):
        observation = {"entity_id": "wren", "current_simulation_time": 600}

        response = await self.call(server, "decide_action", mind_id="m", observation=observation)
        assert response["status"] == "success"
        assert response["telemetry"]["model_calls"] == 2

        response = await self.call(
            server, "decide_action", mind_id="m", observation=observation, deliberation="tactical"
        )
        assert response["status"] == "success"
        assert response["telemetry"]["model_calls"] == 1

    async def test_prewarm_mind_reports_what_happened(self, server):
        response = await self.call(server, "prewarm_mind", mind_id="m")
        assert (response["status"], response["entity_id"]) == ("prewarmed", "wren")
        assert self.llm._prompts == [], "warming must not spend anything"

        self.llm.failure = RuntimeError("no CLI")
        assert (await self.call(server, "prewarm_mind", mind_id="m"))["status"] == "unsupported"
        assert (await self.call(server, "prewarm_mind", mind_id="x"))["status"] == "not_found"
