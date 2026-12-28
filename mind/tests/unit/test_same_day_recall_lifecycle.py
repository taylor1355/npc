"""Same-day recall through the real MCP tools, from formation to after consolidation.

The 2026-12-26 expedition recalled nothing in 47 decisions: Frank stored a memory at two
wake-ups in one morning and could recall neither, because recall searched only what sleep
had already consolidated. These tests play that morning through production code with only
the LLM faked, then cover the consolidation call itself: the simulation makes it on wake,
so a decision can overlap it.
"""

import asyncio
import json
from unittest.mock import patch

import pytest
from chromadb.api.client import SharedSystemClient
from langchain_core.messages import AIMessage

from mind.cognitive_architecture.nodes.memory_retrieval.node import MemoryRetrievalNode
from mind.cognitive_architecture.observations import Observation
from mind.interfaces.mcp.server import MCPServer

MIND_ID = "mind_frank"
ENTITY_ID = "npc_frank"

FIRST_WAKE = 1_800  # day 1, 06:00
SECOND_WAKE = 1_920  # 08:00
LATER_THAT_MORNING = 2_040  # 10:00

WELL = "The well by the mill has gone dry"
GRACE = "Grace promised to lend me her axe at noon"
GRACE_REWORDED = "Grace said I can borrow her axe at midday"
MARKET = "The market stalls open late today"


class ScriptedLLM:
    """Answers each prompt by its output schema; each step can be held open."""

    def __init__(self):
        self.formed: dict[int, tuple[str, float]] = {}
        self.now = 0
        self.duplicates: list[list[int]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.started: dict[str, asyncio.Event] = {
            step: asyncio.Event() for step in ("query", "reflection", "consolidation")
        }

    async def ainvoke(self, messages, **_kwargs):
        prompt = "\n".join(str(message.content) for message in messages)
        if "chosen_action" in prompt:
            step = "reflection"
            formed = self.formed.get(self.now)
            payload = {
                "updated_working_memory": {"situation_assessment": "Awake"},
                "new_memories": (
                    [{"content": formed[0], "importance": formed[1]}] if formed else []
                ),
                "chosen_action": {"action": "wander", "parameters": {}},
            }
        elif "duplicates" in prompt:
            step = "consolidation"
            payload = {"duplicates": self.duplicates, "insights": []}
        else:
            step = "query"
            payload = {"queries": ["the well by the mill", "borrowing an axe from Grace"]}

        self.started[step].set()
        if step in self.gates:
            await self.gates[step].wait()
        return AIMessage(content=json.dumps(payload))


@pytest.fixture
def recalled(monkeypatch):
    """The contents each decision's retrieval returned, in decision order."""
    captured: list[list[str]] = []
    original = MemoryRetrievalNode.process

    async def spy(self, state):
        # Room for the whole day per query: these tests are about which memories recall can
        # reach, and the default cut-off of two would hide a missing or repeated one.
        self.memories_per_query = 10
        result = await original(self, state)
        captured.append([memory.content for memory in result.retrieved_memories])
        return result

    # Patched on the class, and requested before `frank`: the graph binds the method when
    # the pipeline is built.
    monkeypatch.setattr(MemoryRetrievalNode, "process", spy)
    return captured


@pytest.fixture
async def frank(monkeypatch, tmp_path):
    """A server driving Frank, with his scripted LLM."""
    SharedSystemClient.clear_system_cache()
    monkeypatch.chdir(tmp_path)
    llm = ScriptedLLM()
    with patch("mind.interfaces.mcp.mind.get_llm", return_value=llm):
        server = MCPServer()
        await server.mcp.call_tool(
            "create_mind",
            {
                "mind_id": MIND_ID,
                "entity_id": ENTITY_ID,
                "config": {"traits": ["practical"], "initial_long_term_memories": []},
            },
        )
        yield server, llm
    SharedSystemClient.clear_system_cache()


async def decide(server, llm, minute):
    llm.now = minute
    await server.mcp.call_tool(
        "decide_action",
        {
            "mind_id": MIND_ID,
            "observation": {"entity_id": ENTITY_ID, "current_simulation_time": minute},
        },
    )


async def consolidate(server):
    await server.mcp.call_tool("consolidate_memories", {"mind_id": MIND_ID})


async def live_the_morning(server, llm):
    llm.formed = {FIRST_WAKE: (WELL, 5.0), SECOND_WAKE: (GRACE, 6.0)}
    await decide(server, llm, FIRST_WAKE)
    await decide(server, llm, SECOND_WAKE)


def stored(server):
    return sorted(server.minds[MIND_ID].memory_store.collection.get()["documents"])


async def test_two_morning_memories_are_recalled_before_sleep_and_once_after(recalled, frank):
    server, llm = frank
    await live_the_morning(server, llm)
    assert stored(server) == [], "nothing has been consolidated yet"

    await decide(server, llm, LATER_THAT_MORNING)

    assert recalled[0] == []
    assert recalled[1] == [WELL], "the first wake-up's memory is there at the second"
    assert sorted(recalled[2]) == sorted([WELL, GRACE])

    await consolidate(server)
    assert stored(server) == sorted([WELL, GRACE])

    await decide(server, llm, LATER_THAT_MORNING + 60)
    assert sorted(recalled[3]) == sorted([WELL, GRACE]), "each memory comes back exactly once"


async def test_the_day_stays_recallable_while_consolidation_is_thinking(recalled, frank):
    server, llm = frank
    await live_the_morning(server, llm)
    # Consolidation only consults the LLM about three memories or more.
    llm.formed[LATER_THAT_MORNING] = (MARKET, 5.0)
    await decide(server, llm, LATER_THAT_MORNING)

    llm.gates["consolidation"] = asyncio.Event()
    night = asyncio.create_task(consolidate(server))
    await asyncio.wait_for(llm.started["consolidation"].wait(), timeout=10)
    await decide(server, llm, LATER_THAT_MORNING + 60)
    during = recalled[-1]

    llm.gates["consolidation"].set()
    await night
    await decide(server, llm, LATER_THAT_MORNING + 120)

    assert sorted(during) == sorted([WELL, GRACE, MARKET])
    assert sorted(recalled[-1]) == sorted([WELL, GRACE, MARKET])


async def test_a_memory_merged_mid_decision_is_not_recalled_beside_its_survivor(recalled, frank):
    """The decision copied the day buffer before consolidation merged two of its entries."""
    server, llm = frank
    await live_the_morning(server, llm)
    llm.formed[LATER_THAT_MORNING] = (GRACE_REWORDED, 6.0)
    await decide(server, llm, LATER_THAT_MORNING)

    llm.started["query"].clear()
    llm.gates["query"] = asyncio.Event()
    decision = asyncio.create_task(decide(server, llm, LATER_THAT_MORNING + 60))
    await asyncio.wait_for(llm.started["query"].wait(), timeout=10)

    llm.duplicates = [[2, 3]]
    await consolidate(server)
    assert stored(server) == sorted([WELL, GRACE])

    llm.gates["query"].set()
    await decision
    assert sorted(recalled[-1]) == sorted([WELL, GRACE])


async def test_a_failed_consolidation_leaves_each_memory_recallable_once(frank):
    server, llm = frank
    await live_the_morning(server, llm)
    mind = server.minds[MIND_ID]

    with patch.object(mind.memory_store, "add_memory", side_effect=OSError("disk")):
        with pytest.raises(OSError):
            await mind.consolidate()

    state = mind.build_pipeline_state(
        Observation(entity_id=ENTITY_ID, current_simulation_time=LATER_THAT_MORNING)
    )
    assert [memory.content for memory in state.same_day_memories] == [WELL, GRACE]
