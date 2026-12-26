"""Consolidation's sleep-time reflection: dedup, insights, budget and failure."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage

from mind.cognitive_architecture.nodes.memory_consolidation import MemoryConsolidationNode
from mind.cognitive_architecture.observations import Observation
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import FormedMemory, WorkingMemory
from mind.constants import CONSOLIDATION_TOKEN_CEILING_PER_DAY, GAME_MINUTES_PER_DAY
from mind.interfaces.mcp.mind import Mind


def memory(content, importance=5.0, cell=(1, 1), zone="zone_a") -> FormedMemory:
    return FormedMemory(
        content=content,
        importance=importance,
        formed_at_position=cell,
        formed_in_zone_id=zone,
    )


def day() -> list[FormedMemory]:
    return [
        memory("Tess turned away from me", 7.0, (1, 1)),
        memory("Tess would not talk to me", 6.0, (2, 2)),
        memory("I shouted at Tess yesterday", 8.0, (30, 30), "zone_b"),
    ]


def insight(content="Tess is cold because I shouted", evidence=(1, 3)) -> dict:
    return {"content": content, "importance": 7, "evidence": list(evidence)}


def model(reply=None, tokens=1200, **behaviour) -> AsyncMock:
    llm = AsyncMock()
    llm.ainvoke.return_value = AIMessage(
        content=json.dumps(reply or {"duplicates": [], "insights": []}),
        usage_metadata={"input_tokens": tokens - 200, "output_tokens": 200, "total_tokens": tokens},
    )
    for name, value in behaviour.items():
        setattr(llm.ainvoke, name, value)
    return llm


async def consolidate(memories, llm=None, **kwargs):
    """Rows written to the store, and the node."""
    store = MagicMock()
    node = MemoryConsolidationNode(store, write_timestamp=1500, llm=llm, **kwargs)
    await node.process(
        PipelineState(
            observation=Observation(entity_id="npc", current_simulation_time=1500),
            daily_memories=memories,
        )
    )
    return [call.kwargs for call in store.add_memory.call_args_list], node


def contents(rows) -> list[str]:
    return [row["content"] for row in rows]


@pytest.mark.asyncio
class TestDeduplication:
    async def test_verbatim_repeats_merge_without_a_model(self):
        rows, _ = await consolidate(
            [memory("Saw the kite.", 3.0, (1, 1)), memory("saw the kite", 6.0, (2, 2))]
        )

        assert contents(rows) == ["saw the kite"]
        assert (rows[0]["importance"], rows[0]["location"]) == (6.0, (2, 2))

    @pytest.mark.parametrize(
        "elsewhere", [{"zone": "zone_b"}, {"cell": (40, 1)}, {"cell": None}], ids=str
    )
    async def test_the_same_words_about_another_place_are_kept(self, elsewhere):
        rows, _ = await consolidate([memory("Rested"), memory("Rested", **elsewhere)])

        assert len(rows) == 2

    async def test_a_named_duplicate_keeps_the_survivors_words_and_stamp(self):
        rows, _ = await consolidate(day(), model({"duplicates": [[1, 2]], "insights": []}))

        assert contents(rows) == ["Tess turned away from me", "I shouted at Tess yesterday"]
        assert (rows[0]["location"], rows[0]["zone_id"]) == ((1, 1), "zone_a")
        assert rows[0]["timestamp"] == 1500

    async def test_a_model_cannot_merge_across_places_or_invent_numbers(self):
        rows, _ = await consolidate(day(), model({"duplicates": [[1, 3], [0, 9]], "insights": []}))

        assert len(rows) == 3


@pytest.mark.asyncio
class TestInsights:
    async def test_an_insight_is_added_with_no_place_of_its_own(self):
        rows, node = await consolidate(day(), model({"insights": [insight()]}))

        assert len(rows) == 4
        assert rows[-1]["tags"] == ["insight"]
        assert (rows[-1]["location"], rows[-1]["zone_id"]) == (None, None)
        assert node.report.insights == ["Tess is cold because I shouted"]

    @pytest.mark.parametrize("evidence", [(), (1,), (1, 1), (1, 9)])
    async def test_an_insight_needs_two_real_memories(self, evidence):
        rows, _ = await consolidate(day(), model({"insights": [insight(evidence=evidence)]}))

        assert len(rows) == 3

    async def test_at_most_three_are_kept(self):
        many = [insight(f"Lesson {n}") for n in range(5)]
        rows, _ = await consolidate(day(), model({"insights": many}))

        assert contents(rows)[3:] == ["Lesson 0", "Lesson 1", "Lesson 2"]


@pytest.mark.asyncio
class TestCostAndFailure:
    async def test_a_quiet_day_makes_no_call(self):
        llm = model()
        await consolidate(day()[:2], llm)

        llm.ainvoke.assert_not_called()

    async def test_an_exhausted_budget_makes_no_call_and_stores_everything(self):
        llm = model()
        rows, _ = await consolidate(day(), llm, token_budget=100)

        llm.ainvoke.assert_not_called()
        assert len(rows) == 3

    async def test_an_oversized_day_reflects_on_the_important_and_stores_all(self):
        llm = model()
        long_day = [memory(f"Event {n} " + "x" * 300, 1 + n / 10) for n in range(60)]
        rows, _ = await consolidate(long_day, llm)

        prompt = llm.ainvoke.call_args.args[0][0].content
        assert "Event 59 " in prompt and "Event 0 " not in prompt
        assert len(rows) == 60

    @pytest.mark.parametrize(
        "llm",
        [model(side_effect=RuntimeError("down")), model({"insights": "none"})],
        ids=["transport", "invalid"],
    )
    async def test_a_failed_call_is_not_repeated_and_loses_nothing(self, llm):
        rows, _ = await consolidate(day(), llm)

        assert llm.ainvoke.call_count == 1
        assert contents(rows) == [m.content for m in day()]


def mind_with(llm, store=None) -> Mind:
    """A mind with only what consolidation touches; no pipeline or vector store is built."""
    return Mind(
        mind_id="m",
        entity_id="npc",
        traits=[],
        pipeline=SimpleNamespace(llm=llm),
        memory_store=store or MagicMock(),
        working_memory=WorkingMemory(),
        llm_model="configured/model",
        daily_memories=day(),
        last_simulation_time=1500,
    )


@pytest.mark.asyncio
class TestMindConsolidate:
    async def test_two_naps_share_one_daily_ceiling(self):
        llm = model(tokens=CONSOLIDATION_TOKEN_CEILING_PER_DAY - 500)
        mind = mind_with(llm)

        assert await mind.consolidate() == 3
        mind.daily_memories = day()
        await mind.consolidate()
        assert llm.ainvoke.call_count == 1, "the second nap had no budget left"

        mind.daily_memories = day()
        mind.last_simulation_time += GAME_MINUTES_PER_DAY
        await mind.consolidate()
        assert llm.ainvoke.call_count == 2, "a new day has a new budget"

    async def test_a_memory_formed_meanwhile_waits_for_the_next_night(self):
        started, release = asyncio.Event(), asyncio.Event()
        reply = model().ainvoke.return_value

        async def slow(_messages):
            started.set()
            await release.wait()
            return reply

        llm = model(side_effect=slow)
        mind = mind_with(llm)
        night = asyncio.create_task(mind.consolidate())
        await started.wait()
        mind.daily_memories.append(memory("Heard a noise"))
        release.set()

        assert await night == 3
        assert [m.content for m in mind.daily_memories] == ["Heard a noise"]

    async def test_a_store_failure_keeps_the_day(self):
        store = MagicMock()
        store.add_memory.side_effect = OSError("disk")
        mind = mind_with(model(), store)

        with pytest.raises(OSError):
            await mind.consolidate()
        assert [m.content for m in mind.daily_memories] == [m.content for m in day()]

    async def test_spend_is_billed_to_the_model_that_served_it(self):
        assert mind_with(SimpleNamespace()).billed_model == "configured/model"
        assert mind_with(SimpleNamespace(billed_model="sub/x")).billed_model == "sub/x"
