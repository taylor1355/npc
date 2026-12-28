"""The retrieval benchmark: well-labelled, repeatable, and able to tell good queries from bad."""

import asyncio

import pytest

from mind.cognitive_architecture.nodes.tactical_query import TacticalQueryNode
from tools.retrieval_benchmark import (
    DEEP,
    TACTICAL,
    Row,
    pipeline_state,
    render,
    run_benchmark,
    summarise,
    verdict,
)
from tools.retrieval_situations import (
    DISTRACTORS,
    Situation,
    build_situations,
    memory_store_contents,
)

SITUATIONS = build_situations()


def run(**arms):
    return asyncio.run(run_benchmark(SITUATIONS, arms))


@pytest.fixture(scope="module")
def tactical_rows():
    return run(tactical=TacticalQueryNode().process)


def row(arm: str, recalled: int, of: int = 20, **fields) -> Row:
    gold = [f"memory {n}" for n in range(of)]
    return Row("somewhere", arm, 0, gold, retrieved=gold[:recalled], **fields)


def test_there_are_thirty_distinct_labelled_situations():
    assert len({situation.id for situation in SITUATIONS}) == len(SITUATIONS) == 30
    assert all(2 <= len(situation.gold) <= 3 for situation in SITUATIONS)


def test_a_situation_without_labels_is_refused():
    with pytest.raises(ValueError, match="no labels"):
        Situation(SITUATIONS[0].scenario, ())


def test_no_memory_is_stored_twice():
    """A repeat would be gold for one situation and a distractor in its own search."""
    contents = memory_store_contents(SITUATIONS)

    assert len(set(contents)) == len(contents)
    assert len(contents) == sum(len(s.gold) for s in SITUATIONS) + len(DISTRACTORS)


def test_no_situation_quotes_its_own_gold():
    for situation in SITUATIONS:
        scenario = situation.scenario
        shown = scenario.observation.model_dump_json() + str(scenario.events)
        assert not [memory for memory in situation.gold if memory in shown], situation.id


def test_a_situation_where_someone_speaks_delivers_their_words():
    spoken = {
        situation.id: pipeline_state(situation, TACTICAL).conversation_histories
        for situation in SITUATIONS
    }

    assert spoken["blacksmith_conversation"]
    assert "twelve coins" in str(spoken["debt_due"])


def test_tactical_runs_are_repeatable_and_complete(tactical_rows):
    assert run(tactical=TacticalQueryNode().process) == tactical_rows
    assert len(tactical_rows) == 30
    assert all(r.queries and r.retrieved and not r.error for r in tactical_rows)


def test_the_score_separates_perfect_queries_from_useless_ones(tactical_rows):
    # The state holds the situation's own observation object, which identifies it.
    wanted = {id(s.scenario.observation): list(s.gold) for s in SITUATIONS}

    async def oracle(state):
        state.memory_queries = wanted[id(state.observation)]
        return state

    async def blind(state):
        state.memory_queries = ["two geese and a postman"]
        return state

    extremes = summarise(run(tactical=blind, deep=oracle))
    measured = summarise(tactical_rows)[TACTICAL]["recall"]

    assert extremes[DEEP]["recall"] == 1.0
    assert extremes[TACTICAL]["recall"] < 0.1
    assert extremes[TACTICAL]["recall"] < measured < 1.0


def test_a_failed_query_step_is_reported_and_blocks_the_verdict(tactical_rows):
    async def failing(state):
        raise RuntimeError("provider down")

    summary = summarise(tactical_rows + run(deep=failing))

    assert summary[DEEP]["errors"] == 30
    assert "not evaluated" in verdict(summary)
    assert "30 errors" in render(summary)


@pytest.mark.parametrize(
    ("tactical", "expected"), [(20, "bar: MET"), (19, "bar: MET"), (18, "NOT MET")]
)
def test_the_bar_is_five_points_of_recall(tactical, expected):
    assert expected in verdict(summarise([row(TACTICAL, tactical), row(DEEP, 20)]))


def test_one_arm_alone_gets_no_verdict():
    assert "needs both arms" in verdict(summarise([row(TACTICAL, 20)]))
