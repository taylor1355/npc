"""The mock-world gym: deterministic, wire-valid, and able to fail its own rubric."""

import asyncio
import copy
import json

import pytest
from langchain_core.messages import AIMessage

from tools.mock_world_gym import (
    ARCS,
    MULTI_DAY_ILLNESS_STEP,
    ScriptedModel,
    counting_repairs,
    load_run,
    run_arcs,
    score,
    summarise,
    tin_id,
)

VOLATILE = "seconds"


def play() -> tuple[list[dict], dict]:
    with counting_repairs() as repairs:
        records = asyncio.run(run_arcs(list(ARCS), 1, ScriptedModel()))
    for record in records:
        for run in record["runs"]:
            for step in run["steps"]:
                step.pop(VOLATILE)
                step[VOLATILE] = 0.0
    return records, dict(repairs)


@pytest.fixture(scope="module")
def played():
    return play()


def test_there_are_nine_arcs_of_10_to_25_turns():
    assert len({arc.id for arc in ARCS}) == 9
    assert all(10 <= arc.steps <= 25 for arc in ARCS)


def test_every_observation_is_accepted_and_every_turn_decided(played):
    """The server parses each observation with the wire models, so an error is a drift."""
    records, repairs = played
    summary = summarise(records)

    assert summary["cycles"] == sum(arc.steps * len(arc.cast) for arc in ARCS)
    assert summary["cycles_errored"] == 0
    assert summary["cycles_retried"] == 0
    assert not any(repairs.values())


def test_a_run_is_reproducible(played):
    again, _ = play()

    assert again == played[0]


def test_a_mind_that_only_waits_fails_every_arc_that_asks_for_action(played):
    failed = {record["arc"] for record in played[0] if not all(score(record).values())}

    assert failed == {arc.id for arc in ARCS}


def test_a_lost_decision_counts_as_retried(played):
    records = copy.deepcopy(played[0])
    records[0]["runs"][0]["steps"][0]["error"] = "Action validation failed"

    assert summarise(records)["cycles_retried"] == 1


RECALL_ARC = next(arc for arc in ARCS if arc.id == "multi_day_recall")
LESSON = "Edda told me only the tea in the green tin cures Pip's fever"


class Villager(ScriptedModel):
    """Brews the tin it was told about if that memory is in front of it, else the first tin.

    ``remembers`` is the only difference between the two minds the tests compare: whether
    what Edda said on day 1 is written down.
    """

    def __init__(self, remembers: bool):
        self.remembers = remembers

    async def ainvoke(self, messages, **kwargs) -> AIMessage:
        prompt = str(messages[0].content)
        if "chosen_action" not in prompt:
            reply = await super().ainvoke(messages, **kwargs)
            if '"insights"' not in prompt:
                reply = AIMessage(content=json.dumps({"queries": ["tea for Pip's fever"]}))
            return reply
        reply = json.loads((await super().ainvoke(messages, **kwargs)).content)
        if self.remembers and "brew him the tea in the green tin" in prompt:
            reply["new_memories"] = [{"content": LESSON, "importance": 8}]
        if tin_id("Red tin") in prompt:
            tin = "Green tin" if LESSON in prompt else "Red tin"
            reply["chosen_action"] = {
                "action": "interact_with",
                "parameters": {"entity_id": tin_id(tin), "interaction_name": "brew"},
            }
        return AIMessage(content=json.dumps(reply))


def play_recall_arc(remembers: bool) -> dict:
    return asyncio.run(run_arcs([RECALL_ARC], 1, Villager(remembers)))[0]


def test_the_recall_arc_turns_on_remembering_an_earlier_day():
    remembered, forgot = play_recall_arc(True), play_recall_arc(False)

    assert all(score(remembered).values()), score(remembered)
    assert not any(score(forgot).values()), score(forgot)
    assert load_run(remembered["runs"][0]).outcome == "cured"
    assert load_run(forgot["runs"][0]).outcome == "worsened"


def test_noticing_the_tin_on_the_day_is_not_recalling_it():
    record = play_recall_arc(True)
    check = "retrieves it on day 3 before choosing a tea"
    assert score(record)[check]

    # The same retrieval, had nothing about the tin been written on an earlier day.
    for step in record["runs"][0]["steps"][:MULTI_DAY_ILLNESS_STEP]:
        step["memories"] = []

    assert not score(record)[check]


def test_every_mind_crosses_both_nights_of_the_recall_arc(played):
    """Even one that never goes to bed, so day 3 always rests on consolidated memory."""
    record = next(r for r in played[0] if r["arc"] == RECALL_ARC.id)
    run = load_run(record["runs"][0])

    assert len(run.nights) == 2
    assert [step.day for step in run.steps] == [1] * 6 + [2] * 7 + [3] * 6


def test_the_world_never_repeats_the_answer_after_day_one():
    world = RECALL_ARC.build()
    talk = {"action": "continue", "parameters": {}}
    greet_pip = {
        "action": "interact_with",
        "parameters": {"entity_id": "pip_npc", "interaction_name": "conversation"},
    }
    said = []
    for index in range(RECALL_ARC.steps):
        RECALL_ARC.beats.get(index, lambda w: None)(world)
        observation, events = world.observe()
        said.append(json.dumps([observation, events]))
        if index == MULTI_DAY_ILLNESS_STEP:
            tins = [
                {
                    k: v
                    for k, v in entity.items()
                    if k not in ("entity_id", "display_name", "position")
                }
                for entity in observation["vision"]["visible_entities"]
                if entity["entity_id"].endswith("_tin_001")
            ]
        world.act(greet_pip if index == MULTI_DAY_ILLNESS_STEP else talk)

    assert "green tin" in said[0].lower()
    assert len(tins) == 4 and all(tin == tins[0] for tin in tins)
    for later in said[6:]:
        assert "Edda" not in later
        # The tin itself is on the shelf; nothing says what it is for.
        assert "the green" not in later.lower()
