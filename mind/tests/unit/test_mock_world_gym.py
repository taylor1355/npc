"""The mock-world gym: deterministic, wire-valid, and able to fail its own rubric."""

import asyncio
import copy

import pytest

from tools.mock_world_gym import (
    ARCS,
    ScriptedModel,
    counting_repairs,
    render_comparison,
    run_arcs,
    score,
    summarise,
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


def test_there_are_eight_arcs_of_10_to_25_turns():
    assert len({arc.id for arc in ARCS}) == 8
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


def test_a_comparison_counts_invalid_replies_and_lost_decisions(played):
    records = copy.deepcopy(played[0])
    steps = records[0]["runs"][0]["steps"]
    steps[0]["error"] = "Action validation failed"
    steps[1]["failures"] = {"reflection": ["bad", "worse"]}
    # Give the run ten calls in all, two of them invalid.
    for record in records:
        for run in record["runs"]:
            for step in run["steps"]:
                step["calls"] = 0
    steps[2]["calls"] = 10

    table = render_comparison(
        [
            {"model": "good", "records": played[0]},
            {"model": "bad", "records": records},
            {"model": "partial", "records": records[1:]},
        ]
    )

    cycles = summarise(records)["cycles"]
    assert f"| good | {cycles} (0) |" in table
    assert f"| bad | {cycles} (1) | 80.0% |" in table
    first_arc = next(line for line in table.splitlines() if line.startswith(f"| {ARCS[0].title}"))
    assert first_arc.endswith("| not run |")
