"""Commitment keys on the goal wire, as the simulation emits them, and their prompt rendering."""

import pytest
from pydantic import ValidationError

from mind.cognitive_architecture.nodes.formatting import format_goal_options
from mind.cognitive_architecture.observations import GoalObservation

FULL_COMMITMENT = {
    "interaction_name": "cook",
    "entity_id": "stove_1",
    "goal_template_id": "satisfy_hunger",
    "state": "live",
    "due_in_minutes": 12.5,
    "spoils_in_minutes": 30.0,
    "lost_in_minutes": 60.0,
    "last_seen_cell": [4, 7],
}

MINIMAL_COMMITMENT = {
    "interaction_name": "cook",
    "entity_id": "stove_1",
    "goal_template_id": "satisfy_hunger",
    "state": "parked",
    "due_in_minutes": 0.0,
}

STEP = {
    "action": {
        "name": "INTERACT_WITH",
        "parameters": {"entity_id": "bench_1", "interaction_name": "sit"},
    },
    "target": {"interaction_name": "sit", "entity_id": "bench_1"},
    "step_score": 0.2,
    "factors": {
        "hope": 1.0,
        "policy_modifier": 1.0,
        "time_discount": 1.0,
        "urgency": 1.0,
        "utility": 0.5,
        "responsiveness": 0.8,
        "commitment": 0.5,
    },
    "commitment_terms": [
        {"entity_id": "stove_1", "interaction_name": "cook", "factor": 0.5, "loss_share": 0.5}
    ],
    "away_minutes": 15.0,
}


def _goal(step=STEP, **extra) -> dict:
    return {
        "contract_version": 1,
        "option_total": 1,
        "options": [
            {
                "option_id": "o:0",
                "description": "Sit",
                "score": 0.2,
                "segments": [{"goal_template_id": "rest", "goal_label": "Rest", "steps": [step]}],
            }
        ],
        **extra,
    }


def test_payload_with_commitment_keys_validates():
    goal = GoalObservation.model_validate(_goal(commitments=[FULL_COMMITMENT, MINIMAL_COMMITMENT]))
    step = goal.options[0].segments[0].steps[0]
    assert step.factors.commitment == 0.5
    assert step.commitment_terms[0].loss_share == 0.5
    assert step.away_minutes == 15.0
    live, parked = goal.commitments
    assert live.state == "live" and live.last_seen_cell == (4, 7)
    assert parked.spoils_in_minutes is None
    assert parked.lost_in_minutes is None
    assert parked.last_seen_cell is None


def test_old_payload_without_commitment_keys_validates():
    step = {k: v for k, v in STEP.items() if k not in ("commitment_terms", "away_minutes")}
    step["factors"] = {k: v for k, v in STEP["factors"].items() if k != "commitment"}
    goal = GoalObservation.model_validate(_goal(step))
    parsed = goal.options[0].segments[0].steps[0]
    assert parsed.factors.commitment == 1.0
    assert parsed.commitment_terms is None
    assert parsed.away_minutes is None
    assert goal.commitments == []


def test_unknown_key_in_commitment_is_rejected():
    with pytest.raises(ValidationError):
        GoalObservation.model_validate(_goal(commitments=[{**FULL_COMMITMENT, "surprise": 1}]))


def test_unknown_key_in_commitment_term_is_rejected():
    term = {**STEP["commitment_terms"][0], "surprise": 1}
    with pytest.raises(ValidationError):
        GoalObservation.model_validate(_goal({**STEP, "commitment_terms": [term]}))


@pytest.mark.parametrize(
    "bad",
    [{"state": "lost"}, {"due_in_minutes": -1.0}, {"last_seen_cell": [1, 2, 3]}],
)
def test_commitment_rejects_out_of_domain_values(bad):
    with pytest.raises(ValidationError):
        GoalObservation.model_validate(_goal(commitments=[{**FULL_COMMITMENT, **bad}]))


def _step_with(**changes):
    return {**STEP, **changes}


def _factors_with(**changes):
    return {**STEP["factors"], **changes}


def _term_with(**changes):
    return {**STEP["commitment_terms"][0], **changes}


@pytest.mark.parametrize(
    "step",
    [
        _step_with(factors=_factors_with(commitment=0.0)),
        _step_with(factors=_factors_with(commitment=1.01)),
        _step_with(commitment_terms=[_term_with(factor=0.0)]),
        _step_with(commitment_terms=[_term_with(factor=1.5)]),
        _step_with(commitment_terms=[_term_with(loss_share=-0.1)]),
        _step_with(commitment_terms=[_term_with(loss_share=1.1)]),
        _step_with(away_minutes=-1.0),
    ],
    ids=[
        "commitment_zero",
        "commitment_over_one",
        "term_factor_zero",
        "term_factor_over_one",
        "loss_share_negative",
        "loss_share_over_one",
        "away_negative",
    ],
)
def test_step_rejects_out_of_domain_commitment_values(step):
    with pytest.raises(ValidationError):
        GoalObservation.model_validate(_goal(step))


@pytest.mark.parametrize("key", ["spoils_in_minutes", "lost_in_minutes"])
def test_commitment_rejects_negative_keep_minutes(key):
    with pytest.raises(ValidationError):
        GoalObservation.model_validate(_goal(commitments=[{**FULL_COMMITMENT, key: -1.0}]))


def test_prompt_renders_commitment_factor_terms_away_and_block():
    text = format_goal_options(
        GoalObservation.model_validate(_goal(commitments=[FULL_COMMITMENT, MINIMAL_COMMITMENT]))
    )
    assert "commitment 0.50" in text
    assert "leaving cook at stove_1 (factor 0.50, loses 50% of its stake)" in text
    assert "takes you away for 15 min" in text
    assert "Commitments:" in text
    assert "- cook at stove_1 (live): due in 12.5 min, spoils in 30 min, lost in 60 min" in text
    assert text.endswith("- cook at stove_1 (parked): due in 0 min")


def test_prompt_without_commitments_is_unchanged():
    step = {k: v for k, v in STEP.items() if k not in ("commitment_terms", "away_minutes")}
    step["factors"] = {k: v for k, v in STEP["factors"].items() if k != "commitment"}
    text = format_goal_options(GoalObservation.model_validate(_goal(step)))
    assert "commitment" not in text.lower()
    assert "away" not in text


def test_prompt_renders_commitments_block_after_the_no_options_sentinel():
    goal = GoalObservation.model_validate({"contract_version": 1, "commitments": [FULL_COMMITMENT]})
    assert format_goal_options(goal).splitlines() == [
        "No evaluated options this cycle.",
        "Commitments:",
        "  - cook at stove_1 (live): due in 12.5 min, spoils in 30 min, lost in 60 min",
    ]
