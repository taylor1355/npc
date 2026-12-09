"""Remembered container contents and ``INTERACT_WITH.request_type`` (NPC-2419).

Wire shapes follow the simulation's ``ContentsView``. A ``contents`` object is the NPC's BELIEF: absent means
never reached into, present-with-empty-kinds means believed empty.
"""

import logging
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mind.cognitive_architecture.actions import Action
from mind.cognitive_architecture.observations import (
    EntityData,
    Observation,
    VisionObservation,
)
from tests.fixtures.observations import (
    wire_contents,
    wire_entity_memory_block,
    wire_remembered_entity,
)
from tests.unit.actions.test_action_models import _with_rest_goal_option

CRATE = "crate_1"


def _observation(contents: dict | None, *, remembered: bool = True) -> Observation:
    rows = (
        [wire_remembered_entity(CRATE, "a crate", (3, 4), contents=contents)] if remembered else []
    )
    obs = Observation.model_validate(
        {
            "entity_id": "npc_001",
            "current_simulation_time": 100,
            "entity_memory": wire_entity_memory_block(rows),
        }
    )
    obs.vision = VisionObservation(
        visible_entities=[
            EntityData(
                entity_id=CRATE,
                display_name="Crate",
                position=(3, 4),
                interactions={"take_from": {"description": "Take something out"}},
            )
        ]
    )
    return obs


def _interact(observation: Observation, **extra) -> Action:
    state = Mock()
    state.observation = observation
    return Action.model_validate(
        {
            "action": "interact_with",
            "parameters": {"entity_id": CRATE, "interaction_name": "take_from", **extra},
        },
        context={"state": state},
    )


class TestContentsOnTheWire:
    def test_contents_parse_without_being_shed(self, caplog):
        contents = wire_contents([("apple", 2), ("bread", 1)], looked=12)
        with caplog.at_level(logging.WARNING):
            obs = _observation(contents)

        row = obs.entity_memory.remembered[0]
        assert [(k.type_id, k.count) for k in row.contents.kinds] == [("apple", 2), ("bread", 1)]
        assert row.contents.looked_minutes_ago == 12
        assert row.contents.firsthand is True
        assert row.contents.kinds[0].shelf_minutes_left is None
        assert "undeclared" not in caplog.text

    def test_shelf_minutes_and_named_units_survive(self):
        contents = wire_contents([("apple", 1)], named=[("book_9", "book", "Tales")])
        contents["kinds"][0]["shelf_minutes_left"] = 340.0
        row = _observation(contents).entity_memory.remembered[0]

        assert row.contents.kinds[0].shelf_minutes_left == 340.0
        assert row.contents.named[0].title == "Tales"

    def test_absent_contents_is_none_not_empty(self):
        row = _observation(None).entity_memory.remembered[0]
        assert row.contents is None

    def test_empty_kinds_is_a_belief_of_empty_not_absence(self):
        row = _observation(wire_contents([])).entity_memory.remembered[0]
        assert row.contents is not None
        assert row.contents.kinds == []

    def test_additive_key_inside_contents_degrades_with_a_warning(self, caplog):
        contents = wire_contents([("apple", 1)])
        contents["freshness"] = 0.5
        with caplog.at_level(logging.WARNING):
            row = _observation(contents).entity_memory.remembered[0]

        assert row.contents.kinds[0].count == 1
        assert "freshness" in caplog.text


class TestContentsRendering:
    def test_renders_kinds_age_and_firsthand(self):
        text = str(_observation(wire_contents([("apple", 2), ("bread", 1)], looked=12)))
        assert "Containers you remember" in text
        assert "believed to hold 2 apple, 1 bread; you looked 12m ago" in text
        assert CRATE in text

    def test_kinds_and_named_units_render_together(self):
        contents = wire_contents([("apple", 2)], named=[("book_9", "book", "Tales")])
        assert "believed to hold 2 apple, titled 'Tales'; you looked" in str(_observation(contents))

    def test_hearsay_is_marked(self):
        text = str(_observation(wire_contents([("apple", 1)], looked=30, firsthand=False)))
        assert "told to you; last seen 30m ago" in text

    def test_believed_empty_renders_nothing_held(self):
        text = str(_observation(wire_contents([], looked=5)))
        assert "believed to hold nothing; you looked 5m ago" in text

    def test_truncated_belief_says_and_more(self):
        text = str(_observation(wire_contents([("apple", 1)], more=True)))
        assert "believed to hold 1 apple and more" in text

    def test_never_reached_into_container_renders_no_line(self):
        text = str(_observation(None))
        assert "Containers you remember" not in text
        assert "believed to hold" not in text

    def test_disproved_container_is_not_rendered(self):
        row = wire_remembered_entity(
            CRATE, "a crate", (3, 4), present=False, contents=wire_contents([("apple", 1)])
        )
        obs = Observation.model_validate(
            {
                "entity_id": "npc_001",
                "current_simulation_time": 1,
                "entity_memory": wire_entity_memory_block([row]),
            }
        )
        assert "believed to hold" not in str(obs)


class TestRequestTypeAdvertised:
    def _params(self, obs):
        actions = obs.get_available_actions()
        return next(a for a in actions if a.name == "interact_with").parameters

    def test_offered_where_a_contents_belief_exists(self):
        assert "request_type" in self._params(_observation(wire_contents([("apple", 1)])))

    def test_offered_for_a_believed_empty_container_too(self):
        assert "request_type" in self._params(_observation(wire_contents([])))

    def test_not_offered_without_a_belief(self):
        assert "request_type" not in self._params(_observation(None))


class TestRequestTypeValidation:
    def test_absent_request_type_is_valid(self):
        assert (
            _interact(_observation(wire_contents([("apple", 1)]))).parameters.get("request_type")
            is None
        )

    def test_null_request_type_is_valid(self):
        _interact(_observation(wire_contents([("apple", 1)])), request_type=None)

    def test_believed_kind_is_valid(self):
        _interact(_observation(wire_contents([("apple", 1)])), request_type="apple")

    def test_named_unit_kind_counts_as_believed(self):
        contents = wire_contents([], named=[("book_9", "book", "Tales")])
        _interact(_observation(contents), request_type="book")

    def test_unlisted_kind_is_refused_naming_the_belief(self):
        obs = _observation(wire_contents([("apple", 1), ("bread", 2)]))
        with pytest.raises(ValidationError, match=r"not among what you believe.*apple, bread"):
            _interact(obs, request_type="candle")

    def test_refusal_offers_the_way_out(self):
        with pytest.raises(ValidationError, match="omit request_type"):
            _interact(_observation(wire_contents([("apple", 1)])), request_type="candle")

    def test_never_reached_into_container_allows_any_kind(self):
        _interact(_observation(None), request_type="candle")

    def test_believed_empty_container_allows_any_kind(self):
        # A past look says nothing about now; asking is how the NPC finds out.
        _interact(_observation(wire_contents([])), request_type="candle")

    def test_truncated_belief_allows_any_kind(self):
        _interact(_observation(wire_contents([("apple", 1)], more=True)), request_type="candle")

    def test_unremembered_target_allows_any_kind(self):
        _interact(_observation(None, remembered=False), request_type="candle")

    def test_non_string_request_type_is_refused(self):
        with pytest.raises(ValidationError, match="request_type must be"):
            _interact(_observation(None), request_type=3)


class TestOptionEchoMatchesRequestType:
    """``_parameters_match``: a kind on one side only agrees; two kinds must be equal."""

    match = staticmethod(Action._parameters_match)
    base = {"entity_id": "chair_uuid_123", "interaction_name": "sit"}

    def test_echo_adding_a_kind_matches_a_step_naming_none(self):
        assert self.match({**self.base, "request_type": "apple"}, self.base)

    def test_echo_omitting_the_kind_matches_a_step_naming_one(self):
        assert self.match(self.base, {**self.base, "request_type": "apple"})

    def test_null_and_empty_kinds_are_no_kind(self):
        assert self.match({**self.base, "request_type": None}, self.base)
        assert self.match({**self.base, "request_type": ""}, {**self.base, "request_type": "x"})

    def test_same_kind_matches(self):
        both = {**self.base, "request_type": "apple"}
        assert self.match(both, dict(both))

    def test_different_kinds_disagree(self):
        assert not self.match(
            {**self.base, "request_type": "apple"}, {**self.base, "request_type": "bread"}
        )

    def test_other_parameter_differences_still_disagree(self):
        assert not self.match(
            {**self.base, "request_type": "apple"},
            {"entity_id": "other", "interaction_name": "sit"},
        )

    def test_tuples_and_lists_still_alike(self):
        assert self.match({"destination": (1, 2)}, {"destination": [1, 2]})

    def test_inputs_are_not_mutated(self):
        actual = {**self.base, "request_type": "apple"}
        self.match(actual, self.base)
        assert actual["request_type"] == "apple"

    def test_end_to_end_echo_with_kind_validates_against_kindless_option(self):
        obs = _with_rest_goal_option(
            Observation(
                entity_id="npc_001",
                current_simulation_time=100,
                vision=VisionObservation(
                    visible_entities=[
                        EntityData(
                            entity_id="chair_uuid_123",
                            display_name="Chair",
                            position=(5, 5),
                            interactions={"sit": {"description": "Sit"}},
                        )
                    ]
                ),
            )
        )
        state = Mock()
        state.observation = obs
        action = Action.model_validate(
            {
                "action": "interact_with",
                "parameters": {**self.base, "request_type": "apple"},
                "selected_option_id": "rest:0",
            },
            context={"state": state},
        )
        assert action.selected_option_id == "rest:0"


class TestRequestTypeNormalization:
    def test_padded_kind_is_stripped_and_written_back(self):
        action = _interact(_observation(wire_contents([("apple", 1)])), request_type=" apple ")
        assert action.parameters["request_type"] == "apple"

    def test_padded_unlisted_kind_is_still_refused(self):
        with pytest.raises(ValidationError, match="not among what you believe"):
            _interact(_observation(wire_contents([("apple", 1)])), request_type=" candle ")

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_kind_means_no_kind_and_is_dropped(self, blank):
        action = _interact(_observation(wire_contents([("apple", 1)])), request_type=blank)
        assert "request_type" not in action.parameters

    def test_match_ignores_surrounding_whitespace(self):
        match = Action._parameters_match
        assert match({"request_type": " apple "}, {"request_type": "apple"})
        assert match({"request_type": "  "}, {"request_type": "apple"})
        assert not match({"request_type": " apple "}, {"request_type": "bread"})


class TestDisprovedContainer:
    def _obs(self):
        row = wire_remembered_entity(
            CRATE, "a crate", (3, 4), present=False, contents=wire_contents([("apple", 1)])
        )
        obs = _observation(None, remembered=False)
        obs.entity_memory = Observation.model_validate(
            {
                "entity_id": "n",
                "current_simulation_time": 1,
                "entity_memory": wire_entity_memory_block([row]),
            }
        ).entity_memory
        return obs

    def test_no_contents_belief_is_offered_for_a_gone_container(self):
        assert self._obs().entity_memory.contents_for(CRATE) is None

    def test_request_type_is_not_advertised(self):
        actions = self._obs().get_available_actions()
        assert (
            "request_type" not in next(a for a in actions if a.name == "interact_with").parameters
        )

    def test_any_kind_is_allowed_since_nothing_was_shown(self):
        _interact(self._obs(), request_type="candle")
