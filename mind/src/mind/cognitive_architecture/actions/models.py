"""Action models for the cognitive architecture"""

from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from mind.cognitive_architecture.actions.exceptions import (
    ActionValidationError,
    ActivityLockedError,
    InvalidEntityError,
    InvalidInteractionError,
    InvalidSelectedOptionError,
    MissingRequiredParameterError,
    MovementLockedError,
    MutuallyExclusiveParametersError,
    NoAdvertisedParameterError,
    RemarkElementError,
    RequestTypeNotBelievedError,
    UnexpectedActionParameterError,
    UnknownPlaceHandleError,
    UnknownReferenceHandleError,
)
from mind.cognitive_architecture.references import (
    DOMAIN_MESSAGE,
    HandleTable,
    is_parameter_set,
)

if TYPE_CHECKING:
    # state.py imports the remark catalogue, which imports this package: runtime cycle.
    from mind.cognitive_architecture.state import PipelineState


def _wire_keys() -> tuple[str, str]:
    """(addressee key, utterance-element key) from the catalogue module.

    Imported here, not at module top: remark_catalogue imports ``actions.exceptions``,
    which loads this package, so a top-level import is circular.
    """
    from mind.cognitive_architecture.remark_catalogue import (
        WIRE_KEY_ADDRESSEE_IDS,
        WIRE_KEY_UTTERANCE_ELEMENT,
    )

    return WIRE_KEY_ADDRESSEE_IDS, WIRE_KEY_UTTERANCE_ELEMENT


def _reply_speaker(state: "PipelineState", catalogue, parameters: dict) -> str | None:
    """Who wrote the message a fixed-field reply remark replies to, or None.

    None when the turn is not such a reply (no catalogue, not a remark turn, a
    remark that fixes no field). Raises ``RemarkElementError`` when it is one but
    names a message the conversation does not hold.
    """
    addressee_key, element_key = _wire_keys()
    if catalogue is None or state.observation is None or state.observation.status is None:
        return None
    if not catalogue.applies_to(state.observation.status.act_parameter_hints()):
        return None
    remark = catalogue.get(str(parameters.get(element_key, "")).strip())
    reply_parameter = catalogue.reply_parameter(remark) if remark is not None else None
    if reply_parameter is None:
        return None
    table = _handle_table(state)
    message_id = table.resolve(DOMAIN_MESSAGE, str(parameters.get(reply_parameter, "")))
    speaker = None
    if message_id is not None:
        # An unresolved handle skips the lookup and goes straight to the error below.
        speaker = next(
            (
                m.speaker_id
                for history in (state.conversation_histories or {}).values()
                for m in history
                if m.id == message_id
            ),
            None,
        )
    if speaker is None:
        raise RemarkElementError(
            f"'{reply_parameter}' names '{parameters.get(reply_parameter)}', which is not a "
            "message in this conversation",
            f"Valid handles: {', '.join(table.handles(DOMAIN_MESSAGE)) or 'none'}",
        )
    return speaker


def _omitted_fixed_fields(state: "PipelineState", parameters: dict) -> dict:
    """The named remark's fixed ``fields`` that the turn left unset."""
    catalogue = getattr(state, "remark_catalogue", None)
    observation = state.observation
    if catalogue is None or observation is None or observation.status is None:
        return {}
    if not catalogue.applies_to(observation.status.act_parameter_hints()):
        return {}
    remark = catalogue.get(str(parameters.get(_wire_keys()[1], "")).strip())
    if remark is None:
        return {}
    return {k: v for k, v in remark.fields.items() if not is_parameter_set(parameters.get(k))}


def normalize_remark_reply(chosen_action: object, state: "PipelineState") -> object:
    """Fill what the named remark already determines; return a new action dict.

    Two things: a parameter the remark fixes to one exact value (``fields``), and
    the ``addressee_ids`` of a reply. Naming the remark is the choice; these only
    restate it, so an omission is filled while a contradiction is left alone.

    The explicit normalization step run on the model's raw action before it is
    validated (validation itself never mutates). Anything it cannot place --
    not an act, no catalogue, an unknown message id, an addressee the model did
    supply -- is returned unchanged for validation to judge.
    """
    if not isinstance(chosen_action, dict):
        return chosen_action
    parameters = chosen_action.get("parameters")
    addressee_key = _wire_keys()[0]
    if not isinstance(parameters, dict):
        return chosen_action
    if chosen_action.get("action") != ActionType.ACT_IN_INTERACTION.value:
        return chosen_action
    fixed = _omitted_fixed_fields(state, parameters)
    if fixed:
        parameters = {**parameters, **fixed}
        chosen_action = {**chosen_action, "parameters": parameters}
    if parameters.get(addressee_key):
        return chosen_action
    try:
        speaker = _reply_speaker(state, getattr(state, "remark_catalogue", None), parameters)
    except RemarkElementError:
        return chosen_action
    if speaker is None:
        return chosen_action
    return {**chosen_action, "parameters": {**parameters, addressee_key: [speaker]}}


class ActionType(str, Enum):
    """Available action types"""

    MOVE_TO = "move_to"
    MOVE_DIRECTION = "move_direction"
    INTERACT_WITH = "interact_with"
    WANDER = "wander"
    WAIT = "wait"
    CONTINUE = "continue"
    CANCEL_INTERACTION = "cancel_interaction"
    ACT_IN_INTERACTION = "act_in_interaction"
    RESPOND_TO_INTERACTION_BID = "respond_to_interaction_bid"
    BATCH_REJECT_INTERACTION_BIDS = "batch_reject_interaction_bids"
    # The deliberate act of declaring visible ground a named place (NPC-1224 /
    # NPC-1309). The simulation matches this name upper-cased in
    # McpMindClient._create_action_from_mcp_response; a name absent from that
    # match falls through to WaitAction with only a warning, which is why
    # test_mark_zone_contract.py pins the two sides against each other.
    MARK_ZONE = "mark_zone"


# There is deliberately NO MARK_ZONE_RADIUS_ABSENT constant, and it must not be
# re-added as one.
#
# MarkZoneAction.radius declares -1 as its "not supplied" default, and -1 rather
# than 0 because a radius of zero is a legitimate mark ("this cell, where I
# stand"). But the simulation's PREDICATE is `mark.radius >= 0`, not
# `mark.radius != -1`: every negative value reads as not-supplied there. A
# constant anchoring the check would therefore have to be compared as
# `radius != ABSENT`, which accepts -2 as a supplied radius and diverges from the
# simulation in exactly the direction this module exists to prevent.
#
# So the sentinel VALUE is documentation (it explains why the default is -1) and
# the sentinel TEST is `>= 0`. Binding them to one name would make the two look
# interchangeable when they are not.

# The two ways one act may name its extent. Exactly one, never both, never
# neither -- a precedence rule between them would silently discard half of what
# the caller asked for.
MARK_ZONE_EXTENT_PARAMS = ["cells", "radius"]

# The two ways one move may name where it is going: a grid cell, or a place this
# NPC knows, by id (NPC-1643). Exactly one, never both, never neither -- the
# MARK_ZONE rule, for the MARK_ZONE reason. The ORDER is the simulation's
# refusal wording ("name exactly one of destination, zone_id"), which
# MutuallyExclusiveParametersError reproduces verbatim.
MOVE_TO_TARGET_PARAMS = ["destination", "zone_id"]


def _handle_table(state) -> HandleTable:
    """The cycle's handle table over a pipeline state's snapshot."""
    return HandleTable(state.observation, state.conversation_histories)


class Action(BaseModel):
    """Action to be executed"""

    model_config = {"use_enum_values": True}

    action: ActionType
    parameters: dict = Field(
        default_factory=dict,
        description="Action parameters as key-value pairs. Use exact parameter names from the action description.",
    )
    # Selection-output fields for the substrate's Goal Options menu. Both are
    # optional: an absent selected_option_id is a fully legal off-menu answer
    # (bid responses, act_in_interaction, or simply an action the menu did not
    # offer). When present, the simulation resolves the id against the plan it
    # retained for this cycle, so it must be echoed verbatim — the sim treats
    # an unresolvable id loudly, never silently.
    selected_option_id: str | None = Field(
        default=None,
        description=(
            "When the chosen action takes one of the entries under 'Goal Options', "
            "the option_id of that entry, echoed verbatim. Omit entirely when "
            "acting off-menu."
        ),
    )
    selection_rationale: str | None = Field(
        default=None,
        description=(
            "One short sentence on why this option was chosen over the others "
            "(or why an off-menu action beat the menu). Omit when there is "
            "nothing to say."
        ),
    )

    def __str__(self) -> str:
        """Format action for LLM consumption"""
        params_str = (
            ", ".join([f"{k}={v}" for k, v in self.parameters.items()])
            if self.parameters
            else "no parameters"
        )
        return f"{self.action}({params_str})"

    @model_validator(mode="after")
    def validate_executable(self, info: ValidationInfo):
        """Validate action can be executed given pipeline state.

        Requires 'state' in validation context.
        Raises ValidationError (wrapping ActionValidationError) if invalid.
        """
        if not info.context:
            raise ValueError("Action validation requires context with 'state'")

        state = info.context.get("state")
        if not state:
            raise ValueError("Action validation requires 'state' in context")

        observation = state.observation

        # Run validation checks
        self._validate_movement_lock(observation)

        if self.action == ActionType.INTERACT_WITH:
            self._validate_interact_with(observation)
        elif self.action == ActionType.MOVE_TO:
            self._validate_move_to(observation)
        elif self.action == ActionType.RESPOND_TO_INTERACTION_BID:
            self._validate_respond_to_bid(state)
        elif self.action == ActionType.BATCH_REJECT_INTERACTION_BIDS:
            self._validate_batch_reject_bids(state)
        elif self.action == ActionType.ACT_IN_INTERACTION:
            self._validate_act_in_interaction(observation)
            self._validate_remark(state, observation, getattr(state, "remark_catalogue", None))
            self._validate_dimensions(observation, getattr(state, "dimensions", None))
            self._validate_references(state)
        elif self.action == ActionType.MARK_ZONE:
            self._validate_mark_zone()

        # Bid responses are grounded in the live pending-bid set above, not in
        # the goal planner's menu. Models occasionally echo the option they were
        # considering before an invitation arrived. That handle is authoritative
        # in the simulation, so shipping it would execute the retained plan
        # instead of the valid response. Normalize this reactive action back to
        # the off-menu wire shape while retaining its explanatory rationale.
        if self.action in (
            ActionType.RESPOND_TO_INTERACTION_BID,
            ActionType.BATCH_REJECT_INTERACTION_BIDS,
        ):
            self.selected_option_id = None

        self._validate_selected_option(observation)

        return self

    def _validate_movement_lock(self, observation):
        """Check if movement-based actions are blocked"""
        if observation.status and observation.status.movement_locked:
            if self.action in (ActionType.MOVE_TO, ActionType.MOVE_DIRECTION, ActionType.WANDER):
                raise MovementLockedError()

    def _validate_interact_with(self, observation):
        """Validate INTERACT_WITH action against observation"""
        entity_id = self.parameters.get("entity_id")
        interaction_name = self.parameters.get("interaction_name")

        if not entity_id:
            raise MissingRequiredParameterError("entity_id", self.action)
        if not interaction_name:
            raise MissingRequiredParameterError("interaction_name", self.action)

        if observation.is_interacting():
            raise ActivityLockedError(
                self.action,
                "another interaction is active; use 'cancel_interaction', 'continue', "
                "or 'act_in_interaction' instead",
            )
        if observation.status and observation.status.movement_locked:
            raise ActivityLockedError(self.action, "movement is locked by the current activity")

        # Both visible entities and items in the actor's own inventory are
        # actionable. The simulation uses the same EntityData wire shape for
        # both; excluding inventory here made an item visible to the LLM but
        # structurally impossible to consume.
        actionable_entities = observation.actionable_entities()
        if observation.vision is not None or observation.inventory is not None:
            actionable_ids = [entity.entity_id for entity in actionable_entities]

            if entity_id not in actionable_ids:
                raise InvalidEntityError(entity_id, actionable_ids)

            # Check interaction availability
            entity = next(entity for entity in actionable_entities if entity.entity_id == entity_id)
            if interaction_name not in entity.interactions:
                raise InvalidInteractionError(
                    interaction_name, entity_id, list(entity.interactions.keys())
                )

        self._validate_request_type(observation, entity_id)

    def _validate_request_type(self, observation, entity_id: str):
        """Normalize ``request_type`` (strip; blank means no kind) and check it softly.

        The normalized value is written back, so what is validated is what is sent.
        A kind is refused only when the target's present, remembered contents list
        kinds, are not truncated (``more``), and omit it. No belief, an empty
        belief or a truncated one is allowed: a past look does not prove what is
        there now. Whether the kind exists at all is not checked here.
        """
        if "request_type" not in self.parameters:
            return
        request_type = self.parameters["request_type"]
        if request_type is None:
            del self.parameters["request_type"]
            return
        if not isinstance(request_type, str):
            raise ActionValidationError(
                f"request_type must be an item kind string or omitted, got {request_type!r}"
            )
        request_type = request_type.strip()
        if not request_type:
            del self.parameters["request_type"]
            return
        self.parameters["request_type"] = request_type
        if observation.entity_memory is None:
            return
        contents = observation.entity_memory.contents_for(entity_id)
        if contents is None or contents.more:
            return
        believed = sorted(contents.believed_type_ids())
        if believed and request_type not in believed:
            raise RequestTypeNotBelievedError(request_type, entity_id, believed)

    def _validate_selected_option(self, observation):
        """Require an option echo to resolve and describe the same first step.

        ``selected_option_id`` is an authoritative handle in the simulation. A
        fabricated id or a contradictory action therefore changes what the NPC
        does after validation. Rejecting the pair here gives reflection one
        chance to repair its structured output instead of shipping two answers.
        """
        if self.selected_option_id is None:
            return

        options = observation.goal.options if observation.goal else []
        option = next(
            (candidate for candidate in options if candidate.option_id == self.selected_option_id),
            None,
        )
        if option is None:
            available = [candidate.option_id for candidate in options]
            raise InvalidSelectedOptionError(
                self.selected_option_id,
                f"not in this cycle's Goal Options. Available option_ids: {available}",
            )

        step = next(
            (segment.steps[0] for segment in option.segments if segment.steps),
            None,
        )
        if step is None:
            raise InvalidSelectedOptionError(
                self.selected_option_id,
                "the selected Goal Option has no executable first step",
            )

        expected_action = step.action.name.lower()
        actual_action = str(self.action).lower()
        if expected_action != actual_action or not self._parameters_match(
            self.parameters, step.action.parameters
        ):
            raise InvalidSelectedOptionError(
                self.selected_option_id,
                f"action echo {actual_action}({self.parameters}) does not match the selected "
                f"Goal Option first step {expected_action}({step.action.parameters})",
            )

    @staticmethod
    def _parameters_match(actual: dict, expected: dict) -> bool:
        """Compare wire parameters while treating tuples and lists alike.

        ``request_type``: a kind on only one side agrees, two different kinds
        disagree, and a null, empty or whitespace-only kind is no kind.
        """
        actual, expected = dict(actual), dict(expected)
        kinds = [
            (kind.strip() if isinstance(kind, str) else kind) or None
            for kind in (params.pop("request_type", None) for params in (actual, expected))
        ]
        if kinds[0] is not None and kinds[1] is not None:
            actual["request_type"], expected["request_type"] = kinds

        def normalize(value):
            if isinstance(value, (list, tuple)):
                return [normalize(item) for item in value]
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            return value

        return normalize(actual) == normalize(expected)

    def _validate_move_to(self, observation):
        """Validate MOVE_TO names exactly one of a cell and a known place.

        The two "was this supplied?" predicates mirror the simulation's, as
        ``McpActionParser``'s MOVE_TO arm reads the wire::

            has_zone := zone_id present, not JSON null, and str(value) != ""
            has_dest := destination present and not JSON null

        with one owner per refusal simulation-side: the parser refuses NEITHER as
        a malformed payload (at ERROR, before any action exists), and
        ``plan_execution.gd::apply_place_travel`` refuses BOTH with the sentence
        this error's wording mirrors.

        They are NOT the same shape as MARK_ZONE's, and must not be made so.

        - ``has_dest`` is presence, never a value test: ``[0, 0]`` is a legal cell
          and the simulation accepts a move to it, so a mind-side
          ``destination != [0, 0]`` check would refuse a move the simulation
          honours. (The simulation's own "no cell" is ``Gameboard.INVALID_CELL``,
          its spec default since NPC-1327 -- never a value a mind sends.)
        - ``has_zone`` is NOT stripped. The simulation reads ``"  "`` as a
          supplied zone id (and then refuses it as a place the NPC does not
          know); stripping here would let ``{"destination": [1, 2],
          "zone_id": "  "}`` through as a plain move that the simulation
          refuses as naming both.

        Then, for a named place, the ``zone_id`` must be one of THIS cycle's place
        handles (``Observation.resolve_place_handle``). The prompt never
        shows a real zone id -- places carry ``[p1]``-style handles -- so a stale
        handle, a place name or a guessed id is refused here, loudly and
        retryably, and never reaches the simulation as though it were an id. The
        handle is NOT rewritten here: the action stays in handle-space so the
        ``ACTION_CHOSEN`` memory of it never carries a UUID, and
        ``wire_payload`` translates it at the one point it leaves the server.

        Whether the place is KNOWN remains the simulation's gate, which refuses an
        unknown and a nonexistent place with one sentence. A handle can only name
        a place this cycle's block lists, so a place the observation cap dropped
        is unreachable by name until a later cycle (or PR-3's place query) shows
        it.
        """
        zone_id = self.parameters.get("zone_id")
        has_zone = zone_id is not None and str(zone_id) != ""
        has_dest = self.parameters.get("destination") is not None

        if has_zone == has_dest:
            supplied = [
                name
                for name, present in zip(MOVE_TO_TARGET_PARAMS, (has_dest, has_zone), strict=True)
                if present
            ]
            raise MutuallyExclusiveParametersError(MOVE_TO_TARGET_PARAMS, self.action, supplied)

        if has_zone:
            handles = list(observation.place_handles()) if observation is not None else []
            if observation is None or observation.resolve_place_handle(str(zone_id)) is None:
                raise UnknownPlaceHandleError(str(zone_id), self.action, handles)

    def _validate_references(self, state):
        """Require every reference parameter an act sets to carry one of THIS cycle's handles.

        Which parameters are references is read off the interaction's own
        advertised specs (``StatusObservation.act_parameter_references``), so no
        parameter is named here and a new one the simulation declares is validated
        with no Python change. A set value must resolve against the cycle's handle
        table -- a raw id, a name or a stale handle is refused, because the prompt
        never showed an id and an id in the action means it came from somewhere it
        should not have. An unset (empty) parameter is the legitimate "not
        referring to anything", and a parameter whose referent this mind cannot
        determine (an unhandled domain, or a conditional whose selector is unset)
        is left to the simulation.
        """
        table = None
        for name, domain, reference in self.reference_parameters(state.observation):
            if table is None:
                table = _handle_table(state)
            if table.resolve(domain, reference) is None:
                raise UnknownReferenceHandleError(
                    name, reference, domain, self.action, table.handles(domain)
                )

    def reference_parameters(self, observation):
        """``(parameter, domain, value)`` for each reference parameter this act sets."""
        if self.action != ActionType.ACT_IN_INTERACTION or observation is None:
            return
        if observation.status is None:
            return
        for name, spec in observation.status.act_parameter_references().items():
            value = self.parameters.get(name)
            if not is_parameter_set(value):
                continue
            domain = spec.domain_for(self.parameters)
            if domain:
                yield name, domain, str(value)

    def wire_payload(self, state) -> dict:
        """This action as the simulation receives it: ``model_dump()`` with every
        handle translated to the real id it names (NPC-1643, NPC-2021).

        THE ONE PLACE a handle becomes an id, and it runs as the action leaves
        the server, against the state of the cycle that showed the handle: a
        MOVE_TO's place handle, and every reference parameter of an
        ACT_IN_INTERACTION. A handle that no longer resolves raises rather than
        being sent through as an id -- the validator should have made that
        impossible, so reaching it means the action and the state came from
        different cycles.
        """
        payload = self.model_dump()
        observation = state.observation
        if self.action == ActionType.MOVE_TO:
            reference = self.parameters.get("zone_id")
            if reference is None or str(reference) == "":
                return payload
            descriptor = (
                observation.resolve_place_handle(str(reference))
                if observation is not None
                else None
            )
            if descriptor is None:
                handles = list(observation.place_handles()) if observation is not None else []
                raise UnknownPlaceHandleError(str(reference), self.action, handles)
            payload["parameters"] = {**payload["parameters"], "zone_id": descriptor.zone_id}
            return payload

        translated = dict(payload["parameters"])
        table = None
        for name, domain, reference in self.reference_parameters(observation):
            if table is None:
                table = _handle_table(state)
            real_id = table.resolve(domain, reference)
            if real_id is None:
                raise UnknownReferenceHandleError(
                    name, reference, domain, self.action, table.handles(domain)
                )
            translated[name] = real_id
        payload["parameters"] = translated
        return payload

    def memory_parameters(self, state) -> dict:
        """The parameters as the NPC should REMEMBER them: a referent as prose.

        Feeds the ``ACTION_CHOSEN`` event, which renders into later prompts.
        Neither alternative is safe there: the real id would put a UUID in the
        prompt, and the handle would outlive its cycle -- next cycle ``p2`` may be
        a different place and ``m3`` a different message, so "I chose p2" would
        then be a false memory.
        """
        observation = state.observation
        params = dict(self.parameters)
        if self.action == ActionType.MOVE_TO:
            if not params.get("zone_id"):
                return params
            descriptor = (
                observation.resolve_place_handle(str(params["zone_id"])) if observation else None
            )
            del params["zone_id"]
            params["place"] = descriptor.label() if descriptor is not None else "an unknown place"
            return params

        table = None
        for name, domain, reference in self.reference_parameters(observation):
            if table is None:
                table = _handle_table(state)
            params[name] = table.remembered(domain, reference)
        return params

    def _validate_respond_to_bid(self, state):
        """Validate RESPOND_TO_INTERACTION_BID action against pending bids"""
        bid_id = self.parameters.get("bid_id")
        accept = self.parameters.get("accept")

        if not bid_id:
            raise MissingRequiredParameterError("bid_id", self.action)
        if accept is None:
            raise MissingRequiredParameterError("accept", self.action)

        # Check bid exists in pending bids
        if bid_id not in state.pending_incoming_bids:
            raise ValueError(
                f"Invalid bid_id '{bid_id}'. Available bids: {list(state.pending_incoming_bids.keys())}"
            )

        # If rejecting, reason is required
        if not accept and not self.parameters.get("reason"):
            raise MissingRequiredParameterError("reason", self.action)

    def _validate_batch_reject_bids(self, state):
        """Validate BATCH_REJECT_INTERACTION_BIDS action against pending bids"""
        ids = self.parameters.get("ids")
        reason = self.parameters.get("reason")

        if not ids:
            raise MissingRequiredParameterError("ids", self.action)
        if not reason:
            raise MissingRequiredParameterError("reason", self.action)

        # If not wildcard, validate the specified IDs exist
        if ids != "*":
            if not isinstance(ids, list):
                raise ValueError(f"Parameter 'ids' must be '*' or a list, got: {type(ids)}")

            # Check if these are bid IDs or entity IDs
            pending_bid_ids = set(state.pending_incoming_bids.keys())
            pending_entity_ids = {
                event.payload.get("bidder_id") for event in state.pending_incoming_bids.values()
            }

            # Validate each item is either a valid bid_id or entity_id
            for item in ids:
                if item not in pending_bid_ids and item not in pending_entity_ids:
                    raise ValueError(
                        f"'{item}' is not a valid bid_id or entity_id. "
                        f"Available bid_ids: {list(pending_bid_ids)}, "
                        f"Available entity_ids: {list(pending_entity_ids)}"
                    )

    def _validate_act_in_interaction(self, observation):
        """Validate ACT_IN_INTERACTION action requires appropriate parameters.

        Grounds validity in the observation's authoritative interaction signals
        (current_interaction AND activity_state == interacting). A stale
        working-memory belief that "I'm in a conversation" can no longer pass
        validation once the observation says the interaction has ended
        (NPC-688). Missing status defaults to rejected.

        The parameter check is schema-derived: whatever the interaction
        advertises is the complete set an act may carry, and an act must carry
        at least one of them. This names no interaction and no parameter, so a new
        interaction registered in the simulation is validated here with no
        Python change (NPC-1278). The predecessor keyed on a hardcoded
        interaction name read from a wire key that does not exist, so it never
        fired for anything.

        "At least one" rather than "all": the simulation's PropertySpec layer
        supplies defaults for anything omitted, so a partial act is legitimate,
        while a bare ``{}`` is the wasted turn worth converting into a visible,
        retryable error. The exception is a parameter whose spec says
        ``required``: the simulation fills in nothing for it and refuses an act
        that omits it, so its absence is raised here, where the reflection
        node's retry loop can re-ask the model, instead of costing the turn.
        """
        if not observation.is_interacting():
            raise ValueError("ACT_IN_INTERACTION requires an active interaction")

        advertised = observation.status.act_parameter_hints()
        unexpected = sorted(set(self.parameters) - set(advertised))
        if unexpected:
            raise UnexpectedActionParameterError(unexpected, sorted(advertised), self.action)

        if not advertised:
            # A parameterless interaction accepts only the bare act. Extras were
            # rejected above against the same empty schema.
            return

        for name in observation.status.act_parameter_required():
            if name not in self.parameters:
                raise MissingRequiredParameterError(name, self.action)

        if not any(name in self.parameters for name in advertised):
            raise NoAdvertisedParameterError(list(advertised), self.action)

    def _validate_remark(self, state, observation, catalogue):
        """Require a conversational turn to name an agreeing remark (NPC-1916).

        Applies only when the mind holds a remark catalogue AND the current
        interaction advertises the remark parameter -- whether an interaction
        speaks in remarks is read off its own schema, so none is named here.
        Without a catalogue the parameter stays optional, which keeps every
        caller that runs without a game (tests, tooling) working unchanged.
        The rule itself lives on the catalogue (``RemarkCatalogue.check_turn``),
        which owns the vocabulary this module must not name.
        """
        if catalogue is None:
            return
        if not catalogue.applies_to(observation.status.act_parameter_hints()):
            return
        catalogue.check_turn(self.parameters)
        self._check_reply_addressee(state, catalogue)

    def _validate_dimensions(self, observation, dimensions):
        """Require every graded dimension the interaction advertises (NPC-2312).

        The rule (refuse, never clamp or coerce) lives on the catalogue.
        """
        if dimensions is None:
            return
        dimensions.check_turn(self.parameters, observation.status.act_parameter_hints())

    def _check_reply_addressee(self, state, catalogue):
        """A reply remark must be addressed to the replied-to message's speaker, alone.

        Pure: it only checks. An omitted ``addressee_ids`` is filled beforehand by
        ``normalize_remark_reply``, which the caller runs before validation, so a
        wrong addressee here is the model's own and is refused with the id to use.
        """
        speaker = _reply_speaker(state, catalogue, self.parameters)
        if speaker is None:
            return
        addressee_key = _wire_keys()[0]
        given = self.parameters.get(addressee_key)
        if given != [speaker]:
            raise RemarkElementError(
                f"a reply must be addressed to the speaker of the message it replies to, "
                f"alone: set {addressee_key} to [{speaker!r}] (got {given!r})",
                "Address the reply to that one participant",
            )

    def _validate_mark_zone(self):
        """Validate MARK_ZONE names exactly one extent, and names the place.

        The two "was this supplied?" predicates are the simulation's own,
        mirrored EXACTLY from ``substrate_component.gd::_extent_for``::

            has_cells  := not mark.cells.is_empty()
            has_radius := mark.radius >= 0

        Neither is "is the key present", and keying on presence would drift in
        BOTH directions: it would reject ``{"cells": [], "radius": 3}`` and
        ``{"cells": [[1, 2]], "radius": -1}``, which the simulation accepts, and
        accept ``{"cells": [], "radius": -1}``, which it refuses.

        Deliberately absent, each for its own reason:

        - The radius BOUND. The simulation refuses (never clamps) any radius
          past the marker's sight and names both numbers. Sight radius does not
          cross the wire, so a bound here would be a guess that could only be
          wrong.
        - The ``kind`` VOCABULARY. ``Zone.kind_from_string`` routes anything
          unrecognised to ``KIND_INVALID`` and the refusal enumerates
          ``Zone.kind_names()``. Hardcoding it here would make a new
          ``Zone.Kind`` member need a second edit in this repository -- a new
          drift surface, traded for nothing.
        - ``purpose_tags``. Nothing in the simulation's ``src/`` reads
          ``ZoneAttributes.purpose_tags``, so declaring it would advertise
          configuration nothing honours (NPC-1229 cut ``purpose=`` on the
          identical falsifier).
        """
        cells = self.parameters.get("cells")
        has_cells = isinstance(cells, list) and len(cells) > 0

        radius = self.parameters.get("radius")
        # bool is a subclass of int; `radius: true` is not a radius.
        if isinstance(radius, bool):
            radius = None
        elif isinstance(radius, float) and radius.is_integer():
            # The simulation's TypeConverters._convert_to_int accepts a float and
            # truncates, so an integral float is a payload it would honour. A
            # NON-integral one is refused here rather than silently truncated:
            # `radius: 2.7` means something the caller cannot have meant.
            radius = int(radius)
        has_radius = isinstance(radius, int) and radius >= 0

        if has_cells == has_radius:
            supplied = [
                name
                for name, present in zip(
                    MARK_ZONE_EXTENT_PARAMS, (has_cells, has_radius), strict=True
                )
                if present
            ]
            raise MutuallyExclusiveParametersError(MARK_ZONE_EXTENT_PARAMS, self.action, supplied)

        if has_cells:
            for pair in cells:
                if not isinstance(pair, list | tuple) or len(pair) < 2:
                    raise ValueError(
                        f"Malformed cell entry {pair!r} in 'cells' - cells are [x, y] pairs."
                    )

        # Required here, though the simulation would accept a blank name and let
        # ZoneNamer derive one. Naming what you mark in the same act is the
        # design intent (zone-layer-design.md, section "Names": minds that can
        # coin, coin), and a mark without a name yields a place this mind did
        # not choose plus a second round trip to rename it. SimpleMind keeps the
        # blank path in the simulation; it has no language to coin with.
        if not str(self.parameters.get("name") or "").strip():
            raise MissingRequiredParameterError("name", self.action)


class AvailableAction(BaseModel):
    """An action that can be taken"""

    name: str = Field(description="Action identifier like 'move_to'")
    description: str = Field(description="Human-readable description of what this action does")
    parameters: dict[str, str] = Field(
        default_factory=dict, description="Parameter names mapped to their descriptions"
    )

    def __str__(self) -> str:
        """Format available action for LLM consumption"""
        if self.parameters:
            params_str = ", ".join([f"{param}: {desc}" for param, desc in self.parameters.items()])
            return f"{self.name}: {self.description} (params: {params_str})"
        return f"{self.name}: {self.description}"
