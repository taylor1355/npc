"""Action validation exceptions for the cognitive architecture"""


class ActionValidationError(ValueError):
    """Base exception for action validation failures that should trigger retry"""

    pass


class InvalidEntityError(ActionValidationError):
    """Entity referenced in action not found in visible entities"""

    def __init__(self, entity_id: str, available_entities: list[str]):
        self.entity_id = entity_id
        self.available_entities = available_entities
        entities_str = ", ".join(available_entities) if available_entities else "none visible"
        super().__init__(f"Entity '{entity_id}' not found. Available entities: {entities_str}")


class InvalidInteractionError(ActionValidationError):
    """Interaction not available on target entity"""

    def __init__(self, interaction: str, entity_id: str, available: list[str]):
        self.interaction = interaction
        self.entity_id = entity_id
        self.available_interactions = available
        interactions_str = ", ".join(available) if available else "none"
        super().__init__(
            f"Interaction '{interaction}' not available on entity '{entity_id}'. "
            f"Available: {interactions_str}"
        )


class MissingRequiredParameterError(ActionValidationError):
    """Required parameter missing from action"""

    def __init__(self, param_name: str, action_type: str):
        self.param_name = param_name
        self.action_type = action_type
        super().__init__(f"Required parameter '{param_name}' missing for action '{action_type}'")


class NoAdvertisedParameterError(ActionValidationError):
    """An act carried none of the parameters its interaction advertises.

    Distinct from MissingRequiredParameterError, whose `param_name` is one
    parameter. Here the requirement is a disjunction over the advertised set, so
    the set is carried as a list rather than packed into a single-name field.
    """

    def __init__(self, param_names: list[str], action_type: str):
        self.param_names = param_names
        self.action_type = action_type
        super().__init__(
            f"Action '{action_type}' supplied none of the advertised parameters: "
            f"{', '.join(param_names)}"
        )


class UnexpectedActionParameterError(ActionValidationError):
    """An interaction act carried keys absent from its advertised schema."""

    def __init__(self, unexpected: list[str], allowed: list[str], action_type: str):
        self.unexpected = unexpected
        self.allowed = allowed
        self.action_type = action_type
        allowed_text = ", ".join(allowed) if allowed else "none"
        super().__init__(
            f"Action '{action_type}' supplied unexpected parameters: "
            f"{', '.join(unexpected)}. Allowed parameters: {allowed_text}"
        )


class MutuallyExclusiveParametersError(ActionValidationError):
    """An act named BOTH, or NEITHER, of a pair of alternative parameters.

    Distinct from its two neighbours above. ``MissingRequiredParameterError``
    carries one name and means "this one is absent".
    ``NoAdvertisedParameterError`` carries a set and means "at least one of
    these" -- an INCLUSIVE disjunction, where supplying several is fine. Here
    the requirement is EXCLUSIVE: exactly one, never both, never neither.

    The wording deliberately mirrors the simulation's own refusal
    (``substrate_component.gd::_extent_for``: "mark_zone: names both cells and
    radius - name exactly one"), so an operator reading the mind log and the
    simulation log sees one sentence rather than two dialects of it.
    """

    def __init__(self, param_names: list[str], action_type: str, supplied: list[str]):
        self.param_names = param_names
        self.action_type = action_type
        self.supplied = supplied
        which = (
            f"both {' and '.join(supplied)}" if supplied else f"neither {' nor '.join(param_names)}"
        )
        super().__init__(
            f"Action '{action_type}' names {which} - name exactly one of {', '.join(param_names)}."
        )


class MovementLockedError(ActionValidationError):
    """Movement action attempted while movement is locked"""

    def __init__(self):
        super().__init__(
            "Movement actions not available - character is locked in current interaction. "
            "Use 'cancel_interaction' or 'continue' instead."
        )


class ActivityLockedError(ActionValidationError):
    """A new activity was attempted while current state blocks transitions."""

    def __init__(self, action_type: str, reason: str):
        self.action_type = action_type
        self.reason = reason
        super().__init__(f"Action '{action_type}' cannot start because {reason}.")


class RequestTypeNotBelievedError(ActionValidationError):
    """A ``request_type`` the target's remembered contents do not list (NPC-2419).

    Soft by design: it fires only against a firsthand-or-told BELIEF that lists
    kinds and is not truncated, so it never claims the container lacks the kind,
    only that this NPC has no reason to expect it. Omitting ``request_type``
    stays legal, which is how a mind looks again without asking for anything.
    """

    def __init__(self, request_type: str, entity_id: str, believed: list[str]):
        self.request_type = request_type
        self.entity_id = entity_id
        self.believed_types = believed
        super().__init__(
            f"request_type '{request_type}' is not among what you believe '{entity_id}' "
            f"holds ({', '.join(believed)}). Ask for one of those, or omit request_type "
            "to take or look without naming a kind."
        )


class InvalidSelectedOptionError(ActionValidationError):
    """The selected option handle or its echoed first action is invalid."""

    def __init__(self, option_id: str, detail: str):
        self.option_id = option_id
        self.detail = detail
        super().__init__(f"Invalid selected_option_id '{option_id}': {detail}")


class UnknownPlaceHandleError(ActionValidationError):
    """A ``zone_id`` that is not one of THIS cycle's place handles (NPC-1643).

    The prompt labels each place with a per-cycle handle (``p1``, ``p2``, ...)
    and never shows a real zone id, so the handle is the only thing a mind can
    legitimately send. Anything else -- a handle from an earlier cycle, a place
    name, a guessed id -- is refused here, loudly and retryably, rather than
    being passed to the simulation as though it were a zone id. The message
    lists the handles that ARE valid, because the refusal is the model's one
    chance to correct itself before the retry budget runs out.
    """

    def __init__(self, reference: str, action_type: str, available: list[str]):
        self.reference = reference
        self.action_type = action_type
        self.available = available
        if available:
            choices = f"use one of: {', '.join(available)}"
        else:
            choices = "you know no places this cycle, so give a destination instead"
        super().__init__(
            f"Action '{action_type}' names place '{reference}', which is not a place "
            f"handle this cycle - {choices}."
        )


class UnknownReferenceHandleError(ActionValidationError):
    """An act parameter that names something by a handle this cycle did not issue (NPC-2021).

    The simulation declares which act parameters refer to a message or a place
    (``refers_to`` on the parameter's spec); the prompt shows each such thing with
    a per-cycle handle and never its id. A value that is not one of this cycle's
    handles -- a raw id, a name, a stale or invented handle -- is refused here,
    loudly and retryably, rather than reaching the simulation as though it were an
    id it could look up. The message lists the handles that ARE valid, because the
    refusal is the model's one chance to correct itself before the retry budget
    runs out.
    """

    def __init__(
        self, parameter: str, reference: str, domain: str, action_type: str, available: list[str]
    ):
        self.parameter = parameter
        self.reference = reference
        self.domain = domain
        self.action_type = action_type
        self.available = available
        if available:
            choices = f"use one of: {', '.join(available)}"
        else:
            choices = (
                f"there is no {domain} to refer to this cycle, so this turn cannot declare one: "
                f"leave '{parameter}' unset and its sibling declaring parameters unset too, "
                "and name a remark that declares nothing"
            )
        super().__init__(
            f"Action '{action_type}' sets '{parameter}' to '{reference}', which is not a "
            f"{domain} handle this cycle - {choices}."
        )


class RemarkElementError(ActionValidationError):
    """A conversational turn's ``utterance_element`` is missing or disagrees.

    Raised only while a remark catalogue is present (NPC-1916, Decision 2). The
    message names the problem and the keys valid for what the turn declared, so
    the reflection node's retry re-asks with the fix in hand.
    """

    def __init__(self, problem: str, valid_keys: str):
        self.problem = problem
        self.valid_keys = valid_keys
        super().__init__(f"Remark mismatch: {problem}. {valid_keys}")


class DimensionValueError(ActionValidationError):
    """A conversational turn's graded dimension value is missing or unusable.

    Raised only while a dimension catalogue is present and the interaction
    advertises the dimension's parameter. The value is never clamped and never
    read as 0: the message names the parameter and the range so the reflection
    node's retry re-asks with the fix in hand.
    """

    def __init__(self, parameter: str, problem: str, guidance: str):
        self.parameter = parameter
        self.problem = problem
        self.guidance = guidance
        super().__init__(f"Dimension value: '{parameter}' {problem}. {guidance}")
