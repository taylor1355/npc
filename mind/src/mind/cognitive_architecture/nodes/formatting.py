"""Shared prompt-input formatting helpers for cognitive pipeline nodes.

Lives outside base.py so the LLMNode base stays free of domain-specific
rendering logic. Imported by any node that surfaces this state to the LLM
(reflection today) so the representation stays identical if more ever do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mind.cognitive_architecture.dimension_catalogue import DimensionCatalogue
    from mind.cognitive_architecture.observations import (
        ConversationMessage,
        ConversationPartner,
        GoalObservation,
        MindEvent,
        Observation,
    )


def format_personality(
    traits: list[str],
    dimensions: dict[str, float],
) -> tuple[str, str]:
    """Format personality traits and dimensions for prompt rendering.

    Returns sentinel strings when personality is absent because LangChain
    PromptTemplate requires every declared variable to be present.

    Returns:
        (traits_text, dimensions_text). Dimensions are sorted by name for
        deterministic prompts.
    """
    traits_text = ", ".join(traits) if traits else "No specific traits"

    if dimensions:
        dims_text = "\n".join(f"{name}: {value:.2f}" for name, value in sorted(dimensions.items()))
    else:
        dims_text = "No personality dimensions provided"

    return traits_text, dims_text


def format_recent_events(events: list[MindEvent]) -> str:
    """Render the recent-events buffer as one prose line per event.

    This is the only render path for the buffer. It used to be ``pformat`` —
    Python ``repr`` of the Pydantic models, enum members, quoted dict keys and
    all — which spent the majority of its tokens on syntax the model cannot act
    on, while ``MindEvent.__str__`` (the sentence the simulation's own prose
    channel is modelled on) went unused on the prompt path (NPC-1335).

    Every token here is an uncached one: ``{recent_events}`` sits below the
    reflection prompt's cache breakpoint, in the per-call dynamic suffix, so
    what this returns is billed at the full input rate on every single call.

    The timestamp prefix is kept because ``pformat`` carried it and position
    alone cannot replace it: the buffer spans ``EVENT_RETENTION_TIME_MINUTES``
    of game time, and ``interfaces/mcp/mind.py`` assigns its truncated slice
    from a ``reverse=True`` sort without re-sorting — so a full buffer arrives
    newest-first while a partial one arrives oldest-first. Until that is fixed,
    the timestamps are what make the ordering legible.

    Returns a sentinel string when the buffer is empty. Mandatory, not
    defensive, for the same reason as ``format_substrate_goal``: LangChain
    PromptTemplate raises on a missing declared variable, and an empty join
    would leave the "### Recent Events" heading followed by a blank line, which
    reads to a model as a formatting error rather than as "nothing happened".
    """
    if not events:
        return "Nothing has happened recently."
    return "\n".join(f"[t={event.timestamp}] {event}" for event in events)


def format_conversation_histories(
    histories: dict[str, list[ConversationMessage]],
    entity_id: str,
    partners: dict[str, list[ConversationPartner]] | None = None,
    annotate_handles: bool = False,
    dimensions: DimensionCatalogue | None = None,
) -> str:
    """Render every message in every active, simulation-bounded conversation.

    The simulation owns the transcript cap. This renderer performs no slicing
    or summarization: it supplies the typed aggregate that overlapping event
    windows were built to reconstruct, with identity and semantic markers made
    explicit for the reflecting NPC.

    ``partners`` (keyed by interaction id) adds one ``  Bo appears hungry.``
    line under a conversation's header per partner whose appearance reads as
    notable. Absent or empty, the output is byte-identical to what it was before
    the perception channel existed.

    ``annotate_handles`` puts each row's ``[mN]`` handle first on the row, so an
    action parameter that refers to a message can name it without the prompt ever
    showing the message's id (NPC-2021). Rows are looked up by position in
    ``references.message_handle_positions``, so the renderer holds no ordering rule
    of its own: the numbering is the handle function's. Off, the rows are
    unannotated.

    ``dimensions`` (the mind's dimension catalogue) puts each heard line's band
    name beside its stored value, ``[<kind>: <Band> <value>]``. Absent, graded
    declarations render as their bare kind, as before.
    """
    if not histories:
        return "No active conversation."

    from mind.cognitive_architecture.references import message_handle_positions

    handle_at = message_handle_positions(histories) if annotate_handles else {}

    from mind.cognitive_architecture.observations import render_appearance

    lines: list[str] = []
    for interaction_id in sorted(histories):
        lines.append(f"Conversation {interaction_id}:")
        for partner in (partners or {}).get(interaction_id, []):
            appears = render_appearance(partner.appearance)
            if appears:
                name = partner.display_name.strip() or partner.entity_id
                lines.append(f"  {name} appears {appears}.")
        for index, message in enumerate(histories[interaction_id]):
            speaker = message.speaker_name.strip() or message.speaker_id or "Unknown speaker"
            if message.speaker_id == entity_id:
                speaker = f"[YOU] {speaker}"
            timestamp = f"[t={message.timestamp}] " if message.timestamp is not None else ""
            handle = handle_at.get((interaction_id, index))
            timestamp = f"[{handle}] {timestamp}" if handle else timestamp
            markers = message.render_markers(dimensions)
            suffix = f" {markers}" if markers else ""
            lines.append(f"{timestamp}{speaker}: {message.message}{suffix}")
    return "\n".join(lines)


def format_interaction_status(observation: Observation | None) -> str:
    """Render the observation's authoritative interaction status for prompts.

    Grounds the LLM's "am I interacting?" belief in the current observation
    (current_interaction + activity_state), so a stale working-memory belief
    can be corrected each cycle rather than driving the NPC-688 desync loop.
    A single-source-of-truth rendering: every prompt surface that states the
    interaction status goes through here.

    Defaults to "NOT currently in any interaction" when status is absent or
    partial — a missing field never reads as "interacting".

    The name comes from ``StatusObservation.interaction_display_name()``, the
    one canonical reader of that wire key. Reading the dict directly here is
    what made this line render the literal word "interaction" for every
    interaction the NPC ever had (NPC-1278).
    """
    if observation is not None and observation.is_interacting():
        interaction_name = observation.status.interaction_display_name()
        return (
            f"You ARE currently in an interaction ({interaction_name}). "
            "Interaction-participation actions are valid."
        )
    return (
        "You are NOT currently in any interaction. Do not attempt to act in or "
        "continue an interaction; any belief that you are mid-interaction is stale."
    )


def format_substrate_goal(goal: GoalObservation | None) -> str:
    """Render the substrate's active goal as an advisory pull for prompts.

    The reflection prompt gives the pull its own dedicated section (with a
    standing advisory on how to weigh it) rather than leaving it buried inside
    ``observation_text``; the observation's own "Subconscious pull" line is the
    same datum echoed, and the prompt says so.

    Returns a sentinel string when no goal is present. This is mandatory, not
    defensive: LangChain PromptTemplate raises at format time on any declared
    variable that is missing, and in the reflection node that exception would
    burn every retry before the salvage fallback caught it. A None-returning
    helper would turn "this NPC has no active goal" into "this NPC never acts".

    Urgency is rendered as the raw simulation value rather than a percentage —
    the percent-of-maximum conversion belongs to the simulation tier, and
    re-deriving it here would fork the display scale.
    """
    if goal is None or goal.active_goal is None:
        return "Nothing in particular; your drives have not settled on a pull right now."

    active = goal.active_goal
    return f"Toward: {active.label} {active.urgency_clause()}."


def format_goal_options(goal: GoalObservation | None) -> str:
    """Render the substrate's evaluated option menu for prompts.

    The Subconscious Pull section is the substrate's settled direction; this is
    the menu it weighed to get there — the same pool, scores included, that the
    reflex tier's softmax samples from. Options are rendered in the wire's
    score-descending order, one headline line per option plus one line per step
    (steps carry the goal each serves, so a multi-goal plan reads as a chain).
    A step that would leave held commitments is followed by one line per
    commitment term (what she leaves, its factor and loss share) and, when
    known, a line for the minutes it takes her away. A ``Commitments:`` block
    from ``format_commitments`` closes the text when she holds any.

    Written against the contract's GENERAL plan shape: multiple segments and
    steps per option render as successive step lines, even though the tier-0
    sim sends exactly one of each.

    Returns a sentinel string when there is no menu, for the same
    PromptTemplate-raises-on-missing-variable reason as
    ``format_substrate_goal``. Scores stay raw simulation values throughout —
    the percent conversion is owned by the simulation tier.
    """
    commitments = format_commitments(goal)
    if goal is None or not goal.options:
        sentinel = "No evaluated options this cycle."
        return f"{sentinel}\n{commitments}" if commitments else sentinel

    shown = len(goal.options)
    header = f"{shown} of {goal.option_total} evaluated options, best-scored first"
    if goal.urgency_max is not None:
        header += f" (urgency scale runs 0 to {goal.urgency_max:g})"
    lines = [header + ":"]

    for option in goal.options:
        lines.append(f"Option {option.option_id}: {option.description} (score: {option.score:.2f})")
        for segment in option.segments:
            for step in segment.steps:
                params = ", ".join(f"{k}={v}" for k, v in step.action.parameters.items())
                action_text = f"{step.action.name}({params})" if params else step.action.name
                if step.factors is None:
                    # Projected: what the chain does after step 0, not priced separately.
                    lines.append(f"  - then (projected): {action_text}")
                    continue
                # Each shown only when it moves the score, so identity-factor prompts are unchanged.
                extras = "".join(
                    f"{label} {value:.2f}, "
                    for label, value in (
                        ("hope", step.factors.hope),
                        ("time discount", step.factors.time_discount),
                        ("sunk progress", step.factors.sunk_progress),
                        ("commitment", step.factors.commitment),
                    )
                    if value != 1.0
                )
                lines.append(
                    f"  - serves '{segment.goal_label}': {action_text} "
                    f"[utility {step.factors.utility:.2f}, "
                    f"habituation {step.factors.responsiveness:.2f}, "
                    f"{extras}"
                    f"step score {step.step_score:.2f}]"
                )
                for term in step.commitment_terms or []:
                    lines.append(
                        f"    leaving {term.interaction_name} at {term.entity_id} "
                        f"(factor {term.factor:.2f}, loses {term.loss_share:.0%} of its stake)"
                    )
                if step.away_minutes is not None:
                    lines.append(f"    takes you away for {step.away_minutes:g} min")

    if goal.option_total > shown:
        lines.append(
            f"({goal.option_total - shown} lower-scoring options exist but are not shown.)"
        )
    if commitments:
        lines.append(commitments)
    return "\n".join(lines)


def format_commitments(goal: GoalObservation | None) -> str:
    """Render the steps the NPC is holding or has set aside, or "" when none.

    ``due_in_minutes``, ``spoils_in_minutes`` and ``lost_in_minutes`` are game
    minutes from the moment the observation was built, never negative (a
    minute that has passed reads 0). They are the NPC's belief: out of sight
    they are counted down from what she last saw, so they can be wrong. The
    spoil and loss clauses appear only when the step declares a keep.
    """
    if goal is None or not goal.commitments:
        return ""
    lines = ["Commitments:"]
    for commitment in goal.commitments:
        line = (
            f"  - {commitment.interaction_name} at {commitment.entity_id} "
            f"({commitment.state}): due in {commitment.due_in_minutes:g} min"
        )
        if commitment.spoils_in_minutes is not None:
            line += f", spoils in {commitment.spoils_in_minutes:g} min"
        if commitment.lost_in_minutes is not None:
            line += f", lost in {commitment.lost_in_minutes:g} min"
        lines.append(line)
    return "\n".join(lines)


# Wits at or above this renders no terseness instruction.
WITS_FRESH_THRESHOLD = 60.0
WITS_EXHAUSTED_THRESHOLD = 40.0
WITS_DEPLETED_THRESHOLD = 20.0


def format_terseness_instruction(wits: float | None) -> str:
    """Render the response-length instruction for the NPC's cognitive energy.

    Returns "" for a fresh or unknown mind (``wits`` is None, NaN, or at or above
    ``WITS_FRESH_THRESHOLD``), so a caller that interpolates the result renders
    byte-identical output for those cases. Otherwise the return value carries its
    own section header. Out-of-range readings clamp to the nearest band: a
    negative value is the most strained band, a value above 100 is fresh.
    """
    if wits is None or wits != wits or wits >= WITS_FRESH_THRESHOLD:
        return ""
    if wits >= WITS_EXHAUSTED_THRESHOLD:
        text = "You're getting mentally tired. Keep responses to 1-2 sentences."
    elif wits >= WITS_DEPLETED_THRESHOLD:
        text = "You're mentally exhausted. Respond in short phrases only."
    else:
        text = "You can barely think. One-word or very brief responses only."
    return f"### Mental Fatigue\n{text}"
