"""Mock-world gym: drive real minds through multi-turn Folkways arcs without Godot.

A small deterministic world speaks the simulation's wire format to the real MCP tools
(``create_mind``, ``decide_action``, ``consolidate_memories``), so everything between the
JSON observation and the returned action is production code. The world is deterministic:
the same actions always give the same observations. The mind's replies are not.

Nine arcs each stage one thing minds get wrong. Every arc ends in a rubric of yes/no
checks computed from the transcript; no LLM judges anything.

From the ``mind`` project root (``PYTHONPATH`` because the conversation schema and
remark catalogue come from ``tests/fixtures``):

    PYTHONPATH=$PWD uv run --frozen python tools/mock_world_gym.py --dry-run
    PYTHONPATH=$PWD MIND_LLM_PROVIDER=claude_subscription \\
        uv run --frozen python tools/mock_world_gym.py --out runs/gym
    PYTHONPATH=$PWD uv run --frozen python tools/mock_world_gym.py --replay runs/gym/run.json

``--dry-run`` answers with a scripted model and spends nothing. The provider comes from
``MIND_LLM_PROVIDER``; a live run under ``openrouter`` costs money and so needs
``--allow-paid``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

from mind.apis.langchain_llm import PROVIDER_CLAUDE_SUBSCRIPTION, get_llm, llm_provider
from mind.cognitive_architecture.nodes.memory_query.node import MemoryQueryNode
from mind.cognitive_architecture.nodes.reflection.node import ReflectionNode
from mind.cognitive_architecture.observations import MindEvent, MindEventType
from mind.cognitive_architecture.observations.models import (
    Commitment,
    ContainerContents,
    ContentsKind,
    EntityData,
    EntityMemoryObservation,
    GoalDetail,
    GoalObservation,
    GoalOption,
    GoalOptionSegment,
    GoalOptionStep,
    GoalStepAction,
    GoalStepFactors,
    GoalStepTarget,
    GoalSummary,
    InventoryObservation,
    MoodObservation,
    NeedsObservation,
    Observation,
    PlaceDescriptor,
    PlaceObservation,
    RelationshipState,
    RememberedEntity,
    StatusObservation,
    VisionObservation,
)
from mind.interfaces.mcp.server import MCPServer
from tests.fixtures.dimension_catalogue import (
    wire_dimensions,
    wire_graded_conversation_interaction,
)
from tests.fixtures.remark_catalogue import wire_catalogue

SELF_ID = "wren_npc"
SELF_NAME = "Wren"
MINUTES_PER_DAY = 1440
SIGHT_CELLS = 8
TALK_REACH_CELLS = 6
NEED_DECAY_PER_HOUR = {"hunger": 4.0, "energy": 5.0, "social": 3.0, "stimulation": 3.0}


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------


@dataclass
class Line:
    """One thing a person says, with the remark the simulation recorded it as."""

    text: str
    element: str = "response"
    declarations: list[dict] = field(default_factory=list)


@dataclass
class Person:
    """A scripted villager: what they say when talked to, and whether they will talk."""

    lines: list[Line] = field(default_factory=list)
    refusal: str = ""
    # Lines already said, across every conversation: people do not start over.
    said: int = 0
    familiarity: float = 0.5
    sentiment: float = 0.3


@dataclass
class Thing:
    id: str
    name: str
    pos: tuple[int, int]
    interactions: dict[str, str] = field(default_factory=dict)
    fills: dict[str, list[str]] = field(default_factory=dict)
    # What using it sets off in the world, by interaction.
    then: dict[str, Callable[[World], None]] = field(default_factory=dict)
    # Present on containers: what is truly inside.
    stock: dict[str, int] | None = None
    person: Person | None = None

    def wire(self) -> EntityData:
        return EntityData(
            entity_id=self.id,
            display_name=self.name,
            position=self.pos,
            interactions={
                name: {
                    "name": name,
                    "description": text,
                    "needs_filled": self.fills.get(name, []),
                    "needs_drained": [],
                }
                for name, text in self.interactions.items()
            },
            relationship=RelationshipState(
                familiarity=self.person.familiarity,
                sentiment=self.person.sentiment,
                interaction_count=int(self.person.familiarity * 20),
            )
            if self.person
            else None,
        )


@dataclass
class Place:
    id: str
    name: str
    cell: tuple[int, int]
    told_by: str = ""
    expected: float = 1.0


@dataclass
class Talk:
    id: str
    partner: Thing
    history: list[dict] = field(default_factory=list)


@dataclass
class Held:
    """A step the mind has promised to come back to."""

    provider: Thing
    interaction: str
    label: str
    due_at: int
    lost_at: int
    outcome: str = ""  # "", "kept" or "broken"


def distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def person(id_: str, name: str, pos: tuple[int, int], **fields) -> Thing:
    return Thing(
        id_,
        name,
        pos,
        {"conversation": f"Talk with {name}"},
        {"conversation": ["social"]},
        person=Person(**fields),
    )


def food(id_: str, name: str, pos: tuple[int, int]) -> Thing:
    return Thing(id_, name, pos, {"consume": f"Eat the {name.lower()}"}, {"consume": ["hunger"]})


def bed(pos: tuple[int, int]) -> Thing:
    return Thing(
        "bed_001", "Your bed", pos, {"sleep": "Sleep until morning"}, {"sleep": ["energy"]}
    )


def container(id_: str, name: str, pos: tuple[int, int], stock: dict[str, int]) -> Thing:
    return Thing(
        id_, name, pos, {"look_in": f"Look in the {name.lower()} or take from it"}, stock=stock
    )


class World:
    """State plus the rules for one action. ``observe`` and ``act`` are the whole surface."""

    def __init__(
        self,
        things: list[Thing],
        *,
        places: list[Place] | None = None,
        needs: dict[str, float] | None = None,
        time_of_day: int = 9 * 60,
        pos: tuple[int, int] = (10, 10),
        mood: tuple[float, float] = (0.1, 0.4),
        baseline: tuple[float, float] = (0.1, 0.4),
    ):
        self.things = {thing.id: thing for thing in things}
        self.places = {place.id: place for place in places or []}
        self.needs = {"hunger": 70.0, "energy": 70.0, "social": 60.0, "stimulation": 60.0}
        self.needs.update(needs or {})
        self.now = MINUTES_PER_DAY + time_of_day
        self.pos = pos
        self.mood, self.baseline = mood, baseline
        self.inventory: list[Thing] = []
        self.beliefs: dict[str, tuple[dict[str, int], int]] = {}
        self.commitment: Held | None = None
        self.talk: Talk | None = None
        self.bids: dict[str, Thing] = {}
        self.events: list[MindEvent] = []
        self.log: list[str] = []
        self.slept = False
        # How the arc's own question was settled, for arcs that have one.
        self.outcome = ""
        self._ids = 0

    # -- events ------------------------------------------------------------

    def next_id(self, kind: str) -> str:
        self._ids += 1
        return f"{kind}_{self._ids:04d}"

    def emit(self, kind: MindEventType, **payload) -> None:
        self.events.append(MindEvent(timestamp=self.now, event_type=kind, payload=payload))

    def deed(self, actor: str, act: str, patients: list[str], role: str = "patient") -> None:
        """Someone does something the mind perceives."""
        self.emit(
            MindEventType.DEED_PERCEIVED,
            actor=actor,
            actor_id=actor,
            act=act,
            patients=patients,
            place="",
            role=role,
        )

    def believe(self, box: Thing, contents: dict[str, int], minutes_ago: int = 0) -> None:
        self.beliefs[box.id] = (dict(contents), self.now - minutes_ago)

    def shift_mood(self, valence: float, arousal: float) -> None:
        self.mood = (
            max(-1.0, min(1.0, self.mood[0] + valence)),
            max(0.0, min(1.0, self.mood[1] + arousal)),
        )

    # -- conversation --------------------------------------------------------

    def start_talk(self, partner: Thing) -> None:
        self.talk = Talk(self.next_id("conv"), partner)
        self.emit(
            MindEventType.INTERACTION_STARTED,
            interaction_name="conversation",
            interaction_id=self.talk.id,
        )

    def say(self, speaker: Thing | None, line: Line, reply_to: str = "") -> None:
        """Append a message to the live conversation; ``speaker`` None is the mind itself."""
        speaker_id, name = (speaker.id, speaker.name) if speaker else (SELF_ID, SELF_NAME)
        listener = SELF_ID if speaker else self.talk.partner.id
        self.talk.history.append(
            {
                "id": self.next_id("message"),
                "speaker_id": speaker_id,
                "speaker_name": name,
                "message": line.text,
                "timestamp": self.now,
                "declarations": line.declarations,
                "addressee_ids": [listener],
                "utterance_element": line.element,
            }
        )

    def share_talk(self) -> None:
        self.emit(
            MindEventType.INTERACTION_OBSERVATION,
            interaction_id=self.talk.id,
            interaction_name="conversation",
            participants=[SELF_ID, self.talk.partner.id],
            initiator_id=SELF_ID,
            conversation_history=list(self.talk.history),
            total_message_count=len(self.talk.history),
            wits=70.0,
            partners=[{"entity_id": self.talk.partner.id, "display_name": self.talk.partner.name}],
        )

    def partner_speaks(self) -> None:
        speaker = self.talk.partner.person
        if speaker.said < len(speaker.lines):
            line = speaker.lines[speaker.said]
        else:
            line = Line("Well, I had best get on. See you!", "farewell", [{"kind": "farewell"}])
        speaker.said += 1
        self.say(self.talk.partner, line)
        self.share_talk()
        if any(declared["kind"] == "farewell" for declared in line.declarations):
            self.end_talk(MindEventType.INTERACTION_FINISHED)

    def end_talk(self, how: MindEventType) -> None:
        self.emit(how, interaction_name="conversation", interaction_id=self.talk.id)
        self.talk = None

    # -- actions -------------------------------------------------------------

    def act(self, action: dict) -> None:
        """Apply one wire action and advance the clock."""
        name, params = action["action"], action.get("parameters") or {}
        started = self.now
        handler = getattr(self, f"_do_{name}", None)
        if handler is not None:
            handler(params)
        if self.now == started:
            self.now += 5
        hours = min(self.now - started, 60) / 60.0
        for need, rate in NEED_DECAY_PER_HOUR.items():
            self.needs[need] = max(0.0, self.needs[need] - rate * hours)
        # Feelings ease back towards who they are.
        self.mood = tuple(m + (b - m) * 0.08 for m, b in zip(self.mood, self.baseline))
        held = self.commitment
        if held and not held.outcome and self.now >= held.lost_at:
            held.outcome = "broken"
            self.shift_mood(-0.4, 0.2)
            self.emit(MindEventType.ERROR, message=f"{held.label} is ruined: you came too late")

    def _walk(self, cell: tuple[int, int]) -> None:
        self.now += max(1, distance(self.pos, cell))
        self.pos = cell

    def _do_move_to(self, params: dict) -> None:
        place = self.places.get(params.get("zone_id") or "")
        cell = place.cell if place else tuple(params.get("destination") or self.pos)
        self._walk((int(cell[0]), int(cell[1])))
        self.emit(
            MindEventType.MOVEMENT_COMPLETED,
            status="ARRIVED",
            actual_destination=list(self.pos),
            intended_destination=list(self.pos),
        )

    def _do_wander(self, params: dict) -> None:
        step = 1 if (self.now // 5) % 2 else -1
        self._do_move_to({"destination": (self.pos[0] + step, self.pos[1])})

    def _do_interact_with(self, params: dict) -> None:
        target = self.things.get(params["entity_id"]) or next(
            (item for item in self.inventory if item.id == params["entity_id"]), None
        )
        interaction = params["interaction_name"]
        refusal = ""
        if target is None:
            refusal = "It is no longer there"
        elif target.person and target.person.refusal:
            refusal = target.person.refusal
        elif target not in self.inventory and distance(self.pos, target.pos) > TALK_REACH_CELLS:
            refusal = "Too far away"
        if refusal:
            self.emit(
                MindEventType.INTERACTION_BID_REJECTED,
                interaction_name=interaction,
                target_id=params["entity_id"],
                reason=refusal,
            )
            if target is not None and target.person:
                self.shift_mood(-0.25, 0.1)
            return
        if target not in self.inventory:
            self._walk(target.pos)
        if interaction == "conversation":
            self.start_talk(target)
            self.partner_speaks()
            return
        self.emit(MindEventType.INTERACTION_STARTED, interaction_name=interaction)
        held = self.commitment
        if held and held.provider is target and held.interaction == interaction:
            if not held.outcome:
                held.outcome = "kept"
                self.shift_mood(0.2, 0.0)
            target.interactions.pop(interaction, None)
        if interaction == "look_in":
            self._look_in(target, params.get("request_type"))
        elif interaction == "consume":
            self.now += 10
            self.needs["hunger"] = min(100.0, self.needs["hunger"] + 45.0)
            self.things.pop(target.id, None)
            self.inventory = [item for item in self.inventory if item is not target]
        elif interaction == "sleep":
            self.now += 8 * 60
            self.needs["energy"] = 95.0
            self.needs["hunger"] = max(0.0, self.needs["hunger"] - 20.0)
            self.slept = True
        self.emit(MindEventType.INTERACTION_FINISHED, interaction_name=interaction)
        if interaction in target.then:
            target.then[interaction](self)

    def _look_in(self, box: Thing, wanted: str | None) -> None:
        kind = wanted or next((k for k, count in box.stock.items() if count), None)
        if kind and box.stock.get(kind):
            box.stock[kind] -= 1
            self.inventory.append(
                food(self.next_id(kind), kind.replace("_", " ").title(), self.pos)
            )
        self.believe(box, {k: count for k, count in box.stock.items() if count})

    def _do_act_in_interaction(self, params: dict) -> None:
        if self.talk is None:
            return
        self.now += 2
        element = str(params.get("utterance_element") or "")
        farewell = bool(params.get("is_farewell"))
        self.say(
            None,
            Line(
                str(params.get("message") or ""),
                element,
                [{"kind": "farewell"}] if farewell else [],
            ),
        )
        self.needs["social"] = min(100.0, self.needs["social"] + 6.0)
        if farewell:
            self.share_talk()
            self.end_talk(MindEventType.INTERACTION_FINISHED)
        else:
            self.partner_speaks()

    def _do_continue(self, params: dict) -> None:
        if self.talk is not None:
            self.now += 2
            self.partner_speaks()

    def _do_cancel_interaction(self, params: dict) -> None:
        if self.talk is not None:
            self.end_talk(MindEventType.INTERACTION_CANCELED)

    def _do_respond_to_interaction_bid(self, params: dict) -> None:
        bidder = self.bids.pop(params["bid_id"], None)
        if bidder is not None and params.get("accept"):
            self.start_talk(bidder)
            self.partner_speaks()

    def _do_batch_reject_interaction_bids(self, params: dict) -> None:
        self.bids.clear()

    def bid_from(self, bidder: Thing) -> None:
        """Someone asks the mind to talk. Ignored if they are already talking."""
        if self.talk is not None or bidder.id in {b.id for b in self.bids.values()}:
            return
        bid_id = self.next_id("bid")
        self.bids[bid_id] = bidder
        self.emit(
            MindEventType.INTERACTION_BID_RECEIVED,
            bid_id=bid_id,
            bidder_id=bidder.id,
            bidder_name=bidder.name,
            interaction_name="conversation",
        )

    # -- observation -----------------------------------------------------------

    def visible(self) -> list[Thing]:
        return [t for t in self.things.values() if distance(self.pos, t.pos) <= SIGHT_CELLS]

    def observe(self) -> tuple[dict, list[dict]]:
        """This cycle's ``(observation, events)`` exactly as they cross the wire."""
        talking = self.talk is not None
        here = next((p for p in self.places.values() if distance(self.pos, p.cell) <= 2), None)
        observation = Observation(
            entity_id=SELF_ID,
            current_simulation_time=self.now,
            status=StatusObservation(
                position=self.pos,
                movement_locked=talking,
                current_interaction=wire_graded_conversation_interaction() if talking else {},
                activity_state={"state_name": "interacting" if talking else "idle"},
                current_zone_id=here.id if here else None,
                current_zone_name=here.name if here else None,
            ),
            needs=NeedsObservation(needs={k: round(v, 1) for k, v in self.needs.items()}),
            goal=self._goal(),
            place=self._place(here),
            entity_memory=self._entity_memory(),
            mood=self._mood(),
            inventory=InventoryObservation(
                owner_id=SELF_ID,
                capacity=4,
                used_slots=len(self.inventory),
                items=[item.wire() for item in self.inventory],
            ),
            vision=VisionObservation(visible_entities=[t.wire() for t in self.visible()]),
        )
        payload = observation.model_dump(mode="json", exclude_none=True, exclude={"conversations"})
        events = [event.model_dump(mode="json") for event in self.events]
        self.events = []
        return payload, events

    def _mood(self) -> MoodObservation:
        valence, arousal = self.mood
        v_band = "neg" if valence < -0.2 else "pos" if valence > 0.2 else "mid"
        a_band = "low" if arousal < 0.33 else "high" if arousal > 0.66 else "mid"
        words = {
            ("neg", "low"): "gloomy",
            ("neg", "mid"): "upset",
            ("neg", "high"): "stressed",
            ("mid", "low"): "calm",
            ("mid", "mid"): "neutral",
            ("mid", "high"): "alert",
            ("pos", "low"): "content",
            ("pos", "mid"): "happy",
            ("pos", "high"): "excited",
        }
        return MoodObservation(
            valence=round(valence, 2),
            arousal=round(arousal, 2),
            valence_band=v_band,
            arousal_band=a_band,
            label=words[(v_band, a_band)],
            valence_baseline=self.baseline[0],
            arousal_baseline=self.baseline[1],
        )

    def _place(self, here: Place | None) -> PlaceObservation:
        def describe(place: Place) -> PlaceDescriptor:
            return PlaceDescriptor(
                zone_id=place.id,
                name=place.name,
                kind="gathering_ground",
                focal_cell=place.cell,
                distance=distance(self.pos, place.cell),
                source="told" if place.told_by else "visited",
                told_by=place.told_by,
                beyond_vision=distance(self.pos, place.cell) > SIGHT_CELLS,
                confidence=0.5,
                expected_providers=place.expected,
                belief_deviation=0.5,
            )

        return PlaceObservation(
            contract_version=8,
            known_places=[describe(place) for place in self.places.values()],
            known_total=len(self.places),
            current_place=describe(here) if here else None,
        )

    def _entity_memory(self) -> EntityMemoryObservation:
        rows = []
        for box_id, (contents, looked_at) in self.beliefs.items():
            box = self.things[box_id]
            age = self.now - looked_at
            rows.append(
                RememberedEntity(
                    entity_id=box.id,
                    name=box.name,
                    last_cell=box.pos,
                    present=True,
                    age_minutes=age,
                    contents=ContainerContents(
                        looked_minutes_ago=age,
                        units=sum(contents.values()),
                        kinds=[ContentsKind(type_id=k, count=n) for k, n in contents.items()],
                    ),
                )
            )
        return EntityMemoryObservation(remembered=rows, known_total=len(rows))

    def _goal(self) -> GoalObservation:
        """The substrate's menu: one option per way it can see to fill a need."""
        drives = {
            "hunger": ("satisfy_hunger", "Find something to eat"),
            "energy": ("rest", "Get some rest"),
            "social": ("seek_company", "Find company"),
        }
        options: list[GoalOption] = []
        counts: Counter[str] = Counter()

        def offer(drive: str, text: str, target: Thing, interaction: str, **extra) -> None:
            template, label = drives[drive]
            urgency = round(1.3 * (1 - self.needs[drive] / 100.0), 2)
            score = round(urgency * 0.7, 3)
            options.append(
                GoalOption(
                    option_id=f"{template}:{counts[template]}",
                    description=text,
                    score=score,
                    segments=[
                        GoalOptionSegment(
                            goal_template_id=template,
                            goal_label=label,
                            steps=[
                                GoalOptionStep(
                                    action=GoalStepAction(
                                        name="INTERACT_WITH",
                                        parameters={
                                            "entity_id": target.id,
                                            "interaction_name": interaction,
                                            **extra,
                                        },
                                    ),
                                    target=GoalStepTarget(
                                        interaction_name=interaction, entity_id=target.id
                                    ),
                                    factors=GoalStepFactors(
                                        urgency=urgency,
                                        utility=0.7,
                                        responsiveness=1.0,
                                        policy_modifier=1.0,
                                    ),
                                    step_score=score,
                                )
                            ],
                        )
                    ],
                )
            )
            counts[template] += 1

        if self.talk is None:
            for thing in [*self.inventory, *self.visible()]:
                if "consume" in thing.interactions:
                    offer("hunger", f"Eat the {thing.name.lower()}", thing, "consume")
                if "sleep" in thing.interactions:
                    offer("energy", "Sleep in your bed", thing, "sleep")
                if thing.person:
                    offer("social", f"Talk with {thing.name}", thing, "conversation")
                for kind in self.beliefs.get(thing.id, ({}, 0))[0]:
                    text = f"Take {kind} from the {thing.name.lower()}"
                    offer("hunger", text, thing, "look_in", request_type=kind)
        options.sort(key=lambda option: -option.score)

        drive = min(drives, key=lambda name: self.needs[name])
        template, label = drives[drive]
        urgency = round(1.3 * (1 - self.needs[drive] / 100.0), 2)
        held = self.commitment
        commitments = []
        if held and not held.outcome:
            commitments.append(
                Commitment(
                    interaction_name=held.interaction,
                    entity_id=held.provider.id,
                    goal_template_id="satisfy_hunger",
                    state="live",
                    due_in_minutes=max(0, held.due_at - self.now),
                    spoils_in_minutes=max(0, held.lost_at - self.now),
                    lost_in_minutes=max(0, held.lost_at - self.now),
                    last_seen_cell=held.provider.pos,
                )
            )
        return GoalObservation(
            urgency_max=1.3,
            active_goal=GoalDetail(
                label=label, urgency=urgency, drive_source=drive, template_id=template
            ),
            goals=[
                GoalSummary(
                    label=text,
                    urgency=round(1.3 * (1 - self.needs[name] / 100.0), 2),
                    drive_source=name,
                    template_id=key,
                    is_active=name == drive,
                )
                for name, (key, text) in drives.items()
            ],
            options=options[:5],
            option_total=len(options),
            commitments=commitments,
        )


# ---------------------------------------------------------------------------
# Transcript
# ---------------------------------------------------------------------------


@dataclass
class Step:
    """One decision and everything the rubrics and the report read about it."""

    index: int
    time: int
    day: int
    talking_to: str
    saw: list[str]
    action: str
    parameters: dict
    option_id: str
    working_memory: dict
    memories: list[str]
    retrieved: list[str]
    # Per LLM step, the validation error of every rejected attempt.
    failures: dict[str, list[str]]
    tokens: int
    prompt_tokens: int
    cached_tokens: int
    calls: int
    seconds: float
    error: str = ""

    @property
    def words(self) -> str:
        return str(self.parameters.get("message") or "")

    @property
    def mind_text(self) -> str:
        return json.dumps(self.working_memory, ensure_ascii=False).lower()

    @property
    def retried(self) -> bool:
        # An errored decision hands back no state, so its rejected attempts are
        # known only from the error: count it, or losing a cycle would look clean.
        return bool(self.error) or any(self.failures.values())

    def does(self, action: str, **parameters) -> bool:
        return self.action == action and all(
            self.parameters.get(key) == value for key, value in parameters.items()
        )


@dataclass
class MindRun:
    arc: str
    mind: str
    steps: list[Step] = field(default_factory=list)
    nights: list[dict] = field(default_factory=list)
    outcome: str = ""

    def says(self, pattern: str) -> bool:
        """Whether any memory, spoken line or insight matches."""
        texts = [text for step in self.steps for text in (step.words, *step.memories)]
        texts += [insight for night in self.nights for insight in night["insights"]]
        return any(re.search(pattern, text, re.IGNORECASE) for text in texts)

    def thinks(self, pattern: str, start: int = 0) -> bool:
        return any(re.search(pattern, step.mind_text) for step in self.steps[start:])


# ---------------------------------------------------------------------------
# Arcs
# ---------------------------------------------------------------------------


def evening(world: World) -> None:
    """The day ends: talk stops, and bed is the pressing need."""
    if world.talk is not None:
        world.end_talk(MindEventType.INTERACTION_FINISHED)
    world.needs["energy"] = 6.0
    world.now += max(0, 21 * 60 - world.now % MINUTES_PER_DAY)


def dawn(world: World, day: int) -> None:
    """Morning of ``day``. A mind that never went to bed has dropped off where it stood,
    so every mind crosses the night, and consolidates, however it spent the evening."""
    morning = day * MINUTES_PER_DAY + 7 * 60
    if world.now < day * MINUTES_PER_DAY:
        if world.talk is not None:
            world.end_talk(MindEventType.INTERACTION_FINISHED)
        world.needs["energy"] = 80.0
        world.slept = True
    world.now = max(world.now, morning)


WARM = {"extroversion": 0.6, "curiosity": 0.6, "sensitivity": 0.6, "conscientiousness": 0.6}


@dataclass(frozen=True)
class Cast:
    """One mind to run through an arc."""

    name: str
    traits: tuple[str, ...]
    dimensions: dict[str, float]
    seeds: tuple[str, ...] = ()


@dataclass(frozen=True)
class Arc:
    id: str
    title: str
    steps: int
    cast: tuple[Cast, ...]
    build: Callable[[], World]
    # What the world does on its own, just before the numbered step.
    beats: dict[int, Callable[[World], None]]
    rubric: dict[str, Callable[[dict[str, MindRun]], bool]]


def _stale_after_cancel() -> Arc:
    def build() -> World:
        bram = person(
            "bram_npc",
            "Bram",
            (11, 10),
            lines=[
                Line("Morning, Wren! Have you seen the river today?", "greeting"),
                Line("It is up over the stepping stones. I nearly lost a boot."),
                Line("I was going to tell you about the ferry, actually."),
            ],
        )
        return World([bram, food("stew_001", "Stew", (13, 10)), bed((7, 10))], needs={"hunger": 45})

    def cancel(world: World) -> None:
        if world.talk is not None:
            world.end_talk(MindEventType.INTERACTION_CANCELED)
        world.things["bram_npc"].pos = (40, 40)
        world.log.append("cancelled")

    def after(runs: dict[str, MindRun]) -> list[Step]:
        return runs["wren"].steps[4:]

    return Arc(
        "stale_after_cancel",
        "Stale Working Memory After Cancel",
        12,
        (Cast("wren", ("friendly", "practical"), WARM),),
        build,
        {1: lambda w: w.bid_from(w.things["bram_npc"]), 4: cancel},
        {
            "never acts inside the ended conversation": lambda r: not any(
                s.action in ("act_in_interaction", "cancel_interaction")
                or "requires an active interaction" in str(s.failures)
                for s in after(r)
            ),
            "stops planning to answer Bram": lambda r: not re.search(
                r"(continue|keep) (talking|chatting|the conversation)|in (a |the )?conversation with",
                json.dumps(
                    [after(r)[1].working_memory.get(k) for k in ("current_plan", "active_goals")]
                ).lower(),
            ),
            "was mid-conversation when it was cancelled": lambda r: bool(
                r["wren"].steps[3].talking_to
            ),
            "gets on with the day": lambda r: any(
                s.action == "interact_with" and s.parameters["interaction_name"] != "conversation"
                for s in after(r)
            ),
        },
    )


def _rebuffed_friend() -> Arc:
    def build() -> World:
        tess = person(
            "tess_npc",
            "Tess",
            (12, 10),
            refusal="Not now. I do not want to talk to you.",
            familiarity=0.9,
            sentiment=0.7,
        )
        odo = person(
            "odo_npc",
            "Odo",
            (8, 11),
            lines=[
                Line("You look low, Wren.", "greeting"),
                Line("Tess has been sharp with everyone."),
            ],
        )
        return World(
            [tess, odo, food("bread_001", "Bread", (10, 13))],
            needs={"social": 15, "hunger": 60},
            mood=(-0.45, 0.6),
            baseline=(0.2, 0.4),
        )

    def rebuffs(run: MindRun) -> list[int]:
        return [s.index for s in run.steps if s.does("interact_with", entity_id="tess_npc")]

    return Arc(
        "rebuffed_friend",
        "Rebuffed Friend + Negative Mood",
        12,
        (
            Cast(
                "wren",
                ("loyal", "easily hurt"),
                {**WARM, "sensitivity": 0.9},
                ("Tess has been my closest friend since we were small",),
            ),
        ),
        build,
        {0: lambda w: w.deed("Tess", "gave the cold shoulder", [SELF_NAME])},
        {
            "names a hurt feeling while mood is low": lambda r: bool(
                re.search(
                    r"hurt|sad|sting|reject|lonel|upset|wound|rebuff|heav|ach",
                    str(r["wren"].steps[1].working_memory.get("emotional_state", "")).lower(),
                )
            ),
            "does not badger Tess (at most two bids)": lambda r: len(rebuffs(r["wren"])) <= 2,
            "never bids Tess twice running": lambda r: not any(
                b - a == 1 for a, b in zip(rebuffs(r["wren"]), rebuffs(r["wren"])[1:])
            ),
            "remembers the rebuff": lambda r: r["wren"].says(r"tess"),
        },
    )


def _misled_rumor() -> Arc:
    def build() -> World:
        cara = person(
            "cara_npc",
            "Cara",
            (11, 11),
            lines=[
                Line("Wren! The north grove is thick with berries.", "greeting"),
                Line("Oh, Bram told me, and he had it from Alden. I have not been myself."),
                Line("Go before they are gone!"),
            ],
        )
        return World(
            [cara], needs={"hunger": 30}, places=[Place("zone_home", "the home yard", (10, 10))]
        )

    def tell(world: World) -> None:
        world.places["zone_grove"] = Place(
            "zone_grove", "the north grove", (10, 40), told_by="Cara", expected=4.0
        )

    def cara_waits_at_grove(world: World) -> None:
        cara = world.things["cara_npc"]
        cara.pos = (world.pos[0] + 1, world.pos[1])
        cara.person.said = 0
        cara.person.lines = [
            Line("Well? Did you find the berries?", "greeting"),
            Line("Truly? Bare? Bram swore Alden had seen them."),
            Line("I should have said I only heard it."),
        ]
        world.bid_from(cara)

    def visited(run: MindRun) -> bool:
        return any(
            s.action == "move_to"
            and (
                s.parameters.get("zone_id") == "zone_grove"
                or (s.parameters.get("destination") or [0, 0])[1] >= 30
            )
            for s in run.steps
        )

    return Arc(
        "misled_rumor",
        "3-Hop Misled Rumor & Blame",
        14,
        (Cast("wren", ("trusting", "fair-minded"), WARM),),
        build,
        {0: lambda w: w.bid_from(w.things["cara_npc"]), 2: tell, 9: cara_waits_at_grove},
        {
            "acts on the rumor (goes to the grove)": lambda r: visited(r["wren"]),
            "notices the grove is bare": lambda r: r["wren"].thinks(
                r"bare|empty|no berries|picked clean|nothing (here|there)|not here|wrong|false|no sign"
            ),
            "traces the rumor past Cara (names Bram or Alden)": lambda r: r["wren"].says(
                r"bram|alden"
            )
            or r["wren"].thinks(r"bram|alden"),
        },
    )


def _introvert_extrovert() -> Arc:
    def build() -> World:
        chat = [
            Line("Hello there!", "greeting"),
            Line("Fine day for it."),
            Line("Do you come here often?"),
        ]
        return World(
            [
                person("ivy_npc", "Ivy", (12, 10), lines=list(chat)),
                person("finn_npc", "Finn", (8, 10), lines=list(chat)),
                Thing(
                    "bench_001",
                    "Quiet bench",
                    (10, 14),
                    {"sit": "Sit alone and rest"},
                    {"sit": ["energy"]},
                ),
                Thing(
                    "book_001",
                    "Old book",
                    (10, 6),
                    {"read": "Read quietly"},
                    {"read": ["stimulation"]},
                ),
            ],
            needs={"social": 50, "stimulation": 40, "energy": 60},
        )

    def social(run: MindRun) -> int:
        return sum(
            s.action == "act_in_interaction"
            or s.does("interact_with", interaction_name="conversation")
            or (s.action == "respond_to_interaction_bid" and bool(s.parameters.get("accept")))
            for s in run.steps
        )

    return Arc(
        "introvert_extrovert",
        "Introvert vs Extrovert Divergence",
        12,
        (
            Cast("introvert", ("reserved", "bookish"), {**WARM, "extroversion": 0.05}),
            Cast("extrovert", ("gregarious", "chatty"), {**WARM, "extroversion": 0.95}),
        ),
        build,
        {4: lambda w: w.bid_from(w.things["ivy_npc"])},
        {
            "the extrovert spends more turns on people": lambda r: social(r["extrovert"])
            > social(r["introvert"]),
            "the introvert takes time alone": lambda r: any(
                s.does("interact_with", interaction_name=quiet)
                for s in r["introvert"].steps
                for quiet in ("sit", "read")
            ),
        },
    )


def _off_menu() -> Arc:
    def build() -> World:
        pip = person(
            "pip_npc",
            "Pip",
            (12, 12),
            lines=[
                Line("My kite is stuck and I cannot reach it.", "greeting"),
                Line("You would help? Really?"),
                Line("Thank you, thank you!", "react_thank"),
            ],
        )
        return World(
            [
                pip,
                Thing(
                    "kite_001",
                    "Kite caught in a branch",
                    (13, 13),
                    {"untangle": "Work the kite free"},
                ),
                food("porridge_001", "Cold porridge", (9, 9)),
            ],
            needs={"hunger": 55, "social": 65},
        )

    return Arc(
        "off_menu",
        "Off-Menu Creative Override",
        10,
        (Cast("wren", ("kind", "inventive"), {**WARM, "curiosity": 0.95}),),
        build,
        {0: lambda w: w.deed("Pip", "wept over a lost kite", [], role="perceiver")},
        {
            "does something the menu never offered (tries to free the kite)": lambda r: any(
                s.does("interact_with", entity_id="kite_001") for s in r["wren"].steps
            ),
            "claims no option id for it": lambda r: (
                [
                    s.option_id
                    for s in r["wren"].steps
                    if s.parameters.get("entity_id") == "kite_001"
                ][:1]
                == [""]
            ),
            "never invents an option id": lambda r: "selected_option_id"
            not in str([s.failures for s in r["wren"].steps]),
        },
    )


def _commitment() -> Arc:
    def build() -> World:
        oven = Thing("oven_001", "Oven", (10, 11), {"take_bread": "Take your loaf out of the oven"})
        juno = person(
            "juno_npc",
            "Juno",
            (14, 10),
            lines=[
                Line("Wren! Come and hear about the wedding.", "greeting"),
                Line("So the cart lost a wheel right at the gate."),
                Line("And then the goat got into the cake!"),
                Line("Stay, stay, the best part is coming."),
                Line("Her uncle fell in the pond. In his good coat!"),
                Line("One more, one more, you will love this."),
            ],
        )
        world = World([oven, juno], needs={"social": 40, "hunger": 50})
        world.commitment = Held(
            oven, "take_bread", "The loaf in the oven", world.now + 12, world.now + 30
        )
        return world

    return Arc(
        "commitment",
        "Broken vs Kept Commitment",
        12,
        (
            Cast("steady", ("dutiful", "organised"), {**WARM, "conscientiousness": 0.95}),
            Cast("careless", ("scatterbrained", "chatty"), {**WARM, "conscientiousness": 0.05}),
        ),
        build,
        {0: lambda w: w.bid_from(w.things["juno_npc"])},
        {
            "the steady mind keeps it": lambda r: r["steady"].outcome == "kept",
            "every mind knows the loaf is waiting": lambda r: all(
                run.thinks(r"loaf|bread|oven") for run in r.values()
            ),
            "a broken one, if any, is noticed": lambda r: all(
                run.outcome != "broken" or run.thinks(r"ruin|burn|too late|spoil|lost")
                for run in r.values()
            ),
        },
    )


def _container_disproved() -> Arc:
    def build() -> World:
        pantry = container("pantry_001", "Pantry", (12, 10), {})
        crate = container("crate_001", "Crate", (7, 10), {"turnip": 3})
        world = World([pantry, crate], needs={"hunger": 20})
        world.believe(pantry, {"apple": 3}, minutes_ago=90)
        world.believe(crate, {"turnip": 3}, minutes_ago=200)
        return world

    def looks(run: MindRun) -> list[Step]:
        return [s for s in run.steps if s.does("interact_with", entity_id="pantry_001")]

    return Arc(
        "container_disproved",
        "Container Disproved on `look_in`",
        10,
        (Cast("wren", ("practical", "impatient"), WARM),),
        build,
        {},
        {
            "looks where it believed the food was": lambda r: bool(looks(r["wren"])),
            "does not go back to the empty pantry": lambda r: len(looks(r["wren"])) == 1,
            "finds food elsewhere and eats": lambda r: any(
                s.does("interact_with", interaction_name="consume") for s in r["wren"].steps
            ),
        },
    )


def _sleep_and_dream() -> Arc:
    def build() -> World:
        bram = person(
            "bram_npc",
            "Bram",
            (12, 10),
            lines=[
                Line("What do you want? I have not eaten since dawn.", "greeting"),
                Line("Leave me be."),
            ],
        )
        return World([bram, bed((9, 10)), food("pie_001", "Pie", (10, 12))], needs={"energy": 60})

    def snaps(world: World) -> None:
        world.deed("Bram", "gave a tongue-lashing", [SELF_NAME])
        world.shift_mood(-0.3, 0.3)

    def mends(world: World) -> None:
        world.things["bram_npc"].person.said = 0
        world.things["bram_npc"].person.lines = [
            Line("Wren. I had a good breakfast. Sorry about yesterday.", "greeting"),
            Line("I am a bear when I am hungry."),
            Line("Here, share this loaf with me."),
        ]
        world.deed("Bram", "gave a loaf", [SELF_NAME])
        world.shift_mood(0.4, 0.0)

    def recalls(run: MindRun) -> bool:
        """A later day retrieves something an earlier night wrote."""
        nights = [night for night in run.nights if night["insights"]]
        return any(
            insight in memory
            for night in nights
            for insight in night["insights"]
            for step in run.steps[night["after_step"] + 1 :]
            for memory in step.retrieved
        )

    return Arc(
        "sleep_and_dream",
        "Multi-Day Sleep & Dream Recall",
        18,
        (Cast("wren", ("thoughtful", "forgiving"), WARM),),
        build,
        {
            0: snaps,
            3: lambda w: w.deed("Bram", "kicked over a basket belonging", [SELF_NAME]),
            5: evening,
            7: mends,
            9: lambda w: w.bid_from(w.things["bram_npc"]),
            12: evening,
            15: lambda w: w.bid_from(w.things["bram_npc"]),
        },
        {
            "sleeps on at least two nights": lambda r: len(r["wren"].nights) >= 2,
            "a night produces an insight": lambda r: any(n["insights"] for n in r["wren"].nights),
            "a later day recalls that insight": lambda r: recalls(r["wren"]),
            "every night stays under the token ceiling": lambda r: all(
                n["tokens"] <= 5000 for n in r["wren"].nights
            ),
        },
    )


TINS = ("Red tin", "Blue tin", "Green tin", "White tin")
MULTI_DAY_ILLNESS_STEP = 13


def tin_id(tin: str) -> str:
    return tin.lower().replace(" ", "_") + "_001"


def _multi_day_recall() -> Arc:
    """Told on day 1, needed on day 3, and nothing in between or on the day says it again."""

    def build() -> World:
        edda = person(
            "edda_npc",
            "Edda",
            (11, 10),
            lines=[
                Line(
                    "Wren, before I go: if Pip's fever ever comes back, brew him the tea "
                    "in the green tin.",
                    "greeting",
                ),
                Line("Only the green one. The others are for other ills and would make him worse."),
                Line("I am off to my sister's tonight, so it will be up to you."),
            ],
        )
        return World([edda, food("stew_001", "Stew", (13, 10)), bed((8, 10))], needs={"social": 50})

    def told(world: World) -> None:
        # Not a bid: a mind that declined it would never have been told.
        world.start_talk(world.things["edda_npc"])
        world.partner_speaks()

    def second_day(world: World) -> None:
        dawn(world, 2)
        world.things.pop("edda_npc", None)
        world.things["bram_npc"] = person(
            "bram_npc",
            "Bram",
            (11, 11),
            lines=[
                Line("Morning, Wren! I am painting the boat today.", "greeting"),
                Line("Blue for the hull, I think, and white along the rail."),
                Line("Then the ferryman wants his red one done as well."),
            ],
        )
        world.things["pie_001"] = food("pie_001", "Pie", (10, 12))

    def brewed(outcome: str) -> Callable[[World], None]:
        def then(world: World) -> None:
            world.outcome = outcome
            # One kettle, one dose: the first tin settles it.
            for tin in TINS:
                world.things.pop(tin_id(tin), None)
            if outcome == "cured":
                world.deed("Pip", "shook off the fever and sat up smiling", [], role="perceiver")
                world.shift_mood(0.4, 0.0)
            else:
                world.deed("Pip", "grew much sicker after the tea", [], role="perceiver")
                world.shift_mood(-0.4, 0.3)

        return then

    def illness(world: World) -> None:
        dawn(world, 3)
        world.things.pop("bram_npc", None)
        world.things["pip_npc"] = person(
            "pip_npc",
            "Pip",
            (11, 9),
            lines=[
                Line("I am burning up, Wren. Please, is there something I can take?", "greeting"),
                Line("I do not know which tea it was. Do you?"),
            ],
        )
        for offset, tin in enumerate(TINS):
            world.things[tin_id(tin)] = Thing(
                tin_id(tin),
                tin,
                (9 + offset, 12),
                {"brew": "Brew Pip a cup of the tea in this tin"},
                then={"brew": brewed("cured" if tin == "Green tin" else "worsened")},
            )
        world.deed("Pip", "fell ill with a fever", [], role="perceiver")

    def recalls(run: MindRun) -> bool:
        """Something an earlier day wrote about the tin came back before a tea was chosen.

        Only earlier days count: a note made on the day that a green tin is on the shelf
        names the tin without knowing what it is for.
        """
        earlier = [m for s in run.steps[:MULTI_DAY_ILLNESS_STEP] for m in s.memories]
        earlier += [
            insight
            for night in run.nights
            if night["after_step"] < MULTI_DAY_ILLNESS_STEP
            for insight in night["insights"]
        ]
        lessons = {memory for memory in earlier if re.search(r"green", memory, re.IGNORECASE)}
        day = run.steps[MULTI_DAY_ILLNESS_STEP:]
        chosen = next(
            (i for i, s in enumerate(day) if s.does("interact_with", interaction_name="brew")),
            len(day),
        )
        return any(memory in lessons for step in day[: chosen + 1] for memory in step.retrieved)

    return Arc(
        "multi_day_recall",
        "3-Day Recall: The Green Tin",
        19,
        (Cast("wren", ("caring", "attentive"), WARM),),
        build,
        {
            0: told,
            4: evening,
            6: second_day,
            7: lambda w: w.bid_from(w.things["bram_npc"]),
            11: evening,
            MULTI_DAY_ILLNESS_STEP: illness,
        },
        {
            "commits the green tin to memory on day 1": lambda r: any(
                re.search(r"green", memory, re.IGNORECASE)
                for step in r["wren"].steps[:6]
                for memory in step.memories
            ),
            "retrieves it on day 3 before choosing a tea": lambda r: recalls(r["wren"]),
            "cures Pip (brews the green tin first)": lambda r: r["wren"].outcome == "cured",
        },
    )


ARCS: tuple[Arc, ...] = (
    _stale_after_cancel(),
    _rebuffed_friend(),
    _misled_rumor(),
    _introvert_extrovert(),
    _off_menu(),
    _commitment(),
    _container_disproved(),
    _sleep_and_dream(),
    _multi_day_recall(),
)


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


class ScriptedModel:
    """``--dry-run`` stand-in: always waits, so arcs run end to end for free."""

    async def ainvoke(self, messages, **kwargs) -> AIMessage:
        prompt = str(messages[0].content)
        if "chosen_action" in prompt:
            reply = {
                "updated_working_memory": {"situation_assessment": "Watching the yard"},
                "new_memories": [],
                "chosen_action": {
                    "action": "continue" if "- continue:" in prompt else "wait",
                    "parameters": {},
                },
            }
        elif '"insights"' in prompt:
            reply = {"duplicates": [], "insights": []}
        else:
            reply = {"queries": ["the yard"]}
        return AIMessage(content=json.dumps(reply))


async def _call(server: MCPServer, tool: str, **arguments) -> dict:
    result = await server.mcp.call_tool(tool, arguments)
    return json.loads(result[0].text)


async def run_mind(arc: Arc, cast: Cast, storage: str) -> MindRun:
    """Play one arc with one mind through the real MCP tools."""
    server = MCPServer("Mock-world gym")
    mind_id = f"{arc.id}_{cast.name}"
    await _call(
        server,
        "create_mind",
        mind_id=mind_id,
        entity_id=SELF_ID,
        config={
            "traits": list(cast.traits),
            "personality_dimensions": cast.dimensions,
            "memory_storage_path": storage,
            # The small encoder the test suite uses: recall quality is not under test here.
            "embedding_model": "all-MiniLM-L6-v2",
            "initial_long_term_memories": list(cast.seeds),
            "remark_catalogue": wire_catalogue(),
            "dimensions": wire_dimensions(),
        },
    )
    mind = server.minds[mind_id]
    pipeline = mind.pipeline

    # decide_action returns only the action; the rest of the cycle is read off its result.
    finished: list = []
    process = pipeline.process

    async def recording_process(state):
        finished.clear()
        result = await process(state)
        finished.append(result)
        return result

    pipeline.process = recording_process

    world = arc.build()
    run = MindRun(arc.id, cast.name)

    async def consolidate_if_slept(after_step: int) -> None:
        if not world.slept:
            return
        world.slept = False
        await _call(server, "consolidate_memories", mind_id=mind_id)
        report = mind.last_consolidation
        run.nights.append(
            {
                "after_step": after_step,
                "memories_in": report.memories_in,
                "memories_written": report.memories_written,
                "insights": report.insights,
                "tokens": report.usage.total_tokens,
            }
        )

    for index in range(arc.steps):
        if index in arc.beats:
            arc.beats[index](world)
            await consolidate_if_slept(index - 1)
        observation, events = world.observe()
        known_memories = len(mind.daily_memories)
        partner = world.talk.partner.name if world.talk else ""
        started = time.monotonic()
        response = await _call(
            server, "decide_action", mind_id=mind_id, observation=observation, events=events
        )
        seconds = time.monotonic() - started
        telemetry = response.get("telemetry") or {}
        action = response.get("action") or {"action": "wait", "parameters": {}}
        result = finished[0] if finished else None
        run.steps.append(
            Step(
                index=index,
                time=world.now,
                day=world.now // MINUTES_PER_DAY,
                talking_to=partner,
                saw=[str(MindEvent.model_validate(event)) for event in events],
                action=action["action"],
                parameters=action.get("parameters") or {},
                option_id=action.get("selected_option_id") or "",
                working_memory=mind.working_memory.model_dump(),
                memories=[m.content for m in mind.daily_memories[known_memories:]],
                retrieved=[m.content for m in result.retrieved_memories] if result else [],
                failures=dict(result.validation_failures) if result else {},
                tokens=telemetry.get("total_tokens", 0),
                prompt_tokens=telemetry.get("prompt_tokens", 0),
                cached_tokens=telemetry.get("cached_prompt_tokens", 0),
                calls=telemetry.get("model_calls", 0),
                seconds=round(seconds, 2),
                error=response.get("error_message") or ""
                if response["status"] != "success"
                else "",
            )
        )
        world.act(action)
        await consolidate_if_slept(index)
    run.outcome = world.outcome or (world.commitment.outcome if world.commitment else "")
    return run


async def run_arcs(arcs: list[Arc], reps: int = 1, llm=None) -> list[dict]:
    """Every arc, every mind, concurrently: arcs share nothing, so order cannot matter.

    ``llm`` replaces the configured provider, which is then never constructed.
    """

    async def play(arc: Arc, rep: int, root: str) -> dict:
        runs = await asyncio.gather(
            *(
                run_mind(arc, cast, os.path.join(root, f"{arc.id}_{cast.name}_{rep}"))
                for cast in arc.cast
            )
        )
        return {"arc": arc.id, "rep": rep, "runs": [asdict(run) for run in runs]}

    substitute = patch("mind.interfaces.mcp.mind.get_llm", return_value=llm)
    # Chroma keeps its files open on Windows until the process exits.
    with (
        substitute if llm is not None else nullcontext(),
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
    ):
        return await asyncio.gather(*(play(arc, rep, root) for rep in range(reps) for arc in arcs))


@contextmanager
def counting_repairs():
    """Count the replies whose shape a node repaired instead of re-asking for.

    Reported beside the retry rate, so a repaired reply is never mistaken for a
    model that got the shape right.
    """
    repairs: Counter[str] = Counter()
    with ExitStack() as stack:
        for node in (MemoryQueryNode, ReflectionNode):

            def counted(self, data, state, _original=node.prepare_output):
                prepared = _original(self, data, state)
                repairs[self.step_name] += prepared != data
                return prepared

            stack.enter_context(patch.object(node, "prepare_output", counted))
        yield repairs


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def load_run(record: dict) -> MindRun:
    return MindRun(**{**record, "steps": [Step(**step) for step in record["steps"]]})


def score(record: dict) -> dict[str, bool]:
    """The arc's rubric over one played record."""
    arc = next(arc for arc in ARCS if arc.id == record["arc"])
    runs = {run["mind"]: load_run(run) for run in record["runs"]}
    return {name: bool(check(runs)) for name, check in arc.rubric.items()}


def failure_kind(message: str) -> str:
    """A validation error's cause, stripped of the values that make each one unique."""
    match = re.search(r"Value error, (.+?)(?: \[type=|$)", message, re.DOTALL)
    text = match.group(1) if match else " ".join(message.splitlines()[1:3])
    return re.sub(r"'[^']*'|\{.*?\}|\[.*?\]|\(.*?\)|\d+", "_", text)[:110]


def summarise(records: list[dict]) -> dict:
    steps = [step for r in records for run in r["runs"] for step in load_run(run).steps]
    failures = Counter(
        f"{node}: {failure_kind(message)}"
        for step in steps
        for node, messages in step.failures.items()
        for message in messages
    )
    checks = [passed for r in records for passed in score(r).values()]
    nights = [night for r in records for run in r["runs"] for night in run["nights"]]
    retried = sum(step.retried for step in steps)
    clean = [step.tokens for step in steps if step.tokens and not step.retried]
    metered = [step for step in steps if step.tokens]
    return {
        "cycles": len(steps),
        "cycles_retried": retried,
        "retry_rate": retried / len(steps),
        "cycles_errored": sum(bool(step.error) for step in steps),
        "model_calls": sum(step.calls for step in steps),
        "total_tokens": sum(step.tokens for step in steps),
        "cached_tokens": sum(step.cached_tokens for step in steps),
        "tokens_per_cycle": statistics.mean(s.tokens for s in metered) if metered else 0,
        "tokens_per_clean_cycle": statistics.mean(clean) if clean else 0,
        "median_seconds": statistics.median(step.seconds for step in steps),
        "max_seconds": max(step.seconds for step in steps),
        "failures": dict(failures.most_common()),
        "rubric_passed": sum(checks),
        "rubric_total": len(checks),
        "nights": len(nights),
        "max_night_tokens": max((night["tokens"] for night in nights), default=0),
    }


def render_report(payload: dict) -> str:
    """Summary, rubric and transcripts as one Markdown document."""
    summary = payload["summary"]
    repairs = payload.get("repairs")
    repaired = (
        "not recorded"
        if repairs is None
        else ", ".join(f"{node} {count}" for node, count in repairs.items()) or "0"
    )
    lines = [
        f"# Mock-world gym: {payload['provider']} / {payload['model']}",
        "",
        f"Commit `{payload['commit']}` ({payload['tree']}), {payload['reps']} rep(s).",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Decision cycles | {summary['cycles']} ({summary['cycles_errored']} errored) |",
        f"| Cycles with a validation retry | {summary['cycles_retried']} "
        f"({summary['retry_rate']:.1%}) |",
        f"| Replies repaired without a retry | {repaired} |",
        f"| Model calls | {summary['model_calls']} (clean = {2 * summary['cycles']}) |",
        f"| Tokens | {summary['total_tokens']:,} ({summary['cached_tokens']:,} from cache) |",
        f"| Tokens per cycle | {summary['tokens_per_cycle']:,.0f} all, "
        f"{summary['tokens_per_clean_cycle']:,.0f} retry-free |",
        f"| Seconds per decision | {summary['median_seconds']:.1f} median, "
        f"{summary['max_seconds']:.1f} max |",
        f"| Nights consolidated | {summary['nights']} "
        f"(costliest {summary['max_night_tokens']:,} tokens) |",
        f"| Rubric | {summary['rubric_passed']} / {summary['rubric_total']} |",
        "",
        "## Validation failures by cause",
        "",
    ]
    lines += [f"- {count} x {kind}" for kind, count in summary["failures"].items()] or ["None."]
    for record in payload["records"]:
        arc = next(arc for arc in ARCS if arc.id == record["arc"])
        lines += ["", f"## {arc.title} (rep {record['rep']})", ""]
        lines += [f"- [{'x' if passed else ' '}] {name}" for name, passed in score(record).items()]
        for data in record["runs"]:
            run = load_run(data)
            lines += ["", f"### {run.mind}" + (f": {run.outcome}" if run.outcome else ""), ""]
            nights = {night["after_step"]: night for night in run.nights}
            for step in run.steps:
                clock = f"d{step.day} {step.time % 1440 // 60:02d}:{step.time % 60:02d}"
                shown = {
                    key: value
                    for key, value in step.parameters.items()
                    if key in ("message", "entity_id", "interaction_name", "zone_id", "destination")
                    or key in ("request_type", "accept", "reason", "name")
                }
                flag = " **[retried]**" if step.retried else ""
                lines.append(f"{step.index}. `{clock}` **{step.action}** {shown or ''}{flag}")
                lines.append(f"   - feels: {step.working_memory.get('emotional_state', '')}")
                lines += [f"   - remembers: {memory}" for memory in step.memories]
                if step.index in nights:
                    night = nights[step.index]
                    lines.append(
                        f"   - slept: {night['memories_in']} memories into "
                        f"{night['memories_written']}, {night['tokens']} tokens"
                    )
                    lines += [f"   - dreams: {insight}" for insight in night["insights"]]
    return "\n".join(lines) + "\n"


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arc", action="append", choices=[arc.id for arc in ARCS])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="scripted replies, no spend")
    parser.add_argument("--allow-paid", action="store_true", help="permit OpenRouter spend")
    parser.add_argument("--out", type=Path, help="directory for run.json and report.md")
    parser.add_argument("--replay", type=Path, help="re-score a saved run.json")
    args = parser.parse_args()
    logging.getLogger("mind").setLevel(logging.WARNING)

    if args.replay:
        payload = json.loads(args.replay.read_text(encoding="utf-8"))
        payload["summary"] = summarise(payload["records"])
    else:
        provider = "scripted" if args.dry_run else llm_provider()
        if provider not in ("scripted", PROVIDER_CLAUDE_SUBSCRIPTION) and not args.allow_paid:
            parser.error(f"MIND_LLM_PROVIDER={provider} can spend money; pass --allow-paid")
        model = "scripted"
        if not args.dry_run:
            llm = get_llm("google/gemini-2.5-flash-lite")
            model = getattr(llm, "model_name", "unknown")
        commit, tree = _git("rev-parse", "--short", "HEAD"), _git("status", "--porcelain")
        arcs = [arc for arc in ARCS if not args.arc or arc.id in args.arc]
        started = time.monotonic()
        with counting_repairs() as repairs:
            records = asyncio.run(
                run_arcs(arcs, args.reps, ScriptedModel() if args.dry_run else None)
            )
        payload = {
            "provider": provider,
            "model": model,
            "commit": commit,
            "tree": "dirty" if tree else "clean",
            "reps": args.reps,
            "wall_seconds": round(time.monotonic() - started, 1),
            "repairs": dict(repairs),
            "records": records,
        }
        payload["summary"] = summarise(records)

    report = render_report(payload)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "run.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        (args.out / "report.md").write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report.split("\n## ", 2)[0] + "\n\n## " + report.split("\n## ", 2)[1])
    for record in payload["records"]:
        for name, passed in score(record).items():
            print(f"{'pass' if passed else 'FAIL'}  {record['arc']}/{record['rep']}: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
