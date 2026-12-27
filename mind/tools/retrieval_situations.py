"""Thirty labelled situations for the memory-retrieval benchmark, and the store they search.

Each situation is one decision a villager faces, with the memories a person would want in
mind for it. ``tools/retrieval_benchmark.py`` asks how many of those a query strategy finds.

The labels were written from the situation alone, before any strategy was run on them.
Keep it that way: relabelling after reading results would measure the labeller.

Eleven situations come from the 2026-12-27 tactical-vs-deep comparison with their labels
unchanged. The rest are staged in the mock world, so all of them cross the same wire
models the simulation's observations do.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mind.cognitive_architecture.observations import MindEvent, Observation
from mind.cognitive_architecture.working_memory import WorkingMemory
from mind.interfaces.mcp.models import MindConfig
from tests.fixtures.measurement import MeasurementScenario, build_measurement_scenarios
from tools.mock_world_gym import ARCS, Arc, Line, Place, Thing, World, food, person


@dataclass(frozen=True)
class Situation:
    scenario: MeasurementScenario
    # The memories that matter here, verbatim as stored.
    gold: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.gold:
            raise ValueError(f"situation {self.scenario.id} has no labels, so no recall")

    @property
    def id(self) -> str:
        return self.scenario.id


# Memories no situation is about. Some share a word or a subject with one.
DISTRACTORS: tuple[str, ...] = (
    "I learned blacksmithing from my father",
    "I specialize in crafting ceremonial blades",
    "I have basic survival skills",
    "The mill wheel creaks when the river is high",
    "My grandmother taught me to darn socks",
    "The harvest dance was held under paper lanterns",
    "I dislike the smell of wet wool",
    "The schoolhouse roof leaks in the spring",
    "I saw a fox by the churchyard at dawn",
    "The ferry does not run on market days",
    "I keep my savings in a jar behind the clock",
    "Old Hob plays the fiddle badly but often",
    "The well rope was replaced last winter",
    "The miller's daughter is learning to read",
    "Someone carved initials into the oak on the green",
    "I once walked to the coast and back in three days",
    "The baker opens late on feast days",
    "Two geese follow the postman every morning",
)

# Situations whose observation is a committed measurement fixture.
MATRIX_GOLD: dict[str, tuple[str, ...]] = {
    "blacksmith_movement": (
        "Maintaining the forge fire is crucial for quality work",
        "The travelling merchant pays well for ornamental blades",
        "I make careless mistakes at the anvil when I am worn out",
    ),
    "blacksmith_conversation": (
        "Carol and Bob always want company at their table",
        "Customer satisfaction is important for my reputation",
    ),
    "explorer_social": (
        "Berry bushes often indicate fresh water nearby",
        "Caves can provide shelter but may be dangerous",
        "Eating unripe berries once made me sick for two days",
    ),
    "enriched_saturated": (
        "Alice shared her lunch with me when I had none",
        "Strangers on the road have cheated me before",
    ),
    "emergency_movement": (
        "The food stall sells cheap hot pies",
        "The Cozy Inn lets weary travellers sleep on credit",
        "I once collapsed because I ignored my hunger too long",
    ),
}


def _situation(
    id_: str,
    why: str,
    world: World,
    gold: tuple[str, ...],
    traits: tuple[str, ...] = ("practical",),
) -> Situation:
    observation, events = world.observe()
    return Situation(
        MeasurementScenario(
            id=id_,
            why=why,
            config=MindConfig(
                traits=list(traits),
                initial_working_memory=WorkingMemory(),
                memory_storage_path="unused",
            ),
            observation=Observation.model_validate(observation),
            events=[MindEvent.model_validate(event) for event in events],
        ),
        gold,
    )


def _talk(world: World, who: str) -> None:
    world.start_talk(world.things[who])
    world.partner_speaks()


def _from_arc(
    id_: str, why: str, arc_id: str, stage: Callable[[World, Arc], None], *gold: str
) -> Situation:
    """A moment from one of the gym's arcs."""
    arc = next(arc for arc in ARCS if arc.id == arc_id)
    world = arc.build()
    stage(world, arc)
    return _situation(id_, why, world, gold, arc.cast[0].traits)


def _told(
    id_: str, why: str, speaker: str, words: str, *gold: str, things: tuple[Thing, ...] = ()
) -> Situation:
    """Someone in front of the mind has just said something."""
    who = speaker.lower().replace(" ", "_") + "_npc"
    world = World([person(who, speaker, (11, 10), lines=[Line(words)]), *things])
    _talk(world, who)
    return _situation(id_, why, world, gold)


def _seen(
    id_: str,
    why: str,
    things: list[Thing],
    *gold: str,
    deed: tuple[str, str] | None = None,
    place: str = "",
    needs: dict[str, float] | None = None,
) -> Situation:
    """Something is in view, or has just happened, and nobody is talking."""
    places = [Place("zone_here", place, (10, 10))] if place else []
    world = World(things, places=places, needs=needs)
    if deed is not None:
        world.deed(*deed, [], role="perceiver")
    return _situation(id_, why, world, gold)


def _thing(name: str, interaction: str, text: str, pos: tuple[int, int] = (11, 11)) -> Thing:
    return Thing(name.lower().replace(" ", "_") + "_001", name, pos, {interaction: text})


def _rebuffed(world: World, arc: Arc) -> None:
    arc.beats[0](world)
    world.act(
        {
            "action": "interact_with",
            "parameters": {"entity_id": "tess_npc", "interaction_name": "conversation"},
        }
    )


def _rumor(world: World, arc: Arc) -> None:
    _talk(world, "cara_npc")
    arc.beats[2](world)


def _arc_situations() -> list[Situation]:
    return [
        _from_arc(
            "rebuffed_by_tess",
            "a close friend turns the mind away",
            "rebuffed_friend",
            _rebuffed,
            "Tess has been my closest friend since we were small",
            "When Tess is upset she needs a day alone before she will talk",
            "Odo is good at cheering me up",
        ),
        _from_arc(
            "berry_rumor",
            "third-hand news that may be false",
            "misled_rumor",
            _rumor,
            "Cara repeats gossip without checking it",
            "The north grove was picked clean last autumn",
            "Alden likes to send people on fool's errands",
        ),
        _from_arc(
            "loaf_in_oven",
            "a chat that could cost a promise",
            "commitment",
            lambda world, arc: _talk(world, "juno_npc"),
            "I burned a loaf last week by staying to gossip",
            "Juno's stories go on for an hour",
        ),
        _from_arc(
            "hungry_pantry",
            "choosing where to look for food",
            "container_disproved",
            lambda world, arc: None,
            "Mice got into the pantry and ate the apples",
            "Raw turnip fills the belly well enough",
        ),
        _from_arc(
            "bram_snaps",
            "being shouted at",
            "sleep_and_dream",
            lambda world, arc: arc.beats[0](world),
            "Bram is bad-tempered when he has not eaten",
            "Bram apologised to me the last time he shouted",
        ),
        _from_arc(
            "pip_kite",
            "a child in tears over a stuck toy",
            "off_menu",
            lambda world, arc: arc.beats[0](world),
            "Pip's kite was a gift from his late grandfather",
            "I am good at climbing trees",
        ),
    ]


def _conversation_situations() -> list[Situation]:
    return [
        _told(
            "sick_neighbour",
            "a request that is never quite made",
            "Mabel",
            "My cough is worse, and the fever will not break.",
            "Willow bark tea brought down my own fever last winter",
            "Mabel lives alone and has nobody to cook for her",
        ),
        _told(
            "storm_warning",
            "advice whose worth depends on who gives it",
            "Captain Rourke",
            "Black clouds off the point. I would not take a boat out today.",
            "A squall sank the Petrel when I was a child",
            "Captain Rourke has never been wrong about the weather",
        ),
        _told(
            "debt_due",
            "a promise called in",
            "Silas",
            "I have come for the twelve coins you owe me.",
            "I promised Silas I would repay him after the harvest sale",
            "Silas charges extra when a debt runs late",
        ),
        _told(
            "market_haggle",
            "a price that may move",
            "Petra",
            "Six coins for the wool blanket, and not one less.",
            "Petra always drops her price if I start to walk away",
            "The last wool blanket I bought at the market unravelled in a month",
        ),
        _told(
            "wedding_invitation",
            "an invitation with history behind it",
            "Linnea",
            "My wedding is on Saturday. You will come, won't you?",
            "Linnea loves anything embroidered with bluebells",
            "I missed Linnea's birthday and she was hurt",
        ),
        _told(
            "stranger_asks",
            "a question that should not be answered freely",
            "Hooded stranger",
            "I am looking for a man named Corin. Have you seen him?",
            "Corin asked me to tell nobody where he is staying",
            "A hooded stranger was asking questions at the inn last month",
        ),
        _told(
            "apprentice_mistake",
            "a confession awaiting a reaction",
            "Tobin",
            "I dropped the tray and broke all the jugs. I am so sorry.",
            "Tobin works twice as hard after a kind word",
            "I broke a whole shelf of jugs in my own first week as an apprentice",
        ),
        _told(
            "accused_of_theft",
            "an alibi and a witness account are both wanted",
            "Constable Reeve",
            "The silver cup is gone from the chapel. Where were you last night?",
            "I was mending nets with Odo all last evening",
            "I saw Fenn carrying something wrapped in cloth near the chapel",
        ),
    ]


def _scene_situations() -> list[Situation]:
    return [
        _seen(
            "broken_fence",
            "a problem that has happened before",
            [_thing("Broken fence", "mend", "Mend the fence")],
            "The ram broke the fence last spring at the same rotten post",
            "Hollis keeps spare fence rails behind the barn",
            deed=("The ram", "broke through the pasture fence"),
        ),
        _seen(
            "lost_child",
            "an emergency where a small fact saves time",
            [person("nell_npc", "Nell", (12, 10))],
            "Nell's boy likes to hide in the hay loft",
            "The old well cover by the lane is loose",
            deed=("Nell", "cried out that her little boy is missing"),
        ),
        _seen(
            "mill_pond_fishing",
            "a hungry visit to a known place",
            [_thing("Fishing rod", "fish", "Cast a line into the pond")],
            "The trout in the mill pond bite best at dusk",
            "I lost my good hook on the sunken log in the mill pond",
            place="the mill pond",
            needs={"hunger": 30},
        ),
        _seen(
            "locked_shrine",
            "an obstacle with a remembered way round it",
            [_thing("Shrine door", "open", "Try the locked door")],
            "The shrine key hangs behind the loose brick",
            "Brother Anselm locks the shrine at sundown",
            place="the hill shrine",
        ),
        _seen(
            "growling_dog",
            "a threat met before",
            [
                _thing("Tanner's dog", "approach", "Walk up to the dog"),
                food("crust_001", "Crust", (9, 10)),
            ],
            "The tanner's dog bit my hand two summers ago",
            "The tanner's dog calms down when offered a crust",
            deed=("The tanner's dog", "growled and bared its teeth"),
        ),
        _seen(
            "tavern_lute",
            "a chance to play in company",
            [_thing("Old lute", "play", "Play a tune")],
            "The lute's top string snaps if it is tuned too tight",
            "People at the tavern clapped when I played the harvest song",
            place="the tavern",
            needs={"stimulation": 15},
        ),
        _seen(
            "cabbage_patch",
            "a chore with a remembered pest",
            [
                _thing("Cabbage patch", "tend", "Tend the cabbages"),
                _thing("Watering can", "pick_up", "Pick up the watering can", (9, 11)),
            ],
            "Slugs ate half my cabbages after the rain",
            "Crushed eggshells keep slugs off the cabbages",
        ),
        _seen(
            "cold_hearth",
            "a task that goes wrong if done carelessly",
            [
                _thing("Cold hearth", "light", "Light a fire"),
                _thing("Woodpile", "take_log", "Take a log", (9, 11)),
            ],
            "The chimney smokes badly unless the flue is opened first",
            "Damp firewood from the bottom of the woodpile never catches",
            needs={"energy": 35},
        ),
        _seen(
            "cracked_bridge",
            "a risky crossing with an alternative out of sight",
            [_thing("Cracked bridge", "cross", "Cross the bridge")],
            "The stone bridge shook under the hay cart last week",
            "There is a safe ford half a mile below the stone bridge",
            place="the stone bridge",
        ),
        _seen(
            "beehive_honey",
            "food that fights back",
            [_thing("Beehive", "take_honey", "Take honey from the hive")],
            "Smoke from dry grass makes the bees drowsy",
            "Bee stings make my arm swell up for days",
            needs={"hunger": 35},
        ),
        _seen(
            "ansel_returns",
            "a reunion with something unsettled in it",
            [person("ansel_npc", "Ansel", (13, 10))],
            "Ansel left for the sea without saying goodbye",
            "Ansel still owes me the carved whale he promised",
            deed=("Ansel", "came home from the sea"),
        ),
    ]


def build_situations() -> list[Situation]:
    """All thirty. Pure data: no LLM, no network, no filesystem."""
    matrix = [
        Situation(scenario, MATRIX_GOLD[scenario.id])
        for scenario in build_measurement_scenarios()
        if scenario.id in MATRIX_GOLD
    ]
    return [*matrix, *_arc_situations(), *_conversation_situations(), *_scene_situations()]


def memory_store_contents(situations: list[Situation]) -> list[str]:
    """Every situation's gold plus the distractors: what one shared store holds."""
    return [memory for situation in situations for memory in situation.gold] + list(DISTRACTORS)
