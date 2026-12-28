"""Memory consolidation node - processes daily memories into long-term storage"""

import re
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from mind.constants import (
    CONSOLIDATION_CHARS_PER_TOKEN,
    CONSOLIDATION_RESPONSE_ALLOWANCE,
    CONSOLIDATION_TOKEN_CEILING_PER_DAY,
    DEFAULT_SPATIAL_DECAY_CELLS,
)
from mind.logging_config import get_logger

from ...memory.vector_db_memory import VectorDBMemory
from ...state import PipelineState, StepTokenUsage
from ...working_memory import FormedMemory
from ..base import LLMNode, entity_tag
from .models import ConsolidationOutput, ConsolidationReport, Insight

logger = get_logger()

INSIGHT_TAG = "insight"
MAX_INSIGHTS = 3
# Below this there is no pattern to find, so the night costs nothing.
MIN_MEMORIES_FOR_REFLECTION = 3


class MemoryConsolidationNode(LLMNode):
    """Moves the day's memories into long-term storage, as sleep does.

    Three steps:

    1. Merge verbatim repeats (no LLM).
    2. Make at most one LLM call that names re-worded duplicates and draws 1-3 causal
       insights, each resting on at least two of the day's memories. Skipped without an
       LLM, on a quiet day, or when the day's token budget cannot cover it.
    3. Write the surviving memories, then the insights.

    The LLM only ever selects and adds. A surviving memory is written word for word, and
    any failure of the call writes the whole batch, so consolidation cannot lose or
    rewrite an experience.

    What it does NOT do, deliberately: read circumstances off the observation it
    is handed. Where and when a memory happened are properties of its FORMATION,
    and this node runs a whole day later over a whole batch - so it copies each
    memory's own stamp through rather than measuring anything itself (NPC-1476).
    The one exception is `write_timestamp`, which is genuinely a property of the
    write and is an explicit constructor argument for the reasons below.
    """

    step_name = "memory_consolidation"

    def __init__(
        self,
        memory_store: VectorDBMemory,
        write_timestamp: int | None,
        llm: BaseChatModel | None = None,
        token_budget: int = CONSOLIDATION_TOKEN_CEILING_PER_DAY,
    ):
        """
        Args:
            memory_store: Where consolidated memories land.
            write_timestamp: Elapsed game minutes to stamp these memories with,
                or None when the caller genuinely does not know.

                Required, with no default, deliberately. This node runs outside
                the graph, driven by a caller that assembles a state object for
                it, and it used to read the stamp off that state's observation -
                which the only production caller fabricated with
                current_simulation_time=0. Every lived memory was therefore
                written at the epoch and decayed from it, while config-seeded
                memories carrying no timestamp at all scored *perfect* recency,
                so hardcoded backstory permanently outranked lived experience.
                Making the stamp an explicit argument means no caller can supply
                one by accident, and None travels through as an honest
                abstention instead of as a fake zero.
            llm: Model for step 2, or None to only move and deduplicate.
            token_budget: What is left of this mind's daily consolidation ceiling.
        """
        prompt = PromptTemplate.from_template(
            (Path(__file__).parent / "prompt.md").read_text(encoding="utf-8")
        )
        # No retries: a second attempt could double the bill, and failing is harmless here.
        super().__init__(llm, prompt, output_model=ConsolidationOutput, max_retries=0)
        self.memory_store = memory_store
        self.write_timestamp = write_timestamp
        self.token_budget = token_budget
        self.report = ConsolidationReport()

    async def process(self, state: PipelineState) -> PipelineState:
        """Consolidate daily memories into long-term storage"""
        survivors: dict[str, FormedMemory] = {}
        memories = _merge_groups(
            state.daily_memories, _verbatim_groups(state.daily_memories), survivors
        )
        insights: list[Insight] = []

        considered = self._indexes_within_budget(memories, state)
        if considered:
            try:
                output = await self._reflect([memories[i] for i in considered], state)
            except Exception as error:  # noqa: BLE001 - the day's memories must still be stored
                logger.warning(
                    f"{entity_tag(state)} Consolidation reflection failed; storing the "
                    f"day's memories as they are: {error}"
                )
            else:
                insights = _supported_insights(output, len(considered))
                # The model numbered what it was shown from 1.
                groups = [
                    [considered[n - 1] for n in set(group) if 1 <= n <= len(considered)]
                    for group in output.duplicates
                ]
                memories = _merge_groups(memories, groups, survivors)

        # Place and position come from each memory's OWN formation stamp, never
        # from `state.observation` (NPC-1476). This node runs once per day over a
        # whole batch, so a single read out here stamped every memory of the day
        # with wherever the NPC happened to be standing when consolidation fired
        # - the batch inherited one cell. The stamp is taken at formation
        # instead, in ReflectionNode, where the observation is live and actually
        # describes the circumstances of that memory.
        #
        # None flows through untouched: unstamped is the honest reading of a
        # memory formed outside any zone, or of one written before this existed,
        # and the retrieval scorer abstains on it rather than scoring it.
        for memory in memories:
            self.memory_store.add_memory(
                content=memory.content,
                importance=memory.importance,
                timestamp=self.write_timestamp,
                location=memory.formed_at_position,
                zone_id=memory.formed_in_zone_id,
                memory_id=memory.same_day_id,
            )
        # An insight was formed asleep, about several places: it has no cell to claim.
        for insight in insights:
            self.memory_store.add_memory(
                content=insight.content,
                importance=insight.importance,
                timestamp=self.write_timestamp,
                location=None,
                zone_id=None,
                tags=[INSIGHT_TAG],
            )

        # A decision already in flight holds these same objects in its copy of the day
        # buffer. Answering to the stored survivor's id is what lets its recall see that a
        # merged memory is already there. Only once every write has landed: after a failure
        # the whole batch goes back in the buffer and must keep distinct ids.
        for memory in state.daily_memories:
            survivor = survivors.get(memory.same_day_id)
            while survivor is not None:
                memory.adopt_same_day_id(survivor)
                survivor = survivors.get(memory.same_day_id)

        self.report = ConsolidationReport(
            memories_in=len(state.daily_memories),
            memories_written=len(memories),
            insights=[insight.content for insight in insights],
            usage=state.tokens_used.get(self.step_name, StepTokenUsage()),
        )
        logger.info(
            f"{entity_tag(state)} Consolidated {self.report.memories_in} memories into "
            f"{self.report.memories_written} plus {len(insights)} insights, "
            f"{self.report.usage.total_tokens} tokens"
        )

        # Clear daily buffer
        state.daily_memories.clear()

        return state

    def _prompt_vars(self, memories: list[FormedMemory], state: PipelineState) -> dict[str, str]:
        return {
            "traits": ", ".join(state.personality_traits) or "not recorded",
            "memories": "\n".join(
                f"[{number}] {memory.content} (importance {memory.importance:g})"
                for number, memory in enumerate(memories, start=1)
            ),
            "format_instructions": self.get_format_instructions(),
        }

    def _indexes_within_budget(
        self, memories: list[FormedMemory], state: PipelineState
    ) -> list[int]:
        """Which memories to reflect on: the most important whose prompt fits the budget.

        In formation order, and empty when there is no LLM call worth making. Memories left
        out are still stored; they just go unreflected on.
        """
        if self.llm is None:
            return []
        limit = (
            self.token_budget - CONSOLIDATION_RESPONSE_ALLOWANCE
        ) * CONSOLIDATION_CHARS_PER_TOKEN
        kept = sorted(range(len(memories)), key=lambda i: -memories[i].importance)
        while len(kept) >= MIN_MEMORIES_FOR_REFLECTION:
            shown = [memories[i] for i in sorted(kept)]
            if len(self.prompt.format(**self._prompt_vars(shown, state))) <= limit:
                return sorted(kept)
            kept.pop()
        return []

    async def _reflect(
        self, memories: list[FormedMemory], state: PipelineState
    ) -> ConsolidationOutput:
        return await self.call_llm(state, **self._prompt_vars(memories, state))


def _supported_insights(output: ConsolidationOutput, memory_count: int) -> list[Insight]:
    """Insights citing at least two real memories; the rest are invention."""
    return [
        insight
        for insight in output.insights
        if insight.content.strip()
        and len({n for n in insight.evidence if 1 <= n <= memory_count}) >= 2
    ][:MAX_INSIGHTS]


def _verbatim_groups(memories: list[FormedMemory]) -> list[list[int]]:
    """Indexes of memories whose words are identical apart from case and punctuation."""
    groups: dict[tuple[str, ...], list[int]] = {}
    for index, memory in enumerate(memories):
        groups.setdefault(tuple(re.findall(r"\w+", memory.content.lower())), []).append(index)
    return list(groups.values())


def _formed_together(first: FormedMemory, second: FormedMemory) -> bool:
    """Whether two memories' stamps allow them to be one event.

    The same words about different places are different experiences, and merging them
    would erase one of the places.
    """
    if first.formed_in_zone_id != second.formed_in_zone_id:
        return False
    here, there = first.formed_at_position, second.formed_at_position
    if here is None or there is None:
        return here == there
    return max(abs(here[0] - there[0]), abs(here[1] - there[1])) <= DEFAULT_SPATIAL_DECAY_CELLS


def _merge_groups(
    memories: list[FormedMemory],
    groups: list[list[int]],
    survivors: dict[str, FormedMemory],
) -> list[FormedMemory]:
    """Drop every group member that repeats a more important one formed in the same place.

    The survivor keeps its own words, importance and formation stamp, and is recorded in
    ``survivors`` under the id of each memory dropped for it.
    """
    dropped: set[int] = set()
    for group in groups:
        kept: list[int] = []
        for index in sorted(group, key=lambda i: (-memories[i].importance, i)):
            if index in dropped:
                continue
            survivor = next(
                (other for other in kept if _formed_together(memories[index], memories[other])),
                None,
            )
            if survivor is None:
                kept.append(index)
            else:
                dropped.add(index)
                survivors[memories[index].same_day_id] = memories[survivor]
    return [memory for index, memory in enumerate(memories) if index not in dropped]
