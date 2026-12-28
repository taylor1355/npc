"""Memory-retrieval benchmark: does a decision find the memories it needs?

Thirty labelled situations (``tools/retrieval_situations.py``) search one shared store
through the production query and retrieval nodes. For each, recall is the share of its
labelled memories that came back. No LLM judges anything.

From the ``mind`` project root:

    PYTHONPATH=$PWD uv run --frozen python tools/retrieval_benchmark.py
    PYTHONPATH=$PWD MIND_LLM_PROVIDER=claude_subscription uv run --frozen \\
        python tools/retrieval_benchmark.py --arm both --reps 3 --out runs/retrieval.json

``tactical`` writes its queries from the observation with no LLM, so it is free and gives
the same answer every time. ``deep`` asks the configured model, so it is neither; under
``openrouter`` it costs money and needs ``--allow-paid``.

What it leaves out:

- Memories are stored unrated and undated, so ranking is by meaning alone. That isolates
  the queries, which are what the arms differ in; importance and recency are not measured.
- The default encoder is the small one the test suite uses. Pass ``--embedding-model`` to
  measure the one minds use in production.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from mind.apis.langchain_llm import PROVIDER_CLAUDE_SUBSCRIPTION, get_llm, llm_provider
from mind.cognitive_architecture.memory.vector_db_memory import VectorDBMemory
from mind.cognitive_architecture.nodes.memory_query.node import MemoryQueryNode
from mind.cognitive_architecture.nodes.memory_retrieval.node import MemoryRetrievalNode
from mind.cognitive_architecture.nodes.tactical_query import TacticalQueryNode
from mind.cognitive_architecture.state import PipelineState
from mind.cognitive_architecture.working_memory import WorkingMemory
from mind.constants import DEFAULT_SMALL_MODEL
from mind.interfaces.mcp.mind import Mind
from tests.fixtures.measurement import apply_cycle_inputs
from tools.retrieval_situations import Situation, build_situations, memory_store_contents

TACTICAL, DEEP = "tactical", "deep"
ENCODER = "all-MiniLM-L6-v2"
# How far tactical may trail deep before it is unfit to be the default.
RECALL_GAP_BAR = 0.05
MAX_CONCURRENT_QUERIES = 6

QueryStep = Callable[[PipelineState], Awaitable[PipelineState]]


@dataclass
class Row:
    """One situation searched once."""

    situation: str
    arm: str
    rep: int
    gold: list[str]
    queries: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def hits(self) -> list[str]:
        return [memory for memory in self.gold if memory in self.retrieved]

    @property
    def recall(self) -> float:
        return len(self.hits) / len(self.gold)

    @property
    def precision(self) -> float:
        return len(self.hits) / len(self.retrieved) if self.retrieved else 0.0


def pipeline_state(situation: Situation, arm: str) -> PipelineState:
    """The state production would run this decision on, without a mind's LLM or store."""
    scenario = situation.scenario
    mind = Mind(
        mind_id=f"retrieval_{situation.id}",
        entity_id=scenario.entity_id,
        traits=scenario.config.traits,
        pipeline=None,
        memory_store=None,
        working_memory=scenario.config.initial_working_memory or WorkingMemory(),
        llm_model=scenario.config.llm_model,
        personality_dimensions=scenario.config.personality_dimensions,
    )
    apply_cycle_inputs(mind, scenario)
    return mind.build_pipeline_state(scenario.observation, arm)


async def run_benchmark(
    situations: list[Situation],
    arms: dict[str, QueryStep],
    reps: dict[str, int] | None = None,
    embedding_model: str = ENCODER,
) -> list[Row]:
    """Search every situation with every arm. ``reps`` defaults to one per arm.

    A failed query step becomes a row carrying its error, never a missing row.
    """
    reps = reps or {}
    gate = asyncio.Semaphore(MAX_CONCURRENT_QUERIES)

    async def ask(situation: Situation, arm: str, rep: int) -> tuple[Row, PipelineState]:
        row = Row(situation.id, arm, rep, list(situation.gold))
        state = pipeline_state(situation, arm)
        async with gate:
            try:
                state = await arms[arm](state)
            except Exception as error:  # noqa: BLE001 - one lost reply must not lose the run
                row.error = f"{type(error).__name__}: {error}"
        row.queries = list(state.memory_queries)
        return row, state

    asked = await asyncio.gather(
        *(
            ask(situation, arm, rep)
            for arm in arms
            for rep in range(reps.get(arm, 1))
            for situation in situations
        )
    )

    # In memory, under a name of its own: in-memory stores in one process share a backend.
    store = VectorDBMemory(
        collection_name=f"retrieval_{uuid.uuid4().hex}", embedding_model=embedding_model
    )
    try:
        for memory in memory_store_contents(situations):
            store.add_memory(memory)
        retrieval = MemoryRetrievalNode(store)
        for row, state in asked:
            if not row.error:
                state = await retrieval.process(state)
                row.retrieved = [memory.content for memory in state.retrieved_memories]
    finally:
        store.drop_collection()
    return [row for row, _ in asked]


def summarise(rows: list[Row]) -> dict[str, dict]:
    """Per arm, each situation's mean over reps, then the mean over situations.

    Averaging situations rather than rows keeps one with more gold, or more surviving
    reps, from counting for more. Errored rows are counted and left out of the means.
    """
    summary = {}
    for arm in dict.fromkeys(row.arm for row in rows):
        mine = [row for row in rows if row.arm == arm]
        scored: dict[str, list[Row]] = {}
        for row in mine:
            if not row.error:
                scored.setdefault(row.situation, []).append(row)
        per_situation = {
            id_: {
                "recall": statistics.mean(row.recall for row in group),
                "precision": statistics.mean(row.precision for row in group),
                "any_hit": statistics.mean(bool(row.hits) for row in group),
                "retrieved": statistics.mean(len(row.retrieved) for row in group),
            }
            for id_, group in scored.items()
        }
        summary[arm] = {
            "situations": len(per_situation),
            "errors": sum(bool(row.error) for row in mine),
            **{
                measure: statistics.mean(s[measure] for s in per_situation.values())
                if per_situation
                else 0.0
                for measure in ("recall", "precision", "any_hit", "retrieved")
            },
            "per_situation": per_situation,
        }
    return summary


def verdict(summary: dict[str, dict]) -> str:
    """Whether tactical's recall is close enough to deep's, or why that is not known."""
    if TACTICAL not in summary or DEEP not in summary:
        return "Recall bar: not evaluated (needs both arms)"
    if summary[TACTICAL]["errors"] or summary[DEEP]["errors"]:
        return "Recall bar: not evaluated (some queries failed, so the arms differ in coverage)"
    gap = summary[DEEP]["recall"] - summary[TACTICAL]["recall"]
    # Rounded so a gap of exactly the bar is not failed by floating point.
    met = round(gap, 6) <= RECALL_GAP_BAR
    return (
        f"Recall bar: {'MET' if met else 'NOT MET'} (tactical trails deep by "
        f"{gap * 100:.1f} points; the bar is {RECALL_GAP_BAR * 100:.0f})"
    )


def render(summary: dict[str, dict]) -> str:
    lines = []
    for arm, result in summary.items():
        lines.append(
            f"{arm}: recall {result['recall']:.1%}, precision {result['precision']:.1%}, "
            f"found something in {result['any_hit']:.1%}, {result['retrieved']:.1f} memories "
            f"per decision ({result['situations']} situations, {result['errors']} errors)"
        )
        lines += [
            f"  {id_:<26}{scores['recall']:>5.0%}"
            for id_, scores in result["per_situation"].items()
        ]
    return "\n".join([*lines, verdict(summary)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=[TACTICAL, DEEP, "both"], default=TACTICAL)
    parser.add_argument("--reps", type=int, default=1, help="repetitions of the deep arm")
    parser.add_argument("--model", default=DEFAULT_SMALL_MODEL, help="model for the deep arm")
    parser.add_argument("--embedding-model", default=ENCODER)
    parser.add_argument("--allow-paid", action="store_true", help="permit OpenRouter spend")
    parser.add_argument("--out", type=Path, help="write the summary and every row here as JSON")
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be at least 1")
    logging.getLogger("mind").setLevel(logging.WARNING)

    arms: dict[str, QueryStep] = {}
    if args.arm in (TACTICAL, "both"):
        arms[TACTICAL] = TacticalQueryNode().process
    if args.arm in (DEEP, "both"):
        provider = llm_provider()
        if provider != PROVIDER_CLAUDE_SUBSCRIPTION and not args.allow_paid:
            parser.error(f"MIND_LLM_PROVIDER={provider} can spend money; pass --allow-paid")
        arms[DEEP] = MemoryQueryNode(get_llm(args.model)).process

    rows = asyncio.run(
        run_benchmark(build_situations(), arms, {DEEP: args.reps}, args.embedding_model)
    )
    summary = summarise(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedding_model": args.embedding_model,
            "summary": summary,
            "rows": [
                {**asdict(row), "hits": row.hits, "recall": row.recall, "precision": row.precision}
                for row in rows
            ],
        }
        args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(render(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
