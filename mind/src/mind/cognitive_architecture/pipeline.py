"""LangGraph cognitive pipeline implementation"""

import asyncio

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, StateGraph

from mind.logging_config import get_logger

from .memory.retrieval import RetrievalWeights
from .memory.vector_db_memory import VectorDBMemory
from .nodes.base import entity_tag
from .nodes.memory_query.node import MemoryQueryNode
from .nodes.memory_retrieval.node import MemoryRetrievalNode
from .nodes.reflection.node import ReflectionNode
from .nodes.tactical_query.node import TacticalQueryNode
from .state import PipelineState

logger = get_logger()


class CognitivePipeline:
    """Orchestrates the cognitive processing pipeline using LangGraph

    ``PipelineState.deliberation`` picks where the memory queries come from: a tactical
    turn synthesizes them and makes one LLM call, a deep one asks the LLM and makes two.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        memory_store: VectorDBMemory,
        retrieval_weights: RetrievalWeights | None = None,
    ):
        self.llm = llm
        self.memory_store = memory_store

        # Initialize nodes
        self.tactical_query_node = TacticalQueryNode()
        self.memory_query_node = MemoryQueryNode(llm)
        self.memory_retrieval_node = MemoryRetrievalNode(memory_store, weights=retrieval_weights)
        self.reflection_node = ReflectionNode(llm)

        # Build the graph
        self.graph = self._build_graph()
        self.chain = self.graph.compile()
        self._prewarm_futures: set[asyncio.Future[bool]] = set()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph processing graph"""

        # Create graph with state type
        workflow = StateGraph(PipelineState)

        # Add nodes
        workflow.add_node("tactical_query", self.tactical_query_node.process)
        workflow.add_node("memory_query", self.memory_query_node.process)
        workflow.add_node("memory_retrieval", self.memory_retrieval_node.process)
        workflow.add_node("reflection", self.reflection_node.process)

        # Define edges
        workflow.set_conditional_entry_point(
            lambda state: state.deliberation,
            {"tactical": "tactical_query", "deep": "memory_query"},
        )
        workflow.add_edge("tactical_query", "memory_retrieval")
        workflow.add_edge("memory_query", "memory_retrieval")
        workflow.add_edge("memory_retrieval", "reflection")
        workflow.add_edge("reflection", END)

        return workflow

    def prewarm(self) -> bool:
        """Get the provider ready for the next decision; True if it is. Blocking."""
        return self.reflection_node.prewarm()

    def _on_prewarm_done(self, future: asyncio.Future[bool]) -> None:
        self._prewarm_futures.discard(future)
        if future.cancelled():
            return
        error = future.exception()
        if error is not None:
            logger.warning(f"Background pipeline prewarm failed: {error}")

    async def process(self, state: PipelineState) -> PipelineState:
        """Process an observation through the cognitive pipeline"""
        logger.debug(f"{entity_tag(state)} Pipeline starting ({state.deliberation})")

        # Overlaps process startup with memory work, and restores a pool that has gone idle.
        if self.reflection_node.can_prewarm():
            future = asyncio.get_running_loop().run_in_executor(None, self.prewarm)
            self._prewarm_futures.add(future)
            future.add_done_callback(self._on_prewarm_done)

        result_dict = await self.chain.ainvoke(state)
        # Convert LangGraph's AddableValuesDict back to our Pydantic model
        # Pass original state as validation context for Action validation (needs state.observation)
        result = PipelineState.model_validate(result_dict, context={"state": state})

        # Log pipeline completion summary
        total_time = sum(result.time_ms.values())
        total_tokens = sum(u.total_tokens for u in result.tokens_used.values())
        logger.debug(
            f"{entity_tag(state)} Pipeline completed in {total_time}ms, {total_tokens} tokens"
        )

        return result
