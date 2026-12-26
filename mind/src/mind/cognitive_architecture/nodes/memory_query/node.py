"""Memory query generation node"""

from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from mind.cognitive_architecture.nodes.base import LLMNode, entity_tag
from mind.cognitive_architecture.state import PipelineState
from mind.logging_config import get_logger

from .models import MAX_QUERIES, MemoryQueryOutput

logger = get_logger()


class MemoryQueryNode(LLMNode):
    """Generates diverse queries to search long-term memory"""

    step_name = "memory_query"

    def __init__(self, llm: BaseChatModel):
        # Load prompt template
        prompt_path = Path(__file__).parent / "prompt.md"
        prompt = PromptTemplate.from_template(prompt_path.read_text(encoding="utf-8"))

        super().__init__(llm, prompt, output_model=MemoryQueryOutput, max_retries=2)

    def prepare_output(self, data, state):
        """Read the queries out of the near-miss shapes models actually send.

        The search needs a handful of phrases, so a bare list, one phrase, items
        wrapped in objects, or a sixth query are all usable answers. Re-asking
        for them cost a full round-trip on about half of all cycles, and a model
        that repeated the shape three times lost the NPC its whole decision.
        Anything holding no phrase is returned unchanged for validation to refuse.
        """
        raw = data.get("queries") if isinstance(data, dict) else data
        items = raw if isinstance(raw, list) else [raw]
        queries: list[str] = []
        for item in items:
            values = item.values() if isinstance(item, dict) else [item]
            phrase = next((v.strip() for v in values if isinstance(v, str) and v.strip()), None)
            if phrase is not None and phrase not in queries:
                queries.append(phrase)
        if not queries or (isinstance(raw, str) and not isinstance(data, dict)):
            # Bare prose is not a query list, whatever json_repair made of it.
            return data
        return {"queries": queries[:MAX_QUERIES]}

    async def process(self, state: PipelineState) -> PipelineState:
        """Generate memory queries from observation"""
        output = await self.call_llm(
            state,
            working_memory=str(state.working_memory),
            observation=str(state.observation),
            format_instructions=self.get_format_instructions(),
        )

        state.memory_queries = output.queries
        logger.debug(
            f"{entity_tag(state)} Generated {len(output.queries)} memory queries: {output.queries}"
        )
        return state
