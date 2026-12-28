"""Base utilities for pipeline nodes"""

import asyncio
import json
import time
from abc import ABC
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from json_repair import loads as json_repair_loads
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, ValidationError

from mind import constants
from mind.apis.langchain_llm import supports_cache_control
from mind.cognitive_architecture.state import PipelineState, StepTokenUsage
from mind.logging_config import get_logger

logger = get_logger()


# Write-ahead ledger of provider round-trips for the decision in flight.
#
# PipelineState.tokens_used cannot carry spend out of a failed decision: LangGraph
# hands each node a validated COPY of the state, so a node that raises takes its
# own tokens_used write with it, and the raise then bypasses every handler that
# could still reach the state. A ContextVar lives outside graph state and is
# shared by reference with the tasks LangGraph spawns (they copy the context, not
# the dict), so a write made inside a node is visible to the opener after the
# node raised or was cancelled. None means no decision has opened a ledger.
_round_trips: ContextVar[dict[str, StepTokenUsage] | None] = ContextVar("round_trips", default=None)

# Provider calls still closing their connection; the loop holds tasks only weakly.
_unwinding: set[asyncio.Task] = set()


def _retire(task: asyncio.Task) -> None:
    """Drop a cancelled call, retrieving any error it raised while closing."""
    _unwinding.discard(task)
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning(f"Cancelled provider call failed while closing: {error!r}")


async def _cancelled_once(call: Coroutine[Any, Any, AIMessage]) -> AIMessage:
    """Await a provider call in its own task, so that it is cancelled exactly once.

    An MCP ``notifications/cancelled`` cancels an anyio scope, which re-cancels the
    awaiting task on every loop turn until it leaves. LangChain awaits the provider
    under ``asyncio.gather``, which forwards each of those to the call as a native
    ``Task.cancel()``. httpcore closes the socket under an anyio shield, and a shield
    cannot stop a native cancel, so the close is interrupted and the connection stays
    open until the provider answers [NPC-2238]. A repeated cancel here interrupts
    only the wait below, and the call finishes closing on its own.
    """
    task = asyncio.ensure_future(call)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.cancel()
        _unwinding.add(task)
        task.add_done_callback(_retire)
        await asyncio.wait({task})
        raise


@contextmanager
def recording_round_trips() -> Iterator[dict[str, StepTokenUsage]]:
    """Open a per-decision ledger of provider round-trips, keyed by step name.

    LLMNode._invoke records into it as each round-trip settles. Without an open
    ledger recording is a no-op, so nodes used outside a decision (tests, the
    measurement harness) are unaffected. Scopes are isolated: concurrent
    decisions each see only their own.
    """
    ledger: dict[str, StepTokenUsage] = {}
    token = _round_trips.set(ledger)
    try:
        yield ledger
    finally:
        _round_trips.reset(token)


def entity_tag(state: PipelineState) -> str:
    """Bracketed entity id for per-NPC log attribution.

    The simulation forwards /logs lines to an NPC's Events tab by matching the
    entity id in the message text, so every per-entity log line must carry it.
    """
    if state is not None and state.observation is not None and state.observation.entity_id:
        return f"[{state.observation.entity_id}]"
    return "[unknown]"


class Node(ABC):
    """Base class for all pipeline nodes - adds automatic timing"""

    step_name: str

    async def process(self, state: PipelineState) -> PipelineState:
        """Override this - timing happens automatically"""
        raise NotImplementedError("Subclass must implement process()")

    def __init_subclass__(cls):
        """Wrap process() with timing on subclass creation"""
        original_process = cls.process

        async def timed_process(self, state: PipelineState) -> PipelineState:
            start_time = time.time()
            state = await original_process(self, state)
            state.time_ms[self.step_name] = int((time.time() - start_time) * 1000)
            return state

        cls.process = timed_process


class LLMNode(Node):
    """Base for nodes that call LLMs with automatic token tracking and optional retry

    Features:
    - Automatic token tracking (provider-agnostic). Two records of the same
      spend: ``state.tokens_used`` (success path, travels with the state) and
      the round-trip ledger (``recording_round_trips``), written as each
      round-trip settles so it survives a raise or a cancel.
    - Optional retry with Pydantic validation context
    - Structured (Pydantic) or raw (str) output
    - Prompt template validation via LangChain PromptTemplate
    - Validation context is always {"state": state}
    """

    step_name: str = "llm_node"

    def __init__(
        self,
        llm: BaseChatModel,
        prompt: PromptTemplate,
        output_model: type[BaseModel] | None = None,
        max_retries: int = 0,
        static_prefix: str | None = None,
        cache_control: bool = False,
    ):
        """
        Args:
            llm: Language model to use
            prompt: LangChain PromptTemplate with variable validation
            output_model: Pydantic model for structured output, None for raw string
            max_retries: Number of retry attempts on validation failure (default 0)
            static_prefix: Fully-formatted text prepended before the rendered
                prompt on every call. Must be byte-identical across calls (build
                it once via build_static_prefix); a per-call format() is one
                stray f-string away from a 0% cache hit rate with no error.
            cache_control: Request a provider cache breakpoint after the static
                prefix. Only honored when the model is allowlisted and the
                prefix is long enough (_cache_breakpoint_enabled); otherwise the
                same bytes are sent as one plain block.

        Raises:
            ValueError: If max_retries > 0 but output_model is None, or if
                cache_control is requested without a static_prefix
        """
        if max_retries > 0 and output_model is None:
            raise ValueError(
                "max_retries > 0 requires output_model (cannot retry raw string output)"
            )
        if cache_control and static_prefix is None:
            raise ValueError("cache_control requires a static_prefix to put the breakpoint after")

        self.llm = llm
        self.prompt = prompt
        self.output_model = output_model
        self.max_retries = max_retries
        self.static_prefix = static_prefix
        self.cache_control = cache_control
        self.parser = None

        # Set up parser if structured output
        if output_model is not None:
            self.parser = PydanticOutputParser(pydantic_object=output_model)

    @staticmethod
    def build_static_prefix(template_text: str, **static_vars) -> str:
        """Format a static prompt prefix exactly once, refusing dynamic leaks.

        Everything above a cache breakpoint must be identical across every call
        and every NPC, so the static template may declare only variables whose
        values are fixed at construction time. A dynamic variable slipping in
        would silently fragment the cache per call; failing loudly here is the
        guard against that.

        Raises:
            ValueError: If the template declares a variable not in static_vars
        """
        template = PromptTemplate.from_template(template_text)
        unexpected = set(template.input_variables) - set(static_vars)
        if unexpected:
            raise ValueError(
                f"Static prompt prefix declares non-static variables {sorted(unexpected)}; "
                "nothing above the cache breakpoint may vary between calls"
            )
        return template.format(**static_vars)

    def _cache_breakpoint_enabled(self) -> bool:
        """Whether this node should request a provider cache breakpoint.

        Requires an allowlisted model slug (unknown providers must not receive
        an unrecognised content-block key) and a prefix above the provider
        minimums. Test doubles (AsyncMock) have no real string model_name, so
        caching is structurally off under test and every prompt-rendering
        assertion sees the plain-string content path -- load-bearing for the
        ported node tests.
        """
        if not self.cache_control or self.static_prefix is None:
            return False
        if len(self.static_prefix) < constants.MIN_CACHEABLE_PREFIX_CHARS:
            return False
        model = getattr(self.llm, "model_name", None)
        return isinstance(model, str) and supports_cache_control(model)

    def can_prewarm(self) -> bool:
        """Whether a coming call would find anything ``prewarm`` got ready.

        Needs the cache breakpoint: that is what makes the static prefix the system prompt
        a process can be started with before the rest of the prompt is known.
        """
        return (
            isinstance(self.llm, BaseChatModel)
            and callable(getattr(self.llm, "prewarm", None))
            and self._cache_breakpoint_enabled()
        )

    def prewarm(self) -> bool:
        """Get the provider ready for this node's next call; True if it is.

        Blocking, so call it off the event loop. Never raises: warming is only an
        optimization, and the call itself reports whatever is really wrong.
        """
        if not self.can_prewarm():
            return False
        prewarm = getattr(self.llm, "prewarm", None)
        if not callable(prewarm):
            return False
        try:
            return bool(prewarm(self.static_prefix))
        except Exception as error:  # noqa: BLE001 - see docstring
            logger.warning(f"[{self.step_name}] Could not pre-warm the provider: {error}")
            return False

    def _build_content(self, dynamic_text: str) -> str | list:
        """Assemble message content from the static prefix and dynamic suffix.

        The bytes the model sees are identical in all three branches; only the
        block structure (and the cache_control annotation) differs.
        """
        if self.static_prefix is None:
            return dynamic_text
        if self._cache_breakpoint_enabled():
            return [
                {
                    "type": "text",
                    "text": self.static_prefix,
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": dynamic_text},
            ]
        return self.static_prefix + dynamic_text

    def get_format_instructions(self) -> str:
        """Get format instructions with optional enhancement for JSON-only output"""
        if not self.parser:
            return ""

        base_instructions = self.parser.get_format_instructions()

        # Add explicit instruction to output raw JSON without markdown fences
        return (
            f"{base_instructions}\n\n"
            f"IMPORTANT: Output ONLY raw JSON. Do NOT wrap in markdown code fences like ```json."
        )

    def prepare_output(self, data: object, state: PipelineState) -> object:
        """Normalize the model's parsed output before validation; default: unchanged.

        The explicit, non-validating place for fixes a node owns. Must return a
        new object rather than mutate ``data``.
        """
        return data

    async def call_llm(
        self,
        state: PipelineState,
        *,
        on_exhausted: Callable[[str | None, Exception], BaseModel] | None = None,
        **prompt_vars,
    ) -> BaseModel | str:
        """Call LLM with automatic token tracking and optional retry

        Args:
            state: Pipeline state (for token tracking and validation context)
            on_exhausted: Optional fallback invoked with (last raw response
                content, last error) after the retry loop fails every attempt on
                parse/validation errors; its return value is returned in place
                of raising. Token usage is recorded either way. Transport
                errors propagate regardless -- there is nothing to salvage.
            **prompt_vars: Variables to format into prompt template

        Returns:
            Parsed model if output_model set, else raw string
        """
        # Format prompt using template (validates required vars)
        prompt_text = self.prompt.format(**prompt_vars)
        content = self._build_content(prompt_text)

        # Raw string output (no retry needed)
        if self.output_model is None:
            start_time = time.time()
            response, usage = await self._invoke([HumanMessage(content=content)])
            elapsed_ms = int((time.time() - start_time) * 1000)
            # Recorded unconditionally: a step that legitimately cost zero tokens
            # must still get a key, or "ran and was free" is indistinguishable
            # from "never ran".
            state.tokens_used[self.step_name] = usage
            logger.debug(
                f"{entity_tag(state)} [{self.step_name}] Completed in {elapsed_ms}ms, "
                f"{usage.total_tokens} tokens"
            )
            return response.content

        # Structured output with retry. Retries append AFTER messages[0], so the
        # static prefix and its cache breakpoint survive every retry -- a
        # retried decision still reads the cache.
        messages = [HumanMessage(content=content)]
        last_error = None
        last_content: str | None = None
        max_attempts = self.max_retries + 1
        usage = StepTokenUsage()
        start_time = time.time()
        # One entry per attempt that failed parse or validation, written as the
        # failures happen so a salvaged or raised step still reports them. An
        # empty list is a measurement ("first attempt validated"), not an absence.
        failures: list[str] = []
        state.validation_failures[self.step_name] = failures

        for attempt in range(max_attempts):
            try:
                # Call LLM
                response, step_usage = await self._invoke(messages)
                last_content = response.content

                # Track usage from this attempt. Every round-trip is counted,
                # including the ones that failed validation -- retries are real
                # spend with no extra cognitive product.
                usage = usage.merged_with(step_usage)

                # Parse JSON (json_repair handles common formatting issues)
                data = json_repair_loads(response.content)

                data = self.prepare_output(data, state)

                # Validate with state context
                validated = self.parser.pydantic_object.model_validate(
                    data, context={"state": state}
                )

                # Success! Track total tokens and return
                elapsed_ms = int((time.time() - start_time) * 1000)
                state.tokens_used[self.step_name] = usage
                logger.debug(
                    f"{entity_tag(state)} [{self.step_name}] Completed in {elapsed_ms}ms, "
                    f"{usage.total_tokens} tokens"
                )
                return validated

            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e
                failures.append(str(e))
                if attempt < max_attempts - 1:
                    # Log retry
                    error_type = (
                        "JSONDecodeError"
                        if isinstance(e, json.JSONDecodeError)
                        else "ValidationError"
                    )
                    logger.debug(
                        f"{entity_tag(state)} [{self.step_name}] Retry {attempt + 1}/{self.max_retries}: {error_type}"
                    )

                    messages.append(AIMessage(content=response.content))

                    # Format detailed error message
                    if isinstance(e, json.JSONDecodeError):
                        # Use JSONDecodeError properties: msg, lineno, colno
                        error_msg = f"JSON error at line {e.lineno}, column {e.colno}: {e.msg}"
                    else:  # ValidationError
                        # Use Pydantic's error formatting
                        error_msg = f"Validation error:\n{e}"

                    # Add meta-instruction about response format
                    error_msg += "\n\nRespond with ONLY the corrected JSON. Do not include explanations or markdown fences."

                    messages.append(HumanMessage(content=error_msg))

        # All retries exhausted - still record what was spent. The raise below
        # escapes to a handler that cannot reach PipelineState, so this write is
        # the last chance to attribute the spend at all.
        state.tokens_used[self.step_name] = usage
        if on_exhausted is not None:
            # The last raw content is retained so the fallback can salvage
            # whatever parts of the response were valid.
            return on_exhausted(last_content, last_error)
        raise last_error

    async def _invoke(self, messages: list) -> tuple[AIMessage, StepTokenUsage]:
        """One provider round-trip, recorded in the ledger as it settles.

        The single choke point for ``llm.ainvoke``. A round-trip that raises or
        is cancelled is recorded as an unreported call: the request left, so it
        may have been billed, but nothing says what it cost. BaseException so a
        CancelledError (the deadline, or the game abandoning the decision) is
        counted too; it is always re-raised.
        """
        try:
            response = await _cancelled_once(self.llm.ainvoke(messages))
        except BaseException:
            self._record(StepTokenUsage.unreported_call())
            raise
        usage = self._extract_usage(response) or StepTokenUsage.unreported_call()
        self._record(usage)
        return response, usage

    def _record(self, usage: StepTokenUsage) -> None:
        ledger = _round_trips.get()
        if ledger is None:
            return
        prior = ledger.get(self.step_name)
        ledger[self.step_name] = prior.merged_with(usage) if prior else usage

    def _extract_usage(self, response: AIMessage) -> StepTokenUsage | None:
        """Provider-reported usage for one call, or None if nothing was reported.

        None and a zeroed record are deliberately different answers: None means
        "the provider told us nothing", a zeroed record means "the provider told
        us zero". Callers turn None into an explicit unreported round-trip
        rather than into a free one.

        cache_reporting is answered from the RAW provider usage dict
        (``response_metadata["token_usage"]``), never from the normalized
        ``usage_metadata["input_token_details"]``: langchain_openai >= 1.0
        always emits input_token_details (as ``{}`` when the provider said
        nothing), so its presence is a fact about the library, not the
        provider. Reading it as "the provider reported cache accounting" made
        cache_reporting True on every metered call, destroying exactly the
        "told us zero" vs "told us nothing" distinction this field exists to
        preserve (NPC-1319).
        """
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return None

        # The provider's own usage dict, stashed verbatim by langchain_openai.
        # Only its prompt_tokens_details can prove cache accounting was
        # actually reported; OpenRouter adds cache_write_tokens there too.
        response_metadata = getattr(response, "response_metadata", None) or {}
        raw = response_metadata.get("token_usage")
        raw_details = raw.get("prompt_tokens_details") if isinstance(raw, dict) else None
        cache_reporting = isinstance(raw_details, dict) and "cached_tokens" in raw_details

        if cache_reporting:
            cached_prompt_tokens = raw_details.get("cached_tokens") or 0
            cache_write_tokens = raw_details.get("cache_write_tokens") or 0
        else:
            # Best-effort read-through of the normalized field. Without raw
            # accounting a zero here can never be claimed as measured, so
            # cache_reporting stays False.
            cached_prompt_tokens = (usage.get("input_token_details") or {}).get("cache_read", 0)
            cache_write_tokens = 0

        return StepTokenUsage(
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            cached_prompt_tokens=cached_prompt_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_reporting=cache_reporting,
            model_calls=1,
        )
