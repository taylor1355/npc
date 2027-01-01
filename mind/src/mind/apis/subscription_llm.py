"""Run minds on a Claude subscription instead of paid OpenRouter calls.

Two chat models live here:

- ``ClaudeSubscriptionChatModel`` sends each call through the headless Claude CLI
  (``claude -p``), which bills the subscription signed in under
  ``CLAUDE_CONFIG_DIR``. No API key is read, and any that is set is withheld from the
  child process so a call can never fall through to per-token API billing.
- ``SupplyRoutedChatModel`` (``MIND_LLM_PROVIDER=auto``) decides per call: the
  subscription while ``choose_abundant_pool`` finds spare quota, OpenRouter otherwise.

Importing this module reads no credentials, spawns nothing and needs no CLI installed.
"""

import asyncio
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from json_repair import loads as json_repair_loads
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr

from mind import constants
from mind.apis.warm_workers import WarmWorkerPool
from mind.logging_config import get_logger

logger = get_logger()

CLAUDE_CONFIG_DIR_ENV = "CLAUDE_CONFIG_DIR"
CLAUDE_CLI_ENV = "MIND_CLAUDE_CLI"
CLAUDE_MODEL_ENV = "MIND_CLAUDE_MODEL"
QUOTA_PATH_ENV = "MIND_QUOTA_PATH"

DEFAULT_SYSTEM_PROMPT = "Follow the user's instructions exactly and reply with only what they ask."

# Each call is a CLI process, so a village deciding at once must not fork without bound.
MAX_CONCURRENT_CLI_CALLS = int(os.environ.get("MIND_CLAUDE_MAX_CALLS", "6"))
_cli_slots = threading.BoundedSemaphore(MAX_CONCURRENT_CLI_CALLS)

# Idle CLI processes kept ready (0 turns warming off), and how long one may wait unused.
# Idle workers sit outside _cli_slots (they make no API calls), so total CLI child
# processes are bounded by MAX_CONCURRENT_CLI_CALLS + WARM_WORKERS.
WARM_WORKERS = int(os.environ.get("MIND_CLAUDE_WARM_WORKERS", "2"))
WARM_IDLE_SECONDS = float(os.environ.get("MIND_CLAUDE_WARM_IDLE_SECONDS", "300"))
# Upper bound for a warm worker attempt before retrying cold with a fresh timeout.
WARM_ATTEMPT_TIMEOUT_SECONDS = float(os.environ.get("MIND_CLAUDE_WARM_TIMEOUT", "20"))
_warm_workers = WarmWorkerPool(WARM_WORKERS, WARM_IDLE_SECONDS)

# Credentials and endpoints that would make the CLI bill something other than the
# signed-in subscription.
_BILLING_ENV = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    }
)
_OAUTH_TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"


class SubscriptionLLMError(RuntimeError):
    """The Claude CLI could not produce a reply (missing, signed out, over quota, ...)."""


# ---------------------------------------------------------------------------
# CLI adapter
# ---------------------------------------------------------------------------


def find_claude_cli() -> str:
    """Path of the Claude CLI: ``$MIND_CLAUDE_CLI``, PATH, then known install locations."""
    override = os.environ.get(CLAUDE_CLI_ENV)
    if override:
        return override
    found = shutil.which("claude") or os.environ.get("CLAUDE_CODE_EXECPATH")
    if found:
        return found
    # WSL / Linux: ~/.local/bin is often missing from non-login shells' PATH.
    local_bin = os.path.expanduser("~/.local/bin/claude")
    if os.path.isfile(local_bin):
        if os.environ.get("WSL_DISTRO_NAME") and not os.environ.get(CLAUDE_CLI_ENV):
            logger.warning(
                "Running under WSL with the Linux Claude CLI. "
                "The native Windows Mind server avoids the ~100x WSL CLI startup penalty; "
                "set %s to the Windows claude.exe path to use it.",
                CLAUDE_CLI_ENV,
            )
        return local_bin
    # The Windows desktop app bundles the CLI without putting it on PATH.
    bundled = glob.glob(
        os.path.join(os.environ.get("APPDATA", ""), "Claude", "claude-code", "*", "*", "claude.exe")
    )
    if bundled:
        return max(bundled, key=os.path.getmtime)
    raise SubscriptionLLMError(
        f"Claude CLI not found. Install it, or set {CLAUDE_CLI_ENV} to its full path."
    )


def claude_model_for(model: str) -> str:
    """The Claude model that stands in for a configured slug.

    ``$MIND_CLAUDE_MODEL`` wins. Otherwise a Claude slug keeps its family and anything
    else (the Gemini defaults) maps to the smallest one. CLI aliases rather than
    versioned ids, for the reason ``mind.constants`` prefers unpinned slugs.
    """
    override = os.environ.get(CLAUDE_MODEL_ENV)
    if override:
        return override
    for family in ("opus", "sonnet", "haiku"):
        if family in model:
            return family
    return "haiku"


def _child_environment(config_dir: str | None) -> dict[str, str]:
    """The CLI's environment: subscription auth only, detached from any parent session."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _BILLING_ENV
        and key not in {"CLAUDECODE", "CLAUDE_EFFORT"}
        and (key == _OAUTH_TOKEN_ENV or not key.startswith("CLAUDE_CODE_"))
    }
    if config_dir:
        # A named account must not be overridden by a token belonging to another one.
        env[CLAUDE_CONFIG_DIR_ENV] = config_dir
        env.pop(_OAUTH_TOKEN_ENV, None)
    return env


def _content_blocks(message: BaseMessage) -> list[dict]:
    if isinstance(message.content, str):
        return [{"type": "text", "text": message.content}]
    return [
        {"type": "text", "text": block} if isinstance(block, str) else block
        for block in message.content
    ]


def render_prompt(messages: list[BaseMessage]) -> tuple[str, str]:
    """``(system prompt, user prompt)`` for a one-shot CLI call.

    Blocks marked ``cache_control`` become the system prompt, which the CLI caches: that
    is the same static prefix the node layer marks for OpenRouter's cache. A
    multi-message exchange (a validation retry) is flattened to a labelled transcript.
    """
    system: list[str] = []
    turns: list[tuple[str, str]] = []
    for message in messages:
        text = ""
        for block in _content_blocks(message):
            if block.get("type") != "text":
                raise ValueError(f"Unsupported content block type: {block.get('type')!r}")
            if isinstance(message, SystemMessage) or "cache_control" in block:
                system.append(block["text"])
            else:
                text += block["text"]
        if text:
            turns.append(("assistant" if isinstance(message, AIMessage) else "user", text))

    if len(turns) == 1:
        prompt = turns[0][1]
    else:
        prompt = "\n\n".join(f"<{role}>\n{text}\n</{role}>" for role, text in turns)
        prompt += "\n\nWrite the next assistant reply, without the tags."
    return "\n\n".join(system) or DEFAULT_SYSTEM_PROMPT, prompt


def _system_prompt_file(text: str) -> str:
    """Write ``text`` to a content-named file: it can exceed Windows' command-line limit."""
    directory = Path(tempfile.gettempdir()) / "npc-mind-subscription"
    directory.mkdir(exist_ok=True)
    path = directory / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.md"
    if not path.exists():
        # Replace is atomic, so a concurrent call never reads a half-written prompt.
        staging = directory / f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
        staging.write_text(text, encoding="utf-8", newline="\n")
        os.replace(staging, path)
    return str(path)


def _stdin_message(prompt: str) -> str:
    """The prompt as one line of the CLI's streaming input.

    Streaming because in text mode the CLI stops waiting for stdin after a few seconds,
    which a worker started ahead of its call would always exceed.
    """
    message = {"role": "user", "content": [{"type": "text", "text": prompt}]}
    return json.dumps({"type": "user", "message": message}) + "\n"


def _result_payload(stdout: str) -> dict | None:
    """The final ``result`` event of the CLI's streaming output, or None if there is none."""
    for line in reversed(stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            return event
    return None


def _strip_fences(text: str) -> str:
    """Drop a markdown fence around the whole reply; anything else is left alone."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```") and "\n" in stripped:
        return stripped.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return text


def _to_message(payload: dict) -> AIMessage:
    """CLI result JSON -> AIMessage, with usage in the shape ``LLMNode`` accounts for."""
    raw = payload.get("usage") or {}
    cached = raw.get("cache_read_input_tokens") or 0
    written = raw.get("cache_creation_input_tokens") or 0
    prompt_tokens = (raw.get("input_tokens") or 0) + cached + written
    completion = raw.get("output_tokens") or 0
    structured = payload.get("structured_output")
    content = (
        json.dumps(structured)
        if structured is not None
        else _strip_fences(payload.get("result") or "")
    )
    metadata: dict[str, Any] = {
        "model_name": next(iter(payload.get("modelUsage") or {}), None),
        "duration_ms": payload.get("duration_ms"),
        # What these tokens would cost at API list prices; nothing is charged for them.
        "list_price_usd": payload.get("total_cost_usd"),
    }
    if not raw:
        return AIMessage(content=content, response_metadata=metadata)
    metadata["token_usage"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion,
        "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
    }
    return AIMessage(
        content=content,
        response_metadata=metadata,
        usage_metadata={
            "input_tokens": prompt_tokens,
            "output_tokens": completion,
            "total_tokens": prompt_tokens + completion,
            "input_token_details": {"cache_read": cached, "cache_creation": written},
        },
    )


def _schema_of(schema: dict | type) -> dict:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    if isinstance(schema, dict):
        return schema
    raise TypeError("schema must be a Pydantic model class or a JSON schema dict")


class ClaudeSubscriptionChatModel(BaseChatModel):
    """A chat model backed by ``claude -p`` and the signed-in subscription.

    The CLI has no temperature or stop-sequence control, so replies are not
    deterministic and ``stop`` is refused rather than ignored.
    """

    model: str = "haiku"
    # None inherits CLAUDE_CONFIG_DIR, or the CLI's default account when that is unset.
    config_dir: str | None = None
    effort: str = "low"
    timeout: float = 45.0

    @property
    def _llm_type(self) -> str:
        return "claude-subscription"

    @property
    def model_name(self) -> str:
        """Provider-qualified slug, so telemetry never attributes the tokens to OpenRouter."""
        return f"{constants.SUBSCRIPTION_MODEL_PREFIX}{self.model}"

    @property
    def billed_model(self) -> str:
        return self.model_name

    def _command(self, system_prompt: str, json_schema: dict | None) -> list[str]:
        command = [
            find_claude_cli(),
            "-p",
            "--input-format=stream-json",
            "--output-format=stream-json",
            "--verbose",  # the CLI requires it for streaming output
            f"--model={self.model}",
            f"--effort={self.effort}",
            # A pure completion: no tools, project instructions, hooks, MCP or saved session.
            "--tools=",
            "--setting-sources=",
            "--safe-mode",
            "--strict-mcp-config",
            "--no-session-persistence",
            f"--system-prompt-file={_system_prompt_file(system_prompt)}",
        ]
        if json_schema is not None:
            command.append(f"--json-schema={json.dumps(json_schema, separators=(',', ':'))}")
        return command

    def _resolved_config_dir(self) -> str | None:
        config_dir = self.config_dir or os.environ.get(CLAUDE_CONFIG_DIR_ENV)
        # The CLI would create a missing directory and then report "not logged in".
        if config_dir and not os.path.isdir(config_dir):
            raise SubscriptionLLMError(f"{CLAUDE_CONFIG_DIR_ENV} does not exist: {config_dir}")
        return config_dir

    @staticmethod
    def _spawn(command: list[str], config_dir: str | None) -> subprocess.Popen:
        try:
            return subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_child_environment(config_dir),
                # Away from any repository whose settings the CLI would pick up.
                cwd=tempfile.gettempdir(),
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except OSError as error:
            raise SubscriptionLLMError(f"Could not start the Claude CLI: {error}") from error

    def prewarm(self, system_prompt: str) -> bool:
        """Start a CLI process now for a coming call with this system prompt.

        Blocks while it starts, and spends no quota. False when warming is turned off.
        """
        config_dir = self._resolved_config_dir()
        command = self._command(system_prompt, None)
        return _warm_workers.prewarm(
            (config_dir, *command), lambda: self._spawn(command, config_dir)
        )

    def _run_cli(
        self,
        messages: list[BaseMessage],
        json_schema: dict | None,
        on_start: Callable[[subprocess.Popen], None] = lambda process: None,
    ) -> AIMessage:
        config_dir = self._resolved_config_dir()
        system_prompt, prompt = render_prompt(messages)
        command = self._command(system_prompt, json_schema)

        def spawn() -> subprocess.Popen:
            return self._spawn(command, config_dir)

        def exchange(process: subprocess.Popen, timeout_seconds: float) -> tuple[str, str]:
            try:
                on_start(process)
                return process.communicate(
                    _stdin_message(prompt), timeout=max(0.1, timeout_seconds)
                )
            except subprocess.TimeoutExpired as error:
                raise TimeoutError(f"Claude CLI exceeded {timeout_seconds:g} s") from error
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()

        if not _cli_slots.acquire(timeout=self.timeout):
            raise TimeoutError(f"No Claude CLI slot came free within {self.timeout:g} s")
        try:
            warm = _warm_workers.take((config_dir, *command), spawn)
            payload: dict | None = None
            stdout = ""
            stderr = ""
            if warm is not None:
                process = warm
                try:
                    stdout, stderr = exchange(
                        process, min(self.timeout, WARM_ATTEMPT_TIMEOUT_SECONDS)
                    )
                    payload = _result_payload(stdout)
                except TimeoutError:
                    # A worker that sat idle may hang on waking; retry cold with a fresh budget.
                    logger.warning("A warm Claude CLI worker timed out; starting a fresh one")
                    payload = None
                if payload is None:
                    if not stderr and not stdout:
                        logger.warning(
                            "A warm Claude CLI worker gave no reply; starting a fresh one"
                        )
                    process = spawn()
                    stdout, stderr = exchange(process, self.timeout)
                    payload = _result_payload(stdout)
            else:
                process = spawn()
                stdout, stderr = exchange(process, self.timeout)
                payload = _result_payload(stdout)
        finally:
            _cli_slots.release()

        if payload is None:
            detail = (stderr or stdout).strip()[:500]
            raise SubscriptionLLMError(f"Claude CLI exited {process.returncode}: {detail}")
        if payload.get("is_error") or process.returncode != 0:
            reason = payload.get("result") or payload.get("subtype") or "unknown error"
            raise SubscriptionLLMError(f"Claude CLI call failed: {reason}")
        return _to_message(payload)

    @staticmethod
    def _refuse_stop(stop: list[str] | None) -> None:
        if stop:
            raise ValueError("The Claude CLI does not support stop sequences")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        *,
        json_schema: dict | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._refuse_stop(stop)
        message = self._run_cli(messages, json_schema)
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        *,
        json_schema: dict | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Runs in a thread: Windows' selector event loop cannot spawn subprocesses.

        A cancelled decision kills its CLI process, since cancelling the await alone would
        leave the call running and spending quota.
        """
        self._refuse_stop(stop)
        lock = threading.Lock()
        running: list[subprocess.Popen] = []
        cancelled = False

        def on_start(process: subprocess.Popen) -> None:
            with lock:
                running.append(process)
                if cancelled:
                    process.kill()

        try:
            message = await asyncio.to_thread(self._run_cli, messages, json_schema, on_start)
        except asyncio.CancelledError:
            with lock:
                cancelled = True
                for process in running:
                    if process.poll() is None:
                        process.kill()
            raise
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self, schema: dict | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable:
        """Constrain replies to ``schema`` with the CLI's own JSON-schema enforcement.

        Returns validated model instances for a Pydantic class, dicts for a JSON schema.
        """
        if kwargs:
            raise ValueError(f"Unsupported arguments: {sorted(kwargs)}")

        def parse(message: AIMessage) -> Any:
            data = json_repair_loads(message.content)
            return data if isinstance(schema, dict) else schema.model_validate(data)

        def parse_with_raw(message: AIMessage) -> dict:
            try:
                return {"raw": message, "parsed": parse(message), "parsing_error": None}
            except ValueError as error:
                return {"raw": message, "parsed": None, "parsing_error": error}

        bound = self.bind(json_schema=_schema_of(schema))
        return bound | RunnableLambda(parse_with_raw if include_raw else parse)


# ---------------------------------------------------------------------------
# Quota regime
# ---------------------------------------------------------------------------

ABUNDANCE_SUPPLY_RATIO = 1.60
FIVE_HOUR_BREAKER_PCT = 85.0
# Usage only grows within a window, so an old reading overstates what is left.
MAX_READING_AGE_SECONDS = 6 * 3600.0
_WEEK_SECONDS = 7 * 86400.0
_SPOILAGE_WINDOW_SECONDS = 48 * 3600.0
_MIN_REMAINING_TIME_FRACTION = 6 / 168


@dataclass(frozen=True)
class ClaudePool:
    """One Claude subscription. Figures mirror ``POOL_SPECS`` in the simulation repo's
    ``tools/command_center/quota.py``, which owns them."""

    id: str
    config_dirname: str
    reserve_floor_pct: float
    weekly_target_pct: float

    @property
    def config_dir(self) -> str:
        return os.path.join(os.path.expanduser("~"), self.config_dirname)


CLAUDE_POOLS = (
    ClaudePool("c1", ".claude", reserve_floor_pct=15.0, weekly_target_pct=85.0),
    ClaudePool("c2", ".claude-simuser", reserve_floor_pct=5.0, weekly_target_pct=95.0),
)


@dataclass(frozen=True)
class PoolSupply:
    """How much of a pool's weekly quota is left relative to the time left to use it."""

    supply_ratio: float
    spoilage_harvest: bool
    five_hour_breaker: bool

    @property
    def abundant(self) -> bool:
        return not self.five_hour_breaker and (
            self.supply_ratio >= ABUNDANCE_SUPPLY_RATIO or self.spoilage_harvest
        )


def _epoch(value: Any) -> float | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def evaluate_supply(pool: ClaudePool, observation: Any, now: float) -> PoolSupply | None:
    """This pool's supply, or None when its weekly usage is not currently measured.

    ``quota.json`` holds raw readings, not a regime, so the ratio is derived here:
    ``multiplier * (ceiling - used) / (target * remaining_time_fraction)``.
    """
    if not isinstance(observation, dict) or observation.get("cleared") is True:
        return None
    used = _number(observation.get("seven_day_used_pct"))
    resets_at = _epoch(observation.get("seven_day_resets_at"))
    measured_at = _epoch(observation.get("seven_day_measured_at") or observation.get("measured_at"))
    if used is None or resets_at is None or measured_at is None:
        return None
    remaining = resets_at - now
    if not 0 < remaining <= _WEEK_SECONDS or now - measured_at > MAX_READING_AGE_SECONDS:
        return None

    # The reserve is released for the last day of the window.
    ceiling = 100.0 - (0.0 if remaining <= 86400 else pool.reserve_floor_pct)
    target = min(pool.weekly_target_pct, ceiling)
    fraction = max(_MIN_REMAINING_TIME_FRACTION, remaining / _WEEK_SECONDS)
    multiplier = _number(observation.get("allowance_multiplier")) or 1.0
    ratio = multiplier * max(0.0, ceiling - used) / (target * fraction)

    expected = target * (1 - remaining / _WEEK_SECONDS)
    spoilage = remaining <= _SPOILAGE_WINDOW_SECONDS and (
        target - used >= 25.0 or (used - expected <= -12.0 and used < ceiling)
    )

    five_hour_used = _number(observation.get("five_hour_used_pct"))
    five_hour_resets = _epoch(observation.get("five_hour_resets_at"))
    breaker = (
        five_hour_used is not None
        and five_hour_used >= FIVE_HOUR_BREAKER_PCT
        and (five_hour_resets is None or five_hour_resets > now)
    )
    return PoolSupply(ratio, spoilage, breaker)


def quota_path() -> Path:
    override = os.environ.get(QUOTA_PATH_ENV)
    return Path(override) if override else Path.home() / ".claude" / "dashboard" / "quota.json"


def _same_directory(left: str, right: str) -> bool:
    return os.path.normcase(os.path.abspath(left)) == os.path.normcase(os.path.abspath(right))


def choose_abundant_pool(path: Path | None = None, now: float | None = None) -> ClaudePool | None:
    """The Claude pool with the most spare quota, or None when none is in abundance.

    ``CLAUDE_CONFIG_DIR`` pins the account: when it is set only that pool is considered,
    so routing never spends a subscription the operator did not select. Every unreadable
    or unmeasured case is None, which callers treat as "use OpenRouter".
    """
    try:
        document = json.loads((path or quota_path()).read_text(encoding="utf-8"))
        observations = document["observations"]
        readings = {pool.id: observations.get(pool.id) for pool in CLAUDE_POOLS}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None

    pinned = os.environ.get(CLAUDE_CONFIG_DIR_ENV)
    now = time.time() if now is None else now
    abundant: list[tuple[float, ClaudePool]] = []
    for pool in CLAUDE_POOLS:
        if pinned and not _same_directory(pinned, pool.config_dir):
            continue
        supply = evaluate_supply(pool, readings[pool.id], now)
        if supply is not None and supply.abundant:
            abundant.append((supply.supply_ratio, pool))
    return max(abundant, key=lambda entry: entry[0])[1] if abundant else None


# ---------------------------------------------------------------------------
# auto routing
# ---------------------------------------------------------------------------

ROUTE_CACHE_SECONDS = 60.0
FAILURE_COOLDOWN_SECONDS = 300.0


class SupplyRoutedChatModel(BaseChatModel):
    """Subscription while quota is abundant, OpenRouter otherwise.

    Re-read about once a minute rather than fixed at construction, because a mind
    outlives a quota regime. If the subscription call itself fails, that call and the next
    few minutes go to OpenRouter.
    """

    model: str
    openrouter_factory: Callable[[], BaseChatModel]
    timeout: float = 45.0

    _openrouter: BaseChatModel | None = PrivateAttr(default=None)
    _pool: ClaudePool | None = PrivateAttr(default=None)
    _checked_at: float | None = PrivateAttr(default=None)
    _blocked_until: float = PrivateAttr(default=0.0)
    _billed_model: str | None = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "supply-routed"

    @property
    def model_name(self) -> str:
        """The configured slug. Both routes accept the same cache breakpoints."""
        return self.model

    @property
    def billed_model(self) -> str:
        """The model that served the most recent call."""
        return self._billed_model or self.model

    def _current_pool(self) -> ClaudePool | None:
        now = time.monotonic()
        if now < self._blocked_until:
            return None
        if self._checked_at is None or now - self._checked_at >= ROUTE_CACHE_SECONDS:
            pool = choose_abundant_pool()
            if pool != self._pool or self._checked_at is None:
                route = f"Claude subscription {pool.id}" if pool else "OpenRouter"
                logger.info(f"MIND_LLM_PROVIDER=auto: routing {self.model} to {route}")
            self._pool, self._checked_at = pool, now
        return self._pool

    def _claude(self, pool: ClaudePool) -> ClaudeSubscriptionChatModel:
        return ClaudeSubscriptionChatModel(
            model=claude_model_for(self.model),
            config_dir=pool.config_dir,
            timeout=self.timeout,
        )

    def _subscription(self, pool: ClaudePool) -> ClaudeSubscriptionChatModel:
        llm = self._claude(pool)
        self._billed_model = llm.model_name
        return llm

    def prewarm(self, system_prompt: str) -> bool:
        """Warm the subscription if calls currently go there; OpenRouter has nothing to warm."""
        pool = self._current_pool()
        return pool is not None and self._claude(pool).prewarm(system_prompt)

    def _paid(self) -> BaseChatModel:
        if self._openrouter is None:
            self._openrouter = self.openrouter_factory()
        self._billed_model = self.model
        return self._openrouter

    def _note_failure(self, pool: ClaudePool, error: Exception) -> None:
        self._blocked_until = time.monotonic() + FAILURE_COOLDOWN_SECONDS
        logger.warning(
            f"Claude subscription {pool.id} failed; using OpenRouter for the next "
            f"{FAILURE_COOLDOWN_SECONDS:g} s: {error}"
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        pool = self._current_pool()
        if pool is not None:
            try:
                return self._subscription(pool)._generate(messages, stop)
            except (SubscriptionLLMError, TimeoutError) as error:
                self._note_failure(pool, error)
        return self._paid()._generate(messages, stop, **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        pool = self._current_pool()
        if pool is not None:
            try:
                return await self._subscription(pool)._agenerate(messages, stop)
            except (SubscriptionLLMError, TimeoutError) as error:
                self._note_failure(pool, error)
        return await self._paid()._agenerate(messages, stop, **kwargs)

    def with_structured_output(self, schema: dict | type, **kwargs: Any) -> Runnable:
        """Routes each call, with the same fallback as a plain one.

        Not at build time: a chain is built once and outlives a quota regime. A reply that
        fails the schema raises as usual; only a failed subscription call falls back.
        """

        def invoke(value: Any) -> Any:
            pool = self._current_pool()
            if pool is not None:
                try:
                    return (
                        self._subscription(pool)
                        .with_structured_output(schema, **kwargs)
                        .invoke(value)
                    )
                except (SubscriptionLLMError, TimeoutError) as error:
                    self._note_failure(pool, error)
            return self._paid().with_structured_output(schema, **kwargs).invoke(value)

        async def ainvoke(value: Any) -> Any:
            pool = self._current_pool()
            if pool is not None:
                try:
                    llm = self._subscription(pool).with_structured_output(schema, **kwargs)
                    return await llm.ainvoke(value)
                except (SubscriptionLLMError, TimeoutError) as error:
                    self._note_failure(pool, error)
            return await self._paid().with_structured_output(schema, **kwargs).ainvoke(value)

        return RunnableLambda(invoke, afunc=ainvoke)
