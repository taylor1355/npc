"""Run minds on a flat-rate subscription instead of paid OpenRouter calls.

Three chat models live here:

- ``ClaudeSubscriptionChatModel`` sends each call through the headless Claude CLI
  (``claude -p --output-format json``), which bills the subscription signed in under
  ``CLAUDE_CONFIG_DIR``. No API key is read, and any that is set is withheld from the
  child process so a call can never fall through to per-token API billing.
- ``OpenCodeSubscriptionChatModel`` sends each call through ``opencode run --format json``
  on the OpenCode Go subscription, under the same rule about API keys.
- ``SupplyRoutedChatModel`` (``MIND_LLM_PROVIDER=auto``) decides per call: the Claude
  subscription while ``choose_abundant_pool`` finds spare quota, then OpenCode Go when it
  is available, OpenRouter otherwise.

Importing this module reads no credentials, spawns nothing and needs no CLI installed.
"""

import asyncio
import base64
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
import urllib.request
from collections.abc import Callable, Iterator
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
    """A subscription CLI could not produce a reply (missing, signed out, over quota, ...)."""

    def __init__(self, message: str, *, auth_failed: bool = False) -> None:
        super().__init__(message)
        self.auth_failed = auth_failed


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


def _run_process(
    name: str,
    command: list[str],
    prompt: str,
    *,
    env: dict[str, str],
    slots: threading.BoundedSemaphore,
    timeout: float,
    on_start: Callable[[subprocess.Popen], None],
) -> tuple[str, str, int]:
    """``(stdout, stderr, exit code)`` of one CLI call; ``timeout`` includes the slot wait."""
    deadline = time.monotonic() + timeout
    if not slots.acquire(timeout=timeout):
        raise TimeoutError(f"No {name} slot came free within {timeout:g} s")
    try:
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                # Away from any repository whose settings the CLI would pick up.
                cwd=tempfile.gettempdir(),
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        except OSError as error:
            raise SubscriptionLLMError(f"Could not start the {name}: {error}") from error
        try:
            on_start(process)
            stdout, stderr = process.communicate(
                prompt, timeout=max(0.1, deadline - time.monotonic())
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(f"{name} exceeded {timeout:g} s") from error
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
    finally:
        slots.release()
    return stdout, stderr, process.returncode


class _CliChatModel(BaseChatModel):
    """A chat model whose every call is one CLI process.

    The CLIs have no temperature or stop-sequence control, so replies are not
    deterministic and ``stop`` is refused rather than ignored.
    """

    timeout: float = 45.0

    @property
    def billed_model(self) -> str:
        return self.model_name

    def _run_cli(
        self,
        messages: list[BaseMessage],
        json_schema: dict | None,
        on_start: Callable[[subprocess.Popen], None] = lambda process: None,
    ) -> AIMessage:
        raise NotImplementedError

    @staticmethod
    def _refuse_stop(stop: list[str] | None) -> None:
        if stop:
            raise ValueError("Subscription CLIs do not support stop sequences")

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
        """Constrain replies to ``schema``, by whatever means ``_run_cli`` has for it.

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


class ClaudeSubscriptionChatModel(_CliChatModel):
    """A chat model backed by ``claude -p`` and the signed-in subscription."""

    model: str = "haiku"
    # None inherits CLAUDE_CONFIG_DIR, or the CLI's default account when that is unset.
    config_dir: str | None = None
    effort: str = "low"

    @property
    def _llm_type(self) -> str:
        return "claude-subscription"

    @property
    def model_name(self) -> str:
        """Provider-qualified slug, so telemetry never attributes the tokens to OpenRouter."""
        return f"{constants.SUBSCRIPTION_MODEL_PREFIX}{self.model}"

    def _command(self, system_prompt: str, json_schema: dict | None) -> list[str]:
        command = [
            find_claude_cli(),
            "-p",
            "--output-format=json",
            f"--model={self.model}",
            f"--effort={self.effort}",
            # A pure completion: no tools, project instructions, hooks, MCP or saved session.
            "--tools=",
            "--safe-mode",
            "--strict-mcp-config",
            "--no-session-persistence",
            f"--system-prompt-file={_system_prompt_file(system_prompt)}",
        ]
        if json_schema is not None:
            command.append(f"--json-schema={json.dumps(json_schema, separators=(',', ':'))}")
        return command

    def _run_cli(
        self,
        messages: list[BaseMessage],
        json_schema: dict | None,
        on_start: Callable[[subprocess.Popen], None] = lambda process: None,
    ) -> AIMessage:
        config_dir = self.config_dir or os.environ.get(CLAUDE_CONFIG_DIR_ENV)
        # The CLI would create a missing directory and then report "not logged in".
        if config_dir and not os.path.isdir(config_dir):
            raise SubscriptionLLMError(f"{CLAUDE_CONFIG_DIR_ENV} does not exist: {config_dir}")

        system_prompt, prompt = render_prompt(messages)
        stdout, stderr, returncode = _run_process(
            "Claude CLI",
            self._command(system_prompt, json_schema),
            prompt,
            env=_child_environment(config_dir),
            slots=_cli_slots,
            timeout=self.timeout,
            on_start=on_start,
        )
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict):
            detail = (stderr or stdout).strip()[:500]
            raise SubscriptionLLMError(f"Claude CLI exited {returncode}: {detail}")
        if payload.get("is_error") or returncode != 0:
            reason = payload.get("result") or payload.get("subtype") or "unknown error"
            raise SubscriptionLLMError(f"Claude CLI call failed: {reason}")
        return _to_message(payload)


# ---------------------------------------------------------------------------
# OpenCode Go
# ---------------------------------------------------------------------------

OPENCODE_CLI_ENV = "MIND_OPENCODE_CLI"
OPENCODE_MODEL_ENV = "MIND_OPENCODE_MODEL"
OPENCODE_ATTACH_ENV = "MIND_OPENCODE_ATTACH_URL"
OPENCODE_FALLBACK_ENV = "MIND_OPENCODE_FALLBACK"
DEFAULT_OPENCODE_MODEL = f"{constants.OPENCODE_MODEL_PREFIX}kimi-k3.1-pro"

MAX_CONCURRENT_OPENCODE_CALLS = int(os.environ.get("MIND_OPENCODE_MAX_CALLS", "6"))
_opencode_slots = threading.BoundedSemaphore(MAX_CONCURRENT_OPENCODE_CALLS)

# OpenCode's default agent is a coding assistant: 30 KB of system prompt and ten tools
# that can edit files. This one is a plain completion.
OPENCODE_AGENT = "npc-mind"
OPENCODE_CONFIG = {
    "agent": {
        OPENCODE_AGENT: {
            "mode": "primary",
            "prompt": DEFAULT_SYSTEM_PROMPT,
            "permission": {"*": "deny"},
        }
    },
    "share": "disabled",
    "autoupdate": False,
}


def find_opencode_cli() -> str:
    """Path of the OpenCode CLI: ``$MIND_OPENCODE_CLI``, PATH, then the Windows installer's."""
    override = os.environ.get(OPENCODE_CLI_ENV)
    if override:
        return override
    found = shutil.which("opencode")
    if found:
        return found
    installed = glob.glob(
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""), "Programs", "OpenCode", "*", "opencode.exe"
        )
    )
    if installed:
        return max(installed, key=os.path.getmtime)
    raise SubscriptionLLMError(
        f"OpenCode CLI not found. Install it, or set {OPENCODE_CLI_ENV} to its full path."
    )


def opencode_model() -> str:
    """``$MIND_OPENCODE_MODEL`` or the default. Only Go models: other providers bill per token."""
    model = os.environ.get(OPENCODE_MODEL_ENV, "").strip() or DEFAULT_OPENCODE_MODEL
    prefix = constants.OPENCODE_MODEL_PREFIX
    if not model.startswith(prefix) or model == prefix:
        raise ValueError(f"{OPENCODE_MODEL_ENV}={model!r} must look like {prefix}<model>")
    return model


def opencode_fallback_enabled() -> bool:
    """Whether ``auto`` may use OpenCode Go: ``$MIND_OPENCODE_FALLBACK``, else if installed."""
    setting = os.environ.get(OPENCODE_FALLBACK_ENV, "").strip().lower()
    if setting:
        return setting not in {"0", "false", "no", "off"}
    try:
        find_opencode_cli()
    except SubscriptionLLMError:
        return False
    return True


def _opencode_environment() -> dict[str, str]:
    """The CLI's environment: no per-token credential, no personal instructions or history."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _BILLING_ENV
        # OPENCODE_API_KEY is the Go subscription's own key, not a per-token one.
        and (key.upper() == "OPENCODE_API_KEY" or not key.upper().endswith("_API_KEY"))
    }
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(OPENCODE_CONFIG)
    # Without this the operator's ~/.claude/CLAUDE.md is sent along with every prompt.
    env["OPENCODE_DISABLE_CLAUDE_CODE"] = "1"
    # Every run is saved as a session; keep a village's out of the operator's history.
    env["OPENCODE_DB"] = ":memory:"
    # OpenCode believes PWD over its real working directory, and would load the project
    # instructions and config of whatever repository the mind was started from.
    env["PWD"] = tempfile.gettempdir()
    return env


_SERVER_CHECK_TTL_SECONDS = 30.0
_MAX_CHECKED_SERVERS = 64
# Server URL -> monotonic timestamp of the last successful /agent check.
_checked_servers: dict[str, float] = {}


def _check_opencode_server(url: str) -> None:
    """Refuse a server without our agent: OpenCode would silently use its coding agent.

    Performs synchronous ``urlopen`` I/O and is called exclusively from
    ``OpenCodeSubscriptionChatModel._run_cli``, which ``_CliChatModel._agenerate`` runs
    inside ``asyncio.to_thread`` so the event loop is never blocked.
    """
    now = time.monotonic()
    checked_at = _checked_servers.get(url)
    if checked_at is not None and now - checked_at < _SERVER_CHECK_TTL_SECONDS:
        return
    request = urllib.request.Request(f"{url.rstrip('/')}/agent")
    password = os.environ.get("OPENCODE_SERVER_PASSWORD")
    if password:
        user = os.environ.get("OPENCODE_SERVER_USERNAME") or "opencode"
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            names = {agent["name"] for agent in json.load(response)}
    except (OSError, ValueError, KeyError, TypeError) as error:
        _checked_servers.pop(url, None)
        raise SubscriptionLLMError(f"No usable OpenCode server at {url}: {error}") from error
    if OPENCODE_AGENT not in names:
        _checked_servers.pop(url, None)
        raise SubscriptionLLMError(
            f"The OpenCode server at {url} has no {OPENCODE_AGENT!r} agent. Start it with "
            "`python -m mind.apis.opencode_serve`."
        )
    checked_now = time.monotonic()
    expired = [
        cached_url
        for cached_url, ts in _checked_servers.items()
        if checked_now - ts >= _SERVER_CHECK_TTL_SECONDS
    ]
    for cached_url in expired:
        _checked_servers.pop(cached_url, None)
    while len(_checked_servers) >= _MAX_CHECKED_SERVERS:
        oldest = min(_checked_servers, key=_checked_servers.__getitem__)
        _checked_servers.pop(oldest, None)
    _checked_servers[url] = checked_now


def _opencode_message(stdout: str, stderr: str, returncode: int, model: str) -> AIMessage:
    """``opencode run --format json`` events -> AIMessage.

    One JSON object per line. ``text`` parts carry the reply, ``step_finish`` the usage and
    ``error`` a failure; the shapes are those of OpenCode 1.18.29.
    """
    text: list[str] = []
    steps: list[dict] = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        part = event.get("part") or {}
        event_agent = event.get("agent") or (part.get("agent") if isinstance(part, dict) else None)
        if isinstance(event_agent, str) and event_agent and event_agent != OPENCODE_AGENT:
            raise SubscriptionLLMError(
                f"OpenCode ran with unexpected agent {event_agent!r} (expected {OPENCODE_AGENT!r})"
            )
        if event.get("type") == "error":
            error = event.get("error") or {}
            data = error.get("data") or {}
            reason = data.get("message") or error.get("name") or "unknown error"
            status = data.get("statusCode")
            if status:
                reason += f" (HTTP {status})"
            if status == 401:
                reason += "; sign in again with `opencode auth login`"
            raise SubscriptionLLMError(f"OpenCode call failed: {reason}", auth_failed=status == 401)
        if event.get("type") == "text":
            text.append(part.get("text") or "")
        elif event.get("type") == "step_finish":
            steps.append(part)
    if returncode != 0 or not "".join(text).strip():
        detail = (stderr or stdout).strip()[-500:] or "no reply"
        raise SubscriptionLLMError(f"OpenCode exited {returncode}: {detail}")

    content = _strip_fences("".join(text))
    metadata: dict[str, Any] = {"model_name": model}
    usages = [step["tokens"] for step in steps if step.get("tokens")]
    if not usages:
        return AIMessage(content=content, response_metadata=metadata)

    def total(field: str) -> int:
        return sum(usage.get(field) or 0 for usage in usages)

    def cache(field: str) -> int:
        return sum((usage.get("cache") or {}).get(field) or 0 for usage in usages)

    # OpenCode counts cached input and reasoning output apart from ``input``/``output``.
    cached, written, reasoning = cache("read"), cache("write"), total("reasoning")
    prompt_tokens = total("input") + cached + written
    completion = total("output") + reasoning
    metadata["finish_reason"] = steps[-1].get("reason")
    metadata["list_price_usd"] = sum(step.get("cost") or 0 for step in steps)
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
            "output_token_details": {"reasoning": reasoning},
        },
    )


class OpenCodeSubscriptionChatModel(_CliChatModel):
    """A chat model backed by ``opencode run`` and the OpenCode Go subscription.

    With ``attach_url`` the call goes to a running server instead of starting one. That
    server's environment then decides which credentials are used, so start it with
    ``python -m mind.apis.opencode_serve``.
    """

    model: str = DEFAULT_OPENCODE_MODEL
    # None reads MIND_OPENCODE_ATTACH_URL; unset means a self-contained process per call.
    attach_url: str | None = None

    @property
    def _llm_type(self) -> str:
        return "opencode-subscription"

    @property
    def model_name(self) -> str:
        return self.model

    def _command(self, attach_url: str | None) -> list[str]:
        command = [
            find_opencode_cli(),
            "run",
            "--pure",
            "--format=json",
            f"--model={self.model}",
            f"--agent={OPENCODE_AGENT}",
            # A given title saves the extra model call that would write one.
            "--title=npc-mind",
        ]
        if attach_url:
            command.append(f"--attach={attach_url}")
        return command

    def _run_cli(
        self,
        messages: list[BaseMessage],
        json_schema: dict | None,
        on_start: Callable[[subprocess.Popen], None] = lambda process: None,
    ) -> AIMessage:
        attach_url = self.attach_url or os.environ.get(OPENCODE_ATTACH_ENV, "").strip() or None
        if attach_url:
            _check_opencode_server(attach_url)

        # The agent's system prompt is fixed, so an attached server can serve any node. The
        # static prefix still leads the message, where providers' prefix caches look for it.
        system_prompt, prompt = render_prompt(messages)
        if system_prompt != DEFAULT_SYSTEM_PROMPT:
            prompt = f"{system_prompt}\n\n{prompt}"
        if json_schema is not None:
            prompt += (
                "\n\nReply with ONLY one raw JSON value matching this JSON schema:\n"
                + json.dumps(json_schema, separators=(",", ":"))
            )
        try:
            stdout, stderr, returncode = _run_process(
                "OpenCode CLI",
                self._command(attach_url),
                prompt,
                env=_opencode_environment(),
                slots=_opencode_slots,
                timeout=self.timeout,
                on_start=on_start,
            )
            return _opencode_message(stdout, stderr, returncode, self.model)
        except Exception:
            if attach_url:
                _checked_servers.pop(attach_url, None)
            raise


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
AUTH_FAILURE_COOLDOWN_SECONDS = 3600.0
ROUTE_CLAUDE = "Claude subscription"
ROUTE_OPENCODE = "OpenCode Go"


class SupplyRoutedChatModel(BaseChatModel):
    """Claude subscription while quota is abundant, then OpenCode Go, then OpenRouter.

    Re-read about once a minute rather than fixed at construction, because a mind
    outlives a quota regime. A subscription whose call fails is skipped for the next few
    minutes, starting with that call.
    """

    model: str
    openrouter_factory: Callable[[], BaseChatModel]
    timeout: float = 45.0

    _openrouter: BaseChatModel | None = PrivateAttr(default=None)
    _pool: ClaudePool | None = PrivateAttr(default=None)
    _checked_at: float | None = PrivateAttr(default=None)
    # Route name -> when it may be tried again.
    _blocked_until: dict[str, float] = PrivateAttr(default_factory=dict)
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
        if self._checked_at is None or now - self._checked_at >= ROUTE_CACHE_SECONDS:
            pool = choose_abundant_pool()
            if pool != self._pool or self._checked_at is None:
                if pool:
                    route = f"Claude subscription {pool.id}"
                elif (
                    now >= self._blocked_until.get(ROUTE_OPENCODE, 0.0)
                    and opencode_fallback_enabled()
                ):
                    route = ROUTE_OPENCODE
                else:
                    route = "OpenRouter"
                logger.info(f"MIND_LLM_PROVIDER=auto: routing {self.model} to {route}")
            self._pool, self._checked_at = pool, now
        return self._pool

    def _subscriptions(self) -> Iterator[tuple[str, _CliChatModel]]:
        """The subscriptions to try, in order; the caller asks for the next on a failure."""
        now = time.monotonic()
        if now >= self._blocked_until.get(ROUTE_CLAUDE, 0.0):
            pool = self._current_pool()
            if pool is not None:
                yield (
                    ROUTE_CLAUDE,
                    ClaudeSubscriptionChatModel(
                        model=claude_model_for(self.model),
                        config_dir=pool.config_dir,
                        timeout=self.timeout,
                    ),
                )
        if now >= self._blocked_until.get(ROUTE_OPENCODE, 0.0) and opencode_fallback_enabled():
            yield (
                ROUTE_OPENCODE,
                OpenCodeSubscriptionChatModel(model=opencode_model(), timeout=self.timeout),
            )

    def _paid(self) -> BaseChatModel:
        if self._openrouter is None:
            self._openrouter = self.openrouter_factory()
        return self._openrouter

    def _note_failure(self, route: str, error: Exception) -> None:
        cooldown = (
            AUTH_FAILURE_COOLDOWN_SECONDS
            if isinstance(error, SubscriptionLLMError) and error.auth_failed
            else FAILURE_COOLDOWN_SECONDS
        )
        self._blocked_until[route] = time.monotonic() + cooldown
        logger.warning(f"{route} failed; skipping it for {cooldown:g} s: {error}")

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        for route, llm in self._subscriptions():
            try:
                result = llm._generate(messages, stop)
            except (SubscriptionLLMError, TimeoutError) as error:
                self._note_failure(route, error)
            else:
                self._billed_model = llm.model_name
                return result
        result = self._paid()._generate(messages, stop, **kwargs)
        self._billed_model = self.model
        return result

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        for route, llm in self._subscriptions():
            try:
                result = await llm._agenerate(messages, stop)
            except (SubscriptionLLMError, TimeoutError) as error:
                self._note_failure(route, error)
            else:
                self._billed_model = llm.model_name
                return result
        result = await self._paid()._agenerate(messages, stop, **kwargs)
        self._billed_model = self.model
        return result

    def with_structured_output(self, schema: dict | type, **kwargs: Any) -> Runnable:
        """Routes each call, with the same fallback as a plain one.

        Not at build time: a chain is built once and outlives a quota regime. A reply that
        fails the schema raises as usual; only a failed subscription call falls back.
        """

        def invoke(value: Any) -> Any:
            for route, llm in self._subscriptions():
                try:
                    result = llm.with_structured_output(schema, **kwargs).invoke(value)
                except (SubscriptionLLMError, TimeoutError) as error:
                    self._note_failure(route, error)
                else:
                    self._billed_model = llm.model_name
                    return result
            result = self._paid().with_structured_output(schema, **kwargs).invoke(value)
            self._billed_model = self.model
            return result

        async def ainvoke(value: Any) -> Any:
            for route, llm in self._subscriptions():
                try:
                    result = await llm.with_structured_output(schema, **kwargs).ainvoke(value)
                except (SubscriptionLLMError, TimeoutError) as error:
                    self._note_failure(route, error)
                else:
                    self._billed_model = llm.model_name
                    return result
            result = await self._paid().with_structured_output(schema, **kwargs).ainvoke(value)
            self._billed_model = self.model
            return result

        return RunnableLambda(invoke, afunc=ainvoke)
