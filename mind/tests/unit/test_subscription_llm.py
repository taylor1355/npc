"""The subscription providers and MIND_LLM_PROVIDER switching.

No test needs a credential or a real CLI: small Python scripts stand in for ``claude``
and ``opencode``, so the real subprocess, stdin, environment and JSON handling all run.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from mind import constants
from mind.apis import subscription_llm
from mind.apis.langchain_llm import LLM_REQUEST_TIMEOUT_SECONDS, get_llm, supports_cache_control
from mind.apis.subscription_llm import (
    CLAUDE_POOLS,
    DEFAULT_OPENCODE_MODEL,
    OPENCODE_AGENT,
    ClaudeSubscriptionChatModel,
    OpenCodeSubscriptionChatModel,
    SubscriptionLLMError,
    SupplyRoutedChatModel,
    choose_abundant_pool,
    claude_model_for,
    evaluate_supply,
    render_prompt,
)
from mind.cognitive_architecture.nodes.base import LLMNode
from mind.cognitive_architecture.observations import Observation
from mind.cognitive_architecture.state import PipelineState

C1, C2 = CLAUDE_POOLS

USAGE = {
    "input_tokens": 2,
    "cache_creation_input_tokens": 30,
    "cache_read_input_tokens": 700,
    "output_tokens": 40,
}

FAKE_CLI = """
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "reply.json"), encoding="utf-8") as handle:
    reply = json.load(handle)
system = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--system-prompt-file="))
with open(system, encoding="utf-8") as handle:
    system_text = handle.read()
record = {
    "args": sys.argv[1:],
    "stdin": sys.stdin.buffer.read().decode("utf-8"),
    "system": system_text,
    "env": dict(os.environ),
}
with open(os.path.join(here, "call.json"), "w", encoding="utf-8") as handle:
    json.dump(record, handle)
time.sleep(reply.get("sleep", 0))
with open(os.path.join(here, "finished"), "w") as handle:
    handle.write("yes")
sys.stdout.write(reply["stdout"])
sys.stderr.write(reply.get("stderr", ""))
sys.exit(reply.get("code", 0))
"""


class FakeCli:
    def __init__(self, directory: Path):
        self.directory = directory
        (directory / "fake_claude.py").write_text(FAKE_CLI, encoding="utf-8")

    def replies(self, result="ok", *, sleep=0.0, code=0, **fields):
        payload = {"is_error": False, "result": result, "usage": USAGE, **fields}
        self.replies_raw(json.dumps(payload), sleep=sleep, code=code)

    def replies_raw(self, stdout, *, sleep=0.0, code=0, stderr=""):
        (self.directory / "reply.json").write_text(
            json.dumps({"stdout": stdout, "sleep": sleep, "code": code, "stderr": stderr}),
            encoding="utf-8",
        )

    @property
    def call(self) -> dict:
        return json.loads((self.directory / "call.json").read_text(encoding="utf-8"))

    @property
    def was_called(self) -> bool:
        return (self.directory / "call.json").exists()

    @property
    def finished(self) -> bool:
        return (self.directory / "finished").exists()


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in (
        "MIND_LLM_PROVIDER",
        "MIND_CLAUDE_MODEL",
        "MIND_QUOTA_PATH",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "MIND_OPENCODE_MODEL",
        "MIND_OPENCODE_CLI",
        "MIND_OPENCODE_ATTACH_URL",
        "OPENCODE_SERVER_PASSWORD",
        "OPENCODE_SERVER_USERNAME",
    ):
        monkeypatch.delenv(name, raising=False)
    # Whether this machine has OpenCode installed must not decide a routing test.
    monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "0")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    fake = FakeCli(tmp_path)
    fake.replies()
    real_command = ClaudeSubscriptionChatModel._command

    def command(self, system_prompt, json_schema):
        built = real_command(self, system_prompt, json_schema)
        return [sys.executable, str(tmp_path / "fake_claude.py"), *built[1:]]

    monkeypatch.setenv("MIND_CLAUDE_CLI", "claude")
    monkeypatch.setattr(ClaudeSubscriptionChatModel, "_command", command)
    return fake


class Queries(BaseModel):
    queries: list[str]


class TestCliCall:
    def test_reply_and_usage_reach_the_message(self, cli):
        cli.replies("hello \u00e9")

        message = ClaudeSubscriptionChatModel().invoke("say \u00fc")

        assert message.content == "hello \u00e9"
        assert cli.call["stdin"] == "say \u00fc"
        assert message.usage_metadata["input_tokens"] == 732
        assert message.usage_metadata["total_tokens"] == 772

    def test_the_call_is_a_tool_free_completion(self, cli):
        ClaudeSubscriptionChatModel(model="sonnet").invoke("hi")

        args = cli.call["args"]
        assert "--model=sonnet" in args
        assert {"--tools=", "--safe-mode", "--strict-mcp-config"} <= set(args)

    def test_api_billing_credentials_never_reach_the_cli(self, cli, monkeypatch):
        """With an API key in its environment the CLI would bill it per token."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere")
        monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")

        ClaudeSubscriptionChatModel().invoke("hi")

        inherited = {name.upper() for name in cli.call["env"]}
        assert not inherited & {
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_BASE_URL",
            "CLAUDE_CODE_USE_BEDROCK",
        }

    def test_the_selected_account_reaches_the_cli(self, cli, monkeypatch, tmp_path):
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token-of-another-account")

        ClaudeSubscriptionChatModel().invoke("hi")

        assert cli.call["env"]["CLAUDE_CONFIG_DIR"] == str(tmp_path)
        assert "CLAUDE_CODE_OAUTH_TOKEN" not in cli.call["env"]

    def test_a_missing_config_dir_is_refused_not_created(self, cli, tmp_path):
        missing = tmp_path / "nowhere"

        with pytest.raises(SubscriptionLLMError, match="does not exist"):
            ClaudeSubscriptionChatModel(config_dir=str(missing)).invoke("hi")

        assert not missing.exists()
        assert not cli.was_called

    def test_a_cli_reported_error_raises_with_its_reason(self, cli):
        cli.replies("Not logged in", is_error=True, code=1)

        with pytest.raises(SubscriptionLLMError, match="Not logged in"):
            ClaudeSubscriptionChatModel().invoke("hi")

    def test_non_json_output_raises_with_stderr(self, cli):
        cli.replies_raw("", code=3, stderr="segfault")

        with pytest.raises(SubscriptionLLMError, match="exited 3: segfault"):
            ClaudeSubscriptionChatModel().invoke("hi")

    def test_a_call_past_its_timeout_is_killed(self, cli):
        cli.replies(sleep=30)
        started = time.monotonic()

        with pytest.raises(TimeoutError):
            ClaudeSubscriptionChatModel(timeout=1.0).invoke("hi")

        assert time.monotonic() - started < 15
        assert not cli.finished

    async def test_cancelling_a_decision_kills_its_call(self, cli):
        cli.replies(sleep=3)
        task = asyncio.create_task(ClaudeSubscriptionChatModel().ainvoke("hi"))
        while not cli.was_called:
            await asyncio.sleep(0.05)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(3.5)
        assert not cli.finished

    def test_stop_sequences_are_refused(self, cli):
        with pytest.raises(ValueError, match="stop"):
            ClaudeSubscriptionChatModel().invoke("hi", stop=["x"])


class TestPromptRendering:
    def test_cached_blocks_become_the_system_prompt(self):
        content = [
            {"type": "text", "text": "STATIC", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "dynamic"},
        ]
        assert render_prompt([HumanMessage(content=content)]) == ("STATIC", "dynamic")

    def test_a_retry_exchange_keeps_its_order_and_roles(self):
        system, prompt = render_prompt(
            [
                SystemMessage(content="rules"),
                HumanMessage(content="ask"),
                AIMessage(content="bad"),
                HumanMessage(content="fix it"),
            ]
        )
        assert system == "rules"
        assert prompt.startswith(
            "<user>\nask\n</user>\n\n<assistant>\nbad\n</assistant>\n\n<user>\nfix it\n</user>"
        )

    def test_an_image_block_is_refused(self):
        with pytest.raises(ValueError, match="image_url"):
            render_prompt([HumanMessage(content=[{"type": "image_url", "image_url": "x"}])])

    def test_a_fully_fenced_reply_is_unwrapped(self, cli):
        cli.replies('```json\n{"queries": ["a"]}\n```')
        assert ClaudeSubscriptionChatModel().invoke("hi").content == '{"queries": ["a"]}'


class TestStructuredOutput:
    def test_the_schema_is_enforced_by_the_cli_and_parsed_to_the_model(self, cli):
        cli.replies("ignored", structured_output={"queries": ["bread"]})

        parsed = (
            ClaudeSubscriptionChatModel().with_structured_output(Queries).invoke("three queries")
        )

        assert parsed == Queries(queries=["bread"])
        flag = next(a for a in cli.call["args"] if a.startswith("--json-schema="))
        assert json.loads(flag.split("=", 1)[1]) == Queries.model_json_schema()

    async def test_a_json_schema_dict_yields_a_dict(self, cli):
        cli.replies("ignored", structured_output={"queries": ["bread"]})
        llm = ClaudeSubscriptionChatModel().with_structured_output(Queries.model_json_schema())
        assert await llm.ainvoke("hi") == {"queries": ["bread"]}

    def test_a_reply_that_breaks_the_schema_raises(self, cli):
        cli.replies('{"queries": 7}')
        with pytest.raises(ValidationError):
            ClaudeSubscriptionChatModel().with_structured_output(Queries).invoke("hi")

    def test_include_raw_reports_the_parse_error_instead_of_raising(self, cli):
        cli.replies('{"queries": 7}')
        llm = ClaudeSubscriptionChatModel().with_structured_output(Queries, include_raw=True)
        result = llm.invoke("hi")
        assert result["parsed"] is None
        assert isinstance(result["parsing_error"], ValidationError)


async def test_a_pipeline_node_runs_on_the_subscription_unchanged(cli):
    """LLMNode's cache breakpoint, parsing and token accounting all work through the CLI."""
    cli.replies('{"queries": ["bread"]}')
    prefix = "RULES " * 1000
    node = LLMNode(
        ClaudeSubscriptionChatModel(),
        PromptTemplate.from_template("state: {state_text}"),
        output_model=Queries,
        static_prefix=prefix,
        cache_control=True,
    )
    state = PipelineState(observation=Observation(entity_id="npc", current_simulation_time=1))

    output = await node.call_llm(state, state_text="hungry")

    assert output == Queries(queries=["bread"])
    assert cli.call["system"] == prefix
    assert cli.call["stdin"] == "state: hungry"
    usage = state.tokens_used[node.step_name]
    assert (usage.cached_prompt_tokens, usage.cache_write_tokens) == (700, 30)
    assert usage.cache_reporting is True


# --- OpenCode Go -----------------------------------------------------------------------

FAKE_OPENCODE = """
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "opencode_reply.json"), encoding="utf-8") as handle:
    reply = json.load(handle)
record = {
    "args": sys.argv[1:],
    "stdin": sys.stdin.buffer.read().decode("utf-8"),
    "env": dict(os.environ),
}
with open(os.path.join(here, "opencode_call.json"), "w", encoding="utf-8") as handle:
    json.dump(record, handle)
time.sleep(reply["sleep"])
with open(os.path.join(here, "opencode_finished"), "w") as handle:
    handle.write("yes")
sys.stdout.buffer.write(reply["stdout"].encode("utf-8"))
sys.stderr.write(reply["stderr"])
sys.exit(reply["code"])
"""


def opencode_events(*texts: str) -> list[dict]:
    """The events opencode 1.18.29 printed for one completion, ids shortened."""
    ids = {"messageID": "msg_1", "sessionID": "ses_1"}
    tokens = {
        "total": 107,
        "input": 40,
        "output": 4,
        "reasoning": 3,
        "cache": {"write": 0, "read": 60},
    }
    parts = [
        ("step_start", {"type": "step-start"}),
        *(("text", {"type": "text", "text": text}) for text in texts),
        ("step_finish", {"type": "step-finish", "reason": "stop", "tokens": tokens, "cost": 0}),
    ]
    return [
        {"type": kind, "timestamp": 1, "sessionID": "ses_1", "part": {"id": "prt_1", **ids, **part}}
        for kind, part in parts
    ]


# Captured from the live service, response headers dropped.
OPENCODE_401 = {
    "type": "error",
    "timestamp": 1,
    "sessionID": "ses_1",
    "error": {
        "name": "APIError",
        "data": {"message": "Invalid credential", "statusCode": 401, "isRetryable": False},
    },
}


class FakeOpenCode:
    def __init__(self, directory: Path):
        self.directory = directory
        (directory / "fake_opencode.py").write_text(FAKE_OPENCODE, encoding="utf-8")

    def replies(self, *texts, sleep=0.0):
        self.emits(*opencode_events(*texts), sleep=sleep)

    def emits(self, *events, sleep=0.0, code=0, stderr=""):
        stdout = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)
        reply = {"stdout": stdout, "sleep": sleep, "code": code, "stderr": stderr}
        (self.directory / "opencode_reply.json").write_text(json.dumps(reply), encoding="utf-8")

    @property
    def call(self) -> dict:
        return json.loads((self.directory / "opencode_call.json").read_text(encoding="utf-8"))

    @property
    def was_called(self) -> bool:
        return (self.directory / "opencode_call.json").exists()

    @property
    def finished(self) -> bool:
        return (self.directory / "opencode_finished").exists()


@pytest.fixture
def opencode(tmp_path, monkeypatch):
    fake = FakeOpenCode(tmp_path)
    fake.replies("ok")
    real_command = OpenCodeSubscriptionChatModel._command

    def command(self, attach_url):
        return [
            sys.executable,
            str(tmp_path / "fake_opencode.py"),
            *real_command(self, attach_url)[1:],
        ]

    monkeypatch.setenv("MIND_OPENCODE_CLI", "opencode")
    monkeypatch.setattr(OpenCodeSubscriptionChatModel, "_command", command)
    return fake


@pytest.fixture
def opencode_server(monkeypatch):
    """A server answering ``GET /agent`` with ``agents``; records the requests it saw."""

    class Server(HTTPServer):
        agents = [{"name": "build"}, {"name": OPENCODE_AGENT}]
        seen: list = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(self.server.agents).encode())

        def log_message(self, *args):
            pass

    monkeypatch.setattr(subscription_llm, "_checked_servers", {})
    server = Server(("127.0.0.1", 0), Handler)
    server.seen = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("MIND_OPENCODE_ATTACH_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


class TestOpenCodeCall:
    def test_reply_and_usage_reach_the_message(self, opencode):
        opencode.replies("hello ", "\u00e9")

        message = OpenCodeSubscriptionChatModel().invoke("say \u00fc")

        assert message.content == "hello \u00e9"
        assert opencode.call["stdin"] == "say \u00fc"
        # OpenCode reports cached input and reasoning output outside input/output.
        assert message.usage_metadata["input_tokens"] == 100
        assert message.usage_metadata["output_tokens"] == 7
        assert message.usage_metadata["total_tokens"] == 107
        details = message.response_metadata["token_usage"]["prompt_tokens_details"]
        assert details == {"cached_tokens": 60, "cache_write_tokens": 0}

    def test_usage_is_summed_over_steps(self, opencode):
        opencode.emits(*opencode_events("a"), *opencode_events("b"))
        message = OpenCodeSubscriptionChatModel().invoke("hi")
        assert message.content == "ab"
        assert message.usage_metadata["total_tokens"] == 214

    def test_a_reply_without_usage_is_not_reported_as_free(self, opencode):
        opencode.emits(opencode_events("a")[1])
        assert OpenCodeSubscriptionChatModel().invoke("hi").usage_metadata is None

    def test_the_call_uses_our_tool_free_agent(self, opencode):
        OpenCodeSubscriptionChatModel(model="opencode-go/glm-5.4").invoke("hi")

        args = opencode.call["args"]
        assert args[:3] == ["run", "--pure", "--format=json"]
        assert "--model=opencode-go/glm-5.4" in args
        assert f"--agent={OPENCODE_AGENT}" in args
        assert not any(arg.startswith("--attach") for arg in args)
        config = json.loads(opencode.call["env"]["OPENCODE_CONFIG_CONTENT"])
        assert config["agent"][OPENCODE_AGENT]["permission"] == {"*": "deny"}

    def test_paid_keys_never_reach_the_cli(self, opencode, monkeypatch):
        paid = {"OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MISTRAL_API_KEY"}
        for name in paid | {"ANTHROPIC_AUTH_TOKEN"}:
            monkeypatch.setenv(name, "sk-secret")
        monkeypatch.setenv("OPENCODE_API_KEY", "the-subscription")

        OpenCodeSubscriptionChatModel().invoke("hi")

        inherited = {name.upper() for name in opencode.call["env"]}
        assert not inherited & (paid | {"ANTHROPIC_AUTH_TOKEN"})
        assert opencode.call["env"]["OPENCODE_API_KEY"] == "the-subscription"

    def test_the_operators_instructions_and_history_stay_out(self, opencode, monkeypatch):
        monkeypatch.setenv("PWD", str(Path(__file__).parent))
        OpenCodeSubscriptionChatModel().invoke("hi")
        assert opencode.call["env"]["OPENCODE_DISABLE_CLAUDE_CODE"] == "1"
        assert opencode.call["env"]["OPENCODE_DB"] == ":memory:"
        # OpenCode reads PWD, not the working directory, to find a project's instructions.
        assert opencode.call["env"]["PWD"] == tempfile.gettempdir()

    def test_a_rejected_key_says_how_to_fix_it(self, opencode):
        opencode.emits(OPENCODE_401, code=1)
        with pytest.raises(
            SubscriptionLLMError, match=r"Invalid credential \(HTTP 401\).*login"
        ) as exc:
            OpenCodeSubscriptionChatModel().invoke("hi")
        assert exc.value.auth_failed is True

    def test_an_unexpected_agent_in_event_stream_is_refused(self, opencode):
        events = opencode_events("ok")
        events[0]["agent"] = "build"
        opencode.emits(*events)
        with pytest.raises(SubscriptionLLMError, match="unexpected agent 'build'") as exc:
            OpenCodeSubscriptionChatModel().invoke("hi")
        assert exc.value.auth_failed is False

    @pytest.mark.parametrize("code", [0, 1])
    def test_no_reply_is_an_error_whatever_the_exit_code(self, opencode, code):
        opencode.emits(code=code, stderr="Session not found")
        with pytest.raises(SubscriptionLLMError, match=f"exited {code}: Session not found"):
            OpenCodeSubscriptionChatModel().invoke("hi")

    def test_a_call_past_its_timeout_is_killed(self, opencode):
        opencode.replies("late", sleep=30)
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="OpenCode"):
            OpenCodeSubscriptionChatModel(timeout=1.0).invoke("hi")
        assert time.monotonic() - started < 15
        assert not opencode.finished

    async def test_cancelling_a_decision_kills_its_call(self, opencode):
        opencode.replies("late", sleep=3)
        task = asyncio.create_task(OpenCodeSubscriptionChatModel().ainvoke("hi"))
        while not opencode.was_called:
            await asyncio.sleep(0.05)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(3.5)
        assert not opencode.finished

    def test_a_call_waits_for_a_free_slot(self, opencode, monkeypatch):
        slots = threading.BoundedSemaphore(1)
        monkeypatch.setattr(subscription_llm, "_opencode_slots", slots)
        with slots, pytest.raises(TimeoutError, match="slot"):
            OpenCodeSubscriptionChatModel(timeout=0.2).invoke("hi")
        assert not opencode.was_called

        OpenCodeSubscriptionChatModel().invoke("hi")
        assert slots.acquire(blocking=False), "the slot was given back"


class TestOpenCodeAttach:
    def test_a_warm_server_is_used_and_checked_once(self, opencode, opencode_server):
        llm = OpenCodeSubscriptionChatModel()
        llm.invoke("hi")
        llm.invoke("hi")

        url = f"http://127.0.0.1:{opencode_server.server_port}"
        assert f"--attach={url}" in opencode.call["args"]
        assert opencode_server.seen == [("/agent", None)]

    def test_a_server_without_our_agent_is_refused(self, opencode, opencode_server):
        """OpenCode itself would fall back to its coding agent, with file and shell tools."""
        opencode_server.agents = [{"name": "build"}]
        with pytest.raises(SubscriptionLLMError, match="opencode_serve"):
            OpenCodeSubscriptionChatModel().invoke("hi")
        assert not opencode.was_called

    def test_a_password_is_presented(self, opencode, opencode_server, monkeypatch):
        monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "pw")
        OpenCodeSubscriptionChatModel().invoke("hi")
        assert opencode_server.seen == [("/agent", "Basic b3BlbmNvZGU6cHc=")]

    def test_a_server_that_is_down_is_a_subscription_failure(self, opencode, opencode_server):
        opencode_server.shutdown()
        opencode_server.server_close()
        with pytest.raises(SubscriptionLLMError, match="No usable OpenCode server"):
            OpenCodeSubscriptionChatModel().invoke("hi")

    def test_server_check_cache_expires_after_ttl(self, opencode, opencode_server, monkeypatch):
        now = 100.0
        monkeypatch.setattr(subscription_llm.time, "monotonic", lambda: now)
        llm = OpenCodeSubscriptionChatModel()
        llm.invoke("hi")
        assert len(opencode_server.seen) == 1

        now += subscription_llm._SERVER_CHECK_TTL_SECONDS + 1.0
        opencode_server.agents = [{"name": "build"}]
        with pytest.raises(SubscriptionLLMError, match="opencode_serve"):
            llm.invoke("hi")
        assert len(opencode_server.seen) == 2

    def test_a_failed_call_evicts_the_server_from_the_check_cache(self, opencode, opencode_server):
        llm = OpenCodeSubscriptionChatModel()
        llm.invoke("hi")
        assert len(opencode_server.seen) == 1

        opencode.emits(code=1, stderr="server restarted")
        with pytest.raises(SubscriptionLLMError):
            llm.invoke("hi")

        opencode_server.agents = [{"name": "build"}]
        opencode.replies("ok")
        with pytest.raises(SubscriptionLLMError, match="opencode_serve"):
            llm.invoke("hi")
        assert len(opencode_server.seen) == 2

    async def test_agenerate_checks_attach_server_off_the_event_loop_thread(
        self, opencode, opencode_server, monkeypatch
    ):
        loop_thread_id = threading.get_ident()
        check_thread_ids: list[int] = []
        real_check = subscription_llm._check_opencode_server

        def spy_check(url: str) -> None:
            check_thread_ids.append(threading.get_ident())
            real_check(url)

        monkeypatch.setattr(subscription_llm, "_check_opencode_server", spy_check)
        message = await OpenCodeSubscriptionChatModel().ainvoke("hi")
        assert message.content == "ok"
        assert len(check_thread_ids) == 1
        assert check_thread_ids[0] != loop_thread_id


class TestOpenCodeStructuredOutput:
    async def test_the_schema_is_asked_for_and_the_reply_parsed(self, opencode):
        opencode.replies('```json\n{"queries": ["bread"]}\n```')
        llm = OpenCodeSubscriptionChatModel().with_structured_output(Queries)

        assert await llm.ainvoke("three queries") == Queries(queries=["bread"])
        prompt = opencode.call["stdin"]
        assert prompt.startswith("three queries")
        assert json.dumps(Queries.model_json_schema(), separators=(",", ":")) in prompt

    def test_a_reply_that_breaks_the_schema_raises(self, opencode):
        opencode.replies('{"queries": 7}')
        with pytest.raises(ValidationError):
            OpenCodeSubscriptionChatModel().with_structured_output(Queries).invoke("hi")


async def test_a_pipeline_node_runs_on_opencode_unchanged(opencode):
    opencode.replies('{"queries": ["bread"]}')
    prefix = "RULES " * 1000
    node = LLMNode(
        OpenCodeSubscriptionChatModel(),
        PromptTemplate.from_template("state: {state_text}"),
        output_model=Queries,
        static_prefix=prefix,
        cache_control=True,
    )
    state = PipelineState(observation=Observation(entity_id="npc", current_simulation_time=1))

    assert await node.call_llm(state, state_text="hungry") == Queries(queries=["bread"])
    assert opencode.call["stdin"] == f"{prefix}state: hungry"
    usage = state.tokens_used[node.step_name]
    assert (usage.total_tokens, usage.cached_prompt_tokens) == (107, 60)
    assert usage.cache_reporting is True


# --- quota regime ----------------------------------------------------------------------

NOW = datetime(2026, 12, 25, 15, 0, tzinfo=UTC).timestamp()
HOUR = 3600.0


def iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


def reading(used, hours_left, *, age_hours=0.1, now=NOW, **extra) -> dict:
    return {
        "seven_day_used_pct": used,
        "seven_day_resets_at": iso(now + hours_left * HOUR),
        "seven_day_measured_at": iso(now - age_hours * HOUR),
        **extra,
    }


@pytest.fixture
def quota(tmp_path, monkeypatch):
    path = tmp_path / "quota.json"
    monkeypatch.setenv("MIND_QUOTA_PATH", str(path))

    def write(**observations):
        path.write_text(json.dumps({"observations": observations}), encoding="utf-8")

    return write


class TestSupplyRegime:
    def test_ratio_is_quota_left_over_time_left(self):
        supply = evaluate_supply(C2, reading(used=0.0, hours_left=84), NOW)
        # 95 usable points against a 95-point target with half the week left.
        assert supply.supply_ratio == pytest.approx(2.0)

    @pytest.mark.parametrize(("used", "abundant"), [(19.0, True), (19.1, False)])
    def test_abundance_starts_at_1_60(self, used, abundant):
        supply = evaluate_supply(C2, reading(used=used, hours_left=84), NOW)
        assert supply.abundant is abundant

    def test_a_fresh_week_is_not_abundance(self):
        assert not evaluate_supply(C2, reading(used=0.0, hours_left=167), NOW).abundant

    def test_an_allowance_multiplier_scales_the_supply(self):
        observation = reading(used=0.0, hours_left=167, allowance_multiplier=2.0)
        assert evaluate_supply(C2, observation, NOW).abundant

    def test_quota_about_to_expire_is_a_spoilage_harvest(self):
        """70% used with 47 h left: the ratio is under 1.60, but 25 points would expire."""
        supply = evaluate_supply(C2, reading(used=70.0, hours_left=47), NOW)
        assert supply.supply_ratio < 1.60
        assert supply.spoilage_harvest and supply.abundant

    def test_the_five_hour_breaker_overrides_abundance(self):
        observation = reading(
            used=0.0,
            hours_left=40,
            five_hour_used_pct=85.0,
            five_hour_resets_at=iso(NOW + HOUR),
        )
        assert not evaluate_supply(C2, observation, NOW).abundant
        observation["five_hour_resets_at"] = iso(NOW - 60)
        assert evaluate_supply(C2, observation, NOW).abundant

    @pytest.mark.parametrize(
        "observation",
        [
            None,
            {},
            {"seven_day_used_pct": 1.0},
            reading(used=None, hours_left=40),
            reading(used=True, hours_left=40),
            reading(used=1.0, hours_left=-1),
            reading(used=1.0, hours_left=40, age_hours=7),
            reading(used=1.0, hours_left=40, cleared=True),
        ],
    )
    def test_an_unmeasured_pool_has_no_supply_rather_than_a_full_one(self, observation):
        assert evaluate_supply(C2, observation, NOW) is None


class TestPoolChoice:
    def test_the_most_abundant_pool_wins(self, quota):
        quota(c1=reading(1.0, 70), c2=reading(1.0, 30))
        assert choose_abundant_pool(now=NOW) == C2

    def test_a_pinned_account_is_never_swapped_for_another(self, quota, monkeypatch):
        quota(c1=reading(1.0, 70), c2=reading(2.0, 140))
        assert choose_abundant_pool(now=NOW) == C1
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", C2.config_dir)
        assert choose_abundant_pool(now=NOW) is None

    @pytest.mark.parametrize("text", [None, "", "{", "[]", "{}", '{"observations": 3}'])
    def test_an_unusable_file_means_no_pool(self, tmp_path, text):
        path = tmp_path / "quota.json"
        if text is not None:
            path.write_text(text, encoding="utf-8")
        assert choose_abundant_pool(path, NOW) is None


# --- provider switching ------------------------------------------------------------------


class StubPaidModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="paid"))])

    def with_structured_output(self, schema, **kwargs):
        return self | RunnableLambda(lambda message: schema(queries=[message.content]))


class TestProviderSwitch:
    @pytest.mark.parametrize("value", [None, "", "openrouter", " OpenRouter "])
    def test_openrouter_is_the_default(self, monkeypatch, value):
        if value is not None:
            monkeypatch.setenv("MIND_LLM_PROVIDER", value)
        assert isinstance(get_llm(constants.GEMINI_FLASH_LITE), ChatOpenAI)

    def test_claude_subscription(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "claude_subscription")
        llm = get_llm(constants.SONNET)
        assert isinstance(llm, ClaudeSubscriptionChatModel)
        assert llm.model == "sonnet"
        assert llm.timeout == LLM_REQUEST_TIMEOUT_SECONDS
        assert supports_cache_control(llm.model_name)

    def test_opencode(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "opencode")
        llm = get_llm(constants.SONNET)
        assert isinstance(llm, OpenCodeSubscriptionChatModel)
        assert llm.model_name == llm.billed_model == DEFAULT_OPENCODE_MODEL
        assert llm.timeout == LLM_REQUEST_TIMEOUT_SECONDS

        monkeypatch.setenv("MIND_OPENCODE_MODEL", "opencode-go/glm-5.4")
        assert get_llm(constants.SONNET).model_name == "opencode-go/glm-5.4"

    @pytest.mark.parametrize("model", ["glm-5.4", "opencode/glm-5.4", "openai/x", "opencode-go/"])
    def test_a_model_outside_the_go_plan_is_refused(self, monkeypatch, model):
        """Every other OpenCode provider bills per token."""
        monkeypatch.setenv("MIND_LLM_PROVIDER", "opencode")
        monkeypatch.setenv("MIND_OPENCODE_MODEL", model)
        with pytest.raises(ValueError, match="opencode-go/<model>"):
            get_llm(constants.SONNET)

    def test_an_unknown_provider_is_refused(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "claude")
        with pytest.raises(ValueError, match="claude_subscription"):
            get_llm(constants.SONNET)

    def test_model_mapping(self, monkeypatch):
        assert claude_model_for(constants.GEMINI_FLASH_LITE) == "haiku"
        assert claude_model_for(constants.SONNET) == "sonnet"
        monkeypatch.setenv("MIND_CLAUDE_MODEL", "opus")
        assert claude_model_for(constants.SONNET) == "opus"

    def test_the_subscription_needs_no_openrouter_key(self):
        """Neither import, construction nor server startup reads the credentials file."""
        script = """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("no keys")) as loader:
    from mind.apis.langchain_llm import get_llm
    from mind.interfaces.mcp.main import main
    get_llm("google/gemini-2.5-flash-lite")
    with patch("sys.argv", ["mind-server"]), \\
         patch("mind.interfaces.mcp.main.uvicorn.run") as serve:
        main()
    serve.assert_called_once()
    loader.assert_not_called()
"""
        environment = {
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src"),
            "MIND_LLM_PROVIDER": "claude_subscription",
        }
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr


class TestAutoRouting:
    @pytest.fixture
    def paid(self):
        return StubPaidModel()

    @pytest.fixture
    def router(self, monkeypatch, paid):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "auto")
        # The pools' real config directories may not exist on this machine.
        monkeypatch.setattr(subscription_llm.os.path, "isdir", lambda path: True)
        monkeypatch.setattr(
            "mind.apis.langchain_llm._get_openrouter_llm", lambda model, temperature: paid
        )
        llm = get_llm(constants.GEMINI_FLASH_LITE)
        assert isinstance(llm, SupplyRoutedChatModel)
        return llm

    @pytest.mark.parametrize("hours_left", [None, 167])
    async def test_without_measured_abundance_calls_go_to_openrouter(
        self, router, paid, quota, cli, hours_left
    ):
        if hours_left is not None:
            quota(c2=reading(1.0, hours_left, now=time.time()))

        assert (await router.ainvoke("hi")).content == "paid"
        assert not cli.was_called
        assert router.billed_model == constants.GEMINI_FLASH_LITE

    async def test_abundance_routes_to_the_abundant_account(self, router, paid, quota, cli):
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("free")

        assert (await router.ainvoke("hi")).content == "free"
        assert paid.calls == 0
        assert cli.call["env"]["CLAUDE_CONFIG_DIR"] == C1.config_dir
        assert router.billed_model == "claude-subscription/haiku"

    async def test_a_living_mind_follows_a_regime_change(
        self, router, paid, quota, cli, monkeypatch
    ):
        monkeypatch.setattr(subscription_llm, "ROUTE_CACHE_SECONDS", 0.0)
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("free")
        assert (await router.ainvoke("hi")).content == "free"

        quota(c1=reading(84.0, 100, now=time.time()))
        assert (await router.ainvoke("hi")).content == "paid"

    async def test_a_failing_subscription_falls_back_and_is_left_alone(
        self, router, paid, quota, cli
    ):
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("limit reached", is_error=True, code=1)
        assert (await router.ainvoke("hi")).content == "paid"

        cli.replies("free")
        assert (await router.ainvoke("hi")).content == "paid"
        assert paid.calls == 2

    @pytest.mark.parametrize("asynchronous", [True, False])
    async def test_a_structured_chain_is_routed_per_call_with_the_same_fallback(
        self, router, paid, quota, cli, monkeypatch, asynchronous
    ):
        monkeypatch.setattr(subscription_llm, "ROUTE_CACHE_SECONDS", 0.0)
        chain = router.with_structured_output(Queries)

        async def ask() -> list[str]:
            reply = await chain.ainvoke("hi") if asynchronous else chain.invoke("hi")
            return reply.queries

        assert await ask() == ["paid"], "nothing measured yet"
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("ignored", structured_output={"queries": ["free"]})
        assert await ask() == ["free"]
        cli.replies("limit reached", is_error=True, code=1)
        assert await ask() == ["paid"]
        assert paid.calls == 2

    async def test_opencode_serves_calls_before_openrouter_does(
        self, router, paid, quota, cli, opencode, monkeypatch
    ):
        monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "1")
        opencode.replies("go")

        assert (await router.ainvoke("hi")).content == "go"
        assert router.invoke("hi").content == "go"
        assert router.billed_model == DEFAULT_OPENCODE_MODEL
        assert paid.calls == 0
        assert not cli.was_called

    async def test_claude_headroom_is_spent_before_opencode(
        self, router, paid, quota, cli, opencode, monkeypatch
    ):
        monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "1")
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("free")

        assert (await router.ainvoke("hi")).content == "free"
        assert not opencode.was_called

    async def test_each_failing_subscription_hands_over_to_the_next(
        self, router, paid, quota, cli, opencode, monkeypatch
    ):
        monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "1")
        quota(c1=reading(1.0, 40, now=time.time()))
        cli.replies("limit reached", is_error=True, code=1)
        opencode.replies("go")
        assert (await router.ainvoke("hi")).content == "go"

        opencode.emits(OPENCODE_401, code=1)
        assert (await router.ainvoke("hi")).content == "paid"
        assert router.billed_model == constants.GEMINI_FLASH_LITE

        opencode.replies("go")
        assert (await router.ainvoke("hi")).content == "paid", "both are cooling down"

    async def test_a_structured_chain_uses_opencode_too(
        self, router, paid, quota, cli, opencode, monkeypatch
    ):
        monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "1")
        opencode.replies('{"queries": ["go"]}')
        chain = router.with_structured_output(Queries)
        assert (await chain.ainvoke("hi")).queries == ["go"]
        assert chain.invoke("hi").queries == ["go"]
        assert paid.calls == 0

    def test_unset_the_fallback_depends_on_an_installed_cli(self, monkeypatch, tmp_path):
        monkeypatch.delenv("MIND_OPENCODE_FALLBACK")
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
        assert not subscription_llm.opencode_fallback_enabled()
        monkeypatch.setenv("MIND_OPENCODE_CLI", "opencode")
        assert subscription_llm.opencode_fallback_enabled()

    @pytest.mark.parametrize("mode", ["sync", "async", "structured_sync", "structured_async"])
    async def test_unauthenticated_opencode_falls_back_and_skips_cli_on_next_call(
        self, router, paid, quota, cli, opencode, monkeypatch, mode
    ):
        monkeypatch.delenv("MIND_OPENCODE_FALLBACK")
        opencode.emits(OPENCODE_401, code=1)

        if mode == "sync":
            assert router.invoke("hi").content == "paid"
        elif mode == "async":
            assert (await router.ainvoke("hi")).content == "paid"
        elif mode == "structured_sync":
            assert router.with_structured_output(Queries).invoke("hi").queries == ["paid"]
        else:
            assert (await router.with_structured_output(Queries).ainvoke("hi")).queries == ["paid"]

        assert opencode.was_called
        assert router.billed_model == constants.GEMINI_FLASH_LITE
        blocked_until = router._blocked_until[subscription_llm.ROUTE_OPENCODE]
        remaining = blocked_until - time.monotonic()
        assert remaining > subscription_llm.FAILURE_COOLDOWN_SECONDS
        assert remaining <= subscription_llm.AUTH_FAILURE_COOLDOWN_SECONDS

        # Remove the call marker so call 2 proves zero CLI invocations occurred.
        (opencode.directory / "opencode_call.json").unlink()
        opencode.replies("go")

        if mode == "sync":
            assert router.invoke("hi").content == "paid"
        elif mode == "async":
            assert (await router.ainvoke("hi")).content == "paid"
        elif mode == "structured_sync":
            assert router.with_structured_output(Queries).invoke("hi").queries == ["paid"]
        else:
            assert (await router.with_structured_output(Queries).ainvoke("hi")).queries == ["paid"]

        assert not opencode.was_called
        assert paid.calls == 2
        assert router.billed_model == constants.GEMINI_FLASH_LITE

    def test_current_pool_does_not_log_opencode_while_opencode_is_blocked(
        self, router, paid, quota, cli, opencode, monkeypatch
    ):
        monkeypatch.setenv("MIND_OPENCODE_FALLBACK", "1")
        monkeypatch.setattr(subscription_llm, "ROUTE_CACHE_SECONDS", 0.0)
        messages: list[str] = []
        monkeypatch.setattr(subscription_llm.logger, "info", lambda msg: messages.append(str(msg)))

        opencode.emits(OPENCODE_401, code=1)
        assert router.invoke("hi").content == "paid"

        messages.clear()
        router._checked_at = None
        router._current_pool()
        assert messages == [f"MIND_LLM_PROVIDER=auto: routing {router.model} to OpenRouter"]
