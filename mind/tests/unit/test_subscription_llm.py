"""The Claude-subscription provider and MIND_LLM_PROVIDER switching.

No test needs a credential or the real CLI: a small Python script stands in for
``claude``, so the real subprocess, stdin, environment and JSON handling all run.
"""

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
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
from mind.apis.langchain_llm import (
    LLM_REQUEST_TIMEOUT_SECONDS,
    OLLAMA_DEFAULT_BASE_URL,
    PROVIDER_LOCAL,
    get_llm,
    llm_provider,
    supports_cache_control,
)
from mind.apis.subscription_llm import (
    CLAUDE_POOLS,
    ClaudeSubscriptionChatModel,
    SubscriptionLLMError,
    SupplyRoutedChatModel,
    choose_abundant_pool,
    claude_model_for,
    evaluate_supply,
    find_claude_cli,
    render_prompt,
)
from mind.apis.warm_workers import WarmWorkerPool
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
with open(os.path.join(here, "starts"), "a") as handle:
    handle.write(f"{os.getpid()}\\n")
if reply.get("die_idle"):
    sys.exit(9)
line = sys.stdin.buffer.readline().decode("utf-8")
if not line:
    sys.exit(0)
message = json.loads(line)["message"]
# A worker waits a while between starting and being asked: answer with the current reply.
with open(os.path.join(here, "reply.json"), encoding="utf-8") as handle:
    reply = json.load(handle)
record = {
    "pid": os.getpid(),
    "args": sys.argv[1:],
    "stdin": message["content"][0]["text"],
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
        payload = {"type": "result", "is_error": False, "result": result, "usage": USAGE, **fields}
        events = [{"type": "system", "subtype": "init"}, {"type": "assistant"}, payload]
        self.replies_raw("\n".join(map(json.dumps, events)), sleep=sleep, code=code)

    def replies_raw(self, stdout, *, sleep=0.0, code=0, stderr=""):
        (self.directory / "reply.json").write_text(
            json.dumps({"stdout": stdout, "sleep": sleep, "code": code, "stderr": stderr}),
            encoding="utf-8",
        )

    @property
    def call(self) -> dict:
        return json.loads((self.directory / "call.json").read_text(encoding="utf-8"))

    @property
    def starts(self) -> list[int]:
        """The pid of every process started, whether or not it was ever asked anything."""
        path = self.directory / "starts"
        return [int(pid) for pid in path.read_text().split()] if path.exists() else []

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
        "MIND_ALLOW_PAID",
        "MIND_CLAUDE_MODEL",
        "MIND_QUOTA_PATH",
        "MIND_LOCAL_MODEL",
        "MIND_LOCAL_BASE_URL",
        "MIND_LOCAL_REASONING_EFFORT",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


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
    pool = WarmWorkerPool(size=2, idle_seconds=60)
    monkeypatch.setattr(subscription_llm, "_warm_workers", pool)
    yield fake
    pool.close()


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


def eventually(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition never became true"
        time.sleep(0.02)


class TestWarmWorkers:
    PROMPT = [SystemMessage(content="RULES"), HumanMessage(content="hi")]

    def warm(self, cli, llm, starts=1):
        assert llm.prewarm("RULES") is True
        eventually(lambda: len(cli.starts) == starts)

    def test_a_call_uses_the_process_started_for_it(self, cli):
        llm = ClaudeSubscriptionChatModel()
        self.warm(cli, llm)
        cli.replies("from the worker")

        assert llm.invoke(self.PROMPT).content == "from the worker"
        assert cli.call["pid"] == cli.starts[0]
        assert cli.call["system"] == "RULES"

    def test_a_worker_answers_once_so_no_context_carries_over(self, cli):
        llm = ClaudeSubscriptionChatModel()
        self.warm(cli, llm)
        llm.invoke(self.PROMPT)
        first = cli.call["pid"]
        eventually(lambda: subscription_llm._warm_workers.idle_count() == 1)

        llm.invoke(self.PROMPT)

        assert cli.call["pid"] != first

    def test_a_cold_call_leaves_nothing_running(self, cli):
        ClaudeSubscriptionChatModel().invoke(self.PROMPT)
        assert len(cli.starts) == 1
        assert subscription_llm._warm_workers.idle_count() == 0

    @pytest.mark.parametrize(
        "other",
        [
            lambda tmp_path: (ClaudeSubscriptionChatModel(model="sonnet"), "RULES"),
            lambda tmp_path: (ClaudeSubscriptionChatModel(config_dir=str(tmp_path)), "RULES"),
            lambda tmp_path: (ClaudeSubscriptionChatModel(), "OTHER RULES"),
        ],
        ids=["model", "account", "system prompt"],
    )
    def test_a_worker_is_never_used_for_a_different_call(self, cli, tmp_path, other):
        self.warm(cli, ClaudeSubscriptionChatModel())
        llm, system = other(tmp_path)

        llm.invoke([SystemMessage(content=system), HumanMessage(content="hi")])

        assert cli.call["pid"] != cli.starts[0]
        assert cli.call["system"] == system

    def test_a_worker_that_died_idle_costs_nothing_but_a_cold_start(self, cli):
        cli.replies_raw("", code=0)
        reply = json.loads((cli.directory / "reply.json").read_text(encoding="utf-8"))
        (cli.directory / "reply.json").write_text(json.dumps({**reply, "die_idle": True}))
        llm = ClaudeSubscriptionChatModel()
        self.warm(cli, llm)
        cli.replies("fresh")

        assert llm.invoke(self.PROMPT).content == "fresh"

    def test_a_worker_that_gives_no_reply_is_retried_cold(self, cli, monkeypatch):
        """Alive when taken, gone before answering: the race the liveness check cannot see."""
        doomed = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.readline(); sys.exit(1)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        monkeypatch.setattr(subscription_llm._warm_workers, "take", lambda key, spawn: doomed)
        cli.replies("fresh")

        assert ClaudeSubscriptionChatModel().invoke(self.PROMPT).content == "fresh"

    def test_a_hung_warm_worker_is_retried_cold_with_a_fresh_timeout(self, cli, monkeypatch):
        """A warm worker that hangs on waking does not consume the cold retry's timeout."""
        hung = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        monkeypatch.setattr(subscription_llm._warm_workers, "take", lambda key, spawn: hung)
        monkeypatch.setattr(subscription_llm, "WARM_ATTEMPT_TIMEOUT_SECONDS", 0.3)
        cli.replies("fresh after hang", sleep=0.2)

        result = ClaudeSubscriptionChatModel(timeout=5.0).invoke(self.PROMPT)
        assert result.content == "fresh after hang"
        assert hung.poll() is not None

    def test_an_error_reported_by_a_worker_is_not_retried(self, cli):
        llm = ClaudeSubscriptionChatModel()
        self.warm(cli, llm)
        cli.replies("limit reached", is_error=True, code=1)

        with pytest.raises(SubscriptionLLMError, match="limit reached"):
            llm.invoke(self.PROMPT)
        assert cli.call["pid"] == cli.starts[0]

    async def test_cancelling_kills_a_warm_call_too(self, cli):
        llm = ClaudeSubscriptionChatModel()
        self.warm(cli, llm)
        cli.replies(sleep=3)
        task = asyncio.create_task(llm.ainvoke(self.PROMPT))
        while not cli.was_called:
            await asyncio.sleep(0.05)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.sleep(3.5)
        assert not cli.finished

    def test_warming_turned_off_starts_nothing(self, cli, monkeypatch):
        monkeypatch.setattr(subscription_llm, "_warm_workers", WarmWorkerPool(0, 60))
        assert ClaudeSubscriptionChatModel().prewarm("RULES") is False
        assert cli.starts == []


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
    @pytest.mark.parametrize("value", [None, ""])
    def test_local_is_the_default(self, monkeypatch, value):
        if value is not None:
            monkeypatch.setenv("MIND_LLM_PROVIDER", value)
        assert llm_provider() == PROVIDER_LOCAL
        llm = get_llm(constants.DEFAULT_SMALL_MODEL)
        assert isinstance(llm, ChatOpenAI)
        assert llm.model_name == constants.DEFAULT_LOCAL_MODEL
        assert llm.billed_model == f"{constants.LOCAL_MODEL_PREFIX}{constants.DEFAULT_LOCAL_MODEL}"

    def test_local_respects_env_overrides(self, monkeypatch):
        monkeypatch.setenv("MIND_LOCAL_MODEL", "qwen3.5:9b")
        monkeypatch.setenv("MIND_LOCAL_BASE_URL", "http://myhost:11434/v1")
        monkeypatch.setenv("MIND_LOCAL_REASONING_EFFORT", "none")
        llm = get_llm(constants.DEFAULT_SMALL_MODEL)
        assert isinstance(llm, ChatOpenAI)
        assert llm.model_name == "qwen3.5:9b"
        assert llm.openai_api_base == "http://myhost:11434/v1"
        assert llm.billed_model == "local/qwen3.5:9b"

    @pytest.mark.parametrize("value", ["", "   "])
    def test_local_empty_base_url_falls_back_to_default(self, monkeypatch, value):
        monkeypatch.setenv("MIND_LOCAL_BASE_URL", value)
        llm = get_llm(constants.DEFAULT_SMALL_MODEL)
        assert isinstance(llm, ChatOpenAI)
        assert llm.openai_api_base == OLLAMA_DEFAULT_BASE_URL

    def test_mind_billed_model_attributes_local_provider_to_local_slug(self, monkeypatch):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from mind.cognitive_architecture.working_memory import WorkingMemory
        from mind.interfaces.mcp.mind import Mind

        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_LOCAL_MODEL", raising=False)

        def make_mind(llm) -> Mind:
            return Mind(
                mind_id="m1",
                entity_id="e1",
                traits=[],
                pipeline=SimpleNamespace(llm=llm),
                memory_store=MagicMock(),
                working_memory=WorkingMemory(),
                llm_model=constants.DEFAULT_SMALL_MODEL,
            )

        default_mind = make_mind(get_llm(constants.DEFAULT_SMALL_MODEL))
        assert default_mind.billed_model == f"local/{constants.DEFAULT_LOCAL_MODEL}"
        assert default_mind.billed_model != constants.DEFAULT_SMALL_MODEL

        monkeypatch.setenv("MIND_LOCAL_MODEL", "qwen3.5:9b")
        custom_mind = make_mind(get_llm(constants.DEFAULT_SMALL_MODEL))
        assert custom_mind.billed_model == "local/qwen3.5:9b"

    def test_find_claude_cli_falls_back_to_local_bin(self, monkeypatch, tmp_path):
        local_bin = tmp_path / ".local" / "bin" / "claude"
        local_bin.parent.mkdir(parents=True)
        local_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        monkeypatch.delenv("MIND_CLAUDE_CLI", raising=False)
        monkeypatch.delenv("CLAUDE_CODE_EXECPATH", raising=False)
        monkeypatch.setattr(subscription_llm.shutil, "which", lambda name: None)
        monkeypatch.setattr(
            subscription_llm.os.path,
            "expanduser",
            lambda path: str(local_bin) if path == "~/.local/bin/claude" else path,
        )

        assert find_claude_cli() == str(local_bin)

    @pytest.mark.parametrize("provider", ["openrouter", "auto"])
    def test_main_fails_fast_for_paid_provider_without_allow_paid(self, monkeypatch, provider):
        from unittest.mock import patch

        from mind.interfaces.mcp.main import main

        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)

        with (
            patch("sys.argv", ["mind-server", "--provider", provider]),
            patch("mind.interfaces.mcp.main.uvicorn.Config"),
            patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls,
            patch("mind.interfaces.mcp.main.MCPServer"),
        ):
            with pytest.raises(PermissionError, match="MIND_ALLOW_PAID"):
                main()
            srv_cls.return_value.run.assert_not_called()

    def test_main_cli_provider_and_allow_paid_flags(self, monkeypatch):
        import logging
        from unittest.mock import patch

        from mind.interfaces.mcp.main import main

        root_logger = logging.getLogger()
        mind_logger = logging.getLogger("mind")
        saved_root_handlers = list(root_logger.handlers)
        saved_root_level = root_logger.level
        saved_mind_level = mind_logger.level

        try:
            monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
            monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
            with (
                patch("sys.argv", ["mind-server", "--provider", "claude_subscription"]),
                patch("mind.interfaces.mcp.main.uvicorn.Config"),
                patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls,
                patch("mind.interfaces.mcp.main.MCPServer"),
            ):
                main()
            assert os.environ["MIND_LLM_PROVIDER"] == "claude_subscription"
            assert "MIND_ALLOW_PAID" not in os.environ
            srv_cls.return_value.run.assert_called_once()

            monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
            monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
            with (
                patch("sys.argv", ["mind-server", "--provider", "openrouter", "--allow-paid"]),
                patch("mind.project_config.OPENROUTER_API_KEY", "test-key"),
                patch("mind.interfaces.mcp.main.uvicorn.Config"),
                patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls,
                patch("mind.interfaces.mcp.main.MCPServer"),
            ):
                main()
            assert os.environ["MIND_LLM_PROVIDER"] == "openrouter"
            assert os.environ["MIND_ALLOW_PAID"] == "1"
            srv_cls.return_value.run.assert_called_once()
        finally:
            root_logger.handlers[:] = saved_root_handlers
            root_logger.setLevel(saved_root_level)
            mind_logger.setLevel(saved_mind_level)

    def test_openrouter_refuses_without_allow_paid(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "openrouter")
        with pytest.raises(PermissionError, match="MIND_ALLOW_PAID"):
            get_llm(constants.DEFAULT_SMALL_MODEL)

    def test_openrouter_works_with_allow_paid(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "openrouter")
        monkeypatch.setenv("MIND_ALLOW_PAID", "1")
        llm = get_llm(constants.GEMINI_FLASH_LITE)
        assert isinstance(llm, ChatOpenAI)

    def test_auto_refuses_without_allow_paid(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "auto")
        with pytest.raises(PermissionError, match="MIND_ALLOW_PAID"):
            get_llm(constants.DEFAULT_SMALL_MODEL)

    def test_claude_subscription(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "claude_subscription")
        llm = get_llm(constants.SONNET)
        assert isinstance(llm, ClaudeSubscriptionChatModel)
        assert llm.model == "sonnet"
        assert llm.timeout == LLM_REQUEST_TIMEOUT_SECONDS
        assert supports_cache_control(llm.model_name)

    def test_an_unknown_provider_is_refused(self, monkeypatch):
        monkeypatch.setenv("MIND_LLM_PROVIDER", "claude")
        with pytest.raises(ValueError, match="claude_subscription"):
            get_llm(constants.SONNET)

    def test_model_mapping(self, monkeypatch):
        assert claude_model_for(constants.GEMINI_FLASH_LITE) == "haiku"
        assert claude_model_for(constants.CLAUDE_HAIKU) == "haiku"
        assert claude_model_for(constants.SONNET) == "sonnet"
        monkeypatch.setenv("MIND_CLAUDE_MODEL", "opus")
        assert claude_model_for(constants.SONNET) == "opus"

    def test_local_needs_no_openrouter_key(self):
        """Neither import, construction nor server startup reads the credentials file."""
        script = """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("no keys")) as loader:
    from mind.apis.langchain_llm import get_llm
    from mind.interfaces.mcp.main import main
    get_llm("anthropic/claude-haiku-5.5")
    with patch("sys.argv", ["mind-server"]), \\
         patch("mind.interfaces.mcp.main.uvicorn.Config"), \\
         patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls:
        main()
    srv_cls.return_value.run.assert_called_once()
    loader.assert_not_called()
"""
        environment = {
            k: v for k, v in os.environ.items() if k not in ("MIND_LLM_PROVIDER", "MIND_ALLOW_PAID")
        }
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    def test_subscription_needs_no_openrouter_key(self):
        """Neither import, construction nor server startup reads the credentials file."""
        script = """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("no keys")) as loader:
    from mind.apis.langchain_llm import get_llm
    from mind.interfaces.mcp.main import main
    get_llm("anthropic/claude-haiku-5.5")
    with patch("sys.argv", ["mind-server"]), \\
         patch("mind.interfaces.mcp.main.uvicorn.Config"), \\
         patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls:
        main()
    srv_cls.return_value.run.assert_called_once()
    loader.assert_not_called()
"""
        environment = {
            k: v for k, v in os.environ.items() if k not in ("MIND_LLM_PROVIDER", "MIND_ALLOW_PAID")
        }
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        environment["MIND_LLM_PROVIDER"] = "claude_subscription"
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
        monkeypatch.setenv("MIND_ALLOW_PAID", "1")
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

    def test_prewarming_follows_the_route(self, router, quota, cli):
        assert router.prewarm("RULES") is False, "OpenRouter has nothing to warm"
        assert cli.starts == []

    def test_prewarming_an_abundant_account_claims_no_spend(self, router, quota, cli):
        quota(c1=reading(1.0, 40, now=time.time()))
        assert router.prewarm("RULES") is True
        assert router.billed_model == constants.GEMINI_FLASH_LITE, "nothing was called yet"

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
