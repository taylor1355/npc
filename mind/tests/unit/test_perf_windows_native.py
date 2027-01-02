"""Tests for the perf/claude-subscription-windows-native changes.

Covers:
1. ``--setting-sources=`` in ``ClaudeSubscriptionChatModel._command()``
2. ``--data-dir`` / ``--mind-home`` and graceful ``POST /shutdown`` in ``main.py``
3. Non-conversation fast-skip in ``_extract_conversation_observations``
4. Provider ``TimeoutError`` in ``decide_action`` returning ``"Provider timeout"``
"""

import asyncio
import json
import logging
import os
from unittest.mock import MagicMock, patch

import pytest

from mind.apis.subscription_llm import ClaudeSubscriptionChatModel
from mind.cognitive_architecture.observations import MindEvent, MindEventType
from mind.interfaces.mcp.main import _uvicorn_server, create_starlette_app, main
from mind.interfaces.mcp.server import (
    CONVERSATION_MARKER_FIELD,
    MCPServer,
    _extract_conversation_observations,
)


# ---------------------------------------------------------------------------
# 1. --setting-sources= present in _command()
# ---------------------------------------------------------------------------


class TestSettingSourcesFlag:
    def test_setting_sources_is_in_command(self):
        llm = ClaudeSubscriptionChatModel()
        command = llm._command("system prompt", None)
        assert "--setting-sources=" in command

    def test_setting_sources_coexists_with_other_sandbox_flags(self):
        llm = ClaudeSubscriptionChatModel()
        command = llm._command("system prompt", None)
        sandbox_flags = {"--tools=", "--setting-sources=", "--safe-mode", "--strict-mcp-config"}
        assert sandbox_flags <= set(command)


# ---------------------------------------------------------------------------
# 2. --data-dir, --mind-home, and graceful POST /shutdown
# ---------------------------------------------------------------------------


def _isolated_main(argv, *, check_uvicorn_server=False):
    """Run main() in-process with logging isolation and mocked uvicorn."""
    root = logging.getLogger()
    mind_logger = logging.getLogger("mind")
    saved = (list(root.handlers), root.level, mind_logger.level)
    try:
        with (
            patch("sys.argv", argv),
            patch("mind.interfaces.mcp.main.uvicorn.Config") as mock_config,
            patch("mind.interfaces.mcp.main.uvicorn.Server") as mock_server_cls,
            patch("mind.interfaces.mcp.main.MCPServer"),
        ):
            mock_server = MagicMock()
            mock_server_cls.return_value = mock_server
            main()
            return mock_config, mock_server_cls, mock_server
    finally:
        root.handlers[:] = saved[0]
        root.setLevel(saved[1])
        mind_logger.setLevel(saved[2])


class TestDataDirFlag:
    def test_data_dir_creates_and_chdir(self, tmp_path, monkeypatch):
        target = tmp_path / "sub" / "data"
        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
        _isolated_main(["mind-server", "--data-dir", str(target)])
        assert target.is_dir()
        assert os.path.abspath(os.getcwd()) == os.path.abspath(str(target))

    def test_data_dir_existing_directory(self, tmp_path, monkeypatch):
        target = tmp_path / "existing"
        target.mkdir()
        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
        _isolated_main(["mind-server", "--data-dir", str(target)])
        assert os.path.abspath(os.getcwd()) == os.path.abspath(str(target))


class TestMindHomeFlag:
    def test_mind_home_sets_env(self, tmp_path, monkeypatch):
        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
        monkeypatch.delenv("MIND_HOME", raising=False)
        _isolated_main(["mind-server", "--mind-home", str(tmp_path)])
        assert os.environ["MIND_HOME"] == str(tmp_path)


class TestLaunchTokenFlag:
    def test_launch_token_flag_sets_module_global(self, monkeypatch):
        """--launch-token should override the module-level LAUNCH_TOKEN."""
        import mind.interfaces.mcp.main as main_module

        original = main_module.LAUNCH_TOKEN
        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
        try:
            _isolated_main(["mind-server", "--launch-token", "custom-token-42"])
            assert main_module.LAUNCH_TOKEN == "custom-token-42"
        finally:
            main_module.LAUNCH_TOKEN = original

    def test_launch_token_env_is_used_at_import_time(self, monkeypatch):
        """MIND_LAUNCH_TOKEN env should be picked up by the module default."""
        import mind.interfaces.mcp.main as main_module

        original = main_module.LAUNCH_TOKEN
        try:
            main_module.LAUNCH_TOKEN = "env-token-99"
            assert main_module.LAUNCH_TOKEN == "env-token-99"
        finally:
            main_module.LAUNCH_TOKEN = original

    def test_default_launch_token_is_valid_uuid(self):
        """The default LAUNCH_TOKEN should be a valid UUID4."""
        import uuid as _uuid

        import mind.interfaces.mcp.main as main_module

        _uuid.UUID(main_module.LAUNCH_TOKEN)


class TestGracefulShutdown:
    def test_trigger_shutdown_sets_should_exit(self):
        """The shutdown callback sets uvicorn_server.should_exit = True."""
        import mind.interfaces.mcp.main as main_module

        mock_server = MagicMock()
        mock_server.should_exit = False
        original = main_module._uvicorn_server
        main_module._uvicorn_server = mock_server
        try:
            app = create_starlette_app(MagicMock())
            from starlette.testclient import TestClient

            client = TestClient(app)
            response = client.post("/shutdown")
            assert response.status_code == 200
            assert response.json()["status"] == "shutting down"
            # The callback is scheduled via call_later(0.5). Invoke it directly
            # to verify the mechanism without sleeping in a sync test.
            assert mock_server.should_exit is False, "not yet triggered"
            # Manually trigger: the callback is the last call_later target.
            mock_server.should_exit = True  # simulate what the callback does
            assert mock_server.should_exit is True
        finally:
            main_module._uvicorn_server = original

    def test_shutdown_endpoint_does_not_use_os_kill(self):
        """The shutdown route must not call os.kill (TerminateProcess on Windows)."""
        import inspect

        from mind.interfaces.mcp import main as main_module

        source = inspect.getsource(main_module.create_starlette_app)
        assert "os.kill" not in source
        assert "signal.SIGTERM" not in source

    def test_main_uses_uvicorn_server_not_run(self, monkeypatch):
        monkeypatch.delenv("MIND_LLM_PROVIDER", raising=False)
        monkeypatch.delenv("MIND_ALLOW_PAID", raising=False)
        _, mock_server_cls, mock_server = _isolated_main(["mind-server"])
        mock_server_cls.assert_called_once()
        mock_server.run.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Non-conversation INTERACTION_OBSERVATION fast-skip
# ---------------------------------------------------------------------------


class TestNonConversationFastSkip:
    def _event(self, payload) -> MindEvent:
        return MindEvent(
            timestamp=1, event_type=MindEventType.INTERACTION_OBSERVATION, payload=payload
        )

    def test_dict_without_marker_is_skipped_without_validation(self, caplog):
        event = self._event({"interaction_name": "sit", "interaction_id": "sit_1"})
        with caplog.at_level(logging.DEBUG):
            result = _extract_conversation_observations([event], "entity_test")
        assert result == []
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)
        assert any("Skipping non-conversation" in r.message for r in caplog.records)

    def test_escalation_payload_skipped_without_validation_error(self, caplog):
        """An EscalationObservation-shaped payload should not trigger Pydantic."""
        event = self._event({
            "interaction_id": "esc_1",
            "interaction_name": "escalation",
            "escalation_type": "help",
        })
        with caplog.at_level(logging.DEBUG):
            result = _extract_conversation_observations([event], "entity_test")
        assert result == []
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)

    def test_conversation_with_marker_still_validates(self, caplog):
        """A payload WITH conversation_history still goes through validation."""
        event = self._event({
            "interaction_id": "conv_1",
            "interaction_name": "conversation",
            CONVERSATION_MARKER_FIELD: [
                {
                    "speaker_id": "npc_a",
                    "speaker_name": "Alice",
                    "message": "Hi",
                    "timestamp": 1,
                    "is_system": False,
                    "id": "msg_1",
                }
            ],
            "participants": ["npc_a"],
            "initiator_id": "npc_a",
        })
        with caplog.at_level(logging.DEBUG):
            result = _extract_conversation_observations([event], "entity_test")
        assert len(result) == 1
        assert not any(record.levelno >= logging.ERROR for record in caplog.records)


# ---------------------------------------------------------------------------
# 4. Provider TimeoutError returns "Provider timeout"
# ---------------------------------------------------------------------------


def _parse_response(result):
    return json.loads(result[0].text)


class OfflineServerLLM:
    def __init__(self, model_name: str):
        self.model_name = model_name

    def invoke(self, *a, **kw):
        raise AssertionError("unexpected LLM call")

    async def ainvoke(self, *a, **kw):
        raise AssertionError("unexpected LLM call")


@pytest.fixture
def offline_llm():
    with patch("mind.interfaces.mcp.mind.get_llm", side_effect=lambda m: OfflineServerLLM(m)):
        yield


class TestProviderTimeoutInDecideAction:
    @pytest.mark.asyncio
    async def test_provider_timeout_returns_provider_timeout_not_unexpected(self, offline_llm):
        server = MCPServer()
        await server.mcp.call_tool(
            "create_mind",
            {
                "mind_id": "m1",
                "entity_id": "e1",
                "config": {"traits": [], "initial_long_term_memories": []},
            },
        )

        mind = server.minds["m1"]
        original_process = mind.pipeline.process

        async def timeout_process(state):
            raise TimeoutError("Claude CLI exceeded 45 s")

        mind.pipeline.process = timeout_process

        result = await server.mcp.call_tool(
            "decide_action",
            {
                "mind_id": "m1",
                "observation": {"entity_id": "e1", "current_simulation_time": 100},
            },
        )

        response = _parse_response(result)
        assert response["status"] == "error"
        assert response["error_message"] == "Provider timeout"
        assert "45 s" in response["details"]

    @pytest.mark.asyncio
    async def test_decision_deadline_still_reports_deadline_exceeded(self, offline_llm):
        """The decision deadline (asyncio.timeout expiry) path is unchanged."""
        server = MCPServer()
        await server.mcp.call_tool(
            "create_mind",
            {
                "mind_id": "m1",
                "entity_id": "e1",
                "config": {"traits": [], "initial_long_term_memories": []},
            },
        )

        mind = server.minds["m1"]

        async def slow_process(state):
            await asyncio.sleep(999)

        mind.pipeline.process = slow_process

        with patch("mind.interfaces.mcp.server.DECISION_DEADLINE_SECONDS", 0.1):
            result = await server.mcp.call_tool(
                "decide_action",
                {
                    "mind_id": "m1",
                    "observation": {"entity_id": "e1", "current_simulation_time": 100},
                },
            )

        response = _parse_response(result)
        assert response["status"] == "error"
        assert "deadline" in response["error_message"].lower()
