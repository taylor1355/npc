"""Import-only helpers must not require credentials; LLM construction still does."""

import os
import subprocess
import sys
from pathlib import Path


def test_cache_policy_import_is_credential_free():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment.pop("MIND_LLM_PROVIDER", None)
    environment.pop("MIND_ALLOW_PAID", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.apis.langchain_llm import get_llm, supports_cache_control
    assert isinstance(supports_cache_control("unrecognized-model"), bool)
    loader.assert_not_called()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_default_needs_no_credentials():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment.pop("MIND_LLM_PROVIDER", None)
    environment.pop("MIND_ALLOW_PAID", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.apis.langchain_llm import get_llm
    with patch("mind.apis.langchain_llm.ChatOpenAI") as client:
        get_llm("anthropic/claude-haiku-5.5")
    loader.assert_not_called()
    client.assert_called_once()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_openrouter_construction_requires_credentials():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment["MIND_LLM_PROVIDER"] = "openrouter"
    environment["MIND_ALLOW_PAID"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.apis.langchain_llm import get_llm
    with patch("mind.apis.langchain_llm.ChatOpenAI") as client:
        try:
            get_llm("unrecognized-model")
        except FileNotFoundError as error:
            assert "missing test config" in str(error)
            assert "MIND_HOME" in str(error)
        else:
            raise AssertionError("OpenRouter construction bypassed missing configuration")
        loader.assert_called_once()
        client.assert_not_called()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_http_app_factory_is_credential_free():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment.pop("MIND_LLM_PROVIDER", None)
    environment.pop("MIND_ALLOW_PAID", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import MagicMock, patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.interfaces.mcp.main import create_starlette_app
    loader.assert_not_called()
    app = create_starlette_app(MagicMock())
    assert app is not None
    loader.assert_not_called()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_server_startup_needs_no_credentials():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment.pop("MIND_LLM_PROVIDER", None)
    environment.pop("MIND_ALLOW_PAID", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import MagicMock, patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.interfaces.mcp.main import main
    with patch("sys.argv", ["mind-server"]), \\
         patch("mind.interfaces.mcp.main.uvicorn.Config"), \\
         patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls, \\
         patch("mind.interfaces.mcp.main.MCPServer"):
        main()
    srv_cls.return_value.run.assert_called_once()
    loader.assert_not_called()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_openrouter_server_startup_requires_credentials():
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    environment["MIND_LLM_PROVIDER"] = "openrouter"
    environment["MIND_ALLOW_PAID"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import MagicMock, patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.interfaces.mcp.main import main
    with patch("sys.argv", ["mind-server"]), \\
         patch("mind.interfaces.mcp.main.uvicorn.Config"), \\
         patch("mind.interfaces.mcp.main.uvicorn.Server") as srv_cls, \\
         patch("mind.interfaces.mcp.main.MCPServer"):
        try:
            main()
        except FileNotFoundError as error:
            assert "missing test config" in str(error)
            assert "MIND_HOME" in str(error)
        else:
            raise AssertionError("OpenRouter server startup bypassed missing configuration")
        loader.assert_called_once()
        srv_cls.return_value.run.assert_not_called()
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_llm_construction_loads_no_credential_and_targets_the_local_server():
    """The experiment tier's local backend (NPC-1916) must run on a machine with no
    OpenRouter key, and must point the same client class at the local endpoint."""
    source_root = Path(__file__).resolve().parents[2] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source_root)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
with patch("config.Config", side_effect=FileNotFoundError("missing test config")) as loader:
    from mind.apis.langchain_llm import (
        OLLAMA_DEFAULT_BASE_URL, get_local_llm, supports_cache_control,
    )
    with patch("mind.apis.langchain_llm.ChatOpenAI") as client:
        get_local_llm("qwen3:8b", reasoning_effort="none")
        get_local_llm("gemma3:4b")
    loader.assert_not_called()
    first, second = client.call_args_list
    assert first.kwargs["openai_api_base"] == OLLAMA_DEFAULT_BASE_URL
    assert first.kwargs["reasoning_effort"] == "none"
    assert "reasoning_effort" not in second.kwargs
    assert first.kwargs["max_retries"] == 0
    assert not supports_cache_control("qwen3:8b")
""",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
