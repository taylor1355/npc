"""LangChain LLM factory: local Ollama by default, Claude subscription or OpenRouter on request."""

import os

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from mind import constants


class LangChainModel:
    """Model identifiers for OpenRouter-compatible models.

    A named view over `mind.constants`, not a second table. NPC-1012 had to be fixed
    in two hand-duplicated copies of these slugs; aliasing means a future slug change
    lands in one place and cannot leave half the project on a retired model.
    """

    CLAUDE_HAIKU = constants.CLAUDE_HAIKU
    CLAUDE_SONNET = constants.SONNET
    GEMINI_FLASH = constants.GEMINI_FLASH
    GEMINI_FLASH_LITE = constants.GEMINI_FLASH_LITE


# Per-call HTTP bound. Without it there is none: langchain-openai passes
# request_timeout=None through, which httpx treats as unbounded (the SDK's
# 600s default never applies). This bounds ONE provider round-trip only; a
# decision makes several (two nodes, up to 3 attempts each), so the decision as
# a whole is bounded by server.DECISION_DEADLINE_SECONDS, which sits below the
# game's 60s decide_action deadline (npc-simulation
# DEADLINE_SECONDS_DECIDE_ACTION). This bound must not exceed that deadline.
# tests/unit/test_server_bounds.py pins both properties.
LLM_REQUEST_TIMEOUT_SECONDS = 45.0

# Node-level retry (LLMNode max_retries) already exists; client retry would multiply it.
LLM_CLIENT_MAX_RETRIES = 0


def supports_cache_control(model: str) -> bool:
    """Whether this model slug may receive explicit cache_control breakpoints.

    Allowlist-based and deliberately conservative: an unknown slug (or a test
    double whose model name is not a real slug) gets no breakpoint, because a
    provider that rejects an unrecognised content-block key would otherwise
    take the whole decision down.
    """
    return model in constants.CACHE_CONTROL_MODELS or model.startswith(
        constants.SUBSCRIPTION_MODEL_PREFIX
    )


# Which backend get_llm builds. Read per call, not at import.
LLM_PROVIDER_ENV = "MIND_LLM_PROVIDER"
PROVIDER_LOCAL = "local"
PROVIDER_OPENROUTER = "openrouter"
PROVIDER_CLAUDE_SUBSCRIPTION = "claude_subscription"
PROVIDER_AUTO = "auto"
LLM_PROVIDERS = (PROVIDER_LOCAL, PROVIDER_OPENROUTER, PROVIDER_CLAUDE_SUBSCRIPTION, PROVIDER_AUTO)

ALLOW_PAID_ENV = "MIND_ALLOW_PAID"


def llm_provider() -> str:
    """The configured provider; a misspelt one raises instead of quietly spending money."""
    provider = os.environ.get(LLM_PROVIDER_ENV, "").strip().lower() or PROVIDER_LOCAL
    if provider not in LLM_PROVIDERS:
        raise ValueError(
            f"{LLM_PROVIDER_ENV}={provider!r} is not one of {', '.join(LLM_PROVIDERS)}"
        )
    return provider


def _require_allow_paid(provider: str) -> None:
    if os.environ.get(ALLOW_PAID_ENV, "").strip() != "1":
        raise PermissionError(
            f"MIND_LLM_PROVIDER={provider!r} uses metered OpenRouter calls. "
            f"Set {ALLOW_PAID_ENV}=1 (or pass --allow-paid) to confirm."
        )


def get_llm(model: str, temperature: float = 0) -> BaseChatModel:
    """Get a configured LangChain LLM from the provider ``MIND_LLM_PROVIDER`` names.

    ``local`` (default) runs against a local OpenAI-compatible server (Ollama) and
    needs no API key or metered spend. ``claude_subscription`` runs on the Claude
    subscription signed in under ``CLAUDE_CONFIG_DIR``. ``openrouter`` and ``auto``
    use metered OpenRouter calls and require ``MIND_ALLOW_PAID=1``.

    Args:
        model: Model identifier (use LangChainModel constants). The local provider
            resolves it via ``MIND_LOCAL_MODEL``; the subscription maps it to a Claude
            model; see ``subscription_llm.claude_model_for``.
        temperature: Sampling temperature (0.0 to 1.0), default 0 for deterministic
            output. OpenRouter and local only: the Claude CLI has no such control.

    Returns:
        A chat model with client-level retry disabled, bounded by
        LOCAL_LLM_REQUEST_TIMEOUT_SECONDS for ``local`` and
        LLM_REQUEST_TIMEOUT_SECONDS for remote providers — see the constants
        above for why both are explicit rather than left to defaults.
    """
    provider = llm_provider()

    if provider == PROVIDER_LOCAL:
        local_model = os.environ.get("MIND_LOCAL_MODEL") or constants.DEFAULT_LOCAL_MODEL
        base_url = os.environ.get("MIND_LOCAL_BASE_URL", "").strip() or OLLAMA_DEFAULT_BASE_URL
        reasoning = os.environ.get("MIND_LOCAL_REASONING_EFFORT") or None
        return get_local_llm(
            local_model, base_url=base_url, temperature=temperature, reasoning_effort=reasoning
        )

    if provider == PROVIDER_OPENROUTER:
        _require_allow_paid(provider)
        return _get_openrouter_llm(model, temperature)

    from mind.apis.subscription_llm import (
        ClaudeSubscriptionChatModel,
        SupplyRoutedChatModel,
        claude_model_for,
    )

    if provider == PROVIDER_CLAUDE_SUBSCRIPTION:
        return ClaudeSubscriptionChatModel(
            model=claude_model_for(model), timeout=LLM_REQUEST_TIMEOUT_SECONDS
        )

    _require_allow_paid(provider)
    return SupplyRoutedChatModel(
        model=model,
        openrouter_factory=lambda: _get_openrouter_llm(model, temperature),
        timeout=LLM_REQUEST_TIMEOUT_SECONDS,
    )


def _get_openrouter_llm(model: str, temperature: float) -> ChatOpenAI:
    # Pure cache-policy consumers must not load credentials; real construction still does.
    from mind.project_config import OPENROUTER_API_KEY

    return ChatOpenAI(
        model=model,
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temperature,
        timeout=LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=LLM_CLIENT_MAX_RETRIES,
    )


# A local Ollama server's OpenAI-compatible endpoint. Ollama's own default port.
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"

# A local model's first call loads its weights into VRAM, which alone can take
# longer than the OpenRouter bound above; this backend is for the on-demand
# experiment tier, not for the game's 60s decide_action deadline.
LOCAL_LLM_REQUEST_TIMEOUT_SECONDS = 300.0


def get_local_llm(
    model: str,
    *,
    base_url: str = OLLAMA_DEFAULT_BASE_URL,
    temperature: float = 0,
    reasoning_effort: str | None = None,
    timeout: float = LOCAL_LLM_REQUEST_TIMEOUT_SECONDS,
) -> ChatOpenAI:
    """A LangChain LLM for a local OpenAI-compatible server (Ollama by default).

    Same client class as ``get_llm``, so ``LLMNode`` -- retries, usage
    accounting, structured output -- needs no change: only the base URL and the
    credential differ. No credential is loaded (Ollama ignores the key, but the
    client requires a non-empty one). ``supports_cache_control`` is False for
    every local tag, so no cache breakpoint is ever sent.

    ``reasoning_effort="none"`` turns off a hybrid model's thinking through
    Ollama's OpenAI-compatible endpoint (verified on ``qwen3:8b``, Ollama
    0.40.5). Leave it None for models without a thinking switch: a
    thinking-only model answers it by moving its reasoning into ``content``,
    which breaks JSON parsing.
    """
    kwargs = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    llm = ChatOpenAI(
        model=model,
        openai_api_key="ollama",
        openai_api_base=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=LLM_CLIENT_MAX_RETRIES,
        **kwargs,
    )
    # Tag the client with a provider-qualified slug so Mind.billed_model never
    # attributes free local tokens to MindConfig.llm_model (e.g. OpenRouter Haiku).
    object.__setattr__(llm, "billed_model", f"{constants.LOCAL_MODEL_PREFIX}{model}")
    return llm
