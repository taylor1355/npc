# NPC Cognitive Architecture

This repository implements the cognitive architecture for NPCs, providing LLM-based decision-making and memory management via the Model Context Protocol (MCP). It serves as the "Mind tier" for the [NPC simulation system](https://github.com/taylor1355/npc-simulation).

## Quick Start

### Installation

```bash
uv sync --frozen
```

This installs the CPU build of torch. Opt in to CUDA with
`uv sync --no-group cpu --group cuda`; `pyproject.toml` explains the tradeoff.

### Configuration

The server reads its API keys from `api_keys.cfg` at import time and refuses to
start without it. Create `credentials/api_keys.cfg` under the mind's base directory:

```
OPENROUTER_API_KEY: 'your-openrouter-key'
PERPLEXITY_API_KEY: 'your-perplexity-key'
```

The base directory is `$MIND_HOME` when set, otherwise the user config directory:
`$XDG_CONFIG_HOME/npc-mind` (default `~/.config/npc-mind`) on Linux/WSL,
`%APPDATA%\npc-mind` on Windows, `~/Library/Application Support/npc-mind` on macOS.
Credentials and the cache (`cache/`) live there, never inside the checkout or the
installed package, so they survive upgrades and work for a non-editable install.

#### Running on a subscription

`MIND_LLM_PROVIDER` chooses who pays for a mind's thinking:

| Value | Behaviour |
|---|---|
| `openrouter` (default) | Every call goes to OpenRouter and needs the key above. |
| `claude_subscription` | Every call runs headless `claude -p` on the account in `CLAUDE_CONFIG_DIR`. No OpenRouter key is needed, and nothing falls back to one. |
| `opencode` | Every call runs `opencode run` on the OpenCode Go subscription signed in on this machine. No OpenRouter key is needed, and nothing falls back to one. |
| `auto` | Uses the Claude subscription while an account has quota to spare, then OpenCode Go if available, then OpenRouter. Needs the key. |

`auto` reads the raw usage readings in `~/.claude/dashboard/quota.json`. An account is
abundant when its supply ratio is at least 1.60 or it is marked `spoilage_harvest`. A
missing, unreadable or more than 6-hour-old reading counts as unmeasured and goes to
the next route. A set `CLAUDE_CONFIG_DIR` restricts the choice to that one account.

| Variable | Purpose |
|---|---|
| `MIND_CLAUDE_MODEL` | Claude model to use. By default Gemini slugs map to Haiku and Sonnet slugs to Sonnet. |
| `MIND_CLAUDE_CLI` | Path to the `claude` executable, when it is not on `PATH`. |
| `MIND_CLAUDE_MAX_CALLS` | CLI processes allowed at once (default 6). |
| `MIND_QUOTA_PATH` | Quota file to read instead of the default. |

Each call starts a CLI process, so a decision is slower than over HTTP: about 10 s on an
idle machine and more on a busy one, against the server's 50 s deadline.

##### OpenCode Go

Sign in with `opencode auth login`, then check that the plan answers:

```bash
opencode run --pure --format json -m opencode-go/kimi-k3.1-pro "Reply with just the word OK"
```

An `Invalid credential` (401) event means the stored key is no longer accepted: sign in again.

| Variable | Purpose |
|---|---|
| `MIND_OPENCODE_MODEL` | Model to run (default `opencode-go/kimi-k3.1-pro`). Must start with `opencode-go/`: other OpenCode providers bill per token. |
| `MIND_OPENCODE_FALLBACK` | Whether `auto` may use OpenCode Go. `1` allows it, `0` forbids it, unset allows it when the CLI is installed. |
| `MIND_OPENCODE_ATTACH_URL` | A running server to use instead of starting one per call. |
| `MIND_OPENCODE_CLI` | Path to the `opencode` executable, when it is not on `PATH`. |
| `MIND_OPENCODE_MAX_CALLS` | CLI processes allowed at once (default 6). |

Every `*_API_KEY` except `OPENCODE_API_KEY` is withheld from the CLI, as are your
`~/.claude/CLAUDE.md` and session history.

For a warm server, run `python -m mind.apis.opencode_serve --port 4096` and set
`MIND_OPENCODE_ATTACH_URL=http://127.0.0.1:4096`. A plain `opencode serve` is refused: it
lacks the tool-free agent, and OpenCode would silently use its coding agent instead.

Two things only the OpenCode account controls:

- **Overage.** With "Use balance" on, Go bills a pay-as-you-go balance once its limits are
  reached. Turn it off to keep the cost flat.
- **Permitted use.** OpenCode's [Go docs](https://opencode.ai/docs/go/) say the plan is
  designed for coding agents and that traffic is monitored for abuse. NPC decisions are not
  coding traffic, so ask OpenCode before relying on this for a running game.

### Run MCP Server

```bash
# Start the Mind MCP server (default: localhost:3000)
uv run python -m mind.interfaces.mcp.main
```

The Godot simulation connects to this server for NPC cognitive processing.

## What This Provides

**Cognitive Pipeline:** 4-step async processing via LangGraph
1. Generate memory queries from observations
2. Retrieve relevant memories via vector search
3. Update working memory and form new memories
4. Select actions based on full cognitive context

**Memory System:** Vector-based storage with semantic search, importance scoring, and temporal/spatial metadata

**MCP Integration:** FastMCP server exposing tools and resources for mind management

## Architecture Overview

```
┌─────────────────────────────────────────┐
│         Godot Simulation (Client)       │
└──────────────┬──────────────────────────┘
               │ MCP Protocol
               ↓
┌─────────────────────────────────────────┐
│         Mind MCP Server (Python)        │
│  ┌───────────────────────────────────┐  │
│  │   Cognitive Pipeline (LangGraph)  │  │
│  │   ├─ Memory Query                 │  │
│  │   ├─ Memory Retrieval             │  │
│  │   ├─ Cognitive Update             │  │
│  │   └─ Action Selection             │  │
│  └───────────────────────────────────┘  │
│  ┌───────────────────────────────────┐  │
│  │   Memory System (ChromaDB)        │  │
│  │   - Vector storage                │  │
│  │   - Semantic search               │  │
│  │   - Metadata (time, location, ID) │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

## MCP Tools

- **`create_mind(mind_id, entity_id, config)`** - Initialize cognitive pipeline
- **`decide_action(mind_id, observation, events)`** - Process observation + events → action
- **`consolidate_memories(mind_id)`** - Move daily → long-term storage
- **`cleanup_mind(mind_id)`** - Release the instance, **retaining** its stored memory (`released`)
- **`relink_mind(mind_id, entity_id, memory_storage_path=None)`** - Re-bind to an entity, rehydrating from retained memory if needed (`relinked` | `not_found`)
- **`forget_mind(mind_id, memory_storage_path=None)`** - Permanently erase stored memory (`forgotten` | `not_found`)

## Documentation

- **[docs/README.md](docs/README.md)** - Comprehensive overview and architecture details
- **[docs/planning/roadmap.md](docs/planning/roadmap.md)** - Development roadmap and priorities
- **[docs/cognitive_architecture/overview.md](docs/cognitive_architecture/overview.md)** - Vision and design philosophy
- **[docs/interfaces/mcp.md](docs/interfaces/mcp.md)** - MCP protocol details
- **[CLAUDE.md](CLAUDE.md)** - Claude Code development context

## Development

### Testing

```bash
# Run all tests
uv run pytest

# Integration tests only
uv run pytest tests/integration -v

# Interactive development notebook
jupyter notebook notebooks/test_cognitive_pipeline.ipynb
```

### Adding Features

See [docs/planning/roadmap.md](docs/planning/roadmap.md) for current priorities and [docs/planning/backlog/](docs/planning/backlog/) for detailed feature specifications.

## Technology Stack

- **LangGraph** - Async pipeline orchestration
- **LangChain** - LLM abstraction layer (via OpenRouter)
- **ChromaDB** - Vector database for semantic memory
- **Pydantic** - Type-safe data models
- **FastMCP** - MCP protocol implementation
- **uv** - Dependency management and environment resolution
