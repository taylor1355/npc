"""MCP server CLI entry point"""

import argparse
import asyncio
import logging
import os
import time
import uuid
from collections import deque

# Disable tqdm progress bars to prevent BrokenPipeError in SSE context
os.environ["TQDM_DISABLE"] = "1"

import uvicorn
from mcp.server.sse import SseServerTransport
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from mind.apis.langchain_llm import (
    ALLOW_PAID_ENV,
    LLM_PROVIDER_ENV,
    PROVIDER_CLAUDE_SUBSCRIPTION,
    PROVIDER_LOCAL,
    _require_allow_paid,
    llm_provider,
)
from mind.logging_config import get_logger

from .server import MCPServer

logger = get_logger()

_uvicorn_server: "uvicorn.Server | None" = None

# Track server start time for uptime calculations
SERVER_START_TIME = time.time()

# Unique token identifying this server instance.  Passed via
# MIND_LAUNCH_TOKEN env or --launch-token flag; falls back to a random UUID.
# Callers that know the token can include it in POST /shutdown so the server
# rejects shutdown requests aimed at a different instance (409 Conflict).
LAUNCH_TOKEN: str = os.environ.get("MIND_LAUNCH_TOKEN") or str(uuid.uuid4())


class InMemoryLogHandler(logging.Handler):
    """Logging handler that stores recent log entries in memory for /logs endpoint"""

    def __init__(self, max_entries: int = 1000):
        super().__init__()
        self.max_entries = max_entries
        self.logs = deque(maxlen=max_entries)

    def emit(self, record: logging.LogRecord):
        """Store log record in memory buffer"""
        try:
            log_entry = {
                "timestamp": record.created,
                "level": record.levelname,
                "message": self.format(record),
            }
            self.logs.append(log_entry)
        except Exception:
            self.handleError(record)

    def get_logs(self, since: float | None = None, limit: int = 100) -> list[dict]:
        """
        Retrieve stored log entries, newest first.

        Args:
            since: Unix timestamp - only return logs after this time
            limit: Maximum number of entries to return

        Returns:
            List of log entry dicts with timestamp, level, message
        """
        # Convert deque to list (newest last) then reverse for newest-first
        all_logs = list(self.logs)
        all_logs.reverse()

        # Filter by timestamp if provided (compare at millisecond precision to avoid float issues)
        if since is not None:
            since_ms = int(since * 1000)
            all_logs = [log for log in all_logs if int(log["timestamp"] * 1000) > since_ms]

        # Apply limit
        return all_logs[:limit]


# Global log handler instance
LOG_HANDLER = InMemoryLogHandler(max_entries=1000)


def create_starlette_app(mcp_server, *, debug: bool = False) -> Starlette:
    """Create a Starlette application for serving the MCP server with SSE"""
    sse = SseServerTransport("/sse/")

    class SSEEndpoint:
        """ASGI app for handling SSE connections"""

        async def __call__(self, scope, receive, send):
            async with sse.connect_sse(scope, receive, send) as (read_stream, write_stream):
                await mcp_server.run(
                    read_stream,
                    write_stream,
                    mcp_server.create_initialization_options(),
                )

    async def health_check(request):
        """Health check endpoint for monitoring server status"""
        uptime = time.time() - SERVER_START_TIME
        return JSONResponse(
            {
                "status": "healthy",
                "version": "1.0",
                "uptime_seconds": round(uptime, 2),
                "launch_token": LAUNCH_TOKEN,
            },
            status_code=200,
        )

    async def shutdown_server(request: Request):
        """Shut down the MCP server via HTTP request.

        Accepts an optional ``launch_token`` in the JSON body.  When provided,
        the server refuses to shut down if the token does not match its own
        (409 Conflict) — this prevents a concurrent-launch race where a second
        process accidentally kills the first process's server.  Legacy callers
        that send no body or omit the field are still accepted.
        """
        caller_token: str | None = None
        body = await request.body()
        if body:
            try:
                payload = await request.json()
                caller_token = payload.get("launch_token")
            except Exception:
                pass

        if caller_token is not None and caller_token != LAUNCH_TOKEN:
            logger.warning(
                "Shutdown refused: caller token %s does not match server token %s",
                caller_token,
                LAUNCH_TOKEN,
            )
            return JSONResponse(
                {"error": "launch_token mismatch", "server_token": LAUNCH_TOKEN},
                status_code=409,
            )

        logger.info("Shutdown request received from client")

        def trigger_shutdown():
            """Set the uvicorn server's exit flag for a clean shutdown."""
            if _uvicorn_server is not None:
                _uvicorn_server.should_exit = True

        loop = asyncio.get_event_loop()
        loop.call_later(0.5, trigger_shutdown)

        return JSONResponse({"status": "shutting down"}, status_code=200)

    async def get_logs(request: Request):
        """Retrieve structured log entries for client consumption"""
        # Parse query parameters
        since = request.query_params.get("since")
        limit = request.query_params.get("limit", "100")

        # Convert parameters to appropriate types
        try:
            since_timestamp = float(since) if since else None
            log_limit = int(limit)
        except (ValueError, TypeError):
            return JSONResponse(
                {
                    "error": "Invalid parameters. 'since' must be a number, 'limit' must be an integer."
                },
                status_code=400,
            )

        # Retrieve logs from handler
        logs = LOG_HANDLER.get_logs(since=since_timestamp, limit=log_limit)

        return JSONResponse({"logs": logs}, status_code=200)

    return Starlette(
        debug=debug,
        routes=[
            Route("/sse", endpoint=SSEEndpoint()),
            Mount("/sse/", app=sse.handle_post_message),
            Route("/health", endpoint=health_check, methods=["GET"]),
            Route("/shutdown", endpoint=shutdown_server, methods=["POST"]),
            Route("/logs", endpoint=get_logs, methods=["GET"]),
        ],
    )


def main():
    """Run the MCP server from command line"""
    parser = argparse.ArgumentParser(description="NPC Mind MCP Server")
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind the server to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port to run the server on (default: 8000)"
    )
    # OFF by default. Starlette's debug mode replaces the generic 500 with a
    # rendered traceback in the HTTP RESPONSE, so an unhandled exception ships
    # source lines, local paths and frame context to whoever made the request.
    # The /sse, /health, /shutdown and /logs routes are all reachable by anything
    # that can open a socket to this port, so that is not a developer-only
    # audience. Opt in per launch when debugging; nothing launches with it set.
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Starlette debug mode, which returns tracebacks to clients (default: off)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["local", "claude_subscription", "openrouter", "auto"],
        help="LLM provider (overrides MIND_LLM_PROVIDER env var)",
    )
    parser.add_argument(
        "--allow-paid",
        action="store_true",
        help="Permit metered OpenRouter calls (sets MIND_ALLOW_PAID=1)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Working directory for ChromaDB and other data (created if needed)",
    )
    parser.add_argument(
        "--mind-home",
        type=str,
        default=None,
        help="Override MIND_HOME (credentials / config root)",
    )
    parser.add_argument(
        "--launch-token",
        type=str,
        default=None,
        help="Unique token for this server instance (default: random UUID). "
        "Reported in /health and checked by POST /shutdown to prevent "
        "concurrent-launch races.",
    )
    args = parser.parse_args()

    global LAUNCH_TOKEN
    if args.launch_token:
        LAUNCH_TOKEN = args.launch_token
    if args.mind_home:
        os.environ["MIND_HOME"] = args.mind_home
    if args.data_dir:
        os.makedirs(args.data_dir, exist_ok=True)
        os.chdir(args.data_dir)

    if args.provider:
        os.environ[LLM_PROVIDER_ENV] = args.provider
    if args.allow_paid:
        os.environ[ALLOW_PAID_ENV] = "1"

    provider = llm_provider()
    if provider not in (PROVIDER_LOCAL, PROVIDER_CLAUDE_SUBSCRIPTION):
        _require_allow_paid(provider)
        from mind.project_config import OPENROUTER_API_KEY

        if not OPENROUTER_API_KEY:
            raise ValueError("OPENROUTER_API_KEY must be set in project_config.py")

    # Configure logging to capture logs in memory
    # Set root logger to WARNING to suppress noisy dependency logs (OpenAI, uvicorn, etc.)
    root_logger = logging.getLogger()
    # Prevent duplicate handlers if main() is called multiple times
    if LOG_HANDLER not in root_logger.handlers:
        root_logger.addHandler(LOG_HANDLER)
    root_logger.setLevel(logging.WARNING)

    # Set mind application logger to DEBUG for detailed observability
    mind_logger = logging.getLogger("mind")
    mind_logger.setLevel(logging.DEBUG)

    # Create the server instance
    server = MCPServer("NPC Mind Server")

    # Extract the underlying core MCP server
    mcp_server = server.mcp._mcp_server

    # Create the Starlette app
    starlette_app = create_starlette_app(mcp_server, debug=args.debug)

    print(f"Starting NPC Mind MCP server on http://{args.host}:{args.port}/sse")

    global _uvicorn_server
    config = uvicorn.Config(starlette_app, host=args.host, port=args.port)
    _uvicorn_server = uvicorn.Server(config)
    _uvicorn_server.run()


if __name__ == "__main__":
    main()
