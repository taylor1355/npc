"""Start an ``opencode serve`` that ``MIND_OPENCODE_ATTACH_URL`` can point at.

    python -m mind.apis.opencode_serve [--port 4096]

A server's own environment decides its credentials, agents and history, so it needs the
same one a self-contained call gets. Extra arguments go to ``opencode serve``.
"""

import subprocess
import sys

from mind.apis.subscription_llm import _opencode_environment, find_opencode_cli


def main() -> int:
    command = [find_opencode_cli(), "serve", "--pure", *(sys.argv[1:] or ["--port", "4096"])]
    try:
        return subprocess.call(command, env=_opencode_environment())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
