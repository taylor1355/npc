#!/usr/bin/env python3
"""Did a failed claude-code-action run ever reach the model?

The Claude workflows (`claude-review.yml`, `claude.yml`) run on the secondary
account first (`CLAUDE_CODE_OAUTH_TOKEN_SECONDARY`) and retry a failed run once
on the primary. The retry is only safe when the first run did no work: a run
that reviewed the PR and then failed may already have posted findings, and
running again would post them twice and spend the second account's quota on a
duplicate.

The discriminator is structural, not a match on error text. A run that reached
the model records per-model token usage in its result message (`modelUsage`,
one key per model used). Exhausted-account or expired-token runs end after one
turn with `is_error: true` and an EMPTY `modelUsage`, because no model call
succeeded.

Prints exactly one of:

    REACHED-MODEL: yes     the run did model work; do not retry
    REACHED-MODEL: no      the run never reached the model; retrying is safe
    REACHED-MODEL: unknown the execution file is missing or unparseable, has
                           no result message, or its result carries neither
                           modelUsage nor total_cost_usd

`unknown` is reported as itself, never folded into `no`. The workflow decides
what an unknown means (it retries, since a failed run with no readable record
most likely failed before any model call).

Usage:
    python3 tools/claude_run_reached_model.py --execution-file <path>

Exit codes:
    0  yes or no, established from the result message
    2  unknown (CANNOT CHECK)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


class CannotCheck(Exception):
    """The execution file could not be read or lacked the fields to decide."""


def load_messages(path: Path) -> list:
    """Every message in the execution file (JSON array, single dict, or NDJSON)."""
    if not path.is_file():
        raise CannotCheck(f"execution file {path} does not exist")
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise CannotCheck(f"execution file {path} is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        messages = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise CannotCheck(
                    f"execution file {path} is neither a JSON document nor NDJSON "
                    f"(line {number}: {exc})"
                ) from exc
        return messages
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise CannotCheck(f"execution file {path} holds a JSON {type(data).__name__}, not a list")


def result_message(messages: list) -> dict:
    """The LAST `type: result` message, the one that ended the run."""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("type") == "result":
            return message
    raise CannotCheck(
        "the execution file holds no `type: result` message, so whether the model ran is unknown"
    )


def reached_model(result: dict) -> bool:
    """True when the result message records any per-model usage.

    `modelUsage` is the primary signal. A result that omits it falls back to
    `total_cost_usd`, because a zero cost with no usage record is the same
    "never reached the model" shape. A result carrying neither raises.
    """
    usage = result.get("modelUsage")
    if isinstance(usage, dict):
        return len(usage) > 0
    cost = result.get("total_cost_usd")
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        return cost > 0
    raise CannotCheck(
        "the result message carries neither modelUsage nor total_cost_usd, "
        "so whether the model ran is unknown"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--execution-file",
        required=True,
        type=Path,
        help="claude-code-action's execution file",
    )
    args = parser.parse_args(argv)
    try:
        reached = reached_model(result_message(load_messages(args.execution_file)))
    except CannotCheck as exc:
        print(f"REACHED-MODEL: unknown ({exc})")
        return 2
    print(f"REACHED-MODEL: {'yes' if reached else 'no'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
