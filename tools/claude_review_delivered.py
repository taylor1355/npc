#!/usr/bin/env python3
"""Did this `claude-review.yml` run post a review on the PR?

A review step can end `subtype: success`, `is_error: false` and still post
nothing (for example, when tool calls are refused and the model exits cleanly
without commenting). The action's outcome says the model stopped without an
error; it does not say the model delivered anything. Only the PR can say that.

A run has delivered when, since `--since` (the moment the review job began), a
Claude bot login has:

  * submitted a pull request review, or posted an inline review comment; or
  * created or edited an issue comment whose body carries model-written content:
    the line-anchored `Verdict:` / `Design:` line every review ends with, or the
    untracked-run marker a dispatched review opens with.

The action's own "Claude finished @<user>'s task" header does NOT count on its
own: the action writes it into the tracking comment when the step succeeds,
whether or not the model wrote a word.

Prints exactly one line:

    REVIEW-DELIVERED: yes (<what was found>)
    REVIEW-DELIVERED: no (<what was looked at>)
    REVIEW-DELIVERED: unknown (<why the PR could not be read>)

`unknown` is never folded into `yes`: a check that could not look must not
report a review it did not see. The workflow treats it as `no`.

Usage:
    python3 tools/claude_review_delivered.py --repo OWNER/NAME --pr N --since ISO8601

Exit codes:
    0  yes or no
    2  unknown (CANNOT CHECK)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
import sys
from collections.abc import Sequence

DEFAULT_BOT_LOGINS = ("claude[bot]", "claude")

#: The first line a dispatched (untracked) review's one comment opens with; the
#: workflow's prompt spells it verbatim.
UNTRACKED_MARKER = "Claude finished this review (untracked run)."

#: Line-anchored verdict or design marker written by the model in every review.
VERDICT_LINE = re.compile(
    r"(?mi)^\s*(?:##+\s*|\*\*)?(?:Verdict|Design)(?:\*\*)?:\s*\S"
)


def parse_timestamp(value: object) -> _dt.datetime | None:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime, or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=_dt.UTC)
    return parsed.astimezone(_dt.UTC)


def _comment_author(item: object) -> str:
    if not isinstance(item, dict):
        return ""
    user = item.get("user") or item.get("author") or {}
    if isinstance(user, dict):
        return str(user.get("login") or "").lower()
    return ""


def _is_bot(item: object, logins: Sequence[str]) -> bool:
    return _comment_author(item) in {login.lower() for login in logins}


def _since(item: dict, keys: Sequence[str], since: _dt.datetime) -> bool:
    """True when any of the item's `keys` timestamps is at or after `since`."""
    for key in keys:
        stamp = parse_timestamp(item.get(key))
        if stamp is not None and stamp >= since:
            return True
    return False


def carries_review_content(body: object) -> bool:
    """True when a comment body holds content only the model writes."""
    if not isinstance(body, str):
        return False
    return UNTRACKED_MARKER.lower() in body.lower() or VERDICT_LINE.search(body) is not None


def delivered(
    comments: Sequence[object],
    reviews: Sequence[object],
    review_comments: Sequence[object],
    since: _dt.datetime,
    logins: Sequence[str] = DEFAULT_BOT_LOGINS,
) -> str | None:
    """What this run posted, as a short description, or None when it posted nothing."""
    for review in reviews:
        if (
            isinstance(review, dict)
            and _is_bot(review, logins)
            and _since(review, ("submitted_at",), since)
        ):
            return f"a pull request review {review.get('html_url') or ''}".strip()
    for comment in review_comments:
        if (
            isinstance(comment, dict)
            and _is_bot(comment, logins)
            and _since(comment, ("created_at", "updated_at"), since)
        ):
            return f"an inline review comment {comment.get('html_url') or ''}".strip()
    for comment in comments:
        if (
            isinstance(comment, dict)
            and _is_bot(comment, logins)
            and _since(comment, ("updated_at", "created_at"), since)
            and carries_review_content(comment.get("body"))
        ):
            return f"a review comment {comment.get('html_url') or ''}".strip()
    return None


def _gh_api_pages(path: str) -> list:
    """Fetch a paginated GitHub REST array endpoint via `gh api --paginate`."""
    try:
        proc = subprocess.run(
            ["gh", "api", "--paginate", path],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RuntimeError(f"gh api {path} failed: {exc}") from exc
    out = proc.stdout.strip()
    if not out:
        return []
    decoder = json.JSONDecoder()
    items: list = []
    index = 0
    while index < len(out):
        try:
            value, offset = decoder.raw_decode(out, index)
        except ValueError as exc:
            raise RuntimeError(f"invalid JSON from gh api {path}: {exc}") from exc
        if isinstance(value, list):
            items.extend(value)
        index = offset
        while index < len(out) and out[index].isspace():
            index += 1
    return items


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument(
        "--since",
        required=True,
        help="ISO-8601 moment the review job began",
    )
    args = parser.parse_args(argv)

    since = parse_timestamp(args.since)
    if since is None:
        print(f"REVIEW-DELIVERED: unknown (--since {args.since!r} is not an ISO-8601 timestamp)")
        return 2
    try:
        comments = _gh_api_pages(f"repos/{args.repo}/issues/{args.pr}/comments?per_page=100")
        reviews = _gh_api_pages(f"repos/{args.repo}/pulls/{args.pr}/reviews?per_page=100")
        inline = _gh_api_pages(f"repos/{args.repo}/pulls/{args.pr}/comments?per_page=100")
    except RuntimeError as exc:
        print(f"REVIEW-DELIVERED: unknown ({exc})")
        return 2

    found = delivered(comments, reviews, inline, since)
    if found:
        print(f"REVIEW-DELIVERED: yes ({found})")
    else:
        print(
            "REVIEW-DELIVERED: no (no review, inline comment, or comment carrying a "
            f"`Verdict:`/`Design:` line or the untracked-run marker from "
            f"{' or '.join(DEFAULT_BOT_LOGINS)} since {args.since})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
