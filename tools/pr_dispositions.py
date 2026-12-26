#!/usr/bin/env python3
"""Record and check a PR's review dispositions, one new comment per round.

One comment per review round records how its findings were disposed of. Each
comment's first line is a machine marker:

    <!-- review-disposition:v1 {json} -->

followed by a markdown table rendered from the same data. Posted comments are
never edited: a later state change (for example, AWAITING becoming FIXED) is
re-stated under its original id in the later round's comment. Readers fold
every disposition comment oldest-first, and the newest statement of an id wins.

Subcommands:
    post   <PR> [--repo OWNER/REPO]   reads TSV rows on stdin and posts one new comment
    render <PR> [--repo OWNER/REPO]   prints the rendered comment without posting
    check  <PR> --for push|ready|report [--repo OWNER/REPO]
                                      checks whether every finished bot verdict has a
                                      disposition row (and for ready/report, no OPEN or
                                      AWAITING rows remain)

TSV row format (one per line on stdin):
    <id>\t<DISPOSITION>\t<evidence>\t<finding>

Dispositions:
    FIXED     evidence is a commit SHA reachable from HEAD (or 'PR-body')
    DEFERRED  evidence cites a tracking issue (e.g. NPC-1967 or #82)
    DECLINED  evidence states the re-read reason
    AWAITING  evidence names whose answer it waits on
    NONE      for a clean round with zero findings

Exit codes:
    0  ok
    1  refused (reason printed)
    2  CANNOT CHECK or usage error
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass

MARKER_PREFIX = "<!-- review-disposition:v1 "
MARKER_SUFFIX = " -->"
VALID_DISPOSITIONS = ("FIXED", "DEFERRED", "DECLINED", "AWAITING", "NONE")
BOT_LOGINS = ("claude[bot]", "claude")
ROW_ID_RE = re.compile(r"^R(\d+)(?:\.(\d+))?$")
ISSUE_REF_RE = re.compile(r"(?:[A-Z]+-\d+|#\d+)")
HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
MAX_FINDING_LEN = 160


@dataclass(frozen=True)
class Row:
    id: str
    disposition: str
    evidence: str
    finding: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "disposition": self.disposition,
            "evidence": self.evidence,
            "finding": self.finding,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Row:
        return cls(
            id=str(data["id"]),
            disposition=str(data["disposition"]),
            evidence=str(data.get("evidence") or ""),
            finding=str(data.get("finding") or ""),
        )


def parse_tsv_rows(text: str) -> list[Row]:
    """Parse TAB-separated disposition rows from stdin text."""
    rows: list[Row] = []
    text = text.lstrip("\ufeff")
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\r\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            raise ValueError(
                f"line {lineno}: expected 4 tab-separated columns "
                f"(<id>\\t<DISPOSITION>\\t<evidence>\\t<finding>), got {len(parts)}"
            )
        row_id, disp, evidence = parts[0].strip(), parts[1].strip().upper(), parts[2].strip()
        finding = "\t".join(parts[3:]).strip()
        rows.append(Row(id=row_id, disposition=disp, evidence=evidence, finding=finding))
    return rows


def validate_rows(rows: Sequence[Row], *, verify_sha: bool = False) -> list[str]:
    """Return a list of validation error messages (empty when all rows are valid)."""
    errors: list[str] = []
    if not rows:
        return ["no disposition rows provided"]
    seen_ids: set[str] = set()
    for row in rows:
        if not ROW_ID_RE.match(row.id):
            errors.append(f"{row.id!r}: id must look like R<k> or R<k>.<n>")
        if row.id in seen_ids:
            errors.append(f"{row.id}: duplicate row id in the same comment")
        seen_ids.add(row.id)
        if row.disposition not in VALID_DISPOSITIONS:
            errors.append(
                f"{row.id}: invalid disposition {row.disposition!r} "
                f"(expected one of {', '.join(VALID_DISPOSITIONS)})"
            )
        if "@" in row.evidence or "@" in row.finding:
            errors.append(f"{row.id}: '@' is forbidden in disposition text (avoids @claude loops)")
        if "\n" in row.evidence or "\n" in row.finding:
            errors.append(f"{row.id}: newlines are forbidden inside a row")
        if len(row.finding) > MAX_FINDING_LEN:
            errors.append(f"{row.id}: finding exceeds {MAX_FINDING_LEN} chars ({len(row.finding)})")
        if row.disposition == "FIXED":
            if not row.evidence:
                errors.append(f"{row.id}: FIXED requires a commit SHA (or 'PR-body')")
            elif verify_sha and row.evidence.lower() != "pr-body":
                if not HEX_SHA_RE.match(row.evidence) or not _sha_reachable(row.evidence):
                    errors.append(f"{row.id}: FIXED SHA {row.evidence!r} is not reachable from HEAD")
        elif row.disposition == "DEFERRED":
            if not ISSUE_REF_RE.search(row.evidence):
                errors.append(f"{row.id}: DEFERRED requires an issue reference (e.g. NPC-123 or #45)")
        elif row.disposition == "DECLINED":
            if not row.evidence:
                errors.append(f"{row.id}: DECLINED requires an explicit reason")
        elif row.disposition == "AWAITING":
            if not row.evidence:
                errors.append(f"{row.id}: AWAITING requires naming whose answer it waits on")
    return errors


def _sha_reachable(sha: str) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "HEAD"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def parse_disposition_marker(body: str) -> dict | None:
    """Extract the JSON payload from a comment whose first line is the v1 marker."""
    if not isinstance(body, str):
        return None
    first_line = body.splitlines()[0].strip() if body.splitlines() else ""
    if not (first_line.startswith(MARKER_PREFIX) and first_line.endswith(MARKER_SUFFIX)):
        return None
    raw_json = first_line[len(MARKER_PREFIX) : -len(MARKER_SUFFIX)]
    try:
        payload = json.loads(raw_json)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def fold_dispositions(comments: Sequence[dict]) -> dict[str, Row]:
    """Fold all disposition comments oldest-first; newest statement of each id wins."""
    folded: dict[str, Row] = {}
    for comment in comments:
        payload = parse_disposition_marker(comment.get("body") or "")
        if not payload:
            continue
        for item in payload.get("rows") or []:
            if isinstance(item, dict) and "id" in item and "disposition" in item:
                row = Row.from_dict(item)
                folded[row.id] = row
    return folded


def render_comment(
    rows: Sequence[Row],
    *,
    prior_folded: dict[str, Row] | None = None,
    round_number: int | None = None,
) -> str:
    """Render one structured `review-disposition:v1` markdown comment."""
    merged = dict(prior_folded or {})
    for row in rows:
        merged[row.id] = row
    pending = [r for r in merged.values() if r.disposition == "AWAITING"]

    payload = {
        "round": round_number,
        "rows": [r.to_dict() for r in rows],
    }
    marker = f"{MARKER_PREFIX}{json.dumps(payload, separators=(',', ':'))}{MARKER_SUFFIX}"

    heading = f"### Review disposition (round {round_number})" if round_number else "### Review disposition"
    status_line = (
        f"{len(pending)} item(s) awaiting decision." if pending else "0 items open or awaiting."
    )

    lines = [
        marker,
        "",
        heading,
        "",
        status_line,
        "",
        "| Id | Disposition | Evidence | Finding |",
        "|---|---|---|---|",
    ]
    for row in rows:
        ev = f"`{row.evidence}`" if row.disposition == "FIXED" and HEX_SHA_RE.match(row.evidence) else row.evidence
        lines.append(f"| {row.id} | **{row.disposition}** | {ev} | {row.finding} |")

    if pending:
        lines.extend(["", "**Still awaiting:**"])
        for row in pending:
            lines.append(f"- {row.id} ({row.evidence}): {row.finding}")

    return "\n".join(lines) + "\n"


def _resolve_repo(repo: str | None) -> str:
    if repo:
        return repo
    proc = subprocess.run(
        ["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError("could not determine repository; pass --repo OWNER/REPO")
    return proc.stdout.strip()


def _fetch_issue_comments(repo: str, pr: int) -> list[dict]:
    proc = subprocess.run(
        ["gh", "api", "--paginate", f"repos/{repo}/issues/{pr}/comments?per_page=100"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh api failed: {proc.stderr.strip()}")
    out = proc.stdout.strip()
    if not out:
        return []
    decoder = json.JSONDecoder()
    items: list[dict] = []
    idx = 0
    while idx < len(out):
        val, idx = decoder.raw_decode(out, idx)
        if isinstance(val, list):
            items.extend(val)
        while idx < len(out) and out[idx].isspace():
            idx += 1
    return items


def _count_finished_bot_verdicts(comments: Sequence[dict]) -> int:
    count = 0
    for comment in comments:
        login = str(((comment.get("user") or {}).get("login")) or "").lower()
        body = str(comment.get("body") or "")
        if login not in BOT_LOGINS:
            continue
        lower = body.lower()
        if "claude encountered an error" in lower:
            continue
        if "claude finished" in lower or "verdict:" in lower or "design:" in lower:
            count += 1
    return count


def check_state(comments: Sequence[dict], mode: str) -> tuple[int, str]:
    """Return (exit_code, message) for `check --for push|ready|report`."""
    rounds = _count_finished_bot_verdicts(comments)
    folded = fold_dispositions(comments)
    covered_rounds: set[int] = set()
    for row_id in folded:
        match = ROW_ID_RE.match(row_id)
        if match:
            covered_rounds.add(int(match.group(1)))

    missing = [r for r in range(1, rounds + 1) if r not in covered_rounds]
    if missing:
        missing_str = ", ".join(f"R{r}" for r in missing)
        return 1, f"missing disposition rows for finished review round(s): {missing_str}"

    if mode in ("ready", "report"):
        awaiting = [r.id for r in folded.values() if r.disposition == "AWAITING"]
        if awaiting:
            return 1, f"AWAITING row(s) block {mode}: {', '.join(awaiting)}"

    return 0, f"ok ({rounds} finished verdict(s), {len(folded)} dispositioned row(s))"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("post", "render"):
        p = sub.add_parser(name)
        p.add_argument("pr", type=int)
        p.add_argument("--repo", default=None)
        p.add_argument("--round", type=int, default=None, dest="round_number")

    p_check = sub.add_parser("check")
    p_check.add_argument("pr", type=int)
    p_check.add_argument("--for", dest="mode", choices=("push", "ready", "report"), required=True)
    p_check.add_argument("--repo", default=None)

    args = parser.parse_args(argv)
    try:
        repo = _resolve_repo(args.repo)
        comments = _fetch_issue_comments(repo, args.pr)
    except RuntimeError as exc:
        print(f"CANNOT CHECK: {exc}", file=sys.stderr)
        return 2

    if args.cmd == "check":
        code, msg = check_state(comments, args.mode)
        print(msg)
        return code

    raw_stdin = sys.stdin.read()
    try:
        rows = parse_tsv_rows(raw_stdin)
    except ValueError as exc:
        print(f"INVALID INPUT: {exc}", file=sys.stderr)
        return 2

    errors = validate_rows(rows, verify_sha=(args.cmd == "post"))
    if errors:
        for err in errors:
            print(f"REFUSED: {err}", file=sys.stderr)
        return 1

    prior = fold_dispositions(comments)
    round_num = args.round_number or _count_finished_bot_verdicts(comments) or None
    body = render_comment(rows, prior_folded=prior, round_number=round_num)

    if args.cmd == "render":
        sys.stdout.write(body)
        return 0

    proc = subprocess.run(
        ["gh", "pr", "comment", str(args.pr), "--repo", repo, "--body-file", "-"],
        input=body,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"FAILED TO POST: {proc.stderr.strip()}", file=sys.stderr)
        return 2
    print(proc.stdout.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
