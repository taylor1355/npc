#!/usr/bin/env python3
"""Should `claude-review.yml` review this pull_request event?

The only thing the gate decides is the ready flip and merge-only pushes. PRs open
as drafts and are marked ready only once merge-readiness has been established on
the draft, so a `ready_for_review` run for a head SHA that already has a review
would reopen a round that is already closed.

Decision, per `pull_request` event (a `workflow_dispatch` is a deliberate manual
lever and always reviews):

  any action, PR no longer open
      skip. An event queued before a merge still starts a run after it, and its
      findings could reach nobody. The payload's state is read first, then the
      live state, because the payload was captured when the event fired.
  opened / reopened
      always review, whatever the body holds.
  synchronize
      review, unless the pushed head is a merge whose first parent is the head
      last reviewed and the merge changed none of the paths the PR itself
      changes (see `merge_only_reason`).
  ready_for_review
      review iff no review has already started or finished for this head SHA.

"Already reviewed" is read from the workflow's own runs: a run for the same head
SHA whose `review` job is not skipped, cancelled or failed. A skipped run is how
this gate's own "no" shows up, so it never counts as a review.

Fails OPEN: if the runs API cannot be read the gate says review, with a warning.
The merge-only skip holds to the same rule: any lookup that cannot be completed,
a truncated file list, or an ambiguous history reviews.
A redundant review costs one run; a silent skip costs the whole review and looks
exactly like a pass.

Environment (set by the workflow):
  EVENT_NAME         github.event_name (pull_request or workflow_dispatch)
  EVENT_ACTION       pull_request action (opened, ready_for_review, ...)
  HEAD_SHA, RUN_ID, PR_NUMBER, GITHUB_REPOSITORY, GH_TOKEN   for the lookups
  GITHUB_EVENT_PATH  set by Actions for every step: the event payload, whose
                     pull_request.state feeds the not-open check. Absent or
                     unreadable, the PR is assumed open (failing open).
  GITHUB_OUTPUT      receives run=true|false and reason=<text>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

REVIEW_JOB = "review"
WORKFLOW_FILE = "claude-review.yml"

#: Conclusions of a `review` job that left no review behind.
#: An in-flight job (conclusion None) and `success` still count. Counting an
#: in-flight review is sound only because a run whose gate skips never joins the
#: review job's cancel group (`claude-review.yml`, job-level `concurrency`), so
#: the review it counts is not cancelled by the very run that counted it.
NOT_A_REVIEW = ("skipped", "cancelled", "failure", "timed_out", "startup_failure")


def already_reviewed(jobs_by_run: list) -> bool:
    """True when any prior run has a review job that did, or may yet, review.

    `jobs_by_run` is a list of job lists, one per OTHER run on the same head SHA.
    A job counts unless it was skipped (the gate said no), cancelled
    (superseded before it finished) or failed (see `NOT_A_REVIEW`).
    """
    for jobs in jobs_by_run:
        for job in jobs:
            if job.get("name") != REVIEW_JOB:
                continue
            if job.get("conclusion") in NOT_A_REVIEW:
                continue
            return True
    return False


def decide(
    action: str,
    jobs_by_run,
    event_name: str = "pull_request",
    merge_only=None,
    pr_state="open",
) -> tuple[bool, str]:
    """(review: bool, reason: str). `jobs_by_run` may be a callable (lazy lookup).

    `merge_only`, when given, is a callable returning the reason a `synchronize`
    push needs no review, or None when it does. Omitted, every push reviews.
    `pr_state` is the PR's state, or a callable returning it (lazy lookup).
    """
    if event_name == "workflow_dispatch":
        return True, "manual dispatch always reviews"
    state = (pr_state() if callable(pr_state) else pr_state) or "open"
    if state.lower() != "open":
        return (
            False,
            f"PR is not open ({state.lower()}); a review of a merged or closed PR reaches nobody",
        )
    if action == "synchronize" and merge_only is not None:
        skip_reason = merge_only()
        if skip_reason:
            return False, skip_reason
    if action == "ready_for_review":
        prior = jobs_by_run() if callable(jobs_by_run) else jobs_by_run
        if already_reviewed(prior):
            return (
                False,
                "a review already exists for this head SHA; marking ready does not re-review",
            )
        return True, "marked ready and no review has run for this head SHA"
    return True, f"action {action!r} reviews whatever the body holds"


def _gh_json(path: str):
    out = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def live_state(repo: str, number: str, payload_state: str) -> str:
    """The PR's state now. The payload's when it already says not-open, or when
    the lookup cannot be made -- failing open, as the rest of the gate does."""
    if (payload_state or "open").lower() != "open" or not (repo and number):
        return payload_state or "open"
    try:
        return str(_gh_json(f"repos/{repo}/pulls/{number}").get("state") or "open")
    except (subprocess.CalledProcessError, ValueError, OSError, AttributeError) as exc:
        print(f"::warning::could not read the PR's live state ({exc}); assuming open")
        return "open"


def event_pull_request(path: str) -> dict:
    """The event payload's `pull_request` object, or {} when it cannot be read."""
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, ValueError):
        return {}
    pr = payload.get("pull_request") if isinstance(payload, dict) else None
    return pr if isinstance(pr, dict) else {}


def _gh_pages(path: str) -> list:
    """Every element of a paginated array endpoint, pages concatenated."""
    out = subprocess.run(
        ["gh", "api", "--paginate", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    decoder = json.JSONDecoder()
    items: list = []
    index = 0
    while index < len(out):
        value, offset = decoder.raw_decode(out, index)
        if not isinstance(value, list):
            raise ValueError(f"expected a JSON array from {path}")
        items.extend(value)
        index = offset
        while index < len(out) and out[index].isspace():
            index += 1
    return items


def _paths(files: list) -> set[str]:
    paths: set[str] = set()
    for entry in files:
        for key in ("filename", "previous_filename"):
            if entry.get(key):
                paths.add(entry[key])
    return paths


#: The compare endpoint lists at most this many files; a list that long may be
#: truncated, and a truncated list cannot prove an empty intersection.
COMPARE_FILE_CAP = 300


def last_reviewed_head(repo: str, pr_number: str, head_sha: str, own_run_id: str) -> str | None:
    """Head SHA of the newest earlier run on this PR whose `review` job succeeded.

    Only `success` counts here, unlike `already_reviewed`: an in-flight review is
    about to be cancelled by this very push, so it reviewed nothing to compare to.
    """
    runs = _gh_json(
        f"repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs?event=pull_request&per_page=100"
    )["workflow_runs"]
    mine = [
        r
        for r in runs
        if str(r["id"]) != str(own_run_id)
        and r.get("head_sha") != head_sha
        and any(str(p.get("number")) == str(pr_number) for p in r.get("pull_requests") or [])
    ]
    for run in sorted(mine, key=lambda r: r.get("created_at") or "", reverse=True):
        jobs = _gh_json(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
        if any(j.get("name") == REVIEW_JOB and j.get("conclusion") == "success" for j in jobs):
            return run["head_sha"]
    return None


def merge_only_reason(repo: str, pr_number: str, head_sha: str, own_run_id: str) -> str | None:
    """Why a `synchronize` needs no review, or None when it does.

    Skips only when ALL hold: the head commit is a merge; its first parent is the
    head a review last succeeded on; and none of the files changed between those
    two heads is a file the PR itself changes. Everything else reviews, including
    any answer the API leaves in doubt.
    """
    parents = _gh_json(f"repos/{repo}/commits/{head_sha}").get("parents") or []
    if len(parents) < 2:
        return None
    reviewed = last_reviewed_head(repo, pr_number, head_sha, own_run_id)
    if reviewed is None or parents[0].get("sha") != reviewed:
        return None
    compare = _gh_json(
        f"repos/{repo}/compare/{reviewed}...{head_sha}?per_page={COMPARE_FILE_CAP}"
    )
    changed = compare.get("files") or []
    if len(changed) >= COMPARE_FILE_CAP:
        return None
    owned = _paths(_gh_pages(f"repos/{repo}/pulls/{pr_number}/files?per_page=100"))
    if not owned or owned & _paths(changed):
        return None
    return f"merge of base only; PR-owned diff unchanged since {reviewed[:12]}"


def prior_jobs(repo: str, head_sha: str, own_run_id: str) -> list:
    runs = _gh_json(
        f"repos/{repo}/actions/workflows/{WORKFLOW_FILE}/runs"
        f"?head_sha={head_sha}&event=pull_request&per_page=100"
    )["workflow_runs"]
    result = []
    for run in runs:
        if str(run["id"]) == str(own_run_id):
            continue
        result.append(_gh_json(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"])
    return result


def main() -> int:
    env = os.environ
    pr = event_pull_request(env.get("GITHUB_EVENT_PATH", ""))
    pr_state = str(pr.get("state") or "open")
    pr_number = env.get("PR_NUMBER") or str(pr.get("number") or "")

    def lookup():
        return prior_jobs(env["GITHUB_REPOSITORY"], env["HEAD_SHA"], env["RUN_ID"])

    def merge_only():
        return merge_only_reason(
            env["GITHUB_REPOSITORY"],
            pr_number,
            env["HEAD_SHA"],
            env["RUN_ID"],
        )

    try:
        review, reason = decide(
            env.get("EVENT_ACTION", ""),
            lookup,
            env.get("EVENT_NAME", "pull_request"),
            merge_only,
            lambda: live_state(env.get("GITHUB_REPOSITORY", ""), pr_number, pr_state),
        )
    except (subprocess.CalledProcessError, KeyError, ValueError, OSError) as exc:
        print(f"::warning::review gate could not decide ({exc}); reviewing")
        return _emit(True, "gate error; failing open")
    return _emit(review, reason)


def _emit(review: bool, reason: str) -> int:
    print(f"REVIEW GATE: {'review' if review else 'skip'} -- {reason}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(f"run={'true' if review else 'false'}\nreason={reason}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
