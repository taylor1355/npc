---
name: pr-address-review
description: Handle PR review feedback — gather, triage, fix, record structured dispositions, and push once. Use after automated reviewers post comments or when the user relays review feedback.
argument-hint: "<PR number> [user context]"
---

# PR Address Review

Handle review feedback on a PR in `taylor1355/npc`. Gather all comments, triage by severity, fix systematically, record every finding's disposition in one structured `<!-- review-disposition:v1 -->` comment via `tools/pr_dispositions.sh`, and push once.

**One dense round:** a round ends in one push and one disposition comment the maintainer can read on a phone, not a trickle of per-item replies and pushes.

## Collaborative Stewardship (Anti-Rules-Lawyering)

- **Own the outcome, not just the wording of a finding.** When a reviewer points at a defect, read the surrounding code path and fix the root cause (and any adjacent instances of the same bug), rather than patching the narrowest line that silences the comment.
- **DECLINED is for findings that are factually wrong, never for fixes that are cheap.** If the fix costs less than the argument for declining it, make the fix. Never adopt a reviewer's hedge ("fine either way", "I'd lean toward keeping it") to launder a decline without your own verification.
- **No rules-lawyering.** Do not dismiss a legitimate concern because it was labeled `nit:` or "non-blocking", or because a prompt rule did not name the exact failure mode. Every finding — bot or human, nits included — reaches a real terminal disposition: **FIXED**, **DEFERRED** (with an explicit reason and tracking issue `NPC-<n>` / `#<n>` whose scope covers the site), **DECLINED** (with re-read `file:line` evidence or why no failure scenario exists), or **AWAITING** (for maintainer scope/design decisions).
- **Verify every premise by reading the committed code.** Never dismiss a finding on intuition alone, and never mark `FIXED` without re-reading the committed diff (`git show HEAD:<path>`) and confirming tests pass.

## Step 1: Gather All Feedback

Fetch all three GitHub surfaces (top-level comments, PR reviews, and inline review comments) without truncation:

```bash
gh pr view $PR_NUMBER --comments --json body,comments,reviews,headRefOid
gh api --paginate repos/taylor1355/npc/pulls/$PR_NUMBER/comments
```

Read every comment body in full. Number each finding `R<k>.<n>`, where `R<k>` is the k-th finished bot verdict on the PR (counted by creation time; an errored run is not a round).

## Step 2: Triage by Severity

Sort unresolved findings into tiers:
1. **Correctness** — bugs, logic errors, credential leaks, crashes. Fix first.
2. **Behavioral** — unintended mutations, missing guards, stale caches, async blocking.
3. **Architectural** — boundary violations, MCP/pipeline contract drift, CI parity (`ci.yml` ↔ `.pre-commit-config.yaml`).
4. **Style / Nits** — naming, formatting, docstrings. Fix them unless factually wrong.
5. **False positives** — verify by reading `file:line` and running tests before declining.

## Step 3: Execute Fixes & Verify Twice

1. Fix all agreed items in the PR's worktree.
2. Add a regression test for every bug fix and verify it fails against the un-fixed code.
3. Run the parity gates from `mind/` **twice** to confirm determinism:
   ```bash
   cd mind
   uv run ruff check src tests
   uv run ruff format --check src tests
   uv run pytest tests/unit tests/integration/test_http_endpoints.py tests/integration/test_memory_retrieval.py -q
   ```
4. Commit locally (do NOT amend commits that have already been pushed).

## Step 4: Post One Structured Disposition Comment

Post one new comment per round using `tools/pr_dispositions.sh` (never edit a previously posted disposition comment; re-state an id in a later round if its state changes):

```bash
printf '%s\n' \
  $'R1.1\tFIXED\t<commit-sha>\tshort summary of finding 1' \
  $'R1.2\tDECLINED\tre-read path.py:42; guard already present\tshort summary of finding 2' \
  $'R1.3\tDEFERRED\tNPC-1234\tshort summary of deferred item' \
  | ./tools/pr_dispositions.sh post $PR_NUMBER
```

Use `./tools/pr_dispositions.sh render $PR_NUMBER` to preview without posting, and `./tools/pr_dispositions.sh check $PR_NUMBER --for push` (or `--for ready`) to verify every finished round is covered.

## Step 5: Push Once & Wait for the Automated Re-Review

Push once after committing and posting the disposition comment. Do not manually post `@claude` after pushing — the push already triggers `.github/workflows/claude-review.yml`.
