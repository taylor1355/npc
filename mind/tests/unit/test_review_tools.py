"""Unit tests for the repository's PR review automation tools and workflow contracts."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


def _load_tool(name: str):
    path = TOOLS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gate = _load_tool("claude_review_gate")
reached = _load_tool("claude_run_reached_model")
delivered = _load_tool("claude_review_delivered")
dispositions = _load_tool("pr_dispositions")


class TestClaudeReviewGate:
    def test_workflow_dispatch_always_reviews(self):
        run, reason = gate.decide(
            "ready_for_review", [], event_name="workflow_dispatch", pr_state="closed"
        )
        assert run is True
        assert "dispatch" in reason

    def test_closed_or_merged_pr_skips(self):
        run, reason = gate.decide("synchronize", [], pr_state="closed")
        assert run is False
        assert "not open" in reason

    def test_ready_for_review_skips_when_already_reviewed(self):
        prior = [[{"name": "review", "conclusion": "success"}]]
        run, reason = gate.decide("ready_for_review", prior)
        assert run is False
        assert "already exists" in reason

    def test_ready_for_review_counts_in_flight_review_as_already_reviewed(self):
        prior = [[{"name": "review", "conclusion": None}]]
        run, _ = gate.decide("ready_for_review", prior)
        assert run is False

    @pytest.mark.parametrize("conclusion", ["skipped", "cancelled", "failure", "timed_out"])
    def test_ready_for_review_runs_when_prior_review_did_not_succeed(self, conclusion):
        prior = [[{"name": "review", "conclusion": conclusion}]]
        run, _ = gate.decide("ready_for_review", prior)
        assert run is True

    def test_synchronize_skips_on_merge_only_reason(self):
        run, reason = gate.decide("synchronize", [], merge_only=lambda: "merge of base only")
        assert run is False
        assert reason == "merge of base only"

    def test_opened_always_reviews(self):
        run, _ = gate.decide("opened", [])
        assert run is True


class TestClaudeRunReachedModel:
    def test_non_empty_model_usage_means_yes(self, tmp_path):
        f = tmp_path / "exec.json"
        f.write_text(
            json.dumps([{"type": "result", "modelUsage": {"claude-sonnet": {"inputTokens": 10}}}]),
            encoding="utf-8",
        )
        assert reached.main(["--execution-file", str(f)]) == 0
        assert reached.reached_model(reached.result_message(reached.load_messages(f))) is True

    def test_empty_model_usage_means_no(self, tmp_path):
        f = tmp_path / "exec.json"
        f.write_text(
            json.dumps({"type": "result", "is_error": True, "modelUsage": {}}),
            encoding="utf-8",
        )
        assert reached.main(["--execution-file", str(f)]) == 0
        assert reached.reached_model(reached.result_message(reached.load_messages(f))) is False

    def test_ndjson_with_total_cost_fallback(self, tmp_path):
        f = tmp_path / "exec.ndjson"
        f.write_text(
            '{"type": "assistant"}\n{"type": "result", "total_cost_usd": 0.0}\n',
            encoding="utf-8",
        )
        assert reached.reached_model(reached.result_message(reached.load_messages(f))) is False

    def test_missing_or_incomplete_file_exits_2(self, tmp_path):
        assert reached.main(["--execution-file", str(tmp_path / "missing.json")]) == 2
        empty_result = tmp_path / "no_fields.json"
        empty_result.write_text(json.dumps([{"type": "result"}]), encoding="utf-8")
        assert reached.main(["--execution-file", str(empty_result)]) == 2


class TestClaudeReviewDelivered:
    def test_action_header_alone_does_not_count(self):
        since = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.UTC)
        comments = [
            {
                "user": {"login": "claude[bot]"},
                "updated_at": "2026-12-26T12:05:00Z",
                "body": "**Claude finished @taylor1355's task in 8s**",
                "html_url": "https://example.test/c1",
            }
        ]
        assert delivered.delivered(comments, [], [], since) is None

    def test_verdict_line_in_bot_comment_counts(self):
        since = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.UTC)
        comments = [
            {
                "user": {"login": "claude[bot]"},
                "updated_at": "2026-12-26T12:05:00Z",
                "body": "### Review\n\nVerdict: ship\n",
                "html_url": "https://example.test/c2",
            }
        ]
        found = delivered.delivered(comments, [], [], since)
        assert found is not None and "c2" in found

    def test_untracked_marker_counts(self):
        since = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.UTC)
        comments = [
            {
                "user": {"login": "claude"},
                "created_at": "2026-12-26T12:01:00Z",
                "body": f"{delivered.UNTRACKED_MARKER}\n\nLooks good.",
                "html_url": "https://example.test/c3",
            }
        ]
        assert delivered.delivered(comments, [], [], since) is not None

    def test_inline_review_comment_from_bot_counts(self):
        since = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.UTC)
        inline = [
            {
                "user": {"login": "claude[bot]"},
                "created_at": "2026-12-26T12:02:00Z",
                "html_url": "https://example.test/i1",
            }
        ]
        found = delivered.delivered([], [], inline, since)
        assert found is not None and "i1" in found

    def test_stale_comment_before_since_does_not_count(self):
        since = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.UTC)
        comments = [
            {
                "user": {"login": "claude[bot]"},
                "updated_at": "2026-12-26T11:59:59Z",
                "body": "Verdict: ship",
            }
        ]
        assert delivered.delivered(comments, [], [], since) is None


class TestPrDispositions:
    def test_parse_validate_render_and_fold_roundtrip(self):
        tsv = (
            "R1.1\tFIXED\tabc1234\tshould-fix: missing auth cooldown\n"
            "R1.2\tDECLINED\tre-read foo.py:10; guard exists\tnit: add guard\n"
            "R1.3\tDEFERRED\tNPC-1967\tfollow-up tracking\n"
            "R1.4\tAWAITING\tTaylor\tdesign-judgement: default model\n"
        )
        rows = dispositions.parse_tsv_rows(tsv)
        assert dispositions.validate_rows(rows, verify_sha=False) == []

        rendered = dispositions.render_comment(rows, round_number=1)
        assert rendered.startswith(dispositions.MARKER_PREFIX)
        assert "1 item(s) awaiting decision." in rendered

        folded = dispositions.fold_dispositions([{"body": rendered}])
        assert set(folded) == {"R1.1", "R1.2", "R1.3", "R1.4"}
        assert folded["R1.4"].disposition == "AWAITING"

        # A second comment re-stating R1.4 as FIXED clears the awaiting state.
        r2_rows = dispositions.parse_tsv_rows("R1.4\tFIXED\tdef5678\tsettled default model\n")
        rendered2 = dispositions.render_comment(r2_rows, prior_folded=folded, round_number=2)
        assert "0 items open or awaiting." in rendered2

        comments = [
            {"user": {"login": "claude[bot]"}, "body": "Claude finished\n\nVerdict: needs work"},
            {"user": {"login": "taylor1355"}, "body": rendered},
            {"user": {"login": "taylor1355"}, "body": rendered2},
        ]
        code, _ = dispositions.check_state(comments, "ready")
        assert code == 0

    def test_validation_rejects_bad_rows(self):
        rows = dispositions.parse_tsv_rows(
            "bad\tFIXED\t\t@claude mention\nR1.1\tDEFERRED\tno-issue-link\tsome finding\n"
        )
        errors = dispositions.validate_rows(rows, verify_sha=False)
        assert any("id must look like" in e for e in errors)
        assert any("'@'" in e for e in errors)
        assert any("DEFERRED requires an issue reference" in e for e in errors)

    def test_check_refuses_undispositioned_round_and_awaiting_on_ready(self):
        bot_verdict = {"user": {"login": "claude[bot]"}, "body": "Claude finished\n\nVerdict: ship"}
        code, msg = dispositions.check_state([bot_verdict], "push")
        assert code == 1
        assert "R1" in msg

        awaiting_body = dispositions.render_comment(
            dispositions.parse_tsv_rows("R1.1\tAWAITING\tTaylor\tscope question\n"),
            round_number=1,
        )
        comments = [bot_verdict, {"user": {"login": "taylor1355"}, "body": awaiting_body}]
        assert dispositions.check_state(comments, "push")[0] == 0
        assert dispositions.check_state(comments, "ready")[0] == 1


class TestWorkflowContracts:
    def test_claude_review_workflow_has_gate_secondary_oauth_delivery_and_full_diff_rule(self):
        text = (WORKFLOWS_DIR / "claude-review.yml").read_text(encoding="utf-8")
        assert "python3 tools/claude_review_gate.py" in text
        assert "python3 tools/claude_run_reached_model.py" in text
        assert "python3 tools/claude_review_delivered.py" in text
        assert "CLAUDE_CODE_OAUTH_TOKEN_SECONDARY" in text
        assert "Bash(git grep:*)" in text
        assert "Bash(python3 -m unittest:*)" in text
        assert "review-disposition:v1" in text
        assert "git show --cc" in text
        assert "every file in `gh pr diff` line by line" in text
        assert delivered.UNTRACKED_MARKER in text

    def test_claude_mention_workflow_has_secondary_first_oauth(self):
        text = (WORKFLOWS_DIR / "claude.yml").read_text(encoding="utf-8")
        assert "CLAUDE_CODE_OAUTH_TOKEN_SECONDARY" in text
        assert "python3 tools/claude_run_reached_model.py" in text
