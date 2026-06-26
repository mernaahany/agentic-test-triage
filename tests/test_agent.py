"""
Unit tests for the triage agent.

These test the classifier, fix recommender, and graph in isolation
without requiring external services (GitHub, Slack, UiPath).

Set OPENROUTER_API_KEY to run LLM-dependent tests.
"""

import os
import pytest
from unittest.mock import patch, MagicMock

# Ensure agent package is importable
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.state import (
    TriageState,
    Evidence,
    Classification,
    FixRecommendation,
    VALID_FAILURE_CLASSES,
    VALID_FIX_TYPES,
)
from agent.classifiers import classify_failure, _classify_by_rules
from agent.fixes import recommend_fix, _validate_fix_type, _validate_risk_level, _validate_confidence
from agent.graph import (
    build_graph,
    load_evidence,
    classify,
    recommend,
    prepare_writeback,
    apply_decision,
    finalize,
    _extract_test_names,
    _build_pr_comment,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_evidence() -> Evidence:
    return {
        "repo": "acme/webapp-tests",
        "run_id": "1234567890",
        "run_number": "42",
        "sha": "a1b2c3d4e5f67890",
        "actor": "octocat",
        "pr_number": 123,
        "pr_title": "Fix login flow",
        "pr_branch": "fix/login",
        "artifact_name": "test-evidence",
        "log_text": "",
        "test_name": None,
    }


@pytest.fixture
def selector_failure_log() -> str:
    return """
FAILED tests/test_login.py::TestLogin::test_login_button_click
    selenium.common.exceptions.NoSuchElementException: 
    Message: no such element: Unable to locate element: {"method":"css selector","selector":"#login-button"}
      (Session info: chrome=120.0.6099.109)
    """


@pytest.fixture
def assertion_failure_log() -> str:
    return """
FAILED tests/test_checkout.py::test_cart_total
    AssertionError: assert 99.99 == 89.99
    expected: 89.99
    actual: 99.99
    """


@pytest.fixture
def environment_failure_log() -> str:
    return """
FAILED tests/test_api.py::test_health_check
    requests.exceptions.ConnectionError: 
    MaxRetryError: HTTPConnectionPool(host='localhost', port=8000): 
    Max retries exceeded with url: /health (Caused by NewConnectionError: 
    Failed to establish a new connection: [Errno 111] Connection refused)
    """


# ── Classifier Tests ─────────────────────────────────────────────────────────

class TestClassifiers:
    """Tests for rule-based classification."""

    def test_classify_selector_issue(self, selector_failure_log):
        result = classify_failure(selector_failure_log, "test_login_button_click")
        assert result["failure_class"] == "selector_issue"
        assert result["confidence"] >= 0.8
        assert "locator" in result["reasoning"].lower() or "selector" in result["reasoning"].lower()

    def test_classify_assertion_mismatch(self, assertion_failure_log):
        result = classify_failure(assertion_failure_log, "test_cart_total")
        assert result["failure_class"] == "assertion_mismatch"
        assert result["confidence"] >= 0.8

    def test_classify_environment_issue(self, environment_failure_log):
        result = classify_failure(environment_failure_log, "test_health_check")
        assert result["failure_class"] == "environment_issue"
        assert result["confidence"] >= 0.7

    def test_classify_unknown_with_empty_log(self):
        result = classify_failure("some random text without patterns", "test_something")
        assert result["failure_class"] == "unknown"
        assert result["confidence"] < 0.5

    def test_classify_returns_valid_structure(self, selector_failure_log):
        result = classify_failure(selector_failure_log)
        assert "failure_class" in result
        assert "confidence" in result
        assert "reasoning" in result
        assert "evidence_snippet" in result
        assert 0.0 <= result["confidence"] <= 1.0

    def test_classify_failure_class_is_valid(self, selector_failure_log):
        result = classify_failure(selector_failure_log)
        assert result["failure_class"] in VALID_FAILURE_CLASSES

    def test_rule_based_direct(self, selector_failure_log):
        """Test the internal rule matcher directly."""
        rule_result = _classify_by_rules(selector_failure_log)
        assert rule_result is not None
        failure_class, confidence, snippet = rule_result
        assert failure_class == "selector_issue"
        assert len(snippet) > 0


# ── Fix Validation Tests ─────────────────────────────────────────────────────

class TestFixValidation:
    """Tests for fix type and risk level validation."""

    def test_validate_known_fix_type(self):
        assert _validate_fix_type("selector_replacement") == "selector_replacement"

    def test_validate_unknown_fix_type_fallback(self):
        assert _validate_fix_type("not_a_real_type") == "manual_investigation"

    def test_validate_known_risk_level(self):
        assert _validate_risk_level("low") == "low"
        assert _validate_risk_level("high") == "high"

    def test_validate_unknown_risk_level_fallback(self):
        assert _validate_risk_level("critical") == "medium"

    def test_validate_confidence_clamps_high(self):
        assert _validate_confidence(1.5) == 1.0

    def test_validate_confidence_clamps_low(self):
        assert _validate_confidence(-0.5) == 0.0

    def test_validate_confidence_handles_invalid(self):
        assert _validate_confidence("not a number") == 0.5


# ── Fix Recommender Tests ────────────────────────────────────────────────────

class TestFixRecommender:
    """Tests for the fix recommendation node."""

    def test_recommend_fix_without_llm_fallback(self, sample_evidence, selector_failure_log):
        """Test that recommend_fix handles missing LLM gracefully."""
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "classification": {
                "failure_class": "selector_issue",
                "confidence": 0.92,
                "reasoning": "UI element locator failed",
                "evidence_snippet": "Unable to locate element",
            },
        }
        
        # Should raise RuntimeError if no API key
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            recommend_fix(state)

    @pytest.mark.skipif(
        not os.environ.get("OPENROUTER_API_KEY"),
        reason="OPENROUTER_API_KEY not set"
    )
    def test_recommend_fix_with_llm(self, sample_evidence, selector_failure_log):
        """Integration test with real LLM (only runs if API key is set)."""
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "classification": {
                "failure_class": "selector_issue",
                "confidence": 0.92,
                "reasoning": "UI element locator failed",
                "evidence_snippet": "Unable to locate element",
            },
        }
        
        result = recommend_fix(state)
        
        assert "fix" in result
        assert result["fix"]["fix_type"] in VALID_FIX_TYPES
        assert result["fix"]["description"]
        assert 0.0 <= result["fix"]["confidence"] <= 1.0

    def test_recommend_fix_with_mock_llm(self, sample_evidence, selector_failure_log):
        """Test recommend_fix with a mocked LLM response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"fix_type": "selector_replacement", "description": "Update the CSS selector", "proposed_patch": "- #login-btn\\n+ #login-button", "confidence": 0.85, "risk_level": "low"}'
        mock_llm.invoke.return_value = mock_response
        
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "classification": {
                "failure_class": "selector_issue",
                "confidence": 0.92,
                "reasoning": "UI element locator failed",
                "evidence_snippet": "Unable to locate element",
            },
        }
        
        result = recommend_fix(state, llm=mock_llm)
        
        assert result["fix"]["fix_type"] == "selector_replacement"
        assert result["fix"]["risk_level"] == "low"
        mock_llm.invoke.assert_called_once()

    def test_recommend_fix_handles_json_with_fences(self, sample_evidence, selector_failure_log):
        """Test that markdown fences are stripped from LLM response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '```json\n{"fix_type": "wait_strategy", "description": "Add explicit wait", "proposed_patch": null, "confidence": 0.7, "risk_level": "low"}\n```'
        mock_llm.invoke.return_value = mock_response
        
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "classification": {
                "failure_class": "flaky_timing",
                "confidence": 0.8,
                "reasoning": "Timing issue",
                "evidence_snippet": "timeout",
            },
        }
        
        result = recommend_fix(state, llm=mock_llm)
        assert result["fix"]["fix_type"] == "wait_strategy"


# ── Graph Node Tests ─────────────────────────────────────────────────────────

class TestGraphNodes:
    """Tests for individual graph nodes."""

    def test_load_evidence_sets_defaults(self, sample_evidence, selector_failure_log):
        state: TriageState = {"evidence": {**sample_evidence, "log_text": selector_failure_log}}
        result = load_evidence(state)
        
        assert "thread_id" in result
        assert result["status"] == "pending"
        assert result["retry_count"] == 0

    def test_load_evidence_preserves_thread_id(self, sample_evidence):
        state: TriageState = {
            "evidence": sample_evidence,
            "thread_id": "existing-id",
        }
        result = load_evidence(state)
        assert result["thread_id"] == "existing-id"

    def test_classify_node(self, sample_evidence, selector_failure_log):
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "thread_id": "test-123",
            "status": "pending",
        }
        result = classify(state)
        
        assert "classification" in result
        assert result["classification"]["failure_class"] == "selector_issue"
        assert result["status"] == "classified"

    def test_recommend_node_with_mock(self, sample_evidence, selector_failure_log):
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = '{"fix_type": "selector_replacement", "description": "Update selector", "proposed_patch": null, "confidence": 0.9, "risk_level": "low"}'
        mock_llm.invoke.return_value = mock_response
        
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
            "classification": {
                "failure_class": "selector_issue",
                "confidence": 0.92,
                "reasoning": "Locator broken",
                "evidence_snippet": "no such element",
            },
        }
        
        with patch("agent.fixes._get_llm", return_value=mock_llm):
            result = recommend(state)
        
        assert "fix" in result
        assert result["status"] == "fix_ready"

    def test_prepare_writeback_creates_payload(self, sample_evidence, selector_failure_log):
        state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log, "test_name": "test_login"},
            "classification": {
                "failure_class": "selector_issue",
                "confidence": 0.92,
                "reasoning": "Locator broken",
                "evidence_snippet": "no such element",
            },
            "fix": {
                "fix_type": "selector_replacement",
                "description": "Update the CSS selector",
                "proposed_patch": "- #login-btn\n+ #login-button",
                "confidence": 0.9,
                "risk_level": "low",
            },
        }
        result = prepare_writeback(state)
        
        assert "writeback_payload" in result
        assert result["writeback_payload"]["pr_comment_body"]
        assert result["writeback_payload"]["patch_content"]
        assert result["status"] == "awaiting_approval"

    def test_prepare_writeback_creates_issue_for_product_defect(self, sample_evidence):
        state: TriageState = {
            "evidence": {**sample_evidence, "test_name": "test_api_error"},
            "classification": {
                "failure_class": "product_defect",
                "confidence": 0.65,
                "reasoning": "Server error detected",
                "evidence_snippet": "500 Internal Server Error",
            },
            "fix": {
                "fix_type": "create_bug_report",
                "description": "This appears to be a real bug",
                "proposed_patch": None,
                "confidence": 0.6,
                "risk_level": "medium",
            },
        }
        result = prepare_writeback(state)
        
        assert result["writeback_payload"]["issue_title"] is not None
        assert "Product defect" in result["writeback_payload"]["issue_title"]

    def test_apply_decision_accept(self):
        state: TriageState = {
            "approval": {"decision": "accept", "reviewer": "alice", "notes": None, "edited_fix": None},
            "retry_count": 0,
        }
        result = apply_decision(state)
        assert result["status"] == "approved"

    def test_apply_decision_reject_first_time(self):
        state: TriageState = {
            "approval": {"decision": "reject", "reviewer": "alice", "notes": "Wrong approach", "edited_fix": None},
            "retry_count": 0,
        }
        result = apply_decision(state)
        assert result["status"] == "rejected"
        assert result["retry_count"] == 1

    def test_apply_decision_reject_second_time_escelates(self):
        state: TriageState = {
            "approval": {"decision": "reject", "reviewer": "alice", "notes": "Still wrong", "edited_fix": None},
            "retry_count": 1,
        }
        result = apply_decision(state)
        assert result["status"] == "escalated"

    def test_apply_decision_edit_updates_fix(self):
        state: TriageState = {
            "approval": {
                "decision": "edit",
                "reviewer": "alice",
                "notes": "Better approach",
                "edited_fix": "Use data-testid instead of CSS selector",
            },
            "fix": {
                "fix_type": "selector_replacement",
                "description": "Update CSS selector",
                "proposed_patch": None,
                "confidence": 0.8,
                "risk_level": "low",
            },
            "retry_count": 0,
        }
        result = apply_decision(state)
        assert result["status"] == "approved"
        assert "data-testid" in result["fix"]["description"]

    def test_finalize_completed(self):
        state: TriageState = {"status": "approved"}
        result = finalize(state)
        assert result["status"] == "completed"
        assert result["error"] is None

    def test_finalize_escalated(self):
        state: TriageState = {"status": "escalated"}
        result = finalize(state)
        assert result["status"] == "escalated"


# ── Helper Function Tests ────────────────────────────────────────────────────

class TestHelpers:
    """Tests for internal helper functions."""

    def test_extract_test_names_pytest(self):
        log = "FAILED tests/test_login.py::TestLogin::test_login_button_click\nPASSED tests/test_home.py"
        names = _extract_test_names(log)
        assert "tests/test_login.py::TestLogin::test_login_button_click" in names

    def test_extract_test_names_jest(self):
        log = '● Login Suite › should show error on invalid credentials'
        names = _extract_test_names(log)
        assert len(names) == 1
        assert "Login Suite" in names[0]

    def test_extract_test_names_generic(self):
        log = 'test "user login flow" failed unexpectedly'
        names = _extract_test_names(log)
        assert "user login flow" in names[0]

    def test_extract_test_names_deduplicates(self):
        log = "FAILED tests/test.py::test_a\nFAILED tests/test.py::test_a"
        names = _extract_test_names(log)
        assert len(names) == 1

    def test_build_pr_comment_contains_classification(self):
        classification: Classification = {
            "failure_class": "selector_issue",
            "confidence": 0.92,
            "reasoning": "Element not found",
            "evidence_snippet": "no such element",
        }
        fix: FixRecommendation = {
            "fix_type": "selector_replacement",
            "description": "Update selector",
            "proposed_patch": None,
            "confidence": 0.9,
            "risk_level": "low",
        }
        
        comment = _build_pr_comment(
            repo="acme/repo",
            pr_num=42,
            run_id="123",
            run_num="5",
            test_name="test_login",
            classification=classification,
            fix=fix,
        )
        
        assert "selector_issue" in comment
        assert "test_login" in comment
        assert "#42" in comment

    def test_build_pr_comment_includes_patch(self):
        fix: FixRecommendation = {
            "fix_type": "selector_replacement",
            "description": "Update selector",
            "proposed_patch": "- old\n+ new",
            "confidence": 0.9,
            "risk_level": "low",
        }
        classification: Classification = {
            "failure_class": "selector_issue",
            "confidence": 0.9,
            "reasoning": "test",
            "evidence_snippet": "test",
        }
        
        comment = _build_pr_comment("a/b", 1, "1", "1", "test", classification, fix)
        assert "```diff" in comment
        assert "- old" in comment
        assert "+ new" in comment


# ── Graph Integration Tests ──────────────────────────────────────────────────

class TestGraphIntegration:
    """Tests for the compiled graph."""

    def test_graph_builds_successfully(self):
        graph = build_graph()
        assert graph is not None

    def test_graph_runs_until_interrupt(self, sample_evidence, selector_failure_log):
        """Graph should pause at await_approval node."""
        graph = build_graph()
        
        initial_state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
        }
        
        # Run until interrupt
        result = graph.invoke(initial_state)
        
        # Should have classification and fix
        assert "classification" in result
        assert result["classification"]["failure_class"] == "selector_issue"
        
        # Should be waiting for approval
        assert result.get("status") == "awaiting_approval"

    def test_graph_resumes_after_approval(self, sample_evidence, selector_failure_log):
        """Graph should complete after resume with accept."""
        graph = build_graph()
        
        initial_state: TriageState = {
            "evidence": {**sample_evidence, "log_text": selector_failure_log},
        }
        
        # First invocation — pauses at await_approval
        result1 = graph.invoke(initial_state, config={"configurable": {"thread_id": "test-resume"}})
        thread_id = result1["thread_id"]
        
        # Resume with approval
        result2 = graph.invoke(
            None,  # No new state, just resuming
            config={
                "configurable": {"thread_id": thread_id},
            },
            # This would normally come from /resume endpoint
            # For testing, we need to update state manually
        )