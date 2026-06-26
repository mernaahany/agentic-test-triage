"""
LangGraph state graph for test failure triage.

Workflow:
  1. load_evidence    — Parse and normalize incoming evidence
  2. classify         — Determine failure type using rules + optional LLM
  3. recommend_fix    — Generate fix strategy via LLM
  4. prepare_writeback — Build payloads for GitHub/Slack
  5. await_approval   — INTERRUPT: wait for human decision
  6. apply_decision   — Process approval/rejection
  7. finalize         — Set final status and outputs

The graph uses interrupt_before on await_approval to implement HITL.
Resume via /resume endpoint with the approval decision.
"""

import logging
import re
import uuid
from typing import Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from .state import (
    TriageState,
    Evidence,
    Classification,
    FixRecommendation,
    WritebackPayload,
)
from .classifiers import classify_failure
from .fixes import recommend_fix

log = logging.getLogger(__name__)


# ── Node functions ───────────────────────────────────────────────────────────


def load_evidence(state: TriageState) -> dict:
    """
    Node 1: Parse and normalize the incoming evidence.

    Extracts test names from logs, generates thread_id if missing,
    and sets initial status.
    """
    evidence = state.get("evidence", {})
    log_text = evidence.get("log_text", "")

    # Extract test names from common test frameworks
    test_names = _extract_test_names(log_text)

    # Update evidence with extracted info
    updated_evidence: Evidence = {
        **evidence,  # type: ignore
        "test_name": evidence.get("test_name")
        or (test_names[0] if test_names else None),
    }

    # Generate thread_id if not provided
    thread_id = state.get("thread_id") or str(uuid.uuid4())

    return {
        "evidence": updated_evidence,
        "thread_id": thread_id,
        "status": "pending",
        "retry_count": state.get("retry_count", 0),
    }


def classify(state: TriageState) -> dict:
    """
    Node 2: Classify the failure type.

    Delegates to classifiers.py which uses rule-based heuristics
    with optional LLM fallback.
    """
    evidence = state.get("evidence", {})

    classification: Classification = classify_failure(
        log_text=evidence.get("log_text", ""),
        test_name=evidence.get("test_name"),
        repo=evidence.get("repo"),
    )

    log.info(
        "Classification: %s (%.0f%% confidence)",
        classification["failure_class"],
        classification["confidence"] * 100,
    )

    return {
        "classification": classification,
        "status": "classified",
    }


def recommend(state: TriageState) -> dict:
    """
    Node 3: Recommend a fix based on classification.

    Delegates to fixes.py which calls the LLM.
    """
    fix_result = recommend_fix(state)

    # Extract fix from result if nested
    if "fix" in fix_result:
        return fix_result

    # Handle case where recommend_fix returns flat dict
    fix: FixRecommendation = {
        "fix_type": fix_result.get("fix_type", "manual_investigation"),
        "description": fix_result.get(
            "fix_description",
            fix_result.get("description", "Manual investigation required."),
        ),
        "proposed_patch": fix_result.get("fix_diff")
        or fix_result.get("proposed_patch"),
        "confidence": fix_result.get("confidence", 0.5),
        "risk_level": fix_result.get("risk_level", "medium"),
    }

    return {
        "fix": fix,
        "status": "fix_ready",
        "error": fix_result.get("error"),
    }


def prepare_writeback(state: TriageState) -> dict:
    """
    Node 4: Prepare payloads for GitHub comment, issue, and Slack.

    This does NOT send anything — just builds the payloads for UiPath
    (or local github_applier/slack_notifier) to consume.
    """
    evidence = state.get("evidence", {})
    classification = state.get("classification", {})
    fix = state.get("fix", {})

    repo = evidence.get("repo", "unknown/unknown")
    pr_num = evidence.get("pr_number")
    run_id = evidence.get("run_id", "")
    run_num = evidence.get("run_number", "")
    test_name = evidence.get("test_name") or "unknown"

    # Build PR comment body
    pr_comment = _build_pr_comment(
        repo=repo,
        pr_num=pr_num,
        run_id=run_id,
        run_num=run_num,
        test_name=test_name,
        classification=classification,
        fix=fix,
    )

    # Build issue title/body for product defects
    issue_title = None
    issue_body = None
    if classification.get("failure_class") == "product_defect":
        issue_title = f"[AI Detected] Product defect in {test_name}"
        issue_body = _build_issue_body(
            repo=repo,
            test_name=test_name,
            classification=classification,
            fix=fix,
        )

    # Extract patch info
    patch_content = fix.get("proposed_patch")
    patch_path = _guess_patch_path(test_name) if patch_content else None

    writeback: WritebackPayload = {
        "pr_comment_body": pr_comment,
        "issue_title": issue_title,
        "issue_body": issue_body,
        "patch_content": patch_content,
        "patch_path": patch_path,
    }

    return {
        "writeback_payload": writeback,
        "status": "awaiting_approval",
    }


def await_approval(state: TriageState) -> dict:
    """
    Node 5: Interrupt point for human approval.

    This node doesn't do anything — the interrupt_before on this node
    causes the graph to pause and return control to the caller.
    Resume with /resume endpoint providing the approval decision.
    """
    return {}


def apply_decision(state: TriageState) -> dict:
    """
    Node 6: Process the human's approval decision.

    Sets status based on decision and prepares for finalization.
    """
    approval = state.get("approval", {})
    decision = approval.get("decision", "reject")
    retry_count = state.get("retry_count", 0)

    if decision == "accept":
        return {"status": "approved"}
    elif decision == "edit":
        # Use the edited fix if provided
        edited = approval.get("edited_fix")
        if edited and state.get("fix"):
            updated_fix: FixRecommendation = {
                **state["fix"],
                "description": edited,
            }
            return {"fix": updated_fix, "status": "approved"}
        return {"status": "approved"}
    else:  # reject
        if retry_count >= 1:
            return {"status": "escalated"}
        return {"status": "rejected", "retry_count": retry_count + 1}


def finalize(state: TriageState) -> dict:
    """
    Node 7: Set final status and clear any errors on success.
    """
    status = state.get("status", "completed")

    if status in ("approved", "completed"):
        return {"status": "completed", "error": None}
    elif status == "escalated":
        return {"status": "escalated"}
    else:
        return {"status": status}


# ── Routing functions ────────────────────────────────────────────────────────


def should_escalate(state: TriageState) -> str:
    """Route to escalation path if status is escalated."""
    if state.get("status") == "escalated":
        return "escalated"
    return "continue"


# ── Helper functions ─────────────────────────────────────────────────────────


def _extract_test_names(log_text: str) -> list[str]:
    """Extract test names from common test framework outputs."""
    names = []

    # Pytest pattern: FAILED test_module.py::TestClass::test_name
    pytest_pattern = r"FAILED\s+([\w./]+::[\w.]+)"
    names.extend(re.findall(pytest_pattern, log_text))

    # Jest pattern: ● Test Suite Name › Test Name
    jest_pattern = r"●\s+(.+?)\s+›\s+(.+)"
    jest_matches = re.findall(jest_pattern, log_text)
    names.extend(f"{suite} > {test}" for suite, test in jest_matches)

    # Generic pattern: test "test name" failed
    generic_pattern = r'test\s+["\'](.+?)["\']\s+failed'
    names.extend(re.findall(generic_pattern, log_text, re.IGNORECASE))

    return list(set(names))  # deduplicate


def _build_pr_comment(
    repo: str,
    pr_num: Optional[int],
    run_id: str,
    run_num: str,
    test_name: str,
    classification: Classification,
    fix: FixRecommendation,
) -> str:
    """Build a markdown PR comment with triage results."""
    pr_ref = f"#{pr_num}" if pr_num else "this PR"
    run_link = f"https://github.com/{repo}/actions/runs/{run_id}" if run_id else ""

    lines = [
        "## 🤖 AI Triage Report",
        "",
        f"**Test:** `{test_name}`  ",
        f"**Run:** {_build_link(run_link, f'#{run_num}') if run_link else f'#{run_num}'}  ",
        "",
        "### Root Cause",
        f"- **Type:** `{classification.get('failure_class', 'unknown')}`  ",
        f"- **Confidence:** {int(classification.get('confidence', 0) * 100)}%  ",
        f"- **Explanation:** {classification.get('reasoning', 'N/A')}  ",
        "",
        "### Recommended Fix",
        f"- **Strategy:** `{fix.get('fix_type', 'manual_investigation')}`  ",
        f"- **Risk Level:** {fix.get('risk_level', 'medium')}  ",
        f"- **Confidence:** {int(fix.get('confidence', 0) * 100)}%  ",
        "",
        fix.get("description", ""),
        "",
    ]

    if fix.get("proposed_patch"):
        lines.extend(
            [
                "### Proposed Patch",
                "```diff",
                fix["proposed_patch"][:1500],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "_This comment was generated by the AI Triage Agent. A human has reviewed and approved this recommendation._",
        ]
    )

    return "\n".join(lines)


def _build_issue_body(
    repo: str,
    test_name: str,
    classification: Classification,
    fix: FixRecommendation,
) -> str:
    """Build a GitHub issue body for product defects."""
    return "\n".join(
        [
            "## AI-Detected Product Defect",
            "",
            f"**Failing Test:** `{test_name}`  ",
            f"**Repository:** `{repo}`  ",
            "",
            "### Evidence",
            f"```",
            classification.get("evidence_snippet", "See CI logs")[:1000],
            "```",
            "",
            "### AI Analysis",
            f"- **Root Cause:** {classification.get('reasoning', 'N/A')}  ",
            f"- **Confidence:** {int(classification.get('confidence', 0) * 100)}%  ",
            "",
            "### Suggested Developer Action",
            fix.get(
                "description",
                "Investigate the test failure and determine if this is a genuine product bug.",
            ),
            "",
            "---",
            "_This issue was automatically created by the AI Triage Agent after human review._",
        ]
    )


def _guess_patch_path(test_name: str) -> Optional[str]:
    """Guess the file path for a patch based on test name."""
    if "::" in test_name:
        # pytest format: module.py::TestClass::test_name
        module = test_name.split("::")[0]
        if not module.endswith(".py"):
            module = f"{module}.py"
        return f"tests/{module}"
    elif ">" in test_name:
        # Jest format: suite > test
        parts = test_name.split(">")
        return f"tests/{parts[0].strip().lower().replace(' ', '_')}.test.js"
    return None


def _build_link(url: str, text: str) -> str:
    if url:
        return f"[{text}]({url})"
    return text


# ── Graph construction ───────────────────────────────────────────────────────


def build_graph(
    checkpointer=None,
    store=None,
) -> StateGraph:
    """
    Build and compile the triage state graph.

    Args:
        checkpointer: Optional checkpointer for state persistence.
                     Defaults to MemorySaver for development.
        store: Optional store for cross-thread data (e.g., previous failures).
               Defaults to InMemoryStore.

    Returns:
        Compiled LangGraph runnable.
    """
    checkpointer = checkpointer or MemorySaver()
    store = store or InMemoryStore()

    # Build the graph
    graph = StateGraph(TriageState)

    # Add nodes
    graph.add_node("load_evidence", load_evidence)
    graph.add_node("classify", classify)
    graph.add_node("recommend", recommend)
    graph.add_node("prepare_writeback", prepare_writeback)
    graph.add_node("await_approval", await_approval)
    graph.add_node("apply_decision", apply_decision)
    graph.add_node("finalize", finalize)

    # Set entry point
    graph.set_entry_point("load_evidence")

    # Define edges
    graph.add_edge("load_evidence", "classify")
    graph.add_edge("classify", "recommend")
    graph.add_edge("recommend", "prepare_writeback")
    graph.add_edge("prepare_writeback", "await_approval")

    # After approval, route based on escalation
    graph.add_conditional_edges(
        "apply_decision",
        should_escalate,
        {
            "escalated": "finalize",
            "continue": "finalize",
        },
    )

    graph.add_edge("finalize", END)

    # Compile with interrupt before approval
    return graph.compile(
        checkpointer=checkpointer,
        store=store,
        interrupt_before=["await_approval"],
    )


# ── Singleton for simple usage ───────────────────────────────────────────────

_graph = None


def get_graph() -> StateGraph:
    """Get or create the compiled graph singleton."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def reset_graph():
    """Reset the graph singleton (useful for testing)."""
    global _graph
    _graph = None
