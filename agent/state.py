"""
Shared state schema for the test-failure triage graph.

This is the contract between GitHub Actions, UiPath, and LangGraph.
Nested TypedDicts keep the state organized and match the JSON structure
that UiPath's Data Manager will expose as workflow inputs.
"""

from typing import TypedDict, Optional, Literal, List


# ── Enums as Literal unions ──────────────────────────────────────────────────

FailureClass = Literal[
    "selector_issue",
    "assertion_mismatch",
    "bad_test_data",
    "environment_issue",
    "flaky_timing",
    "obsolete_test",
    "product_defect",
    "unknown",
]

ApprovalAction = Literal["accept", "reject", "edit"]

RiskLevel = Literal["low", "medium", "high"]

FixType = Literal[
    "selector_replacement",
    "wait_strategy",
    "assertion_update",
    "data_fix",
    "split_test",
    "quarantine_flaky",
    "mark_obsolete",
    "create_bug_report",
    "manual_investigation",
]


# ── Nested state objects ─────────────────────────────────────────────────────

class Evidence(TypedDict):
    """Raw inputs from GitHub Actions via UiPath."""
    repo: str                    # "owner/repo"
    run_id: str                  # GitHub Actions run ID
    run_number: str              # GitHub Actions run number
    sha: str                     # commit SHA
    actor: str                   # committer username
    pr_number: Optional[int]     # PR number if available
    pr_title: Optional[str]      # PR title
    pr_branch: Optional[str]     # head branch name
    artifact_name: Optional[str] # name of uploaded artifact
    log_text: str                # raw test output / stack traces
    test_name: Optional[str]     # primary failing test (if extracted)


class Classification(TypedDict):
    """Output of the classify node."""
    failure_class: FailureClass
    confidence: float            # 0.0–1.0
    reasoning: str               # one-sentence explanation
    evidence_snippet: str        # relevant log excerpt


class FixRecommendation(TypedDict):
    """Output of the recommend_fix node."""
    fix_type: FixType
    description: str             # human-readable explanation
    proposed_patch: Optional[str]  # unified diff or code snippet
    confidence: float            # 0.0–1.0
    risk_level: RiskLevel


class ApprovalDecision(TypedDict):
    """Human-in-the-loop decision, set by /resume endpoint."""
    decision: ApprovalAction
    reviewer: Optional[str]
    notes: Optional[str]
    edited_fix: Optional[str]    # if decision == "edit"


class CommitResult(TypedDict):
    """Output of GitHub write-back, set by UiPath or local github_applier."""
    commit_sha: Optional[str]
    commit_url: Optional[str]
    pr_comment_url: Optional[str]
    success: bool
    error: Optional[str]


class WritebackPayload(TypedDict):
    """Structured output for UiPath to consume."""
    pr_comment_body: str
    issue_title: Optional[str]
    issue_body: Optional[str]
    patch_content: Optional[str]
    patch_path: Optional[str]


# ── Main graph state ─────────────────────────────────────────────────────────

class TriageState(TypedDict, total=False):
    """
    Top-level state that flows through every LangGraph node.
    
    Using total=False so nodes can be added/skipped without requiring
    all fields to be present at initialization.
    """
    # ── Inputs ───────────────────────────────────────────────────────────
    evidence: Evidence
    thread_id: str               # unique ID for this triage run

    # ── Classification ───────────────────────────────────────────────────
    classification: Classification

    # ── Fix recommendation ───────────────────────────────────────────────
    fix: FixRecommendation

    # ── HITL ─────────────────────────────────────────────────────────────
    approval: ApprovalDecision

    # ── Write-back ───────────────────────────────────────────────────────
    writeback_payload: WritebackPayload
    commit_result: CommitResult

    # ── Status tracking ──────────────────────────────────────────────────
    status: str                  # "pending" | "classified" | "fix_ready" | "awaiting_approval" | "approved" | "rejected" | "completed" | "escalated"
    error: Optional[str]
    retry_count: int             # for escalation logic


# ── Convenience constants ────────────────────────────────────────────────────

VALID_FAILURE_CLASSES: List[str] = list(__import__("typing").get_args(FailureClass))
VALID_FIX_TYPES: List[str] = list(__import__("typing").get_args(FixType))
VALID_RISK_LEVELS: List[str] = list(__import__("typing").get_args(RiskLevel))