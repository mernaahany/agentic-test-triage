"""
Request/response contracts for the FastAPI service.

These models ARE the JSON schema UiPath should define as workflow
*inputs* in Studio Web's Data Manager. Generate the schema from a
sample payload there rather than typing it by hand.

All models use Pydantic v2 for validation and serialization.
"""

from typing import Optional, Literal, Any
from pydantic import BaseModel, Field


# ── /triage request ──────────────────────────────────────────────────────────

class TriageStartRequest(BaseModel):
    """Payload sent by UiPath when a test failure is detected."""
    
    repo: str = Field(
        ...,
        description="GitHub repository in owner/repo format",
        examples=["acme/webapp-tests"],
    )
    run_id: str = Field(
        ...,
        description="GitHub Actions run ID",
        examples=["1234567890"],
    )
    run_number: str = Field(
        ...,
        description="GitHub Actions run number",
        examples=["42"],
    )
    sha: str = Field(
        ...,
        description="Commit SHA that triggered the run",
        examples=["a1b2c3d4e5f6"],
    )
    actor: str = Field(
        ...,
        description="Username of the committer",
        examples=["octocat"],
    )
    artifact_name: str = Field(
        default="test-evidence",
        description="Name of the uploaded artifact in GitHub Actions",
    )
    log_text: str = Field(
        ...,
        min_length=1,
        description="Raw test output / stack traces",
    )
    test_name: Optional[str] = Field(
        default=None,
        description="Primary failing test name if already extracted",
    )
    pr_number: Optional[int] = Field(
        default=None,
        description="PR number if triggered by pull_request event",
    )
    pr_title: Optional[str] = Field(
        default=None,
        description="PR title if available",
    )
    pr_branch: Optional[str] = Field(
        default=None,
        description="Head branch name of the PR",
    )


# ── /triage response ─────────────────────────────────────────────────────────

class ClassificationResponse(BaseModel):
    """Classification result returned to UiPath."""
    failure_class: str
    confidence: float
    reasoning: str
    evidence_snippet: str


class FixResponse(BaseModel):
    """Fix recommendation returned to UiPath."""
    fix_type: str
    description: str
    proposed_patch: Optional[str] = None
    confidence: float
    risk_level: str


class TriageStartResponse(BaseModel):
    """Response from /triage endpoint after initial analysis."""
    
    thread_id: str = Field(
        ...,
        description="Unique ID for this triage run — use to resume later",
    )
    status: str = Field(
        ...,
        description="Current graph status",
        examples=["awaiting_approval"],
    )
    classification: ClassificationResponse
    fix: FixResponse
    awaiting_approval: bool = True
    slack_payload: Optional[dict] = Field(
        default=None,
        description="Pre-built Slack Block Kit payload for UiPath to send",
    )


# ── /resume request ──────────────────────────────────────────────────────────

class TriageResumeRequest(BaseModel):
    """Payload sent by UiPath (or Slack action) to resume after HITL."""
    
    thread_id: str = Field(
        ...,
        description="Thread ID from the original /triage response",
    )
    decision: Literal["accept", "reject", "edit"] = Field(
        ...,
        description="Human's decision on the proposed fix",
    )
    reviewer: Optional[str] = Field(
        default=None,
        description="Name/username of the reviewer",
    )
    notes: Optional[str] = Field(
        default=None,
        description="Optional notes from the reviewer",
    )
    edited_fix: Optional[str] = Field(
        default=None,
        description="Edited fix description if decision is 'edit'",
    )


# ── /resume response ─────────────────────────────────────────────────────────

class WritebackPayloadResponse(BaseModel):
    """Structured payload for UiPath to write back to GitHub."""
    pr_comment_body: str
    issue_title: Optional[str] = None
    issue_body: Optional[str] = None
    patch_content: Optional[str] = None
    patch_path: Optional[str] = None


class TriageResumeResponse(BaseModel):
    """Response from /resume endpoint after human decision."""
    
    thread_id: str
    status: str = Field(
        ...,
        description="Final status: completed, rejected, or escalated",
        examples=["completed", "rejected", "escalated"],
    )
    decision: str
    writeback_payload: Optional[WritebackPayloadResponse] = None
    slack_notification: Optional[dict] = Field(
        default=None,
        description="Pre-built Slack payload for UiPath to send (fix_applied or escalation)",
    )
    error: Optional[str] = None


# ── /health response ─────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    version: str = "0.1.0"
    llm_configured: bool = Field(
        ...,
        description="Whether OPENROUTER_API_KEY is set",
    )


# ── /status response ─────────────────────────────────────────────────────────

class TriageStatusResponse(BaseModel):
    """Response from /status/{thread_id} endpoint."""
    thread_id: str
    status: str
    classification: Optional[ClassificationResponse] = None
    fix: Optional[FixResponse] = None
    awaiting_approval: bool = False
    error: Optional[str] = None


# ── Error responses ──────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    thread_id: Optional[str] = None