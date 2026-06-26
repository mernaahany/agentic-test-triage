"""
FastAPI service exposing the LangGraph triage agent as HTTP endpoints.

Endpoints:
  GET  /health           — Health check
  POST /triage           — Start a new triage analysis (runs until HITL interrupt)
  POST /resume           — Resume a paused triage with human decision
  GET  /status/{id}      — Get current status of a triage run

UiPath calls /triage with failure evidence, receives classification + fix,
then calls /resume with the human's decision.
"""

import os
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    TriageStartRequest,
    TriageStartResponse,
    TriageResumeRequest,
    TriageResumeResponse,
    HealthResponse,
    TriageStatusResponse,
    ClassificationResponse,
    FixResponse,
    WritebackPayloadResponse,
    ErrorResponse,
)
from agent.state import TriageState, Evidence
from agent.graph import get_graph, reset_graph
from agent.slack_notifier import (
    triage_notification,
    fix_applied_message,
    escalation_message,
)

log = logging.getLogger(__name__)

# ── App initialization ───────────────────────────────────────────────────────

app = FastAPI(
    title="AI Test Triage Agent",
    description="LangGraph-powered test failure analysis with human-in-the-loop",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Optional API key auth ────────────────────────────────────────────────────

async def verify_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    """Verify API key if configured."""
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — also reports whether LLM is configured."""
    return HealthResponse(
        llm_configured=bool(os.environ.get("OPENROUTER_API_KEY")),
    )


@app.post("/triage", response_model=TriageStartResponse)
async def start_triage(
    request: TriageStartRequest,
    _=None,  # Would be verify_api_key dependency
):
    """
    Start a new triage analysis.
    
    Runs the graph through: load_evidence → classify → recommend → prepare_writeback
    Then pauses at await_approval for human review.
    
    Returns the classification, fix recommendation, and thread_id for resuming.
    """
    try:
        graph = get_graph()
        
        # Build initial state from request
        evidence: Evidence = {
            "repo": request.repo,
            "run_id": request.run_id,
            "run_number": request.run_number,
            "sha": request.sha,
            "actor": request.actor,
            "artifact_name": request.artifact_name,
            "log_text": request.log_text,
            "test_name": request.test_name,
            "pr_number": request.pr_number,
            "pr_title": request.pr_title,
            "pr_branch": request.pr_branch,
        }
        
        initial_state: TriageState = {"evidence": evidence}
        
        # Run graph until interrupt
        config = {"configurable": {"thread_id": ""}}  # Will be auto-generated
        result = graph.invoke(initial_state, config=config)
        
        thread_id = result.get("thread_id", "")
        classification = result.get("classification", {})
        fix = result.get("fix", {})
        
        # Build response
        response = TriageStartResponse(
            thread_id=thread_id,
            status=result.get("status", "unknown"),
            classification=ClassificationResponse(**classification),
            fix=FixResponse(**fix),
            awaiting_approval=True,
        )
        
        log.info(
            "Triage started: thread=%s, class=%s, fix=%s",
            thread_id,
            classification.get("failure_class"),
            fix.get("fix_type"),
        )
        
        return response
        
    except Exception as exc:
        log.error("Triage failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/resume", response_model=TriageResumeResponse)
async def resume_triage(
    request: TriageResumeRequest,
    _=None,
):
    """
    Resume a paused triage with human decision.
    
    Updates the graph state with the approval decision and runs
    apply_decision → finalize.
    
    Returns the final status and writeback payload for UiPath to execute.
    """
    try:
        graph = get_graph()
        
        # Update state with approval decision
        update = {
            "approval": {
                "decision": request.decision,
                "reviewer": request.reviewer,
                "notes": request.notes,
                "edited_fix": request.edited_fix,
            },
        }
        
        config = {"configurable": {"thread_id": request.thread_id}}
        
        # Resume the graph — it will continue from await_approval
        result = graph.invoke(None, config=config, update=update)
        
        status = result.get("status", "unknown")
        writeback = result.get("writeback_payload")
        
        # Build Slack notification payload based on outcome
        slack_notification = None
        evidence = result.get("evidence", {})
        
        if status == "completed":
            # Build fix_applied slack payload
            commit_result = result.get("commit_result", {
                "commit_sha": None,
                "commit_url": None,
                "pr_comment_url": None,
                "success": False,
                "error": "Commit not yet applied",
            })
            # Return payload for UiPath to send
            slack_notification = {
                "type": "fix_applied",
                "evidence": evidence,
                "commit_result": commit_result,
            }
            
        elif status in ("escalated", "rejected"):
            reason = "Fix rejected after multiple attempts" if status == "escalated" else "Fix rejected by reviewer"
            slack_notification = {
                "type": "escalation",
                "evidence": evidence,
                "reason": reason,
            }
        
        # Build writeback response
        writeback_response = None
        if writeback and status == "completed":
            writeback_response = WritebackPayloadResponse(**writeback)
        
        response = TriageResumeResponse(
            thread_id=request.thread_id,
            status=status,
            decision=request.decision,
            writeback_payload=writeback_response,
            slack_notification=slack_notification,
            error=result.get("error"),
        )
        
        log.info(
            "Triage resumed: thread=%s, decision=%s, status=%s",
            request.thread_id,
            request.decision,
            status,
        )
        
        return response
        
    except Exception as exc:
        log.error("Resume failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/status/{thread_id}", response_model=TriageStatusResponse)
async def get_status(thread_id: str):
    """Get the current status of a triage run."""
    try:
        graph = get_graph()
        
        # Get current state from checkpoint
        config = {"configurable": {"thread_id": thread_id}}
        state = graph.get_state(config)
        
        if not state or not state.values:
            raise HTTPException(status_code=404, detail="Thread not found")
        
        values = state.values
        classification = values.get("classification")
        fix = values.get("fix")
        
        return TriageStatusResponse(
            thread_id=thread_id,
            status=values.get("status", "unknown"),
            classification=ClassificationResponse(**classification) if classification else None,
            fix=FixResponse(**fix) if fix else None,
            awaiting_approval=values.get("status") == "awaiting_approval",
            error=values.get("error"),
        )
        
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Status check failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Error handlers ───────────────────────────────────────────────────────────

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return ErrorResponse(
        error=exc.detail,
        detail=f"HTTP {exc.status_code}",
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    log.error("Unhandled exception: %s", exc, exc_info=True)
    return ErrorResponse(
        error="Internal server error",
        detail=str(exc),
    )