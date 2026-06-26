import json
import os
import logging
from typing import Optional


from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .state import (
    TriageState,
    FixRecommendation,
    FixType,
    RiskLevel,
    VALID_FIX_TYPES,
    VALID_RISK_LEVELS,
)

"""
Fix recommender node.
Given the classified failure, asks the LLM for the best concrete fix strategy
and an optional diff/code snippet.
"""
"""
Fix recommender node.

Given the classified failure, asks the LLM for the best concrete fix strategy
and an optional diff/code snippet.

Uses OpenRouter for LLM access — configure via environment variables:
  OPENROUTER_API_KEY
  OPENROUTER_MODEL (default: "anthropic/claude-3.5-sonnet")
"""


log = logging.getLogger(__name__)

# ── LLM Configuration ────────────────────────────────────────────────────────


def _get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """Create a ChatOpenAI instance configured for OpenRouter."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set")

    model = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=2000,
        default_headers={
            "HTTP-Referer": os.environ.get("APP_URL", "http://localhost:8000"),
            "X-Title": os.environ.get("APP_NAME", "agentic-test-triage"),
        },
    )


# ── Prompt ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = f"""You are a senior test-automation engineer specializing in UI/E2E test maintenance.

Given a classified test failure and its logs, recommend the best fix strategy.

Available fix types (choose exactly one):
{chr(10).join(f"  - {f}" for f in VALID_FIX_TYPES)}

Risk levels:
  - low: safe, minimal side effects (e.g., update a single selector)
  - medium: moderate change, may affect related tests (e.g., update shared fixture)
  - high: significant change, could break things (e.g., refactor test structure)

Reply ONLY with valid JSON — no markdown fences, no preamble:
{{
  "fix_type": "<one of the fix types above>",
  "description": "<clear, actionable explanation for the developer, 2-3 sentences>",
  "proposed_patch": "<unified diff or code snippet — null if not applicable>",
  "confidence": <0.0-1.0>,
  "risk_level": "<low|medium|high>"
}}"""


# ── Validation helpers ───────────────────────────────────────────────────────


def _validate_fix_type(fix_type: str) -> FixType:
    """Normalize and validate fix type, fallback to safe default."""
    if fix_type in VALID_FIX_TYPES:
        return fix_type  # type: ignore
    log.warning("Unknown fix_type '%s', defaulting to manual_investigation", fix_type)
    return "manual_investigation"


def _validate_risk_level(risk: str) -> RiskLevel:
    """Normalize and validate risk level, fallback to medium."""
    if risk in VALID_RISK_LEVELS:
        return risk  # type: ignore
    log.warning("Unknown risk_level '%s', defaulting to medium", risk)
    return "medium"


def _validate_confidence(confidence) -> float:
    """Clamp confidence to 0.0-1.0 range."""
    try:
        val = float(confidence)
        return max(0.0, min(1.0, val))
    except (TypeError, ValueError):
        return 0.5


# ── Node function ────────────────────────────────────────────────────────────


def recommend_fix(
    state: TriageState,
    llm: Optional[ChatOpenAI] = None,
) -> dict:
    """
    LangGraph node: recommend the best fix for the classified failure.

    Args:
        state: Current graph state, must contain 'evidence' and 'classification'
        llm: Optional pre-configured LLM (useful for testing)

    Returns:
        Dict with 'fix' key containing FixRecommendation
    """
    if llm is None:
        llm = _get_llm()

    evidence = state.get("evidence", {})
    classification = state.get("classification", {})

    # Build context for LLM
    ctx = (
        f"## Failure Classification\n"
        f"- **Type**: {classification.get('failure_class', 'unknown')}\n"
        f"- **Confidence**: {classification.get('confidence', 0):.0%}\n"
        f"- **Reasoning**: {classification.get('reasoning', 'N/A')}\n"
        f"- **Evidence**: {classification.get('evidence_snippet', 'N/A')[:500]}\n\n"
        f"## Context\n"
        f"- **Repository**: {evidence.get('repo', 'unknown')}\n"
        f"- **Test**: {evidence.get('test_name') or 'see logs'}\n"
        f"- **Branch**: {evidence.get('pr_branch', 'unknown')}\n\n"
        f"## Test Logs (truncated to 4000 chars)\n"
        f"```\n{evidence.get('log_text', '')[:4000]}\n```"
    )

    try:
        resp = llm.invoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=ctx),
            ]
        )

        # Parse response, handling potential markdown fences
        content = resp.content.strip()
        if content.startswith("```"):
            # Strip markdown code fences
            lines = content.split("\n")
            content = "\n".join(
                lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            )

        data = json.loads(content)

        fix: FixRecommendation = {
            "fix_type": _validate_fix_type(
                data.get("fix_type", "manual_investigation")
            ),
            "description": data.get("description", "Manual investigation required."),
            "proposed_patch": data.get("proposed_patch"),
            "confidence": _validate_confidence(data.get("confidence", 0.5)),
            "risk_level": _validate_risk_level(data.get("risk_level", "medium")),
        }

        log.info(
            "Fix recommended: type=%s, confidence=%.0f%%, risk=%s",
            fix["fix_type"],
            fix["confidence"] * 100,
            fix["risk_level"],
        )

        return {"fix": fix, "status": "fix_ready"}

    except json.JSONDecodeError as exc:
        log.error("LLM returned invalid JSON: %s\nContent: %s", exc, resp.content[:500])
        return {
            "fix": {
                "fix_type": "manual_investigation",
                "description": f"Fix recommendation failed — LLM returned invalid JSON. Manual review required.",
                "proposed_patch": None,
                "confidence": 0.0,
                "risk_level": "medium",
            },
            "status": "fix_ready",
            "error": f"JSON parse error: {exc}",
        }
    except Exception as exc:
        log.error("recommend_fix error: %s", exc, exc_info=True)
        return {
            "fix": {
                "fix_type": "manual_investigation",
                "description": f"Fix recommendation failed — manual review required: {exc}",
                "proposed_patch": None,
                "confidence": 0.0,
                "risk_level": "medium",
            },
            "status": "fix_ready",
            "error": str(exc),
        }
