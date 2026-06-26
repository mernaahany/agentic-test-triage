"""
Failure classification logic.

Uses rule-based heuristics for common, high-confidence patterns.
Can optionally fall back to LLM for ambiguous cases.

This keeps classification fast and deterministic for obvious cases,
reserving LLM calls for when they add value.
"""

import re
import os
import json
import logging
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from .state import Classification, FailureClass, VALID_FAILURE_CLASSES

log = logging.getLogger(__name__)


# ── Rule-based patterns ──────────────────────────────────────────────────────

# Each pattern: (compiled_regex, failure_class, base_confidence)
_RULES: list[tuple[re.Pattern, FailureClass, float]] = [
    # Selector issues
    (re.compile(r"element\s+(not\s+)?found|no\s+such\s+element|unable\s+to\s+locate", re.I), 
     "selector_issue", 0.92),
    (re.compile(r"selector\s+(not\s+)?found|invalid\s+selector|css\s+selector", re.I),
     "selector_issue", 0.90),
    (re.compile(r"xpath\s+(not\s+)?found|invalid\s+xpath", re.I),
     "selector_issue", 0.90),
    (re.compile(r"TimeoutWaitingForElement|ElementNotInteractable|StaleElementReference"),
     "selector_issue", 0.85),
    
    # Assertion mismatches
    (re.compile(r"assertion\s+(error|failed)|expected\s+.+\s+but\s+got|assert\s+\w+\s*==", re.I),
     "assertion_mismatch", 0.90),
    (re.compile(r"AssertionError|Expect\s+.+\s+to\s+", re.I),
     "assertion_mismatch", 0.88),
    (re.compile(r"expected:\s*\d+\s*actual:\s*\d+", re.I),
     "assertion_mismatch", 0.92),
    
    # Bad test data
    (re.compile(r"expired\s+(token|credential|session)|invalid\s+(api\s+)?key", re.I),
     "bad_test_data", 0.88),
    (re.compile(r"fixture\s+not\s+found|missing\s+(test\s+)?data|data\s+fixture", re.I),
     "bad_test_data", 0.85),
    (re.compile(r"401\s+unauthorized|403\s+forbidden", re.I),
     "bad_test_data", 0.75),
    
    # Environment issues
    (re.compile(r"ECONNREFUSED|ENOTFOUND|network\s+error|connection\s+(refused|timed?\s*out)", re.I),
     "environment_issue", 0.90),
    (re.compile(r"timeout\s+exceeded|server\s+not\s+responding|service\s+unavailable", re.I),
     "environment_issue", 0.85),
    (re.compile(r"config\s+(file\s+)?not\s+found|missing\s+env\s+variable|\.env", re.I),
     "environment_issue", 0.80),
    (re.compile(r"database\s+(connection\s+)?error|postgres|mysql|mongodb", re.I),
     "environment_issue", 0.78),
    
    # Flaky timing
    (re.compile(r"race\s+condition|timing\s+issue|flaky|intermittent", re.I),
     "flaky_timing", 0.80),
    (re.compile(r"wait\s+for\s+.*\s+timed?\s*out|explicit\s+wait", re.I),
     "flaky_timing", 0.82),
    (re.compile(r"sometimes\s+(fails|passes)|non-deterministic", re.I),
     "flaky_timing", 0.85),
    
    # Obsolete tests
    (re.compile(r"module\s+not\s+found|import\s+error|cannot\s+import", re.I),
     "obsolete_test", 0.75),
    (re.compile(r"deprecated|removed\s+in\s+version|no\s+longer\s+supported", re.I),
     "obsolete_test", 0.80),
    
    # Product defects (lower confidence — harder to distinguish)
    (re.compile(r"500\s+internal\s+server\s+error|unhandled\s+exception|NullReferenceException", re.I),
     "product_defect", 0.60),
    (re.compile(r"stack\s+overflow|out\s+of\s+memory|OOM", re.I),
     "product_defect", 0.65),
]


def _classify_by_rules(log_text: str) -> Optional[tuple[FailureClass, float, str]]:
    """
    Attempt classification using rule-based patterns.
    
    Returns:
        Tuple of (failure_class, confidence, matching_snippet) or None if no match.
    """
    for pattern, failure_class, confidence in _RULES:
        match = pattern.search(log_text)
        if match:
            # Get surrounding context as evidence snippet
            start = max(0, match.start() - 50)
            end = min(len(log_text), match.end() + 50)
            snippet = log_text[start:end].replace("\n", " ").strip()
            return (failure_class, confidence, snippet)
    
    return None


# ── LLM fallback ─────────────────────────────────────────────────────────────

def _get_llm() -> Optional[ChatOpenAI]:
    """Create LLM instance if configured, else return None."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return None
    
    model = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-3.5-sonnet")
    
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
        max_tokens=500,
    )


_LLM_SYSTEM_PROMPT = f"""Classify this test failure into exactly one category:
{chr(10).join(f"  - {c}" for c in VALID_FAILURE_CLASSES)}

Reply ONLY with JSON:
{{"failure_class": "<class>", "confidence": <0.0-1.0>, "reasoning": "<one sentence>"}}"""


def _classify_by_llm(log_text: str, test_name: Optional[str] = None) -> Classification:
    """Fall back to LLM classification for ambiguous cases."""
    llm = _get_llm()
    
    if llm is None:
        log.warning("No LLM configured, defaulting to 'unknown' classification")
        return {
            "failure_class": "unknown",
            "confidence": 0.3,
            "reasoning": "No matching rules and no LLM configured",
            "evidence_snippet": log_text[:200],
        }
    
    try:
        ctx = f"Test name: {test_name or 'unknown'}\n\nLogs:\n```\n{log_text[:3000]}\n```"
        resp = llm.invoke([
            SystemMessage(content=_LLM_SYSTEM_PROMPT),
            HumanMessage(content=ctx),
        ])
        
        content = resp.content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        
        data = json.loads(content)
        
        failure_class = data.get("failure_class", "unknown")
        if failure_class not in VALID_FAILURE_CLASSES:
            failure_class = "unknown"
        
        return {
            "failure_class": failure_class,  # type: ignore
            "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.5)))),
            "reasoning": data.get("reasoning", "LLM classification"),
            "evidence_snippet": log_text[:200],
        }
    except Exception as exc:
        log.error("LLM classification failed: %s", exc)
        return {
            "failure_class": "unknown",
            "confidence": 0.2,
            "reasoning": f"LLM classification failed: {exc}",
            "evidence_snippet": log_text[:200],
        }


# ── Main classification function ─────────────────────────────────────────────

def classify_failure(
    log_text: str,
    test_name: Optional[str] = None,
    repo: Optional[str] = None,
) -> Classification:
    """
    Classify a test failure using rules first, LLM as fallback.
    
    Args:
        log_text: Raw test output / stack traces
        test_name: Name of the failing test (if known)
        repo: Repository name for context
    
    Returns:
        Classification dict with failure_class, confidence, reasoning, evidence_snippet
    """
    # Try rule-based classification first (fast, deterministic)
    rule_result = _classify_by_rules(log_text)
    
    if rule_result:
        failure_class, confidence, snippet = rule_result
        
        # Generate human-readable reasoning
        reasoning = _generate_reasoning(failure_class, test_name)
        
        return {
            "failure_class": failure_class,
            "confidence": confidence,
            "reasoning": reasoning,
            "evidence_snippet": snippet,
        }
    
    # Fall back to LLM for ambiguous cases
    log.info("No rule match found, using LLM classification")
    return _classify_by_llm(log_text, test_name)


def _generate_reasoning(failure_class: FailureClass, test_name: Optional[str]) -> str:
    """Generate a human-readable reasoning string based on failure class."""
    test_ref = f" in `{test_name}`" if test_name else ""
    
    reasons = {
        "selector_issue": f"UI element locator failed{test_ref} — element may have moved or selector became stale",
        "assertion_mismatch": f"Expected value did not match actual{test_ref} — expected behavior may have changed",
        "bad_test_data": f"Test data is invalid or expired{test_ref} — credentials, fixtures, or mock data need refresh",
        "environment_issue": f"Infrastructure or configuration problem{test_ref} — not a code issue",
        "flaky_timing": f"Timing-dependent failure{test_ref} — race condition or insufficient wait",
        "obsolete_test": f"Test references removed functionality{test_ref} — test needs update or removal",
        "product_defect": f"Application error detected{test_ref} — this may be a genuine bug",
        "unknown": f"Could not determine root cause{test_ref} — manual investigation needed",
    }
    
    return reasons.get(failure_class, reasons["unknown"])