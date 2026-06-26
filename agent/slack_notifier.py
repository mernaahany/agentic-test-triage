"""
Slack notification module.

Sends rich Block Kit messages to a Slack channel at two points:
  1. triage_notification()  — when classification + fix are ready
                               includes Approve / Reject / Edit buttons
  2. fix_applied_message()  — after the fix commit is pushed
  3. escalation_message()   — when a fix fails twice or is rejected

Button values embed the thread_id so that /slack/actions can resume
the correct LangGraph instance without any server-side lookup table.

Configuration (environment variables):
  SLACK_WEBHOOK_URL   — Incoming Webhook URL from your Slack app
  AGENT_BASE_URL      — Public URL of this FastAPI service
                        (needed so Slack can POST action responses back)
"""

import os
import httpx

from .state import Evidence, Classification, FixRecommendation, CommitResult


def _webhook_url() -> str:
    url = os.environ.get("SLACK_WEBHOOK_URL", "")
    if not url:
        raise RuntimeError("SLACK_WEBHOOK_URL environment variable is not set")
    return url


def _risk_emoji(risk_level: str) -> str:
    return {"low": "🟢", "medium": "🟡", "high": "🔴"}.get(risk_level, "⚪")


def _class_emoji(failure_class: str) -> str:
    return {
        "selector_issue":     "🎯",
        "assertion_mismatch": "⚖️",
        "bad_test_data":      "🗂️",
        "environment_issue":  "🌐",
        "flaky_timing":       "⏱️",
        "obsolete_test":      "🪦",
        "product_defect":     "🐛",
        "unknown":            "❓",
    }.get(failure_class, "❓")


def _post(blocks: list, text: str = "") -> str | None:
    """POST to Slack webhook. Returns message timestamp if available."""
    resp = httpx.post(
        _webhook_url(),
        json={"text": text, "blocks": blocks},
        timeout=10,
    )
    resp.raise_for_status()
    return None   # incoming webhooks don't return ts; use chat.postMessage for ts


def triage_notification(
    thread_id: str,
    evidence: Evidence,
    classification: Classification,
    fix: FixRecommendation,
) -> None:
    """Main triage alert with approve/reject action buttons."""

    confidence_pct = int(classification["confidence"] * 100)
    risk_emoji     = _risk_emoji(fix["risk_level"])
    class_emoji    = _class_emoji(classification["failure_class"])
    repo_link      = f"https://github.com/{evidence['repo']}"
    pr_link        = f"{repo_link}/pull/{evidence.get('pr_number','')}"
    run_link       = f"{repo_link}/actions/runs/{evidence['run_id']}"
    sha_short      = evidence["sha"][:7]

    blocks = [
        {
            "type": "header",
            "text": {"type": "plain_text", "text": "🔴  Test Failure — AI Triage Report"},
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Repository*\n<{repo_link}|{evidence['repo']}>"},
                {"type": "mrkdwn", "text": f"*PR*\n<{pr_link}|#{evidence.get('pr_number','')}> {evidence.get('pr_title','')[:50]}"},
                {"type": "mrkdwn", "text": f"*Failed Test*\n`{evidence.get('test_name') or 'see log'}`"},
                {"type": "mrkdwn", "text": f"*Commit*\n<{repo_link}/commit/{evidence['sha']}|{sha_short}> by {evidence['actor']}"},
                {"type": "mrkdwn", "text": f"*CI Run*\n<{run_link}|#{evidence['run_number']}>"},
                {"type": "mrkdwn", "text": f"*Branch*\n`{evidence.get('pr_branch','')}`"},
            ],
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*{class_emoji}  Root Cause — `{classification['failure_class']}`*  "
                    f"({confidence_pct}% confidence)\n\n"
                    f"{classification['reasoning']}\n\n"
                    f"_Evidence:_ `{classification['evidence_snippet'][:200]}`"
                ),
            },
        },
        {"type": "divider"},
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"*💡  Proposed Fix*  {risk_emoji} _{fix['risk_level']} risk_\n\n"
                    f"*Type:* `{fix['fix_type']}`\n"
                    f"{fix['description']}"
                ),
            },
        },
    ]

    if fix.get("proposed_patch"):
        patch_preview = fix["proposed_patch"][:800]
        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Patch preview:*\n```{patch_preview}```",
            },
        })

    blocks.append({"type": "divider"})
    blocks.append({
        "type": "section",
        "text": {
            "type": "mrkdwn",
            "text": (
                "*What would you like to do?*\n"
                "_Approving will commit the fix to the PR branch and re-trigger CI._"
            ),
        },
    })
    blocks.append({
        "type": "actions",
        "elements": [
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "✅  Approve & Apply Fix"},
                "style": "primary",
                "action_id": "approve_fix",
                "value": thread_id,
                "confirm": {
                    "title":   {"type": "plain_text", "text": "Apply this fix?"},
                    "text":    {"type": "mrkdwn",     "text": "This will commit the patch to the PR branch and re-trigger CI."},
                    "confirm": {"type": "plain_text", "text": "Yes, apply"},
                    "deny":    {"type": "plain_text", "text": "Cancel"},
                },
            },
            {
                "type": "button",
                "text": {"type": "plain_text", "text": "❌  Reject"},
                "style": "danger",
                "action_id": "reject_fix",
                "value": thread_id,
            },
        ],
    })
    blocks.append({
        "type": "context",
        "elements": [
            {"type": "mrkdwn", "text": f"Thread ID: `{thread_id}`  |  Triage agent v0.1"},
        ],
    })

    _post(blocks, text=f"🔴 Test failure in {evidence['repo']} — AI triage ready for review")


def fix_applied_message(
    evidence: Evidence,
    commit_result: CommitResult,
) -> None:
    """Sent after a fix commit is pushed successfully."""
    repo_link   = f"https://github.com/{evidence['repo']}"
    commit_link = commit_result.get("commit_url") or repo_link

    blocks = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"✅  *Fix committed to `{evidence.get('pr_branch','')}`*\n"
                    f"Commit: <{commit_link}|{(commit_result.get('commit_sha') or '')[:7]}>\n"
                    f"CI will re-run automatically. Watch the <{repo_link}/pull/{evidence.get('pr_number','')}|PR> for results."
                ),
            },
        }
    ]
    _post(blocks, text="✅ Fix applied — CI re-running")


def escalation_message(
    evidence: Evidence,
    reason: str,
) -> None:
    """Sent when fix is rejected or re-run still fails."""
    repo_link = f"https://github.com/{evidence['repo']}"
    pr_link   = f"{repo_link}/pull/{evidence.get('pr_number','')}"

    blocks = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"🚨  *Escalation required — <{pr_link}|PR #{evidence.get('pr_number','')}> in `{evidence['repo']}`*\n\n"
                    f"Reason: {reason}\n\n"
                    f"The automated fix could not be applied or did not resolve the failure. "
                    f"Manual intervention is needed."
                ),
            },
        }
    ]
    _post(blocks, text=f"🚨 Escalation needed — {evidence['repo']}")