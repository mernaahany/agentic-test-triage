"""
GitHub write-back utilities.

Prepares payloads for GitHub API operations:
  - Create/update PR comment
  - Create issue (for product defects)
  - Create commit with patch (via GitHub API or git)

NOTE: Per the architecture, GitHub write-back is ideally handled by UiPath
using its native GitHub connector. This module exists for:
  - Local development/testing without UiPath
  - Standalone deployments
  - Generating the exact payloads UiPath should send

Configuration (environment variables):
  GITHUB_TOKEN       — Personal access token or GITHUB_TOKEN from Actions
  GITHUB_API_URL     — GitHub API base URL (default: https://api.github.com)
"""

import os
import base64
import logging
from typing import Optional
from datetime import datetime, timezone

import httpx

from .state import Evidence, WritebackPayload, CommitResult

log = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────

def _get_token() -> str:
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        log.warning("GITHUB_TOKEN not set — GitHub API calls will fail")
    return token


def _get_api_url() -> str:
    return os.environ.get("GITHUB_API_URL", "https://api.github.com")


def _get_headers() -> dict:
    return {
        "Authorization": f"Bearer {_get_token()}",
        "Accept": "application/vnd.github.v3+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


# ── API helpers ──────────────────────────────────────────────────────────────

def _api_request(
    method: str,
    path: str,
    body: Optional[dict] = None,
) -> dict:
    """Make a GitHub API request and return the JSON response."""
    url = f"{_get_api_url()}{path}"
    
    resp = httpx.request(
        method,
        url,
        headers=_get_headers(),
        json=body,
        timeout=30,
    )
    
    if resp.status_code >= 400:
        error_body = resp.text[:500]
        raise RuntimeError(f"GitHub API {resp.status_code}: {error_body}")
    
    return resp.json()


# ── PR Comment ───────────────────────────────────────────────────────────────

def create_pr_comment(
    evidence: Evidence,
    comment_body: str,
) -> dict:
    """
    Create a comment on a pull request.
    
    Args:
        evidence: Evidence dict containing repo and pr_number
        comment_body: Markdown content for the comment
    
    Returns:
        GitHub API response dict with comment URL
    """
    repo = evidence["repo"]
    pr_number = evidence.get("pr_number")
    
    if not pr_number:
        raise ValueError("Cannot create PR comment without pr_number")
    
    log.info("Creating PR comment on %s#%d", repo, pr_number)
    
    return _api_request(
        "POST",
        f"/repos/{repo}/issues/{pr_number}/comments",
        body={"body": comment_body},
    )


def update_pr_comment(
    repo: str,
    comment_id: int,
    comment_body: str,
) -> dict:
    """Update an existing PR comment."""
    return _api_request(
        "PATCH",
        f"/repos/{repo}/issues/comments/{comment_id}",
        body={"body": comment_body},
    )


# ── Issue Creation ───────────────────────────────────────────────────────────

def create_issue(
    evidence: Evidence,
    title: str,
    body: str,
    labels: Optional[list[str]] = None,
) -> dict:
    """
    Create a GitHub issue.
    
    Args:
        evidence: Evidence dict containing repo
        title: Issue title
        body: Issue body (markdown)
        labels: Optional list of label names
    
    Returns:
        GitHub API response dict with issue URL
    """
    repo = evidence["repo"]
    
    log.info("Creating issue on %s: %s", repo, title)
    
    payload: dict = {
        "title": title,
        "body": body,
    }
    if labels:
        payload["labels"] = labels
    
    return _api_request(
        "POST",
        f"/repos/{repo}/issues",
        body=payload,
    )


# ── Commit with Patch ────────────────────────────────────────────────────────

def create_commit_with_patch(
    evidence: Evidence,
    patch_content: str,
    patch_path: str,
    commit_message: Optional[str] = None,
) -> CommitResult:
    """
    Create a commit on the PR branch with the proposed patch.
    
    This uses the GitHub Contents API to:
    1. GET the current file content (base64)
    2. Apply the patch locally
    3. PUT the updated content
    
    Note: For complex patches (multiple files, renames), use the
    Git Trees API or let UiPath handle this via its GitHub connector.
    
    Args:
        evidence: Evidence with repo, pr_branch, sha
        patch_content: Unified diff content
        patch_path: File path to patch
        commit_message: Optional commit message
    
    Returns:
        CommitResult dict
    """
    repo = evidence["repo"]
    branch = evidence.get("pr_branch")
    
    if not branch:
        return {
            "commit_sha": None,
            "commit_url": None,
            "pr_comment_url": None,
            "success": False,
            "error": "No branch specified — cannot create commit",
        }
    
    try:
        # Get current file content
        current_file = _api_request(
            "GET",
            f"/repos/{repo}/contents/{patch_path}?ref={branch}",
        )
        
        # Decode current content
        current_content_b64 = current_file.get("content", "")
        current_sha = current_file.get("sha")
        
        if not current_sha:
            return {
                "commit_sha": None,
                "commit_url": None,
                "pr_comment_url": None,
                "success": False,
                "error": f"File {patch_path} not found on branch {branch}",
            }
        
        # Apply patch (simplified — for production, use a proper diff library)
        new_content = _apply_simple_patch(
            base64.b64decode(current_content_b64).decode("utf-8"),
            patch_content,
        )
        
        # Commit updated content
        message = commit_message or f"fix(test): apply AI-recommended fix to {patch_path}"
        
        commit_result = _api_request(
            "PUT",
            f"/repos/{repo}/contents/{patch_path}",
            body={
                "message": message,
                "content": base64.b64encode(new_content.encode("utf-8")).decode("utf-8"),
                "sha": current_sha,
                "branch": branch,
            },
        )
        
        commit_sha = commit_result.get("commit", {}).get("sha")
        repo_url = f"https://github.com/{repo}"
        
        return {
            "commit_sha": commit_sha,
            "commit_url": f"{repo_url}/commit/{commit_sha}" if commit_sha else None,
            "pr_comment_url": None,
            "success": True,
            "error": None,
        }
        
    except RuntimeError as exc:
        return {
            "commit_sha": None,
            "commit_url": None,
            "pr_comment_url": None,
            "success": False,
            "error": str(exc),
        }
    except Exception as exc:
        log.error("create_commit_with_patch error: %s", exc, exc_info=True)
        return {
            "commit_sha": None,
            "commit_url": None,
            "pr_comment_url": None,
            "success": False,
            "error": str(exc),
        }


def _apply_simple_patch(content: str, patch: str) -> str:
    """
    Very simple patch application — handles basic line replacements.
    
    For production, use a library like `patch-ng` or delegate to git.
    This is sufficient for demo/hackathon purposes.
    """
    lines = content.split("\n")
    patch_lines = patch.split("\n")
    
    i = 0
    while i < len(patch_lines):
        line = patch_lines[i]
        
        if line.startswith("--- ") or line.startswith("+++ "):
            i += 1
            continue
        
        if line.startswith("@@"):
            i += 1
            continue
        
        if line.startswith("-"):
            # Find and remove this line
            remove_line = line[1:]
            if remove_line in lines:
                lines.remove(remove_line)
            i += 1
            
        elif line.startswith("+"):
            # Find insertion point and add
            add_line = line[1:]
            # Try to insert after previous context line
            if i > 0 and patch_lines[i-1].startswith("-"):
                # After a removal, insert at same position
                prev_remove = patch_lines[i-1][1:]
                if prev_remove in lines:
                    idx = lines.index(prev_remove)
                    lines.insert(idx + 1, add_line)
                else:
                    lines.append(add_line)
            else:
                lines.append(add_line)
            i += 1
            
        else:
            # Context line — skip
            i += 1
    
    return "\n".join(lines)


# ── Full Write-back ──────────────────────────────────────────────────────────

def apply_writeback(
    evidence: Evidence,
    payload: WritebackPayload,
    create_commit: bool = False,
) -> dict:
    """
    Apply all write-back operations from a WritebackPayload.
    
    Args:
        evidence: Evidence dict
        payload: WritebackPayload from graph
        create_commit: Whether to also create a commit with the patch
    
    Returns:
        Dict with results of each operation
    """
    results = {
        "pr_comment": None,
        "issue": None,
        "commit": None,
        "errors": [],
    }
    
    # Create PR comment
    if payload.get("pr_comment_body"):
        try:
            results["pr_comment"] = create_pr_comment(
                evidence,
                payload["pr_comment_body"],
            )
        except Exception as exc:
            results["errors"].append(f"PR comment failed: {exc}")
    
    # Create issue (for product defects)
    if payload.get("issue_title") and payload.get("issue_body"):
        try:
            results["issue"] = create_issue(
                evidence,
                payload["issue_title"],
                payload["issue_body"],
                labels=["bug", "ai-detected"],
            )
        except Exception as exc:
            results["errors"].append(f"Issue creation failed: {exc}")
    
    # Create commit with patch
    if create_commit and payload.get("patch_content") and payload.get("patch_path"):
        results["commit"] = create_commit_with_patch(
            evidence,
            payload["patch_content"],
            payload["patch_path"],
        )
        if not results["commit"]["success"]:
            results["errors"].append(f"Commit failed: {results['commit']['error']}")
    
    return results


# ── Payload builders (for UiPath to consume) ─────────────────────────────────

def build_uipath_github_actions(
    evidence: Evidence,
    payload: WritebackPayload,
) -> list[dict]:
    """
    Build a list of GitHub actions for UiPath to execute.
    
    Each action is a dict that maps to UiPath's GitHub connector activities:
      - CreateIssueComment
      - CreateIssue
      - CreateFileCommit (simplified)
    
    Returns:
        List of action dicts
    """
    actions = []
    
    if payload.get("pr_comment_body") and evidence.get("pr_number"):
        actions.append({
            "action": "CreateIssueComment",
            "params": {
                "owner": evidence["repo"].split("/")[0],
                "repo": evidence["repo"].split("/")[1],
                "issue_number": evidence["pr_number"],
                "body": payload["pr_comment_body"],
            },
        })
    
    if payload.get("issue_title") and payload.get("issue_body"):
        actions.append({
            "action": "CreateIssue",
            "params": {
                "owner": evidence["repo"].split("/")[0],
                "repo": evidence["repo"].split("/")[1],
                "title": payload["issue_title"],
                "body": payload["issue_body"],
                "labels": ["bug", "ai-detected"],
            },
        })
    
    if payload.get("patch_content") and payload.get("patch_path"):
        actions.append({
            "action": "CreateFileCommit",
            "params": {
                "owner": evidence["repo"].split("/")[0],
                "repo": evidence["repo"].split("/")[1],
                "branch": evidence.get("pr_branch"),
                "path": payload["patch_path"],
                "content": payload["patch_content"],
                "message": f"fix(test): apply AI-recommended fix to {payload['patch_path']}",
            },
        })
    
    return actions