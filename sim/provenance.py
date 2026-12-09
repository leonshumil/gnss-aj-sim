"""Provenance stamp (code version, git state, time) for saved files and figures."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SIM_VERSION = "0.2.0"
REPO = Path(__file__).resolve().parent.parent


def _git(*args: str) -> str | None:
    """Output of a git command in the repo, or None if git or the repo is unavailable."""
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True,
                              timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def stamp() -> dict:
    """{"git_commit", "git_dirty", "created_utc", "sim_version"}; commit "unknown" and dirty None outside git."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return {"git_commit": commit or "unknown", "git_dirty": None if status is None else bool(status),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sim_version": SIM_VERSION}


def footer(s: dict) -> str:
    """One-line human-readable form of a stamp, for figure footers."""
    dirty = {True: "+dirty", False: "", None: ""}[s["git_dirty"]]
    return f"gnss-aj-sim {s['sim_version']} @ {s['git_commit'][:8]}{dirty}, {s['created_utc']}"


def png_metadata(s: dict) -> dict:
    """PNG text chunks carrying a stamp (savefig(..., metadata=...))."""
    return {"Software": f"gnss-aj-sim {s['sim_version']}", "Description": json.dumps(s)}
