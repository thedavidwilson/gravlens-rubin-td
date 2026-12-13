# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Automatically commit and push verified research results to GitHub.

Intended to run after new results are generated and pass verification
(`check_results_sync.py`, `check_acronyms.py`, `pytest`), ensuring GitHub stays
synchronized without manual git boilerplate.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from datetime import UTC
except ImportError:  # Python 3.10 fallback
    UTC = timezone.utc  # noqa: UP017


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def auto_publish_github(
    repo: Path,
    *,
    message: str | None = None,
    dry_run: bool = False,
    skip_checks: bool = False,
) -> dict[str, object]:
    repo = repo.resolve()
    if not (repo / ".git").exists():
        return {"status": "skipped", "reason": "not a git repository"}

    if not skip_checks:
        py = sys.executable
        for script_rel, extra in (
            ("scripts/check_acronyms.py", ["--repo", str(repo), "--strict"]),
            ("scripts/check_results_sync.py", ["--repo", str(repo)]),
        ):
            sp = repo / script_rel
            if sp.exists():
                chk = _run([py, str(sp), *extra], cwd=repo)
                if chk.returncode != 0:
                    raise RuntimeError(
                        f"Pre-push gate failed ({script_rel}):\n{chk.stdout}\n{chk.stderr}"
                    )

    status = _run(["git", "status", "--porcelain"], cwd=repo)
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr}")

    changed = [line for line in status.stdout.splitlines() if line.strip()]
    if not changed:
        return {"status": "clean", "changed_files": 0, "pushed": False}

    commit_msg = message or (
        f"results: update verified research outputs ({datetime.now(UTC).strftime('%Y-%m-%d %H:%MZ')})"
    )

    remote_check = _run(["git", "remote", "get-url", "origin"], cwd=repo)
    has_origin = remote_check.returncode == 0 and bool(remote_check.stdout.strip())

    if dry_run:
        return {
            "status": "dry_run",
            "changed_files": len(changed),
            "commit_message": commit_msg,
            "has_origin": has_origin,
        }

    add_res = _run(["git", "add", "-A"], cwd=repo)
    if add_res.returncode != 0:
        raise RuntimeError(f"git add failed: {add_res.stderr}")

    commit_res = _run(["git", "commit", "-m", commit_msg], cwd=repo)
    if commit_res.returncode != 0:
        raise RuntimeError(f"git commit failed: {commit_res.stdout}\n{commit_res.stderr}")

    pushed = False
    note = ""
    if has_origin:
        push_res = _run(["git", "-c", "http.sslBackend=openssl", "push"], cwd=repo)
        if push_res.returncode != 0:
            raise RuntimeError(f"git push failed: {push_res.stdout}\n{push_res.stderr}")
        pushed = True
    else:
        note = "Committed locally; no 'origin' remote configured."

    return {
        "status": "committed",
        "changed_files": len(changed),
        "commit_message": commit_msg,
        "pushed": pushed,
        "note": note,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Commit and push verified research results to GitHub."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--message", "-m", default=None, help="Custom commit message")
    parser.add_argument("--dry-run", action="store_true", help="Preview without committing/pushing")
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip pre-push acronym/results-sync checks (use when verify.ps1 already ran)",
    )
    args = parser.parse_args()

    try:
        res = auto_publish_github(
            args.repo,
            message=args.message,
            dry_run=args.dry_run,
            skip_checks=args.skip_checks,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
