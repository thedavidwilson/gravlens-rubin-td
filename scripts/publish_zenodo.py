# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Draft or publish confirmed research results to Zenodo (dry-run by default).

Usage:
    # Preview metadata and files (no network calls):
    uv run python scripts/publish_zenodo.py --repo . --title "My Dataset"

    # Create a draft deposit on Zenodo Sandbox (requires ZENODO_TOKEN):
    uv run python scripts/publish_zenodo.py --repo . --sandbox --execute

    # Create and publish (mint DOI) on production Zenodo:
    uv run python scripts/publish_zenodo.py --repo . --execute --publish
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ZENODO_API = "https://zenodo.org/api"
ZENODO_SANDBOX_API = "https://sandbox.zenodo.org/api"


def default_metadata(repo: Path, title: str | None = None) -> dict[str, Any]:
    zenodo_json = repo / ".zenodo.json"
    if zenodo_json.exists():
        meta = json.loads(zenodo_json.read_text(encoding="utf-8"))
        if title:
            meta["title"] = title
        return meta

    proj_title = title or repo.name.replace("-", " ").title()
    description = f"Verified research artifacts, code, and catalogs for {proj_title}."
    readme = repo / "README.md"
    if readme.exists():
        first_para = [
            line.strip()
            for line in readme.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if first_para:
            description = first_para[0][:500]

    return {
        "title": proj_title,
        "upload_type": "dataset",
        "description": description,
        "creators": [{"name": os.getenv("ZENODO_AUTHOR", "Researcher")}],
        "access_right": "open",
        "license": "cc-by-4.0",
        "keywords": ["astronomy", "astrophysics"],
    }


def collect_release_files(repo: Path, max_file_mb: float = 100.0) -> list[Path]:
    candidates: list[Path] = []
    for rel in ("README.md", "pyproject.toml"):
        p = repo / rel
        if p.is_file():
            candidates.append(p)
    for folder, patterns in (
        ("docs", ("*.md",)),
        ("reports", ("*.md", "*.json")),
        ("results", ("*.csv", "*.json", "*.parquet")),
        ("figures", ("*.png", "*.webp", "*.pdf")),
    ):
        d = repo / folder
        if d.is_dir():
            for pat in patterns:
                candidates.extend(sorted(d.glob(pat)))

    limit_bytes = int(max_file_mb * 1e6)
    return [p for p in candidates if p.is_file() and p.stat().st_size <= limit_bytes]


def _api_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    raw_bytes: bytes | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"}
    data: bytes | None = None
    if json_body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(json_body).encode("utf-8")
    elif raw_bytes is not None:
        headers["Content-Type"] = "application/octet-stream"
        data = raw_bytes
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Zenodo HTTP {exc.code} on {method} {url}: {err_body[:500]}") from exc


def publish_to_zenodo(
    repo: Path,
    *,
    title: str | None = None,
    sandbox: bool = False,
    execute: bool = False,
    publish: bool = False,
    files: list[Path] | None = None,
) -> dict[str, Any]:
    repo = repo.resolve()
    meta = default_metadata(repo, title=title)
    upload_files = files if files is not None else collect_release_files(repo)

    if not execute:
        return {
            "mode": "dry_run",
            "target": ZENODO_SANDBOX_API if sandbox else ZENODO_API,
            "metadata": meta,
            "files": [p.relative_to(repo).as_posix() for p in upload_files],
            "publish": publish,
        }

    token = os.getenv("ZENODO_TOKEN")
    if not token:
        raise OSError(
            "ZENODO_TOKEN is not set. Create a personal access token at "
            "https://zenodo.org/account/settings/applications/tokens/new/ and set $env:ZENODO_TOKEN."
        )

    base = ZENODO_SANDBOX_API if sandbox else ZENODO_API
    dep = _api_request(f"{base}/deposit/depositions", token, method="POST", json_body={})
    dep_id = dep["id"]
    bucket_url = dep["links"]["bucket"]

    _api_request(
        f"{base}/deposit/depositions/{dep_id}",
        token,
        method="PUT",
        json_body={"metadata": meta},
    )

    uploaded: list[str] = []
    for path in upload_files:
        _api_request(
            f"{bucket_url}/{path.name}",
            token,
            method="PUT",
            raw_bytes=path.read_bytes(),
        )
        uploaded.append(path.name)

    result: dict[str, Any] = {
        "mode": "published" if publish else "draft",
        "deposition_id": dep_id,
        "draft_url": dep.get("links", {}).get("html", ""),
        "uploaded_files": uploaded,
    }
    if publish:
        pub = _api_request(
            f"{base}/deposit/depositions/{dep_id}/actions/publish",
            token,
            method="POST",
        )
        result["doi"] = pub.get("doi", "")
        result["record_url"] = pub.get("links", {}).get("record_html", "")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Archive confirmed research results to Zenodo (dry-run by default)."
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Repository root")
    parser.add_argument("--title", default=None, help="Override Zenodo deposit title")
    parser.add_argument("--sandbox", action="store_true", help="Use sandbox.zenodo.org")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually upload a draft deposit to Zenodo (requires ZENODO_TOKEN)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Mint a permanent DOI immediately (only with --execute)",
    )
    args = parser.parse_args()

    try:
        res = publish_to_zenodo(
            args.repo,
            title=args.title,
            sandbox=args.sandbox,
            execute=args.execute,
            publish=args.publish,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
