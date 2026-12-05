"""Upload an explicitly authorized research review package to its GitHub repo.

Uses the existing Git credential helper in memory. Tokens are never printed,
written to files, embedded in URLs, or passed as command-line arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote, urlsplit

import requests

REPO = "manojpammina1/safe-grid"
API = "https://api.github.com"


def session():
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    credential = subprocess.run(
        ["git", "credential", "fill"],
        input=f"protocol=https\nhost=github.com\nusername={REPO.split('/')[0]}\n\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=30,
    )
    if credential.returncode:
        raise RuntimeError("No usable cached GitHub credential; authenticated sign-in is required")
    values = dict(line.split("=", 1) for line in credential.stdout.splitlines() if "=" in line)
    if not values.get("password"):
        raise RuntimeError("Git credential helper returned no password/token")
    s = requests.Session()
    s.headers.update(
        {
            "Authorization": "Bearer " + values["password"],
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
    )
    return s


def checked(response):
    if not response.ok:
        # Deliberately omit headers, credentials and response bodies.
        raise RuntimeError(f"GitHub API returned HTTP {response.status_code}")
    return response.json() if response.content else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "inspect", "draft-release", "upload-asset", "create-pr", "release-info",
            "update-pr", "update-release",
        ],
    )
    p.add_argument("--tag")
    p.add_argument("--branch")
    p.add_argument("--title")
    p.add_argument("--body-file", type=Path)
    p.add_argument("--release-id", type=int)
    p.add_argument("--pr-number", type=int)
    p.add_argument("--asset", type=Path)
    p.add_argument("--base", default="1.0.0")
    p.add_argument("--receipt-file", type=Path)
    a = p.parse_args()
    s = session()
    url = f"{API}/repos/{REPO}"
    repo = checked(s.get(url, timeout=30))
    if a.action != "inspect" and not repo.get("private"):
        raise RuntimeError("Review uploads are authorized for the existing private repository only")

    def emit(record):
        if a.receipt_file:
            a.receipt_file.parent.mkdir(parents=True, exist_ok=True)
            a.receipt_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2))

    if a.action == "inspect":
        print(
            json.dumps(
                {
                    k: repo.get(k)
                    for k in ["full_name", "private", "default_branch", "permissions", "html_url"]
                },
                indent=2,
            )
        )
    elif a.action == "draft-release":
        if not all([a.tag, a.branch, a.title, a.body_file]):
            p.error("draft-release requires --tag, --branch, --title, --body-file")
        release = checked(
            s.post(
                url + "/releases",
                json={
                    "tag_name": a.tag,
                    "target_commitish": a.branch,
                    "name": a.title,
                    "body": a.body_file.read_text(encoding="utf-8"),
                    "draft": True,
                    "prerelease": True,
                },
                timeout=60,
            )
        )
        emit({k: release.get(k) for k in ["id", "html_url", "draft", "tag_name"]})
    elif a.action == "upload-asset":
        if not a.release_id or not a.asset:
            p.error("upload-asset requires --release-id and --asset")
        release = checked(s.get(url + f"/releases/{a.release_id}", timeout=30))
        if not release.get("draft"):
            raise RuntimeError("This uploader only attaches assets to a private draft release")
        endpoint = release["upload_url"].split("{", 1)[0]
        if urlsplit(endpoint).hostname != "uploads.github.com":
            raise RuntimeError("Unexpected upload hostname")
        endpoint += "?name=" + quote(a.asset.name, safe="")
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(a.asset.stat().st_size),
        }
        with a.asset.open("rb") as f:
            asset = checked(s.post(endpoint, data=f, headers=headers, timeout=(30, 1200)))
        with a.asset.open("rb") as f:
            local_hash = hashlib.file_digest(f, "sha256").hexdigest()
        record = {
            k: asset.get(k)
            for k in ["id", "name", "size", "state", "browser_download_url", "digest"]
        }
        record["local_sha256"] = local_hash
        record["size_matches"] = asset.get("size") == a.asset.stat().st_size
        record["server_sha256_matches"] = asset.get("digest") == "sha256:" + local_hash
        if not record["size_matches"] or not record["server_sha256_matches"]:
            emit(record)
            raise RuntimeError("Uploaded asset requires further size/hash verification")
        emit(record)
    elif a.action == "create-pr":
        if not all([a.branch, a.title, a.body_file]):
            p.error("create-pr requires --branch, --title, --body-file")
        pr = checked(
            s.post(
                url + "/pulls",
                json={
                    "title": a.title,
                    "head": a.branch,
                    "base": a.base,
                    "body": a.body_file.read_text(encoding="utf-8"),
                    "draft": True,
                },
                timeout=60,
            )
        )
        emit({k: pr.get(k) for k in ["number", "html_url", "draft", "state"]})
    elif a.action == "update-pr":
        if not all([a.pr_number, a.title, a.body_file]):
            p.error("update-pr requires --pr-number, --title, --body-file")
        endpoint = url + f"/pulls/{a.pr_number}"
        current = checked(s.get(endpoint, timeout=30))
        if not current.get("draft") or current.get("state") != "open":
            raise RuntimeError("Only an open draft review PR may be updated")
        pr = checked(
            s.patch(
                endpoint,
                json={"title": a.title, "body": a.body_file.read_text(encoding="utf-8")},
                timeout=60,
            )
        )
        emit({k: pr.get(k) for k in ["number", "html_url", "draft", "state", "title"]})
    elif a.action == "update-release":
        if not all([a.release_id, a.title, a.body_file]):
            p.error("update-release requires --release-id, --title, --body-file")
        endpoint = url + f"/releases/{a.release_id}"
        current = checked(s.get(endpoint, timeout=30))
        if not current.get("draft"):
            raise RuntimeError("Only a draft review release may be updated")
        release = checked(
            s.patch(
                endpoint,
                json={"name": a.title, "body": a.body_file.read_text(encoding="utf-8")},
                timeout=60,
            )
        )
        emit({k: release.get(k) for k in ["id", "html_url", "draft", "tag_name", "name"]})
    elif a.action == "release-info":
        if not a.release_id:
            p.error("release-info requires --release-id")
        release = checked(s.get(url + f"/releases/{a.release_id}", timeout=30))
        emit(
            {
                "id": release["id"],
                "draft": release["draft"],
                "tag_name": release["tag_name"],
                "html_url": release["html_url"],
                "assets": [
                    {
                        k: x.get(k)
                        for k in ["name", "size", "state", "digest", "browser_download_url"]
                    }
                    for x in release["assets"]
                ],
            }
        )


if __name__ == "__main__":
    main()
