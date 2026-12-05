#!/usr/bin/env python3
"""Export the topics of SEDG's "Join the conversation" GitHub Discussions category to JSON.

SEDG's page reads this file to list topics (GitHub's API needs a token to list discussions, which a
public web page can't hold). Run by .github/workflows/sync-discussion-topics.yml with GITHUB_TOKEN.

Usage: GITHUB_TOKEN=... python3 scripts/sync_discussion_topics.py <output.json>
Standard library only.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone

REPO_OWNER, REPO_NAME = "siva-insights", "synthstudy.github.io"
CATEGORY_NAME = "Join the conversation"

QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    discussionCategories(first: 50) { nodes { id name } }
    discussions(first: 100, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes { number title url createdAt category { name } author { login } comments { totalCount } }
    }
  }
}"""


def graphql(token, variables):
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": variables}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": "SEDG topic sync"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("errors"):
        raise SystemExit(f"GitHub API error: {payload['errors']}")
    return payload["data"]["repository"]


def main():
    token = os.environ.get("GITHUB_TOKEN")
    if not token or len(sys.argv) != 2:
        raise SystemExit("Usage: GITHUB_TOKEN=... python3 scripts/sync_discussion_topics.py <output.json>")

    topics, cursor, category_found = [], None, False
    while True:
        repo = graphql(token, {"owner": REPO_OWNER, "name": REPO_NAME, "cursor": cursor})
        category_found = category_found or any(c["name"] == CATEGORY_NAME for c in repo["discussionCategories"]["nodes"])
        for d in repo["discussions"]["nodes"]:
            if d["category"]["name"] != CATEGORY_NAME:
                continue
            topics.append({
                "number": d["number"],
                "title": d["title"],
                "url": d["url"],
                "created_at": d["createdAt"],
                "author": (d.get("author") or {}).get("login") or "",
                "comments": d["comments"]["totalCount"],
            })
        page = repo["discussions"]["pageInfo"]
        if not page["hasNextPage"]:
            break
        cursor = page["endCursor"]

    if not category_found:
        raise SystemExit(f'No "{CATEGORY_NAME}" discussion category found. Create it in the repository\'s Discussions settings.')

    # Unchanged topics: leave the file alone so the workflow makes no commit
    try:
        with open(sys.argv[1], encoding="utf-8") as f:
            if json.load(f).get("topics") == topics:
                print(f"{len(topics)} topic(s), no change")
                return
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    out = {"category": CATEGORY_NAME, "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "topics": topics}
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(topics)} topic(s) written to {sys.argv[1]}")


if __name__ == "__main__":
    main()
