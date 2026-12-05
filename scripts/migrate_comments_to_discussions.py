#!/usr/bin/env python3
"""One-time migration: copy SEDG's old site comments (Supabase "comments" table) into GitHub Discussions.

Each top-level comment becomes a discussion ("Originally posted by <name> on <date> …"); its replies are added
as comments on that discussion, oldest first. Every discussion carries a hidden marker with the original comment
id, so running the migration again skips anything already copied. The Supabase rows are only read, never changed.

Usage:
  python3 scripts/migrate_comments_to_discussions.py                      # dry run: print what would be posted
  GITHUB_TOKEN=... python3 scripts/migrate_comments_to_discussions.py --apply [--category "Q&A"]
Run by .github/workflows/migrate-comments.yml. Standard library only.
"""
import argparse
import json
import os
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_OWNER, REPO_NAME = "siva-insights", "synthstudy.github.io"
INDEX = Path(__file__).resolve().parent.parent / "index.html"
MARKER = "<!-- sedg-comment-id: {} -->"
MARKER_RE = re.compile(r"<!-- sedg-comment-id: ([0-9A-Za-z-]+) -->")


def supabase_config():
    html = INDEX.read_text(encoding="utf-8")
    url = re.search(r'const SUPABASE_URL = "([^"]+)"', html).group(1)
    key = re.search(r'const SUPABASE_ANON_KEY = "([^"]+)"', html).group(1)
    return url, key


def load_comments():
    url, key = supabase_config()
    req = urllib.request.Request(
        f"{url}/rest/v1/comments?select=id,name,comment,created_at,likes,parent_id&order=created_at.asc",
        headers={"apikey": key, "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def graphql(token, query, variables):
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": "SEDG comment migration"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("errors"):
        raise SystemExit(f"GitHub API error: {payload['errors']}")
    return payload["data"]


def nice_date(iso):
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%B %-d, %Y")
    except (ValueError, AttributeError):
        return "an earlier date"


def credit(item, what):
    name = (item.get("name") or "").strip() or "Anonymous"
    likes = item.get("likes") or 0
    extra = f" · 👍 {likes}" if likes else ""
    return f"> _Originally posted by **{name}** on {nice_date(item.get('created_at'))} {what}{extra}._"


def title_for(item):
    text = " ".join((item.get("comment") or "").split())
    excerpt = text if len(text) <= 70 else text[:67].rstrip() + "…"
    return f"From SEDG feedback: {excerpt or 'comment'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually post to GitHub (default: dry run)")
    ap.add_argument("--category", default="Q&A", help='Discussions category to post into (default: "Q&A")')
    args = ap.parse_args()

    comments = load_comments()
    top = [c for c in comments if not c.get("parent_id")]
    replies = {}
    by_id = {c["id"]: c for c in comments}
    for c in comments:
        if c.get("parent_id"):
            root = c
            while root.get("parent_id") and root["parent_id"] in by_id:   # replies to replies go under the original thread
                root = by_id[root["parent_id"]]
            replies.setdefault(root["id"], []).append(c)
    top_ids = {c["id"] for c in top}
    orphans = sum(len(v) for k, v in replies.items() if k not in top_ids)
    print(f"Old comments: {len(top)} thread(s), {len(comments) - len(top)} repl(ies)")
    if orphans:
        print(f"Skipping {orphans} repl(ies) whose original comment was deleted earlier (nothing to attach them to).")

    token = os.environ.get("GITHUB_TOKEN")
    done = set()
    repo_id = category_id = None
    if token:
        data = graphql(token, """query($o:String!,$n:String!){ repository(owner:$o,name:$n){ id
              discussionCategories(first:50){ nodes{ id name } }
              discussions(first:100, orderBy:{field:CREATED_AT,direction:DESC}){ nodes{ body } } } }""",
                       {"o": REPO_OWNER, "n": REPO_NAME})["repository"]
        repo_id = data["id"]
        category_id = next((c["id"] for c in data["discussionCategories"]["nodes"] if c["name"] == args.category), None)
        if not category_id:
            raise SystemExit(f'No "{args.category}" discussion category. Available: {[c["name"] for c in data["discussionCategories"]["nodes"]]}')
        for d in data["discussions"]["nodes"]:
            done.update(MARKER_RE.findall(d["body"] or ""))
        if done:
            print(f"Already migrated earlier (skipped): {sorted(done)}")
    elif args.apply:
        raise SystemExit("--apply needs GITHUB_TOKEN")

    for item in top:
        if str(item["id"]) in done:
            continue
        body = f"{credit(item, 'in the SEDG comments section')}\n\n{item.get('comment') or ''}\n\n{MARKER.format(item['id'])}"
        thread = replies.get(item["id"], [])
        print(f"\n{'POST' if args.apply else 'WOULD POST'} [{args.category}] {title_for(item)}  (+{len(thread)} repl{'y' if len(thread) == 1 else 'ies'})")
        if not args.apply:
            continue
        created = graphql(token, """mutation($r:ID!,$c:ID!,$t:String!,$b:String!){
              createDiscussion(input:{repositoryId:$r, categoryId:$c, title:$t, body:$b}){ discussion{ id url } } }""",
                          {"r": repo_id, "c": category_id, "t": title_for(item), "b": body})["createDiscussion"]["discussion"]
        print(f"  -> {created['url']}")
        for reply in thread:
            time.sleep(2)   # stay well under GitHub's content-creation rate limits
            graphql(token, """mutation($d:ID!,$b:String!){ addDiscussionComment(input:{discussionId:$d, body:$b}){ comment{ id } } }""",
                    {"d": created["id"], "b": f"{credit(reply, '(reply)')}\n\n{reply.get('comment') or ''}"})
        time.sleep(2)

    print("\nDry run only. Re-run with --apply to post." if not args.apply else "\nMigration finished.")


if __name__ == "__main__":
    main()
