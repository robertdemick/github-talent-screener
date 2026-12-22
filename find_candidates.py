#!/usr/bin/env python3
"""Step 1 - find people on GitHub and pull their real work.

    python find_candidates.py
    python find_candidates.py --limit 40 --config search.yaml

Writes outputs/candidates.json, which step 2 reads.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

from screener.env import load_env
from screener.gh import GitHub, GitHubError


def main() -> int:
    load_env()
    p = argparse.ArgumentParser(description="Source and enrich GitHub candidates.")
    p.add_argument("--config", default="search.yaml", help="Search config file.")
    p.add_argument("--out", default="outputs/candidates.json")
    p.add_argument("--limit", type=int, default=None, help="Override max_candidates.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    if not os.path.exists(args.config):
        print(f"No config at {args.config}. Copy search.example.yaml to search.yaml and edit it.",
              file=sys.stderr)
        return 1

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    limit = args.limit or int(cfg.get("max_candidates", 100))
    min_followers = int(cfg.get("min_followers", 0))
    exclude = {u.lower() for u in (cfg.get("exclude_usernames") or [])}

    try:
        gh = GitHub(verbose=not args.quiet)
    except GitHubError as e:
        print(f"{e}", file=sys.stderr)
        return 1

    pool: dict[str, dict[str, int]] = {}

    # Source A: contributors to projects that prove the skill.
    anchors = cfg.get("anchor_repos") or []
    for repo in anchors:
        print(f"Reading contributors of {repo} ...", flush=True)
        try:
            contributors = gh.repo_contributors(repo, limit=int(cfg.get("per_anchor_limit", 60)))
        except GitHubError as e:
            print(f"  skipped {repo}: {e}", file=sys.stderr)
            continue
        min_commits = int(cfg.get("min_anchor_commits", 2))
        for user, count in contributors.items():
            if count < min_commits:
                continue
            pool.setdefault(user, {})[repo] = count
        print(f"  {len(contributors)} contributors, {sum(1 for c in contributors.values() if c >= min_commits)} above commit threshold")

    # Source B: profile search by qualifiers.
    for query in cfg.get("user_search") or []:
        print(f"Searching profiles: {query}", flush=True)
        try:
            users = gh.search_users(query, limit=int(cfg.get("per_query_limit", 40)))
        except GitHubError as e:
            print(f"  skipped: {e}", file=sys.stderr)
            continue
        for u in users:
            pool.setdefault(u, {})
        print(f"  {len(users)} profiles")

    # Fetch each tracked project's own facts once, so the model can tell what
    # a contribution to it actually demonstrates.
    anchor_meta: dict[str, dict] = {}
    if anchors:
        print("\nReading what each tracked project is (language, description)...", flush=True)
        for repo in anchors:
            try:
                meta = gh.anchor_repo_meta(repo)
            except GitHubError as e:
                print(f"  {repo}: skipped ({e})", file=sys.stderr)
                continue
            if meta:
                anchor_meta[repo] = meta
                langs = ", ".join(f"{k} {v}%" for k, v in meta["language_breakdown"].items())
                print(f"  {repo}: {langs or 'no language data'}")

    candidates_to_fetch = [u for u in pool if u.lower() not in exclude]
    # People who contributed to more tracked projects come first.
    candidates_to_fetch.sort(key=lambda u: (len(pool[u]), sum(pool[u].values())), reverse=True)
    candidates_to_fetch = candidates_to_fetch[:limit]

    print(f"\nEnriching {len(candidates_to_fetch)} profiles "
          f"(repos, descriptions, topics, languages, README)...\n", flush=True)

    records = []
    for i, user in enumerate(candidates_to_fetch, 1):
        try:
            rec = gh.enrich(user, anchor_hits=pool[user], anchor_meta=anchor_meta)
        except GitHubError as e:
            print(f"[{i}/{len(candidates_to_fetch)}] {user}: skipped ({e})", file=sys.stderr)
            continue
        if not rec:
            continue
        if rec.get("followers", 0) < min_followers:
            continue
        records.append(rec)
        tag = f" | {len(rec['anchor_contributions'])} tracked projects" if rec["anchor_contributions"] else ""
        print(f"[{i}/{len(candidates_to_fetch)}] {user}: "
              f"{len(rec['repos'])} repos, {rec['total_stars']} stars{tag}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    print(f"\nWrote {len(records)} candidates to {args.out}")
    print("Next: python screen_candidates.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
