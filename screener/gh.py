"""GitHub sourcing and enrichment.

Collects public profile and public work signals only.
Deliberately does NOT collect email addresses - see README (Compliance).
"""
from __future__ import annotations

import base64
import os
import sys
import time
from typing import Any

import requests

API = "https://api.github.com"
UA = "github-talent-screener/1.0 (recruiting research; contact via GitHub)"

# Fields we refuse to collect even though the API returns them.
BLOCKED_FIELDS = {"email", "notification_email", "twitter_username"}


class GitHubError(RuntimeError):
    pass


class GitHub:
    def __init__(self, token: str | None = None, verbose: bool = True):
        self.token = token or os.getenv("GITHUB_TOKEN")
        if not self.token:
            raise GitHubError(
                "No GitHub token. Create a classic token with 'public_repo' scope at "
                "https://github.com/settings/tokens and put it in .env as GITHUB_TOKEN."
            )
        self.verbose = verbose
        self.s = requests.Session()
        self.s.headers.update({
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": UA,
        })

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, file=sys.stderr, flush=True)

    def get(self, path: str, params: dict | None = None, retries: int = 4) -> Any:
        url = path if path.startswith("http") else f"{API}{path}"
        for attempt in range(retries + 1):
            r = self.s.get(url, params=params, timeout=30)

            if r.status_code == 404:
                return None

            # Primary or secondary rate limit.
            if r.status_code in (403, 429):
                remaining = r.headers.get("X-RateLimit-Remaining")
                retry_after = r.headers.get("Retry-After")
                if retry_after:
                    wait = min(int(retry_after), 120)
                elif remaining == "0":
                    reset = int(r.headers.get("X-RateLimit-Reset", "0"))
                    wait = max(5, min(reset - int(time.time()) + 2, 180))
                else:
                    wait = min(2 ** attempt * 5, 60)
                if attempt < retries:
                    self._log(f"  rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                raise GitHubError(f"Rate limited on {url}: {r.text[:200]}")

            if r.status_code >= 500 and attempt < retries:
                time.sleep(2 ** attempt)
                continue

            if not r.ok:
                raise GitHubError(f"{r.status_code} on {url}: {r.text[:200]}")

            return r.json()
        raise GitHubError(f"Gave up on {url}")

    # ---------- discovery ----------

    def search_users(self, query: str, limit: int = 50) -> list[str]:
        """GitHub user search. Returns usernames."""
        found: list[str] = []
        page = 1
        while len(found) < limit and page <= 10:
            data = self.get("/search/users", {
                "q": query, "per_page": 100, "page": page,
            })
            items = (data or {}).get("items", [])
            if not items:
                break
            for it in items:
                if it.get("type") == "User":
                    found.append(it["login"])
            page += 1
            time.sleep(2)  # search API allows ~30 req/min
        return found[:limit]

    def repo_contributors(self, repo: str, limit: int = 100) -> dict[str, int]:
        """Usernames -> contribution count for a repo like 'vllm-project/vllm'."""
        out: dict[str, int] = {}
        page = 1
        while len(out) < limit and page <= 5:
            data = self.get(f"/repos/{repo}/contributors", {
                "per_page": 100, "page": page, "anon": "0",
            })
            if not data:
                break
            for c in data:
                if c.get("type") == "User":
                    out[c["login"]] = c.get("contributions", 0)
            if len(data) < 100:
                break
            page += 1
        return out

    # ---------- enrichment ----------

    def anchor_repo_meta(self, repo: str) -> dict:
        """What a tracked project actually is: description, languages, size.

        Without this the model only sees a repo name like
        'huggingface/text-generation-inference' and has no way to know what
        language it is written in. It then cannot verify a language requirement
        from a contribution to it, and marks the requirement unproven. Supplying
        the facts lets it judge from evidence rather than assume.
        """
        data = self.get(f"/repos/{repo}")
        if not data:
            return {}
        langs = self.get(f"/repos/{repo}/languages") or {}
        total = sum(langs.values()) or 1
        breakdown = {
            k: round(100 * v / total)
            for k, v in sorted(langs.items(), key=lambda kv: kv[1], reverse=True)[:4]
        }
        return {
            "description": data.get("description"),
            "primary_language": data.get("language"),
            "language_breakdown": breakdown,
            "stars": data.get("stargazers_count", 0),
            "topics": (data.get("topics") or [])[:8],
        }

    def profile(self, username: str) -> dict | None:
        u = self.get(f"/users/{username}")
        if not u:
            return None
        return {
            "username": u.get("login"),
            "name": u.get("name"),
            "company": u.get("company"),
            "location": u.get("location"),
            "bio": u.get("bio"),
            "blog": u.get("blog"),
            "followers": u.get("followers", 0),
            "following": u.get("following", 0),
            "public_repos": u.get("public_repos", 0),
            "account_created": (u.get("created_at") or "")[:10],
            "profile_url": u.get("html_url"),
        }

    def repos(self, username: str, top_n: int = 8) -> list[dict]:
        """Original (non-fork) repos, richest signal first."""
        data = self.get(f"/users/{username}/repos", {
            "per_page": 100, "sort": "pushed", "type": "owner",
        }) or []
        originals = [r for r in data if not r.get("fork")]
        originals.sort(
            key=lambda r: (r.get("stargazers_count", 0), r.get("pushed_at") or ""),
            reverse=True,
        )
        out = []
        for r in originals[:top_n]:
            out.append({
                "name": r.get("name"),
                "description": r.get("description"),
                "language": r.get("language"),
                "stars": r.get("stargazers_count", 0),
                "forks": r.get("forks_count", 0),
                "topics": r.get("topics") or [],
                "pushed_at": (r.get("pushed_at") or "")[:10],
                "url": r.get("html_url"),
            })
        return out

    def languages(self, username: str, repos: list[dict]) -> dict[str, int]:
        """Aggregate bytes-per-language across the candidate's top repos."""
        totals: dict[str, int] = {}
        for r in repos[:5]:
            data = self.get(f"/repos/{username}/{r['name']}/languages") or {}
            for lang, nbytes in data.items():
                totals[lang] = totals.get(lang, 0) + nbytes
        return dict(sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:8])

    def readme_snippet(self, username: str, repo: str, chars: int = 900) -> str:
        data = self.get(f"/repos/{username}/{repo}/readme")
        if not data or "content" not in data:
            return ""
        try:
            text = base64.b64decode(data["content"]).decode("utf-8", "replace")
        except Exception:
            return ""
        lines = [ln.rstrip() for ln in text.splitlines()]
        keep = [ln for ln in lines if ln.strip() and not ln.strip().startswith(("![", "[!["))]
        return "\n".join(keep)[:chars]

    def latest_push(self, repos: list[dict]) -> str:
        dates = [r["pushed_at"] for r in repos if r.get("pushed_at")]
        return max(dates) if dates else ""

    def enrich(self, username: str, anchor_hits: dict[str, int] | None = None,
               anchor_meta: dict[str, dict] | None = None) -> dict | None:
        """Full candidate record. One call site, so rate-limit cost stays predictable."""
        prof = self.profile(username)
        if not prof:
            return None
        repos = self.repos(username)
        record = dict(prof)
        record["repos"] = repos
        record["languages"] = self.languages(username, repos) if repos else {}
        record["latest_push"] = self.latest_push(repos)
        record["top_repo_readme"] = (
            self.readme_snippet(username, repos[0]["name"]) if repos else ""
        )
        record["anchor_contributions"] = anchor_hits or {}
        # Only the tracked projects this person actually contributed to.
        record["anchor_meta"] = {
            repo: (anchor_meta or {}).get(repo, {})
            for repo in (anchor_hits or {})
            if (anchor_meta or {}).get(repo)
        }
        record["total_stars"] = sum(r["stars"] for r in repos)
        for field in BLOCKED_FIELDS:
            record.pop(field, None)
        return record
