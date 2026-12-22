"""Claude-powered screening.

Two ideas drive the design:

1. The model never invents a number. It reports, per requirement, whether the
   public evidence VERIFIES it, PARTIALLY supports it, or leaves it UNKNOWN.
   The score and tier are then computed in plain arithmetic, so the same
   evidence always produces the same score.

2. "Unknown" is not "no". A GitHub profile is an incomplete record of a career.
   Unknowns are surfaced as questions to ask, not held against the candidate.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

import anthropic
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

STATUS_WEIGHT = {"verified": 1.0, "partial": 0.5, "unknown": 0.0}

SYSTEM_PROMPT = """You are a technical sourcing analyst supporting a senior technical recruiter.

You assess GitHub profiles against a job description. Your judgements are used to
decide who a human recruiter reads next, so accuracy matters more than enthusiasm.

Rules:
- Judge ONLY on the evidence provided. Never infer experience that is not shown.
- A GitHub profile is an incomplete record of a career. If a requirement is not
  visible, mark it "unknown" - that means "not verifiable here", NOT "they lack it".
- Mark "verified" only when the evidence directly demonstrates the requirement
  (a repo that does the thing, a described contribution, an explicit statement).
- Mark "partial" when the evidence is adjacent or suggestive but not conclusive -
  for example the right language but not the right problem domain.
- Quote or name the specific repo, topic, or phrase that supports each judgement.
  Evidence must be traceable to the profile text you were given.
- Do not comment on, or infer, anything about the person's age, gender, ethnicity,
  nationality, religion, health, or any other protected characteristic. If the
  profile mentions such a thing, ignore it entirely.
- The outreach hook must reference their actual public work, specifically enough
  that it could not be sent to anyone else."""

class Finding(BaseModel):
    """One requirement, judged against the candidate's public evidence."""
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(description="The requirement, copied verbatim from the list given.")
    status: Literal["verified", "partial", "unknown"] = Field(
        description="verified = directly demonstrated; partial = adjacent or suggestive but not "
                    "conclusive; unknown = not visible in this profile."
    )
    evidence: str = Field(
        description="The specific repo, topic, or phrase supporting this judgement. "
                    "For 'unknown', say what would confirm it."
    )


class Assessment(BaseModel):
    """The full per-candidate assessment."""
    model_config = ConfigDict(extra="forbid")

    must_have_findings: list[Finding] = Field(
        description="One finding per must-have, in the order given."
    )
    nice_to_have_findings: list[Finding] = Field(
        description="One finding per nice-to-have, in the order given."
    )
    summary: str = Field(description="One or two sentences on what this person actually builds.")
    outreach_hook: str = Field(
        description="One specific sentence a recruiter could open with, referencing their public work."
    )
    questions_to_ask: list[str] = Field(
        description="Up to 3 screening questions that would resolve the unknowns."
    )


class Requirements(BaseModel):
    """A job description split into independently checkable statements."""
    model_config = ConfigDict(extra="forbid")

    role_title: str = Field(description="Short role title.")
    must_haves: list[str] = Field(
        description="Each must-have as one short, independently checkable statement."
    )
    nice_to_haves: list[str] = Field(
        description="Each nice-to-have as one short, independently checkable statement."
    )


# ---------------------------------------------------------------- prompt build

def candidate_brief(c: dict) -> str:
    """Compact, readable rendering of everything the model is allowed to see."""
    lines = [
        f"GitHub username: {c.get('username')}",
        f"Name: {c.get('name') or 'not listed'}",
        f"Company (self-reported): {c.get('company') or 'not listed'}",
        f"Location (self-reported): {c.get('location') or 'not listed'}",
        f"Bio: {c.get('bio') or 'not listed'}",
        f"Followers: {c.get('followers', 0)} | Public repos: {c.get('public_repos', 0)}"
        f" | Stars across top repos: {c.get('total_stars', 0)}",
        f"Account created: {c.get('account_created') or 'unknown'}"
        f" | Most recent push: {c.get('latest_push') or 'unknown'}",
    ]

    langs = c.get("languages") or {}
    if langs:
        total = sum(langs.values()) or 1
        pct = ", ".join(f"{k} {round(100 * v / total)}%" for k, v in langs.items())
        lines.append(f"Languages by volume across top repos: {pct}")

    anchors = c.get("anchor_contributions") or {}
    if anchors:
        meta = c.get("anchor_meta") or {}
        lines.append("\nContributions to tracked projects (the project's own facts are given, "
                     "so you can judge what a contribution to it demonstrates):")
        for repo, n in sorted(anchors.items(), key=lambda kv: kv[1], reverse=True):
            m = meta.get(repo) or {}
            langs = m.get("language_breakdown") or {}
            lang_str = ", ".join(f"{k} {v}%" for k, v in langs.items())
            head = f"  - {repo}: {n} commits by this person"
            if m.get("stars"):
                head += f" | project has {m['stars']:,} stars"
            lines.append(head)
            if lang_str:
                lines.append(f"    project is written in: {lang_str}")
            if m.get("description"):
                lines.append(f"    project description: {m['description']}")
            if m.get("topics"):
                lines.append(f"    project topics: {', '.join(m['topics'])}")

    repos = c.get("repos") or []
    if repos:
        lines.append("\nTheir own repositories (most significant first):")
        for r in repos:
            topics = f" | topics: {', '.join(r['topics'])}" if r.get("topics") else ""
            desc = r.get("description") or "no description"
            lines.append(
                f"  - {r['name']} [{r.get('language') or 'n/a'}, {r.get('stars', 0)} stars,"
                f" last push {r.get('pushed_at') or 'unknown'}]{topics}\n    {desc}"
            )

    readme = (c.get("top_repo_readme") or "").strip()
    if readme:
        lines.append(f"\nREADME excerpt from their top repository:\n{readme}")

    return "\n".join(lines)


def _parsed_result(msg) -> dict:
    """Pull the validated object out of a structured-output response.

    Only trust the parsed output when the model finished normally. A refusal or a
    response cut off at max_tokens can leave output that does not match the schema.
    """
    if msg.stop_reason not in (None, "end_turn", "stop_sequence"):
        raise RuntimeError(
            f"Model did not finish normally (stop_reason={msg.stop_reason}). "
            "If this is max_tokens, raise max_tokens for this call."
        )
    parsed = msg.parsed_output
    if parsed is None:
        raise RuntimeError("Model returned no structured output.")
    return parsed.model_dump()


def _call_with_retry(client, *, retries: int = 5, **kwargs):
    last = None
    for attempt in range(retries + 1):
        try:
            return client.messages.parse(**kwargs)
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            status = getattr(e, "status_code", None)
            if isinstance(e, anthropic.APIStatusError) and status is not None and status < 429:
                raise
            last = e
            if attempt >= retries:
                break
            wait = min(2 ** attempt * 2, 45) + random.uniform(0, 1.5)
            print(f"    API retry in {wait:.0f}s ({type(e).__name__})", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise last  # type: ignore[misc]


# ------------------------------------------------------------ job description

def parse_job_description(client, jd_text: str, model: str = DEFAULT_MODEL) -> dict:
    """Turn free-text JD into checkable requirements. Works for any role."""
    msg = _call_with_retry(
        client,
        model=model,
        max_tokens=2000,
        system="Extract hiring requirements precisely. Split compound requirements "
               "into separate, independently checkable statements.",
        output_format=Requirements,
        messages=[{"role": "user", "content": f"JOB DESCRIPTION:\n\n{jd_text}"}],
    )
    out = _parsed_result(msg)
    if not out.get("must_haves"):
        raise RuntimeError("No must-haves found in the job description. Add a must-have section.")
    return out


# ------------------------------------------------------------------- scoring

def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).strip()


def _align_findings(findings: list[dict], expected: list[str]) -> tuple[list[dict | None], list[str]]:
    """Line each returned finding up with the requirement it was meant to answer.

    The prompt asks the model to copy each requirement verbatim and keep the
    order, but models paraphrase. Without this, a reworded requirement silently
    counts as "unknown" and a strong candidate drops into the skip pile. Smaller
    models paraphrase more, so this is what makes a cheap first pass trustworthy.

    Tried in order: exact text, then word overlap, then position.
    """
    aligned: list[dict | None] = [None] * len(expected)
    used: set[int] = set()
    notes: list[str] = []

    norm_expected = [_normalize(r) for r in expected]
    norm_found = [_normalize(f.get("requirement", "")) for f in findings]

    for i, ne in enumerate(norm_expected):
        for j, nf in enumerate(norm_found):
            if j not in used and nf == ne:
                aligned[i], _ = findings[j], used.add(j)
                break

    for i, ne in enumerate(norm_expected):
        if aligned[i] is not None:
            continue
        want = set(ne.split())
        best_j, best_score = None, 0.0
        for j, nf in enumerate(norm_found):
            if j in used:
                continue
            got = set(nf.split())
            if not want or not got:
                continue
            overlap = len(want & got) / len(want | got)
            if overlap > best_score:
                best_j, best_score = j, overlap
        if best_j is not None and best_score >= 0.5:
            aligned[i] = findings[best_j]
            used.add(best_j)
            notes.append(f"matched reworded requirement by similarity: {expected[i][:60]!r}")

    # Positional fallback, but only where the finding still shares vocabulary
    # with the requirement. A finding with no lexical relationship to it is a
    # malfunctioning response, and crediting it would put a false "verified" in
    # front of a hiring manager. Leaving it unmatched yields "unverifiable",
    # which prompts a question instead - the safer error for this tool.
    POSITIONAL_FLOOR = 0.2
    for i in range(len(expected)):
        if aligned[i] is not None or i >= len(findings) or i in used:
            continue
        want, got = set(norm_expected[i].split()), set(norm_found[i].split())
        overlap = len(want & got) / len(want | got) if want and got else 0.0
        if overlap >= POSITIONAL_FLOOR:
            aligned[i] = findings[i]
            used.add(i)
            notes.append(f"matched requirement by position: {expected[i][:60]!r}")
        else:
            notes.append(
                f"discarded a finding that did not correspond to any requirement "
                f"({(findings[i].get('requirement') or '')[:40]!r}); "
                f"{expected[i][:40]!r} counted as unverifiable"
            )

    missing = sum(1 for a in aligned if a is None)
    if missing:
        notes.append(f"{missing} requirement(s) had no finding at all; counted as unverifiable")
    return aligned, notes


def compute_score(assessment: dict, rubric: dict) -> dict:
    """Deterministic score and tier from the per-requirement findings.

    The tier is decided by must-haves alone. The 1-10 score is then placed
    inside that tier's band, so the number and the label can never disagree -
    sorting the spreadsheet by score gives the same order as sorting by tier.
    Nice-to-haves move a candidate within their band; they never move the tier.
    """
    all_notes: list[str] = []

    def ratio(findings: list[dict], expected: list[str]) -> tuple[float, int, int, int]:
        if not expected:
            return 0.0, 0, 0, 0
        aligned, notes = _align_findings(findings, expected)
        all_notes.extend(notes)
        total, verified, partial, unknown = 0.0, 0, 0, 0
        for f in aligned:
            status = (f or {}).get("status", "unknown")
            if status not in STATUS_WEIGHT:
                status = "unknown"
            total += STATUS_WEIGHT[status]
            verified += status == "verified"
            partial += status == "partial"
            unknown += status == "unknown"
        return total / len(expected), verified, partial, unknown

    must_ratio, must_verified, must_partial, must_unknown = ratio(
        assessment.get("must_have_findings", []), rubric["must_haves"]
    )
    has_nice = bool(rubric.get("nice_to_haves"))
    nice_ratio, nice_verified, _, _ = ratio(
        assessment.get("nice_to_have_findings", []), rubric.get("nice_to_haves", [])
    )

    # Tier bands: (lower bound on must_ratio, score floor, score ceiling)
    if must_ratio >= 0.75:
        tier, lo, floor_, ceil_ = "strong_yes", 0.75, 8, 10
    elif must_ratio >= 0.40:
        tier, lo, floor_, ceil_ = "maybe", 0.40, 4, 7
    else:
        tier, lo, floor_, ceil_ = "skip", 0.0, 1, 3

    hi = {"strong_yes": 1.0, "maybe": 0.75, "skip": 0.40}[tier]
    within = (must_ratio - lo) / (hi - lo) if hi > lo else 1.0
    if has_nice:
        within = 0.8 * within + 0.2 * nice_ratio
    within = min(1.0, max(0.0, within))

    # Explicit half-up rounding: Python's round() is banker's rounding, which
    # would make a .5 boundary score tip in a direction nobody expects.
    fit_score = floor_ + int((ceil_ - floor_) * within + 0.5)

    return {
        "fit_score": fit_score,
        "tier": tier,
        "must_have_ratio": round(must_ratio, 3),
        "nice_to_have_ratio": round(nice_ratio, 3) if has_nice else None,
        "must_haves_verified": f"{must_verified}/{len(rubric['must_haves'])}",
        "nice_to_haves_verified": (
            f"{nice_verified}/{len(rubric['nice_to_haves'])}" if has_nice else ""
        ),
        "must_haves_partial": must_partial,
        "must_haves_unverifiable": must_unknown,
        "scoring_notes": all_notes,
    }


def score_candidate(client, candidate: dict, rubric: dict, jd_text: str,
                    model: str = DEFAULT_MODEL) -> dict:
    must = "\n".join(f"{i}. {r}" for i, r in enumerate(rubric["must_haves"], 1))
    nice = "\n".join(f"{i}. {r}" for i, r in enumerate(rubric.get("nice_to_haves", []), 1)) or "(none)"

    prompt = (
        f"ROLE: {rubric.get('role_title', 'the role')}\n\n"
        f"MUST-HAVE REQUIREMENTS (return one finding each, in this order):\n{must}\n\n"
        f"NICE-TO-HAVE REQUIREMENTS (return one finding each, in this order):\n{nice}\n\n"
        f"FULL JOB DESCRIPTION (for context):\n{jd_text}\n\n"
        f"--- CANDIDATE'S PUBLIC GITHUB PROFILE ---\n{candidate_brief(candidate)}\n"
        f"--- END OF PROFILE ---\n\n"
        "Assess this candidate. Copy each requirement verbatim into its finding."
    )

    msg = _call_with_retry(
        client,
        model=model,
        max_tokens=3000,
        system=SYSTEM_PROMPT,
        output_format=Assessment,
        messages=[{"role": "user", "content": prompt}],
    )
    assessment = _parsed_result(msg)
    assessment.update(compute_score(assessment, rubric))
    usage = getattr(msg, "usage", None)
    if usage:
        assessment["_tokens"] = {
            "input": getattr(usage, "input_tokens", 0),
            "output": getattr(usage, "output_tokens", 0),
        }
    return assessment


# ---------------------------------------------------------------- mock engine

def mock_score(candidate: dict, rubric: dict) -> dict:
    """Keyword-matching stand-in so the pipeline can be demoed without API calls."""
    haystack = json.dumps(candidate).lower()

    def judge(reqs: list[str]) -> list[dict]:
        findings = []
        for req in reqs:
            words = [w for w in re.findall(r"[a-z+#./]{3,}", req.lower())
                     if w not in {"and", "the", "for", "with", "experience", "work", "hands",
                                  "production", "built", "building", "track", "record", "open",
                                  "located", "area", "maintaining", "tooling", "apis"}]
            hits = [w for w in words if w in haystack]
            if len(hits) >= 2:
                status, ev = "verified", f"profile mentions {', '.join(hits[:3])}"
            elif hits:
                status, ev = "partial", f"profile mentions {hits[0]} but not the rest"
            else:
                status, ev = "unknown", "not visible in public GitHub activity"
            findings.append({"requirement": req, "status": status, "evidence": f"[MOCK] {ev}"})
        return findings

    assessment = {
        "must_have_findings": judge(rubric["must_haves"]),
        "nice_to_have_findings": judge(rubric.get("nice_to_haves", [])),
        "summary": f"[MOCK] Synthetic assessment for {candidate.get('username')}.",
        "outreach_hook": f"[MOCK] Noticed your work on {(candidate.get('repos') or [{'name': 'your repos'}])[0]['name']}.",
        "questions_to_ask": ["[MOCK] What was your role on that project?"],
    }
    assessment.update(compute_score(assessment, rubric))
    return assessment


# ------------------------------------------------------------- batch runner

def run_batch(candidates: list[dict], rubric: dict, jd_text: str, *,
              model: str = DEFAULT_MODEL, workers: int = 4, mock: bool = False,
              checkpoint_path: str | None = None,
              failure_path: str | None = None) -> tuple[list[dict], list[dict]]:
    """Score everyone, resuming from a checkpoint and never losing a failure."""
    done: dict[str, dict] = {}
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done[rec["username"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
        if done:
            print(f"Resuming: {len(done)} candidates already scored.", flush=True)

    todo = [c for c in candidates if c.get("username") not in done]
    results = list(done.values())
    failures: list[dict] = []
    lock = threading.Lock()
    client = None if mock else anthropic.Anthropic()
    total = len(todo)

    def work(idx_c: tuple[int, dict]) -> None:
        i, c = idx_c
        username = c.get("username", "unknown")
        try:
            a = mock_score(c, rubric) if mock else score_candidate(client, c, rubric, jd_text, model)
            record = {**c, **a}
            with lock:
                results.append(record)
                if checkpoint_path:
                    with open(checkpoint_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                print(f"[{i}/{total}] {username}: {a['fit_score']}/10 {a['tier']} "
                      f"(must-haves {a['must_haves_verified']})", flush=True)
        except Exception as e:  # noqa: BLE001 - one bad profile must not stop the run
            with lock:
                failures.append({"username": username, "error": f"{type(e).__name__}: {e}"})
                if failure_path:
                    with open(failure_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"username": username, "error": str(e)}) + "\n")
                print(f"[{i}/{total}] {username}: FAILED - {e}", file=sys.stderr, flush=True)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(as_completed(pool.submit(work, (i, c)) for i, c in enumerate(todo, 1)))

    results.sort(key=lambda r: (r.get("must_have_ratio", 0), r.get("fit_score", 0),
                                r.get("total_stars", 0)), reverse=True)
    return results, failures
