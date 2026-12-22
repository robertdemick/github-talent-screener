"""Output writers: the ranked spreadsheet, the full JSON record, and a shortlist."""
from __future__ import annotations

import csv
import json
import os

CSV_COLUMNS = [
    "rank", "tier", "fit_score", "must_haves_verified", "must_haves_partial",
    "username", "name",
    "location", "company", "followers", "total_stars", "latest_push",
    "profile_url", "summary", "verified_evidence", "gaps_to_probe",
    "partial_evidence", "outreach_hook", "questions_to_ask", "top_repos",
    "tracked_project_contributions",
    "scoring_notes",
]

TIER_ORDER = {"strong_yes": 0, "maybe": 1, "skip": 2}
TIER_LABEL = {"strong_yes": "Strong yes", "maybe": "Maybe", "skip": "Skip"}


def _findings(record: dict, status: str) -> list[str]:
    out = []
    for key in ("must_have_findings", "nice_to_have_findings"):
        for f in record.get(key) or []:
            if f.get("status") == status:
                out.append(f"{f.get('requirement')} -- {f.get('evidence')}")
    return out


def to_row(record: dict, rank: int) -> dict:
    repos = record.get("repos") or []
    anchors = record.get("anchor_contributions") or {}
    return {
        "rank": rank,
        "tier": TIER_LABEL.get(record.get("tier", ""), record.get("tier", "")),
        "fit_score": record.get("fit_score"),
        "must_haves_verified": record.get("must_haves_verified"),
        "must_haves_partial": record.get("must_haves_partial", 0),
        "username": record.get("username"),
        "name": record.get("name") or "",
        "location": record.get("location") or "",
        "company": record.get("company") or "",
        "followers": record.get("followers", 0),
        "total_stars": record.get("total_stars", 0),
        "latest_push": record.get("latest_push") or "",
        "profile_url": record.get("profile_url") or f"https://github.com/{record.get('username')}",
        "summary": record.get("summary") or "",
        "verified_evidence": " | ".join(_findings(record, "verified")),
        "partial_evidence": " | ".join(_findings(record, "partial")),
        "gaps_to_probe": " | ".join(_findings(record, "unknown")),
        "outreach_hook": record.get("outreach_hook") or "",
        "questions_to_ask": " | ".join(record.get("questions_to_ask") or []),
        "top_repos": " | ".join(
            f"{r['name']} ({r.get('stars', 0)}*)" for r in repos[:5]
        ),
        "tracked_project_contributions": ", ".join(anchors.keys()),
        "scoring_notes": " | ".join(record.get("scoring_notes") or []),
    }


def write_outputs(results: list[dict], failures: list[dict], outdir: str,
                  rubric: dict | None = None) -> dict[str, str]:
    os.makedirs(outdir, exist_ok=True)
    paths = {}

    csv_path = os.path.join(outdir, "shortlist.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for i, rec in enumerate(results, 1):
            w.writerow(to_row(rec, i))
    paths["csv"] = csv_path

    json_path = os.path.join(outdir, "full_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"rubric": rubric, "results": results, "failures": failures}, f, indent=2)
    paths["json"] = json_path

    md_path = os.path.join(outdir, "shortlist.md")
    strong = [r for r in results if r.get("tier") == "strong_yes"]
    maybe = [r for r in results if r.get("tier") == "maybe"]
    skipped = [r for r in results if r.get("tier") == "skip"]

    with open(md_path, "w", encoding="utf-8") as f:
        title = (rubric or {}).get("role_title", "Open role")
        f.write(f"# Shortlist: {title}\n\n")
        f.write(f"{len(results)} profiles screened. "
                f"{len(strong)} strong yes, {len(maybe)} maybe, {len(skipped)} skip.\n\n")
        if rubric:
            f.write("## What was checked\n\n**Must-haves**\n")
            for r in rubric.get("must_haves", []):
                f.write(f"- {r}\n")
            if rubric.get("nice_to_haves"):
                f.write("\n**Nice-to-haves**\n")
                for r in rubric["nice_to_haves"]:
                    f.write(f"- {r}\n")
            f.write("\n")

        for label, group in (("Strong yes", strong), ("Maybe", maybe)):
            if not group:
                continue
            f.write(f"## {label}\n\n")
            for rec in group:
                f.write(f"### {rec.get('name') or rec.get('username')} "
                        f"([@{rec.get('username')}]({rec.get('profile_url')}))\n\n")
                partial_n = rec.get("must_haves_partial", 0)
                breakdown = f"must-haves verified {rec.get('must_haves_verified')}"
                if partial_n:
                    breakdown += f", {partial_n} partial"
                f.write(f"**{rec.get('fit_score')}/10** | {breakdown} | "
                        f"{rec.get('location') or 'location not listed'}\n\n")
                f.write(f"{rec.get('summary')}\n\n")
                verified = _findings(rec, "verified")
                if verified:
                    f.write("**Evidence**\n")
                    for v in verified:
                        f.write(f"- {v}\n")
                    f.write("\n")
                partial = _findings(rec, "partial")
                if partial:
                    f.write("**Partial evidence (adjacent, not conclusive)**\n")
                    for pv in partial:
                        f.write(f"- {pv}\n")
                    f.write("\n")
                gaps = _findings(rec, "unknown")
                if gaps:
                    f.write("**Not verifiable from GitHub (ask, don't assume)**\n")
                    for g in gaps:
                        f.write(f"- {g}\n")
                    f.write("\n")
                if rec.get("outreach_hook"):
                    f.write(f"**Opening line:** {rec['outreach_hook']}\n\n")
                if rec.get("questions_to_ask"):
                    f.write("**Screening questions**\n")
                    for q in rec["questions_to_ask"]:
                        f.write(f"- {q}\n")
                    f.write("\n")
                if rec.get("scoring_notes"):
                    f.write("<sub>Scoring notes: "
                            + "; ".join(rec["scoring_notes"]) + "</sub>\n\n")
                f.write("---\n\n")

        if failures:
            f.write(f"## Could not be screened ({len(failures)})\n\n")
            for fail in failures:
                f.write(f"- {fail['username']}: {fail['error']}\n")
    paths["md"] = md_path

    return paths
