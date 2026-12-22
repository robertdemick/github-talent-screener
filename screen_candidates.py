#!/usr/bin/env python3
"""Step 2 - screen candidates against the job description using Claude.

    python screen_candidates.py
    python screen_candidates.py --mock            # no API calls, uses sample data
    python screen_candidates.py --model claude-haiku-5-5 --workers 8

Writes outputs/shortlist.csv, outputs/shortlist.md and outputs/full_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import anthropic

from screener.env import load_env
from screener.report import write_outputs
from screener.score import DEFAULT_MODEL, parse_job_description, run_batch


def _rubric_from_markdown(jd_text: str) -> dict:
    """Mock-mode rubric: read bullets under 'must-have' / 'nice-to-have' headings."""
    role_title = "Role"
    sections: dict[str, list[str]] = {"must": [], "nice": []}
    current = None
    for line in jd_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().lower()
            if "must" in heading or "required" in heading:
                current = "must"
            elif "nice" in heading or "preferred" in heading or "bonus" in heading:
                current = "nice"
            else:
                current = None
                if role_title == "Role":
                    role_title = stripped.lstrip("#").strip()
        elif stripped.startswith(("-", "*")) and current:
            sections[current].append(stripped.lstrip("-*").strip())
    return {
        "role_title": role_title,
        "must_haves": sections["must"] or ["Unspecified requirement"],
        "nice_to_haves": sections["nice"],
    }


def main() -> int:
    load_env()
    p = argparse.ArgumentParser(description="Screen GitHub candidates against a job description.")
    p.add_argument("--candidates", default="outputs/candidates.json")
    p.add_argument("--jd", default="job_description.md")
    p.add_argument("--outdir", default="outputs")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Screen only the first N candidates.")
    p.add_argument("--mock", action="store_true",
                   help="Run without API calls, for testing or demos.")
    p.add_argument("--rescreen-top", type=int, default=None, metavar="N",
                   help="Re-screen only the top N from a previous run's results. "
                        "Use after a cheap first pass: --rescreen-top 25 --model claude-sonnet-5-5")
    p.add_argument("--prior-results", default=None,
                   help="Results file --rescreen-top reads. Defaults to <outdir>/full_results.json.")
    p.add_argument("--fresh", action="store_true",
                   help="Ignore the checkpoint and re-screen everyone.")
    args = p.parse_args()

    if not os.path.exists(args.jd):
        print(f"No job description at {args.jd}.", file=sys.stderr)
        return 1
    if not os.path.exists(args.candidates):
        print(f"No candidates at {args.candidates}. Run find_candidates.py first, "
              f"or pass --candidates sample_data/candidates.sample.json", file=sys.stderr)
        return 1
    if not args.mock and not os.getenv("ANTHROPIC_API_KEY"):
        print("No ANTHROPIC_API_KEY. Put it in .env, or run with --mock to test the pipeline.",
              file=sys.stderr)
        return 1

    jd_text = open(args.jd, encoding="utf-8").read().strip()
    candidates = json.load(open(args.candidates, encoding="utf-8"))
    prior_rubric = None

    if args.rescreen_top:
        prior = args.prior_results or os.path.join(args.outdir, "full_results.json")
        if not os.path.exists(prior):
            print(f"--rescreen-top needs a previous run. No results at {prior}.", file=sys.stderr)
            return 1
        prior_blob = json.load(open(prior, encoding="utf-8"))
        ranked = prior_blob.get("results", [])
        prior_rubric = prior_blob.get("rubric")
        keep = [r.get("username") for r in ranked[:args.rescreen_top]]
        by_name = {c.get("username"): c for c in candidates}
        candidates = [by_name[u] for u in keep if u in by_name]
        print(f"Re-screening the top {len(candidates)} from {prior} with {args.model}.")
        # A second pass must not inherit the first pass's scores.
        args.fresh = True
        if args.outdir == "outputs":
            args.outdir = os.path.join("outputs", "pass2")
            print(f"Writing this pass to {args.outdir} so the first pass is kept.")

    if args.limit:
        candidates = candidates[:args.limit]
    if not candidates:
        print("No candidates to screen.", file=sys.stderr)
        return 1

    os.makedirs(args.outdir, exist_ok=True)
    rubric_path = os.path.join(args.outdir, "rubric.json")
    checkpoint = os.path.join(args.outdir, "checkpoint.jsonl")
    failures_log = os.path.join(args.outdir, "failed.jsonl")

    if args.fresh:
        for path in (checkpoint, failures_log):
            if os.path.exists(path):
                os.remove(path)

    # Requirements are parsed once and cached, so every candidate is judged
    # against exactly the same rubric.
    if prior_rubric:
        # Both passes must score against identical requirements, or their
        # results cannot be compared.
        rubric = prior_rubric
        json.dump(rubric, open(rubric_path, "w", encoding="utf-8"), indent=2)
        print(f"Reusing the first pass's rubric: {rubric['role_title']}")
    elif os.path.exists(rubric_path) and not args.fresh:
        rubric = json.load(open(rubric_path, encoding="utf-8"))
        print(f"Using cached rubric: {rubric['role_title']}")
    elif args.mock:
        rubric = _rubric_from_markdown(jd_text)
        json.dump(rubric, open(rubric_path, "w", encoding="utf-8"), indent=2)
        print("Mock mode: requirements read from the markdown headings, not parsed by Claude.")
    else:
        print("Reading the job description...")
        rubric = parse_job_description(anthropic.Anthropic(), jd_text, args.model)
        json.dump(rubric, open(rubric_path, "w", encoding="utf-8"), indent=2)
        print(f"Role: {rubric['role_title']}")

    print(f"  {len(rubric['must_haves'])} must-haves, "
          f"{len(rubric.get('nice_to_haves', []))} nice-to-haves")
    for r in rubric["must_haves"]:
        print(f"   - {r}")
    print()

    results, failures = run_batch(
        candidates, rubric, jd_text,
        model=args.model, workers=args.workers, mock=args.mock,
        checkpoint_path=checkpoint, failure_path=failures_log,
    )

    paths = write_outputs(results, failures, args.outdir, rubric)

    strong = sum(1 for r in results if r.get("tier") == "strong_yes")
    maybe = sum(1 for r in results if r.get("tier") == "maybe")
    tokens_in = sum((r.get("_tokens") or {}).get("input", 0) for r in results)
    tokens_out = sum((r.get("_tokens") or {}).get("output", 0) for r in results)

    print(f"\n{len(results)} screened: {strong} strong yes, {maybe} maybe, "
          f"{len(results) - strong - maybe} skip. {len(failures)} failed.")
    if tokens_in:
        print(f"Tokens used: {tokens_in:,} in / {tokens_out:,} out")
    print(f"\nOpen first: {paths['md']}")
    print(f"Spreadsheet: {paths['csv']}")
    print(f"Full detail: {paths['json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
