#!/usr/bin/env python3
"""Tests for the scoring logic.

Run with:  python tests/test_scoring.py

No test framework needed. These cover the parts where a quiet failure would
produce a plausible-looking but wrong shortlist, which is the dangerous kind
of bug in a tool like this.
"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from screener.score import compute_score, _align_findings, candidate_brief  # noqa: E402

RUBRIC = {
    "must_haves": [
        "Production Rust or C++ experience for low-latency serving",
        "Hands-on LLM inference optimization: quantization, batching, KV cache, or GPU kernels",
        "Track record building or maintaining open-source tooling or production APIs",
    ],
    "nice_to_haves": ["CUDA or Triton experience", "Located in the Bay Area"],
}
BANDS = {"strong_yes": (8, 10), "maybe": (4, 7), "skip": (1, 3)}

results = []


def check(name, condition):
    results.append((name, bool(condition)))


def findings(reqs, statuses):
    return [{"requirement": r, "status": s, "evidence": "x"} for r, s in zip(reqs, statuses)]


def score(must_statuses, nice_statuses):
    return compute_score({
        "must_have_findings": findings(RUBRIC["must_haves"], must_statuses),
        "nice_to_have_findings": findings(RUBRIC["nice_to_haves"], nice_statuses),
    }, RUBRIC)


# --- the score must never contradict the tier -------------------------------
# A recruiter sorts the spreadsheet by score. If a "maybe" could outscore a
# "strong yes", that sort silently reorders the shortlist wrongly.
LADDER = [
    ("all verified",   ["verified"] * 3,                    ["verified"] * 2),
    ("must all",       ["verified"] * 3,                    ["unknown"] * 2),
    ("2 verified 1 partial", ["verified", "verified", "partial"], ["unknown"] * 2),
    ("2 of 3",         ["verified", "verified", "unknown"],  ["verified"] * 2),
    ("all partial",    ["partial"] * 3,                      ["partial"] * 2),
    ("1 of 3",         ["verified", "unknown", "unknown"],   ["unknown"] * 2),
    ("nothing visible", ["unknown"] * 3,                     ["unknown"] * 2),
]
ladder = [score(m, n) for _, m, n in LADDER]
check("score always sits inside its tier band",
      all(BANDS[r["tier"]][0] <= r["fit_score"] <= BANDS[r["tier"]][1] for r in ladder))
check("stronger evidence never scores lower",
      all(ladder[i]["fit_score"] >= ladder[i + 1]["fit_score"] for i in range(len(ladder) - 1)))

# --- the same evidence must always give the same score ----------------------
a = {"must_have_findings": findings(RUBRIC["must_haves"], ["verified", "partial", "unknown"]),
     "nice_to_have_findings": findings(RUBRIC["nice_to_haves"], ["verified", "unknown"])}
baseline = compute_score(a, RUBRIC)
check("findings order does not change the score", all(
    compute_score({"must_have_findings": random.sample(a["must_have_findings"], 3),
                   "nice_to_have_findings": random.sample(a["nice_to_have_findings"], 2)},
                  RUBRIC) == baseline
    for _ in range(10)))

# --- requirement alignment --------------------------------------------------
# Models paraphrase requirements instead of copying them. Without recovery,
# every finding is dropped and a 3/3 candidate lands in the skip pile.
paraphrased = compute_score({"must_have_findings": [
    {"requirement": "Production Rust or C++ for low-latency serving", "status": "verified", "evidence": "x"},
    {"requirement": "LLM inference optimization (quantization, batching, KV cache, GPU kernels)", "status": "verified", "evidence": "x"},
    {"requirement": "Open-source tooling or production API track record", "status": "verified", "evidence": "x"},
], "nice_to_have_findings": []}, RUBRIC)
check("paraphrased requirements are recovered",
      paraphrased["must_haves_verified"] == "3/3" and paraphrased["tier"] == "strong_yes")

numbered = compute_score({"must_have_findings": [
    {"requirement": f"{i}. {r}", "status": "verified", "evidence": "x"}
    for i, r in enumerate(RUBRIC["must_haves"], 1)
], "nice_to_have_findings": []}, RUBRIC)
check("numbered prefixes are tolerated", numbered["must_haves_verified"] == "3/3")

# Heavily reworded but still recognisable: position should rescue it.
aligned, notes = _align_findings(
    [{"requirement": "Rust in production, serving traffic", "status": "verified", "evidence": "x"}],
    RUBRIC["must_haves"])
check("a heavily reworded requirement is rescued by position",
      aligned[0] is not None and any("by position" in n for n in notes))

# Unrelated to every requirement: discarded rather than credited.
aligned, notes = _align_findings(
    [{"requirement": "banana", "status": "verified", "evidence": "x"}],
    RUBRIC["must_haves"])
check("a finding unrelated to any requirement is discarded, not credited",
      aligned[0] is None and any("discarded" in n for n in notes))

# --- failure modes must fail safe, not silently -----------------------------
missing = compute_score({"must_have_findings": findings(RUBRIC["must_haves"][:1], ["verified"]),
                         "nice_to_have_findings": []}, RUBRIC)
check("absent findings count as unverifiable, not as passes",
      missing["must_haves_unverifiable"] == 2)

invalid = compute_score({"must_have_findings": findings(RUBRIC["must_haves"], ["yes", "yep", "sure"]),
                         "nice_to_have_findings": []}, RUBRIC)
check("an unrecognised status is treated as unknown", invalid["tier"] == "skip")

invented = compute_score({"must_have_findings": [
    {"requirement": "A requirement nobody asked for", "status": "verified", "evidence": "x"}],
    "nice_to_have_findings": []}, {"must_haves": ["Real requirement"], "nice_to_haves": []})
check("a single invented requirement cannot inflate a score",
      invented["fit_score"] == 1)

check("partial findings are counted and reported",
      score(["verified", "verified", "partial"], ["unknown"] * 2)["must_haves_partial"] == 1)

# --- the model must never see personal contact details ----------------------
brief = candidate_brief({"username": "u", "email": "leak@example.com", "repos": [],
                         "languages": {}, "anchor_contributions": {}})
check("contact details never reach the prompt", "leak@example.com" not in brief)

# --- report ------------------------------------------------------------------
for name, ok in results:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} passed")
sys.exit(1 if failed else 0)
