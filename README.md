# GitHub Talent Screener

A sourcing and screening workflow for technical roles. It finds engineers on GitHub
based on what they have actually built, checks each one against a job description,
and hands back a ranked shortlist with the evidence attached.

I'm a technical recruiter, not an engineer. I built this because the slow part of
sourcing a hard role isn't finding profiles, it's reading them. For a role like
"inference engineer," a GitHub bio tells you almost nothing. The signal is in the
repos, the commit history, and the projects someone contributes to. That takes a
long time to read by hand, and it's the part a model is genuinely good at.

## What problem it solves

Boolean search gets you a list. It doesn't tell you which twelve of those two hundred
people have actually shipped the thing you're hiring for. This reads the public work
and sorts them, so I spend my time on outreach instead of tab-by-tab triage.

## How it works

**Step 1 - find people and pull their real work.**
Two sources, used together. The higher-signal one is contributions to projects that
prove the skill: for an inference role, people who have committed to vLLM, llama.cpp,
or TensorRT-LLM. The second is GitHub profile search, for people those projects miss.
Each profile is then enriched with repo descriptions, topics, language breakdown, and
a README excerpt. That enrichment is the whole point. A bio and a list of repo names
isn't enough to judge anything.

**Step 2 - screen against the job description.**
Claude reads each profile and reports, for every requirement, whether the public
evidence verifies it, partially supports it, or leaves it unknown, with the specific
repo or phrase that backs each call. The score and tier are then calculated in plain
arithmetic from those findings.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env          # add your Anthropic and GitHub keys
cp search.example.yaml search.yaml

# See the output format without spending anything:
python screen_candidates.py --mock --candidates sample_data/candidates.sample.json

# A real run:
# 1. edit job_description.md and search.yaml
python find_candidates.py
python screen_candidates.py
```

Start a real run with `--limit 5` to sanity check the output before paying for a
full list.

## What you get

An example of the real output, generated from the synthetic profiles in this repo,
is at [`sample_data/example_output/shortlist.md`](sample_data/example_output/shortlist.md).

Three files in `outputs/`:

- `shortlist.md` - read this first. Strong yes and maybe candidates, each with the
  evidence that was verified, the evidence that was only partial, the gaps worth
  asking about, and a suggested opening line.
- `shortlist.csv` - the same thing as a spreadsheet, for an ATS or a tracker.
- `full_results.json` - every finding, for auditing a score you disagree with.

## Two decisions that matter

**"Unknown" is not "no."** A GitHub profile is an incomplete record of a career.
Plenty of strong engineers do their best work behind a company firewall. When a
requirement isn't visible, the tool marks it unverifiable and turns it into a
screening question, rather than scoring the person down for it. This is the
difference between a tool that finds people and a tool that quietly filters out
anyone who doesn't perform their work in public.

**The model doesn't pick the number.** Asking a model for "a score out of 10" gives
you a different answer on a different day. Here the model only does the part it's
good at, which is reading evidence and judging whether it supports a claim. The score
and the tier come from arithmetic over those judgements, so the same evidence always
gives the same score, and I can trace any ranking back to a specific repo.

Tiers are set by must-haves alone, and the 1-10 score is placed inside the tier's
band, so sorting the spreadsheet by score never scrambles the tiers.

## How I use it in an actual search

The output is a reading order, not a decision. What I do with it:

1. Read the `maybe` tier first, not the `strong_yes` tier. Strong yes candidates are
   usually obvious and already being contacted by everyone. The interesting pile is
   people with one strong verified signal and several unknowns, which often means a
   specialist who doesn't maintain a public portfolio.
2. Check the `gaps_to_probe` column before writing to anyone. Those become the first
   two questions on the screen, so the call opens on something real.
3. Throw out the suggested opening line about half the time. It's accurate, but it's
   a starting point for a message, not the message.
4. Re-run it after the hiring manager's first round of feedback. The requirements in
   a JD are rarely what the manager actually weights, and editing
   `job_description.md` and re-running takes a minute.

## What it deliberately doesn't do

It does not collect email addresses, and it strips them if the API returns them.
GitHub's terms prohibit using information from their service to send unsolicited
recruiting messages. The right use of this is to find and understand people, then
reach out through an opt-in channel like LinkedIn.

It also doesn't look at anything about a person other than their public technical
work. The system prompt instructs the model to ignore any protected characteristic
it encounters and to judge only against the stated requirements.

## Cost and which model to use

Token usage is the same whichever model you pick. The prompt and the response
schema decide it, not the model. What changes is the price per token.

Measured over two real runs, this costs about 2,680 input and 1,200 output tokens
per candidate, which works out as:

| Model | 100 candidates | 500 candidates |
|---|---|---|
| Haiku 5.5 | $0.09 | $0.43 |
| Sonnet 5.5 (default) | $1.74 | $8.68 |
| Opus 5 | $4.34 | $21.70 |

These are measured, not estimated. Sonnet 5.5 is the default: it handles the
inferential step this screener needs, at a price where re-running a search after
hiring manager feedback is not a decision.

Haiku can run the same screener, because the model is only classifying evidence
rather than picking a score. It leans on "partial" and "unknown" where a larger
model commits to "verified," which pushes borderline people down a tier. On a long
list that is a reasonable trade for a first pass:

```bash
python screen_candidates.py --model claude-haiku-5-5 --workers 8
python screen_candidates.py --rescreen-top 25 --model claude-sonnet-5-5
```

The second pass reads the first pass's ranking, re-screens only those candidates
against the identical rubric, and writes to `outputs/pass2/` so the first pass is
kept. Screening 500 people this way costs well under a dollar.

Progress is checkpointed to `checkpoint.jsonl` after each candidate, so an
interrupted run resumes instead of re-paying. Candidates that error out are written
to `failed.jsonl` rather than disappearing.

## Limitations

- Repo stars measure popularity, not engineering quality. The tool reports them;
  it doesn't weight them.
- Anyone whose work is entirely private is invisible to this. That's a sourcing
  channel, not a complete picture of a market.
- Self-reported location and company fields on GitHub are often stale.
- Contribution counts from the GitHub API are commit counts, which don't reflect
  the size or difficulty of what was contributed.

## Tests

```bash
python tests/test_scoring.py
```

Twelve checks on the scoring logic, no test framework required. They cover the
failures that would produce a plausible-looking but wrong shortlist: a score that
contradicts its tier, a paraphrased requirement silently dropping a candidate into
the skip pile, an invented requirement inflating a score, and contact details
reaching the prompt.

## Configuration

`search.yaml` controls who gets found. `job_description.md` controls what they're
measured against. Both are plain text, and changing the role means editing those two
files, not the code.

## License

MIT
