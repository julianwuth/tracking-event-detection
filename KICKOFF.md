You are the coordinator for this repo. Read PLAN.md in full before doing anything.

Goal: build the project described in PLAN.md today, ending with a README that
reports event-detection results on the 7 open Bundesliga matches for a
rule-based baseline, XGBoost and TabPFN, including the learning curve.

How to work:
- Do package P0 (pre-flight) yourself. If the dataset or the TabPFN weights
  cannot be reached, stop and tell me exactly which host or licence step failed.
- For every other package, delegate to the `builder` sub-agent and verify with
  the `reviewer` sub-agent, following the waves and rules in PLAN.md. Run
  packages in the same wave in parallel.
- Write each sub-agent a self-contained brief: it has not seen this
  conversation. Include the package row, the interfaces, and the files it may touch.
- Do not write package code yourself. Your job is briefs, integration,
  commits and decisions.
- I am not watching. Do not wait for my approval between packages. Where PLAN.md
  is ambiguous, take the simplest reading, record it in NOTES.md, and continue.
- Use the fallbacks in PLAN.md when a risk signal appears, and record which
  one you used.
- Never report a number you have not read from a file in results/.
- Never commit the TabPFN weights, the TABPFN_TOKEN value or raw data, and never
  print the token in logs, NOTES.md or the README. Check .gitignore covers
  data/ and any model cache before the first commit.

When finished, open a pull request and give me: the results table, the three
most important deviations from the plan, and anything the reviewer flagged
that is still open.
