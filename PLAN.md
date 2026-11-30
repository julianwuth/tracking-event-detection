# Implementation plan: event detection from football tracking data

Nov 30, 2026 · @Julian

## Goal and scope

The finished repo answers one question: how well can passes, shots and other on-ball events be detected from raw tracking data alone, and how few labelled matches does a tabular foundation model need compared with gradient boosting?

It is built to be read in five minutes by a Beyond Sports engineer. The README leads with one results table, one data-efficiency figure and one short animation of detected events on a pitch.

**In scope**

- Loading 7 open Bundesliga matches of 25 fps tracking with synchronised events
- Framing event detection as tabular classification on candidate ball-touch moments
- Three models: a rule-based baseline, XGBoost and TabPFN
- Leave-one-match-out evaluation and a learning curve over the number of training matches
- A reproducible pipeline: one command from raw data to figures

**Out of scope for day one**

- Sequence models (transformers or GNNs over raw trajectories)
- Real-time or streaming inference
- Skeletal data, other sports, video
- Hyperparameter search beyond a small fixed grid

## Data

The project uses the IDSSE / Sportec open dataset: 7 complete Bundesliga and 2. Bundesliga matches from 2022/23, with TRACAB optical tracking at 25 fps and synchronised event data, licensed CC-BY 4.0.

| Item | Detail |
| --- | --- |
| Source paper | [Bassek et al. 2025, Scientific Data](https://doi.org/10.1038/s41597-025-04505-y) |
| Mirror used by kloppy | [pysport/idsse-data on Hugging Face](https://huggingface.co/datasets/pysport/idsse-data) |
| Match IDs | J03WPY, J03WMX, J03WN1, J03WOH, J03WOY, J03WPF, J03WQF |
| Tracking | x-y of all players and the ball, 25 fps |
| Events | Passes, shots, duels and more, time-synchronised to the tracking |
| Licence duty | Cite the paper in the README |

Loading is two lines per match:

```python
from kloppy import sportec

tracking = sportec.load_open_tracking_data(match_id="J03WPY")
events = sportec.load_open_event_data(match_id="J03WPY")
```

Rough size: 7 matches at 25 fps is about 1 million frames. After candidate extraction this drops to a few thousand labelled rows per match, which is the regime TabPFN is built for.

Raw data, TabPFN weights and the API key are never committed. The key lives only in the cloud environment's variables, and the weights stay in TabPFN's own cache outside the repo. A `make data` step downloads and caches it as parquet under `data/`, which is git-ignored.

## Method

Event detection is framed as two tabular steps: find candidate ball-touch moments with physics rules, then classify each candidate. This keeps the row count small enough for TabPFN and gives a clean comparison with XGBoost.

**Step 1: candidate generation (rules only)**

- Smooth ball x-y, compute velocity and acceleration
- A candidate is a frame where the ball's acceleration or direction change exceeds a threshold while a player is within about 2 m
- Merge candidates closer than 0.3 s
- Report candidate recall against the labelled events; the target is at least 95% of passes and shots within 0.5 s

**Step 2: labels**

- Match each candidate to the nearest labelled event within a tolerance of 0.5 s
- Classes: pass, shot, other on-ball event (duel, clearance, tackle), and no event
- Unmatched labelled events count as misses in the end-to-end score

**Step 3: features (about 30 per candidate)**

- Ball: speed before and after, direction change, acceleration peak, position on the pitch
- Nearest player: distance to ball, speed, team, whether the same player is nearest 1 s later
- Context: nearest opponent distance, distance and angle to goal, ball speed towards goal, ball in play flag
- Outcome window: nearest player and team at 1 s and 2 s after the candidate

**Step 4: models**

| Model | Role |
| --- | --- |
| Rule-based | Baseline: possession change means pass, ball heading to goal above a speed threshold means shot |
| XGBoost | Standard tabular baseline, small fixed grid |
| TabPFN | Model under test, no tuning |

**Step 5: evaluation**

- Leave-one-match-out cross-validation over the 7 matches, so no match leaks between train and test
- Per-class precision, recall and F1, plus macro F1; bootstrap confidence intervals resampled by match half
- End-to-end score: an event counts as detected if a candidate of the right class lies within 0.5 s
- Learning curve: macro F1 against number of training matches (1 to 6) and against number of training rows (100 to full), repeated over 10 random draws
- Error analysis: where the two models disagree, in the style of section 4.3 of the xG paper

The learning curve is the headline. It tests whether the xG paper's data-efficiency finding carries over to tracking data.

## Cloud session setup

Three things must be done by hand before the session starts: allow Hugging Face on the network, accept the TabPFN licence, and commit the sub-agent definitions. Everything else the coordinator does itself.

**Before you start (about 15 minutes)**

- [ ] Create an empty GitHub repo, for example `tracking-event-detection`, and connect it to Claude Code
- [ ] Create a new cloud environment for it. Set network access to Full, or to Custom with the defaults plus `huggingface.co`, `*.huggingface.co`, `*.hf.co` and the Prior Labs hosts
- [ ] Sign in at platform.priorlabs.ai, accept the TabPFN model licence, and create an API key
- [ ] Add environment variables: `TABPFN_TOKEN=<your key>`, `TABPFN_NO_BROWSER=1`, `TABPFN_ALLOW_CPU_LARGE_DATASET=true`, `BASH_MAX_TIMEOUT_MS=3600000`
- [ ] Commit the two agent files below and this plan as `PLAN.md`
- [ ] Start the session with Fable selected as the model, then paste the kickoff prompt

Why each one matters:

| Constraint | Source | Consequence |
| --- | --- | --- |
| The default Trusted network covers package registries and GitHub; Hugging Face is not on the list | [Cloud environments](https://code.claude.com/docs/en/cloud-environments) | Without the change, the data download fails |
| 4 vCPUs, 16 GB RAM, 30 GB disk, no GPU listed | [Cloud environments](https://code.claude.com/docs/en/cloud-environments) | TabPFN runs on CPU, so its context is capped at about 3,000 rows per fit |
| TabPFN 2.5 and later weights need an accepted licence and a token | [Prior Labs: gated models](https://docs.priorlabs.ai/how-to-access-gated-models) | A headless session cannot do the browser login |
| Newer TabPFN weights are under a non-commercial licence | [TabPFN README](https://github.com/PriorLabs/TabPFN) | Fine for a portfolio project; say so in the README |
| Environment variables are readable by anyone using the environment | [Cloud environments](https://code.claude.com/docs/en/cloud-environments) | Keep this environment personal, and revoke the key afterwards |

The Prior Labs documentation does not name its download hosts. If you choose Custom over Full, let the pre-flight phase report which host is blocked and add it.

**Sub-agent definitions**

Sub-agents take their model and effort from frontmatter in `.claude/agents/`. Frontmatter wins over the session model, so the coordinator stays on Fable while these run on Opus 5.5 at high effort ([sub-agents reference](https://code.claude.com/docs/en/sub-agents)).

`.claude/agents/builder.md`

```markdown
---
name: builder
description: Implements one work package from PLAN.md end to end, with tests. Use for all coding work.
model: claude-opus-5-5
effort: high
---

You implement exactly one work package from PLAN.md. Read PLAN.md and the
files named in your brief first. Write typed, tested Python under src/tracking_events/.
Run the tests and the package's acceptance check before you finish. Do not
change files outside your package's scope. Report: what you built, the
acceptance check output, and anything that deviates from the plan.
```

`.claude/agents/reviewer.md`

```markdown
---
name: reviewer
description: Independently verifies a finished work package or the final results. Use after every builder task.
model: claude-opus-5-5
effort: high
tools: Read, Grep, Glob, Bash
---

You verify work you did not write. Re-run the acceptance check yourself.
Look specifically for label leakage, train/test contamination across matches,
features that use information from after the outcome window, and numbers in
the README that do not match the result files. Report pass or fail with evidence.
```

Do not set `CLAUDE_CODE_EFFORT_LEVEL` or `CLAUDE_CODE_SUBAGENT_MODEL_FORCE` in the environment. Either one overrides the frontmatter.

## Work packages

The work is seven packages in four waves. The coordinator runs pre-flight itself, then hands each package to a `builder` and each finished package to a `reviewer`. Packages in the same wave run in parallel.

| Wave | Package | Owner | Output | Acceptance check |
| --- | --- | --- | --- | --- |
| 0 | P0 Pre-flight | Coordinator | `pyproject.toml`, `Makefile`, repo skeleton | One match loads through kloppy; TabPFN fits 200 random rows; both printed to the log |
| 1 | P1 Data layer | builder | `data.py`: download, cache to parquet, common coordinate system and time base | All 7 matches cached; frame counts and event counts per match in a summary table |
| 1 | P2 Evaluation harness | builder | `evaluate.py`: leave-one-match-out splits, metrics, bootstrap, learning-curve runner | Unit tests pass on synthetic data with known scores |
| 2 | P3 Candidates and labels | builder | `candidates.py`, `labels.py` | Candidate recall for passes and shots at 0.5 s is reported; target 95% |
| 2 | P4 Features | builder | `features.py` | Feature table for one match has no NaN columns; a test proves no feature reads past the 2 s outcome window |
| 3 | P5 Models and experiments | builder | `models.py`, `run_experiments.py`, `results/*.json` | All three models scored on all 7 folds; learning curve complete |
| 3 | P6 Visualisation | builder | Figures and one animated pitch clip of detected against labelled events | Files render; the clip is under 5 MB |
| 4 | P7 README and final review | builder, then reviewer | `README.md` with results, method, limits, citation, licence notes | Reviewer confirms every number in the README matches `results/` |

**Rules for the coordinator**

1. P0 must pass before any sub-agent is started. If the data or the TabPFN weights cannot be reached, stop and report the blocked host.
2. Give each builder a brief containing: the package row above, the function signatures it must expose, and the files it may touch.
3. Fix the interfaces between packages in P0 as stub modules with type signatures, so wave 1 and wave 2 builders do not collide.
4. Run a `reviewer` after each wave. A failed review goes back to a fresh builder with the reviewer's evidence.
5. Commit after every passed package, with a message naming the package.
6. Long runs go in the background with output to a log file. Cache TabPFN predictions per fold so a restart does not recompute them.
7. Keep a running `NOTES.md` of decisions and deviations from this plan.

**Time budget**

P0 to P4 should take the first half of the day. P5 is the long pole because TabPFN on 4 vCPUs is slow; start it as soon as P4 passes review and build P6 against partial results.

## Risks and fallbacks

The biggest risk is compute: TabPFN without a GPU. Every risk below has a fallback that still yields a publishable result the same day.

| Risk | Signal | Fallback |
| --- | --- | --- |
| TabPFN on CPU is too slow for 7 folds plus a learning curve | One fit and predict at 3,000 rows takes more than 10 minutes in P0 | Cap context at 1,000 rows and cut learning-curve repeats from 10 to 3; or run P5 on a free GPU notebook and commit the result files |
| Gated weights cannot be downloaded | Licence or token error in P0 | Use the TabPFN-2 weights, which are not listed as gated, and state the version in the README |
| Hugging Face mirror unreachable | Download error in P0 | Download from the original Figshare record and load the files with kloppy's Sportec loader; add that host to the allowlist |
| Candidate recall is far below 95% | P3 acceptance check | Loosen thresholds and accept more false candidates; the classifier's no-event class absorbs them |
| Event timestamps drift from tracking frames | Label matching rate under 80% in P3 | Estimate a per-match time offset by maximising matches, then widen the tolerance to 1 s |
| Too few shots for a stable score | Fewer than about 200 shots across 7 matches | Report shots with wide intervals and make pass detection the headline |
| TabPFN does not beat XGBoost | P5 results | Report it as found. A clear negative result with a learning curve is still a good portfolio piece |
| Label leakage inflates scores | Reviewer finds a feature using post-event information beyond the window | Remove the feature and rerun; this is why the reviewer checks it at wave 2, not at the end |

One open question: whether the dataset's event feed marks the ball out of play in the tracking frames. P1 should check and record the answer in `NOTES.md`.

## Kickoff prompt

Paste this as the first message of the cloud session, with Fable selected and `PLAN.md` plus the two agent files already committed.

```markdown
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
```

## Sources

- [Bassek et al. 2025, An integrated dataset of spatiotemporal and event data in elite soccer](https://doi.org/10.1038/s41597-025-04505-y)
- [IDSSE dataset mirror and kloppy loading code](https://huggingface.co/datasets/pysport/idsse-data)
- [Claude Code: cloud environments](https://code.claude.com/docs/en/cloud-environments)
- [Claude Code: sub-agents](https://code.claude.com/docs/en/sub-agents)
- [Prior Labs: how to access gated models](https://docs.priorlabs.ai/how-to-access-gated-models)
- Martens, Robberechts and Davis, Tabular Foundation Models for xG (your attached MLSA 2026 paper)
- Hollmann et al., TabPFN, ICLR 2023 (your attached paper)
