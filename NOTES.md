# NOTES: decisions and deviations from PLAN.md

Running log kept by the coordinator. Newest entries at the bottom of each section.

## P0 pre-flight (coordinator)

**Environment.** Python 3.13, 4 vCPU, 15 GB RAM, no GPU. kloppy 3.19.1,
tabpfn 10.3.0 (default weights: TabPFN v3.5, `tabpfn-v3.5-20260909`), xgboost 3.4.1,
torch 2.15 CPU.

**Acceptance check (both printed by `scripts/preflight.py`, `make preflight`).**

- kloppy: match J03WPY loads from the Hugging Face mirror (1,572 events; full
  tracking is 146,211 frames at 25 fps, ~100 s and ~4 GB peak RAM to parse one match).
- TabPFN: fit + predict on 200 random rows in 16.5 s (includes the weight download).

**Blocked host found and fixed.** The first TabPFN fit failed with
`TabPFNLicenseError: Could not reach the license server`. The licence check calls
`api.priorlabs.ai`, which the environment's network policy refused
(`403 agent proxy: no rule or network setting allows this host`). The host was
added to the environment allowlist (the user had asked for this to be requested);
the weights themselves come from `huggingface.co`, which was already allowed.
Allowlist is now: `huggingface.co`, `*.huggingface.co`, `*.hf.co`, `api.priorlabs.ai`.

**Gated-weights fallback not needed.** The licence was accepted and the token
works, so the current default weights (v3.5, non-commercial licence) are used
instead of the TabPFN-2 fallback.

**Compute risk signal.** PLAN signal is "one fit and predict at 3,000 rows takes
more than 10 minutes". Measured on this machine (30 features, 4 classes):

| train rows | test rows | fit + predict |
| --- | --- | --- |
| 1,000 | 1,000 | 32 s |
| 3,000 | 3,000 | 108 s |
| 10,000 | 3,000 | 287 s (while another job was running) |

Signal not triggered; the 1,000-row / 3-repeat fallback is not used. Cost is
roughly linear, about 20 ms per (train + test) row, so the budget for P5 is set
from the real row counts once P3 has produced them.

**Secrets and caches.** TabPFN weights live in `/root/.cache/tabpfn/` (outside
the repo). `.gitignore` covers `data/`, `*.safetensors`, `*.ckpt`, `.cache/`,
`.env*`, `logs/`, `results/cache/`, `*.parquet`. The token is only ever read
from the environment by the tabpfn library; no script prints it.

**Repo settings.** `.claude/settings.json` (pushed by the user during P0) is
merged into the working branch; commits use the attribution trailers it sets.

## Interface decisions fixed in P0 (`src/tracking_events/schema.py`)

Where PLAN.md was open, the simplest reading was taken:

1. **Coordinates:** metres, origin at pitch centre, and the home team attacks
   towards +x in *both* periods (period flipped in the data layer). This makes
   "distance to goal" a pure function of position and team.
2. **Time base:** `t` = seconds since period start for both frames and events;
   `frame_idx` is contiguous per match. Nothing is computed across a period boundary.
3. **Classes:** `no_event`, `pass`, `shot`, `other` (in this order everywhere).
4. **Macro F1:** candidate-level macro F1 averages all 4 classes; the end-to-end
   macro F1 averages the 3 event classes (there is no "no event" end to end).
5. **Feature window:** features may read tracking in `[t - 2 s, t + 2 s]` only
   (the plan fixes only the +2 s outcome window; the -2 s history bound is ours).
6. **Features use tracking only.** `ball_alive` is allowed because the plan lists
   a "ball in play flag". `ball_owning_team` (a possession flag in the tracking
   feed that is operator-annotated) is *not* allowed as a feature: it would leak
   human event annotation into a "tracking only" model.
7. **Learning curve draws:** each of the 10 repeats holds out one test match
   and draws nested training subsets from the other six, identical for every
   model. (The plan does not say which match is the test match per draw.) Held-out
   matches are balanced: repeats 0-6 hold out each match once, repeats 7-9 three
   more distinct matches (changed after the P2 review found that a purely random
   draw held out one match four times and another never).
8. **TabPFN context:** capped at 3,000 training rows per fit (PLAN constraint
   for CPU); larger training sets are subsampled, stratified by class.

## Open question from PLAN.md

*Does the dataset mark the ball out of play in the tracking frames?* Yes, at
first look: kloppy exposes a per-frame `ball_state` (ALIVE / DEAD) for the
tracking of J03WPY, roughly 56% alive. P1 to confirm for all 7 matches.

## Early risk flags

- **Shots:** J03WPY has 26 labelled shots. If the other matches are similar the
  total is under the plan's ~200 threshold, which triggers the "report shots with
  wide intervals, make pass detection the headline" fallback. P1 to confirm.

## Package log

- **P2 evaluation harness, review 1: FAIL.** No leakage and all metrics verified
  against scikit-learn / brute force, but the learning-curve cache was keyed
  without a fingerprint of the table, so it could serve stale numbers after a
  change to candidates or features. Sent back to a fresh builder (PLAN rule 4)
  together with two low-severity input-validation fixes.
- **P2 evaluation harness, review 2: PASS** (commit fb92ba8, 59 tests). Cache is
  now keyed by a fingerprint of keys, labels and features; integer match ids and
  non-integer labels are handled; held-out matches are balanced. Open,
  non-blocking reviewer notes: (a) leakage guards are `assert`s, so never run
  experiments with `python -O`; (b) caches are keyed by `model_name` only, so P5
  must put the model configuration into the name; (c) with seed 0, repeats 7-9
  of the learning curve hold out the same three matches as repeats 0-2 (chance);
  (d) the percentile bootstrap over 14 match halves under-covers slightly
  (about 0.91 for a nominal 0.95 in the reviewer's check), so intervals are
  approximate.
- **P1 data layer: PASS** on first review. All 7 matches cached (1,002,644
  frames, 10,964 events; see `results/data_summary.md`). Reviewer verified
  coordinates, orientation (171/171 shots in the attacking half), time base,
  period reassignment (all 191 moved events checked against raw wall-clock
  times) and cache reproducibility against raw kloppy objects and the raw XML.
  One medium finding, on wording only: the time-sync diagnostic is per match and
  hides per-half offsets (corrected in finding 4 below). Open, non-blocking:
  (a) `python -m tracking_events.data --matches X` without `--results-dir`
  overwrites the tracked summary with a partial table; (b) three half-time
  substitution events lie outside the frame range (harmless for scoring).
- **P4 features, review 1: FAIL** on one correctness defect, no leakage. The
  reviewer's own probes confirmed the +-2 s window (2,496 scramble checks, 0
  mismatches), no reads of events / possession flag / identities, and exact
  agreement of the key features with an independent recomputation. Defect: the
  ball direction-change angle returned 180 deg instead of 0 when one velocity
  chord was exactly zero (restart kicks). Sent back to a fresh builder (PLAN
  rule 4), together with caps on non-physical speeds caused by the ball
  "teleporting" at restarts (up to 456 m/s in the raw features).
- **P4 features, review 2: PASS** (commit 0d2563f, 55 tests, 33 features). Angle
  bug fixed (0 wrong rows on all 7 matches), speed/acceleration caps verified
  (nothing changes below a cap; real shots peak at 32-43 m/s, under the 45 m/s
  cap), leakage guard re-verified (0 mismatches under full scramble, with a
  vacuity control). Open, non-blocking: three percentages quoted in the
  `features.py` docstring about how many rows the caps touch are slightly lower
  than the reviewer measured (e.g. 0.6% stated vs up to 0.71% measured for the
  acceleration cap); do not quote them in the README.
- **P3 candidates and labels: PASS** on first review (commit 213b1b9, 41
  tests). Reviewer confirmed: candidates never read events or the possession
  flag and depend only on tracking within +-2 s; the dataset's only
  label-derived columns are `label, label_name, event_id, event_dt`; every
  reported number reproduces from the data files; a rebuild is byte-identical.
  Synchronisation validated independently: the named player is the nearest
  player to the ball at the synchronised time for 98.4% of passes (63.2% at the
  offset-corrected time); 40 of 40 hand-read timelines correct; estimated
  mis-assignment under 1%. Low-severity fixes sent back before the dataset is
  frozen (two distinct passes lost in the co-timed merge, stale docstrings, two
  test gaps). **Caveats the README must carry** (reviewer's list): (a) recall
  against synchronised times is high partly by construction; the 95% target is
  met only there (pass+shot 95.1%; shots alone 81.3%), not on the raw event
  clock (65.2% at 0.5 s, 88.2% at 1.0 s; the only detector-independent
  numbers) nor on the per-half-offset clock (67.8% / 88.8%; see the correction
  under "README content review" below); (b) labels use
  each match's own event times and player ids plus tracking, never as model
  inputs; (c) in the primary variant "other" events stay on the noisy clock,
  55.8% of them get no candidate and the class is very weak, so the primary
  variant is effectively a pass/shot benchmark and macro F1 is dragged down by
  it; (d) about 9% of passes and 26% of shots could not be synchronised;
  (e) the two variants use different tolerances and are not directly
  comparable; (f) candidate and synchronisation thresholds were chosen with all
  7 matches in view (rule-based, touching neither features nor models);
  (g) "kick recall" is measured only on kicks the synchronisation found.
  Not done (open suggestions): a shot-specific clock offset (shots are logged
  about 0.8 s differently from passes); dropping the ~217 unsynchronised
  passes/shots that still match a candidate by time (about 3.6% of pass rows,
  probably on a wrong touch).

## Findings from P1 that change the plan

1. **Two match IDs in PLAN.md do not exist.** `J03WPF` and `J03WQF` are not in
   the open dataset (kloppy lists `J03WMX, J03WN1, J03WOH, J03WOY, J03WPY,
   J03WQQ, J03WR9`). `schema.MATCH_IDS` now uses `J03WQQ` and `J03WR9`; PLAN.md
   itself is left as written. `schema.MATCH_IDS` is authoritative.
2. **Open question answered: yes.** Every tracking frame carries an in-play
   flag (Sportec `BallStatus`); 48-59% of frames per match are in play. Events
   carry no independent ball state (kloppy sets it itself: alive, or dead on the
   synthetic `ball_out` events it creates). `ball_owning_team`
   is never missing because kloppy maps "not home" to away, one more reason not
   to use it as a feature.
3. **Risk signal "too few shots" triggered:** 171 shots across the 7 matches
   (21-27 per match), under the ~200 threshold. Fallback used: shots are
   reported with wide intervals and pass detection is the headline class.
4. **Risk signal "event timestamps drift" triggered:** at pass events the
   passer is a median 2-5.6 m from the ball in the tracking. The event clock is
   offset from the tracking clock by -1.2 s to +1.2 s depending on the match
   *half* (e.g. J03WOH: -0.2 s in the first half, +1.2 s in the second), and the
   offset drifts by up to about 0.9 s within a half (reviewer's recomputation;
   per-match averages hide this, so the per-match sync table in
   `results/data_summary.md` understates it). The schema's "same clock" holds
   only to about +-1.2 s before alignment. P3 estimates the offset per half and
   applies the plan's fallback if the matching rate stays under 80%.
5. **kloppy assigns late-entered events to the wrong period** (13-41 events per
   match with t far outside the period). The data layer re-derives the period
   from the wall clock. Not in the plan; without it those events cannot match.

## Findings from P3 and the label-clock decision (largest deviation from the plan)

**Finding.** The candidate detector (ball impulse + player within 2 m) finds
about 99% of real kicks, but the event feed's timestamps scatter by roughly
+-1 s around the kick they describe (set pieces are logged before the ball is
played, e.g. corners a median 1.5 s early). Against the event clock, after a
per-half offset, only 67.8% of passes and shots have a candidate within 0.5 s
and 88.8% within 1.0 s (`results/candidate_recall.md`). The plan's 95% target
is missed at both tolerances, and loosening thresholds (the plan's fallback for
low recall) does not help because the detector is saturated; it only adds
candidates that catch noisy timestamps by chance.

**Risk signals and fallbacks used.**
- "Candidate recall far below 95%": thresholds loosened moderately (acceleration
  threshold 15 -> 10 m/s^2); about 2,300 candidates per match.
- "Event timestamps drift" (matching rate 66.4% < 80% at 0.5 s): offset
  estimated per half rather than per match (halves of the same match differ by
  up to 1.6 s), and tolerance widened to 1 s. This is kept as the **`rawclock`**
  label variant.

**Deviation.** The plan's fallback alone leaves labels that often sit on the
wrong touch (a pass logged 1 s late is nearer to its own reception than to the
kick). So the **primary** label variant is **`synced`**: after the per-half
offset, each pass and shot is moved to the kick made by the player the event
names (ball leaves that player at speed, within +-3 s), found in the tracking
without looking at candidates; tolerance stays at the plan's 0.5 s. This uses
label information (who, roughly when) only to fix the label's time; it is never
a model input. Consequences to state in the README: candidate recall against
synchronised times is high partly by construction, so the detector-independent
numbers (raw and aligned clock) are reported next to it; "other" events
are not synchronised (the kick rule is built for passes and shots, and duels
carry no player id) and stay on the aligned clock, so that class remains noisy. All models are scored on both variants
(LOMO); the learning curve is run on the primary variant only (compute).

**Other P3 decisions.** Events of the same period logged within one frame of
each other (e.g. a `recovery` and the `pass` that follows it) are merged into
one scoring event with priority shot > pass > other (256 events merged), since
one touch can only receive one label. Event-type mapping: pass -> pass; shot ->
shot; TacklingGame, OtherBallAction, recovery, BallDeflection, Nutmeg -> other;
everything else (Delete, ball_out, fouls, cards, substitutions, annotations) is
dropped from scoring.

## P5 compute plan

TabPFN v3.5 on 4 CPU cores costs about 16-22 ms per (train + test) row. With
~14,000 training rows per LOMO fold, uncapped learning curves would take 7+
hours here, so TabPFN's context is capped at 3,000 rows (stratified subsample),
which is the plan's own CPU assumption. An uncapped `tabpfn_full` is run on the
7 LOMO folds only, to show what the cap costs. Full learning curves without the
cap would need a GPU.

## Dataset freeze for P5

After the P3 post-review fixes (passes and shots of different players are no
longer merged: 6,062 pass / 171 shot / 3,083 other scoring events; 1 candidate
label changed in the primary variant, none in `rawclock`; docstrings and two
tests added), the dataset used for all experiments is:

| file | sha256 (first 16) |
| --- | --- |
| `data/dataset.parquet` (synced, 0.5 s) | `bd1e40486fe8f3cd` |
| `data/dataset_rawclock.parquet` (1.0 s) | `884c64b5e9b8472a` |
| `data/events_labelled.parquet` | `da4c39b8f8bbc53c` |
| `data/events_labelled_rawclock.parquet` | `a9467a9e7f5dfbd8` |

16,261 candidates. Labels, primary variant: 9,047 no_event / 5,713 pass / 138
shot / 1,363 other. `rawclock`: 8,640 / 5,273 / 108 / 2,240. These post-review
fixes are verified as part of the wave 3 review rather than a separate one.

## P5 as built (review in progress while the run is going)

- **Rule baseline** has one rule more than the plan names: shot (ball heading
  to the attacked goal above a speed threshold, within a distance), **other**
  (an opponent reaches the ball almost at once), pass (possession moves away
  from the player), else no event. The five thresholds are chosen per training
  set from a fixed 432-point grid by training macro F1, so the baseline is not a
  straw man.
- **XGBoost:** fixed grid of 4 configurations (depth 3 or 6; 300 trees at
  learning rate 0.1 or 600 at 0.05), chosen by 3-fold stratified CV on the
  training rows by macro F1 (not grouped by match, because the harness passes no
  match ids; affects model selection only).
- **TabPFN:** v3.5 weights (`tabpfn-v3.5-20260909`, tabpfn 10.3.0), CPU, library
  defaults (8 estimators), fixed seed; `ignore_pretraining_limits=True` only
  disables the library's size checks. Context capped at 3,000 rows by a
  stratified subsample; `tabpfn_full` (no cap, ~13,900 rows, ~7 min per fold) on
  the LOMO folds only. Consequence for the learning curve: beyond 3,000 training
  rows (roughly 1.3 matches) TabPFN sees a 3,000-row subsample while XGBoost
  sees everything; the figure marks this.
- **Run time on this machine:** about 5 hours for everything (measured: one
  LOMO fold takes 106 s for capped TabPFN, 414 s uncapped, 30-60 s for XGBoost
  with CV). The run (`scripts/run_full.sh`, started 15:44 UTC) is ordered so
  that LOMO plus learning curves with 3 repeats (the plan's fallback level)
  exist after about 1.5 hours, then the `rawclock` variant, uncapped TabPFN,
  and finally the learning curves are extended to the plan's 10 repeats. The
  "too slow" risk signal (one 3,000-row fit over 10 minutes) is not triggered;
  no GPU or local machine is needed.

**P5 code review: PASS** (commit 0b063d5; 49 tests). The reviewer found no
leakage (64 recorded fit/predict pairs and 284 inner fits/contexts, none touching
test rows; the input guard rejects every non-feature column), reproduced a real
fold's rules and XGBoost predictions from the training rows alone, recomputed
every LOMO metric, confusion matrix, bootstrap interval and paired difference
independently from the cached predictions and found them identical to
`results/lomo_metrics.json`, and verified the P3 post-review fixes and the
dataset checksums. The run did not need restarting. Open, low severity:
(L1) the learning-curve *summary* averages each model over its own finished
repeats rather than the repeats all models share (only matters for partial
runs; the paired differences are correct); (L2) a `report` run with a smaller
`--repeats` than is cached includes the extra repeats; (c) cache names do not
encode code-level changes, so clear `results/cache/` after changing model code;
(d) leakage guards are `assert`s (never run with `python -O`);
(e) `logs/p5_timing.log` was produced on the pre-freeze dataset and must not be
quoted. The package's own acceptance check (all folds scored, learning curve
complete) is confirmed when the run finishes.

**P6 visualisation: PASS** on first review (commit 1111878; 26 tests). The
reviewer read the plotted artists programmatically and compared 281 values with
the result files (0 mismatches), confirmed partial results are labelled rather
than filled in, re-derived the clip window with an independent implementation
of the selection rule (labels and tracking only, never predictions; J03WOY,
second half, 76:39-76:55) and confirmed the clip shows out-of-sample TabPFN
predictions. Low-severity polish sent back to the builder (one wrong footnote
about the "other" clock, error bars hidden behind markers, caption counts) plus
a new paired-difference figure, because 0-1 axes hide TabPFN-vs-XGBoost gaps of
about 0.02. Figures are regenerated from the final result files at the end.

## Run progress and the README content review

- **Run:** stages 1-4 finished by 18:01 UTC (LOMO on the primary labels;
  learning curves at 3 repeats, which is the plan's fallback level; LOMO on the
  `rawclock` labels; uncapped TabPFN). The extension of both learning curves to
  the plan's 10 repeats followed.
- **Correction (my wording error, found by the README content review):** earlier
  notes called the per-half-offset recall "detector-independent". It is not
  strictly: the per-half offset is the constant that lines up most passes with
  a candidate where the passer is at the ball, so it reads candidates. Only the
  raw-clock recall is detector-independent. The effect is small (a held-out
  check in `results/candidate_recall.json` shows per-half recall close to the
  no-offset value), and the per-event synchronisation itself never reads
  candidates; the offset only centres its +-3 s search window.
- **P7 README, content review 1: FAIL** (non-numeric content; the generated
  blocks, links, citation, licences and secret scan were all fine). Findings:
  network prerequisites missed `*.hf.co`; the "detector-independent" wording
  above; the generated headline named uncapped TabPFN as best on passes without
  mentioning that XGBoost's interval overlaps, did not name the label variant,
  and dropped the context cap from the data-efficiency sentence; the README
  never said that on `rawclock` labels the rule baseline beats both learned
  models; the per-half (not per-match) offset was missing from the deviations.
  Sent back to a fresh builder (PLAN rule 4) with the reviewer's edit list.
- **Observation worth keeping:** on the `rawclock` labels every model scores far
  lower and the rule baseline is ahead of XGBoost and TabPFN. The learned
  models' advantage depends on labels that sit on the kick.
- **Housekeeping for the user:** the tabpfn library stores a copy of the API
  token in `~/.cache/tabpfn/auth_token` inside the session container (outside
  the repository, never committed). The plan already says to revoke the key
  afterwards.
- **P7 README, content review 2: FAIL** on two false claims (everything from
  review 1 confirmed fixed; mechanics, reproduce steps, licences, secret scan
  all pass). (M1) The generated headline said "no clear difference" between
  uncapped TabPFN and XGBoost although that pair had no paired record; the
  reviewer computed it from the cached predictions with the repo's own function
  and found uncapped TabPFN ahead on pass F1 with an interval excluding 0. Fix:
  the pair is added to `results/lomo_metrics.json` (report stage only, no
  refits) and the generator may say "no clear difference" only from a paired
  record. (M2) The README, following an earlier note of mine, said "other"
  events carry no usable player id. About 55% of them do; the true reason is
  that the synchronisation applies to passes and shots only (corrected above).
  Sent back to fresh builders (PLAN rule 4): one for the README and generator,
  one for the report code (which also closes the two low-severity items L1 and
  L2 left open by the P5 review).

## Run complete, final review

- **Run finished 19:59 UTC** (`scripts/run_full.sh`, started 15:44 UTC). Measured
  stage time 4.2 h in total (`results/run_config.json`, `stage_wall_seconds`;
  the "about 5 hours" above and in the Makefile help were estimates). Nothing
  is listed as missing: rules, XGBoost and capped TabPFN are scored on all 7
  folds on both label variants, uncapped TabPFN on all 7 folds of the primary
  variant, and both learning curves have the plan's 10 repeats. No fallback
  for run time was needed; no GPU or local machine was used.
- **Report code after the P5 review** (commit 1fd9030, report stage only, no
  refits): adds the paired comparison of uncapped TabPFN with XGBoost, a
  learning-curve summary restricted to repeats complete for every model, and a
  filter that ignores cached repeats beyond the planned number. This closes the
  P5 review's low-severity items L1 and L2 and README finding M1.
- **P5 acceptance and P7 final review: PASS** (commit 1563cf3). The reviewer
  checked every README number, including the hand-written prose, against
  `results/*.json` with its own scripts (140 checks on the generated blocks);
  recomputed all LOMO candidate-level and end-to-end counts from the cached
  predictions with independent code (identical tp/fp/fn); re-ran its own paired
  bootstrap (every interval-excludes-0 decision agrees); re-ran the report stage
  into a scratch directory (identical apart from the timestamp); re-rendered
  all figures (byte-identical); 331 tests pass, lint clean; no data, weights or
  token in the tree or in history. README fixes M1 and M2 from content review 2
  hold.
- **Left by the final review and sent to a fresh builder** (README generator,
  figure labels, wording; no result file changes):
  (S1) at the full-data learning-curve point ("all rows" / "6 matches") repeats
  7-9 are exact copies of repeats 0-2, because they hold out the same matches
  and the training set is then identical; the README presented this point as 10
  independent repeats, so "repeats won" and the spread were overstated there.
  The earlier note (c) under P2 recorded the coincidence but not this
  consequence. (S2) "Total so far" in the setup table although the run is
  complete. Minor: three different names for the uncapped model across README
  and figures, one grammar slip, the candidate threshold sentence reading as if
  the plan had said 15 m/s2 (it gives no value), and the licence name
  attributed to the model card instead of the LICENSE file.
- **Notes from the final review that stay open:** the learning-curve table
  rounds 4-decimal JSON values to 3 decimals, so five cells are 0.001 away from
  the full-precision cache values; "rules lead on `rawclock`" is a ranking of
  point estimates (no paired interval of rules against the learned models; at
  candidate level the intervals overlap); `PLAN.md` and `.claude/agents/*.md`
  carry a sub-agent model id in their frontmatter (the owner's own setup files,
  not touched by this build).
- **Not re-verified in the final review:** no model fit was re-run; `make data`
  and `make dataset` were not re-run; feature-window leakage and the detector
  never reading events rest on the earlier package reviews and the tests.
- **Fixes after the final review: PASS on re-review** (commits 6ee72f2 and
  75b789b; 341 tests; `results/` unchanged since 1563cf3). The builder's
  duplicate detection found one more coinciding pair than the final review:
  at 5 matches repeat 7 equals repeat 0 (same held-out match and the same five
  training matches). The re-reviewer confirmed from the full-precision caches
  and from the split draw itself that the coinciding repeats are exactly: all
  rows (0/7, 1/8, 2/9), 5 matches (0/7), 6 matches (0/7, 1/8, 2/9), and no
  others. README table, footnotes, headline and the paired-difference figure
  now count each distinct split once at those sizes (one shared implementation
  in `readme_tables.py`); means and spreads stay over all 10 stored repeats and
  the README says so. No "higher mean" grouping flips when means are taken over
  distinct splits only. S2, the naming, grammar, threshold and licence wording
  items are fixed as well. Mutation tests by the re-reviewer show the new tests
  fail without the deduplication.
- **Still open after the re-review (cosmetic):** the learning-curve table's
  double rounding (above); in `figures/paired_difference.png` the context-cap
  line crosses one "7/10" label and one panel title sits close to the right
  edge; a double bracket in the subtitle of `detected_events_still.png`; the
  test fixtures cover coinciding repeats only at the full-data size.
