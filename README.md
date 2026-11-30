# Event detection from football tracking data: rules, XGBoost and TabPFN

How well can passes, shots and other on-ball events be detected from raw player and ball tracking alone, without the event feed? And how few labelled matches does a tabular foundation model, TabPFN (run here on CPU with a 3,000-row context), need compared with gradient boosting (XGBoost) on the same task?

The answer below comes from 7 open Bundesliga and 2. Bundesliga matches (25 fps optical tracking with synchronised event data), evaluated leave-one-match-out. Every result number in this README is generated from the files in [`results/`](results/) by `make readme`; the prose around the generated blocks contains no result numbers.

<!-- BEGIN GENERATED: headline -->

*Result files generated 2026-11-30T18:00:57+00:00. Still missing: 6 item(s) of the planned run; see the notes under each table.*

- **Passes are detected well.** End to end, the highest-scoring model, TabPFN (full context), finds labelled passes within 0.5 s with F1 0.89 [0.88, 0.90] (leave-one-match-out, bootstrap 95% intervals in brackets); candidate-level pass F1 0.91 [0.90, 0.92]; the rule baseline reaches 0.78.
- **Shots are uncertain:** only 171 labelled shots in 7 matches; end-to-end shot F1 (with wide intervals) is 0.67 [0.60, 0.74] for TabPFN (full context), 0.66 [0.60, 0.72] for TabPFN (3,000-row context) and 0.61 [0.55, 0.67] for XGBoost; the intervals overlap, so the shot ranking is not settled.
- **"Other" on-ball events (duels, tackles, clearances) are weak:** the best end-to-end F1 is 0.24, from the rule baseline, and the rule baseline beats both learned models on this class (they reach 0.09 and 0.05). This class keeps the noisy event clock, so it pulls every macro F1 down.
- **Full training size:** TabPFN (3,000-row context) and XGBoost are statistically indistinguishable on the 7 held-out matches both have: the paired 95% interval of TabPFN minus XGBoost contains 0 for every metric (end-to-end pass F1 +0.002 [-0.003, +0.006]; candidate-level macro F1 -0.003 [-0.025, +0.022]). Without the context cap: TabPFN (full context) minus TabPFN (3,000-row context), paired on the 7 held-out matches both have: end-to-end pass F1: full context ahead by 0.004 [+0.002, +0.006]; end-to-end macro F1: no clear difference, +0.007 [-0.010, +0.023]; candidate-level pass F1: full context ahead by 0.004 [+0.001, +0.007]; candidate-level macro F1: no clear difference, +0.006 [-0.010, +0.023].
- **Data efficiency (learning curve, one held-out match per repeat, the same for every model; repeats won by TabPFN in brackets):** By training rows (3 of 10 planned repeats), TabPFN reaches 95% of its own best mean macro F1 at 3,000 rows and XGBoost at 3,000 rows. Mean macro F1 of TabPFN vs XGBoost: above at 100 rows (3/3) and 300 rows (3/3); below at 1,000 rows (1/3), 3,000 rows (1/3) and all rows (0/3). Mean pass F1 of TabPFN vs XGBoost: above at 100 rows (3/3), 300 rows (3/3), 1,000 rows (3/3) and 3,000 rows (3/3); level at all rows (1/3). By training matches (3 of 10 planned repeats), TabPFN reaches 95% of its own best mean macro F1 at 3 matches and XGBoost at 2 matches. Mean macro F1 of TabPFN vs XGBoost: above at 1 match (3/3); below at 2 matches (0/3), 3 matches (0/3), 4 matches (0/3), 5 matches (1/3) and 6 matches (0/3). Mean pass F1 of TabPFN vs XGBoost: above at 1 match (3/3), 2 matches (3/3), 3 matches (2/3), 4 matches (1/3) and 5 matches (1/3); level at 6 matches (1/3).

<!-- END GENERATED: headline -->

## Results

### Leave-one-match-out scores

Each match is predicted by models trained on the other six. "End to end" is what a user of a detector sees: of all labelled events, how many are found, at the right time, with the right class (and how many detections are false). "Candidate level" scores the classifier alone on the candidate ball-touch moments the physics rules propose.

<!-- BEGIN GENERATED: lomo_table -->

Leave-one-match-out over 7 matches, primary `synced` labels (tolerance 0.5 s). Each cell: F1 and, in brackets, the percentile bootstrap 95% interval (1,000 resamples of match halves).

**End to end** (9,316 labelled events; an event is found when a candidate predicted as its class lies within 0.5 s, one-to-one; macro F1 over pass, shot and other):

| Model | Pass F1 (6,062 events) | Shot F1 (171 events) | Other F1 (3,083 events) | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.78 [0.76, 0.79] | 0.44 [0.39, 0.48] | 0.24 [0.22, 0.26] | 0.48 [0.46, 0.50] |
| XGBoost | 0.88 [0.87, 0.89] | 0.61 [0.55, 0.67] | 0.09 [0.08, 0.11] | 0.53 [0.51, 0.55] |
| TabPFN (3,000-row context) | 0.88 [0.87, 0.89] | 0.66 [0.60, 0.72] | 0.05 [0.03, 0.07] | 0.53 [0.51, 0.55] |
| TabPFN (full context) | 0.89 [0.88, 0.90] | 0.67 [0.60, 0.74] | 0.06 [0.05, 0.07] | 0.54 [0.51, 0.56] |

**Candidate level** (16,261 candidate rows; each candidate classified; macro F1 over no event, pass, shot and other):

| Model | Pass F1 (5,713 rows) | Shot F1 (138 rows) | Other F1 (1,363 rows) | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.79 [0.77, 0.80] | 0.47 [0.42, 0.52] | 0.25 [0.24, 0.27] | 0.59 [0.57, 0.60] |
| XGBoost | 0.90 [0.89, 0.91] | 0.67 [0.61, 0.72] | 0.16 [0.14, 0.18] | 0.65 [0.64, 0.67] |
| TabPFN (3,000-row context) | 0.90 [0.89, 0.91] | 0.71 [0.65, 0.78] | 0.10 [0.05, 0.14] | 0.65 [0.63, 0.68] |
| TabPFN (full context) | 0.91 [0.90, 0.92] | 0.73 [0.67, 0.78] | 0.11 [0.09, 0.13] | 0.66 [0.64, 0.68] |

*Complete: every model listed has all 7 folds.*

<!-- END GENERATED: lomo_table -->

### Data efficiency

![Learning curves: candidate-level macro F1 and pass F1 against the number of training rows and training matches for Rules, XGBoost and TabPFN; the region above the TabPFN context cap is shaded](figures/learning_curve.png)

Each repeat holds out one match and draws nested training subsets from the other six, identical for every model. In the shaded region TabPFN sees a class-stratified subsample of its training rows (the CPU context cap), while XGBoost and the rules see every row. The numbers behind the figure are in [the learning-curve table](#learning-curve-numbers).

### Detected events on a held-out match

![Animated pitch: a passage of a held-out match with labelled events as rings and TabPFN's detected events as filled dots, plus a timeline](figures/detected_events.gif)

Out-of-sample predictions of TabPFN (3,000-row context) on a match held out of its training. The passage was chosen by a fixed rule from the labels and the tracking only, never from the predictions: the shot window with the most labelled passes and the ball mostly in play (see `select_clip_window` in [`visualize.py`](src/tracking_events/visualize.py)). A still frame is in [`figures/detected_events_still.png`](figures/detected_events_still.png).

## What to take from it, and what not to

- **Passes are the benchmark here, shots are indicative, "other" is not solved.** Shots are rare in 7 matches, so their intervals are wide. The "other" class (duels, tackles, clearances, recoveries) keeps the noisy event clock (see [the label-clock problem](#the-label-clock-problem-and-two-label-variants)), so the primary variant is effectively a pass and shot benchmark, and every macro F1 is pulled down by "other".
- **Candidate recall against the synchronised labels is high partly by construction.** The synchronisation moves each pass and shot onto a kick found in the tracking, which is the kind of moment the candidate detector also looks for. The detector-independent recall numbers (raw and per-half-offset clock) are reported next to it in the [variants table](#the-label-clock-problem-and-two-label-variants), and they miss the plan's target.
- **Labels use event information; the models never do.** To place a label in time, the synchronisation uses each event's own time and the player id it names, plus the tracking. None of that is a model input: the models read only the tracking features listed in [`features.py`](src/tracking_events/features.py).
- **Some passes and shots could not be synchronised** (no matching kick of the named player was found); they keep the per-half-offset time. The shares are in the variants table.
- **The two label variants are not directly comparable.** `synced` uses a tolerance of 0.5 s, `rawclock` 1.0 s, and the labels sit on different touches. Compare the ranking of the models across variants, not the values.
- **Thresholds were chosen with all 7 matches in view.** The candidate detector and the synchronisation are rule-based and touch neither features nor models, but their thresholds were tuned on the same matches that are evaluated.
- **Only 7 matches, 14 halves.** The bootstrap resamples match halves; with so few units the percentile intervals are approximate and slightly too narrow (the evaluation review measured coverage a little under nominal).
- **TabPFN ran on CPU with a 3,000-row context cap.** Larger training sets are subsampled (stratified by class) before TabPFN sees them. The uncapped run, "TabPFN (full context)", covers the leave-one-match-out folds only; uncapped learning curves would need a GPU.
- **XGBoost's inner cross-validation is not grouped by match.** It picks one of four fixed configurations by stratified CV on the training rows. This can only affect which configuration is chosen; the outer leave-one-match-out split keeps every test match out of training.
- **TabPFN v3.5 weights are under a non-commercial licence** (see [licences](#data-citation-and-licences)). This repository is a research comparison, not a product.

## Method

The plan framed event detection as two tabular steps: find candidate ball-touch moments with physics rules, then classify each candidate. This keeps the row count small enough for TabPFN and gives a clean comparison with XGBoost. As built:

### Data

The IDSSE / Sportec open dataset, loaded with [kloppy](https://github.com/PySport/kloppy) and cached as parquet under `data/` ([`data.py`](src/tracking_events/data.py)). Coordinates are converted to metres on a 105 x 68 m pitch with the origin at the centre, and each half is rotated so the home team always attacks towards +x; time is seconds since the start of the half for both tracking and events. The tracking carries an in-play flag per frame. kloppy assigns some late-entered events to the wrong half, so the period is re-derived from the wall clock.

<!-- BEGIN GENERATED: data_table -->

Per match: tracking frames (25 fps), events of every type in the feed, candidate ball-touch moments, and the labelled scoring events per class (co-timed events of one touch merged). Sources: `data_summary.json`, `candidate_recall.json`, `lomo_metrics.json`.

| Match | Home | Away | Frames | Events (all types) | Candidates | Passes | Shots | Other |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `J03WPY` | Fortuna Düsseldorf | 1. FC Nürnberg | 146,211 | 1,572 | 2,340 | 891 | 26 | 444 |
| `J03WMX` | 1. FC Köln | FC Bayern München | 145,967 | 1,789 | 2,906 | 984 | 21 | 515 |
| `J03WN1` | VfL Bochum 1848 | Bayer 04 Leverkusen | 141,561 | 1,429 | 2,123 | 728 | 21 | 436 |
| `J03WOH` | Fortuna Düsseldorf | SSV Jahn Regensburg | 137,214 | 1,446 | 1,981 | 764 | 27 | 425 |
| `J03WOY` | Fortuna Düsseldorf | F.C. Hansa Rostock | 142,536 | 1,562 | 2,147 | 867 | 22 | 445 |
| `J03WQQ` | Fortuna Düsseldorf | FC St. Pauli | 142,345 | 1,658 | 2,426 | 925 | 27 | 477 |
| `J03WR9` | Fortuna Düsseldorf | 1. FC Kaiserslautern | 146,810 | 1,508 | 2,338 | 903 | 27 | 341 |
| **All** |  |  | 1,002,644 | 10,964 | 16,261 | 6,062 | 171 | 3,083 |

- Candidate labels, `synced` (0.5 s): no event 9,047, pass 5,713, shot 138, other 1,363.
- Candidate labels, `rawclock` (1.0 s): no event 8,640, pass 5,273, shot 108, other 2,240.
- Ball in play in 55.2% of all frames (tracking feed flag).

<!-- END GENERATED: data_table -->

### Candidates

[`candidates.py`](src/tracking_events/candidates.py) smooths the ball trajectory, measures the change of ball velocity around every frame (impulse and change of direction), and keeps frames where that change exceeds a threshold while a player is within 2 m of the ball (ball height counts, so a kink high in the air is not a touch), the ball is in play nearby in time, and the frame is a local maximum. Candidates closer than 0.3 s are merged by non-maximum suppression. The detector reads only the tracking within ±2 s of the candidate, never the events or the operator-annotated possession flag.

### The label-clock problem and two label variants

This is the main engineering finding. The event feed's timestamps scatter by around a second around the touch they describe: the event clock is offset from the tracking by a different amount in each match half, the offset drifts within a half, and set pieces are logged before the ball is played. Against the event clock, even after a per-half offset, the plan's target of 95% of passes and shots with a candidate within 0.5 s is missed by a wide margin, and loosening the detector does not help: it already finds almost every real kick (kick recall below). A label 1 s late is often nearer to the reception than to the pass, so a plain tolerance puts labels on the wrong touch.

Two label variants are therefore built on the same candidates and features ([`labels.py`](src/tracking_events/labels.py), [`build_dataset.py`](src/tracking_events/build_dataset.py)):

- **`synced` (primary, tolerance 0.5 s).** A constant offset is estimated per match half; then each pass and shot is moved onto the kick made by the player the event names (the ball leaves that player at speed, searched within ±3 s), found in the tracking without looking at candidates. "Other" events carry no usable player id for this and stay on the per-half-offset clock.
- **`rawclock` (the plan's fallback, tolerance 1.0 s).** Per-half offset only, with the tolerance widened to 1.0 s, as the plan prescribes when the label matching rate is low.

Candidates are matched one-to-one to labelled events (maximum matching, then minimum total time difference); unmatched candidates are "no event", unmatched events are end-to-end misses. All models are scored on both variants; the learning curves use the primary variant only.

<!-- BEGIN GENERATED: variants_table -->

Leave-one-match-out F1 on both label variants. The variants use different labels and tolerances, so compare the ranking of the models, not the values across variants.

| Model | Labels (tolerance) | End-to-end pass F1 | End-to-end macro F1 | Candidate pass F1 | Candidate macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Rules | `synced` (0.5 s) | 0.78 | 0.48 | 0.79 | 0.59 |
| Rules | `rawclock` (1.0 s) | 0.55 | 0.40 | 0.43 | 0.38 |
| XGBoost | `synced` (0.5 s) | 0.88 | 0.53 | 0.90 | 0.65 |
| XGBoost | `rawclock` (1.0 s) | 0.50 | 0.31 | 0.42 | 0.37 |
| TabPFN (3,000-row context) | `synced` (0.5 s) | 0.88 | 0.53 | 0.90 | 0.65 |
| TabPFN (3,000-row context) | `rawclock` (1.0 s) | 0.50 | 0.30 | 0.41 | 0.37 |

*Complete (`rawclock`): every model listed has all 7 folds.*

Why two variants: how many labelled passes and shots have a candidate nearby, on each label clock (all 7 matches pooled; `results/candidate_recall.json`).

| Passes and shots | within 0.5 s | within 1.0 s |
| --- | ---: | ---: |
| Candidate recall, raw event clock (detector-independent) | 65.2% | 88.2% |
| Candidate recall, per-half offset (`rawclock` labels; detector-independent) | 67.8% | 88.8% |
| Candidate recall, synchronised (`synced` labels; high partly by construction) | 95.1% | 97.0% |
| Candidate recall, shots only, synchronised | 81.3% | 85.4% |
| One-to-one label matching rate, per-half offset | 66.4% | 86.3% |
| One-to-one label matching rate, synchronised | 93.9% | 95.7% |

- Synchronised onto their own player's kick: 5,555 of 6,062 passes (91.6%) and 127 of 171 shots (74.3%); the rest keep the per-half-offset time.
- Kick recall (a candidate within 0.12 s / 0.25 s of a kick the synchronisation found; only those kicks are in the denominator): 96.2% / 98.8%.
- "Other" events stay on the per-half-offset clock: in the `synced` variant only 44.2% of them receive their own candidate at 0.5 s.

<!-- END GENERATED: variants_table -->

![Robustness check: pass and macro F1 on the synced and rawclock label variants, and candidate recall at 0.5 s on the raw, per-half-offset and synchronised clocks](figures/label_variants.png)

### Features

33 features per candidate from the tracking only, in a window of ±2 s around the candidate and never across a half-time boundary ([`features.py`](src/tracking_events/features.py), with a one-line description of each in `FEATURE_DESCRIPTIONS`):

- **Ball:** speed before and after, change of direction, acceleration peak, peak speed in the next second, height now and maximum height in the next 2 s, position towards the attacked goal.
- **Nearest player and pressure:** distance and speed of the nearest player, home or away, nearest opponent distance, players within 3 m, opponents within 5 m.
- **Goal context:** distance and opening angle of the attacked goal, ball speed towards it and heading relative to it.
- **Ball state:** in play now, share in play over the last 2 s, goes dead within 2 s.
- **Outcome window (up to 2 s after):** whether the same player or team is nearest after 1 s and 2 s, distances then, ball displacement, distance to goal, and time until another player reaches the ball and whether that is a teammate or an opponent.

Not used, by design: the event feed, the possession flag in the tracking feed (operator-annotated), player identities, match id and clock time. A test scrambles the tracking outside the window and checks that no feature changes. Speeds and accelerations are clipped to physical caps because the feed moves the frozen ball to its restart position in a single frame.

### Models

[`models.py`](src/tracking_events/models.py) puts three models behind one interface; all read exactly the 33 features.

- **Rules.** The plan's baseline (ball heading to goal above a speed threshold means shot; possession moving away from the player means pass) plus one rule for "other" (an opponent reaches the ball almost at once). Five thresholds are chosen per training set from a fixed grid by training macro F1, so the baseline is not a straw man.
- **XGBoost.** A fixed grid of four configurations, selected by stratified 3-fold CV on the training rows, then refit on all of them.
- **TabPFN (3,000-row context).** No tuning: library defaults on CPU with a fixed seed. Training sets above the cap are subsampled, stratified by class. **TabPFN (full context)** is the same without the cap, run on the leave-one-match-out folds only.

### Evaluation

[`evaluate.py`](src/tracking_events/evaluate.py) and [`run_experiments.py`](src/tracking_events/run_experiments.py):

- **Leave-one-match-out** over the 7 matches: no match is ever in both training and test.
- **Candidate level:** per-class precision, recall and F1 over all candidate rows pooled over the folds; macro F1 over no event, pass, shot and other. **End to end:** labelled events matched one-to-one to candidates predicted as their class within the tolerance; events without any candidate are misses; macro F1 over pass, shot and other.
- **Intervals:** percentile bootstrap resampling match halves. Model differences are paired: both models are scored on the same resampled halves.
- **Learning curves:** macro F1 (and pass F1) against the number of training rows and the number of training matches. Each repeat holds out one match (balanced: each match is held out once before any is held out twice) and draws nested training subsets from the other six, identical for every model. The plan's target is 10 repeats; tables use only repeats that every compared model has finished.

![Leave-one-match-out F1 per class with bootstrap intervals, candidate level and end to end, for Rules, XGBoost and TabPFN](figures/results_overview.png)

![Paired differences TabPFN minus XGBoost: leave-one-match-out with bootstrap intervals, and per learning-curve size with repeats won](figures/paired_difference.png)

#### Paired differences

<!-- BEGIN GENERATED: paired_table -->

Paired differences on the same held-out matches (`synced` labels); the bootstrap resamples match halves and uses the same draws for both models. A 95% interval that contains 0 means no clear difference.

| Comparison | Metric | First | Second | Difference | 95% interval | Reading |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| TabPFN (3,000-row context) minus XGBoost | end-to-end pass F1 | 0.884 | 0.882 | +0.002 | [-0.003, +0.006] | no clear difference |
| TabPFN (3,000-row context) minus XGBoost | end-to-end macro F1 | 0.531 | 0.529 | +0.002 | [-0.021, +0.028] | no clear difference |
| TabPFN (3,000-row context) minus XGBoost | candidate-level pass F1 | 0.904 | 0.902 | +0.002 | [-0.003, +0.006] | no clear difference |
| TabPFN (3,000-row context) minus XGBoost | candidate-level macro F1 | 0.652 | 0.655 | -0.003 | [-0.025, +0.022] | no clear difference |
| TabPFN (full context) minus TabPFN (3,000-row context) | end-to-end pass F1 | 0.888 | 0.884 | +0.004 | [+0.002, +0.006] | full context ahead |
| TabPFN (full context) minus TabPFN (3,000-row context) | end-to-end macro F1 | 0.537 | 0.531 | +0.007 | [-0.010, +0.023] | no clear difference |
| TabPFN (full context) minus TabPFN (3,000-row context) | candidate-level pass F1 | 0.908 | 0.904 | +0.004 | [+0.001, +0.007] | full context ahead |
| TabPFN (full context) minus TabPFN (3,000-row context) | candidate-level macro F1 | 0.659 | 0.652 | +0.006 | [-0.010, +0.023] | no clear difference |

*Based on the folds listed in `results/lomo_metrics.json` (`paired.*.folds`).*

<!-- END GENERATED: paired_table -->

#### Learning-curve numbers

<!-- BEGIN GENERATED: learning_curve_table -->

**By training rows** (3 of 10 planned repeats, the repeats complete for every model shown; candidate level, `synced` labels; mean ± std over repeats):

| Training size | Rules macro F1 | XGBoost macro F1 | TabPFN macro F1 | TabPFN minus XGBoost (macro) | TabPFN wins | Rules pass F1 | XGBoost pass F1 | TabPFN pass F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 rows | 0.598 ± 0.016 | 0.485 ± 0.075 | 0.528 ± 0.102 | +0.043 ± 0.029 | 3 of 3 | 0.791 ± 0.028 | 0.823 ± 0.047 | 0.874 ± 0.005 |
| 300 rows | 0.587 ± 0.035 | 0.571 ± 0.059 | 0.590 ± 0.060 | +0.020 ± 0.015 | 3 of 3 | 0.788 ± 0.026 | 0.852 ± 0.032 | 0.888 ± 0.010 |
| 1,000 rows | 0.589 ± 0.025 | 0.616 ± 0.037 | 0.605 ± 0.029 | -0.011 ± 0.025 | 1 of 3 | 0.792 ± 0.028 | 0.886 ± 0.018 | 0.904 ± 0.007 |
| 3,000 rows | 0.572 ± 0.005 | 0.635 ± 0.044 | 0.630 ± 0.046 | -0.005 ± 0.005 | 1 of 3 | 0.791 ± 0.027 | 0.902 ± 0.020 | 0.913 ± 0.010 |
| all (13,965 rows) | 0.589 ± 0.008 | 0.659 ± 0.024 | 0.642 ± 0.011 | -0.017 ± 0.013 | 0 of 3 | 0.790 ± 0.029 | 0.915 ± 0.012 | 0.915 ± 0.010 |

*Repeats used: 0, 1, 2 (macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which cover exactly these repeats; pass F1 computed from the per-repeat `rows`); partial: 3 of 10 planned repeats.*

*Beyond 3,000 training rows TabPFN is fitted on a class-stratified 3,000-row subsample, while XGBoost and the rules see every row.*

**By training matches** (3 of 10 planned repeats, the repeats complete for every model shown; candidate level, `synced` labels; mean ± std over repeats):

| Training size | Rules macro F1 | XGBoost macro F1 | TabPFN macro F1 | TabPFN minus XGBoost (macro) | TabPFN wins | Rules pass F1 | XGBoost pass F1 | TabPFN pass F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 match (2,203 rows) | 0.587 ± 0.028 | 0.607 ± 0.061 | 0.614 ± 0.057 | +0.007 ± 0.006 | 3 of 3 | 0.790 ± 0.027 | 0.896 ± 0.023 | 0.910 ± 0.014 |
| 2 matches (4,359 rows) | 0.588 ± 0.009 | 0.656 ± 0.017 | 0.616 ± 0.036 | -0.040 ± 0.035 | 0 of 3 | 0.789 ± 0.027 | 0.902 ± 0.020 | 0.909 ± 0.018 |
| 3 matches (6,852 rows) | 0.587 ± 0.005 | 0.642 ± 0.023 | 0.633 ± 0.022 | -0.009 ± 0.002 | 0 of 3 | 0.790 ± 0.029 | 0.909 ± 0.016 | 0.915 ± 0.007 |
| 4 matches (9,261 rows) | 0.586 ± 0.006 | 0.649 ± 0.015 | 0.635 ± 0.027 | -0.014 ± 0.014 | 0 of 3 | 0.788 ± 0.028 | 0.909 ± 0.015 | 0.911 ± 0.007 |
| 5 matches (11,698 rows) | 0.588 ± 0.009 | 0.661 ± 0.020 | 0.649 ± 0.024 | -0.012 ± 0.018 | 1 of 3 | 0.789 ± 0.027 | 0.910 ± 0.017 | 0.913 ± 0.006 |
| 6 matches (13,965 rows) | 0.589 ± 0.008 | 0.659 ± 0.024 | 0.642 ± 0.011 | -0.017 ± 0.013 | 0 of 3 | 0.790 ± 0.029 | 0.915 ± 0.012 | 0.915 ± 0.010 |

*Repeats used: 0, 1, 2 (macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which cover exactly these repeats; pass F1 computed from the per-repeat `rows`); partial: 3 of 10 planned repeats.*

<!-- END GENERATED: learning_curve_table -->

## Error analysis

Where XGBoost and TabPFN disagree on the same candidates (leave-one-match-out predictions, `synced` labels).

<!-- BEGIN GENERATED: error_analysis -->

XGBoost vs TabPFN (3,000-row context) on the 16,261 candidate rows of the 7 held-out matches both have (`synced` labels). They predict the same class for 95.2% of the rows; accuracy 85.3% (XGBoost) and 85.7% (TabPFN).

|  | TabPFN right | TabPFN wrong |
| --- | ---: | ---: |
| XGBoost right | 13,582 | 289 |
| XGBoost wrong | 352 | 2,038 |

| True class | Only XGBoost right | Only TabPFN right | Both wrong |
| --- | ---: | ---: | ---: |
| no event | 108 | 206 | 482 |
| pass | 71 | 89 | 335 |
| shot | 9 | 20 | 35 |
| other | 101 | 37 | 1,186 |

Most frequent disagreements (true class: XGBoost / TabPFN, rows):

- no event: other / no event, 132
- other: other / no event, 90
- no event: pass / no event, 73
- no event: no event / pass, 70
- pass: no event / pass, 64

Rows only one model gets right, compared with all candidates (group mean minus overall mean, in overall standard deviations, sd):

- Only XGBoost right: `ball_z` (+1.18 sd), `n_players_within_3m` (+1.06 sd), `n_opponents_within_5m` (+0.88 sd), `nearest_opponent_dist` (-0.71 sd).
- Only TabPFN right: `n_players_within_3m` (+0.86 sd), `ball_z` (+0.86 sd), `n_opponents_within_5m` (+0.77 sd), `same_team_nearest_1s` (-0.70 sd).

<!-- END GENERATED: error_analysis -->

![Row-normalised confusion matrices for Rules, XGBoost and TabPFN, candidate level](figures/confusion.png)

The two learned models agree on most candidates and fail on largely the same ones; most disagreements involve "other" and "no event", the two classes whose labels are least reliable. Candidates where only one model is right are crowded moments (more players and opponents near the ball, the ball in the air, possession changing): duels and contested balls, where a touch is ambiguous from positions alone. The confusion matrices show the same picture: passes are almost never predicted as shots, and the largest single error of both learned models is "other" predicted as "no event".

## Reproduce

**Prerequisites**

- Python 3.13 and [uv](https://github.com/astral-sh/uv). The results here come from a cloud machine with 4 CPU cores, about 16 GB of RAM and no GPU; parsing one match's tracking needs several GB of RAM.
- A Prior Labs account with the TabPFN model licence accepted, and an API key in the environment as `TABPFN_TOKEN` (headless machines also need `TABPFN_NO_BROWSER=1`; the run here also set `TABPFN_ALLOW_CPU_LARGE_DATASET=true`).
- Network access to `huggingface.co` (dataset mirror and TabPFN weights) and `api.priorlabs.ai` (TabPFN licence check).

**Steps**

```bash
make setup         # .venv with Python 3.13 and the package (uv)
make preflight     # one match loads through kloppy; TabPFN fits a small random table
make data          # download the 7 matches, cache them as parquet under data/
make dataset       # candidates + labels (both variants) + features -> data/dataset*.parquet
make experiments   # all models, LOMO + learning curves -> results/*.json (scripts/run_full.sh)
make figures       # figures and the pitch animation -> figures/
make readme        # regenerate every number in this README from results/*.json
make test          # unit tests
```

`make experiments` runs `scripts/run_full.sh`, which is ordered so that a complete if coarser set of results exists early: leave-one-match-out, learning curves with 3 repeats, the `rawclock` variant, uncapped TabPFN, then the learning curves extended to 10 repeats. Every finished fold and learning-curve point is cached under `results/cache/` (git-ignored), so an interrupted run resumes where it stopped. Measured wall times per stage are in the [run configuration](#run-configuration). Do not run the experiments with `python -O`: the leakage guards are assertions. `python -m tracking_events.readme_tables --check` exits non-zero if any generated block in this README is out of date.

**What is cached where.** Raw and derived data live under `data/` and TabPFN weights in TabPFN's own cache outside the repository (`~/.cache/tabpfn/`); both are git-ignored, as are `results/cache/` and `logs/`. Raw data, model weights and the API token are never committed; the token is read only by the tabpfn library from the environment.

### Run configuration

<!-- BEGIN GENERATED: setup_table -->

| Setting | Value |
| --- | --- |
| Python and packages | python 3.13.18, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, xgboost 3.4.1, tabpfn 10.3.0, torch 2.15.0, scipy 1.18.1 |
| TabPFN | package 10.3.0, weights `tabpfn-v3.5-20260909` (model v3.5), device cpu |
| TabPFN constructor | `TabPFNClassifier(device='cpu', random_state=seed, ignore_pretraining_limits=True); everything else library defaults` |
| TabPFN context cap | 3,000 rows (class-stratified subsample of the training rows (models.stratified_subsample, seeded), >= 1 row per class); `tabpfn_full`: no cap |
| XGBoost grid | depth 3, 300 trees at 0.1; depth 6, 300 trees at 0.1; depth 3, 600 trees at 0.05; depth 6, 600 trees at 0.05; fixed {'tree_method': 'hist', 'n_jobs': 4} |
| XGBoost selection | 3-fold stratified CV on the training rows (not grouped by match), pooled out-of-fold macro F1; default grid[0] without CV when a class has < 3 rows or the training set < 30 rows |
| Rule baseline | 4 ordered rules, 5 thresholds on a 432-point grid; exhaustive grid search maximising training macro F1 (4 classes) |
| Seeds | model_seed 0, curve_seed 0, bootstrap_seed 0, error_examples_seed 0 |
| Bootstrap | 1,000 resamples, unit match half |
| Tolerances | `synced` 0.5 s, `rawclock` 1.0 s |
| Learning curve | 10 repeats configured; rows 100, 300, 1,000, 3,000, all; matches 1, 2, 3, 4, 5, 6 |
| Features | 33 (`features.FEATURE_NAMES`) |
| Platform | Linux x86_64, CPU only |

Measured wall time per stage of `scripts/run_full.sh` on this machine (summed over runs of the stage; a stage run twice, e.g. learning curves extended from 3 to 10 repeats, adds up):

| Stage | Wall time | Runs | Last finished (UTC) |
| --- | ---: | ---: | --- |
| `lomo` | 25 min | 1 | 2026-11-30T16:08:21+00:00 |
| `curve_rows` | 21 min | 1 | 2026-11-30T16:29:13+00:00 |
| `curve_matches` | 34 min | 1 | 2026-11-30T17:02:58+00:00 |
| `rawclock` | 14 min | 1 | 2026-11-30T17:17:11+00:00 |
| `tabpfn_full` | 44 min | 1 | 2026-11-30T18:00:50+00:00 |

*Total so far: 2.3 h. Results generated 2026-11-30T18:00:57+00:00.*

<!-- END GENERATED: setup_table -->

kloppy 3.19.1 was used for loading (not recorded in `run_config.json`; see [`NOTES.md`](NOTES.md)).

## Deviations from the plan

The full log of decisions, review outcomes and caveats is [`NOTES.md`](NOTES.md). The most important deviations:

1. **Two match IDs in the plan do not exist** in the open dataset; `J03WQQ` and `J03WR9` replace them (`schema.MATCH_IDS`).
2. **Per-event label synchronisation is the primary label variant.** The plan's fallback for clock drift (offset plus a 1.0 s tolerance) is kept as the `rawclock` robustness check; see [the label-clock problem](#the-label-clock-problem-and-two-label-variants).
3. **The 95% candidate-recall target is met only against synchronised labels**, not on any detector-independent clock.
4. **Too few shots for stable scores**, so passes are the headline class and shots are reported with wide intervals (the plan's fallback).
5. **TabPFN's context is capped at 3,000 rows on CPU** (the plan's own CPU assumption); an uncapped TabPFN is run on the leave-one-match-out folds to show what the cap costs.
6. **The rule baseline has a rule for "other"** in addition to the pass and shot rules the plan names, and its thresholds are fitted per training set.
7. **Held-out matches in the learning curve are balanced** across repeats rather than drawn freely (the plan does not say which match is held out).
8. **Two review-driven fixes before any experiment ran:** the learning-curve cache is keyed by a fingerprint of the data, so it cannot serve stale results; and a direction-change angle bug at restart kicks was fixed together with caps on non-physical ball speeds.

## Repository layout

```text
src/tracking_events/
  schema.py          shared constants: match ids, classes, coordinate and time conventions
  data.py            download via kloppy, metres / half orientation / time base, parquet cache
  candidates.py      candidate ball-touch moments from ball impulse and player proximity
  labels.py          event classes, per-half clock offsets, per-event synchronisation, matching
  features.py        33 tracking-only features in a ±2 s window (FEATURE_DESCRIPTIONS)
  build_dataset.py   candidates + labels + features for both label variants (make dataset)
  models.py          rules, XGBoost, TabPFN (capped and full context) behind one interface
  evaluate.py        LOMO splits, metrics, end-to-end matching, bootstrap, learning curves
  run_experiments.py staged experiment runner and result files (make experiments)
  visualize.py       figures and the pitch animation from the result files (make figures)
  readme_tables.py   renders every number in this README from results/*.json (make readme)
scripts/             preflight checks and the staged full run (run_full.sh)
tests/               unit tests (make test)
results/             result JSON (committed); results/cache/ is git-ignored
figures/             committed figures and animation
PLAN.md, NOTES.md    the plan and the log of decisions and deviations
```

## Data, citation and licences

**Data.** IDSSE open dataset of 7 matches of the German Bundesliga and 2. Bundesliga, with TRACAB optical tracking at 25 fps and synchronised official event data, released under the Creative Commons Attribution 4.0 licence (CC-BY 4.0). It is downloaded through kloppy from the mirror [pysport/idsse-data on Hugging Face](https://huggingface.co/datasets/pysport/idsse-data). If you use the data, cite:

> Bassek, M., Rein, R., Weber, H. et al. An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195 (2025). https://doi.org/10.1038/s41597-025-04505-y

**TabPFN** is by Prior Labs ([github.com/PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)). The `tabpfn` Python package is under the Apache 2.0 licence. The weights used here are `tabpfn-v3.5-20260909` (TabPFN v3.5, exact package and weights versions in the [run configuration](#run-configuration)); their model card on Hugging Face ([Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5)) gives the licence as `tabpfn-3-5-license-v1.0`, the "TABPFN-3.5 Non-Commercial License". The card states: "the model, its derivatives, and its outputs cannot be used for any commercial or production purpose." Anyone reusing this pipeline commercially needs a commercial TabPFN licence or another model.

**Other software.** [kloppy](https://github.com/PySport/kloppy) (BSD 3-Clause) for loading the data and [XGBoost](https://github.com/dmlc/xgboost) (Apache 2.0) for the boosting baseline.

**This repository** has no licence file of its own; no licence is granted for its code.
