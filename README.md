# Event detection from football tracking data: rules, XGBoost and TabPFN

How well can passes, shots and other on-ball events be detected from player and ball tracking alone, without the event feed? And how few labelled matches does a tabular foundation model, TabPFN (here on CPU with a 3,000-row context), need compared with gradient boosting (XGBoost)?

## Summary

<!-- BEGIN GENERATED: summary -->

**Setup**

- **Task:** detect passes, shots and other on-ball events from player and ball tracking alone, without the event feed.
- **Data:** 7 open Bundesliga and 2. Bundesliga matches with 25 fps tracking; 9,316 labelled events (6,062 passes, 171 shots, 3,083 other).
- **Pipeline:** physics rules propose ball-touch moments (16,261 candidates); 33 features from the tracking describe each one; a classifier labels it pass, shot, other or no event.
- **Models:** a rule baseline, XGBoost, and TabPFN on CPU with a 3,000-row context and with the full context.
- **Evaluation:** leave-one-match-out. End-to-end F1: a labelled event counts as found when a detection of the right class lies within 0.5 s of it.

**Main results** (end-to-end F1, each match predicted by models trained on the others):

| Model | Pass | Shot | Other |
| --- | ---: | ---: | ---: |
| Rules | 0.78 | 0.44 | 0.24 |
| XGBoost | 0.88 | 0.61 | 0.09 |
| TabPFN (3,000-row context) | 0.88 | 0.66 | 0.05 |
| TabPFN (full context) | 0.89 | 0.67 | 0.06 |

- **Passes are detected well:** the learned models reach F1 0.88–0.89, the rule baseline 0.78.
- **Shots are uncertain:** only 171 labelled shots; the best model, TabPFN (full context), reaches F1 0.67 [0.60, 0.74] (bootstrap 95% interval).
- **"Other" events are essentially undetected by the learned models** (F1 0.05–0.09): duels, tackles, clearances, recoveries, deflections and other ball contacts.
- **TabPFN and XGBoost are level with all training data:** no clear difference between TabPFN (3,000-row context) and XGBoost on any metric (paired 95% intervals contain 0).
- **Data efficiency:** in the learning curve by training rows (candidate level), TabPFN (3,000-row context) has the higher mean macro F1 up to 3,000 rows and XGBoost with all training rows.
- **Caveat:** these scores use labels moved onto the kick in the tracking; see [what to take from it, and what not to](#what-to-take-from-it-and-what-not-to).

<!-- END GENERATED: summary -->

The rest of this README gives the details: [key findings with intervals](#key-findings), [results](#results), [caveats](#what-to-take-from-it-and-what-not-to), [method](#method), [error analysis](#error-analysis) and [how to reproduce](#reproduce).

## Key findings

The data are 7 open Bundesliga and 2. Bundesliga matches (25 fps optical tracking, with event data that is nominally synchronised; see [the label-clock problem](#the-label-clock-problem-and-two-label-variants)), evaluated leave-one-match-out. Every result number here is generated from [`results/`](results/) by `make readme`; the prose around the generated blocks contains none.

**How to read the numbers.**

- *End to end*: labelled events found at the right time with the right class; detections that match no event count against it. *Candidate level*: the classifier scored on the ball-touch moments the physics rules propose.
- *`synced`* (primary labels): passes and shots moved onto the named player's kick in the tracking; tolerance 0.5 s.
- *`rawclock`* (the plan's fallback): per-half clock offset only; tolerance 1.0 s.

<!-- BEGIN GENERATED: headline -->

*Brackets: bootstrap 95% intervals over match halves. Nothing listed as missing.*

- **Passes are detected well.** On labelled passes (`synced` labels: event-feed passes moved onto the named player's kick in the tracking; tolerance 0.5 s), all learned models reach end-to-end F1 0.88–0.89 (TabPFN (full context) 0.89 [0.88, 0.90], TabPFN (3,000-row context) 0.88 [0.87, 0.89], XGBoost 0.88 [0.87, 0.89]); the rules reach 0.78. TabPFN (full context) is highest, 0.004 above the next model, TabPFN (3,000-row context): paired lead over TabPFN (3,000-row context) +0.004 [+0.002, +0.006]; paired lead over XGBoost +0.006 [+0.002, +0.009].
- **Shots are uncertain:** only 171 labelled shots in 7 matches; end-to-end shot F1 is 0.67 [0.60, 0.74] for TabPFN (full context), 0.66 [0.60, 0.72] for TabPFN (3,000-row context) and 0.61 [0.55, 0.67] for XGBoost; the wide intervals overlap, so the ranking is not settled.
- **"Other" on-ball events (duels, tackles, clearances, recoveries, deflections and other ball contacts) are essentially undetected by the learned models:** end-to-end recall 0.03–0.05 (F1 0.05–0.09); the rule baseline reaches recall 0.21 (F1 0.24). This class keeps the noisy event clock and pulls every macro F1 down.
- **Trained on the six other matches (leave-one-match-out):** TabPFN (3,000-row context) and XGBoost show no clear difference: the paired 95% interval of TabPFN minus XGBoost contains 0 for every metric (end-to-end pass F1 +0.002 [-0.003, +0.006]; candidate-level macro F1 -0.003 [-0.025, +0.022]). Without the cap, against the capped model: the uncapped model is ahead on end-to-end pass F1 by 0.004 [+0.002, +0.006] and candidate-level pass F1 by 0.004 [+0.001, +0.007]; no clear difference on either macro F1. Without the cap, against XGBoost: the uncapped model is ahead on end-to-end pass F1 by 0.006 [+0.002, +0.009] and candidate-level pass F1 by 0.005 [+0.002, +0.009]; no clear difference on either macro F1.
- **Data efficiency (learning curves, candidate level, 10 of 10 planned repeats):** By rows, TabPFN (3,000-row context) has the higher mean macro F1 at 100 rows, 300 rows, 1,000 rows and 3,000 rows (29 of 40 repeats won) and XGBoost at all rows (TabPFN wins 3 of 7); by matches, TabPFN (3,000-row context) has the higher mean macro F1 at 1 match and 5 matches (13 of 19 repeats won) and XGBoost at 2 matches, 3 matches, 4 matches and 6 matches (TabPFN wins 11 of 37). At all rows, 5 matches and 6 matches some repeats coincide, and repeats won count each distinct split once (see the learning-curve table). In pass F1 TabPFN is above or level at every size. From 2 matches on (more than 3,000 training rows) TabPFN sees only a 3,000-row subsample, while XGBoost sees every row.

<!-- END GENERATED: headline -->

## Results

### Leave-one-match-out scores

Each match is predicted by models trained on the other six.

<!-- BEGIN GENERATED: lomo_table -->

Leave-one-match-out over 7 matches, `synced` labels (tolerance 0.5 s). Each cell: F1 [percentile bootstrap 95% interval, 1,000 resamples of match halves].

**End to end** (9,316 labelled events, matched one-to-one; macro F1 over pass, shot and other):

| Model | Pass F1 (6,062 events) | Shot F1 (171 events) | Other F1 (3,083 events) | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Rules | 0.78 [0.76, 0.79] | 0.44 [0.39, 0.48] | 0.24 [0.22, 0.26] | 0.48 [0.46, 0.50] |
| XGBoost | 0.88 [0.87, 0.89] | 0.61 [0.55, 0.67] | 0.09 [0.08, 0.11] | 0.53 [0.51, 0.55] |
| TabPFN (3,000-row context) | 0.88 [0.87, 0.89] | 0.66 [0.60, 0.72] | 0.05 [0.03, 0.07] | 0.53 [0.51, 0.55] |
| TabPFN (full context) | 0.89 [0.88, 0.90] | 0.67 [0.60, 0.74] | 0.06 [0.05, 0.07] | 0.54 [0.51, 0.56] |

**Candidate level** (16,261 candidate rows; macro F1 over no event, pass, shot and other):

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

Each repeat holds out one match and draws nested training subsets from the other six, the same for every model. In the shaded region TabPFN sees a class-stratified subsample (the CPU context cap), while XGBoost and the rules see every row. Numbers: [learning-curve table](#learning-curve-numbers).

### Detected events on a held-out match

![Animated pitch: a passage of a held-out match with labelled events as rings and TabPFN's detected events as filled dots, plus a timeline](figures/detected_events.gif)

Out-of-sample predictions of TabPFN (3,000-row context) on a held-out match. The passage was chosen by a fixed rule from the labels and tracking only, never from the predictions (`select_clip_window` in [`visualize.py`](src/tracking_events/visualize.py)); [still frame](figures/detected_events_still.png).

## What to take from it, and what not to

- **Passes are the benchmark, shots are indicative, "other" is not solved.** Shots are rare, so their intervals are wide. "Other" (duels, tackles, clearances, recoveries, deflections and other ball contacts) keeps the noisy event clock ([the label-clock problem](#the-label-clock-problem-and-two-label-variants)) and pulls every macro F1 down.
- **Candidate recall against the `synced` labels is high partly by construction:** the synchronisation moves labels onto kicks, the kind of moment the detector looks for. The raw-clock recall (detector-independent) and the per-half-offset recall (one constant per half, fitted to pass-candidate coincidences, so not strictly independent; a held-out check shows the effect is small) miss the plan's target ([variants table](#the-label-clock-problem-and-two-label-variants)).
- **Labels use event information; the models never do.** The synchronisation reads each event's time and named player plus the tracking; the models read only the tracking features in [`features.py`](src/tracking_events/features.py).
- **Some passes and shots could not be synchronised** and keep the per-half-offset time; those still matched to a candidate by time probably sit on a wrong touch (counts in the variants table).
- **The two label variants are not directly comparable** (different tolerances, labels on different touches): compare the ranking of the models across variants, not the values.
- **The learned models' advantage depends on labels placed on the kick.** On the noisier raw-clock labels they do not beat the rule baseline (see the ranking under the [variants table](#the-label-clock-problem-and-two-label-variants)).
- **Thresholds were chosen with all 7 matches in view.** The detector and the synchronisation are rule-based and touch neither features nor models, but were tuned on the evaluated matches.
- **Only 7 matches, 14 halves:** the bootstrap intervals are approximate and slightly too narrow.
- **TabPFN ran on CPU with a 3,000-row context cap** (stratified subsample above it). "TabPFN (full context)" covers the leave-one-match-out folds only; uncapped learning curves would need a GPU.
- **XGBoost's inner cross-validation is not grouped by match.** This affects only which of four fixed configurations is chosen, never the held-out match.
- **TabPFN v3.5 weights are under a non-commercial licence** ([licences](#data-citation-and-licences)): this is a research comparison, not a product.

## Method

Every function, class and method of the code is explained with executed examples in the [function guide](docs/guide/README.md), which also follows one real pass through the whole pipeline.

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

This is the main engineering finding. The event feed's timestamps scatter substantially around the touch they describe (numbers in the variants block below): the event clock is offset from the tracking by a different amount in each match half, the offset drifts within a half, and set pieces are logged before the ball is played. Against the event clock, even after a per-half offset, the plan's target of 95% of passes and shots with a candidate within 0.5 s is missed by a wide margin, and loosening the detector does not help: it already finds almost every kick the synchronisation identifies (kick recall below). A label 1 s late is often nearer to the reception than to the pass, so a plain tolerance puts labels on the wrong touch. The guide's page [Label clocks: rawclock and synced side by side](docs/guide/label_clocks.md) works through the problem and both variants step by step on real data.

The classes are pass (including crosses and set-piece passes: throw-ins, corners, free kicks, goal kicks and kick-offs), shot, other (duels, tackles, clearances, recoveries, deflections and other ball contacts) and no event. Two label variants are therefore built on the same candidates and features ([`labels.py`](src/tracking_events/labels.py), [`build_dataset.py`](src/tracking_events/build_dataset.py)):

- **`synced` (primary, tolerance 0.5 s).** A constant offset is estimated per match half (the offset that lines up most passes with a candidate where the named passer is at the ball); then each pass and shot is moved onto the kick made by the player the event names (the ball leaves that player at speed, searched within ±3 s of the offset time). This per-event move reads only the event and the tracking, never the candidates; the per-half offset that centres its search window does read them. "Other" events are not synchronised (the kick rule is built for passes and shots, and duels carry no player id), so they stay on the per-half-offset clock.
- **`rawclock` (tolerance 1.0 s).** Per-half offset only, with the tolerance widened to 1.0 s: the plan's fallback for a low label matching rate, with the offset per half instead of per match.

Candidates are matched one-to-one to labelled events (maximum matching, then minimum total time difference); unmatched candidates are "no event", unmatched events are end-to-end misses. Rules, XGBoost and capped TabPFN are scored on both variants; the uncapped TabPFN and the learning curves use the primary variant only.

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

Ranking by point estimate (to 3 decimals). On the `synced` labels a learned model scores highest on all 4 metrics (TabPFN (3,000-row context) on end-to-end pass F1, end-to-end macro F1 and candidate pass F1; XGBoost on candidate macro F1). On the `rawclock` labels the ranking reverses: the rule baseline scores above both learned models on 4 of 4 metrics.

*Complete (`rawclock`): every model listed has all 7 folds.*

Why two variants: how many labelled passes and shots have a candidate nearby, on each label clock (all 7 matches pooled; `results/candidate_recall.json`).

| Passes and shots | within 0.5 s | within 1.0 s |
| --- | ---: | ---: |
| Candidate recall, raw event clock (detector-independent) | 65.2% | 88.2% |
| Candidate recall, per-half offset (`rawclock` labels; offset fitted to candidates) | 67.8% | 88.8% |
| Candidate recall, synchronised (`synced` labels; high partly by construction) | 95.1% | 97.0% |
| Candidate recall, shots only, synchronised | 81.3% | 85.4% |
| One-to-one label matching rate, per-half offset | 66.4% | 86.3% |
| One-to-one label matching rate, synchronised | 93.9% | 95.7% |

- Held-out check of the per-half offset, passes only so that the three numbers are comparable (each of the 6,062 passes scored once): with the offset fitted on every other pass and scored on the rest, both ways round, 66.5% / 89.3% of passes have a candidate within 0.5 s / 1.0 s; with the offset fitted on all passes (in sample) 68.4% / 89.4%; with no offset 65.7% / 88.8%. Fitting the offset to the candidates adds little, so the per-half-offset recall is nearly, but not strictly, detector-independent.
- Per-half clock offsets range from -0.88 s to +1.20 s; the two halves of one match differ by up to 1.60 s.
- Synchronised onto their own player's kick: 5,555 of 6,062 passes (91.6%) and 127 of 171 shots (74.3%); the rest keep the per-half-offset time.
- Of the 551 passes and shots that could not be synchronised, 216 are still matched to a candidate by time in the `synced` variant, probably often on a wrong touch (derived from `matching` and `variants.agreement`).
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

[`models.py`](src/tracking_events/models.py) puts three models behind one interface; all receive the same 33 features (the rules use seven of them).

- **Rules.** The plan's baseline (ball heading to goal above a speed threshold means shot; a possession change means pass, read here as: the nearest player changes within 1 s and the ball leaves fast, a tracking proxy, since the feed's possession flag is not used) plus one rule for "other" (an opponent reaches the ball almost at once). Five thresholds are chosen per training set from a fixed grid by training macro F1, so the baseline is not a straw man.
- **XGBoost.** A fixed grid of four configurations, selected by stratified 3-fold CV on the training rows, then refit on all of them.
- **TabPFN (3,000-row context).** No tuning: library defaults on CPU with a fixed seed. Training sets above the cap are subsampled, stratified by class. **TabPFN (full context)** is the same without the cap, run on the leave-one-match-out folds only.

### Evaluation

[`evaluate.py`](src/tracking_events/evaluate.py) and [`run_experiments.py`](src/tracking_events/run_experiments.py):

- **Leave-one-match-out** over the 7 matches: no match is ever in both training and test.
- **Candidate level:** per-class precision, recall and F1 over all candidate rows pooled over the folds; macro F1 over no event, pass, shot and other. **End to end:** labelled events matched one-to-one to candidates predicted as their class within the tolerance; events without any candidate are misses; macro F1 over pass, shot and other.
- **Intervals:** percentile bootstrap resampling match halves. Model differences are paired: both models are scored on the same resampled halves.
- **Learning curves:** macro F1 (and pass F1) against the number of training rows and the number of training matches. Each repeat holds out one match (balanced: each match is held out once before any is held out twice) and draws nested training subsets from the other six, identical for every model. The order in which matches are held out is drawn at random, and with more repeats than matches some repeats share a held-out match: at the full-data size such repeats are identical, and at a smaller size they coincide when they happen to draw the same training data. The [learning-curve table](#learning-curve-numbers) names the repeats that coincide and counts each distinct split once in repeats won. The plan's target is 10 repeats; tables use only repeats that every compared model has finished.

#### Per-class precision and recall

<!-- BEGIN GENERATED: per_class_table -->

Per class, primary `synced` labels (tolerance 0.5 s), pooled over the held-out matches. Each cell: precision / recall / F1. Support: labelled events (end to end) or candidate rows (candidate level).

**End to end:**

| Class (support) | Rules | XGBoost | TabPFN (3,000-row context) | TabPFN (full context) |
| --- | ---: | ---: | ---: | ---: |
| pass (6,062) | 0.79 / 0.76 / 0.78 | 0.89 / 0.88 / 0.88 | 0.89 / 0.88 / 0.88 | 0.89 / 0.88 / 0.89 |
| shot (171) | 0.46 / 0.42 / 0.44 | 0.77 / 0.50 / 0.61 | 0.78 / 0.57 / 0.66 | 0.73 / 0.61 / 0.67 |
| other (3,083) | 0.27 / 0.21 / 0.24 | 0.43 / 0.05 / 0.09 | 0.47 / 0.03 / 0.05 | 0.50 / 0.03 / 0.06 |

**Candidate level:**

| Class (support) | Rules | XGBoost | TabPFN (3,000-row context) | TabPFN (full context) |
| --- | ---: | ---: | ---: | ---: |
| no event (9,047) | 0.90 / 0.78 / 0.84 | 0.86 / 0.92 / 0.89 | 0.85 / 0.93 / 0.89 | 0.86 / 0.94 / 0.89 |
| pass (5,713) | 0.78 / 0.80 / 0.79 | 0.88 / 0.93 / 0.90 | 0.88 / 0.93 / 0.90 | 0.88 / 0.93 / 0.91 |
| shot (138) | 0.45 / 0.50 / 0.47 | 0.75 / 0.60 / 0.67 | 0.75 / 0.68 / 0.71 | 0.71 / 0.74 / 0.73 |
| other (1,363) | 0.20 / 0.35 / 0.25 | 0.37 / 0.10 / 0.16 | 0.41 / 0.06 / 0.10 | 0.45 / 0.06 / 0.11 |

*Complete: every model listed has all 7 folds.*

<!-- END GENERATED: per_class_table -->

![Leave-one-match-out F1 per class with bootstrap intervals, candidate level and end to end, for Rules, XGBoost and TabPFN](figures/results_overview.png)

![Paired differences TabPFN minus XGBoost: leave-one-match-out with bootstrap intervals, and per learning-curve size with repeats won, each distinct split counted once where repeats coincide](figures/paired_difference.png)

#### Paired differences

<!-- BEGIN GENERATED: paired_table -->

Paired differences on the same held-out matches (`synced` labels); the bootstrap resamples match halves and uses the same draws for both models. Difference: first minus second. A 95% interval that contains 0 means no clear difference.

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
| TabPFN (full context) minus XGBoost | end-to-end pass F1 | 0.888 | 0.882 | +0.006 | [+0.002, +0.009] | full context ahead |
| TabPFN (full context) minus XGBoost | end-to-end macro F1 | 0.537 | 0.529 | +0.009 | [-0.007, +0.028] | no clear difference |
| TabPFN (full context) minus XGBoost | candidate-level pass F1 | 0.908 | 0.902 | +0.005 | [+0.002, +0.009] | full context ahead |
| TabPFN (full context) minus XGBoost | candidate-level macro F1 | 0.659 | 0.655 | +0.004 | [-0.010, +0.019] | no clear difference |

*Based on the folds listed in `results/lomo_metrics.json` (`paired.*.folds`).*

<!-- END GENERATED: paired_table -->

#### Learning-curve numbers

<!-- BEGIN GENERATED: learning_curve_table -->

**By training rows** (10 of 10 planned repeats, the repeats complete for every model shown; candidate level, `synced` labels; mean ± std over repeats):

| Training size | Rules macro F1 | XGBoost macro F1 | TabPFN (3,000-row context) macro F1 | TabPFN (3,000-row context) minus XGBoost (macro) | Repeats won by TabPFN (3,000-row context) | Rules pass F1 | XGBoost pass F1 | TabPFN (3,000-row context) pass F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 rows | 0.582 ± 0.024 | 0.464 ± 0.041 | 0.500 ± 0.062 | +0.036 ± 0.034 | 8 of 10 | 0.791 ± 0.030 | 0.821 ± 0.039 | 0.857 ± 0.019 |
| 300 rows | 0.579 ± 0.021 | 0.559 ± 0.054 | 0.592 ± 0.045 | +0.034 ± 0.049 | 8 of 10 | 0.784 ± 0.021 | 0.862 ± 0.027 | 0.884 ± 0.017 |
| 1,000 rows | 0.582 ± 0.018 | 0.576 ± 0.043 | 0.601 ± 0.034 | +0.025 ± 0.046 | 6 of 10 | 0.786 ± 0.022 | 0.879 ± 0.019 | 0.894 ± 0.015 |
| 3,000 rows | 0.578 ± 0.015 | 0.623 ± 0.034 | 0.630 ± 0.029 | +0.007 ± 0.017 | 7 of 10 | 0.785 ± 0.021 | 0.896 ± 0.017 | 0.906 ± 0.016 |
| all (13,946 rows) | 0.588 ± 0.019 | 0.652 ± 0.025 | 0.643 ± 0.011 | -0.009 ± 0.018 | 3 of 7 distinct | 0.788 ± 0.020 | 0.906 ± 0.017 | 0.907 ± 0.015 |

*Repeats used: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which cover exactly these repeats; pass F1 computed from the per-repeat `rows`).*

*Repeated splits. At all rows, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2 respectively (identical held-out match, training size and stored scores for every model), so this size has 7 distinct splits; TabPFN (3,000-row context) wins 3 of the 7 distinct splits. The means ± std in that row are over all 10 repeats and so include the 3 repeated splits.*

*Beyond 3,000 training rows TabPFN is fitted on a class-stratified 3,000-row subsample, while XGBoost and the rules see every row.*

**By training matches** (10 of 10 planned repeats, the repeats complete for every model shown; candidate level, `synced` labels; mean ± std over repeats):

| Training size | Rules macro F1 | XGBoost macro F1 | TabPFN (3,000-row context) macro F1 | TabPFN (3,000-row context) minus XGBoost (macro) | Repeats won by TabPFN (3,000-row context) | Rules pass F1 | XGBoost pass F1 | TabPFN (3,000-row context) pass F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 match (2,372 rows) | 0.591 ± 0.024 | 0.616 ± 0.045 | 0.627 ± 0.046 | +0.011 ± 0.013 | 9 of 10 | 0.785 ± 0.022 | 0.890 ± 0.018 | 0.902 ± 0.017 |
| 2 matches (4,666 rows) | 0.590 ± 0.023 | 0.645 ± 0.025 | 0.627 ± 0.030 | -0.018 ± 0.026 | 3 of 10 | 0.786 ± 0.022 | 0.896 ± 0.015 | 0.901 ± 0.018 |
| 3 matches (7,111 rows) | 0.588 ± 0.018 | 0.645 ± 0.018 | 0.627 ± 0.026 | -0.018 ± 0.022 | 2 of 10 | 0.787 ± 0.020 | 0.900 ± 0.016 | 0.906 ± 0.015 |
| 4 matches (9,420 rows) | 0.587 ± 0.018 | 0.637 ± 0.027 | 0.635 ± 0.023 | -0.002 ± 0.032 | 3 of 10 | 0.786 ± 0.021 | 0.900 ± 0.016 | 0.903 ± 0.016 |
| 5 matches (11,710 rows) | 0.590 ± 0.015 | 0.649 ± 0.025 | 0.650 ± 0.032 | +0.001 ± 0.038 | 4 of 9 distinct | 0.786 ± 0.021 | 0.904 ± 0.017 | 0.905 ± 0.013 |
| 6 matches (13,946 rows) | 0.588 ± 0.019 | 0.652 ± 0.025 | 0.643 ± 0.011 | -0.009 ± 0.018 | 3 of 7 distinct | 0.788 ± 0.020 | 0.906 ± 0.017 | 0.907 ± 0.015 |

*Repeats used: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 (macro F1 from the file's `summary` / `paired_tabpfn_minus_xgboost` entries, which cover exactly these repeats; pass F1 computed from the per-repeat `rows`).*

*Repeated splits. At 5 matches, repeat 7 coincides with repeat 0 (identical held-out match, training size and stored scores for every model), so this size has 9 distinct splits; TabPFN (3,000-row context) wins 4 of the 9 distinct splits. The means ± std in that row are over all 10 repeats and so include the repeated split. At 6 matches, repeats 7, 8 and 9 coincide with repeats 0, 1 and 2 respectively (identical held-out match, training size and stored scores for every model), so this size has 7 distinct splits; TabPFN (3,000-row context) wins 3 of the 7 distinct splits. The means ± std in that row are over all 10 repeats and so include the 3 repeated splits.*

*From 2 matches on (more than 3,000 training rows) TabPFN is fitted on a class-stratified 3,000-row subsample, while XGBoost and the rules see every row.*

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

The two learned models agree on most candidates and fail on largely the same ones; most disagreements are about whether a candidate is an event at all (no event against pass or other). Candidates where only one model is right are crowded moments (more players and opponents near the ball, the ball in the air, possession changing): duels and contested balls, where a touch is ambiguous from positions alone. The confusion matrices show the same picture: passes are almost never predicted as shots, and the largest single error of both learned models is "other" predicted as "no event".

## Reproduce

**Prerequisites**

- Python 3.13 and [uv](https://github.com/astral-sh/uv). The results here come from a cloud machine with 4 CPU cores, about 16 GB of RAM and no GPU; parsing one match's tracking needs several GB of RAM.
- A Prior Labs account: sign in at platform.priorlabs.ai, accept the TabPFN model licence and create an API key ([`PLAN.md`](PLAN.md)). Put the key in the environment as `TABPFN_TOKEN` (headless machines also need `TABPFN_NO_BROWSER=1`; the run here also set `TABPFN_ALLOW_CPU_LARGE_DATASET=true`).
- Network access to `huggingface.co`, `*.huggingface.co` and `*.hf.co` (dataset mirror and TabPFN weights; large files are served from `*.hf.co`) and `api.priorlabs.ai` (licence check).
- About 1 GB of disk for the TabPFN weights and cache, several GB for the Python environment (uv installs the default PyTorch wheels, which include CUDA libraries), plus room for the data under `data/`.
- Package versions are not pinned (`pyproject.toml` has no pins and there is no lockfile). To reproduce exactly, install the versions listed in the [run configuration](#run-configuration).

**Steps**

```bash
make setup         # .venv with Python 3.13 and the package (uv)
make preflight     # one match loads through kloppy; TabPFN fits a small random table
make data          # download the 7 matches, cache them as parquet under data/
make dataset       # candidates + labels (both variants) + features -> data/dataset*.parquet
make experiments   # all models, LOMO + learning curves -> results/*.json (scripts/run_full.sh)
make figures       # figures and the pitch animation -> figures/
make readme        # regenerate every number in this README from results/*.json
make test          # unit tests, including slow model tests that fit TabPFN (token and network needed)
```

`make experiments` runs `scripts/run_full.sh`, which is ordered so that a complete if coarser set of results exists early: leave-one-match-out, learning curves at the plan's fallback number of repeats, the `rawclock` variant, uncapped TabPFN, then the learning curves extended to the plan's full number of repeats. Every finished fold and learning-curve point is cached under `results/cache/` (git-ignored), so an interrupted run resumes where it stopped. Cache names do not encode code changes: after changing model code, clear the cache with `make clean` (it also removes the derived dataset files); then rerun `make dataset`. Measured wall times per stage are in the [run configuration](#run-configuration). Do not run the experiments with `python -O`: the leakage guards are assertions. `python -m tracking_events.readme_tables --check` exits non-zero if any generated block in this README is out of date.

**What is cached where.** Raw and derived data live under `data/`, which is git-ignored, as are `results/cache/` and `logs/`. TabPFN weights live in TabPFN's own cache outside the repository (`~/.cache/tabpfn/`). Raw data, model weights and the API token are never committed. The tabpfn library reads the token from the environment and also stores a copy in `~/.cache/tabpfn/auth_token` (outside the repository); delete that file and revoke the key when you are done.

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

| Stage | Wall time | Runs |
| --- | ---: | ---: |
| `lomo` | 25 min | 1 |
| `curve_rows` | 62 min | 2 |
| `curve_matches` | 110 min | 2 |
| `rawclock` | 14 min | 1 |
| `tabpfn_full` | 44 min | 1 |

*Total: 4.2 h.*

<!-- END GENERATED: setup_table -->

kloppy 3.19.1 was used for loading (not recorded in `run_config.json`; see [`NOTES.md`](NOTES.md)).

## Deviations from the plan

The full log of decisions, review outcomes and bug fixes is [`NOTES.md`](NOTES.md). The deviations:

1. **Two match IDs in the plan do not exist** in the open dataset; `J03WQQ` and `J03WR9` replace them (`schema.MATCH_IDS`).
2. **Per-event label synchronisation is the primary label variant.** The plan's fallback for clock drift (offset plus a 1.0 s tolerance) is kept as the `rawclock` robustness check; see [the label-clock problem](#the-label-clock-problem-and-two-label-variants).
3. **The 95% candidate-recall target is met only against synchronised labels** (pooled passes and shots; shots alone miss it even on synchronised labels), not on the raw event clock or the per-half-offset clock.
4. **The clock offset is estimated per match half, not per match** as the plan's fallback says; the two halves of one match can differ substantially (offsets under the variants table).
5. **Too few shots for stable scores**, so passes are the headline class and shots are reported with wide intervals (the plan's fallback).
6. **TabPFN's context is capped at 3,000 rows on CPU** (the plan's own CPU assumption); an uncapped TabPFN is run on the leave-one-match-out folds to show what the cap costs.
7. **The rule baseline has a rule for "other"** in addition to the pass and shot rules the plan names, and its thresholds are fitted per training set.
8. **Held-out matches in the learning curve are balanced** across repeats rather than drawn freely (the plan does not say which match is held out).
9. **The detector's acceleration threshold was lowered from the first implementation's default of 15 m/s² to 10 m/s²** (the plan's fallback for low candidate recall: loosen thresholds). The plan itself gives no value for this threshold.
10. **Events logged within one frame of each other are merged into one scoring event**, since one touch can carry only one label.
11. **"Other" covers more event types than the plan's duel, clearance and tackle:** also recoveries, deflections and other ball actions.
12. **Learning curves run on the primary label variant only** (compute).
13. **Per-class precision and recall** are reported under [Evaluation](#per-class-precision-and-recall) from `results/lomo_metrics.json`, not in the lead table, which shows F1.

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
docs/guide/          function guide: every function explained with executed examples (generated by tools/build_md.py)
results/             result JSON and Markdown summaries (committed); results/cache/ is git-ignored
figures/             committed figures and animation
.claude/agents/      the builder and reviewer sub-agent definitions used to build this repository
Makefile             make setup / data / dataset / experiments / figures / readme / test / clean
pyproject.toml       package metadata and unpinned dependencies
PLAN.md, NOTES.md    the plan and the log of decisions and deviations
KICKOFF.md           the kickoff prompt of the build session
```

## Data, citation and licences

**Data.** IDSSE open dataset of 7 matches of the German Bundesliga and 2. Bundesliga, with TRACAB optical tracking at 25 fps and synchronised official event data, released under the Creative Commons Attribution 4.0 licence (CC-BY 4.0). It is downloaded through kloppy from the mirror [pysport/idsse-data on Hugging Face](https://huggingface.co/datasets/pysport/idsse-data). If you use the data, cite:

> Bassek, M., Rein, R., Weber, H. et al. An integrated dataset of spatiotemporal and event data in elite soccer. *Scientific Data* 12, 195 (2025). https://doi.org/10.1038/s41597-025-04505-y

**TabPFN** is by Prior Labs ([github.com/PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)). The `tabpfn` Python package is under the Apache 2.0 licence. The weights used here are `tabpfn-v3.5-20260909` (TabPFN v3.5, exact package and weights versions in the [run configuration](#run-configuration)); their model card on Hugging Face ([Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5)) gives the licence as `tabpfn-3-5-license-v1.0`, which the `LICENSE` file of that model repository names the "TABPFN-3.5 Non-Commercial License". The model card states: "The key restriction is that the model, its derivatives, and its outputs cannot be used for any commercial or production purpose. This includes, but is not limited to, revenue-generating products, competitive benchmarking for procurement, client deliverables, or using the model’s results for internal commercial decision-making." Prior Labs' [licensing FAQ](https://docs.priorlabs.ai/models#tabpfn-model-license) confirms that results and papers that use TabPFN may be published, and says of model outputs: "Outputs are yours, but they can only be used for non-commercial evaluation and research." Anyone reusing this pipeline commercially needs a commercial TabPFN licence ([Prior Labs sales contact](https://priorlabs.ai/contact), [pricing](https://priorlabs.ai/pricing)) or another model.

**Other software.** [kloppy](https://github.com/PySport/kloppy) (BSD 3-Clause) for loading the data and [XGBoost](https://github.com/dmlc/xgboost) (Apache 2.0) for the boosting baseline.

**This repository.** The code is under the MIT licence ([`LICENSE`](LICENSE)). That licence covers the code only. The committed results and figures are derived from the IDSSE dataset (CC-BY 4.0, cite as above) and in part from TabPFN v3.5 predictions, so the attribution requirement of the data and the non-commercial restriction on TabPFN outputs still apply to them.
