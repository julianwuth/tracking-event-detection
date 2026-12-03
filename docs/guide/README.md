# Function guide

Every function, class and method of this repository, explained in plain words. Each entry says what the code does, then shows a small input and the output the code really produced for it, with the steps in between where they help.

- **423** functions, classes and methods
- **593** examples executed against the code
- **396** tests and test helpers summarised, one line each

The pages are generated: see [How this guide is built](#how-this-guide-is-built). Line numbers and source links refer to the code as of commit `af40cc1`.

## Where to start

- [The pipeline, module by module](#the-pipeline-module-by-module): which module does what, with a link to each page.
- [One real pass, followed through every step](#one-real-pass-followed-through-every-step): the whole pipeline on a single event.
- [Label clocks: rawclock and synced side by side](label_clocks.md): why the event times cannot be used as they are, how candidates are found, and how the two label variants differ.
- [Words the entries use](#words-the-entries-use): a glossary.

## What the repository does

The project asks how well passes, shots and other on-ball events of a football match can be detected from *tracking data* alone, that is from the positions of the 22 players and the ball, recorded 25 times per second. It does this in two steps. First, physics rules find the moments at which somebody probably touched the ball (the *candidates*). Then a classifier decides for each candidate whether it was a pass, a shot, another kind of event, or nothing. Three classifiers are compared: hand-written rules, XGBoost, and TabPFN.

The human-annotated event list that comes with each match is used only to create the training labels and to score the result. The models never see it.

## The pipeline, module by module

The modules run in this order. Each row is one `make` target or one step inside it.

| Step | Module | Reads | Produces |
| ---: | --- | --- | --- |
| 1 | [`data`](data.md) | The open Bundesliga dataset (7 matches) | One `MatchData` per match, cached under `data/`: frames, player positions, events, all in metres on one clock |
| 2 | [`candidates`](candidates.md) | Tracking of one match | A table of candidate ball-touch frames |
| 3 | [`labels`](labels.md) | Candidates and the event list | A class for every candidate (`no_event`, `pass`, `shot`, `other`) and the list of labelled events |
| 4 | [`features`](features.md) | Tracking within 2 s of each candidate | One row of numbers per candidate (ball speed, nearest players, distance to goal, …) |
| 5 | [`build_dataset`](build_dataset.md) | Steps 2 to 4 for every match | `data/dataset.parquet` and the candidate-recall report |
| 6 | [`models`](models.md) | Feature rows and labels of the training matches | Class probabilities for the candidates of the held-out match |
| 7 | [`evaluate`](evaluate.md) | Predictions and labels | Train and test splits, F1 scores, confidence intervals, learning curves |
| 8 | [`run_experiments`](run_experiments.md) | The dataset, the models, the harness | `results/*.json` |
| 9 | [`visualize`](visualize.md) | `results/*.json`, one cached match | `figures/*.png` and the animated pitch |
| 10 | [`readme_tables`](readme_tables.md) | `results/*.json` | Every number, table and result sentence in `README.md` |

[`schema`](schema.md) holds the constants and conventions all of them share. Three small scripts sit outside the package: [`preflight`](preflight.md), [`preflight_timing`](preflight_timing.md) and [`run_full`](run_full.md).

All pages:

| Page | File | Role | Definitions |
| --- | --- | --- | ---: |
| [`schema`](schema.md) | `src/tracking_events/schema.py` | Shared constants and the MatchData container | 4 |
| [`data`](data.md) | `src/tracking_events/data.py` | Download, convert and cache the matches | 35 |
| [`candidates`](candidates.md) | `src/tracking_events/candidates.py` | Find ball-touch moments with physics rules | 12 |
| [`labels`](labels.md) | `src/tracking_events/labels.py` | Put event labels on the candidates | 24 |
| [`features`](features.md) | `src/tracking_events/features.py` | Describe each candidate with numbers | 10 |
| [`build_dataset`](build_dataset.md) | `src/tracking_events/build_dataset.py` | Assemble the modelling tables | 31 |
| [`models`](models.md) | `src/tracking_events/models.py` | Rules, XGBoost and TabPFN classifiers | 30 |
| [`evaluate`](evaluate.md) | `src/tracking_events/evaluate.py` | Splits, scores and confidence intervals | 30 |
| [`run_experiments`](run_experiments.md) | `src/tracking_events/run_experiments.py` | Run every experiment, write results | 63 |
| [`visualize`](visualize.md) | `src/tracking_events/visualize.py` | Figures and the pitch animation | 78 |
| [`readme_tables`](readme_tables.md) | `src/tracking_events/readme_tables.py` | Regenerate the README numbers | 102 |
| [`preflight`](preflight.md) | `scripts/preflight.py` | Check data and TabPFN are reachable | 2 |
| [`preflight_timing`](preflight_timing.md) | `scripts/preflight_timing.py` | Time TabPFN on CPU | 1 |
| [`run_full`](run_full.md) | `scripts/run_full.sh` | Run all experiment stages in order | 1 |

## One real pass, followed through every step

Before the single functions, here is the whole pipeline on one event of the match `J03WPY` (Fortuna Düsseldorf against 1. FC Nürnberg). Every block below was run on the real data.

**1. The data layer** hands back one match as a [`MatchData`](schema.md#MatchData): a table with one row per frame, an array of player positions, and the event list. The event feed says that an away player made a pass 17.745 s into the first half.

```python
import numpy as np
import pandas as pd
from tracking_events.data import load_match

pd.set_option("display.width", 110)
match = load_match("J03WPY")
print("frames:", match.frames.shape, "| player_xy:", match.player_xy.shape, "| events:", len(match.events))

event = match.events[match.events.event_id == "18237400000012"]
print(event[["event_id", "period_id", "t", "event_type", "team", "player_id", "result"]].to_string(index=False))
```

Output:

```text
frames: (146211, 8) | player_xy: (146211, 31, 2) | events: 1572
      event_id  period_id      t event_type team      player_id   result
18237400000012          1 17.745       pass away DFL-OBJ-002FYC COMPLETE
```

**2. The tracking around that time.** At 25 frames per second, 17.745 s is frame 444. There the ball lies almost still at the passer's feet (0.4 m/s, 0.24 m away). The kick comes two thirds of a second later, at frame 460: within a few frames the ball goes from about 1 m/s to 14 m/s and leaves the passer. This gap between the event clock and the tracking is the label-clock problem.

```python
from tracking_events.candidates import ball_kinematics

kin = ball_kinematics(match)
passer = match.player_ids.index("DFL-OBJ-002FYC")
rows = [444, 452, 456, 458, 459, 460, 461, 462, 464, 468]
view = kin.loc[rows, ["frame_idx", "t", "x", "y", "speed_before", "speed_after", "accel"]].copy()
view["passer_to_ball_m"] = np.hypot(*(match.player_xy[rows, passer] - view[["x", "y"]].to_numpy()).T)
print(view.round(2).to_string(index=False))
```

Output:

```text
 frame_idx     t     x      y  speed_before  speed_after  accel  passer_to_ball_m
       444 17.76 32.85 -29.61          0.44         1.14   3.93              0.24
       452 18.08 33.12 -29.33          1.19         0.92   1.92              0.50
       456 18.24 33.21 -29.20          1.04         2.90   9.73              0.59
       458 18.32 33.24 -29.15          0.87         8.39  38.16              0.61
       459 18.36 33.25 -29.12          0.81        11.30  53.03              0.63
       460 18.40 33.38 -29.04          1.34        13.64  61.72              0.74
       461 18.44 33.68 -28.87          2.90        14.90  60.11              1.05
       462 18.48 34.16 -28.62          5.47        15.08  48.11              1.55
       464 18.56 35.23 -28.03         11.30        14.38  15.44              2.75
       468 18.72 37.30 -26.92         14.75        12.87   9.64              5.11
```

`speed_before` and `speed_after` are the ball's mean speed over the 0.2 s before and after a frame, in m/s. `accel` is how hard the velocity changes between the two, in m/s². It peaks at frame 460.

**3. The candidate detector** looks only at the tracking. It proposes frame 460 as a ball touch, and four more touches within a few seconds of it.

```python
from tracking_events.candidates import find_candidates

cands = find_candidates(match)
print(len(cands), "candidates in this match")
near = cands[cands.frame_idx.between(380, 520)]
print(near[["frame_idx", "t", "cand_accel", "cand_dir_change_deg", "cand_player_dist"]].round(2).to_string(index=False))
```

Output:

```text
2340 candidates in this match
 frame_idx     t  cand_accel  cand_dir_change_deg  cand_player_dist
       411 16.44       32.69                33.58              0.82
       431 17.24       10.78                10.12              0.45
       440 17.60       12.27               142.76              0.24
       460 18.40       61.72                15.21              0.58
       494 19.76       41.92               122.21              0.66
```

**4. The labelling** first shifts the event by the clock offset of this half (−0.08 s) and then moves it onto the passer's kick at 18.40 s, 0.735 s later. Now the event and candidate 460 coincide, so that candidate gets the label `pass`. Without this step the nearest candidate to the event would have been 440, a touch before the pass. The other candidates have no event and become `no_event` (494 is most likely the reception, which is not an event in this scheme).

```python
events = pd.read_parquet("data/events_labelled.parquet")
print(events[events.event_id == "18237400000012"]
      [["event_id", "t_raw", "t_aligned", "t", "sync_shift_s", "synced", "label_name"]].to_string(index=False))

dataset = pd.read_parquet("data/dataset.parquet")
mine = dataset[(dataset.match_id == "J03WPY") & dataset.frame_idx.between(380, 520)]
print()
print(mine[["frame_idx", "t", "label", "label_name", "event_id", "event_dt"]].to_string(index=False))
```

Output:

```text
      event_id  t_raw  t_aligned    t  sync_shift_s  synced label_name
18237400000012 17.745     17.665 18.4         0.735    True       pass

 frame_idx     t  label label_name       event_id  event_dt
       411 16.44      0   no_event            NaN       NaN
       431 17.24      0   no_event            NaN       NaN
       440 17.60      0   no_event            NaN       NaN
       460 18.40      1       pass 18237400000012       0.0
       494 19.76      0   no_event            NaN       NaN
```

**5. The features** describe each candidate with 33 numbers computed from the tracking within 2 s of it. A few of them for frame 460:

```python
from tracking_events.features import FEATURE_NAMES

row = dataset[(dataset.match_id == "J03WPY") & (dataset.frame_idx == 460)]
print(len(FEATURE_NAMES), "features per candidate. Some of them for frame 460:")
some = ["ball_speed_before", "ball_speed_after", "ball_direction_change_deg", "nearest_player_dist",
        "nearest_opponent_dist", "goal_dist", "same_team_nearest_2s", "ball_displacement_2s"]
print(row[some].round(2).T.rename(columns=lambda c: "value").to_string())
```

Output:

```text
33 features per candidate. Some of them for frame 460:
                           value
ball_speed_before           1.01
ball_speed_after           14.38
ball_direction_change_deg  26.00
nearest_player_dist         0.64
nearest_opponent_dist       2.83
goal_dist                  90.56
same_team_nearest_2s        1.00
ball_displacement_2s       13.75
```

**6. A model** is trained on the candidates of the six other matches and asked about this one. Here the rule baseline, which takes a fraction of a second to fit. It says pass.

```python
from tracking_events.models import RulesModel
from tracking_events.schema import CLASS_NAMES

train = dataset[dataset.match_id != "J03WPY"]
model = RulesModel().fit(train, train.label.to_numpy())
proba = model.predict_proba(mine)
print("columns:", CLASS_NAMES)
for frame, p in zip(mine.frame_idx, proba):
    print(f"frame {frame}: {p}  ->  {CLASS_NAMES[int(p.argmax())]}")
```

Output:

```text
columns: ('no_event', 'pass', 'shot', 'other')
frame 411: [1. 0. 0. 0.]  ->  no_event
frame 431: [1. 0. 0. 0.]  ->  no_event
frame 440: [1. 0. 0. 0.]  ->  no_event
frame 460: [0. 1. 0. 0.]  ->  pass
frame 494: [1. 0. 0. 0.]  ->  no_event
```

**7. The evaluation** compares predictions and labels over all candidates of the held-out match, repeats this with each of the 7 matches held out in turn, and reports F1 scores with 95% intervals. The committed result for passes, scored end to end:

```python
import json

lomo = json.load(open("results/lomo_metrics.json"))
models = lomo["variants"]["synced"]["models"]
for name in ["rules", "xgboost", "tabpfn", "tabpfn_full"]:
    c = models[name]["end_to_end"]["per_class"]["pass"]
    lo, hi = c["f1_ci95"]
    print(f"{name:12} found {c['tp']:,} of {c['support']:,} passes, {c['fp']:,} false alarms"
          f"   F1 = {c['f1']:.3f}  [{lo:.3f}, {hi:.3f}]")
```

Output:

```text
rules        found 4,627 of 6,062 passes, 1,246 false alarms   F1 = 0.775  [0.759, 0.790]
xgboost      found 5,326 of 6,062 passes, 686 false alarms   F1 = 0.882  [0.871, 0.892]
tabpfn       found 5,345 of 6,062 passes, 687 false alarms   F1 = 0.884  [0.873, 0.894]
tabpfn_full  found 5,364 of 6,062 passes, 657 false alarms   F1 = 0.888  [0.876, 0.898]
```

## The coordinate system every module assumes

Positions are in metres with the origin at the centre spot. The data layer turns each half so that the home team always attacks towards +x. Time `t` is in seconds since the start of the half, for tracking and events alike.

![Pitch diagram: x from -52.5 to +52.5 m along the length, y from -34 to +34 m across the width, origin at the centre spot, home team attacks towards +x](img/pitch.svg)

## Words the entries use

| Term | Meaning |
| --- | --- |
| Tracking data, frame | The position of every player and of the ball, 25 times per second. One snapshot is a *frame*; `frame_idx` numbers the frames of a match from 0, and one frame lasts 0.04 s. |
| Event feed | The list of events a human operator logged for the match: type (pass, shot, tackle, …), time, team and usually the player. It is the source of the labels. |
| Period | A half of the match (`period_id` 1 or 2). Nothing is ever computed across the break between the halves. |
| Candidate | A frame at which the ball's velocity changes abruptly while a player is within 2 m of it. The detector proposes these as possible ball touches; the classifier then judges each one. |
| Classes | `no_event`, `pass` (crosses and set pieces included), `shot`, and `other` (duels, tackles, clearances and similar ball contacts). They are numbered 0 to 3 in this order everywhere. |
| The label-clock problem | The event feed's timestamps do not line up with the tracking: they are shifted by a different amount in each half, and they scatter. A label that is a second late sits nearer to the reception than to the pass. See [Label clocks](label_clocks.md). |
| `synced` and `rawclock` | Two ways of placing the labels. `synced` (the main one) moves each pass and shot onto the kick the named player makes in the tracking and matches within 0.5 s. `rawclock` only removes one constant offset per half and matches within 1.0 s. |
| Candidate level, end to end | Two ways of scoring. *Candidate level* asks whether each candidate got the right class. *End to end* asks whether each labelled event was found at the right time with the right class, so events the detector missed count as misses too. |
| Leave one match out | Each of the 7 matches is predicted by a model trained on the other 6, so no model is scored on a match it has seen. Often shortened to LOMO. |
| F1, macro F1 | F1 combines precision (how many detections were right) and recall (how many true events were found) into one number between 0 and 1. Macro F1 is the plain average of the per-class F1 values, so a rare class weighs as much as a common one. |
| Bootstrap interval | A range that shows how much a score would move with other matches. The 14 match halves are redrawn with replacement 1,000 times, the score is recomputed each time, and the middle 95% of those scores is reported. |
| Learning curve | The score as a function of how much training data a model gets: 100, 300, 1,000, … rows, or 1 to 6 matches. |
| XGBoost | Gradient-boosted decision trees, the standard strong baseline for tables of numbers. |
| TabPFN, context cap | A neural network pre-trained to classify small tables. It is not trained on the data; the training rows are handed to it as *context* at prediction time. On a CPU that context is capped at 3,000 rows here, and larger training sets are subsampled. |

## How to read an entry

- Under the name, the first code block is the signature copied from the code. The link next to the kind opens the file at that line.
- Each further Python block is an example that was executed when this guide was built. The block after **Output:** is what it printed. No output was typed by hand.
- Most pages start with a short **setup** section of imports and small helper functions. The examples of that page use its names.
- A linked name leads to that function's own entry.
- Names that start with an underscore are internal helpers. They are explained like the rest, because they are where most of the logic lives.

## How this guide is built

The pages in this folder are generated. Do not edit them by hand.

| Path | What it is |
| --- | --- |
| `source/NN_*.md` | The written explanations, one file per module or part of a module. Blocks fenced with ` ```python run ` are examples. |
| `source/_overview.md`, `source/_trace.md`, `source/_label_clocks.md` | The sources of this page, of the worked example above and of the label-clocks page. |
| `tools/build_md.py` | Runs every example and writes the pages and `img/`. |
| `tools/check_doc.py` | Checks one source file: every definition has an entry, line numbers match the code, every example runs. |

To rebuild after a change to the code or the sources, from the repository root:

```bash
make data dataset
.venv/bin/python docs/guide/tools/build_md.py
```

The examples read the cached matches and the tables under `data/`, and the committed files under `results/`. Two entries of the `models` page fit TabPFN on a few rows and need its weights. Example outputs are cached in `docs/guide/.cache/` (git-ignored); set `DOC_NOCACHE=1` to run everything again. The build exits with an error if an example fails or a definition has no entry.

Source format, briefly: `# MODULE <path>` starts a module, `## SETUP` holds code that runs before every example of that file, `## ENTRY <qualified name>` followed by `line:` and `kind:` starts one entry, and `# TESTS <path>` holds one bullet per test function.
