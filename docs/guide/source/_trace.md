# MODULE trace

## ENTRY trace
line: 1
kind: function

**1. The data layer** hands back one match as a `MatchData`: a table with one row per frame, an array of player positions, and the event list. The event feed says that an away player made a pass 17.745 s into the first half.

```python run
import numpy as np
import pandas as pd
from tracking_events.data import load_match

pd.set_option("display.width", 110)
match = load_match("J03WPY")
print("frames:", match.frames.shape, "| player_xy:", match.player_xy.shape, "| events:", len(match.events))

event = match.events[match.events.event_id == "18237400000012"]
print(event[["event_id", "period_id", "t", "event_type", "team", "player_id", "result"]].to_string(index=False))
```

**2. The tracking around that time.** At 25 frames per second, 17.745 s is frame 444. There the ball lies almost still at the passer's feet (0.4 m/s, 0.24 m away). The kick comes two thirds of a second later, at frame 460: within a few frames the ball goes from about 1 m/s to 14 m/s and leaves the passer. This gap between the event clock and the tracking is the label-clock problem.

```python run
from tracking_events.candidates import ball_kinematics

kin = ball_kinematics(match)
passer = match.player_ids.index("DFL-OBJ-002FYC")
rows = [444, 452, 456, 458, 459, 460, 461, 462, 464, 468]
view = kin.loc[rows, ["frame_idx", "t", "x", "y", "speed_before", "speed_after", "accel"]].copy()
view["passer_to_ball_m"] = np.hypot(*(match.player_xy[rows, passer] - view[["x", "y"]].to_numpy()).T)
print(view.round(2).to_string(index=False))
```

`speed_before` and `speed_after` are the ball's mean speed over the 0.2 s before and after a frame, in m/s. `accel` is how hard the velocity changes between the two, in m/s². It peaks at frame 460.

**3. The candidate detector** looks only at the tracking. It proposes frame 460 as a ball touch, and four more touches within a few seconds of it.

```python run
from tracking_events.candidates import find_candidates

cands = find_candidates(match)
print(len(cands), "candidates in this match")
near = cands[cands.frame_idx.between(380, 520)]
print(near[["frame_idx", "t", "cand_accel", "cand_dir_change_deg", "cand_player_dist"]].round(2).to_string(index=False))
```

**4. The labelling** first shifts the event by the clock offset of this half (−0.08 s) and then moves it onto the passer's kick at 18.40 s, 0.735 s later. Now the event and candidate 460 coincide, so that candidate gets the label `pass`. Without this step the nearest candidate to the event would have been 440, a touch before the pass. The other candidates have no event and become `no_event` (494 is most likely the reception, which is not an event in this scheme).

```python run
events = pd.read_parquet("data/events_labelled.parquet")
print(events[events.event_id == "18237400000012"]
      [["event_id", "t_raw", "t_aligned", "t", "sync_shift_s", "synced", "label_name"]].to_string(index=False))

dataset = pd.read_parquet("data/dataset.parquet")
mine = dataset[(dataset.match_id == "J03WPY") & dataset.frame_idx.between(380, 520)]
print()
print(mine[["frame_idx", "t", "label", "label_name", "event_id", "event_dt"]].to_string(index=False))
```

**5. The features** describe each candidate with 33 numbers computed from the tracking within 2 s of it. A few of them for frame 460:

```python run
from tracking_events.features import FEATURE_NAMES

row = dataset[(dataset.match_id == "J03WPY") & (dataset.frame_idx == 460)]
print(len(FEATURE_NAMES), "features per candidate. Some of them for frame 460:")
some = ["ball_speed_before", "ball_speed_after", "ball_direction_change_deg", "nearest_player_dist",
        "nearest_opponent_dist", "goal_dist", "same_team_nearest_2s", "ball_displacement_2s"]
print(row[some].round(2).T.rename(columns=lambda c: "value").to_string())
```

**6. A model** is trained on the candidates of the six other matches and asked about this one. Here the rule baseline, which takes a fraction of a second to fit. It says pass.

```python run
from tracking_events.models import RulesModel
from tracking_events.schema import CLASS_NAMES

train = dataset[dataset.match_id != "J03WPY"]
model = RulesModel().fit(train, train.label.to_numpy())
proba = model.predict_proba(mine)
print("columns:", CLASS_NAMES)
for frame, p in zip(mine.frame_idx, proba):
    print(f"frame {frame}: {p}  ->  {CLASS_NAMES[int(p.argmax())]}")
```

**7. The evaluation** compares predictions and labels over all candidates of the held-out match, repeats this with each of the 7 matches held out in turn, and reports F1 scores with 95% intervals. The committed result for passes, scored end to end:

```python run
import json

lomo = json.load(open("results/lomo_metrics.json"))
models = lomo["variants"]["synced"]["models"]
for name in ["rules", "xgboost", "tabpfn", "tabpfn_full"]:
    c = models[name]["end_to_end"]["per_class"]["pass"]
    lo, hi = c["f1_ci95"]
    print(f"{name:12} found {c['tp']:,} of {c['support']:,} passes, {c['fp']:,} false alarms"
          f"   F1 = {c['f1']:.3f}  [{lo:.3f}, {hi:.3f}]")
```
