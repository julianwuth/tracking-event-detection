# Label clocks: rawclock and synced side by side

Why the event times cannot be used as they are, how candidates are found, and how each variant puts labels on them. Every output block was run on the real data. [Back to the guide](README.md)

## 1. The problem both variants try to solve

Each match comes as two separate recordings:

- **Tracking**: cameras measure where the ball and every player are, 25 times per second. Its clock is exact.
- **Event feed**: a human operator logs "pass by player X" or "shot by player Y" with a timestamp. This is the only record of *what* happened, so the training labels come from it.

To train a classifier, each event must be attached to the right ball touch in the tracking. The event timestamps are off in three ways:

1. **A constant shift per half.** The event clock starts at a different moment than the tracking clock, by a different amount in each half.
2. **Scatter around that shift.** After the per-half shift is removed, single events are still far from the kick they describe.
3. **Systematic effects.** The project's notes also report that the shift drifts within a half and that set pieces are logged before the ball is played.

The first two can be read off the labelled events of the 7 matches. `t_raw` is the logged time, `t_aligned` the time after the per-half shift, and `sync_shift_s` how far a pass or shot then still had to move to reach its kick.

```python
import numpy as np
import pandas as pd

pd.set_option("display.width", 110)
events = pd.read_parquet("data/events_labelled.parquet")

offset = (events.t_aligned - events.t_raw).round(2)
print("Shift per match half, in seconds:")
print(offset.groupby([events.match_id, events.period_id]).first().unstack().to_string())

moved = events[events.label_name.isin(["pass", "shot"]) & events.synced].sync_shift_s.abs()
print()
print(f"After that shift, a pass or shot is still {moved.median():.2f} s from its kick (median).")
print(f"More than 0.5 s away: {(moved > 0.5).mean():.0%}.   More than 1.0 s away: {(moved > 1.0).mean():.0%}.")
```

Output:

```text
Shift per match half, in seconds:
period_id     1     2
match_id             
J03WMX    -0.60 -0.28
J03WN1     0.24  0.04
J03WOH    -0.40  1.20
J03WOY     0.76 -0.08
J03WPY    -0.08 -0.88
J03WQQ     0.44 -0.40
J03WR9     0.40 -0.24

After that shift, a pass or shot is still 0.80 s from its kick (median).
More than 0.5 s away: 66%.   More than 1.0 s away: 40%.
```

This matters because touches follow each other quickly: a player controls the ball, kicks it a second later, and a teammate receives it a second after that. A label that is 0.8 s off often sits nearer to the wrong touch. The classifier is then taught that a control touch "is a pass" and that the real kick is "nothing".

## 2. The whole procedure at a glance

Two inputs meet in the attaching step: candidate touches from the tracking, and events from the feed.

| Step | `rawclock` | `synced` |
| --- | --- | --- |
| **A. Candidates** (tracking only) | Find the frames where a player probably touched the ball. 16,261 in the 7 matches | Same candidates, frame for frame |
| **B1. Events:** start | Event time as logged by the operator | Same |
| **B2.** Merge duplicates | Events logged within one frame of each other become one | Same |
| **B3.** Fix the clock per half | Add one constant offset per half | Same |
| **B4.** Fix each event | Nothing | Move each pass and shot onto the named player's kick |
| **C. Attach** events to candidates | One to one: most pairs first, then smallest total time difference. Limit **1.0 s** | Same matching. Limit **0.5 s** |
| **D. Leftovers** | Candidate without event becomes `no_event`; event without candidate is a miss | Same |

So `synced` is `rawclock` plus step B4, with a tighter limit in step C. `rawclock` makes up for the missing B4 by being more lenient about distance.

## 3. Step A: finding candidates (identical in both)

A touch changes the ball's velocity. The detector [`find_candidates`](candidates.md#find-candidates) looks for those changes, one half at a time, using only ball and player positions. It never reads the event feed.

**A1. Smooth the ball track.** Each ball position is averaged with its neighbours over 0.12 s (3 frames) to remove measurement jitter.

**A2. Measure the change of velocity at every frame.** This uses three ball positions: at the frame, 0.2 s earlier, and 0.2 s later. At 25 frames per second, 0.2 s is 5 frames.

| Quantity | Calculation | Meaning |
| --- | --- | --- |
| Velocity before | (position now − position 5 frames ago) ÷ 0.2 s | Average movement during the 0.2 s before |
| Velocity after | (position 5 frames ahead − position now) ÷ 0.2 s | Average movement during the 0.2 s after |
| Velocity change | length of (velocity after − velocity before), in m/s | The impulse of the touch |
| Acceleration | velocity change ÷ 0.2 s, in m/s² | Compared with the 10 m/s² threshold |
| Direction change | angle between the two velocities | Compared with the 30° threshold |

Only x and y are used, so gravity on a ball in flight does not count as a touch.

A hand-made kick shows the calculation. The ball lies still until frame 20 and then moves at 12.5 m/s, which is 0.5 m per frame. The smoothing is switched off here so the numbers can be checked by hand.

```python
from tracking_events.candidates import CandidateConfig, _period_kinematics

frames = np.arange(40)
x = np.where(frames > 20, (frames - 20) * 0.5, 0.0)          # metres
ball = np.column_stack([x, np.zeros(40), np.zeros(40)])      # x, y, z

kin = _period_kinematics(ball, CandidateConfig(smooth_window_s=0.0))
table = pd.DataFrame({
    "frame": frames,
    "x_5_frames_ago": np.r_[np.zeros(5), x[:-5]],
    "x_now": x,
    "x_5_frames_ahead": np.r_[x[5:], x[-1] + 0.5 * np.arange(1, 6)],
    "v_before": kin["speed_before"],
    "v_after": kin["speed_after"],
    "accel": kin["accel"],
})
print(table.iloc[[14, 16, 18, 20, 22, 24, 26]].to_string(index=False))

smoothed = _period_kinematics(ball, CandidateConfig())
print()
print("peak with the default smoothing:", smoothed["accel"].max().round(1), "m/s² at frame",
      int(smoothed["accel"].argmax()))
```

Output:

```text
 frame  x_5_frames_ago  x_now  x_5_frames_ahead  v_before  v_after  accel
    14             0.0    0.0               0.0       0.0      0.0    0.0
    16             0.0    0.0               0.5       0.0      2.5   12.5
    18             0.0    0.0               1.5       0.0      7.5   37.5
    20             0.0    0.0               2.5       0.0     12.5   62.5
    22             0.0    1.0               3.5       5.0     12.5   37.5
    24             0.0    2.0               4.5      10.0     12.5   12.5
    26             0.5    3.0               5.5      12.5     12.5    0.0

peak with the default smoothing: 54.2 m/s² at frame 20
```

At frame 20 the velocity before is (0 − 0) ÷ 0.2 = 0 m/s, the velocity after is (2.5 − 0) ÷ 0.2 = 12.5 m/s, and the acceleration is 12.5 ÷ 0.2 = 62.5 m/s².

- **One kick lights up about nine frames.** Every frame from 16 to 24 has the kick inside one of its two windows, so the acceleration rises to a peak and falls again. The tests below keep only the peak.
- **Smoothing lowers the peak a little** (54.2 instead of 62.5 m/s²), because the smoothed position at the kick frame already contains some of the movement. The peak stays at frame 20.
- **The 0.2 s is a tuned setting**, the default of `accel_window_s` in [`CandidateConfig`](candidates.md#CandidateConfig). It is not derived from anything. A shorter window is sharper but noisier; a longer one is steadier but blurs touches that follow each other quickly.

**A3. Keep frames that pass all four tests.**

| Test | Threshold | Why |
| --- | --- | --- |
| The ball's movement changes | Acceleration of at least 10 m/s², **or** a turn of at least 30° while the ball moves at 2 m/s or more before and after | A touch must do something to the ball |
| A player is close | Within 2 m of the ball at some frame within ±0.2 s. Ball height above 2 m counts as extra distance | A bounce or a kink high in the air is not a touch |
| The ball is in play | At some frame within ±0.4 s | Carrying the ball during a stoppage is not a touch; the restart kick is kept |
| It is the peak | Highest acceleration within ±0.08 s (2 frames) | The flank of a kick is not a second kick |

**A4. One candidate per touch.** Of surviving frames within 0.3 s of each other, only the one with the highest acceleration is kept.

The rest of this page follows one real pass. In match `J03WPY`, first half, the feed logs a pass at 17.745 s. In the tracking the passer controls the ball at 17.60 s and kicks it at 18.40 s. Around the kick the acceleration rises and falls like in the hand-made example, and the detector keeps the peak, frame 460.

```python
from tracking_events.data import load_match
from tracking_events.candidates import ball_kinematics, find_candidates

match = load_match("J03WPY")
kin = ball_kinematics(match)
print(kin.loc[[456, 458, 459, 460, 461, 462, 464],
              ["frame_idx", "t", "speed_before", "speed_after", "accel"]].round(2).to_string(index=False))

cands = find_candidates(match)
near = cands[cands.frame_idx.between(435, 470)]
print()
print("candidates the detector keeps here:")
print(near[["frame_idx", "t", "cand_accel", "cand_dir_change_deg", "cand_player_dist"]].round(2).to_string(index=False))
```

Output:

```text
 frame_idx     t  speed_before  speed_after  accel
       456 18.24          1.04         2.90   9.73
       458 18.32          0.87         8.39  38.16
       459 18.36          0.81        11.30  53.03
       460 18.40          1.34        13.64  61.72
       461 18.44          2.90        14.90  60.11
       462 18.48          5.47        15.08  48.11
       464 18.56         11.30        14.38  15.44

candidates the detector keeps here:
 frame_idx    t  cand_accel  cand_dir_change_deg  cand_player_dist
       440 17.6       12.27               142.76              0.24
       460 18.4       61.72                15.21              0.58
```

Frames 458 to 464 are all above 10 m/s² and the passer is within a metre of the ball. Frame 460 has the highest value, so it is the single candidate for the kick. The control touch at 17.60 s (frame 440) qualifies too: the ball turned by 143° there.

## 4. Step B: preparing the events

| Step | `rawclock` | `synced` |
| --- | --- | --- |
| **B1. Start** | Logged event time | Same |
| **B2. Merge duplicates** | Events of one half within one frame (0.04 s) of each other describe one touch and become one event. The class kept is shot before pass before other. Passes or shots of different players are never merged | Same |
| **B3. Offset per half** | Try every shift from −2 s to +2 s in 0.04 s steps. For each, count the pass events that now have a candidate within 0.5 s at which the named passer is within 2 m of the ball. The shift with the most hits is added to every event of that half | Same |
| **B4. Per-event move** | Not done | Each pass and shot is moved onto the kick of its own player |

**B3 on the real match.** [`estimate_time_offsets`](labels.md#estimate-time-offsets) returns one shift per half. The second block counts the hits for a few shifts in the second half, where the best one is −0.88 s.

```python
from tracking_events import labels as L

offsets = L.estimate_time_offsets(cands, match.events, match=match)
print("offset per half (s):", offsets)

passes = L._class_events(match.events, "pass")
half2_passes = passes[passes.period_id == 2]
half2_cands = cands[cands.period_id == 2]
grid = np.array([-1.6, -1.2, -0.88, -0.4, 0.0, 0.4, 0.8, 1.2])
hits = L._offset_hits(half2_cands, half2_passes, grid, 0.5, match, 2.0).sum(axis=0)
print()
print(f"second half, {len(half2_passes)} passes. Passes with their passer's touch within 0.5 s:")
for shift, n in zip(grid, hits):
    print(f"  shift {shift:+.2f} s: {n:3d}  {'#' * (n // 5)}")
```

Output:

```text
offset per half (s): {1: -0.08, 2: -0.88}

second half, 367 passes. Passes with their passer's touch within 0.5 s:
  shift -1.60 s: 136  ###########################
  shift -1.20 s: 148  #############################
  shift -0.88 s: 161  ################################
  shift -0.40 s: 153  ##############################
  shift +0.00 s: 121  ########################
  shift +0.40 s: 109  #####################
  shift +0.80 s:  86  #################
  shift +1.20 s:  53  ##########
```

The passer condition matters. Without it, shifting every pass onto its own reception would also score well and pull the offset the wrong way. Even at the best shift fewer than half of the passes have a matching touch within 0.5 s, which is the scatter from section 1: one constant per half cannot remove it.

**B4 in `synced`.** An event says who acted and roughly when. That is enough to find the exact moment in the tracking. [`synchronise_events`](labels.md#synchronise-events) does this in four steps:

1. **Find every kick of the named player.** A frame is a kick by player P when P is within 1.8 m of the ball, the ball's mean speed over the next 0.2 s is at least 5 m/s, and 0.6 s later the ball is at least 2.5 m further from P. Within any ±0.2 s only the frame with the strongest velocity change counts.
2. **Assign events to kicks.** Per player and half, the player's passes and shots are assigned to their kicks within ±3 s of the time from B3. Time order is kept, as many events as possible are assigned, and the total shift is as small as possible.
3. **Resolve collisions.** If events of two players land on the same kick (within 0.08 s), only the one that moved less is moved.
4. **Leave the rest.** `other` events (duels, tackles, clearances) are not moved, because the kick rule does not fit them and duels often name no player. Passes and shots with no matching kick stay on the B3 time.

B4 reads the event and the tracking, never the candidates. For the example pass:

```python
aligned = L.labelled_events(match.events, match.match_id, offsets, match.frames)
event = aligned[aligned.event_id == "18237400000012"]
print("after B3:", event[["event_id", "t_raw", "t", "label_name", "player_id"]].to_string(index=False))

kin_sync = L._sync_ball_kinematics(match)
passer = match.player_ids.index("DFL-OBJ-002FYC")
kicks = L._player_kicks(match, kin_sync, passer)
kick_t = match.frames.t.to_numpy()[kicks]
first_half = match.frames.period_id.to_numpy()[kicks] == 1
print()
print("kicks of this player in the whole match:", len(kicks))
print("his kicks within 3 s of 17.665 s       :", kick_t[first_half & (np.abs(kick_t - 17.665) <= 3)])

synced = L.synchronise_events(aligned, match)
print()
print("after B4:", synced[synced.event_id == "18237400000012"]
      [["event_id", "t_aligned", "t", "sync_shift_s", "synced"]].to_string(index=False))
print(f"\npasses and shots moved onto a kick in this match: {synced[synced.label_name != 'other'].synced.mean():.0%}")
```

Output:

```text
after B3:       event_id  t_raw      t label_name      player_id
18237400000012 17.745 17.665       pass DFL-OBJ-002FYC

kicks of this player in the whole match: 65
his kicks within 3 s of 17.665 s       : [18.4]

after B4:       event_id  t_aligned    t  sync_shift_s  synced
18237400000012     17.665 18.4         0.735    True

passes and shots moved onto a kick in this match: 88%
```

## 5. Step C: attaching events to candidates

The procedure, [`label_candidates`](labels.md#label-candidates), is the same in both variants. Only the limit differs: 1.0 s for `rawclock`, 0.5 s for `synced`. It runs per half, with three rules in this order:

1. **Only pairs within the limit are allowed.** Each event gets at most one candidate and each candidate at most one event.
2. **As many pairs as possible.**
3. **Then the smallest total time difference.** In an exact tie, the event of the higher class (shot, then pass, then other) gets the candidate.

Rule 2 before rule 3 makes this different from "every event takes its nearest candidate":

```python
cand_t = np.array([10.0, 10.6, 11.4])
event_t = np.array([10.5, 10.7])
priority = np.array([1, 1])                  # both are passes
print("candidates:", cand_t, "  events:", event_t, "  limit: 0.5 s")
for c, e in L.match_pairs(cand_t, event_t, priority, tolerance_s=0.5):
    print(f"  event {event_t[e]} <-> candidate {cand_t[c]}   ({abs(cand_t[c] - event_t[e]):.1f} s apart)")

print()
print("one candidate at 10.0, a pass at 10.2 and a shot at 10.3:")
for c, e in L.match_pairs(np.array([10.0]), np.array([10.2, 10.3]), np.array([1, 0]), tolerance_s=0.5):
    print(f"  the candidate goes to the event at {[10.2, 10.3][e]} (the {['pass', 'shot'][e]})")
```

Output:

```text
candidates: [10.  10.6 11.4]   events: [10.5 10.7]   limit: 0.5 s
  event 10.5 <-> candidate 10.0   (0.5 s apart)
  event 10.7 <-> candidate 10.6   (0.1 s apart)

one candidate at 10.0, a pass at 10.2 and a shot at 10.3:
  the candidate goes to the event at 10.2 (the pass)
```

Event 10.5 is nearest to candidate 10.6. But if it took 10.6, event 10.7 would have nothing within 0.5 s. So it takes 10.0, and both events get a candidate. In the second case the pass wins because it is closer; the shot's higher class would only decide an exact tie.

The matching sees only times. It cannot tell a control touch from a kick, so its result depends on where step B left the events:

| | `rawclock` | `synced` |
| --- | --- | --- |
| Where a pass event sits before matching | Up to a second or more from the kick | On the kick |
| Candidates within the limit | Usually several touches (control, kick, reception) | Usually just the kick |
| Which one gets the label | The closest in time, often not the kick | The kick |

## 6. Step D: leftovers (identical in both)

A candidate with no event gets the class `no_event`. An event with no candidate has no row to carry its label; it counts as a miss when the models are scored end to end.

## 7. The example pass under both variants

These are the rows of the two finished tables for the candidates around the pass. `event_dt` is candidate time minus event time.

```python
cols = ["frame_idx", "t", "label_name", "event_id", "event_dt"]
for name, file in [("rawclock", "data/dataset_rawclock.parquet"), ("synced", "data/dataset.parquet")]:
    table = pd.read_parquet(file)
    rows = table[(table.match_id == "J03WPY") & table.frame_idx.between(435, 470)]
    print(name)
    print(rows[cols].to_string(index=False))
    print()
```

Output:

```text
rawclock
 frame_idx    t label_name       event_id  event_dt
       440 17.6       pass 18237400000012    -0.065
       460 18.4   no_event            NaN       NaN

synced
 frame_idx    t label_name       event_id  event_dt
       440 17.6   no_event            NaN       NaN
       460 18.4       pass 18237400000012       0.0
```

| | `rawclock` | `synced` |
| --- | --- | --- |
| A. Candidates nearby | 17.60 (control touch), 18.40 (kick) | Same |
| B1. Logged time | 17.745 | 17.745 |
| B3. After the per-half offset (−0.08) | 17.665 | 17.665 |
| B4. After the per-event move | 17.665 (unchanged) | 18.40 (the kick, +0.735) |
| C. Candidate that gets the label `pass` | 17.60, the control touch | 18.40, the kick |
| D. The other candidate | 18.40 becomes `no_event` | 17.60 becomes `no_event` |

Both variants see the same two touches. They differ only in where the event sits when the matching runs.

## 8. What each choice costs

**How many passes and shots have a candidate nearby**, on each of the three clocks, all 7 matches pooled.

```python
import json

recall = json.load(open("results/candidate_recall.json"))["recall"]
print("passes and shots with a candidate within ...    0.5 s    1.0 s")
names = {"raw": "logged clock", "aligned": "after B3 (what rawclock uses)", "synced": "after B4 (synced)"}
for clock in ["raw", "aligned", "synced"]:
    rows = pd.DataFrame(recall[clock])
    rows = rows[(rows.match_id == "ALL") & rows.label_name.isin(["pass", "shot"])]
    share = rows.groupby("tolerance_s")[["n_matched", "n_events"]].sum()
    share = share.n_matched / share.n_events
    print(f"  {names[clock]:44} {share[0.5]:.1%}    {share[1.0]:.1%}")
```

Output:

```text
passes and shots with a candidate within ...    0.5 s    1.0 s
  logged clock                                 65.2%    88.2%
  after B3 (what rawclock uses)                67.8%    88.8%
  after B4 (synced)                            95.1%    97.0%
```

**How often the two variants give a candidate the same class.**

```python
a = pd.read_parquet("data/dataset.parquet")
b = pd.read_parquet("data/dataset_rawclock.parquet")
print(f"same class in both variants: {(a.label.values == b.label.values).mean():.0%} of {len(a):,} candidates")
print()
print(pd.crosstab(a.label_name, b.label_name.values, rownames=["synced"], colnames=["rawclock"]).to_string())
```

Output:

```text
same class in both variants: 64% of 16,261 candidates

rawclock  no_event  other  pass  shot
synced                               
no_event      6203    471  2321    52
other           13   1288    60     2
pass          2365    459  2884     5
shot            59     22     8    49
```

Read the `pass` row: of the 5,713 candidates that are a pass under `synced`, only 2,884 are also a pass under `rawclock`. 2,365 are `no_event` there, because the label went to another touch.

**What the models make of it.** End-to-end F1 for passes, each match predicted by models trained on the other six.

```python
lomo = json.load(open("results/lomo_metrics.json"))["variants"]
print(f"{'model':10} {'rawclock (1.0 s)':>18} {'synced (0.5 s)':>16}")
for model in ["rules", "xgboost", "tabpfn"]:
    f1 = [lomo[v]["models"][model]["end_to_end"]["per_class"]["pass"]["f1"] for v in ("rawclock", "synced")]
    print(f"{model:10} {f1[0]:18.2f} {f1[1]:16.2f}")
```

Output:

```text
model        rawclock (1.0 s)   synced (0.5 s)
rules                    0.55             0.78
xgboost                  0.50             0.88
tabpfn                   0.50             0.88
```

The ranking flips. On `synced` labels XGBoost and TabPFN beat the rules clearly. On `rawclock` labels the rules are ahead: a model cannot learn what a pass looks like when many of its "pass" examples are other touches.

| | `rawclock` | `synced` |
| --- | --- | --- |
| Is the label on the right touch? | Often not | Usually |
| Uses the player named in the event | Only for the per-half offset | Also to place every pass and shot |
| Role in the project | The fallback: the simple fix with a wider limit | The primary labels behind the headline results |

Three caveats from the README:

- The high share for `synced` is partly by design, since labels are moved onto kicks and kicks are what the detector looks for.
- The synchronisation reads the event's time and player. The models never do; they see only tracking features.
- Scores of the two variants are not comparable as values, because labels and limits differ. Only the ranking of the models within a variant is.
