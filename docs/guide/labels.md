# labels

`src/tracking_events/labels.py` · Put event labels on the candidates · 24 definitions explained · [back to the guide](README.md)

This module turns the **event feed** (a list written by human operators: "pass by player X at
18:49") into training labels for the **candidates**, the ball-touch moments that `candidates.py`
finds in the tracking data. A candidate that belongs to a logged pass gets the label `pass`, a
candidate that belongs to no logged event gets `no_event`.

The hard part is that the feed's clock does not agree with the tracking. A real case from the
first half (*period* 1) of match `J03WPY`, times in seconds since the start of the half:

```text
ball touches found in the tracking:    1127.72                      1128.76
                                          |----------------------------|--------->
                                    kick by the passer             next touch
event feed:                                                             ^
                                                          "pass" logged at 1128.86
```

The feed is 1.14 s late. A tolerance of 0.5 s around the logged time would put the `pass` label
on the next touch, the wrong one. Across the seven matches the feed is off by a different
amount in each half (-0.88 s to +1.20 s), and single events scatter by about a second around
that. The module repairs the label times in two steps (2 to 4 below) and only then matches:

| Step | Function | What it does | Helpers |
| --- | --- | --- | --- |
| 1 | [`event_classes`](#event-classes) | feed types to `pass` / `shot` / `other`, or dropped | |
| 2 | [`estimate_time_offsets`](#estimate-time-offsets) | one clock correction per half | [`_class_events`](#u-class-events), [`_offset_hits`](#u-offset-hits), [`_best_offset`](#u-best-offset) |
| 3 | [`labelled_events`](#labelled-events) | scoring events on the corrected clock, one row per touch (`rawclock` labels) | [`_inside_frames`](#u-inside-frames), [`_merge_cotimed`](#u-merge-cotimed), [`offset_at`](#offset-at) |
| 4 | [`synchronise_events`](#synchronise-events) | each pass and shot moved onto the kick of its player (`synced` labels) | [`_sync_ball_kinematics`](#u-sync-ball-kinematics), [`_local_mean`](#u-local-mean), [`_player_kicks`](#u-player-kicks), [`_align_in_order`](#u-align-in-order) |
| 5 | [`label_candidates`](#label-candidates) | events matched to candidates one-to-one | [`match_pairs`](#match-pairs), [`_components`](#u-components) |
| 6 | [`candidate_recall`](#candidate-recall), [`matching_rate`](#matching-rate) | how many events found a candidate | [`_nearest_abs_dt`](#u-nearest-abs-dt), [`_per_class_table`](#u-per-class-table) |

[`estimate_local_offsets`](#estimate-local-offsets) and [`offset_profile`](#offset-profile) are diagnostics for the drift of the offset
within a half. [`build_dataset.variant_events`](build_dataset.md#variant-events) and [`build_dataset.build_match_table`](build_dataset.md#build-match-table) chain the
steps. Label information only fixes the label's time; it never becomes a model input.

Constants and conventions:

- `FPS = 25` frames per second (one frame is 0.04 s). `TOLERANCE_S = 0.5` s.
- An **offset** is a number of seconds *added* to the event time. Negative: the feed is late.
- `OFFSET_GRID_S`: the 101 offsets that are tried, -2.00 s to +2.00 s in steps of 0.04 s.
- `CLASS_PRIORITY = {"shot": 0, "pass": 1, "other": 2}`: the lower number wins ties.
- `SYNC_*`: the thresholds of the kick rule, listed under [`_player_kicks`](#u-player-kicks).

## Contents

- [`event_classes`](#event-classes) · function
- [`_nearest_abs_dt`](#u-nearest-abs-dt) · function
- [`_best_offset`](#u-best-offset) · function
- [`_offset_hits`](#u-offset-hits) · function
- [`estimate_time_offsets`](#estimate-time-offsets) · function
- [`estimate_local_offsets`](#estimate-local-offsets) · function
- [`offset_at`](#offset-at) · function
- [`offset_profile`](#offset-profile) · function
- [`_class_events`](#u-class-events) · function
- [`labelled_events`](#labelled-events) · function
- [`_inside_frames`](#u-inside-frames) · function
- [`_merge_cotimed`](#u-merge-cotimed) · function
  - [`_merge_cotimed.best_of`](#u-merge-cotimed--best-of) · nested function
- [`_local_mean`](#u-local-mean) · function
- [`_sync_ball_kinematics`](#u-sync-ball-kinematics) · function
- [`_player_kicks`](#u-player-kicks) · function
- [`_align_in_order`](#u-align-in-order) · function
- [`synchronise_events`](#synchronise-events) · function
- [`_components`](#u-components) · function
- [`match_pairs`](#match-pairs) · function
- [`label_candidates`](#label-candidates) · function
- [`_per_class_table`](#u-per-class-table) · function
- [`candidate_recall`](#candidate-recall) · function
- [`matching_rate`](#matching-rate) · function
- [Tests](#tests)

## Setup for the examples

The examples use five small helpers. `cands` builds a candidate table, `feed` a raw event feed,
`scoring` a table of already classified events, and `ball_path` with `tiny_match` a synthetic
match with a ball and two players, `P0` and `P1`. All times are seconds since the start of the
half; frame `f` is at time `f / 25`.

```python
import numpy as np
import pandas as pd
from tracking_events import labels as L
from tracking_events.schema import FPS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)


def cands(times, period=1):
    """Candidate table: one row per candidate touch."""
    t = np.asarray(times, dtype=float)
    return pd.DataFrame(
        {"match_id": "SYN", "period_id": period, "frame_idx": np.round(t * FPS).astype(int), "t": t}
    )


def feed(times, types, players=None, period=1):
    """Raw event feed in the layout of `MatchData.events`, with ids r0, r1, ..."""
    t = np.asarray(times, dtype=float)
    return pd.DataFrame(
        {
            "event_id": [f"r{i}" for i in range(len(t))],
            "period_id": period,
            "t": t,
            "frame_idx": np.round(t * FPS).astype(int),
            "event_type": types,
            "team": "home",
            "player_id": players if players is not None else [None] * len(t),
            "set_piece_type": None,
        }
    )


def scoring(times, names, period=1):
    """Classified events with the columns the matching reads, with ids e0, e1, ..."""
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(len(times))],
            "period_id": period,
            "t": np.asarray(times, dtype=float),
            "label_name": names,
        }
    )


def ball_path(velocity_changes, n=500):
    """Ball x-y per frame. The ball starts at rest at (0, 0); `{frame: (vx, vy)}` sets its
    velocity in m/s from that frame on."""
    vel = np.zeros((n, 2))
    for f in sorted(velocity_changes):
        vel[f:] = velocity_changes[f]
    return np.vstack([np.zeros((1, 2)), np.cumsum(vel[:-1] / FPS, axis=0)])


def tiny_match(ball, players):
    """One half of a match: ball path (n, 2) and positions of P0 and P1 (n, 2 players, 2)."""
    n = len(ball)
    frames = pd.DataFrame(
        {"frame_idx": np.arange(n), "period_id": 1, "t": np.arange(n) / FPS,
         "ball_x": ball[:, 0], "ball_y": ball[:, 1], "ball_z": 0.0,
         "ball_alive": True, "ball_owning_team": "home"}
    )
    return MatchData("SYN", frames, players.astype(np.float32), ("P0", "P1"),
                     np.array(["home", "away"]), pd.DataFrame(), {})
```

---

<a id="event-classes"></a>

## `event_classes`

*function* · [`labels.py:119`](../../src/tracking_events/labels.py#L119)

```python
def event_classes(events: pd.DataFrame) -> pd.Series:
```

Translates the event type names of the feed into the three classes the project scores, `pass`,
`shot` and `other`, or into `None` for entries that are not a player touching the ball
(substitutions, cards, fouls, deleted entries, annotations). Rows with `None` are later dropped
from scoring. The translation table is the module constant `EVENT_TYPE_TO_CLASS`.

**Inputs** an events table with a column `event_type`. **Returns** a Series named `label_name`
with the same index.

```python
ev = feed([1, 2, 3, 4, 5, 6], ["pass", "shot", "TacklingGame", "recovery", "substitution", "Delete"])
ev["class"] = L.event_classes(ev)
print(ev[["event_id", "event_type", "class"]].to_string(index=False))
```

Output:

```text
event_id   event_type class
      r0         pass  pass
      r1         shot  shot
      r2 TacklingGame other
      r3     recovery other
      r4 substitution  None
      r5       Delete  None
```

A type that is not in the table also maps to `None`, and a warning is logged so that a new
feed type cannot disappear unnoticed:

```python
import logging, sys

logging.getLogger("tracking_events.labels").addHandler(logging.StreamHandler(sys.stdout))
print(list(L.event_classes(feed([1, 2], ["pass", "SomethingNew"]))))
```

Output:

```text
unknown event types mapped to None (dropped from scoring): ['SomethingNew']
['pass', None]
```

On the real match `J03WPY`, this is how the feed's types are distributed over the classes:

```python
from tracking_events.data import load_match

m = load_match("J03WPY")
cls = L.event_classes(m.events).fillna("dropped")
tab = pd.crosstab(m.events["event_type"], cls)[["pass", "shot", "other", "dropped"]]
print(tab[tab.sum(axis=1) >= 10].to_string())
```

Output:

```text
label_name       pass  shot  other  dropped
event_type                                 
Delete              0     0      0       60
OtherBallAction     0     0    252        0
TacklingGame        0     0    208        0
ball_out            0     0      0       70
foul_committed      0     0      0       18
pass              891     0      0        0
recovery            0     0     12        0
shot                0    26      0        0
```

`TacklingGame` is a duel for the ball, `OtherBallAction` covers clearances, blocks and keeper
actions. `ball_out` is created by the loading library and has no player.

**Used by:** [`labelled_events`](#labelled-events), [`_class_events`](#u-class-events), and [`build_dataset.process_match`](build_dataset.md#process-match) (to count
scoring events).

---

<a id="u-nearest-abs-dt"></a>

## `_nearest_abs_dt`

*function, internal helper* · [`labels.py:140`](../../src/tracking_events/labels.py#L140)

```python
def _nearest_abs_dt(
    cand_period: np.ndarray, cand_t: np.ndarray, ev_period: np.ndarray, ev_t: np.ndarray
) -> np.ndarray:
```

For every event, the time distance in seconds to the nearest candidate of the same half. It
answers "is there any candidate near this event?" without deciding which event gets which
candidate.

**Inputs** four arrays: period and time of the candidates, period and time of the events.
**Returns** one non-negative number per event; `inf` when the event's half has no candidate.

**How it works.** Per half, the candidate times are sorted and each event looks up its two
neighbours (the last candidate before it and the first one after it) by binary search. The
smaller of the two distances is the result.

```python
cand_period = np.array([1, 1, 1, 2])
cand_t = np.array([10.0, 20.0, 30.0, 5.0])
ev_period = np.array([1, 1, 1, 1, 2, 3])
ev_t = np.array([10.1, 14.0, 26.0, 31.0, 5.3, 1.0])

d = L._nearest_abs_dt(cand_period, cand_t, ev_period, ev_t)
print(pd.DataFrame({"period": ev_period, "event_t": ev_t, "nearest_dt": d}).to_string(index=False))
```

Output:

```text
 period  event_t  nearest_dt
      1     10.1         0.1
      1     14.0         4.0
      1     26.0         4.0
      1     31.0         1.0
      2      5.3         0.3
      3      1.0         inf
```

The event at 14.0 s is 4 s after the candidate at 10.0 and 6 s before the one at 20.0, so the
answer is 4. The event at 5.3 s in half 2 only sees the half-2 candidate at 5.0 s. Half 3 has
no candidates, hence `inf`.

**Used by:** [`candidate_recall`](#candidate-recall), and [`build_dataset._restart_rows`](build_dataset.md#u-restart-rows) and
[`build_dataset._miss_analysis`](build_dataset.md#u-miss-analysis) for their miss diagnostics.

---

<a id="u-best-offset"></a>

## `_best_offset`

*function, internal helper* · [`labels.py:158`](../../src/tracking_events/labels.py#L158)

```python
def _best_offset(counts: np.ndarray, grid: np.ndarray, prefer: float = 0.0) -> float:
```

Picks the winning clock offset from a list of scores. `counts[i]` is the number of events that
found a candidate when the offset `grid[i]` was added to their time. The offset with the
highest count wins. Among tied offsets the one closest to `prefer` (default 0 s) wins, and if
that is still a tie, the lower one.

```python
grid = np.array([-0.08, -0.04, 0.0, 0.04, 0.08])
counts = np.array([3, 5, 2, 5, 5])
print("grid  :", grid)
print("counts:", counts)
print("best, ties towards 0   :", L._best_offset(counts, grid))
print("best, ties towards 0.08:", L._best_offset(counts, grid, prefer=0.08))
```

Output:

```text
grid  : [-0.08 -0.04  0.    0.04  0.08]
counts: [3 5 2 5 5]
best, ties towards 0   : -0.04
best, ties towards 0.08: 0.08
```

Three offsets share the top count of 5. With `prefer=0`, -0.04 and +0.04 are equally close to
zero, and the lower one, -0.04, is returned. With `prefer=0.08` the offset 0.08 itself wins.

**Used by:** [`estimate_time_offsets`](#estimate-time-offsets) and [`offset_profile`](#offset-profile) (ties towards 0, the "no correction"
answer), and [`estimate_local_offsets`](#estimate-local-offsets) (ties towards the offset of the whole half).

---

<a id="u-offset-hits"></a>

## `_offset_hits`

*function, internal helper* · [`labels.py:166`](../../src/tracking_events/labels.py#L166)

```python
def _offset_hits(
    candidates: pd.DataFrame,
    ev: pd.DataFrame,
    grid: np.ndarray,
    tolerance_s: float,
    match: MatchData | None,
    player_dist_m: float,
) -> np.ndarray:
```

The scoring table behind every offset estimate. For the events of **one half** and a list of
trial offsets it answers, for each pair: "if this offset is added to the event's time, is
there a candidate within `tolerance_s` of it?"

**Inputs**

- `candidates`: candidate rows of one half (`t`, and `frame_idx` when `match` is given).
- `ev`: event rows of the same half. The time is read from `t_raw` if that column exists,
  otherwise from `t`, so the answer always refers to the uncorrected feed clock.
- `grid`: the trial offsets in seconds.
- `match`, `player_dist_m`: switch on the player-aware mode described below.

**Returns** a boolean matrix with one row per event and one column per offset.

**How it works.** Without `match`, a pair is a hit when any candidate lies within
`tolerance_s` of `event time + offset`. With `match`, a candidate only counts for an event if
the player named by the event is within `player_dist_m` (2 m) of the ball at the candidate's
frame. Events whose player is unknown or not tracked accept any candidate.

The example is a pass that `P0` kicks at 10.0 s and `P1` receives at 12.0 s. Both touches are
candidates. The feed logged the pass at 11.2 s, so the true offset is -1.2 s.

```python
c = cands([10.0, 12.0])
ev = feed([11.2], ["pass"], players=["P0"])
grid = np.array([-1.2, -0.8, 0.0, 0.8, 1.2])
print("trial offsets    :", grid)
print("event time+offset:", 11.2 + grid)
print("time only        :", L._offset_hits(c, ev, grid, 0.12, None, 2.0)[0])

# a match in which P0 is at the ball at 10.0 s (frame 250) and P1 at 12.0 s (frame 300)
ball = np.zeros((400, 2))
players = np.full((400, 2, 2), 30.0)
players[250, 0] = 0.5
players[300, 1] = 0.5
m = tiny_match(ball, players)
print("player-aware     :", L._offset_hits(c, ev, grid, 0.12, m, 2.0)[0])
```

Output:

```text
trial offsets    : [-1.2 -0.8  0.   0.8  1.2]
event time+offset: [10.  10.4 11.2 12.  12.4]
time only        : [ True False False  True False]
player-aware     : [ True False False False False]
```

Looking at times only, two offsets are hits: -1.2 s moves the event onto the kick, and +0.8 s
moves it onto the reception. The player-aware mode rejects the second one because `P0` is 30 m
from the ball at 12.0 s. This is why the estimates use the player-aware mode: without it,
passes shifted onto their own reception pull the offset towards positive values.

**Used by:** [`estimate_time_offsets`](#estimate-time-offsets), [`estimate_local_offsets`](#estimate-local-offsets), [`offset_profile`](#offset-profile).

---

<a id="estimate-time-offsets"></a>

## `estimate_time_offsets`

*function* · [`labels.py:211`](../../src/tracking_events/labels.py#L211)

```python
def estimate_time_offsets(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    grid: np.ndarray | None = None,
    per_period: bool = True,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
) -> dict[int, float]:
```

Finds, for each half of a match, the one clock correction that makes the most passes of the
feed coincide with a candidate. This is the first repair of the label clock: the event feed and
the tracking run on clocks that differ by a roughly constant amount per half.

**Inputs**

- `candidates`: the candidate table (`period_id`, `t`, `frame_idx`).
- `events`: the raw feed (`MatchData.events`) or the output of [`labelled_events`](#labelled-events). In the
  second case the raw time `t_raw` is used, so the result is always relative to the feed clock.
- `tolerance_s`: how close a candidate must be to count (default 0.5 s).
- `grid`: trial offsets, default `OFFSET_GRID_S` (-2 s to +2 s in 0.04 s steps).
- `per_period`: `False` fits one offset to the whole match and returns it for every half.
- `event_class`: which events vote, default `"pass"` (the most frequent and best timed class).
- `match`, `player_dist_m`: player-aware mode, see [`_offset_hits`](#u-offset-hits). Recommended.

**Returns** `{period_id: offset in seconds}`. Add the offset to the event time to get the
tracking time. A half without such events, or without a single hit, gets 0.0.

**How it works.**

1. Keep the events of `event_class` ([`_class_events`](#u-class-events)).
2. For each half, build the hit matrix of [`_offset_hits`](#u-offset-hits) and sum each column. That gives, per
   trial offset, the number of events that found a candidate.
3. [`_best_offset`](#u-best-offset) returns the offset with the highest count. Ties go to the offset closest to
   zero.

The example has five touches in half 1 that the feed logged between 0.52 s and 0.68 s late, and
three touches in half 2 that it logged 0.4 s early. The second block shows the vote of half 1.

```python
touch1 = np.array([10.0, 14.0, 20.0, 27.0, 33.0])
late = np.array([0.60, 0.52, 0.68, 0.64, 0.56])
touch2 = np.array([5.0, 9.0, 16.0])

c = pd.concat([cands(touch1, 1), cands(touch2, 2)], ignore_index=True)
ev = pd.concat(
    [feed(touch1 + late, ["pass"] * 5, period=1), feed(touch2 - 0.4, ["pass"] * 3, period=2)],
    ignore_index=True,
)
print(ev[["period_id", "t", "event_type"]].to_string(index=False))
print()
print("offsets, tolerance 0.12 s:", L.estimate_time_offsets(c, ev, tolerance_s=0.12))
```

Output:

```text
 period_id     t event_type
         1 10.60       pass
         1 14.52       pass
         1 20.68       pass
         1 27.64       pass
         1 33.56       pass
         2  4.60       pass
         2  8.60       pass
         2 15.60       pass

offsets, tolerance 0.12 s: {1: -0.56, 2: 0.28}
```

```python
grid = L.OFFSET_GRID_S
hits = L._offset_hits(c[c.period_id == 1], ev[ev.period_id == 1], grid, 0.12, None, 2.0)
show = (grid >= -0.84) & (grid <= -0.36)
print("offset :", " ".join(f"{g:5.2f}" for g in grid[show]))
for i, row in enumerate(hits[:, show]):
    print(f"event {i}:", " ".join(f"{int(h):5d}" for h in row))
print("count  :", " ".join(f"{n:5d}" for n in hits[:, show].sum(axis=0)))
```

Output:

```text
offset : -0.84 -0.80 -0.76 -0.72 -0.68 -0.64 -0.60 -0.56 -0.52 -0.48 -0.44 -0.40 -0.36
event 0:     0     0     0     1     1     1     1     1     1     1     0     0     0
event 1:     0     0     0     0     0     1     1     1     1     1     1     1     0
event 2:     0     1     1     1     1     1     1     1     0     0     0     0     0
event 3:     0     0     1     1     1     1     1     1     1     0     0     0     0
event 4:     0     0     0     0     1     1     1     1     1     1     1     0     0
count  :     0     1     2     3     4     5     5     5     4     3     2     1     0
```

Each event is a hit for the offsets within 0.12 s of its own lag: event 0 was logged 0.60 s
late and is a hit from -0.72 to -0.48. All five events agree on -0.64, -0.60 and -0.56. The tie
goes to the one closest to zero, so half 1 gets -0.56 s. In half 2 every offset from +0.28 to
+0.52 hits all three events, and +0.28 is returned.

The tie rule matters when the tolerance is wide or the events are few, and one offset for the
whole match can only satisfy one of the two halves:

```python
print("tolerance 0.5 s      :", L.estimate_time_offsets(c, ev, tolerance_s=0.5))
print("one offset per match :", L.estimate_time_offsets(c, ev, tolerance_s=0.12, per_period=False))
```

Output:

```text
tolerance 0.5 s      : {1: -0.2, 2: 0.0}
one offset per match : {1: -0.56, 2: -0.56}
```

With a tolerance of 0.5 s, half 2 needs no correction at all to hit its three events (they are
0.4 s off), so it gets 0.0. On real data a half has several hundred passes whose individual
errors scatter, which gives the count curve a peak.

The same on the real match `J03WPY`, with the settings the project uses (tolerance 0.5 s,
player-aware):

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
print("candidates:", len(cand), " passes in the feed:", int((m.events.event_type == "pass").sum()))
print("player-aware (used) :", L.estimate_time_offsets(cand, m.events, 0.5, match=m))
print("time only           :", L.estimate_time_offsets(cand, m.events, 0.5))
print("one per match       :", L.estimate_time_offsets(cand, m.events, 0.5, match=m, per_period=False))

c2, e2 = cand[cand.period_id == 2], m.events[(m.events.period_id == 2) & (m.events.event_type == "pass")]
aware = L._offset_hits(c2, e2, L.OFFSET_GRID_S, 0.5, m, 2.0).sum(axis=0)
plain = L._offset_hits(c2, e2, L.OFFSET_GRID_S, 0.5, None, 2.0).sum(axis=0)
print(f"\nhalf 2, {len(e2)} passes: number with a candidate within 0.5 s")
for off in (-0.88, 0.0, 0.36):
    i = int(np.argmin(np.abs(L.OFFSET_GRID_S - off)))
    print(f"  offset {off:+.2f} s: player-aware {aware[i]:3d}   time only {plain[i]:3d}")
```

Output:

```text
candidates: 2340  passes in the feed: 891
player-aware (used) : {1: -0.08, 2: -0.88}
time only           : {1: -0.08, 2: 0.36}
one per match       : {1: -0.48, 2: -0.48}

half 2, 367 passes: number with a candidate within 0.5 s
  offset -0.88 s: player-aware 161   time only 236
  offset +0.00 s: player-aware 121   time only 217
  offset +0.36 s: player-aware 115   time only 242
```

The two halves of this match differ by 0.8 s, and the single offset per match (-0.48 s) fits
neither. In half 2 the time-only count is highest at +0.36 s (242 passes). Once a candidate
only counts when the passer is at the ball, +0.36 s drops to 115 and -0.88 s wins with 161.

**Used by:** [`build_dataset.variant_events`](build_dataset.md#variant-events) (the offsets of both label variants),
[`build_dataset._clock_crossfit`](build_dataset.md#u-clock-crossfit) and [`build_dataset.process_match`](build_dataset.md#process-match) (comparisons of the
per-half, per-match and time-only estimates).

**Watch out:** the candidates are used to fix the label clock, so the corrected labels are not
strictly independent of the detector. [`build_dataset._clock_crossfit`](build_dataset.md#u-clock-crossfit) measures how much that
matters (little).

---

<a id="estimate-local-offsets"></a>

## `estimate_local_offsets`

*function* · [`labels.py:260`](../../src/tracking_events/labels.py#L260)

```python
def estimate_local_offsets(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    half_window_s: float = 300.0,
    step_s: float = 60.0,
    grid: np.ndarray | None = None,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
    median_knots: int = 3,
) -> LocalOffsets:
```

A finer version of [`estimate_time_offsets`](#estimate-time-offsets) for checking whether the clock error drifts within
a half. Instead of one number per half it returns a slowly varying offset: a value every
`step_s` seconds (a *knot*), with straight lines in between. It is a diagnostic. The label
variants of the project use the constant per-half offset.

**Returns** `{period_id: (knot_times, offsets_at_knots)}`, two arrays of equal length. Pass the
dict to [`labelled_events`](#labelled-events) or [`offset_at`](#offset-at) to apply it. A half without events gets a single knot
with offset 0.

**How it works,** per half:

1. Build the hit matrix once ([`_offset_hits`](#u-offset-hits)) and compute the constant offset of the whole
   half, as [`estimate_time_offsets`](#estimate-time-offsets) does.
2. Put knots at 0, `step_s`, 2 x `step_s`, ... up to the last event (default every 60 s).
3. At each knot, let only the events within `half_window_s` (default 300 s) of the knot vote.
   Ties go to the offset closest to the constant offset of the half. A knot without events or
   hits takes the constant offset.
4. Smooth the knot values with a running median over `median_knots` knots (default 3), which
   removes a single outlying knot.

The example half lasts 600 s with a touch every 5 s. The feed is 0.4 s late in the first 300 s
and 1.0 s late afterwards, with a short burst between 95 s and 145 s that is 1.6 s late.

```python
rng = np.random.default_rng(0)
touch = np.arange(5.0, 600.0, 5.0)
lag = np.where(touch < 300, 0.4, 1.0)
lag[(touch >= 95) & (touch <= 145)] = 1.6
c = cands(touch)
ev = feed(touch + lag + rng.normal(0, 0.03, touch.size), ["pass"] * touch.size)

print("constant offset of the half:", L.estimate_time_offsets(c, ev, 0.12))
kw = dict(tolerance_s=0.12, half_window_s=30, step_s=60)
knots, raw = L.estimate_local_offsets(c, ev, median_knots=1, **kw)[1]
knots, smooth = L.estimate_local_offsets(c, ev, **kw)[1]
print("knot time (s)       :", knots)
print("before the median   :", raw)
print("returned (median 3) :", smooth)
```

Output:

```text
constant offset of the half: {1: -0.96}
knot time (s)       : [  0.  60. 120. 180. 240. 300. 360. 420. 480. 540. 600.]
before the median   : [-0.48 -0.44 -1.56 -0.48 -0.48 -0.96 -0.96 -0.96 -0.96 -0.96 -0.96]
returned (median 3) : [-0.48 -0.48 -0.48 -0.48 -0.48 -0.96 -0.96 -0.96 -0.96 -0.96 -0.96]
```

The constant estimate can only pick one of the lags (-0.96 s, the side with more events). The
local estimate follows the step at 300 s. The knot at 120 s sees only the burst and jumps to
-1.56 s; the median over three knots replaces it with its neighbours' value. The values are
-0.48 and -0.96 instead of -0.40 and -1.00 because of the tie rules: all offsets within the
tolerance of the true lag score about the same. The constant offset takes the one closest to
zero (-0.96), and each knot takes the one closest to that constant.

On the real match, half 2, with the settings of `build_dataset` (every fifth knot is printed):

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
knots, vals = L.estimate_local_offsets(cand, m.events, 0.5, 300.0, match=m)[2]
print("number of knots:", knots.size)
print("minute :", (knots[::5] / 60).astype(int))
print("offset :", vals[::5])
```

Output:

```text
number of knots: 53
minute : [ 0  5 10 15 20 25 30 35 40 45 50]
offset : [-0.56 -1.   -0.28 -0.4  -1.84 -1.84 -1.28 -1.08 -0.88 -0.88 -0.88]
```

The offset of this half wanders between about -0.3 s and -1.8 s; its constant estimate is
-0.88 s. That drift is one reason why a per-half offset alone does not fix the labels.

**Used by:** [`build_dataset._clock_crossfit`](build_dataset.md#u-clock-crossfit) and [`build_dataset.process_match`](build_dataset.md#process-match), both for
diagnostics in `results/candidate_recall.md`.

---

<a id="offset-at"></a>

## `offset_at`

*function* · [`labels.py:312`](../../src/tracking_events/labels.py#L312)

```python
def offset_at(offsets: OffsetSpec | None, period_id: np.ndarray, t_raw: np.ndarray) -> np.ndarray:
```

Looks up the clock offset for a list of events. It accepts both kinds of offset description
the module produces: a constant per half (from [`estimate_time_offsets`](#estimate-time-offsets)) or a pair
`(knot_times, values)` per half (from [`estimate_local_offsets`](#estimate-local-offsets)), which is interpolated linearly
at each event's raw time and held constant before the first and after the last knot.

**Inputs** `offsets` (a dict keyed by `period_id`, or `None`), and one `period_id` and one raw
time per event. **Returns** one offset in seconds per event. Halves that are missing from the
dict, and `offsets=None`, give 0.

```python
spec = {1: 0.5, 2: (np.array([0.0, 100.0]), np.array([-1.0, 1.0]))}
period = np.array([1, 2, 2, 2, 3])
t_raw = np.array([5.0, 0.0, 50.0, 500.0, 1.0])
out = L.offset_at(spec, period, t_raw)
print(pd.DataFrame({"period": period, "t_raw": t_raw, "offset": out}).to_string(index=False))
print("no offsets:", L.offset_at(None, period, t_raw))
```

Output:

```text
 period  t_raw  offset
      1    5.0     0.5
      2    0.0    -1.0
      2   50.0     0.0
      2  500.0     1.0
      3    1.0     0.0
no offsets: [0. 0. 0. 0. 0.]
```

Half 1 has the constant 0.5. Half 2 goes from -1 at 0 s to +1 at 100 s: halfway, at 50 s, the
offset is 0, and at 500 s it stays at the last knot's value. Half 3 is not in the dict.

**Used by:** [`labelled_events`](#labelled-events).

---

<a id="offset-profile"></a>

## `offset_profile`

*function* · [`labels.py:331`](../../src/tracking_events/labels.py#L331)

```python
def offset_profile(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
    chunk_s: float = 900.0,
    grid: np.ndarray | None = None,
    event_class: str = "pass",
    match: MatchData | None = None,
    player_dist_m: float = 2.0,
) -> pd.DataFrame:
```

A table that shows whether the best clock offset is stable within a half. Each half is cut
into blocks of `chunk_s` seconds (default 900 s, i.e. 15 minutes) and the best offset is
computed for each block on its own, with the same vote as [`estimate_time_offsets`](#estimate-time-offsets).

**Returns** a DataFrame with one row per half and block:

| Column | Meaning |
| --- | --- |
| `period_id`, `chunk` | half and block number (0, 1, ...) |
| `t_start` | start of the block, seconds since the start of the half |
| `n_events` | events of `event_class` (default passes) in the block |
| `best_offset_s` | offset with the most hits, ties towards 0 |
| `n_hits` | events with a candidate within the tolerance at that offset |

The example reuses the drifting clock: 0.4 s late before 300 s, 1.0 s late after.

```python
rng = np.random.default_rng(0)
touch = np.arange(5.0, 600.0, 5.0)
lag = np.where(touch < 300, 0.4, 1.0)
c = cands(touch)
ev = feed(touch + lag + rng.normal(0, 0.03, touch.size), ["pass"] * touch.size)
print(L.offset_profile(c, ev, tolerance_s=0.12, chunk_s=200).to_string(index=False))
```

Output:

```text
 period_id  chunk  t_start  n_events  best_offset_s  n_hits
         1      0      0.0        39          -0.36      39
         1      1    200.0        40          -0.36      20
         1      2    400.0        40          -0.96      40
```

Blocks 0 and 2 lie entirely on one side of the step and all their events hit. Block 1
(200 s to 400 s) contains both lags: no single offset serves more than half of its 40 events,
and the tie between the two goes to the one closer to zero.

On the real match with 10-minute blocks, as `build_dataset` calls it:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
print(L.offset_profile(cand, m.events, 0.5, 600.0, match=m).to_string(index=False))
```

Output:

```text
 period_id  chunk  t_start  n_events  best_offset_s  n_hits
         1      0      0.0       107          -1.04      46
         1      1    600.0       119          -0.36      65
         1      2   1200.0       117          -0.28      67
         1      3   1800.0       112           0.04      66
         1      4   2400.0        69          -0.08      40
         2      0      0.0        58           0.12      23
         2      1    600.0        82          -0.36      42
         2      2   1200.0        59          -1.84      27
         2      3   1800.0        63          -1.08      36
         2      4   2400.0        94          -0.88      44
         2      5   3000.0        11           0.40       6
```

The best offset moves by more than a second between blocks of the same half. Even at the best
offset of a block, only about half of its passes have a candidate with the passer at the ball
within 0.5 s.

**Used by:** [`build_dataset.process_match`](build_dataset.md#process-match) (stored in the per-match report).

**Watch out:** a block in which no event has a hit still gets `best_offset_s = 0.0`; read it
together with `n_hits`.

---

<a id="u-class-events"></a>

## `_class_events`

*function, internal helper* · [`labels.py:370`](../../src/tracking_events/labels.py#L370)

```python
def _class_events(events: pd.DataFrame, event_class: str) -> pd.DataFrame:
```

Selects the rows of one class from an events table, whichever of the two layouts it has. A
table that already has a `label_name` column (output of [`labelled_events`](#labelled-events)) is filtered on it.
A raw feed is classified first with [`event_classes`](#event-classes).

```python
raw = feed([1, 2, 3, 4], ["pass", "shot", "recovery", "pass"])
print("raw feed, class 'pass'   :", list(L._class_events(raw, "pass")["event_id"]))
print("raw feed, class 'other'  :", list(L._class_events(raw, "other")["event_id"]))

done = scoring([1, 2, 3], ["pass", "other", "pass"])
print("labelled table, 'pass'   :", list(L._class_events(done, "pass")["event_id"]))
```

Output:

```text
raw feed, class 'pass'   : ['r0', 'r3']
raw feed, class 'other'  : ['r2']
labelled table, 'pass'   : ['e0', 'e2']
```

**Used by:** [`estimate_time_offsets`](#estimate-time-offsets), [`estimate_local_offsets`](#estimate-local-offsets), [`offset_profile`](#offset-profile).

---

<a id="labelled-events"></a>

## `labelled_events`

*function* · [`labels.py:381`](../../src/tracking_events/labels.py#L381)

```python
def labelled_events(
    events: pd.DataFrame,
    match_id: str,
    offsets: OffsetSpec | None = None,
    frames: pd.DataFrame | None = None,
    merge_within_s: float = 1.0 / FPS,
) -> pd.DataFrame:
```

Produces the list of **scoring events** of one match: the feed entries that describe a player
touching the ball, classified as `pass`, `shot` or `other`, with their times moved onto the
tracking clock and with entries that describe the same touch merged into one row. Everything
downstream (synchronisation, matching, recall numbers) works on this table. With the per-half
offsets of [`estimate_time_offsets`](#estimate-time-offsets) its output is the `rawclock` label variant.

**Inputs**

- `events`: the raw feed (`MatchData.events`).
- `match_id`: written into the output.
- `offsets`: per half a constant or `(knots, values)`, see [`offset_at`](#offset-at). `None` means no shift.
- `frames`: the tracking frames (`period_id`, `t`). Optional, but the pipeline always passes it.
- `merge_within_s`: events of one half whose raw times differ by at most this are one touch
  (default one frame, 0.04 s). `-1` switches merging off.

**Returns** a DataFrame sorted by `(period_id, t, event_id)` with these columns:

| Column | Meaning |
| --- | --- |
| `match_id`, `event_id`, `period_id` | identity of the event |
| `t` | time on the tracking clock: raw time plus offset |
| `t_raw` | time as logged in the feed |
| `t_aligned` | equal to `t` here; `synchronise_events` keeps the pre-move time in it |
| `sync_shift_s`, `synced` | 0.0 and `False` here; filled by [`synchronise_events`](#synchronise-events) |
| `frame_idx` | tracking frame nearest to `t` in the same half |
| `event_type`, `label_name` | feed type and class (`pass`, `shot`, `other`) |
| `team`, `player_id`, `set_piece_type` | copied from the feed (`None` if the column is missing) |
| `merged_event_ids` | comma-separated ids of the events this row absorbed, `""` if none |

**How it works.**

1. Classify with [`event_classes`](#event-classes) and drop the rows whose class is `None`.
2. Sort by half, time and id. Keep the logged time in `t_raw`.
3. With `frames`: drop events logged outside the recorded time range of their half
   ([`_inside_frames`](#u-inside-frames)).
4. Merge events logged at the same instant ([`_merge_cotimed`](#u-merge-cotimed)). This happens on the raw clock,
   before any shift.
5. Add the offset of the event's half ([`offset_at`](#offset-at)) to get `t`.
6. Recompute `frame_idx`. With `frames` it is the nearest frame of the same half, clamped to
   the first or last frame. Without `frames` the old `frame_idx` is shifted by
   `round(offset * 25)` and floored at 0.

The example feed has six entries. The tracking covers 40 s, and the feed is 0.4 s late.

```python
ev = feed(
    [1.0, 1.0, 2.0, 3.0, 4.0, 50.0],
    ["recovery", "pass", "Delete", "shot", "substitution", "pass"],
    players=["A", "A", None, "B", None, "C"],
)
frames = pd.DataFrame({"frame_idx": np.arange(1000), "period_id": 1, "t": np.arange(1000) / FPS})
print(ev[["event_id", "t", "frame_idx", "event_type", "player_id"]].to_string(index=False))
print("tracking covers", frames.t.min(), "to", frames.t.max(), "s")
```

Output:

```text
event_id    t  frame_idx   event_type player_id
      r0  1.0         25     recovery         A
      r1  1.0         25         pass         A
      r2  2.0         50       Delete       NaN
      r3  3.0         75         shot         B
      r4  4.0        100 substitution       NaN
      r5 50.0       1250         pass         C
tracking covers 0.0 to 39.96 s
```

The intermediate steps, done by hand with the same helpers:

```python
cls = L.event_classes(ev)                                              # step 1
kept = ev[cls.notna()].assign(label_name=cls, t_raw=ev["t"], merged_event_ids="")
print("1. on-ball events        :", list(kept.event_id), list(kept.label_name))
inside = L._inside_frames(kept, frames)                                # step 3
kept = kept[inside].reset_index(drop=True)
print("3. inside the tracking   :", list(kept.event_id))
merged = L._merge_cotimed(kept, 1 / FPS)                               # step 4
print("4. one row per touch     :", list(merged.event_id), " absorbed:", list(merged.merged_event_ids))
off = L.offset_at({1: -0.4}, merged.period_id.to_numpy(), merged.t_raw.to_numpy())
print("5. offsets               :", off, "-> t =", merged.t_raw.to_numpy() + off)
```

Output:

```text
1. on-ball events        : ['r0', 'r1', 'r3', 'r5'] ['other', 'pass', 'shot', 'pass']
3. inside the tracking   : ['r0', 'r1', 'r3']
4. one row per touch     : ['r1', 'r3']  absorbed: ['r0', '']
5. offsets               : [-0.4 -0.4] -> t = [0.6 2.6]
```

```python
out = L.labelled_events(ev, "SYN", {1: -0.4}, frames)
cols = ["event_id", "t_raw", "t", "frame_idx", "event_type", "label_name", "player_id", "merged_event_ids"]
print(out[cols].to_string(index=False))
print("number of columns:", out.shape[1])
```

Output:

```text
event_id  t_raw   t  frame_idx event_type label_name player_id merged_event_ids
      r1    1.0 0.6         15       pass       pass         A               r0
      r3    3.0 2.6         65       shot       shot         B                 
number of columns: 15
```

`Delete` and `substitution` are not ball contacts. The pass at 50 s lies after the last frame
and is dropped. The `recovery` and the `pass` at 1.0 s are the same touch: the pass has the
higher priority and stays, and `r0` is noted in `merged_event_ids`. Both remaining events move
0.4 s earlier, and `frame_idx` follows (0.6 s x 25 = frame 15, 2.6 s x 25 = frame 65).

Without `frames` there is no range check, and a slowly varying offset is applied the same way.
Here the offset grows from 0 s at time 0 to +1 s at time 4 s and stays at +1 s afterwards:

```python
drift = {1: (np.array([0.0, 4.0]), np.array([0.0, 1.0]))}
out = L.labelled_events(ev, "SYN", drift)
print(out[["event_id", "t_raw", "t", "frame_idx", "label_name"]].to_string(index=False))
```

Output:

```text
event_id  t_raw     t  frame_idx label_name
      r1    1.0  1.25         31       pass
      r3    3.0  3.75         94       shot
      r5   50.0 51.00       1275       pass
```

On the real match `J03WPY`:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
offsets = L.estimate_time_offsets(find_candidates(m), m.events, 0.5, match=m)
out = L.labelled_events(m.events, m.match_id, offsets, m.frames)
unmerged = L.labelled_events(m.events, m.match_id, offsets, m.frames, merge_within_s=-1)
print("feed entries:", len(m.events), " on-ball:", len(unmerged), " after merging:", len(out))
print("per class:", out.label_name.value_counts().to_dict())
print("offsets  :", offsets)
print(out[["period_id", "t_raw", "t", "frame_idx", "event_type", "label_name"]].iloc[6:12].to_string(index=False))
```

Output:

```text
feed entries: 1572  on-ball: 1392  after merging: 1361
per class: {'pass': 891, 'other': 444, 'shot': 26}
offsets  : {1: -0.08, 2: -0.88}
 period_id  t_raw      t  frame_idx      event_type label_name
         1 17.745 17.665        442            pass       pass
         1 23.130 23.050        576            pass       pass
         1 24.490 24.410        610    TacklingGame      other
         1 26.490 26.410        660    TacklingGame      other
         1 27.130 27.050        676 OtherBallAction      other
         1 28.210 28.130        703 OtherBallAction      other
```

**Used by:** [`build_dataset.variant_events`](build_dataset.md#variant-events) (the events of both label variants),
[`build_dataset._clock_crossfit`](build_dataset.md#u-clock-crossfit) and [`build_dataset.process_match`](build_dataset.md#process-match) (variants with other offsets,
and counts with merging switched off).

**Watch out:** without `frames` the input must already have a `frame_idx` column. With
`frames`, `frame_idx` is the row position in the frames table, which equals the `frame_idx`
column of real matches.

---

<a id="u-inside-frames"></a>

## `_inside_frames`

*function, internal helper* · [`labels.py:447`](../../src/tracking_events/labels.py#L447)

```python
def _inside_frames(ev: pd.DataFrame, frames: pd.DataFrame) -> np.ndarray:
```

Marks the events that were logged while the tracking was recording. Each half has a first and
a last frame; an event of that half is kept if its raw time lies between the two, with half a
frame (0.02 s) of slack on each side. Events before kick-off, after the final whistle of the
half, or in a half without frames are marked `False`.

**Inputs** events with `period_id` and `t_raw`; frames with `period_id` and `t`.
**Returns** a boolean array, one entry per event.

```python
frames = pd.DataFrame({
    "period_id": [1] * 101 + [2] * 51,
    "t": np.concatenate([np.arange(101) / FPS, np.arange(51) / FPS]),
})
print(frames.groupby("period_id")["t"].agg(["min", "max"]))

ev = pd.DataFrame({
    "period_id": [1, 1, 1, 1, 1, 2, 3],
    "t_raw": [-0.03, -0.01, 2.5, 4.02, 4.05, 3.0, 1.0],
})
ev["inside"] = L._inside_frames(ev, frames)
print(ev.to_string(index=False))
```

Output:

```text
           min  max
period_id          
1          0.0  4.0
2          0.0  2.0
 period_id  t_raw  inside
         1  -0.03   False
         1  -0.01    True
         1   2.50    True
         1   4.02    True
         1   4.05   False
         2   3.00   False
         3   1.00   False
```

Half 1 runs from 0 s to 4 s. -0.01 s and 4.02 s are within the 0.02 s slack, -0.03 s and
4.05 s are not. An event at 3.0 s would be fine in half 1, but it is in half 2, which ends at
2 s. Half 3 has no frames at all.

**Used by:** [`labelled_events`](#labelled-events) (step 3).

---

<a id="u-merge-cotimed"></a>

## `_merge_cotimed`

*function, internal helper* · [`labels.py:458`](../../src/tracking_events/labels.py#L458)

```python
def _merge_cotimed(ev: pd.DataFrame, merge_within_s: float) -> pd.DataFrame:
```

Reduces the event list to one row per physical touch. The feed often describes one touch with
several entries logged at the same instant: a `recovery` (ball won) together with the `pass`
that the same player plays, or a duel together with the resulting ball contact. A touch can
carry only one label, so such entries are merged.

**Inputs** events sorted by `(period_id, t_raw)` with the columns `event_id`, `period_id`,
`t_raw`, `label_name`, `player_id` and `merged_event_ids`; and `merge_within_s`.
**Returns** the kept rows, with the ids of absorbed events written to `merged_event_ids`.

**How it works.**

1. Build *chains*: consecutive events of one half belong to the same chain while the gap to
   the previous event is at most `merge_within_s` (plus a float slack of 1e-6 s).
2. A chain of one event is kept as it is.
3. In a chain that contains passes or shots, these are grouped by player. Each player keeps
   one of them: the shot if there is one, otherwise the earliest pass (`best_of`). Passes and
   shots of **different** players are different touches and are all kept.
4. The `other` events of that chain are absorbed by the kept event with the highest priority
   (shot before pass, earlier before later).
5. A chain of only `other` events keeps its earliest event, which absorbs the rest.

```python
rows = [  # id, raw time, class, player
    ("a1", 10.000, "pass", "A"), ("a2", 10.016, "pass", "B"),
    ("b1", 20.000, "pass", "C"), ("b2", 20.000, "shot", "C"),
    ("c1", 30.000, "pass", "D"), ("c2", 30.020, "other", None),
    ("d1", 40.000, "other", None), ("d2", 40.040, "other", None), ("d3", 40.080, "other", None),
    ("e1", 50.000, "pass", "A"), ("e2", 50.000, "shot", "B"), ("e3", 50.000, "other", "C"),
    ("f1", 60.000, "pass", "A"),
]
ev = pd.DataFrame(rows, columns=["event_id", "t_raw", "label_name", "player_id"])
ev["period_id"] = 1
ev["merged_event_ids"] = ""

# copy of step 1 of the function, to show the chains
gap = np.diff(ev.t_raw.to_numpy(), prepend=-np.inf)
ev["chain"] = np.cumsum(gap > 1 / FPS + 1e-6)
print(ev[["event_id", "t_raw", "label_name", "player_id", "chain"]].to_string(index=False))
```

Output:

```text
event_id  t_raw label_name player_id  chain
      a1 10.000       pass         A      1
      a2 10.016       pass         B      1
      b1 20.000       pass         C      2
      b2 20.000       shot         C      2
      c1 30.000       pass         D      3
      c2 30.020      other       NaN      3
      d1 40.000      other       NaN      4
      d2 40.040      other       NaN      4
      d3 40.080      other       NaN      4
      e1 50.000       pass         A      5
      e2 50.000       shot         B      5
      e3 50.000      other         C      5
      f1 60.000       pass         A      6
```

```python
out = L._merge_cotimed(ev, 1 / FPS)
print(out[["event_id", "t_raw", "label_name", "player_id", "merged_event_ids"]].to_string(index=False))
print("merging switched off keeps", len(L._merge_cotimed(ev, -1)), "rows")
```

Output:

```text
event_id  t_raw label_name player_id merged_event_ids
      a1 10.000       pass         A                 
      a2 10.016       pass         B                 
      b2 20.000       shot         C               b1
      c1 30.000       pass         D               c2
      d1 40.000      other       NaN            d2,d3
      e1 50.000       pass         A                 
      e2 50.000       shot         B               e3
      f1 60.000       pass         A                 
merging switched off keeps 13 rows
```

Chain by chain:

- Chain 1: two passes of different players 16 ms apart. Both stay.
- Chain 2: a pass and a shot of the same player. The shot stays and absorbs the pass.
- Chain 3: a pass and an `other` event. The pass absorbs it.
- Chain 4: three `other` events, each one frame after the previous. The gaps link them into
  one chain although the first and the last are 0.08 s apart. The earliest stays.
- Chain 5: a pass by A, a shot by B and an `other` event. Pass and shot both stay, and the
  shot, as the highest priority, absorbs the `other` event.

**Used by:** [`labelled_events`](#labelled-events) (step 4). In `J03WPY` it turns 1,392 on-ball entries into
1,361 scoring events.

**Watch out:** passes and shots without a player id count as belonging to one unnamed
player, so two of them in one chain are merged.

---

<a id="u-merge-cotimed--best-of"></a>

## `_merge_cotimed.best_of`

*nested function* · [`labels.py:483`](../../src/tracking_events/labels.py#L483)

```python
def best_of(members: list[int]) -> int:
```

Picks the one event of a group that survives a merge. `members` is a list of row positions.
The winner is the member with the best class priority (`shot` 0, `pass` 1, `other` 2). If
several share it, the smallest row position wins, which is the earliest event because the
table is sorted by time. It reads the array `prio` (the priority number of every row) from
the enclosing function, so it cannot be imported; the example copies its two lines.

```python
names = np.array(["other", "pass", "shot", "pass", "shot"])
prio = np.array([L.CLASS_PRIORITY[n] for n in names])
print("row      :", np.arange(5))
print("class    :", names)
print("priority :", prio)


def best_of(members):  # copy of the nested function
    m = np.asarray(members)
    return int(m[np.lexsort((m, prio[m]))[0]])


print("best_of([1, 3])       ->", best_of([1, 3]))
print("best_of([0, 1, 4, 2]) ->", best_of([0, 1, 4, 2]))
print("best_of([0])          ->", best_of([0]))
```

Output:

```text
row      : [0 1 2 3 4]
class    : ['other' 'pass' 'shot' 'pass' 'shot']
priority : [2 1 0 1 0]
best_of([1, 3])       -> 1
best_of([0, 1, 4, 2]) -> 2
best_of([0])          -> 0
```

Rows 1 and 3 are both passes, so the earlier row 1 wins. In the second call rows 2 and 4 are
shots and row 2 is earlier; the order of the list does not matter.

**Used by:** [`_merge_cotimed`](#u-merge-cotimed), three times: per player among that player's passes and shots,
among the kept events to find the one that absorbs the `other` events, and for a chain of
only `other` events.

---

<a id="u-local-mean"></a>

## `_local_mean`

*function, internal helper* · [`labels.py:538`](../../src/tracking_events/labels.py#L538)

```python
def _local_mean(a: np.ndarray, w: int) -> np.ndarray:
```

A centred moving average over `w` rows, used to take the frame-to-frame jitter out of the ball
position. Each output row is the mean of the `w` input rows around it. At the two ends the
first or last row is repeated, so the output has the same length as the input and every value
depends only on rows at most `w` rows away.

**Inputs** an array with time along the first axis (here: ball x-y, shape `(n, 2)`), and the
window `w` in rows. `w <= 1` returns the input unchanged.

```python
a = np.array([0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 9.0])
print("input :", a)
print("w = 3 :", L._local_mean(a, 3))
print("w = 4 :", L._local_mean(a, 4))
print("w = 1 :", L._local_mean(a, 1))

xy = np.column_stack([a, -a])
print("2-D input, w = 3, columns are averaged separately:")
print(L._local_mean(xy, 3).T)
```

Output:

```text
input : [0. 0. 0. 3. 3. 3. 9.]
w = 3 : [0. 0. 1. 2. 3. 5. 7.]
w = 4 : [0.   0.75 1.5  2.25 4.5  6.   7.5 ]
w = 1 : [0. 0. 0. 3. 3. 3. 9.]
2-D input, w = 3, columns are averaged separately:
[[ 0.  0.  1.  2.  3.  5.  7.]
 [ 0.  0. -1. -2. -3. -5. -7.]]
```

With `w = 3` the value at position 2 is the mean of 0, 0 and 3, which is 1. The last value is
the mean of 3, 9 and a repeated 9, which is 7. With an even window (`w = 4`) the window covers
one row before and two rows after.

**Used by:** [`_sync_ball_kinematics`](#u-sync-ball-kinematics), with `w = 3` frames (`SYNC_SMOOTH_S = 0.12` s).

---

<a id="u-sync-ball-kinematics"></a>

## `_sync_ball_kinematics`

*function, internal helper* · [`labels.py:547`](../../src/tracking_events/labels.py#L547)

```python
def _sync_ball_kinematics(match: MatchData) -> dict[str, np.ndarray]:
```

Computes, for every tracking frame, three quantities that describe what the ball does at that
moment. [`_player_kicks`](#u-player-kicks) uses them to recognise a kick. This is a second, deliberately separate
computation from the one in the candidate detector, so that the synchronisation of the labels
does not depend on the candidates.

**Returns** a dict of arrays with one entry per frame of the match:

| Key | Shape | Meaning |
| --- | --- | --- |
| `xy` | `(n, 2)` | smoothed ball position in metres, `NaN` where the ball is not tracked |
| `speed_after` | `(n,)` | mean ball speed over the next 0.2 s, in m/s |
| `impulse` | `(n,)` | size of the change of velocity: mean velocity over the next 0.2 s minus mean velocity over the previous 0.2 s, in m/s |
| `period` | `(n,)` | the half of each frame |

**How it works,** separately for each half so that nothing is computed across the break:

1. Fill frames without a ball position with the last known position (the first known one at
   the start of the half).
2. Smooth x and y with [`_local_mean`](#u-local-mean) over 3 frames (`SYNC_SMOOTH_S = 0.12` s).
3. With `k = 5` frames (`SYNC_IMPULSE_WINDOW_S = 0.2` s): velocity before = (position now -
   position 5 frames ago) x 25 / 5, velocity after = (position in 5 frames - position now)
   x 25 / 5. At the edges of the half the first or last position is repeated.
4. `speed_after` is the length of the velocity after, `impulse` the length of the difference
   of the two velocities.

The example ball lies still and is kicked at frame 20 with 10 m/s along +x.

```python
ball = ball_path({20: (10.0, 0.0)}, n=40)
players = np.zeros((40, 2, 2))
m = tiny_match(ball, players)

kin = L._sync_ball_kinematics(m)
print({k: v.shape for k, v in kin.items()})
tab = pd.DataFrame({
    "frame": np.arange(40), "raw_x": ball[:, 0], "smooth_x": kin["xy"][:, 0],
    "speed_after": kin["speed_after"], "impulse": kin["impulse"],
})
print(tab.iloc[14:27].round(2).to_string(index=False))
```

Output:

```text
{'xy': (40, 2), 'speed_after': (40,), 'impulse': (40,), 'period': (40,)}
 frame  raw_x  smooth_x  speed_after  impulse
    14    0.0      0.00         0.00     0.00
    15    0.0      0.00         0.67     0.67
    16    0.0      0.00         2.00     2.00
    17    0.0      0.00         4.00     4.00
    18    0.0      0.00         6.00     6.00
    19    0.0      0.00         8.00     8.00
    20    0.0      0.13         9.33     8.67
    21    0.4      0.40        10.00     8.00
    22    0.8      0.80        10.00     6.00
    23    1.2      1.20        10.00     4.00
    24    1.6      1.60        10.00     2.00
    25    2.0      2.00        10.00     0.67
    26    2.4      2.40        10.00     0.00
```

The impulse rises from frame 15, five frames before the kick, because the look-ahead of 0.2 s
already reaches the moving ball. It peaks at the kick frame 20, where the 0.2 s before
are (almost) at rest and the 0.2 s after are at full speed, and falls back to zero once both
windows see the same speed. The peak is 8.67 instead of 10 m/s because of the smoothing.

A gap in the ball tracking gives `NaN` positions but finite speeds, computed from the filled
position:

```python
ball[30:33] = np.nan
kin = L._sync_ball_kinematics(tiny_match(ball, players))
tab = pd.DataFrame({"frame": np.arange(40), "smooth_x": kin["xy"][:, 0],
                    "speed_after": kin["speed_after"], "impulse": kin["impulse"]})
print(tab.iloc[27:35].round(2).to_string(index=False))
```

Output:

```text
 frame  smooth_x  speed_after  impulse
    27      2.80         6.67     3.33
    28      3.20         8.00     2.00
    29      3.47        10.67     1.33
    30       NaN        12.00     4.00
    31       NaN        14.00     8.00
    32       NaN        13.33     6.67
    33      4.80        12.00     4.00
    34      5.60         9.33     1.33
```

The ball of this example moves at a constant 10 m/s, so the true impulse is 0. While the
position is frozen during the gap, the ball seems to stop and then to jump, which produces a
spurious impulse around frames 30 to 33. Frames inside the gap can never become a kick,
because [`_player_kicks`](#u-player-kicks) requires a known ball position.

**Used by:** [`synchronise_events`](#synchronise-events) (once per match).

---

<a id="u-player-kicks"></a>

## `_player_kicks`

*function, internal helper* · [`labels.py:579`](../../src/tracking_events/labels.py#L579)

```python
def _player_kicks(match: MatchData, kin: dict[str, np.ndarray], pc: int) -> np.ndarray:
```

Finds the frames at which one particular player kicks the ball away. This is the kick rule of
the label synchronisation: a pass or shot in the feed names a player, and the true time of
that event is one of this player's kicks.

**Inputs** the match, the dict from [`_sync_ball_kinematics`](#u-sync-ball-kinematics), and `pc`, the column of the
player in `match.player_xy` (the position of the player's id in `match.player_ids`).
**Returns** a sorted array of frame indices, empty if the player never kicks.

**How it works.** A frame qualifies when all of these hold:

| Condition | Constant | Value |
| --- | --- | --- |
| the player is close to the (smoothed) ball, in x-y | `SYNC_CONTACT_DIST_M` | at most 1.8 m |
| the ball is fast right after the frame (`speed_after`) | `SYNC_KICK_MIN_SPEED` | at least 5 m/s |
| a moment later, in the same half, ... | `SYNC_LEAVE_AFTER_S` | 0.6 s = 15 frames later |
| ... the ball is clearly further from the player than now | `SYNC_LEAVE_DIST_M` | at least 2.5 m further |

The last condition separates a kick from a dribble, where the ball is fast but stays with the
player. Frames where the player or the ball is not tracked never qualify. A kick makes several
neighbouring frames qualify, so in a last step only the qualifying frame with the strongest
`impulse` within 0.2 s on either side (`SYNC_KICK_SEPARATION_S`, 5 frames) is kept; on equal
impulse the earliest frame.

In the example the ball is kicked at frame 125 with 10 m/s. `P0` stands 0.4 m behind the ball
and stays there. `P1` runs along with the ball, 0.5 m beside it.

```python
ball = ball_path({125: (10.0, 0.0), 200: (0.0, 0.0)})
players = np.zeros((500, 2, 2))
players[:, 0] = ball[125] - [0.4, 0.0]     # P0: stands where the kick happens
players[:, 1] = ball + [0.0, 0.5]          # P1: always next to the ball
m = tiny_match(ball, players)
kin = L._sync_ball_kinematics(m)

# the four conditions for P0, recomputed here to show them
d = np.hypot(*(m.player_xy[:, 0] - kin["xy"]).T)
later = np.minimum(np.arange(500) + 15, 499)
tab = pd.DataFrame({"frame": np.arange(500), "dist_m": d, "speed_after": kin["speed_after"],
                    "dist_gain_m": d[later] - d, "impulse": kin["impulse"]})
tab["qualifies"] = (tab.dist_m <= 1.8) & (tab.speed_after >= 5.0) & (tab.dist_gain_m >= 2.5)
print(tab.iloc[120:131].round(2).to_string(index=False))
```

Output:

```text
 frame  dist_m  speed_after  dist_gain_m  impulse  qualifies
   120    0.40         0.67         4.00     0.67      False
   121    0.40         2.00         4.40     2.00      False
   122    0.40         4.00         4.80     4.00      False
   123    0.40         6.00         5.20     6.00       True
   124    0.40         8.00         5.60     8.00       True
   125    0.53         9.33         5.87     8.67       True
   126    0.80        10.00         6.00     8.00       True
   127    1.20        10.00         6.00     6.00       True
   128    1.60        10.00         6.00     4.00       True
   129    2.00        10.00         6.00     2.00      False
   130    2.40        10.00         6.00     0.67      False
```

```python
print("kicks of P0:", L._player_kicks(m, kin, 0))
print("kicks of P1:", L._player_kicks(m, kin, 1))
```

Output:

```text
kicks of P0: [125]
kicks of P1: []
```

For `P0`, frames 123 to 128 qualify: before 123 the ball is too slow, after 128 it is already
more than 1.8 m away. Among them frame 125 has the strongest impulse, so the kick is at frame
125. `P1` is always 0.5 m from the ball, so the ball never gets 2.5 m further away from him and
no frame qualifies.

**Used by:** [`synchronise_events`](#synchronise-events), once per player who has a pass or shot in the feed.

**Watch out:** the returned numbers are row positions in `match.frames` (which equal
`frame_idx`), counted over the whole match, not per half.

---

<a id="u-align-in-order"></a>

## `_align_in_order`

*function, internal helper* · [`labels.py:619`](../../src/tracking_events/labels.py#L619)

```python
def _align_in_order(ev_t: np.ndarray, kick_t: np.ndarray, window: float) -> list[int]:
```

Decides which event of a player belongs to which kick of that player. Both lists are sorted
by time. Each event gets at most one kick, each kick at most one event, a pair must be within
`window` seconds, and the pairs must not cross: a later event never gets an earlier kick than
an earlier event. Among all such assignments it takes the one with the most pairs, and among
those the one with the smallest total time shift.

**Inputs** event times and kick times (seconds, sorted), and `window`.
**Returns** a list with one entry per event: the position of its kick, or `-1`.

**How it works.** It is the dynamic programme known from sequence alignment. `f[i][j]` is the
best score using the first `i` events and the first `j` kicks. It is the best of three
options: leave event `i` out, leave kick `j` out, or pair the two if they are within the
window. A pair scores `big - |time difference|`, with the difference in units of 0.1 ms and
`big` larger than all differences together, so one more pair always beats any saving in time.
Walking back through the table gives the pairs.

The example is a player who passes twice within 1.5 s, and a feed that logged both passes
1.2 s late:

```python
kick_t = np.array([5.00, 6.48])
ev_t = kick_t + 1.2
print("kicks :", kick_t)
print("events:", ev_t)
print("|event - kick| in s, rows = events, columns = kicks:")
print(np.abs(ev_t[:, None] - kick_t[None, :]))
print("nearest kick of each event:", np.abs(ev_t[:, None] - kick_t[None, :]).argmin(axis=1))
print("_align_in_order           :", L._align_in_order(ev_t, kick_t, window=3.0))
```

Output:

```text
kicks : [5.   6.48]
events: [6.2  7.68]
|event - kick| in s, rows = events, columns = kicks:
[[1.2  0.28]
 [2.68 1.2 ]]
nearest kick of each event: [1 1]
_align_in_order           : [0, 1]
```

Taken alone, the first event (6.20 s) is nearest to the *second* kick (6.48 s, only 0.28 s
away). Both events would then want kick 1. The assignment in order gives each event its own
kick: 2 pairs with a total shift of 2.4 s beat 1 pair with a shift of 0.28 s.

```python
print("one event, two kicks     :", L._align_in_order(np.array([6.2]), kick_t, 3.0))
print("window 1.0 s             :", L._align_in_order(ev_t, kick_t, 1.0))
print("third event far away     :", L._align_in_order(np.array([6.2, 7.68, 20.0]), kick_t, 3.0))
print("no kicks                 :", L._align_in_order(ev_t, np.array([]), 3.0))
```

Output:

```text
one event, two kicks     : [1]
window 1.0 s             : [1, -1]
third event far away     : [0, 1, -1]
no kicks                 : [-1, -1]
```

A single event takes its nearest kick. With a window of 1.0 s the true kicks (1.2 s away) are
out of reach: the first event can only take kick 1, and the second event is left without one.
This is a wrong assignment that the 3 s window of the pipeline avoids.

**Used by:** [`synchronise_events`](#synchronise-events), per player and half.

---

<a id="synchronise-events"></a>

## `synchronise_events`

*function* · [`labels.py:658`](../../src/tracking_events/labels.py#L658)

```python
def synchronise_events(
    events: pd.DataFrame, match: MatchData, window_s: float = SYNC_WINDOW_S
) -> pd.DataFrame:
```

Moves every pass and shot of the feed onto the moment at which the player named by the event
kicks the ball. This is the second and decisive repair of the label clock. The per-half offset
removes the average error, but single events are still up to a few seconds off. Here each
event is corrected on its own, using only two facts from the label (who, and roughly when) and
the tracking. The result is the `synced` label variant, the primary one of the project.

**Inputs**

- `events`: output of [`labelled_events`](#labelled-events) (times already shifted by the per-half offset).
- `match`: the tracking (ball and player positions).
- `window_s`: how far from the event time a kick may be (default `SYNC_WINDOW_S = 3.0` s).

**Returns** a copy of `events`, sorted by `(period_id, t, event_id)`, in which

| Column | Meaning |
| --- | --- |
| `t`, `frame_idx` | time and frame of the kick for moved events, unchanged otherwise |
| `t_aligned` | the time before this step |
| `sync_shift_s` | `t - t_aligned`; negative when the kick was earlier than the feed says; 0 if not moved |
| `synced` | `True` if the event was moved onto a kick |

**How it works.**

1. Compute the ball kinematics once ([`_sync_ball_kinematics`](#u-sync-ball-kinematics)).
2. Select the events that can be synchronised: class `pass` or `shot`, and a `player_id` that
   exists in the tracking.
3. For each such player, find all his kicks in the match ([`_player_kicks`](#u-player-kicks)).
4. For each half, assign the player's events to his kicks of that half within `window_s`,
   keeping the time order ([`_align_in_order`](#u-align-in-order)). An assigned event takes the time and frame of
   its kick.
5. Resolve collisions. If two moved events end up within `SYNC_COLLISION_S = 0.08` s of each
   other in the same half (two players were at the ball for the same kick), the one with the
   smaller shift keeps the kick and the other goes back to its aligned time.

Events of class `other`, events of players who are not tracked and events without a kick in
reach keep their aligned time. The function never sees the candidates.

In the example `P0` passes twice, at frames 125 and 162 (5.00 s and 6.48 s): he kicks the ball
along +x, and it is kicked again towards +y. The feed logged both passes 1.2 s late. It also
has a duel and a pass by a player who is not in the tracking.

```python
ball = ball_path({125: (10.0, 0.0), 162: (0.0, 10.0), 240: (0.0, 0.0)})
players = np.zeros((500, 2, 2))
players[:144, 0] = ball[125] - [0.3, 0.0]    # P0 at the first kick ...
players[144:, 0] = ball[162] + [0.3, 0.0]    # ... and then at the second
players[:, 1] = [-30.0, 30.0]                # P1 far away
m = tiny_match(ball, players)

raw = feed([5.0 + 1.2, 6.48 + 1.2, 8.0, 9.0], ["pass", "pass", "TacklingGame", "pass"],
           players=["P0", "P0", None, "NOT_TRACKED"])
aligned = L.labelled_events(raw, "SYN", None, m.frames)
print(aligned[["event_id", "t", "frame_idx", "label_name", "player_id"]].to_string(index=False))
```

Output:

```text
event_id    t  frame_idx label_name   player_id
      r0 6.20        155       pass          P0
      r1 7.68        192       pass          P0
      r2 8.00        200      other         NaN
      r3 9.00        225       pass NOT_TRACKED
```

The steps for `P0` by hand:

```python
kin = L._sync_ball_kinematics(m)
kicks = L._player_kicks(m, kin, 0)
kick_t = m.frames["t"].to_numpy()[kicks]
print("kick frames of P0:", kicks, " times:", kick_t)
ev_t = aligned.loc[aligned.player_id == "P0", "t"].to_numpy()
print("event times of P0:", ev_t)
print("assignment       :", L._align_in_order(ev_t, kick_t, 3.0))
```

Output:

```text
kick frames of P0: [125 162]  times: [5.   6.48]
event times of P0: [6.2  7.68]
assignment       : [0, 1]
```

```python
out = L.synchronise_events(aligned, m)
cols = ["event_id", "label_name", "player_id", "t_aligned", "t", "sync_shift_s", "synced", "frame_idx"]
print(out[cols].round(2).to_string(index=False))
```

Output:

```text
event_id label_name   player_id  t_aligned    t  sync_shift_s  synced  frame_idx
      r0       pass          P0       6.20 5.00          -1.2    True        125
      r1       pass          P0       7.68 6.48          -1.2    True        162
      r2      other         NaN       8.00 8.00           0.0   False        200
      r3       pass NOT_TRACKED       9.00 9.00           0.0   False        225
```

Both passes of `P0` move 1.2 s back onto their kicks, although the first one was logged closer
to the second kick. The duel (`other`) and the pass of the untracked player stay where they
were.

A collision: one kick at frame 125 (5.0 s) with both players within reach of the ball, and one
pass logged for each of them.

```python
ball = ball_path({125: (10.0, 0.0), 200: (0.0, 0.0)})
players = np.zeros((500, 2, 2))
players[:, 0] = ball[125] - [0.4, 0.0]
players[:, 1] = ball[125] - [0.4, 0.5]
m2 = tiny_match(ball, players)
raw = feed([5.3, 6.0], ["pass", "pass"], players=["P0", "P1"])
out = L.synchronise_events(L.labelled_events(raw, "SYN", None, m2.frames), m2)
print(out[["event_id", "player_id", "t_aligned", "t", "sync_shift_s", "synced"]].to_string(index=False))
```

Output:

```text
event_id player_id  t_aligned   t  sync_shift_s  synced
      r0        P0        5.3 5.0          -0.3    True
      r1        P1        6.0 6.0           0.0   False
```

Both events were first moved onto the kick at 5.0 s. The event of `P0` has the smaller shift
(0.3 s against 1.0 s) and keeps it; the event of `P1` is put back to 6.0 s.

On the real match `J03WPY`, including the pass from the introduction of this module:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
offsets = L.estimate_time_offsets(cand, m.events, 0.5, match=m)
aligned = L.labelled_events(m.events, m.match_id, offsets, m.frames)
synced = L.synchronise_events(aligned, m)

print(synced.groupby("label_name")["synced"].agg(moved="sum", events="count").to_string())
shift = synced.loc[synced.synced, "sync_shift_s"]
print("shift of moved events, quantiles 5% / 25% / 50% / 75% / 95%:",
      shift.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_list())

r = synced[synced.event_id == "18237400000306"].iloc[0]
print(f"\nevent {r.event_id}: logged {r.t_raw:.2f}, aligned {r.t_aligned:.2f}, "
      f"moved to {r.t:.2f} (shift {r.sync_shift_s:+.2f} s)")
near = cand[(cand.period_id == 1) & cand.t.between(r.t_aligned - 1.5, r.t_aligned + 1.0)]
print("candidates nearby:", near.t.round(2).to_list())
```

Output:

```text
            moved  events
label_name               
other           0     444
pass          786     891
shot           20      26
shift of moved events, quantiles 5% / 25% / 50% / 75% / 95%: [-2.15, -0.71, 0.11, 0.75, 1.65]

event 18237400000306: logged 1128.86, aligned 1128.78, moved to 1127.72 (shift -1.06 s)
candidates nearby: [1127.72, 1128.76]
```

786 of 891 passes and 20 of 26 shots find a kick of their player. Half of the moved events are
shifted by more than about 0.7 s: a quarter by more than 0.71 s back, a quarter by more than
0.75 s forward. After the per-half offset the example pass sits 0.02 s from the candidate at
1128.76 s. It is moved to 1127.72 s, the kick of its player, where the detector also has a
candidate.

**Used by:** [`build_dataset.variant_events`](build_dataset.md#variant-events).

**Watch out:** the search starts from `t_aligned` when that column exists, so calling the
function twice does not move an event twice. Because `other` events are never moved, that
class keeps the noisy clock in the `synced` variant.

---

<a id="u-components"></a>

## `_components`

*function, internal helper* · [`labels.py:740`](../../src/tracking_events/labels.py#L740)

```python
def _components(ct: np.ndarray, et: np.ndarray, tol: float) -> list[tuple[np.ndarray, np.ndarray]]:
```

Splits the matching problem of a half into small independent pieces. Think of a graph with an
edge between a candidate and an event whenever they are within `tol` seconds of each other. A
*connected component* is a group of candidates and events that are linked through such edges.
A pair can only be formed inside a component, so each component can be solved alone, and most
contain just one candidate and one event.

**Inputs** candidate times, event times (any order) and `tol`.
**Returns** a list of `(candidate positions, event positions)`, positions referring to the
input arrays. Candidates and events without any partner in reach appear in no component.

**How it works.** Both arrays are sorted. Each event has a contiguous range of candidates in
reach. Going through the events in time order, an event whose range overlaps the range
collected so far joins the current component; otherwise a new component starts.

```python
ct = np.array([10.0, 10.6, 20.0, 30.0, 20.4])
et = np.array([10.45, 20.3, 11.0, 40.0])
print("candidates:", ct)
print("events    :", et)
for cpos, epos in L._components(ct, et, tol=0.5):
    print(f"component: candidates {cpos} at {ct[cpos]}   events {epos} at {et[epos]}")
```

Output:

```text
candidates: [10.  10.6 20.  30.  20.4]
events    : [10.45 20.3  11.   40.  ]
component: candidates [0 1] at [10.  10.6]   events [0 2] at [10.45 11.  ]
component: candidates [2 4] at [20.  20.4]   events [1] at [20.3]
```

The events at 10.45 s and 11.0 s share the candidate at 10.6 s, so they form one component with
both early candidates. The event at 20.3 s reaches the candidates at 20.0 s and 20.4 s. The
candidate at 30.0 s and the event at 40.0 s have nobody within 0.5 s.

**Used by:** [`match_pairs`](#match-pairs).

---

<a id="match-pairs"></a>

## `match_pairs`

*function* · [`labels.py:769`](../../src/tracking_events/labels.py#L769)

```python
def match_pairs(
    cand_t: np.ndarray,
    ev_t: np.ndarray,
    ev_priority: np.ndarray,
    tolerance_s: float,
) -> list[tuple[int, int]]:
```

The one-to-one matching of candidates and events within one half. Every candidate gets at
most one event and every event at most one candidate, and a pair must be within `tolerance_s`.
The rule for choosing among the possible matchings has three levels:

1. as many pairs as possible,
2. then the smallest total time difference (measured in units of 0.1 ms),
3. then, on an exact tie, pairs with higher-priority events (`ev_priority` lower: shot before
   pass before other).

Taking the nearest event for each candidate is not good enough, as the first example shows.

**Inputs** candidate times, event times, one priority number per event (0, 1 or 2), and the
tolerance in seconds. **Returns** a sorted list of `(candidate position, event position)`.

**How it works.** For each component from [`_components`](#u-components), a cost matrix (candidates x events)
is built and the assignment with the lowest total cost is computed with
`scipy.optimize.linear_sum_assignment`. The three levels are packed into one number per pair:

- `pair_cost = w * dt + priority`, where `dt` is the time difference in 0.1 ms units and
  `w = 2 * n + 1` (`n` is the largest possible number of pairs). The priorities of all pairs
  add up to less than `w`, so they can only decide between solutions with equal total `dt`.
- A pair within the tolerance costs `pair_cost - bonus`, where `bonus` is larger than all pair
  costs together. Each extra pair therefore lowers the total, whatever its `dt`.
- A pair outside the tolerance costs 0 and is discarded afterwards.

Two candidates and two passes:

```python
cand_t = np.array([10.0, 10.6])
ev_t = np.array([10.45, 11.0])
prio = np.array([1, 1])           # two passes
dt = np.abs(cand_t[:, None] - ev_t[None, :])
print("|dt| in s, rows = candidates, columns = events:")
print(dt)
print("within 0.5 s:")
print(dt <= 0.5 + 1e-6)
print("pairs:", L.match_pairs(cand_t, ev_t, prio, tolerance_s=0.5))
```

Output:

```text
|dt| in s, rows = candidates, columns = events:
[[0.45 1.  ]
 [0.15 0.4 ]]
within 0.5 s:
[[ True False]
 [ True  True]]
pairs: [(0, 0), (1, 1)]
```

The nearest pair is candidate 1 with event 0 (0.15 s). Taking it first would leave event 1
without a candidate, because candidate 0 is 1.0 s away from it. The function returns the two
pairs (0, 0) and (1, 1) with differences 0.45 s and 0.40 s. The cost matrix behind this,
recomputed with the formulas of the function:

```python
valid = dt <= 0.5 + 1e-6
n = 2
pair_cost = (2 * n + 1) * np.round(dt * 1e4) + prio[None, :]
bonus = n * pair_cost[valid].max() + 1
cost = np.where(valid, pair_cost - bonus, 0.0)
print("pair_cost:")
print(pair_cost.astype(int))
print("bonus:", int(bonus))
print("cost:")
print(cost.astype(int))
print("both pairs    :", int(cost[0, 0] + cost[1, 1]))
print("nearest only  :", int(cost[1, 0] + cost[0, 1]))
```

Output:

```text
pair_cost:
[[22501 50001]
 [ 7501 20001]]
bonus: 45003
cost:
[[-22502      0]
 [-37502 -25002]]
both pairs    : -47504
nearest only  : -37502
```

Two pairs collect the bonus twice and give the lower total.

The priority only decides exact ties:

```python
c = np.array([10.0])
print("other 9.8, pass 10.2, shot 10.2 ->", L.match_pairs(c, np.array([9.8, 10.2, 10.2]), np.array([2, 1, 0]), 0.5))
print("other 9.8, pass 10.2            ->", L.match_pairs(c, np.array([9.8, 10.2]), np.array([2, 1]), 0.5))
print("other 10.1, shot 10.3           ->", L.match_pairs(c, np.array([10.1, 10.3]), np.array([2, 0]), 0.5))
print("pass 10.6 (too far)             ->", L.match_pairs(c, np.array([10.6]), np.array([1]), 0.5))
```

Output:

```text
other 9.8, pass 10.2, shot 10.2 -> [(0, 2)]
other 9.8, pass 10.2            -> [(0, 1)]
other 10.1, shot 10.3           -> [(0, 0)]
pass 10.6 (too far)             -> []
```

In the first two lines all events are exactly 0.2 s from the candidate, and the shot (event 2),
then the pass (event 1) wins. In the third line the `other` event is nearer than the shot and
wins in spite of its class.

**Used by:** [`label_candidates`](#label-candidates), once per half.

---

<a id="label-candidates"></a>

## `label_candidates`

*function* · [`labels.py:805`](../../src/tracking_events/labels.py#L805)

```python
def label_candidates(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
```

Writes the labels: each candidate receives the class of the event it is matched to, or
`no_event`. This is the last step of the label pipeline, and its output is the table the
models are trained on (after the features are added).

**Inputs**

- `candidates`: any table with `period_id` and `t`; other columns are carried along.
- `events`: output of [`labelled_events`](#labelled-events) or [`synchronise_events`](#synchronise-events) for the same match (the
  columns `period_id`, `t`, `label_name`, `event_id` are read).
- `tolerance_s`: maximum time difference of a pair (default 0.5 s; the `rawclock` variant uses
  1.0 s).

**Returns** a copy of `candidates`, same rows in the same order, with four more columns:

| Column | Meaning |
| --- | --- |
| `label` | class number: 0 `no_event`, 1 `pass`, 2 `shot`, 3 `other` |
| `label_name` | the same as text |
| `event_id` | id of the matched event, `None` if unmatched |
| `event_dt` | candidate time minus event time in seconds, `NaN` if unmatched |

**How it works.** For each half, [`match_pairs`](#match-pairs) matches the candidate times to the event times
one-to-one (most pairs, then smallest total time difference, then class priority). Nothing is
matched across halves. Events that end up without a candidate do not appear in the output;
they count as misses when a model is scored end to end.

```python
c = pd.concat([cands([10.0, 10.6, 20.0, 30.0], 1), cands([10.0], 2)], ignore_index=True)
c["some_feature"] = [0.1, 0.2, 0.3, 0.4, 0.5]
ev = scoring([10.45, 11.0, 20.3, 31.0, 10.2], ["pass", "pass", "shot", "other", "pass"],
             period=[1, 1, 1, 1, 2])
print(ev.to_string(index=False))
print()
out = L.label_candidates(c, ev, tolerance_s=0.5)
print(out.drop(columns="match_id").to_string(index=False))
```

Output:

```text
event_id  period_id     t label_name
      e0          1 10.45       pass
      e1          1 11.00       pass
      e2          1 20.30       shot
      e3          1 31.00      other
      e4          2 10.20       pass

 period_id  frame_idx    t  some_feature  label label_name event_id  event_dt
         1        250 10.0           0.1      1       pass       e0     -0.45
         1        265 10.6           0.2      1       pass       e1     -0.40
         1        500 20.0           0.3      2       shot       e2     -0.30
         1        750 30.0           0.4      0   no_event     None       NaN
         2        250 10.0           0.5      1       pass       e4     -0.20
```

The two candidates at 10.0 s and 10.6 s share the two passes `e0` and `e1` so that both are
matched. The candidate at 30.0 s stays `no_event` because `e3` is 1.0 s away. The candidate at
10.0 s of half 2 only sees the half-2 event `e4`. `event_dt` is negative when the candidate is
earlier than the event.

On the real match, both label variants:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
offsets = L.estimate_time_offsets(cand, m.events, 0.5, match=m)
aligned = L.labelled_events(m.events, m.match_id, offsets, m.frames)
synced = L.synchronise_events(aligned, m)

lab_synced = L.label_candidates(cand, synced, 0.5)
lab_raw = L.label_candidates(cand, aligned, 1.0)
print("synced,   0.5 s:", lab_synced.label_name.value_counts().to_dict())
print("rawclock, 1.0 s:", lab_raw.label_name.value_counts().to_dict())
print("candidates with a different label in the two variants:",
      int((lab_synced.label != lab_raw.label).sum()), "of", len(cand))
print(lab_synced[["period_id", "t", "label", "label_name", "event_id", "event_dt"]].head(6).to_string(index=False))
```

Output:

```text
synced,   0.5 s: {'no_event': 1306, 'pass': 821, 'other': 192, 'shot': 21}
rawclock, 1.0 s: {'no_event': 1245, 'pass': 769, 'other': 314, 'shot': 12}
candidates with a different label in the two variants: 774 of 2340
 period_id     t  label label_name       event_id  event_dt
         1  1.68      0   no_event           None       NaN
         1  3.40      1       pass 18237400000007       0.0
         1  6.24      1       pass 18237400000009       0.0
         1 10.12      0   no_event           None       NaN
         1 11.48      0   no_event           None       NaN
         1 11.96      1       pass 18237400000010       0.0
```

The two variants use the same candidates, but about a third of the candidates get a different
label. In the `synced` rows shown, `event_dt` is exactly 0: the synchronisation moved these
passes onto a kick frame, and the detector has a candidate at that very frame.

**Used by:** [`build_dataset.build_match_table`](build_dataset.md#build-match-table) (the dataset), [`build_dataset._matching_rows`](build_dataset.md#u-matching-rows)
and [`build_dataset.process_match`](build_dataset.md#process-match) (reports).

**Watch out:** only halves that have candidates are processed, and the events must all have a
class in `CLASS_PRIORITY` (`pass`, `shot`, `other`), otherwise a `KeyError` is raised.

---

<a id="u-per-class-table"></a>

## `_per_class_table`

*function, internal helper* · [`labels.py:861`](../../src/tracking_events/labels.py#L861)

```python
def _per_class_table(names: np.ndarray, hit: np.ndarray, classes: Iterable[str]) -> pd.DataFrame:
```

Formats a hit-or-miss result per event into the small summary table that both recall
functions return. `names` holds the class of each event, `hit` says whether the event counts
as found, and `classes` lists the classes to report. A row `all` for all events is appended.

**Returns** a DataFrame with the columns `label_name`, `n_events`, `n_matched` and `recall`
(`n_matched / n_events`, `NaN` for a class without events).

```python
names = np.array(["pass", "pass", "pass", "other", "other"])
hit = np.array([True, True, False, False, True])
print(L._per_class_table(names, hit, ("pass", "shot", "other")).round(3).to_string(index=False))
```

Output:

```text
label_name  n_events  n_matched  recall
      pass         3          2   0.667
      shot         0          0     NaN
     other         2          1   0.500
       all         5          3   0.600
```

Two of three passes and one of two `other` events are hits. There is no shot, so its recall is
`NaN`.

**Used by:** [`candidate_recall`](#candidate-recall), [`matching_rate`](#matching-rate).

---

<a id="candidate-recall"></a>

## `candidate_recall`

*function* · [`labels.py:878`](../../src/tracking_events/labels.py#L878)

```python
def candidate_recall(
    candidates: pd.DataFrame,
    events: pd.DataFrame,
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
```

Measures how many events have **any** candidate within `tolerance_s`, per class. It is the
upper limit for everything that follows: an event without a candidate nearby can never be
detected. It is also the number that exposed the clock problem.

The check is not one-to-one: two events may count the same candidate. For the strict version
see [`matching_rate`](#matching-rate).

**Inputs** the candidate table, the scoring events (`period_id`, `t`, `label_name`) and the
tolerance. **Returns** one row per class (`pass`, `shot`, `other`) plus `all`, with
`n_events`, `n_matched` and `recall`.

```python
c = cands([10.0, 20.0, 30.0])
ev = scoring([10.1, 10.2, 20.6, 30.0, 50.0], ["pass", "pass", "shot", "other", "pass"])
ev["nearest_dt"] = L._nearest_abs_dt(c.period_id.to_numpy(), c.t.to_numpy(),
                                     ev.period_id.to_numpy(), ev.t.to_numpy())
print(ev.round(2).to_string(index=False))
print()
print(L.candidate_recall(c, ev, tolerance_s=0.5).round(3).to_string(index=False))
```

Output:

```text
event_id  period_id    t label_name  nearest_dt
      e0          1 10.1       pass         0.1
      e1          1 10.2       pass         0.2
      e2          1 20.6       shot         0.6
      e3          1 30.0      other         0.0
      e4          1 50.0       pass        20.0

label_name  n_events  n_matched  recall
      pass         3          2   0.667
      shot         1          0   0.000
     other         1          1   1.000
       all         5          3   0.600
```

The two passes at 10.1 s and 10.2 s both count the candidate at 10.0 s. The shot is 0.6 s from
its nearest candidate and the last pass 20 s, so both are missed.

On the real match, for passes and shots on the three clocks the project compares:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
offsets = L.estimate_time_offsets(cand, m.events, 0.5, match=m)
clocks = {
    "feed clock as logged": L.labelled_events(m.events, m.match_id, None, m.frames),
    "per-half offset": L.labelled_events(m.events, m.match_id, offsets, m.frames),
}
clocks["synchronised"] = L.synchronise_events(clocks["per-half offset"], m)
for name, ev in clocks.items():
    ps = ev[ev.label_name.isin(["pass", "shot"])]
    r05 = L.candidate_recall(cand, ps, 0.5).set_index("label_name").loc["all"]
    r10 = L.candidate_recall(cand, ps, 1.0).set_index("label_name").loc["all"]
    print(f"{name:22s} {int(r05.n_events)} passes and shots, with a candidate "
          f"within 0.5 s: {r05.recall:.1%}, within 1.0 s: {r10.recall:.1%}")
```

Output:

```text
feed clock as logged   917 passes and shots, with a candidate within 0.5 s: 64.3%, within 1.0 s: 89.2%
per-half offset        917 passes and shots, with a candidate within 0.5 s: 66.6%, within 1.0 s: 87.5%
synchronised           917 passes and shots, with a candidate within 0.5 s: 93.9%, within 1.0 s: 96.5%
```

On the logged and the offset clock about a third of the passes and shots have no candidate
within 0.5 s. After the synchronisation almost all have one. That number is high partly by
construction, because the synchronisation moves events onto kicks and kicks are what the
candidate detector looks for.

**Used by:** [`build_dataset._recall_rows`](build_dataset.md#u-recall-rows), [`build_dataset._clock_crossfit`](build_dataset.md#u-clock-crossfit),
[`build_dataset.process_match`](build_dataset.md#process-match). The pooled numbers are in `results/candidate_recall.md`.

---

<a id="matching-rate"></a>

## `matching_rate`

*function* · [`labels.py:898`](../../src/tracking_events/labels.py#L898)

```python
def matching_rate(labelled_candidates: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
```

Measures how many events received **their own** candidate in the one-to-one matching, per
class. It is the strict counterpart of [`candidate_recall`](#candidate-recall) and is never higher: when two events
are near one candidate, only one of them is matched.

**Inputs** the output of [`label_candidates`](#label-candidates), and the events that were passed to it. There is
no tolerance argument; the tolerance is the one used in [`label_candidates`](#label-candidates).
**Returns** the same table layout as [`candidate_recall`](#candidate-recall).

**How it works.** It collects the `event_id` values that appear in the labelled candidates and
checks for each event whether its id is among them.

```python
c = cands([10.0, 20.0, 30.0])
ev = scoring([10.1, 10.2, 20.6, 30.0, 50.0], ["pass", "pass", "shot", "other", "pass"])
lab = L.label_candidates(c, ev, 0.5)
print(lab[["t", "label_name", "event_id", "event_dt"]].to_string(index=False))
print()
print("one-to-one matching rate:")
print(L.matching_rate(lab, ev).round(3).to_string(index=False))
print("candidate recall, for comparison:")
print(L.candidate_recall(c, ev, 0.5).round(3).to_string(index=False))
```

Output:

```text
   t label_name event_id  event_dt
10.0       pass       e0      -0.1
20.0   no_event     None       NaN
30.0      other       e3       0.0

one-to-one matching rate:
label_name  n_events  n_matched  recall
      pass         3          1   0.333
      shot         1          0   0.000
     other         1          1   1.000
       all         5          2   0.400
candidate recall, for comparison:
label_name  n_events  n_matched  recall
      pass         3          2   0.667
      shot         1          0   0.000
     other         1          1   1.000
       all         5          3   0.600
```

The candidate at 10.0 s can take only one of the two passes next to it (`e0`, the nearer one).
The recall counts 2 of 3 passes, the matching rate 1 of 3.

On the real match, synchronised labels at 0.5 s:

```python
from tracking_events.data import load_match
from tracking_events.candidates import find_candidates

m = load_match("J03WPY")
cand = find_candidates(m)
offsets = L.estimate_time_offsets(cand, m.events, 0.5, match=m)
synced = L.synchronise_events(L.labelled_events(m.events, m.match_id, offsets, m.frames), m)
lab = L.label_candidates(cand, synced, 0.5)
print("one-to-one matching rate:")
print(L.matching_rate(lab, synced).round(3).to_string(index=False))
print("candidate recall:")
print(L.candidate_recall(cand, synced, 0.5).round(3).to_string(index=False))
```

Output:

```text
one-to-one matching rate:
label_name  n_events  n_matched  recall
      pass       891        821   0.921
      shot        26         21   0.808
     other       444        192   0.432
       all      1361       1034   0.760
candidate recall:
label_name  n_events  n_matched  recall
      pass       891        840   0.943
      shot        26         21   0.808
     other       444        250   0.563
       all      1361       1111   0.816
```

The `other` class loses most between the two numbers (250 against 192). These events are not
synchronised, and many of them share their nearest candidate with another event.

**Used by:** [`build_dataset._matching_rows`](build_dataset.md#u-matching-rows).

---

<a id="tests"></a>

## Tests: `tests/test_labels.py`

The tests pin down the class mapping, the offset estimate, the merging of co-timed events, the
kick synchronisation and the one-to-one matching. All inputs are synthetic: hand-written lists
of candidate and event times, and small matches in which a ball at rest is kicked at a known
frame next to a known player. The matching is additionally compared with an exhaustive search
on 300 random small cases.

- `cands` — helper: a candidate table from a list of times (and halves).
- `events` — helper: already classified scoring events (`e0`, `e1`, ...) from times and class names.
- `raw_events` — helper: a raw feed (`r0`, `r1`, ...) from times and feed type names, without player ids.
- `test_event_classes_basic` — pass, shot and duel map to `pass`, `shot`, `other`; `Delete` and `ball_out` map to `None`; the mapping produces exactly the three scoring classes.
- `test_unknown_type_maps_to_none_with_warning` — a feed type that is not in the table is dropped and named in a logged warning.
- `test_mapping_covers_every_cached_event_type` — every event type that occurs in the cached real matches has an entry in the mapping (skipped when no match is cached).
- `test_exact_hit_and_tolerance_edges` — an event exactly 0.5 s from a candidate is still matched, one 0.52 s away is not; `event_dt` is candidate time minus event time and `NaN` when unmatched.
- `test_two_events_one_candidate_priority` — when several events are equally far from one candidate, shot beats pass beats other; when they are not equally far, the nearer one wins whatever its class.
- `test_two_candidates_one_event_nearest_wins` — of two candidates within reach of one event, the nearer gets the label and the other stays `no_event`.
- `test_matching_maximises_number_of_pairs` — the matching gives up the closest pair when that lets two events be matched instead of one.
- `test_no_cross_period_matches` — a candidate and an event at the same time in different halves are not matched.
- `test_label_candidates_keeps_columns_and_order` — the labelled table has the input rows in their original (unsorted) order and keeps extra columns.
- `test_large_component_is_one_to_one` — with 200 candidates and 120 events packed into 60 s, no event is used twice, every pair is within the tolerance and the number of pairs equals the maximum found by an independent matching algorithm.
- `test_candidate_recall_known_values` — recall counts two passes that share one candidate as two hits, while the one-to-one matching rate counts only one of them.
- `test_estimate_time_offsets_recovers_shift` — events logged 1.0 s early in one half and 0.4 s late in the other give offsets of +1.0 s and -0.4 s (within one grid step); the per-match mode returns one value for both halves; the slowly varying estimate stays flat for a constant shift.
- `test_offset_ties_go_towards_zero` — when every offset in a range scores the same, the estimate is the one closest to zero (here exactly 0).
- `test_labelled_events_applies_offsets_and_merges` — non-ball entries are dropped, a `recovery` at the same instant as a pass is merged into it, an event after the last frame is dropped, times and frames are shifted by the offset, a shift before the start of the half clamps to frame 0, and piecewise-linear offsets are interpolated.
- `test_offset_at` — constant and piecewise-linear offsets are looked up per half; beyond the last knot the last value holds; an unknown half gives 0.
- `_sync_match` — helper: a [`MatchData`](schema.md#MatchData) with players `P0` and `P1` from per-half ball paths and player positions.
- `_path` — helper: a ball path from a dict of frames at which the velocity changes.
- `_sync_events` — helper: aligned scoring events (via [`labelled_events`](#labelled-events)) from tuples of id, half, time, class and player.
- `_one_kick_match` — helper: a match in which the ball is kicked once, with one player at the ball and the other 20 m away.
- `test_sync_moves_late_event_onto_kick` — a pass logged 1.2 s after the kick is moved to the kick frame (within one frame), and `t_aligned`, `t_raw` and `sync_shift_s` record where it came from.
- `test_sync_ignores_kick_by_other_player_and_other_class` — a pass is not moved onto a kick made by a different player, and an `other` event is never moved.
- `test_sync_no_kick_keeps_time` — when the ball never moves, or the event's player is not tracked, the event keeps its time and a shift of 0.
- `test_sync_two_passes_same_player_two_kicks` — two late passes of one player go to his two kicks in order, although the first pass is nearest to the second kick.
- `test_sync_one_kick_two_players_moves_only_one` — when two players are at the ball for one kick, only the event with the smaller shift is moved.
- `test_sync_never_crosses_period_boundary` — an event in half 1 is not moved onto a kick that happens at the same clock time in half 2.
- `test_sync_has_no_access_to_candidates` — the synchronisation takes only events, match and window, gives the same result when the candidate detector is disabled, and the module source does not import the candidates module.
- `test_sync_has_no_access_to_candidates.boom` — helper: a stand-in for the candidate detector that fails the test as soon as it is called.
- `test_labelled_events_sync_columns_default` — straight out of [`labelled_events`](#labelled-events), `t_aligned` equals `t`, the shift is 0 and nothing is marked as synced.
- `test_cotimed_passes_of_different_players_are_not_merged` — two passes of different players 16 ms apart both stay; a pass and a shot of one player at the same instant become one shot; an `other` event next to a pass is absorbed by it.
- `test_cotimed_other_into_highest_priority_of_several_players` — when a pass, a shot of another player and an `other` event share one instant, pass and shot stay and the shot absorbs the `other` event.
- `test_estimate_time_offsets_player_aware_recovers_shift` — with a second player at the ball 1 s before every true touch, the player-aware estimate finds the true +0.6 s and does not lock onto the decoy touches.
- `_brute_force_best` — helper: tries every possible matching of a small case and returns the best (number of pairs, total time difference, total priority).
- `test_label_candidates_matches_brute_force_with_ties` — on 300 random small cases with many exact ties, the matching reaches the same number of pairs, total time difference and total priority as the exhaustive search.
