# schema

`src/tracking_events/schema.py` · Shared constants and the MatchData container · 4 definitions explained · [back to the guide](README.md)

This module contains no logic. It fixes the vocabulary that every other module uses: a handful
of constants, the column names of the two tables that describe a match, and the [`MatchData`](#MatchData)
container that carries one match through the pipeline. The data layer (`data.py`) produces
[`MatchData`](#MatchData) objects. Candidate detection, labelling, feature building and plotting consume them.

**Conventions that every function in the repository assumes**

- **Coordinates** are in metres with the origin at the centre of the pitch. `x` runs along the
  length (-52.5 to +52.5 on a 105 m pitch), `y` across the width (-34 to +34 on 68 m). A match
  has two halves, called *periods* here, and the teams swap ends at half-time. The data layer
  rotates periods where needed so that the **home team attacks towards +x in every period**:
  home defends the goal at x = -52.5, away defends the goal at x = +52.5.
- **Time.** Tracking has 25 frames per second, one frame every 0.04 s. `frame_idx` numbers the
  frames of one match 0, 1, 2, … without gaps, period 1 first, then period 2. `t` is seconds
  since the start of the frame's period, so it restarts at 0 in period 2. Events carry `t` on
  the same scale. Nothing may be computed across a period boundary: the last frame of period 1
  and the first frame of period 2 are neighbours in the arrays and about 15 minutes apart in
  reality.
- **Teams** are always the strings `"home"` and `"away"`.

**Constants**

| Constant | Value | Meaning |
| --- | --- | --- |
| `MATCH_IDS` | 7 ids, `"J03WPY"` to `"J03WR9"` | The matches of the open Sportec dataset that the project uses |
| `FPS` | 25 | Tracking frames per second |
| `TOLERANCE_S` | 0.5 | A detected moment and a labelled event count as the same touch when they are at most this many seconds apart |
| `OUTCOME_WINDOW_S` | 2.0 | Features of a moment at time `t` may read tracking up to `t + 2 s` |
| `HISTORY_WINDOW_S` | 2.0 | Features may read tracking back to `t - 2 s` |
| `TEAM_HOME`, `TEAM_AWAY` | `"home"`, `"away"` | The only two team values |
| `CLASS_NAMES` | `("no_event", "pass", "shot", "other")` | The four classes. This order is the column order of every probability output |
| `CLASS_TO_INT` | `{"no_event": 0, "pass": 1, "shot": 2, "other": 3}` | Class name to integer label |
| `EVENT_CLASSES` | `("pass", "shot", "other")` | The classes that are real events |
| `NO_EVENT` | 0 | Integer label of "nothing happened here" |
| `KEY_COLUMNS` | `("match_id", "period_id", "frame_idx", "t")` | Columns that identify a row of the dataset. They are never model features |
| `FRAME_COLUMNS`, `EVENT_COLUMNS` | see [`MatchData`](#MatchData) | Column names and order of the two tables inside a [`MatchData`](#MatchData) |

**Watch out:** "same clock for tracking and events" holds only roughly in the real data. The
event timestamps are off by up to about 1.2 s, differently in each half. `labels.py` corrects
this; [`time_sync_diagnostic`](data.md#time-sync-diagnostic) in `data.py` measures it.

## Contents

- [`MatchData`](#MatchData) · class
  - [`MatchData.n_frames`](#MatchData--n-frames) · method
  - [`MatchData.pitch_length`](#MatchData--pitch-length) · method
  - [`MatchData.pitch_width`](#MatchData--pitch-width) · method
- [Tests](#tests)

## Setup for the examples

The examples load the real match `J03WPY` from the local cache and use one small helper.

```python
import numpy as np
import pandas as pd

from tracking_events.data import load_match
from tracking_events.schema import EVENT_COLUMNS, FRAME_COLUMNS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)


def bare_match(meta):
    """A MatchData with three frames, no players and no events. Only `meta` varies."""
    return MatchData(
        match_id="DEMO",
        frames=pd.DataFrame({"frame_idx": [0, 1, 2]}),
        player_xy=np.zeros((3, 0, 2), dtype=np.float32),
        player_ids=(),
        player_team=np.array([], dtype=str),
        events=pd.DataFrame(columns=list(EVENT_COLUMNS)),
        meta=meta,
    )
```

---

<a id="MatchData"></a>

## `MatchData`

*class* · [`schema.py:82`](../../src/tracking_events/schema.py#L82)

```python
@dataclass(frozen=True)
class MatchData:
```

Everything the rest of the code needs to know about one match, already converted to the
conventions above. It is a plain container (a frozen dataclass): two tables, one array of player
positions, and a dictionary of facts about the match. *Tracking* means the positions of the ball
and of every player, measured 25 times per second. *Events* are the entries of the manually
collected event feed: "pass by player X at time t", "shot", "foul" and so on.

| Field | Type | Content |
| --- | --- | --- |
| `match_id` | `str` | For example `"J03WPY"` |
| `frames` | DataFrame | One row per tracking frame, columns `FRAME_COLUMNS`, sorted by `frame_idx` |
| `player_xy` | float32 array `(n_frames, n_players, 2)` | x and y in metres of every player in every frame. `NaN` while a player is not on the pitch |
| `player_ids` | tuple of `str` | One id per player, in the column order of `player_xy` |
| `player_team` | array of `str`, length `n_players` | `"home"` or `"away"` for each player column |
| `events` | DataFrame | One row per event of the feed, columns `EVENT_COLUMNS`, sorted by `(period_id, t)` |
| `meta` | `dict` | `pitch_length`, `pitch_width` (m), `fps`, `home_team`, `away_team` (names), plus the checks written by the data layer |

Columns of `frames` (`FRAME_COLUMNS`):

| Column | Meaning |
| --- | --- |
| `frame_idx` | 0 … N-1, equal to the row number, so `player_xy[frame_idx]` is the same frame |
| `period_id` | 1 or 2 |
| `t` | Seconds since the start of the period |
| `ball_x`, `ball_y`, `ball_z` | Ball position in metres (`ball_z` is the height). `NaN` if the ball is not tracked |
| `ball_alive` | `True` while the ball is in play, as flagged by the tracking provider |
| `ball_owning_team` | `"home"`, `"away"` or `None`: the provider's possession flag |

Columns of `events` (`EVENT_COLUMNS`):

| Column | Meaning |
| --- | --- |
| `event_id` | Id from the event feed |
| `period_id`, `t` | When it happened, same scale as `frames.t` |
| `frame_idx` | The frame of the same period whose `t` is nearest to the event's `t` |
| `event_type` | Name as delivered, for example `"pass"`, `"shot"`, `"TacklingGame"` |
| `team`, `player_id` | Who did it, or `None` when the feed does not say |
| `x`, `y` | Where it happened in metres, in the same coordinate system as the tracking. `NaN` if absent |
| `result` | For example `"COMPLETE"`, `"GOAL"`, or `None` |
| `set_piece_type` | For example `"KICK_OFF"`, `"THROW_IN"`, or `None` |

A real match:

```python
m = load_match("J03WPY")
print("match_id    :", m.match_id)
print("frames      :", m.frames.shape, "(rows, columns)")
print("player_xy   :", m.player_xy.shape, m.player_xy.dtype, "(frames, players, x and y)")
print("player_ids  :", len(m.player_ids), "ids, the first two:", m.player_ids[:2])
print("player_team :", list(m.player_team[:2]), "...", list(m.player_team[-2:]))
print("events      :", m.events.shape, "(rows, columns)")
print("meta        :", m.meta["home_team"], "v", m.meta["away_team"],
      "on a", m.meta["pitch_length"], "x", m.meta["pitch_width"], "m pitch")
```

Output:

```text
match_id    : J03WPY
frames      : (146211, 8) (rows, columns)
player_xy   : (146211, 31, 2) float32 (frames, players, x and y)
player_ids  : 31 ids, the first two: ('DFL-OBJ-0000F8', 'DFL-OBJ-0000NZ')
player_team : [np.str_('home'), np.str_('home')] ... [np.str_('away'), np.str_('away')]
events      : (1572, 11) (rows, columns)
meta        : Fortuna Düsseldorf v 1. FC Nürnberg on a 105.0 x 68.0 m pitch
```

The time convention, shown on the frames around half-time. `frame_idx` keeps counting, `t`
restarts at 0:

```python
last_p1 = m.meta["periods"]["1"]["last_frame_idx"]
print(m.frames.iloc[[0, 1, last_p1, last_p1 + 1, last_p1 + 2]].round(2).to_string(index=False))
```

Output:

```text
 frame_idx  period_id       t  ball_x  ball_y  ball_z  ball_alive ball_owning_team
         0          1    0.00   -6.40    0.04    0.15        True             home
         1          1    0.04   -6.99    0.02    0.18        True             home
     69130          1 2765.20  -53.16    4.71    0.00       False             away
     69131          2    0.00    4.44   -0.69    0.14        True             home
     69132          2    0.04    4.92   -0.77    0.15        True             home
```

The first events of the match. The first row is the kick-off pass at the centre spot (0, 0):

```python
cols = ["period_id", "t", "frame_idx", "event_type", "team", "player_id", "x", "y", "result"]
print(m.events[cols].head(5).round(2).to_string(index=False))
```

Output:

```text
 period_id     t  frame_idx   event_type team      player_id      x     y     result
         1  0.00          0         pass home DFL-OBJ-002G5J  -0.00 -0.00   COMPLETE
         1  1.70         42         pass home DFL-OBJ-0028FW -22.94 -0.90   COMPLETE
         1  4.94        123 TacklingGame None           None  17.23 28.11       None
         1  6.46        162         pass home DFL-OBJ-002FXT  21.44 28.78 INCOMPLETE
         1 11.55        289         pass away DFL-OBJ-0001HW  43.68 12.24   COMPLETE
```

The coordinate convention. In the first second of each period all players stand in the half
their team defends, so the home players must have negative x in both periods:

```python
home = m.player_team == "home"
period = m.frames["period_id"].to_numpy()
for p in (1, 2):
    kickoff = np.flatnonzero(period == p)[:25]
    x = m.player_xy[kickoff, :, 0]
    print(f"period {p}: mean x at kick-off   home {np.nanmean(x[:, home]):6.1f} m"
          f"   away {np.nanmean(x[:, ~home]):6.1f} m")
```

Output:

```text
period 1: mean x at kick-off   home   -5.0 m   away   14.1 m
period 2: mean x at kick-off   home  -13.0 m   away    9.6 m
```

**Used by:** built by [`data.build_match_data`](data.md#build-match-data) and [`data.read_cache`](data.md#read-cache); read by
[`candidates.find_candidates`](candidates.md#find-candidates), the feature builder in `features.py`, the labelling in `labels.py`,
[`build_dataset.run`](build_dataset.md#run) and the pitch animation in `visualize.py`.

**Watch out:** *frozen* only means that a field cannot be replaced (`m.frames = other` raises).
The tables and arrays inside can still be modified in place, so copy them before changing them.

---

<a id="MatchData--n-frames"></a>

## `MatchData.n_frames`

*method* · [`schema.py:95`](../../src/tracking_events/schema.py#L95)

```python
@property
def n_frames(self) -> int:
```

The number of tracking frames of the match, read as a property (`m.n_frames`, no parentheses).
It is the number of rows of `frames`, which is also the length of the first axis of `player_xy`.

```python
m = load_match("J03WPY")
print("m.n_frames          :", m.n_frames)
print("len(m.frames)       :", len(m.frames))
print("m.player_xy.shape[0]:", m.player_xy.shape[0])
print("minutes of tracking :", round(m.n_frames / 25 / 60, 1))
```

Output:

```text
m.n_frames          : 146211
len(m.frames)       : 146211
m.player_xy.shape[0]: 146211
minutes of tracking : 97.5
```

**Used by:** `visualize.py` and the tests.

---

<a id="MatchData--pitch-length"></a>

## `MatchData.pitch_length`

*method* · [`schema.py:99`](../../src/tracking_events/schema.py#L99)

```python
@property
def pitch_length(self) -> float:
```

The length of the pitch in metres (the x direction), read as a property from
`meta["pitch_length"]`. The goals are at `x = -pitch_length / 2` and `x = +pitch_length / 2`.

```python
print("real match          :", load_match("J03WPY").pitch_length)
print("meta says 100       :", bare_match({"pitch_length": 100}).pitch_length)
print("meta has no such key:", bare_match({}).pitch_length)
```

Output:

```text
real match          : 105.0
meta says 100       : 100.0
meta has no such key: 105.0
```

**Used by:** `features.py` (distance and angle to the goals) and `visualize.py` (drawing the
pitch), [`data._match_summary_row`](data.md#u-match-summary-row).

**Watch out:** when the key is missing the property silently returns the standard 105.0 m.

---

<a id="MatchData--pitch-width"></a>

## `MatchData.pitch_width`

*method* · [`schema.py:103`](../../src/tracking_events/schema.py#L103)

```python
@property
def pitch_width(self) -> float:
```

The width of the pitch in metres (the y direction), read as a property from
`meta["pitch_width"]`. The touchlines are at `y = -pitch_width / 2` and `y = +pitch_width / 2`.

```python
print("real match          :", load_match("J03WPY").pitch_width)
print("meta says 64        :", bare_match({"pitch_width": 64}).pitch_width)
print("meta has no such key:", bare_match({}).pitch_width)
```

Output:

```text
real match          : 68.0
meta says 64        : 64.0
meta has no such key: 68.0
```

**Used by:** `visualize.py` and [`data._match_summary_row`](data.md#u-match-summary-row).

**Watch out:** when the key is missing the property silently returns the standard 68.0 m.

---

<a id="tests"></a>

## Tests: `tests/test_schema.py`

Two guards against accidental edits of the shared constants. They need no data.

- `test_class_order_is_stable` — the class order is exactly no_event, pass, shot, other, "no_event" has the integer 0, and the event classes are all classes except "no_event".
- `test_seven_matches` — `MATCH_IDS` lists seven different matches.
