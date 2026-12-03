# data

`src/tracking_events/data.py` · Download, convert and cache the matches · 35 definitions explained · [back to the guide](README.md)

The data layer. It downloads a match with [kloppy](https://github.com/PySport/kloppy) (an
open-source library that reads football data of many providers), converts it to the conventions
of `schema.py`, and stores it as parquet files under `data/<match_id>/`. Every later stage calls
[`load_match`](#load-match) and never touches kloppy or the network.

kloppy delivers positions *normalised*: x and y between 0 and 1, origin in the top-left corner,
y pointing down. The conversion to metres with the origin at the centre is
`x_m = (x - 0.5) * length` and `y_m = (0.5 - y) * width`. Each period is then rotated by
180 degrees where needed so the home team attacks towards +x.

**Order of the calls**

1. [`main`](#main) (the command behind `make data`) starts one subprocess per match that is not cached.
   Each subprocess runs [`download_match`](#download-match).
2. [`download_match`](#download-match) loads tracking and events with kloppy and copies them into plain arrays:
   [`_extract_tracking`](#u-extract-tracking) gives a [`RawTracking`](#RawTracking), [`_extract_events`](#u-extract-events) gives a table with
   `RAW_EVENT_COLUMNS` (it calls [`reassign_periods`](#reassign-periods) to repair events filed under the wrong half).
3. [`build_match_data`](#build-match-data) does the conversion: [`normalized_to_metres`](#normalized-to-metres), [`_period_signs`](#u-period-signs) (which periods
   to rotate), [`nearest_frame_idx`](#nearest-frame-idx) (frame of each event), [`count_frame_gaps`](#count-frame-gaps) and
   [`_goalkeeper_check`](#u-goalkeeper-check) (sanity checks stored in `meta`).
4. [`event_location_check`](#event-location-check) and [`time_sync_diagnostic`](#time-sync-diagnostic) add two more checks, then [`write_cache`](#write-cache)
   writes the files.
5. Later, [`load_match`](#load-match) (a thin wrapper around [`read_cache`](#read-cache)) rebuilds the [`MatchData`](schema.md#MatchData).
6. [`summary_table`](#summary-table), [`time_sync_table`](#time-sync-table) and [`write_summary`](#write-summary) produce
   `results/data_summary.json` and `.md`.

**Constants**

| Constant | Value | Meaning |
| --- | --- | --- |
| `DATA_DIR` | `Path("data")` | Default cache directory, relative to the working directory |
| `RESULTS_DIR` | `Path("results")` | Default directory of the summary files |
| `KICKOFF_WINDOW_FRAMES` | 25 | Frames (1 s) at the start of a period used to read the playing direction |
| `SYNC_OFFSETS_S` | -2.0, -1.96, …, +2.0 | The 101 time shifts (step 0.04 s, one frame) tried by [`time_sync_diagnostic`](#time-sync-diagnostic) |
| `RAW_EVENT_COLUMNS` | 10 names | Columns of the raw event table: like `EVENT_COLUMNS`, with `x_norm`, `y_norm` in place of `x`, `y` and without `frame_idx` |

## Contents

- [`_log`](#u-log) · function
- [`RawTracking`](#RawTracking) · class
- [`normalized_to_metres`](#normalized-to-metres) · function
- [`_period_signs`](#u-period-signs) · function
- [`nearest_frame_idx`](#nearest-frame-idx) · function
- [`reassign_periods`](#reassign-periods) · function
  - [`reassign_periods.inside`](#reassign-periods--inside) · nested function
- [`count_frame_gaps`](#count-frame-gaps) · function
- [`_goalkeeper_check`](#u-goalkeeper-check) · function
- [`build_match_data`](#build-match-data) · function
- [`_none_for_missing`](#u-none-for-missing) · function
- [`_is_missing`](#u-is-missing) · function
- [`_match_dir`](#u-match-dir) · function
- [`is_cached`](#is-cached) · function
- [`write_cache`](#write-cache) · function
- [`_object_none`](#u-object-none) · function
- [`read_cache`](#read-cache) · function
- [`_jsonable`](#u-jsonable) · function
- [`_enum_value`](#u-enum-value) · function
- [`_extract_tracking`](#u-extract-tracking) · function
- [`_extract_events`](#u-extract-events) · function
- [`_kloppy_expected_signs`](#u-kloppy-expected-signs) · function
- [`download_match`](#download-match) · function
- [`load_match`](#load-match) · function
- [`_event_player_cols`](#u-event-player-cols) · function
- [`event_location_check`](#event-location-check) · function
- [`time_sync_diagnostic`](#time-sync-diagnostic) · function
- [`_match_summary_row`](#u-match-summary-row) · function
- [`summary_table`](#summary-table) · function
- [`_ordered_fixed`](#u-ordered-fixed) · function
- [`time_sync_table`](#time-sync-table) · function
- [`_md_table`](#u-md-table) · function
  - [`_md_table.fmt`](#u-md-table--fmt) · nested function
- [`write_summary`](#write-summary) · function
- [`main`](#main) · function
- [Tests](#tests)

## Setup for the examples

The examples use the real match `J03WPY` from the cache and a tiny synthetic match. The
synthetic match has two periods of five frames, a goalkeeper and one outfield player per team,
and four events. In period 1 the home team stands on the right (normalised x above 0.5), so the
data layer has to rotate that period. In period 2 the sides are swapped.

```python
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import data
from tracking_events.data import RAW_EVENT_COLUMNS, RawTracking, build_match_data, load_match
from tracking_events.schema import FPS

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 100)


def tiny_raw(n=5):
    """Tracking as kloppy delivers it: 2 periods of n frames, 4 players, coordinates 0..1."""
    period = np.repeat([1, 2], n)
    xy = np.empty((2 * n, 4, 2), dtype=np.float32)
    #                   H_GK          H_1           A_GK          A_1
    xy[period == 1] = [(0.95, 0.50), (0.75, 0.25), (0.05, 0.50), (0.30, 0.60)]
    xy[period == 2] = [(0.05, 0.50), (0.25, 0.75), (0.95, 0.50), (0.70, 0.40)]
    ball = np.tile([0.50, 0.50, 0.10], (2 * n, 1))  # x, y normalised, z in metres
    ball[period == 1, :2] = (0.75, 0.25)  # period 1: the ball lies at the feet of H_1
    return RawTracking(
        frame_id=np.concatenate([10000 + np.arange(n), 100000 + np.arange(n)]),
        period_id=period,
        t=np.tile(np.arange(n) / FPS, 2),
        ball_xyz=ball,
        ball_alive=np.ones(2 * n, dtype=bool),
        ball_owning_team=np.array(["home"] * (2 * n), dtype=object),
        player_xy=xy,
        player_ids=["H_GK", "H_1", "A_GK", "A_1"],
        player_team=["home", "home", "away", "away"],
    )


def tiny_events():
    """Raw events, deliberately not in time order."""
    rows = [
        ("e3", 2, 0.09, "shot", "home", "H_1", 0.25, 0.75, "GOAL", None),
        ("e1", 1, 0.05, "pass", "home", "H_1", 0.75, 0.25, "COMPLETE", "KICK_OFF"),
        ("e2", 1, 99.0, "ball_out", None, None, np.nan, np.nan, None, None),
        ("e4", 2, 0.13, "pass", "away", "A_1", 0.70, 0.40, "COMPLETE", None),
    ]
    return pd.DataFrame(rows, columns=list(RAW_EVENT_COLUMNS))


def tiny_match(match_id="TINY", **event_changes):
    """The tiny match converted to a MatchData. Keyword arguments replace event columns."""
    return build_match_data(
        match_id, tiny_raw(), tiny_events().assign(**event_changes), 105.0, 68.0,
        extra_meta={"home_team": "Home FC", "away_team": "Away FC"},
    )


def tiny_cache():
    """A temporary cache directory that holds two tiny matches, TINY_A and TINY_B."""
    tmp = Path(tempfile.mkdtemp())
    data.write_cache(tiny_match("TINY_A"), tmp)
    other_types = ["pass", "pass", "foul_committed", "pass"]
    data.write_cache(tiny_match("TINY_B", event_type=other_types), tmp)
    return tmp
```

---

<a id="u-log"></a>

## `_log`

*function, internal helper* · [`data.py:67`](../../src/tracking_events/data.py#L67)

```python
def _log(msg: str) -> None:
```

Prints a progress message with the prefix `[data]` and flushes it at once, so the message
appears immediately even when the output is redirected to a log file.

```python
data._log("J03WPY: cached, skipping")
```

Output:

```text
[data] J03WPY: cached, skipping
```

**Used by:** [`download_match`](#download-match) and [`main`](#main).

---

<a id="RawTracking"></a>

## `RawTracking`

*class* · [`data.py:78`](../../src/tracking_events/data.py#L78)

```python
@dataclass
class RawTracking:
```

The tracking of one match as it comes out of kloppy, copied into plain numpy arrays and still in
the provider's conventions: positions normalised to 0..1 with y pointing down, no rotation, and
the provider's own frame numbers. It is the input of [`build_match_data`](#build-match-data). Keeping this
intermediate form free of kloppy objects makes the conversion testable with small hand-made
arrays.

| Field | Shape and type | Content |
| --- | --- | --- |
| `frame_id` | int64 `(n,)` | Frame number of the provider (for example 10000, 10001, …) |
| `period_id` | int64 `(n,)` | 1 or 2 |
| `t` | float64 `(n,)` | Seconds since the start of the period |
| `ball_xyz` | float64 `(n, 3)` | Ball x and y normalised 0..1, z (height) in metres |
| `ball_alive` | bool `(n,)` | Ball in play |
| `ball_owning_team` | object `(n,)` | `"home"`, `"away"` or `None` |
| `player_xy` | float32 `(n, n_players, 2)` | Normalised x, y per player. `NaN` when the player is absent |
| `player_ids` | list of `str` | One id per player column |
| `player_team` | list of `str` | `"home"` or `"away"` per player column |
| `player_info` | DataFrame, optional | Names, shirt numbers and positions. Only written to the cache, never used in computations |

```python
raw = tiny_raw(n=2)
print("frame_id   :", raw.frame_id)
print("period_id  :", raw.period_id)
print("t          :", raw.t)
print("player_ids :", raw.player_ids, raw.player_team)
print("player_xy of the first frame (one row per player, normalised x and y):")
print(raw.player_xy[0])
print("ball_xyz of the first frame:", raw.ball_xyz[0])
```

Output:

```text
frame_id   : [ 10000  10001 100000 100001]
period_id  : [1 1 2 2]
t          : [0.   0.04 0.   0.04]
player_ids : ['H_GK', 'H_1', 'A_GK', 'A_1'] ['home', 'home', 'away', 'away']
player_xy of the first frame (one row per player, normalised x and y):
[[0.95 0.5 ]
 [0.75 0.25]
 [0.05 0.5 ]
 [0.3  0.6 ]]
ball_xyz of the first frame: [0.75 0.25 0.1 ]
```

**Used by:** created by [`_extract_tracking`](#u-extract-tracking) (real data) and by the tests (synthetic data);
consumed by [`build_match_data`](#build-match-data).

---

<a id="normalized-to-metres"></a>

## `normalized_to_metres`

*function* · [`data.py:112`](../../src/tracking_events/data.py#L112)

```python
def normalized_to_metres(
    x: np.ndarray, y: np.ndarray, pitch_length: float, pitch_width: float
) -> tuple[np.ndarray, np.ndarray]:
```

Converts positions from kloppy's normalised system to metres. In the normalised system (0, 0) is
the top-left corner of the pitch, (1, 1) the bottom-right corner, and y points down. In the
result (0, 0) is the centre spot and y points up. The formulas are `x_m = (x - 0.5) * length` and
`y_m = (0.5 - y) * width`. Arrays of any shape are accepted, and `NaN` stays `NaN`.

```python
from tracking_events.data import normalized_to_metres

x = np.array([0.0, 1.0, 0.5, 0.75, np.nan])
y = np.array([0.0, 1.0, 0.5, 0.25, 0.5])
xm, ym = normalized_to_metres(x, y, pitch_length=105.0, pitch_width=68.0)
print("normalised x:", x)
print("normalised y:", y)
print("metres x    :", xm)
print("metres y    :", ym)
```

Output:

```text
normalised x: [0.   1.   0.5  0.75  nan]
normalised y: [0.   1.   0.5  0.25 0.5 ]
metres x    : [-52.5   52.5    0.    26.25    nan]
metres y    : [ 34. -34.   0.  17.   0.]
```

The top-left corner (0, 0) becomes (-52.5, +34). The point (0.75, 0.25) lies a quarter of the
pitch right of and above the centre: (26.25, 17).

**Used by:** [`build_match_data`](#build-match-data), for the ball, the players and the event locations.

**Watch out:** no rotation happens here. Whether a period must be turned by 180 degrees is
decided afterwards by [`_period_signs`](#u-period-signs).

---

<a id="u-period-signs"></a>

## `_period_signs`

*function, internal helper* · [`data.py:121`](../../src/tracking_events/data.py#L121)

```python
def _period_signs(
    period_id: np.ndarray, home_mean_x: np.ndarray, window: int = KICKOFF_WINDOW_FRAMES
) -> dict[int, int]:
```

Decides, for each period, whether its coordinates must be rotated so that the home team attacks
towards +x. The answer is read from the tracking itself: at kick-off every player stands in the
half his own team defends. If the home players stand at negative x they defend the left goal and
attack +x already (sign `+1`, keep). If they stand at positive x the period must be turned
(sign `-1`, multiply x and y by -1).

**Inputs**

- `period_id`: period of every frame.
- `home_mean_x`: for every frame the mean x of the home players, in metres, before any rotation.
- `window`: how many frames from the start of each period to look at (default 25, one second).

**Returns** a dict `{period: +1 or -1}`.

```python
from tracking_events.data import _period_signs

period_id = np.array([1, 1, 1, 2, 2, 2])
home_mean_x = np.array([36.0, 37.0, 38.0, -36.0, -35.0, np.nan])
print("mean of period 1:", home_mean_x[:3].mean(), "  mean of period 2:", np.nanmean(home_mean_x[3:]))
print("signs:", _period_signs(period_id, home_mean_x))
```

Output:

```text
mean of period 1: 37.0   mean of period 2: -35.5
signs: {1: -1, 2: 1}
```

In period 1 the home players stand around x = +37 m, so the period gets `-1`. In period 2 they
stand around -35.5 m (the `NaN` frame is ignored), so it stays as it is.

A period without any usable home position cannot be oriented and raises:

```python
try:
    _period_signs(np.array([1, 1]), np.array([np.nan, np.nan]))
except ValueError as e:
    print("ValueError:", e)
```

Output:

```text
ValueError: no home player positions at the start of period 1
```

On a cached match the rotation has already been applied, so the function now finds `+1`
everywhere. The signs that were applied are stored in `meta`:

```python
m = load_match("J03WPY")
home = m.player_team == "home"
home_mean_x = np.nanmean(m.player_xy[:, home, 0], axis=1)
print("signs on the cached match:", _period_signs(m.frames["period_id"].to_numpy(), home_mean_x))
print("signs applied at download:", m.meta["orientation_checks"]["home_attack_sign_per_period"])
```

Output:

```text
signs on the cached match: {1: 1, 2: 1}
signs applied at download: {'1': -1, '2': 1}
```

**Used by:** [`build_match_data`](#build-match-data).

**Watch out:** only the first `window` frames of the period are used, so the tracking of a period
must start at its kick-off.

---

<a id="nearest-frame-idx"></a>

## `nearest_frame_idx`

*function* · [`data.py:141`](../../src/tracking_events/data.py#L141)

```python
def nearest_frame_idx(
    frame_period: np.ndarray,
    frame_t: np.ndarray,
    event_period: np.ndarray,
    event_t: np.ndarray,
) -> np.ndarray:
```

Finds, for each event, the tracking frame of the **same period** whose time is closest to the
event's time. This is how an event ("pass at 12.37 s of period 1") is tied to a row of the
frames table.

**Inputs**

- `frame_period`, `frame_t`: period and time of every frame, sorted by period and time. The
  position in these arrays is the frame index.
- `event_period`, `event_t`: period and time of every event.

**Returns** one frame index per event, or `-1` when the event's period has no frames at all.

**How it works.** For each period, a binary search (`np.searchsorted`) finds the two frames that
enclose the event's time, and the nearer one wins. An event before the first frame of its period
snaps to the first frame, an event after the last frame snaps to the last one. It never snaps
into another period. If both neighbours are equally far, the earlier frame wins.

```python
from tracking_events.data import nearest_frame_idx

frame_period = np.array([1, 1, 1, 2, 2, 2])
frame_t = np.array([0.0, 0.04, 0.08, 0.0, 0.04, 0.08])
event_period = np.array([1, 1, 1, 2, 2, 3])
event_t = np.array([0.02, 0.05, 50.0, -3.0, 0.07, 0.0])

idx = nearest_frame_idx(frame_period, frame_t, event_period, event_t)
print("frame index :", np.arange(6))
print("frame period:", frame_period)
print("frame t     :", frame_t)
print()
for p, t, i in zip(event_period, event_t, idx):
    where = f"frame {i} (period {frame_period[i]}, t = {frame_t[i]})" if i >= 0 else "no frame: -1"
    print(f"event in period {p} at t = {t:5.2f} s  ->  {where}")
```

Output:

```text
frame index : [0 1 2 3 4 5]
frame period: [1 1 1 2 2 2]
frame t     : [0.   0.04 0.08 0.   0.04 0.08]

event in period 1 at t =  0.02 s  ->  frame 0 (period 1, t = 0.0)
event in period 1 at t =  0.05 s  ->  frame 1 (period 1, t = 0.04)
event in period 1 at t = 50.00 s  ->  frame 2 (period 1, t = 0.08)
event in period 2 at t = -3.00 s  ->  frame 3 (period 2, t = 0.0)
event in period 2 at t =  0.07 s  ->  frame 5 (period 2, t = 0.08)
event in period 3 at t =  0.00 s  ->  no frame: -1
```

0.02 s is exactly between frames 0 and 1, so the earlier frame 0 wins. The event at 50 s stays
in period 1 and takes its last frame, 2. The event at -3 s of period 2 takes the first frame of
period 2, which is index 3. Period 3 has no frames, hence `-1`.

**Used by:** [`build_match_data`](#build-match-data) (the `frame_idx` column of the events), [`time_sync_diagnostic`](#time-sync-diagnostic)
(to read the tracking at shifted times) and [`labels.labelled_events`](labels.md#labelled-events) (after it has moved event
times).

---

<a id="reassign-periods"></a>

## `reassign_periods`

*function* · [`data.py:173`](../../src/tracking_events/data.py#L173)

```python
def reassign_periods(
    period_id: np.ndarray,
    t: np.ndarray,
    period_start: dict[int, float],
    period_end: dict[int, float],
    margin_s: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
```

Repairs events that the event feed files under the wrong half. kloppy assigns every event to the
period of the last kick-off that precedes it in the file. Some events are typed in late, for
example a first-half ball recovery that appears in the file after the second-half kick-off. Such
an event gets `period_id = 2` and a large negative `t` (seconds before the second kick-off). This
function moves it to the period that contains it on the wall clock and recomputes `t`.

**Inputs**

- `period_id`, `t`: period and time since the start of that period, one entry per event.
- `period_start`, `period_end`: dicts `{period: seconds}` on one common clock (seconds since the
  start of period 1). A period may be missing from `period_end` if its end is unknown.
- `margin_s`: slack around a period, default 60 s.

**Returns** new `(period_id, t)` arrays. The inputs are not modified.

**How it works.** For each event:

1. Compute its wall-clock time `absolute = period_start[period] + t`.
2. If `absolute` lies within `[start - margin, end + margin]` of its own period, leave it.
3. Otherwise go through the periods in ascending order and take the first one whose widened
   range contains `absolute`. Set the period to it and `t = absolute - period_start[new period]`.
4. If no period fits, or the event's period is not in `period_start`, leave it unchanged.

```python
from tracking_events.data import reassign_periods

period_start = {1: 0.0, 2: 3720.0}   # period 2 kicked off 62 minutes after period 1
period_end = {1: 2800.0, 2: 6800.0}
period = np.array([1, 2, 2, 2, 1, 2])
t = np.array([10.0, 5.0, -3653.0, -30.0, 2830.0, -700.0])

new_period, new_t = reassign_periods(period, t, period_start, period_end)
wall_clock = np.array([period_start[p] for p in period]) + t
print(pd.DataFrame({"period": period, "t": t, "wall_clock": wall_clock,
                    "new_period": new_period, "new_t": new_t}).to_string())
```

Output:

```text
   period       t  wall_clock  new_period   new_t
0       1    10.0        10.0           1    10.0
1       2     5.0      3725.0           2     5.0
2       2 -3653.0        67.0           1    67.0
3       2   -30.0      3690.0           2   -30.0
4       1  2830.0      2830.0           1  2830.0
5       2  -700.0      3020.0           2  -700.0
```

Row 2 is the repaired case: 3653 s before the second kick-off is second 67 of the match, which
is inside period 1, so the event becomes a period-1 event at t = 67 s. Rows 3 and 4 are slightly
outside their period (30 s before its start, 30 s after its end) and stay because of the 60 s
margin. Row 5 falls into the half-time break (second 3020), fits no period, and is left alone.

**Used by:** [`_extract_events`](#u-extract-events). In the seven real matches it moves between 13 and 41 events per
match; the ids of the moved events are stored in `meta["events_period_reassigned"]`.

---

<a id="reassign-periods--inside"></a>

## `reassign_periods.inside`

*nested function* · [`data.py:196`](../../src/tracking_events/data.py#L196)

```python
def inside(q: int, a: float = absolute) -> bool:
```

The test used by [`reassign_periods`](#reassign-periods): does the wall-clock time `a` fall into period `q`, widened
by the margin on both sides? A period without a known end is treated as open-ended. The function
is defined inside the loop over events, and its second parameter defaults to the current
event's wall-clock time, so the caller only writes `inside(q)`.

The block below copies its two lines so that it can be called on its own:

```python
period_start = {1: 0.0, 2: 3720.0}
period_end = {1: 2800.0}             # the end of period 2 is unknown
margin_s = 60.0


def inside(q, a):                    # copy of the nested function
    end = period_end.get(q, np.inf)
    return period_start[q] - margin_s <= a <= end + margin_s


for a in [67.0, 2830.0, 3020.0, 3690.0, 99999.0]:
    print(f"wall clock {a:>7.0f} s   inside(1) = {inside(1, a)!s:5}   inside(2) = {inside(2, a)!s:5}")
```

Output:

```text
wall clock      67 s   inside(1) = True    inside(2) = False
wall clock    2830 s   inside(1) = True    inside(2) = False
wall clock    3020 s   inside(1) = False   inside(2) = False
wall clock    3690 s   inside(1) = False   inside(2) = True 
wall clock   99999 s   inside(1) = False   inside(2) = True
```

Period 1 covers -60 s to 2860 s, period 2 covers 3660 s to infinity. Second 3020 is in neither.

**Used by:** [`reassign_periods`](#reassign-periods) only.

---

<a id="count-frame-gaps"></a>

## `count_frame_gaps`

*function* · [`data.py:210`](../../src/tracking_events/data.py#L210)

```python
def count_frame_gaps(frame_id: np.ndarray, period_id: np.ndarray) -> tuple[int, int]:
```

Checks whether the tracking is complete. The provider numbers its frames consecutively, so
within a period every frame number should be the previous one plus 1. The function returns two
counts: how many places break that rule (*gaps*) and how many frames are missing in total.
The jump of the numbering between periods is not counted.

```python
from tracking_events.data import count_frame_gaps

frame_id = np.array([10, 11, 12, 15, 16, 100, 101, 103])
period_id = np.array([1, 1, 1, 1, 1, 2, 2, 2])
print("frame_id :", frame_id)
print("period_id:", period_id)
print("differences in period 1:", np.diff(frame_id[period_id == 1]))
print("differences in period 2:", np.diff(frame_id[period_id == 2]))
print("(gaps, missing frames) =", count_frame_gaps(frame_id, period_id))
```

Output:

```text
frame_id : [ 10  11  12  15  16 100 101 103]
period_id: [1 1 1 1 1 2 2 2]
differences in period 1: [1 1 3 1]
differences in period 2: [1 2]
(gaps, missing frames) = (2, 3)
```

Period 1 jumps from 12 to 15 (one gap, frames 13 and 14 missing). Period 2 jumps from 101 to 103
(one gap, frame 102 missing). Together: 2 gaps, 3 missing frames. The step from 16 to 100 is the
period change and is ignored.

**Used by:** [`build_match_data`](#build-match-data), which stores the result as `meta["n_frame_gaps"]` and
`meta["n_missing_frames"]`. Both are 0 in all seven real matches.

**Watch out:** a repeated frame number (difference 0) counts as a gap with no missing frame.

---

<a id="u-goalkeeper-check"></a>

## `_goalkeeper_check`

*function, internal helper* · [`data.py:221`](../../src/tracking_events/data.py#L221)

```python
def _goalkeeper_check(
    player_xy: np.ndarray, player_team: np.ndarray, period_id: np.ndarray
) -> dict[str, Any]:
```

A second, independent test that the rotation went right. After the rotation the home goalkeeper
must stand at negative x and the away goalkeeper at positive x in every period. The function
does not know who the goalkeepers are. It takes, per period and team, the player whose average x
is furthest from the centre line. That is the goalkeeper, because nobody else stays that close
to a goal line for a whole half.

**Inputs:** `player_xy` in metres after rotation, `player_team` per player column, `period_id`
per frame.

**Returns** a dict with one entry per period (`{"home_gk_mean_x": …, "away_gk_mean_x": …}`,
rounded to cm) and an overall `"ok"` flag.

**How it works.** Per period: keep the players who have a position in at least half of the
frames (this drops substitutes), average x over the period, pick per team the player with the
largest absolute mean. `ok` becomes `False` if the home value is not negative or the away value
is not positive.

```python
from tracking_events.data import _goalkeeper_check

m = tiny_match()
period = m.frames["period_id"].to_numpy()
print("players:", m.player_ids)
print("mean x per player, period 1:", m.player_xy[period == 1, :, 0].mean(axis=0))
print("mean x per player, period 2:", m.player_xy[period == 2, :, 0].mean(axis=0))
print(_goalkeeper_check(m.player_xy, m.player_team, period))
```

Output:

```text
players: ('H_GK', 'H_1', 'A_GK', 'A_1')
mean x per player, period 1: [-47.25 -26.25  47.25  21.  ]
mean x per player, period 2: [-47.25 -26.25  47.25  21.  ]
{'1': {'home_gk_mean_x': -47.25, 'away_gk_mean_x': 47.25}, '2': {'home_gk_mean_x': -47.25, 'away_gk_mean_x': 47.25}, 'ok': True}
```

Now undo the rotation of period 1, as if the data layer had forgotten it. The home goalkeeper
appears at +47.25 m and the check fails:

```python
broken = m.player_xy.copy()
broken[period == 1] *= -1
print(_goalkeeper_check(broken, m.player_team, period))
```

Output:

```text
{'1': {'home_gk_mean_x': 47.25, 'away_gk_mean_x': -47.25}, '2': {'home_gk_mean_x': -47.25, 'away_gk_mean_x': 47.25}, 'ok': False}
```

On the real match the goalkeepers average 30 m and 41 m from the centre line:

```python
real = load_match("J03WPY")
print(_goalkeeper_check(real.player_xy, real.player_team, real.frames["period_id"].to_numpy()))
```

Output:

```text
{'1': {'home_gk_mean_x': -30.51, 'away_gk_mean_x': 41.44}, '2': {'home_gk_mean_x': -29.14, 'away_gk_mean_x': 41.4}, 'ok': True}
```

**Used by:** [`build_match_data`](#build-match-data) (stored in `meta["orientation_checks"]["goalkeepers"]`); the
integration test asserts `ok` for every cached match.

**Watch out:** if a team has no player present for half of a period, its value is missing and
the check passes for that team by default.

---

<a id="build-match-data"></a>

## `build_match_data`

*function* · [`data.py:252`](../../src/tracking_events/data.py#L252)

```python
def build_match_data(
    match_id: str,
    raw: RawTracking,
    raw_events: pd.DataFrame,
    pitch_length: float,
    pitch_width: float,
    fps: int = FPS,
    extra_meta: dict[str, Any] | None = None,
) -> MatchData:
```

The core of the data layer. It takes one match in the provider's conventions (a [`RawTracking`](#RawTracking)
and a raw event table) and returns a [`MatchData`](schema.md#MatchData) in the repository's conventions: metres, origin
at the centre, home team attacking +x in every period, frames numbered 0 … N-1, every event tied
to its nearest frame. It also fills `meta` with bookkeeping and sanity checks.

**Inputs**

- `match_id`: stored as is.
- `raw`: a [`RawTracking`](#RawTracking). The frames may be in any order.
- `raw_events`: a table with `RAW_EVENT_COLUMNS` (`x_norm`, `y_norm` normalised like the tracking).
- `pitch_length`, `pitch_width`: in metres.
- `fps`: frames per second, stored in `meta` and used for one tolerance (step 7).
- `extra_meta`: more entries for `meta` (team names and so on).

**How it works**

1. Sort the frames by `(period_id, frame_id)`. The position after sorting becomes `frame_idx`.
2. Convert ball and players to metres with [`normalized_to_metres`](#normalized-to-metres).
3. Compute the mean x of the home players per frame and ask [`_period_signs`](#u-period-signs) for the sign of each
   period.
4. Multiply x **and** y of ball and players by the sign of their period. Negating both is a
   rotation by 180 degrees, the way a pitch looks from the other side. Ball height is untouched.
5. Build the `frames` table.
6. Events: convert the location to metres, apply the sign of the event's period, find the
   nearest frame with [`nearest_frame_idx`](#nearest-frame-idx), turn missing strings into `None`, sort by
   `(period_id, t)`.
7. Per period, record first and last frame, time range, smallest and largest time step, the
   sign, and how many events lie more than half a frame outside the tracked time range.
8. Add [`count_frame_gaps`](#count-frame-gaps) and [`_goalkeeper_check`](#u-goalkeeper-check) to `meta`, then merge `extra_meta`.

The input, as the provider would deliver it. `H_1` is the home outfield player:

```python
raw, raw_events = tiny_raw(), tiny_events()
print("period_id:", raw.period_id)
print("frame_id :", raw.frame_id)
print("t        :", raw.t)
print("H_1 normalised (x, y): period 1", raw.player_xy[0, 1], "  period 2", raw.player_xy[5, 1])
print("ball (x, y, z)       : period 1", raw.ball_xyz[0], "  period 2", raw.ball_xyz[5])
print()
print(raw_events.to_string(index=False))
```

Output:

```text
period_id: [1 1 1 1 1 2 2 2 2 2]
frame_id : [ 10000  10001  10002  10003  10004 100000 100001 100002 100003 100004]
t        : [0.   0.04 0.08 0.12 0.16 0.   0.04 0.08 0.12 0.16]
H_1 normalised (x, y): period 1 [0.75 0.25]   period 2 [0.25 0.75]
ball (x, y, z)       : period 1 [0.75 0.25 0.1 ]   period 2 [0.5 0.5 0.1]

event_id  period_id     t event_type team player_id  x_norm  y_norm   result set_piece_type
      e3          2  0.09       shot home       H_1    0.25    0.75     GOAL            NaN
      e1          1  0.05       pass home       H_1    0.75    0.25 COMPLETE       KICK_OFF
      e2          1 99.00   ball_out  NaN       NaN     NaN     NaN      NaN            NaN
      e4          2  0.13       pass away       A_1    0.70    0.40 COMPLETE            NaN
```

Steps 2 and 3 by hand: metres before rotation, and the sign per period.

```python
from tracking_events.data import _period_signs, normalized_to_metres

px, py = normalized_to_metres(raw.player_xy[..., 0], raw.player_xy[..., 1], 105.0, 68.0)
print("H_1 in metres, unrotated: period 1", (px[0, 1], py[0, 1]), "  period 2", (px[5, 1], py[5, 1]))
is_home = np.array(raw.player_team) == "home"
home_mean_x = px[:, is_home].mean(axis=1)
print("mean x of the two home players per frame:", home_mean_x)
print("sign per period:", _period_signs(raw.period_id, home_mean_x))
```

Output:

```text
H_1 in metres, unrotated: period 1 (np.float64(26.25), np.float64(17.0))   period 2 (np.float64(-26.25), np.float64(-17.0))
mean x of the two home players per frame: [ 36.75  36.75  36.75  36.75  36.75 -36.75 -36.75 -36.75 -36.75 -36.75]
sign per period: {1: -1, 2: 1}
```

The home players stand at +36.75 m in period 1, so period 1 gets the sign -1. The result:

```python
m = build_match_data("TINY", raw, raw_events, pitch_length=105.0, pitch_width=68.0)
print(m.frames.to_string(index=False))
print()
print("H_1 after rotation: period 1", m.player_xy[0, 1], "  period 2", m.player_xy[5, 1])
```

Output:

```text
 frame_idx  period_id    t  ball_x  ball_y  ball_z  ball_alive ball_owning_team
         0          1 0.00  -26.25   -17.0     0.1        True             home
         1          1 0.04  -26.25   -17.0     0.1        True             home
         2          1 0.08  -26.25   -17.0     0.1        True             home
         3          1 0.12  -26.25   -17.0     0.1        True             home
         4          1 0.16  -26.25   -17.0     0.1        True             home
         5          2 0.00    0.00     0.0     0.1        True             home
         6          2 0.04    0.00     0.0     0.1        True             home
         7          2 0.08    0.00     0.0     0.1        True             home
         8          2 0.12    0.00     0.0     0.1        True             home
         9          2 0.16    0.00     0.0     0.1        True             home

H_1 after rotation: period 1 [-26.25 -17.  ]   period 2 [-26.25 -17.  ]
```

In period 1, H_1 and the ball moved from (26.25, 17) to (-26.25, -17). Period 2 is unchanged.
H_1 ends up at the same place in both periods because he stood at mirrored positions before.

```python
print(m.events.to_string(index=False))
```

Output:

```text
event_id  period_id     t  frame_idx event_type team player_id      x     y   result set_piece_type
      e1          1  0.05          1       pass home       H_1 -26.25 -17.0 COMPLETE       KICK_OFF
      e2          1 99.00          4   ball_out None      None    NaN   NaN     None           None
      e3          2  0.09          7       shot home       H_1 -26.25 -17.0     GOAL           None
      e4          2  0.13          8       pass away       A_1  21.00   6.8 COMPLETE           None
```

The events are now sorted by period and time. `e1` (t = 0.05 s) is tied to frame 1 (t = 0.04 s),
`e3` to frame 7 (period 2, t = 0.08 s). `e2` at 99 s lies after the last frame of period 1 and
snaps to it (frame 4). The location of `e1` was rotated together with period 1.

```python
print(json.dumps(m.meta["periods"]["1"], indent=1))
print({k: v for k, v in m.meta.items() if k.startswith("n_")})
print(m.meta["orientation_checks"])
```

Output:

```text
{
 "first_frame_idx": 0,
 "last_frame_idx": 4,
 "n_frames": 5,
 "first_frame_id": 10000,
 "t_start": 0.0,
 "t_end": 0.16,
 "dt_min": 0.04,
 "dt_max": 0.04,
 "home_attack_sign": -1,
 "n_events": 2,
 "n_events_outside_frames": 1
}
{'n_frame_gaps': 0, 'n_missing_frames': 0, 'n_events_outside_frames': 1, 'n_events_without_tracking_period': 0}
{'home_attack_sign_per_period': {'1': -1, '2': 1}, 'goalkeepers': {'1': {'home_gk_mean_x': -47.25, 'away_gk_mean_x': 47.25}, '2': {'home_gk_mean_x': -47.25, 'away_gk_mean_x': 47.25}, 'ok': True}}
```

`n_events_outside_frames` is 1 because of `e2`.

**Used by:** [`download_match`](#download-match) on real data, and directly by the tests of several modules to make
small synthetic matches.

**Watch out:** an event whose period has no tracking at all keeps its unrotated location and
gets `frame_idx = -1`; it is counted in `meta["n_events_without_tracking_period"]`.

---

<a id="u-none-for-missing"></a>

## `_none_for_missing`

*function, internal helper* · [`data.py:393`](../../src/tracking_events/data.py#L393)

```python
def _none_for_missing(s: pd.Series) -> np.ndarray:
```

Cleans a text column of the event table: every missing entry (`None`, `NaN`, `pd.NA`) becomes
the Python object `None`, everything else becomes a `str`. The result is an object array, so
downstream code can test `value is None` without caring which kind of "missing" pandas used.

```python
from tracking_events.data import _none_for_missing

s = pd.Series(["home", None, np.nan, 7])
print("in :", list(s))
print("out:", list(_none_for_missing(s)))
```

Output:

```text
in : ['home', None, nan, 7]
out: ['home', None, None, '7']
```

**Used by:** [`build_match_data`](#build-match-data) for the columns `team`, `player_id`, `result` and
`set_piece_type`.

---

<a id="u-is-missing"></a>

## `_is_missing`

*function, internal helper* · [`data.py:398`](../../src/tracking_events/data.py#L398)

```python
def _is_missing(v: object) -> bool:
```

Says whether a single value means "no value": `None`, `NaN`, `pd.NA` or `pd.NaT`. It wraps
`pd.isna` and returns `False` for anything `pd.isna` cannot answer with one boolean, such as a
list.

```python
from tracking_events.data import _is_missing

for v in [None, np.nan, pd.NA, pd.NaT, "x", "", 0, [1, 2]]:
    print(f"{v!r:>10} -> {_is_missing(v)}")
```

Output:

```text
      None -> True
       nan -> True
      <NA> -> True
       NaT -> True
       'x' -> False
        '' -> False
         0 -> False
    [1, 2] -> False
```

An empty string and 0 are real values. The list `[1, 2]` is not missing either: `pd.isna`
returns an array for it, turning that into one boolean fails, and the function answers `False`.

**Used by:** [`_none_for_missing`](#u-none-for-missing).

---

<a id="u-match-dir"></a>

## `_match_dir`

*function, internal helper* · [`data.py:412`](../../src/tracking_events/data.py#L412)

```python
def _match_dir(match_id: str, data_dir: Path) -> Path:
```

Returns the directory in which one match is cached: `<data_dir>/<match_id>`. It only builds the
path and does not touch the disk.

```python
from tracking_events.data import _match_dir

print(_match_dir("J03WPY", Path("data")))
print(_match_dir("J03WPY", "some/other/dir"))
```

Output:

```text
data/J03WPY
some/other/dir/J03WPY
```

**Used by:** [`is_cached`](#is-cached), [`write_cache`](#write-cache), [`read_cache`](#read-cache), [`download_match`](#download-match).

---

<a id="is-cached"></a>

## `is_cached`

*function* · [`data.py:416`](../../src/tracking_events/data.py#L416)

```python
def is_cached(match_id: str, data_dir: Path = DATA_DIR) -> bool:
```

Tells whether a match is already in the local cache. It looks for the file `meta.json` in the
match directory. That file is enough as a marker because [`write_cache`](#write-cache) creates the whole
directory in one atomic step, so `meta.json` never exists without the other files.

```python
print("J03WPY in data/      :", data.is_cached("J03WPY"))
print("NOPE in data/        :", data.is_cached("NOPE"))

tmp = tiny_cache()
print("TINY_A in a temp dir :", data.is_cached("TINY_A", tmp))
print("J03WPY in a temp dir :", data.is_cached("J03WPY", tmp))
```

Output:

```text
J03WPY in data/      : True
NOPE in data/        : False
TINY_A in a temp dir : True
J03WPY in a temp dir : False
```

**Used by:** [`download_match`](#download-match) and [`main`](#main) (to skip matches that are already there), and the
tests of other modules (to skip tests that need a real match).

---

<a id="write-cache"></a>

## `write_cache`

*function* · [`data.py:420`](../../src/tracking_events/data.py#L420)

```python
def write_cache(match: MatchData, data_dir: Path, player_info: pd.DataFrame | None = None) -> Path:
```

Stores a [`MatchData`](schema.md#MatchData) on disk as five files under `<data_dir>/<match_id>/` and returns that
directory. The write is *atomic*: everything goes into a hidden temporary directory
`.<match_id>.tmp` first, which is renamed to the final name at the very end. A crash in the
middle therefore never leaves a half-written match that [`is_cached`](#is-cached) would accept.

| File | Content |
| --- | --- |
| `frames.parquet` | The `frames` table |
| `player_xy.parquet` | The position array flattened to one wide float32 table with columns `<player_id>/x`, `<player_id>/y` |
| `players.parquet` | `player_id` and `team` in column order, plus the columns of `player_info` (name, shirt number, position, starter) if given |
| `events.parquet` | The `events` table |
| `meta.json` | `meta`, passed through [`_jsonable`](#u-jsonable) |

Parquet files are compressed with zstd. An existing cache of the same match is replaced.

```python
m = tiny_match()
tmp = Path(tempfile.mkdtemp())
info = pd.DataFrame({"player_id": ["H_GK", "H_1", "A_GK", "A_1"],
                     "name": ["Hanna", "Hira", "Alex", "Abby"]})
out = data.write_cache(m, tmp, player_info=info)

print("returned directory:", out.name)
print("files             :", sorted(p.name for p in out.iterdir()))
print("left in data_dir  :", sorted(p.name for p in tmp.iterdir()))
print()
print(pd.read_parquet(out / "players.parquet").to_string(index=False))
print()
print(pd.read_parquet(out / "player_xy.parquet").head(2).to_string(index=False))
```

Output:

```text
returned directory: TINY
files             : ['events.parquet', 'frames.parquet', 'meta.json', 'player_xy.parquet', 'players.parquet']
left in data_dir  : ['TINY']

player_id team  name
     H_GK home Hanna
      H_1 home  Hira
     A_GK away  Alex
      A_1 away  Abby

 H_GK/x  H_GK/y  H_1/x  H_1/y  A_GK/x  A_GK/y     A_1/x    A_1/y
 -47.25    -0.0 -26.25  -17.0   47.25    -0.0 20.999998 6.800002
 -47.25    -0.0 -26.25  -17.0   47.25    -0.0 20.999998 6.800002
```

The array of shape (10 frames, 4 players, 2) became a table with 10 rows and 8 columns. The
temporary directory `.TINY.tmp` is gone.

**Used by:** [`download_match`](#download-match), and tests that need a cache directory.

---

<a id="u-object-none"></a>

## `_object_none`

*function, internal helper* · [`data.py:457`](../../src/tracking_events/data.py#L457)

```python
def _object_none(s: pd.Series) -> pd.Series:
```

Normalises a text column after it has been read back from parquet. Recent pandas versions read
text as the dedicated `str` type, in which a missing entry shows up as `NaN`. This helper
converts the column to plain Python objects and puts `None` where a value is missing, the same
form [`build_match_data`](#build-match-data) produced before writing.

```python
from tracking_events.data import _object_none

s = pd.Series(["home", None, "away"], dtype="str")
print("as read from parquet:", s.dtype, list(s))
o = _object_none(s)
print("after _object_none  :", o.dtype, list(o))
```

Output:

```text
as read from parquet: str ['home', nan, 'away']
after _object_none  : object ['home', None, 'away']
```

**Used by:** [`read_cache`](#read-cache), for `frames.ball_owning_team` and the six text columns of the events.

---

<a id="read-cache"></a>

## `read_cache`

*function* · [`data.py:463`](../../src/tracking_events/data.py#L463)

```python
def read_cache(match_id: str, data_dir: Path = DATA_DIR) -> MatchData:
```

The inverse of [`write_cache`](#write-cache): reads the five files of a cached match and rebuilds the
[`MatchData`](schema.md#MatchData) exactly as it was written.

**How it works**

1. If `meta.json` is missing, raise `FileNotFoundError` with a hint to run `make data`.
2. Read `frames.parquet`, restore `None` in `ball_owning_team`, make `ball_alive` a real bool,
   and put the columns in the order of `FRAME_COLUMNS`.
3. Read `players.parquet` for the player ids and teams, in column order.
4. Read the wide `player_xy.parquet`, check that its column names are exactly
   `<id>/x, <id>/y` for those players in that order (otherwise `ValueError`), and reshape it to
   `(n_frames, n_players, 2)` float32.
5. Read `events.parquet` and restore `None` in the text columns.

A round trip with the tiny match:

```python
m = tiny_match()
tmp = Path(tempfile.mkdtemp())
data.write_cache(m, tmp)
back = data.read_cache("TINY", tmp)

print("frames equal     :", back.frames.equals(m.frames))
print("events equal     :", back.events.equals(m.events))
print("player_xy equal  :", np.array_equal(back.player_xy, m.player_xy), back.player_xy.shape)
print("player_ids       :", back.player_ids)
print("team of event e2 :", back.events.loc[1, "team"])
```

Output:

```text
frames equal     : True
events equal     : True
player_xy equal  : True (10, 4, 2)
player_ids       : ('H_GK', 'H_1', 'A_GK', 'A_1')
team of event e2 : None
```

```python
try:
    data.read_cache("NOPE", tmp)
except FileNotFoundError as e:
    print("FileNotFoundError:", str(e).replace(str(tmp), "<tmp>"))
```

Output:

```text
FileNotFoundError: match NOPE is not cached under <tmp>/NOPE; run `make data` (python -m tracking_events.data)
```

**Used by:** [`load_match`](#load-match).

---

<a id="u-jsonable"></a>

## `_jsonable`

*function, internal helper* · [`data.py:504`](../../src/tracking_events/data.py#L504)

```python
def _jsonable(obj: Any) -> Any:
```

Converts a nested structure into something `json.dump` accepts. numpy integers, floats and
booleans become Python numbers and booleans, arrays and tuples become lists, dict keys become
strings, and `NaN` or infinity become `None` (JSON has no such numbers). Dicts and lists are
processed recursively. Anything else is returned unchanged.

```python
from tracking_events.data import _jsonable

meta = {1: np.int64(7), "share": np.float32(0.25), "bad": float("nan"), "worse": np.float64("inf"),
        "ok": np.bool_(True), "xy": np.array([1.5, np.nan]), "pair": (1, 2)}
clean = _jsonable(meta)
print(clean)
print(json.dumps(clean))
```

Output:

```text
{'1': 7, 'share': 0.25, 'bad': None, 'worse': None, 'ok': True, 'xy': [1.5, None], 'pair': [1, 2]}
{"1": 7, "share": 0.25, "bad": null, "worse": null, "ok": true, "xy": [1.5, null], "pair": [1, 2]}
```

**Used by:** [`write_cache`](#write-cache) (for `meta.json`) and [`write_summary`](#write-summary) (for `data_summary.json`).
`build_dataset.py` and `run_experiments.py` have their own functions of the same name.

---

<a id="u-enum-value"></a>

## `_enum_value`

*function, internal helper* · [`data.py:528`](../../src/tracking_events/data.py#L528)

```python
def _enum_value(v: object) -> str | None:
```

Turns a kloppy enumeration member into a plain string. kloppy describes many things with enums
(ball state, pass result, playing position, orientation). The function returns the member's
`.value` as `str`. If the value is a tuple, as for playing positions, it takes the first
element. `None` stays `None`, and an object without `.value` is converted with `str`.

```python
from kloppy.domain import BallState, Orientation, PassResult, PositionType

from tracking_events.data import _enum_value

for v in [BallState.ALIVE, PassResult.COMPLETE, Orientation.AWAY_HOME, PositionType.Goalkeeper]:
    print(f"{type(v).__name__ + '.' + v.name:26} value = {v.value!r:28} -> {_enum_value(v)!r}")
print(f"{'None':26} {'':36} -> {_enum_value(None)!r}")
print(f"{'a plain string':26} {'':36} -> {_enum_value('plain')!r}")
```

Output:

```text
BallState.ALIVE            value = 'alive'                      -> 'alive'
PassResult.COMPLETE        value = 'COMPLETE'                   -> 'COMPLETE'
Orientation.AWAY_HOME      value = 'away-home'                  -> 'away-home'
PositionType.Goalkeeper    value = ('Goalkeeper', 'GK', None)   -> 'Goalkeeper'
None                                                            -> None
a plain string                                                  -> 'plain'
```

**Used by:** [`_extract_tracking`](#u-extract-tracking) and [`_extract_events`](#u-extract-events).

---

<a id="u-extract-tracking"></a>

## `_extract_tracking`

*function, internal helper* · [`data.py:537`](../../src/tracking_events/data.py#L537)

```python
def _extract_tracking(dataset: Any) -> tuple[RawTracking, dict[str, Any]]:
```

Copies a kloppy tracking dataset into a [`RawTracking`](#RawTracking) plus a dict of match facts. kloppy holds
one Python object per frame, with one object per player inside. This function walks over the
frames once and fills numpy arrays. It converts nothing: coordinates stay normalised.

**Returns** `(raw, info)`. `info` has `pitch_length`, `pitch_width`, `fps`, `home_team`,
`away_team`, `home_team_id`, `away_team_id`, `kloppy_tracking_orientation`, `score`, `date` and
`n_roster_players`.

**How it works**

1. Find the home team (the team whose `ground` is `"home"`) and list all players of both squads.
   Each gets a column.
2. For every frame, store the frame number, period, time, ball position, the in-play flag
   (`True` when the ball state is `"alive"`), the team in possession, and the position of every
   player who has coordinates. A player who is not in the squad list gets a new column.
3. Drop the players who never appear (unused substitutes) and order the rest: home first, then
   away, within a team by first appearance, then by id.

The real call needs a kloppy dataset, which costs a download and about 100 s of parsing. The
example below uses a stand-in that has only the attributes the function reads: two frames, two
home players (`H_2` appears in the second frame only), one away player, and an unused
substitute.

```python
from datetime import timedelta
from types import SimpleNamespace as NS

from tracking_events.data import _extract_tracking


class Player:  # stand-in for kloppy's player object
    def __init__(self, player_id, name, team):
        self.player_id, self.name, self.team = player_id, name, team
        self.jersey_no, self.starting_position, self.starting = 1, None, True


home = NS(team_id="T_H", name="Home FC", ground=NS(value="home"))
away = NS(team_id="T_A", name="Away FC", ground=NS(value="away"))
h1, h2, sub = Player("H_1", "Hira", home), Player("H_2", "Hanna", home), Player("H_9", "Sub", home)
a1 = Player("A_1", "Abby", away)
home.players, away.players = [h1, h2, sub], [a1]


def frame(i, positions):
    return NS(frame_id=10000 + i, period=NS(id=1), timestamp=timedelta(seconds=i / 25),
              ball_coordinates=NS(x=0.5, y=0.5, z=0.1), ball_state=NS(value="alive"),
              ball_owning_team=away,
              players_data={p: NS(coordinates=NS(x=x, y=y)) for p, (x, y) in positions.items()})


dataset = NS(
    records=[frame(0, {a1: (0.3, 0.6), h1: (0.7, 0.2)}),
             frame(1, {a1: (0.3, 0.6), h1: (0.7, 0.2), h2: (0.9, 0.5)})],
    metadata=NS(teams=[away, home], frame_rate=25.0, orientation=NS(value="away-home"),
                pitch_dimensions=NS(pitch_length=105.0, pitch_width=68.0),
                score=NS(home=0, away=1), date=None),
)
raw, info = _extract_tracking(dataset)
print("player_ids :", raw.player_ids, raw.player_team)
print("frame_id   :", raw.frame_id, " period_id:", raw.period_id, " t:", raw.t)
print("ball_xyz   :", raw.ball_xyz[0], " alive:", raw.ball_alive, " owning:", raw.ball_owning_team)
print("player_xy (frame, player, x and y):")
print(raw.player_xy)
```

Output:

```text
player_ids : ['H_1', 'H_2', 'A_1'] ['home', 'home', 'away']
frame_id   : [10000 10001]  period_id: [1 1]  t: [0.   0.04]
ball_xyz   : [0.5 0.5 0.1]  alive: [ True  True]  owning: ['away' 'away']
player_xy (frame, player, x and y):
[[[0.7 0.2]
  [nan nan]
  [0.3 0.6]]

 [[0.7 0.2]
  [0.9 0.5]
  [0.3 0.6]]]
```

The home players come first although the dataset lists the away team first. `H_2` is `NaN` in
frame 0 because he had no position there. The unused substitute `H_9` has no column.

```python
print(raw.player_info.to_string(index=False))
print(info)
```

Output:

```text
player_id  name  jersey_no position  starting
      H_1  Hira          1     None      True
      H_2 Hanna          1     None      True
      A_1  Abby          1     None      True
{'pitch_length': 105.0, 'pitch_width': 68.0, 'fps': 25, 'home_team': 'Home FC', 'away_team': 'Away FC', 'home_team_id': 'T_H', 'away_team_id': 'T_A', 'kloppy_tracking_orientation': 'away-home', 'score': '0:1', 'date': None, 'n_roster_players': 4}
```

On the real match `J03WPY` the result has 146,211 frames and 31 player columns out of 40 squad
players.

**Used by:** [`download_match`](#download-match).

**Watch out:** a player who is in no squad list and whose team is unknown is filed under
`"away"`.

---

<a id="u-extract-events"></a>

## `_extract_events`

*function, internal helper* · [`data.py:636`](../../src/tracking_events/data.py#L636)

```python
def _extract_events(dataset: Any, home_team_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
```

Copies a kloppy event dataset into a table with `RAW_EVENT_COLUMNS`, one row per event, and
repairs the period of events that the feed filed under the wrong half.

**Inputs:** the kloppy event dataset and the id of the home team (to translate team ids into
`"home"` / `"away"`).

**Returns** `(table, info)`. `info` reports how many events changed period and which ones
(`n_events_period_reassigned`, `events_period_reassigned`), kloppy's orientation, how many
events were flagged with the ball in or out of play, and the pitch size of the event data.

**How it works**

1. For every event read id, period, time since period start, type name, team, player, normalised
   location (`NaN` if none), result, and the set-piece type (kick-off, throw-in, …) if the event
   carries one.
2. Build the wall-clock start and end of each period, in seconds since the start of period 1.
3. Call [`reassign_periods`](#reassign-periods) with them and overwrite `period_id` and `t`.

As for [`_extract_tracking`](#u-extract-tracking), the example uses a stand-in with only the attributes that are read.
Event `e4` is the interesting one: the feed lists it in period 2 at -3653 s.

```python
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

from tracking_events.data import _extract_events

home, away = NS(team_id="T_H"), NS(team_id="T_A")
h1, a1 = NS(player_id="H_1"), NS(player_id="A_1")


def event(event_id, period, t, name, team=None, player=None, xy=None, result=None, set_piece=None):
    return NS(event_id=event_id, period=NS(id=period), timestamp=timedelta(seconds=t),
              event_name=name, team=team, player=player,
              coordinates=None if xy is None else NS(x=xy[0], y=xy[1]),
              result=None if result is None else NS(value=result), ball_state=NS(value="alive"),
              get_qualifier_value=lambda q: None if set_piece is None else NS(value=set_piece))


kick_off = datetime(2022, 10, 15, 11, 0, 0)
dataset = NS(
    records=[event("e1", 1, 0.0, "pass", home, h1, (0.5, 0.5), "COMPLETE", "KICK_OFF"),
             event("e2", 1, 12.5, "TacklingGame", xy=(0.4, 0.3)),
             event("e3", 2, 4.0, "shot", away, a1, (0.1, 0.5), "GOAL"),
             event("e4", 2, -3653.0, "recovery", away, a1, (0.6, 0.6))],
    metadata=NS(
        periods=[NS(id=1, start_timestamp=kick_off,
                    end_timestamp=kick_off + timedelta(seconds=2800)),
                 NS(id=2, start_timestamp=kick_off + timedelta(seconds=3720),
                    end_timestamp=kick_off + timedelta(seconds=6800))],
        orientation=NS(value="away-home"),
        pitch_dimensions=NS(pitch_length=105.0, pitch_width=68.0)),
)
table, info = _extract_events(dataset, home_team_id="T_H")
print(table.to_string(index=False))
print()
for k, v in info.items():
    print(f"{k:28}: {v}")
```

Output:

```text
event_id  period_id    t   event_type team player_id  x_norm  y_norm   result set_piece_type
      e1          1  0.0         pass home       H_1     0.5     0.5 COMPLETE       KICK_OFF
      e2          1 12.5 TacklingGame  NaN       NaN     0.4     0.3      NaN            NaN
      e3          2  4.0         shot away       A_1     0.1     0.5     GOAL            NaN
      e4          1 67.0     recovery away       A_1     0.6     0.6      NaN            NaN

n_events_period_reassigned  : 1
events_period_reassigned    : ['e4']
kloppy_event_orientation    : away-home
event_ball_state_counts     : {'alive': 4}
event_pitch_length          : 105.0
event_pitch_width           : 68.0
```

`e4` is now a period-1 event at t = 67 s (3720 - 3653). The tackle `e2` has no team and no
player, which is normal for duels in this feed.

On the real match `J03WPY` the function returns 1,572 events, 13 of them moved to another period.

**Used by:** [`download_match`](#download-match).

---

<a id="u-kloppy-expected-signs"></a>

## `_kloppy_expected_signs`

*function, internal helper* · [`data.py:699`](../../src/tracking_events/data.py#L699)

```python
def _kloppy_expected_signs(orientation: str | None) -> dict[str, int] | None:
```

Translates kloppy's own statement about the playing direction into the signs that
[`_period_signs`](#u-period-signs) should have found. kloppy reports an *orientation* for a dataset:
`"home-away"` means the home team plays from left to right in period 1 (and from right to left
in period 2), `"away-home"` the opposite. The function returns the expected sign per period as a
dict with string keys, or `None` for any other orientation.

```python
from tracking_events.data import _kloppy_expected_signs

for o in ["home-away", "away-home", "ball-owning-team", None]:
    print(f"{o!r:20} -> {_kloppy_expected_signs(o)}")
```

Output:

```text
'home-away'          -> {'1': 1, '2': -1}
'away-home'          -> {'1': -1, '2': 1}
'ball-owning-team'   -> None
None                 -> None
```

The real match was delivered as `"away-home"`, and the signs read from the tracking agree:

```python
meta = load_match("J03WPY").meta
print("kloppy orientation       :", meta["kloppy_tracking_orientation"])
print("expected signs           :", _kloppy_expected_signs(meta["kloppy_tracking_orientation"]))
print("signs found from tracking:", meta["orientation_checks"]["home_attack_sign_per_period"])
print("stored verdict           :", meta["orientation_checks"]["kloppy_orientation_agrees"])
```

Output:

```text
kloppy orientation       : away-home
expected signs           : {'1': -1, '2': 1}
signs found from tracking: {'1': -1, '2': 1}
stored verdict           : True
```

**Used by:** [`download_match`](#download-match), which stores the comparison as
`meta["orientation_checks"]["kloppy_orientation_agrees"]`. It is a report; nothing depends on it.

---

<a id="download-match"></a>

## `download_match`

*function* · [`data.py:708`](../../src/tracking_events/data.py#L708)

```python
def download_match(match_id: str, data_dir: Path = DATA_DIR, force: bool = False) -> None:
```

Downloads one match, converts it and writes it to the cache. This is the only function that
needs the network, and it needs it only the first time: if the match is already cached it prints
a message and returns, unless `force=True`.

**How it works**

1. Return early if [`is_cached(match_id, data_dir)`](#is-cached) and not `force`.
2. Load the tracking with kloppy (`sportec.load_open_tracking_data`), copy it with
   [`_extract_tracking`](#u-extract-tracking), and free the kloppy objects. Parsing one match takes about 100 s and
   about 4 GB of memory.
3. Load the events (`sportec.load_open_event_data`) and copy them with [`_extract_events`](#u-extract-events).
4. Convert with [`build_match_data`](#build-match-data).
5. Add three checks to `meta`: whether kloppy's orientation agrees with the signs found
   ([`_kloppy_expected_signs`](#u-kloppy-expected-signs)), [`event_location_check`](#event-location-check), and [`time_sync_diagnostic`](#time-sync-diagnostic).
6. Write everything with [`write_cache`](#write-cache).

The early return can be shown without the network. The temporary cache already holds `TINY_A`:

```python
tmp = tiny_cache()
data.download_match("TINY_A", tmp)
print("still cached:", data.is_cached("TINY_A", tmp))
```

Output:

```text
[data] TINY_A: cached, skipping
still cached: True
```

A real download is not run here because it fetches about 100 MB and parses for minutes:

Shown, not executed:

```python
from tracking_events.data import download_match

download_match("J03WPY")                 # writes data/J03WPY/
download_match("J03WPY", force=True)     # downloads again and replaces the cache
```

It prints progress lines of this form (illustrative; the seconds vary):

```text
[data] J03WPY: loading tracking via kloppy
[data] J03WPY: 146211 frames parsed in 95s
[data] J03WPY: tracking extracted (101s)
[data] J03WPY: cached under data/J03WPY in 118s
```

**Used by:** [`main`](#main), in a subprocess of its own per match.

---

<a id="load-match"></a>

## `load_match`

*function* · [`data.py:753`](../../src/tracking_events/data.py#L753)

```python
def load_match(match_id: str, data_dir: Path = DATA_DIR) -> MatchData:
```

Loads one cached match as a [`MatchData`](schema.md#MatchData). This is the function every other module uses to get
data. It reads only local files (about one second for a real match) and raises
`FileNotFoundError` if the match has not been downloaded. It is a one-line wrapper around
[`read_cache`](#read-cache).

```python
m = load_match("J03WPY")
print(type(m).__name__, m.match_id)
print("frames   :", m.frames.shape, " events:", m.events.shape, " player_xy:", m.player_xy.shape)
print("teams    :", m.meta["home_team"], "v", m.meta["away_team"], " score", m.meta["score"])
print("meta keys:", sorted(m.meta)[:8], "...")
```

Output:

```text
MatchData J03WPY
frames   : (146211, 8)  events: (1572, 11)  player_xy: (146211, 31, 2)
teams    : Fortuna Düsseldorf v 1. FC Nürnberg  score 0:1
meta keys: ['away_team', 'away_team_id', 'date', 'event_ball_state_counts', 'event_pitch_length', 'event_pitch_width', 'events_period_reassigned', 'fps'] ...
```

```python
try:
    load_match("NOPE")
except FileNotFoundError as e:
    print("FileNotFoundError:", e)
```

Output:

```text
FileNotFoundError: match NOPE is not cached under data/NOPE; run `make data` (python -m tracking_events.data)
```

**Used by:** [`build_dataset.run`](build_dataset.md#run), [`visualize.load_clip_inputs`](visualize.md#load-clip-inputs), [`summary_table`](#summary-table),
[`time_sync_table`](#time-sync-table), and tests of several modules.

---

<a id="u-event-player-cols"></a>

## `_event_player_cols`

*function, internal helper* · [`data.py:763`](../../src/tracking_events/data.py#L763)

```python
def _event_player_cols(match: MatchData, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
```

Looks up, for a table of events, which column of `player_xy` belongs to the player named in each
event. Many events cannot be looked up: duels and ball-out events name no player, and an event
may name a player who is not in the tracking.

**Returns** two arrays: a boolean mask over the events (`True` where the player is tracked and
the event has a valid `frame_idx`), and the player column index for the events where the mask is
`True`.

```python
from tracking_events.data import _event_player_cols

m = tiny_match()
ev = m.events.copy()
ev.loc[2, "player_id"] = "X_99"      # a player who is not in the tracking
print("player columns:", dict(enumerate(m.player_ids)))
print(ev[["event_id", "event_type", "player_id", "frame_idx"]].to_string(index=False))

mask, cols = _event_player_cols(m, ev)
print("mask          :", mask)
print("player columns:", cols)
```

Output:

```text
player columns: {0: 'H_GK', 1: 'H_1', 2: 'A_GK', 3: 'A_1'}
event_id event_type player_id  frame_idx
      e1       pass       H_1          1
      e2   ball_out      None          4
      e3       shot      X_99          7
      e4       pass       A_1          8
mask          : [ True False False  True]
player columns: [1 3]
```

`e1` names `H_1` (column 1) and `e4` names `A_1` (column 3). `e2` has no player and `e3` now
names an unknown one, so both are masked out. The second array has one entry per `True`.

**Used by:** [`event_location_check`](#event-location-check) and [`time_sync_diagnostic`](#time-sync-diagnostic).

---

<a id="event-location-check"></a>

## `event_location_check`

*function* · [`data.py:771`](../../src/tracking_events/data.py#L771)

```python
def event_location_check(match: MatchData) -> dict[str, Any]:
```

A check that events and tracking ended up in the same coordinate system. Each event carries its
own location, entered by the person who logged it. If the conversion is right, that location is
close to where the tracking sees the event's player at that moment. The function measures this
distance for every event that has a location and a tracked player. It then repeats the
measurement with the event locations rotated by 180 degrees. A correct conversion gives a small
distance as it is and a large one when rotated.

**Returns** a dict:

| Key | Meaning |
| --- | --- |
| `n` | Number of events used |
| `median_m`, `p90_m` | Median and 90th percentile of the distance in metres |
| `median_m_if_rotated` | Median distance with the event locations rotated |
| `ok` | `True` when `median_m` is smaller than `median_m_if_rotated` |

If no event qualifies, the result is `{"n": 0}`.

In the tiny match the three events with a player sit exactly on that player:

```python
m = tiny_match()
print(m.events[["event_id", "frame_idx", "player_id", "x", "y"]].to_string(index=False))
print("H_1 at frame 1:", m.player_xy[1, 1], "  A_1 at frame 8:", m.player_xy[8, 3])
print(data.event_location_check(m))
```

Output:

```text
event_id  frame_idx player_id      x     y
      e1          1       H_1 -26.25 -17.0
      e2          4      None    NaN   NaN
      e3          7       H_1 -26.25 -17.0
      e4          8       A_1  21.00   6.8
H_1 at frame 1: [-26.25 -17.  ]   A_1 at frame 8: [21.   6.8]
{'n': 3, 'median_m': 0.0, 'p90_m': 0.0, 'median_m_if_rotated': 62.55, 'ok': True}
```

If the events had been left unrotated in period 1 while the tracking was rotated, the picture
changes. The block simulates that by negating the event locations of period 1:

```python
from dataclasses import replace

ev = m.events.copy()
ev.loc[ev["period_id"] == 1, ["x", "y"]] *= -1
print(data.event_location_check(replace(m, events=ev)))
```

Output:

```text
{'n': 3, 'median_m': 0.0, 'p90_m': 50.04, 'median_m_if_rotated': 44.15, 'ok': True}
```

On the real match the distances are a few metres (event locations are entered by hand and the
event clock is not exact), against 60 m when rotated:

```python
print(data.event_location_check(load_match("J03WPY")))
```

Output:

```text
{'n': 1175, 'median_m': 3.53, 'p90_m': 9.81, 'median_m_if_rotated': 60.4, 'ok': True}
```

**Used by:** [`download_match`](#download-match) (stored in `meta["orientation_checks"]["event_vs_tracking"]`);
[`time_sync_table`](#time-sync-table) reports its median.

---

<a id="time-sync-diagnostic"></a>

## `time_sync_diagnostic`

*function* · [`data.py:798`](../../src/tracking_events/data.py#L798)

```python
def time_sync_diagnostic(
    match: MatchData, offsets: np.ndarray = SYNC_OFFSETS_S, event_type: str = "pass"
) -> dict[str, Any]:
```

Measures how well the clock of the event feed agrees with the clock of the tracking. The idea:
at the moment of a pass, the passer has the ball at his feet. So the function looks up, for
every pass event, the distance between the named player and the ball in the tracking frame at
the event's time. If the clocks agree, this distance is small. It then shifts all event times by
a constant offset, tries 101 offsets from -2 s to +2 s, and reports the offset with the smallest
median distance. Nothing is changed; the result is a report.

**Inputs**

- `match`: a [`MatchData`](schema.md#MatchData).
- `offsets`: the shifts in seconds to try (default `SYNC_OFFSETS_S`). An offset `o` reads the
  tracking at `event.t + o`. It must contain 0.
- `event_type`: which events to use, default `"pass"`.

**Returns** a dict (or `{"n": 0}` if no event names a tracked player):

| Key | Meaning |
| --- | --- |
| `event_type` | The event type used |
| `n` | Number of events with a finite player-to-ball distance at offset 0 |
| `median_m`, `p90_m` | Median and 90th percentile of the distance at offset 0, in metres |
| `share_within_2m` | Share of events with the player within 2 m of the ball at offset 0 |
| `best_offset_s` | The offset with the smallest median distance |
| `median_m_at_best_offset` | That smallest median |
| `median_by_offset` | Median distance for every fifth offset (every 0.2 s), keys like `"+0.40"` |

**How it works.** For each offset: find the frame nearest to `t + offset` with
[`nearest_frame_idx`](#nearest-frame-idx), take the distance between the event's player and the ball in that frame,
drop `NaN` distances, take the median. Then pick the offset with the smallest median.

A synthetic match with a known answer. The ball rolls past the home player `H_1` at 10 m/s and
is at his feet at t = 2.8 s. The feed logs his pass at t = 2.4 s, which is 0.4 s too early:

```python
raw = tiny_raw(n=150)                                   # 6 s per period
p1 = raw.period_id == 1
raw.ball_xyz[p1, 0] = 0.75 + 10.0 * (raw.t[p1] - 2.8) / 105.0
raw.ball_xyz[p1, 1] = 0.25
events = pd.DataFrame([("p1", 1, 2.4, "pass", "home", "H_1", 0.75, 0.25, "COMPLETE", None)],
                      columns=list(RAW_EVENT_COLUMNS))
m = build_match_data("SYNC", raw, events, 105.0, 68.0)

for t in [2.0, 2.4, 2.8, 3.2]:
    f = int(round(t * 25))
    d = np.linalg.norm(m.player_xy[f, 1] - m.frames.loc[f, ["ball_x", "ball_y"]].to_numpy(float))
    print(f"t = {t} s: distance from H_1 to the ball = {d:4.1f} m")
```

Output:

```text
t = 2.0 s: distance from H_1 to the ball =  8.0 m
t = 2.4 s: distance from H_1 to the ball =  4.0 m
t = 2.8 s: distance from H_1 to the ball =  0.0 m
t = 3.2 s: distance from H_1 to the ball =  4.0 m
```

```python
res = data.time_sync_diagnostic(m)
print({k: v for k, v in res.items() if k != "median_by_offset"})
curve = res["median_by_offset"]
print("median distance by offset:", {k: curve[k] for k in ["-0.40", "+0.00", "+0.20", "+0.40", "+0.60", "+1.00"]})
```

Output:

```text
{'event_type': 'pass', 'n': 1, 'median_m': 4.0, 'p90_m': 4.0, 'share_within_2m': 0.0, 'best_offset_s': 0.4, 'median_m_at_best_offset': 0.0}
median distance by offset: {'-0.40': 8.0, '+0.00': 4.0, '+0.20': 2.0, '+0.40': 0.0, '+0.60': 2.0, '+1.00': 6.0}
```

At offset 0 the tracking is read at 2.4 s, where the ball is still 4 m away. Reading 0.4 s later
gives 0 m, so `best_offset_s` is +0.4.

The real match. Passers are a median 5.4 m from the ball at the logged time, and only 35% are
within 2 m. Reading the tracking 1.04 s earlier brings the median down to 2.8 m: the event clock
of this match runs about one second late.

```python
res = data.time_sync_diagnostic(load_match("J03WPY"))
print({k: v for k, v in res.items() if k != "median_by_offset"})
curve = res["median_by_offset"]
for k in ["-2.00", "-1.60", "-1.20", "-1.00", "-0.80", "-0.40", "+0.00", "+0.40", "+1.00", "+2.00"]:
    print(f"  offset {k} s: median {curve[k]:6.2f} m  " + "#" * int(round(curve[k] * 2)))
```

Output:

```text
{'event_type': 'pass', 'n': 891, 'median_m': 5.381, 'p90_m': 24.53, 'share_within_2m': 0.3479, 'best_offset_s': -1.04, 'median_m_at_best_offset': 2.845}
  offset -2.00 s: median   5.08 m  ##########
  offset -1.60 s: median   4.49 m  #########
  offset -1.20 s: median   3.15 m  ######
  offset -1.00 s: median   3.06 m  ######
  offset -0.80 s: median   2.93 m  ######
  offset -0.40 s: median   3.26 m  #######
  offset +0.00 s: median   5.38 m  ###########
  offset +0.40 s: median   8.03 m  ################
  offset +1.00 s: median  11.69 m  #######################
  offset +2.00 s: median  15.94 m  ################################
```

**Used by:** [`download_match`](#download-match) (stored in `meta["time_sync"]`) and [`time_sync_table`](#time-sync-table).

**Watch out:** one constant per match hides a lot. The offset differs between the two halves and
drifts within a half, which is why `labels.py` estimates it per half and then moves each pass
onto the actual kick. Also, the code comment says the curve is kept "every 0.1 s", but the
filter only matches offsets that are multiples of both 0.04 s and 0.1 s, so the stored keys are
0.2 s apart.

---

<a id="u-match-summary-row"></a>

## `_match_summary_row`

*function, internal helper* · [`data.py:850`](../../src/tracking_events/data.py#L850)

```python
def _match_summary_row(m: MatchData) -> dict[str, Any]:
```

Condenses one match into one flat dict of counts, the row of that match in the data summary
table.

| Keys | Meaning |
| --- | --- |
| `match_id`, `home_team`, `away_team`, `pitch_length`, `pitch_width` | Identity |
| `n_frames`, `n_frames_p1`, `n_frames_p2` | Frames in total and per period |
| `n_frames_alive`, `share_alive` | Frames with the ball in play, and their share |
| `share_ball_tracked` | Share of frames in which ball x and y are not `NaN` |
| `n_players` | Player columns |
| `n_frame_gaps`, `n_missing_frames`, `n_events_outside_frames` | Copied from `meta` (0 if absent) |
| `n_events` | Events of all types |
| one key per event type | How often that type occurs, for example `"pass": 891` |

```python
from tracking_events.data import _match_summary_row

for k, v in _match_summary_row(tiny_match()).items():
    print(f"{k:24}: {v}")
```

Output:

```text
match_id                : TINY
home_team               : Home FC
away_team               : Away FC
pitch_length            : 105.0
pitch_width             : 68.0
n_frames                : 10
n_frames_p1             : 5
n_frames_p2             : 5
n_frames_alive          : 10
share_alive             : 1.0
share_ball_tracked      : 1.0
n_players               : 4
n_frame_gaps            : 0
n_missing_frames        : 0
n_events                : 4
n_events_outside_frames : 1
pass                    : 2
ball_out                : 1
shot                    : 1
```

The real match has 19 different event types, so its row is longer. The first and the last keys:

```python
row = _match_summary_row(load_match("J03WPY"))
items = list(row.items())
print(len(row), "keys")
print(dict(items[5:11]))
print(dict(items[15:21]))
```

Output:

```text
35 keys
{'n_frames': 146211, 'n_frames_p1': 69131, 'n_frames_p2': 77080, 'n_frames_alive': 81460, 'share_alive': 0.5571, 'share_ball_tracked': 1.0}
{'n_events_outside_frames': 0, 'pass': 891, 'OtherBallAction': 252, 'TacklingGame': 208, 'ball_out': 70, 'Delete': 60}
```

**Used by:** [`summary_table`](#summary-table).

---

<a id="summary-table"></a>

## `summary_table`

*function* · [`data.py:878`](../../src/tracking_events/data.py#L878)

```python
def summary_table(match_ids: Sequence[str] = MATCH_IDS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
```

Builds the overview table of the cached matches: one row per match with frame counts, in-play
share and the number of events of every type. It loads each match in turn with [`load_match`](#load-match),
collects the rows of [`_match_summary_row`](#u-match-summary-row), and tidies the columns: the fixed columns first (in
the order given by [`_ordered_fixed`](#u-ordered-fixed)), then one column per event type, the most frequent type
first (ties in alphabetical order). An event type that a match does not have counts as 0.

Two tiny matches with different event types:

```python
tmp = tiny_cache()
df = data.summary_table(["TINY_A", "TINY_B"], tmp)
print(df.iloc[:, :9].to_string(index=False))
print()
print(df[["match_id", *df.columns[16:]]].to_string(index=False))
```

Output:

```text
match_id home_team away_team  pitch_length  pitch_width  n_frames  n_frames_p1  n_frames_p2  n_frames_alive
  TINY_A   Home FC   Away FC         105.0         68.0        10            5            5              10
  TINY_B   Home FC   Away FC         105.0         68.0        10            5            5              10

match_id  pass  ball_out  foul_committed  shot
  TINY_A     2         1               0     1
  TINY_B     3         0               1     0
```

`TINY_B` has no shot and no ball-out event, `TINY_A` no foul: those cells are 0. `pass` comes
first with 5 in total, the three types with a total of 1 follow alphabetically.

The real match, printed as a column for readability:

```python
row = data.summary_table(["J03WPY"]).iloc[0]
print(row.iloc[:21].to_string())
```

Output:

```text
match_id                               J03WPY
home_team                  Fortuna Düsseldorf
away_team                      1. FC Nürnberg
pitch_length                            105.0
pitch_width                              68.0
n_frames                               146211
n_frames_p1                             69131
n_frames_p2                             77080
n_frames_alive                          81460
share_alive                            0.5571
share_ball_tracked                        1.0
n_players                                  31
n_frame_gaps                                0
n_missing_frames                            0
n_events                                 1572
n_events_outside_frames                     0
pass                                      891
OtherBallAction                           252
TacklingGame                              208
ball_out                                   70
Delete                                     60
```

**Used by:** [`main`](#main). The result goes to [`write_summary`](#write-summary), and [`readme_tables.block_data_table`](readme_tables.md#block-data-table)
reads the written JSON for the data table of the README.

**Watch out:** with the default arguments it loads all seven matches from `data/` and raises
`FileNotFoundError` if one is not cached.

---

<a id="u-ordered-fixed"></a>

## `_ordered_fixed`

*function, internal helper* · [`data.py:914`](../../src/tracking_events/data.py#L914)

```python
def _ordered_fixed(columns: Sequence[str]) -> list[str]:
```

Returns the names of the non-event columns of the summary table in display order: identity
columns, `n_frames`, then the per-period counts `n_frames_p1`, `n_frames_p2`, … sorted by period
number, then the remaining counters. [`summary_table`](#summary-table) and [`write_summary`](#write-summary) use the list to split a
summary table into "fixed" columns and "event type" columns (everything that is not in the list).

```python
from tracking_events.data import _ordered_fixed

cols = ["shot", "n_frames_p2", "pass", "n_frames_p10", "n_frames_p1", "match_id"]
fixed = _ordered_fixed(cols)
print(fixed)
print("event columns:", [c for c in cols if c not in fixed])
```

Output:

```text
['match_id', 'home_team', 'away_team', 'pitch_length', 'pitch_width', 'n_frames', 'n_frames_p1', 'n_frames_p2', 'n_frames_p10', 'n_frames_alive', 'share_alive', 'share_ball_tracked', 'n_players', 'n_frame_gaps', 'n_missing_frames', 'n_events', 'n_events_outside_frames']
event columns: ['shot', 'pass']
```

Period 10 sorts after period 2 because the number is compared, not the text.

**Used by:** [`summary_table`](#summary-table) and [`write_summary`](#write-summary).

**Watch out:** only the `n_frames_p…` names are taken from the argument. The other 14 names are
returned whether or not they are in `columns`.

---

<a id="time-sync-table"></a>

## `time_sync_table`

*function* · [`data.py:919`](../../src/tracking_events/data.py#L919)

```python
def time_sync_table(match_ids: Sequence[str] = MATCH_IDS, data_dir: Path = DATA_DIR) -> pd.DataFrame:
```

Collects the clock check of every match into one table, one row per match. For each match it
loads the cache and reads the result of [`time_sync_diagnostic`](#time-sync-diagnostic) that [`download_match`](#download-match) stored in
`meta["time_sync"]`. If the cache has none, it computes it on the spot. The last column comes
from the stored [`event_location_check`](#event-location-check).

| Column | Meaning |
| --- | --- |
| `n_passes` | Pass events with a tracked passer |
| `median_player_ball_m`, `p90_player_ball_m` | Passer-to-ball distance at the logged time |
| `share_within_2m` | Share of passes with the passer within 2 m of the ball |
| `best_offset_s` | Constant shift of the event times that minimises the median distance |
| `median_at_best_offset_m` | The median distance at that shift |
| `event_xy_to_player_median_m` | Median distance between an event's own location and its player |

```python
print(data.time_sync_table(["J03WPY"]).iloc[0].to_string())
```

Output:

```text
match_id                       J03WPY
n_passes                          891
median_player_ball_m            5.381
p90_player_ball_m               24.53
share_within_2m                0.3479
best_offset_s                   -1.04
median_at_best_offset_m         2.845
event_xy_to_player_median_m      3.53
```

The tiny matches were written without the stored checks, so the diagnostic is computed on the
fly and the last column is empty:

```python
tmp = tiny_cache()
print(data.time_sync_table(["TINY_A", "TINY_B"], tmp).T.to_string(header=False))
```

Output:

```text
match_id                     TINY_A  TINY_B
n_passes                          2       3
median_player_ball_m         11.037  22.074
p90_player_ball_m            19.866  29.434
share_within_2m                 0.5  0.3333
best_offset_s                  -2.0    -2.0
median_at_best_offset_m      11.037  22.074
event_xy_to_player_median_m    None    None
```

Each tiny match has two passes: `e1` with the ball at the passer's feet (0 m) and `e4` with the
ball 22 m away. The median of the two is 11 m.

**Used by:** [`main`](#main), which passes the table to [`write_summary`](#write-summary).

---

<a id="u-md-table"></a>

## `_md_table`

*function, internal helper* · [`data.py:940`](../../src/tracking_events/data.py#L940)

```python
def _md_table(df: pd.DataFrame) -> str:
```

Renders a DataFrame as a markdown table: a header row, a separator row, and one row per record.
The index is not printed. Every cell goes through the nested helper [`fmt`](readme_tables.md#fmt), which adds thousands
separators and trims floats.

```python
from tracking_events.data import _md_table

df = pd.DataFrame({"match_id": ["J03WPY", "TINY"], "n_frames": [146211, 10],
                   "share_alive": [0.5571, 1.0], "best_offset_s": [-1.04, np.nan],
                   "home_team": ["Fortuna Düsseldorf", None]})
print(df.to_string(index=False))
print()
print(_md_table(df))
```

Output:

```text
match_id  n_frames  share_alive  best_offset_s          home_team
  J03WPY    146211       0.5571          -1.04 Fortuna Düsseldorf
    TINY        10       1.0000            NaN                NaN

| match_id | n_frames | share_alive | best_offset_s | home_team |
| --- | --- | --- | --- | --- |
| J03WPY | 146,211 | 0.5571 | -1.04 | Fortuna Düsseldorf |
| TINY | 10 | 1 |  |  |
```

**Used by:** [`write_summary`](#write-summary), three times. `build_dataset.py` has its own function of the same
name.

---

<a id="u-md-table--fmt"></a>

## `_md_table.fmt`

*nested function* · [`data.py:941`](../../src/tracking_events/data.py#L941)

```python
def fmt(v: Any) -> str:
```

Formats one table cell as text. The rules, in this order:

1. `None`, `NaN` and infinity become an empty cell.
2. A float below 1 in absolute value is shown with 4 significant digits (`0.5571`).
3. Any other float gets thousands separators and at most 2 decimals, with trailing zeros removed
   (`105.0` becomes `105`, `24.531` becomes `24.53`).
4. An integer gets thousands separators (`146,211`).
5. Everything else is passed through `str`.

The block copies the function so that it can be called directly:

```python
def fmt(v):                          # copy of the nested function
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, float | np.floating):
        return f"{v:.4g}" if abs(v) < 1 else f"{v:,.2f}".rstrip("0").rstrip(".")
    if isinstance(v, int | np.integer):
        return f"{int(v):,}"
    return str(v)


for v in [None, float("nan"), 0.55714, 0.004, 105.0, 24.531, -1.04, 1002644.0, 146211, "pass", True]:
    print(f"{v!r:>12} -> {fmt(v)!r}")
```

Output:

```text
        None -> ''
         nan -> ''
     0.55714 -> '0.5571'
       0.004 -> '0.004'
       105.0 -> '105'
      24.531 -> '24.53'
       -1.04 -> '-1.04'
   1002644.0 -> '1,002,644'
      146211 -> '146,211'
      'pass' -> 'pass'
        True -> '1'
```

**Used by:** [`_md_table`](#u-md-table) only.

**Watch out:** a Python `bool` is an `int`, so `True` is printed as `1`.

---

<a id="write-summary"></a>

## `write_summary`

*function* · [`data.py:956`](../../src/tracking_events/data.py#L956)

```python
def write_summary(
    summary: pd.DataFrame, sync: pd.DataFrame, results_dir: Path = RESULTS_DIR
) -> str:
```

Writes the data summary in two forms, `data_summary.json` for programs and `data_summary.md` for
people, and returns the markdown text.

**Inputs:** the table of [`summary_table`](#summary-table), the table of [`time_sync_table`](#time-sync-table), and the output
directory (created if needed, default `results/`).

**How it works**

1. Split the summary columns into fixed columns and event-type columns with [`_ordered_fixed`](#u-ordered-fixed).
2. Compute totals over all matches: matches, frames, in-play frames, events, events per type.
3. Write the JSON with three keys: `matches` (the summary rows), `time_sync_pass` (the sync
   rows), `totals`.
4. Build the markdown from three tables made with [`_md_table`](#u-md-table): frames per match, events per type
   and match (types as rows, matches as columns, plus a `total` column), and the sync table. A
   closing line gives the totals.

```python
tmp = tiny_cache()
summary = data.summary_table(["TINY_A", "TINY_B"], tmp)
sync = data.time_sync_table(["TINY_A", "TINY_B"], tmp)
md = data.write_summary(summary, sync, tmp / "results")

print("files written:", sorted(p.name for p in (tmp / "results").iterdir()))
payload = json.loads((tmp / "results" / "data_summary.json").read_text())
print("JSON keys    :", list(payload))
print("totals       :", payload["totals"])
```

Output:

```text
files written: ['data_summary.json', 'data_summary.md']
JSON keys    : ['matches', 'time_sync_pass', 'totals']
totals       : {'n_matches': 2, 'n_frames': 20, 'n_frames_alive': 20, 'n_events': 8, 'events_by_type': {'pass': 5, 'ball_out': 1, 'foul_committed': 1, 'shot': 1}}
```

The returned markdown, with long lines cut for display and blank lines removed:

```python
for line in md.splitlines():
    if line:
        print(line if len(line) <= 100 else line[:96] + " ...")
```

Output:

```text
# Data summary (P1)
Generated by `python -m tracking_events.data`. Coordinates: metres, origin at the pitch centre,  ...
## Frames per match
| match_id | pitch_length | pitch_width | home_team | away_team | n_frames | n_frames_p1 | n_fra ...
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TINY_A | 105 | 68 | Home FC | Away FC | 10 | 5 | 5 | 10 | 1 | 1 | 4 | 0 | 0 | 4 | 1 |
| TINY_B | 105 | 68 | Home FC | Away FC | 10 | 5 | 5 | 10 | 1 | 1 | 4 | 0 | 0 | 4 | 1 |
## Events per type and match
| event_type | TINY_A | TINY_B | total |
| --- | --- | --- | --- |
| pass | 2 | 3 | 5 |
| ball_out | 1 | 0 | 1 |
| foul_committed | 0 | 1 | 1 |
| shot | 1 | 0 | 1 |
## Time sync diagnostic (pass events, player to ball distance at the event frame)
Report only, no offset is applied. `best_offset_s` is the constant shift (tracking read at event ...
| match_id | n_passes | median_player_ball_m | p90_player_ball_m | share_within_2m | best_offset ...
| --- | --- | --- | --- | --- | --- | --- | --- |
| TINY_A | 2 | 11.04 | 19.87 | 0.5 | -2 | 11.04 |  |
| TINY_B | 3 | 22.07 | 29.43 | 0.3333 | -2 | 22.07 |  |
Totals: 20 frames (20 alive), 8 events, 1 shots, 5 passes.
```

**Used by:** [`main`](#main). `readme_tables.py` reads `results/data_summary.json` for the data table of
the README, and `labels.py` took its list of event types from `results/data_summary.md`.

**Watch out:** the default `results_dir` overwrites the committed files in `results/`.

---

<a id="main"></a>

## `main`

*function* · [`data.py:1017`](../../src/tracking_events/data.py#L1017)

```python
def main(argv: Sequence[str] | None = None) -> int:
```

The command-line entry point behind `make data` (`python -m tracking_events.data`). It makes
sure the requested matches are cached, then writes the data summary and prints it.

| Option | Default | Meaning |
| --- | --- | --- |
| `--matches` | the 7 ids of `MATCH_IDS` | Which matches to process |
| `--data-dir` | `data` | Cache directory |
| `--results-dir` | `results` | Where the summary files go |
| `--force` | off | Download again even if cached |
| `--download-one MATCH_ID` | | Internal: download this one match in the current process and exit |

**How it works**

1. With `--download-one`, call [`download_match`](#download-match) and return 0.
2. Otherwise, for every requested match that is not cached, start a new Python process that
   runs this module with `--download-one`. A separate process per match is used because parsing
   a match needs about 4 GB, and the memory is reliably given back only when the process ends.
   If a download fails, return its exit code.
3. Build [`summary_table`](#summary-table) and [`time_sync_table`](#time-sync-table), call [`write_summary`](#write-summary), print the markdown,
   return 0.

The example runs it for the one match that is cached, so no download starts, and sends the
summary files to a temporary directory. The printed text is captured and shown in part.

```python
import contextlib
import io

assert data.is_cached("J03WPY")          # otherwise the call below would start a download
out_dir = Path(tempfile.mkdtemp())
captured = io.StringIO()
with contextlib.redirect_stdout(captured):
    code = data.main(["--matches", "J03WPY", "--results-dir", str(out_dir)])
lines = captured.getvalue().splitlines()

print("return code  :", code)
print("files written:", sorted(p.name for p in out_dir.iterdir()))
print("lines printed:", len(lines))
print()
keep = [line for line in lines if line.startswith(("[data]", "# ", "## ", "| pass", "| shot", "Totals"))]
for line in keep:
    print(line)
```

Output:

```text
return code  : 0
files written: ['data_summary.json', 'data_summary.md']
lines printed: 44

[data] J03WPY: cached
# Data summary (P1)
## Frames per match
## Events per type and match
| pass | 891 | 891 |
| shot | 26 | 26 |
## Time sync diagnostic (pass events, player to ball distance at the event frame)
Totals: 146,211 frames (81,460 alive), 1,572 events, 26 shots, 891 passes.
```

From a shell:

```bash
make data                                              # all seven matches, results/ rewritten
python -m tracking_events.data --matches J03WPY J03WMX --results-dir /tmp/summary
```

**Used by:** `make data` and `python -m tracking_events.data`.

**Watch out:** without `--results-dir` it overwrites `results/data_summary.json` and
`results/data_summary.md`, which are committed files. Run with a subset of matches, it replaces
them with a summary of that subset only.

---

<a id="tests"></a>

## Tests: `tests/test_data.py`

These tests pin down the conversion rules of the data layer on a synthetic match with known
positions, then check the same contract on every real match that happens to be cached. The
synthetic match has two periods, a goalkeeper and an outfield player per team and a late
substitute; in period 1 the home team stands on the side that requires a rotation. No test
needs the network.

- `_raw_tracking` — helper: builds the synthetic [`RawTracking`](#RawTracking) (two periods, five players, home on the "wrong" side in period 1, a substitute who appears halfway through period 2, the last five frames of period 1 out of play), optionally with the frames shuffled.
- `_raw_events` — helper: four raw events listed out of time order, one after the end of period 1 and one before the start of period 2, two of them without team and player.
- `match` — fixture: the synthetic tracking and events converted with [`build_match_data`](#build-match-data) on a 105 x 68 m pitch.
- `test_normalized_to_metres_corners` — normalised (0, 0) is the corner at (-52.5, +34), (1, 1) the opposite corner, (0.5, 0.5) the centre: y is turned upside down.
- `test_nearest_frame_idx_same_period_and_ties` — an event exactly between two frames takes the earlier one, an event far outside its period snaps to that period's first or last frame and never into the other period, and an unknown period gives -1.
- `test_count_frame_gaps` — frame numbers with two holes of 2 and 1 missing frames give (2 gaps, 3 missing); the jump between periods is not a gap.
- `test_reassign_periods_uses_wall_clock` — a period-2 event at -3653 s becomes a period-1 event at 67 s, while events only 30 s outside their period stay where they are.
- `test_enum_value_handles_tuple_values` — an enum whose value is a tuple yields the tuple's first element, and `None` stays `None`.
- `test_enum_value_handles_tuple_values.Pos` — helper class inside that test: a stand-in enum member whose value is `("Goalkeeper", "GK", None)`.
- `test_period_signs_need_home_positions` — a period in which no home position is known raises `ValueError`; the direction is never guessed.
- `test_columns_and_time_base` — the output tables have exactly the schema columns, `frame_idx` is 0 … N-1 on a `RangeIndex`, frames are 1/25 s apart, `ball_alive` is bool, a missing owning team is `None`, and no frame gap is reported.
- `test_shuffled_input_is_sorted` — frames given in random order produce the same frames table and position array as frames given in order.
- `test_home_attacks_plus_x_in_both_periods` — after conversion the home players average negative x and the away players positive x in both periods, the recorded signs are -1 for period 1 and +1 for period 2, and the goalkeeper check passes.
- `test_flip_is_a_rotation_not_a_mirror` — the rotated period has x and y negated together (a point at (26.25, 17) ends at (-26.25, -17)), the other period is untouched, and the ball gets the same transform.
- `test_events_converted_like_tracking` — events come out sorted by period and time, their locations are rotated with their period, each is tied to the nearest frame of its own period (the two out-of-range events to the period's last and first frame and counted as outside), and missing team or location stays `None` or `NaN`.
- `test_substitute_is_nan_until_he_appears` — a player who comes on late is `NaN` for the whole first period and has positions later; the array is float32 of shape (frames, 5, 2).
- `test_event_location_check` — on the synthetic match the two events with a player and a location lie exactly on that player (median distance 0) and the check reports `ok`.
- `test_time_sync_finds_known_offset` — when the ball is at the passer's feet only 0.4 s after the logged pass time, the diagnostic reports a best offset of +0.4 s with distance 0 there and more than 10 m at offset 0.
- `test_cache_round_trip` — writing a match and loading it again returns identical tables, positions, ids, teams and meta, with `None` (not `NaN`) for missing text, the expected files on disk and no temporary directory left behind.
- `test_load_missing_match_raises` — loading a match that is not in the cache raises `FileNotFoundError`.
- `test_download_is_noop_when_cached` — [`download_match`](#download-match) on a cached match returns without touching the network.
- `test_summary_table_and_files` — the summary row of the synthetic match has the right frame, in-play and event counts, and [`write_summary`](#write-summary) returns markdown that names the match and writes the JSON file.
- `_cached_ids` — helper: the seven project match ids plus any other match directory found under `data/`, sorted.
- `test_cached_match_contract` — for every cached real match: schema columns and dtypes, contiguous frames 1/25 s apart, home team in the negative half at both kick-offs, both orientation checks passed, every event tied to a frame of its own period, passes and shots within their period's time range (only substitutions may lie far outside), events sorted, and the ball within the pitch plus a 10 m margin.
