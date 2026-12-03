# candidates

`src/tracking_events/candidates.py` · Find ball-touch moments with physics rules · 12 definitions explained · [back to the guide](README.md)

This module finds **candidates**: frames of the tracking data where the ball's movement changes
abruptly while a player is close enough to have caused it. Each candidate is a possible ball
touch (a pass, a shot, a tackle, a deflection). Everything later in the pipeline works on these
frames only: [`features.build_features`](features.md#build-features) describes each candidate with numbers, `labels` attaches
the true event class, and the models classify the candidates. The detector uses physics rules on
the tracking alone. It never reads the event feed (the labels) and never reads the possession
flag `ball_owning_team`, which a human operator annotates.

The tracking has 25 frames per second (`FPS = 25`), so one frame lasts 0.04 s. Positions are in
metres with the origin at the pitch centre. A match has two periods (halves) and nothing is
computed across a period boundary.

The call order for one match:

1. [`find_candidates`](#find-candidates) (public entry point) cuts the frames into periods with [`_period_slices`](#u-period-slices) and
   calls [`_period_candidates`](#u-period-candidates) for each period.
2. [`_period_candidates`](#u-period-candidates) calls [`_period_kinematics`](#u-period-kinematics), which fills gaps in the ball track
   ([`_ffill_bfill`](#u-ffill-bfill)), pads the period ends ([`_extrapolate`](#u-extrapolate)), smooths ([`_moving_average`](#u-moving-average)) and
   computes the ball's velocity before and after every frame and the acceleration between the two.
3. [`_period_candidates`](#u-period-candidates) then measures the distance to the nearest player ([`_min_player_dist`](#u-min-player-dist)),
   decides which frames *qualify* as a touch, and thins out neighbouring frames with
   [`_bounded_nms`](#u-bounded-nms) so that one touch gives one candidate.
4. [`ball_kinematics`](#ball-kinematics) is a separate diagnostic entry point that returns the per-frame kinematics
   of step 2 for a whole match.

All thresholds live in [`CandidateConfig`](#CandidateConfig); [`_frames`](#u-frames) converts its durations into frame counts.
The module constant `CANDIDATE_COLUMNS` is the column list of the result: the four key columns
`match_id`, `period_id`, `frame_idx`, `t`, followed by nine diagnostic columns that start with
`cand_` (explained under [`find_candidates`](#find-candidates)). On a real match the detector returns about 2,300
candidates out of about 146,000 frames.

## Contents

- [`CandidateConfig`](#CandidateConfig) · class
- [`_frames`](#u-frames) · function
- [`_moving_average`](#u-moving-average) · function
- [`_extrapolate`](#u-extrapolate) · function
- [`_min_player_dist`](#u-min-player-dist) · function
- [`_period_kinematics`](#u-period-kinematics) · function
- [`ball_kinematics`](#ball-kinematics) · function
- [`_period_slices`](#u-period-slices) · function
- [`_period_candidates`](#u-period-candidates) · function
- [`_ffill_bfill`](#u-ffill-bfill) · function
- [`_bounded_nms`](#u-bounded-nms) · function
- [`find_candidates`](#find-candidates) · function
- [Tests](#tests)

## Setup for the examples

The examples build small synthetic matches with two helpers. `ball_path` makes a ball track from
a start position and a list of touches. `make_match` wraps a ball track and some players into a
[`MatchData`](schema.md#MatchData), the container that every function of the repository takes (a `frames` table with
one row per frame, and `player_xy`, an array of shape `(n_frames, n_players, 2)`).

```python
import numpy as np
import pandas as pd
from tracking_events.candidates import (
    CandidateConfig, find_candidates, ball_kinematics, _frames, _moving_average, _extrapolate,
    _min_player_dist, _period_kinematics, _period_slices, _period_candidates, _ffill_bfill,
    _bounded_nms,
)
from tracking_events.schema import EVENT_COLUMNS, FPS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)


def ball_path(n, touches, v0=(0.0, 0.0), start=(0.0, 0.0)):
    """Ball x-y positions (n, 2) in metres. The ball starts at `start` with velocity `v0` (m/s).
    touches = {frame: (vx, vy)}: the ball is at its old course up to and including that frame
    and moves with the new velocity afterwards."""
    vel = np.tile(np.asarray(v0, dtype=float), (n, 1))
    for f in sorted(touches):
        vel[f:] = touches[f]
    steps = vel[:-1] / FPS
    return np.asarray(start, dtype=float) + np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])


def make_match(ball_xy, players, period=None, z=None, alive=None):
    """MatchData from a ball track (n, 2). players = {name: (team, xy)}; xy is one (x, y) for a
    player who stands still, or an (n, 2) array for a player who moves."""
    n = len(ball_xy)
    period = np.ones(n, dtype=int) if period is None else np.asarray(period)
    t = np.zeros(n)
    for p in np.unique(period):
        t[period == p] = np.arange((period == p).sum()) / FPS
    frames = pd.DataFrame({
        "frame_idx": np.arange(n), "period_id": period, "t": t,
        "ball_x": ball_xy[:, 0], "ball_y": ball_xy[:, 1],
        "ball_z": np.zeros(n) if z is None else z,
        "ball_alive": np.ones(n, dtype=bool) if alive is None else alive,
        "ball_owning_team": None,
    })
    xy = [np.broadcast_to(np.asarray(p[1], dtype=float), (n, 2)) for p in players.values()]
    return MatchData(
        match_id="DEMO", frames=frames,
        player_xy=np.stack(xy, axis=1).astype(np.float32),
        player_ids=tuple(players), player_team=np.array([p[0] for p in players.values()]),
        events=pd.DataFrame({c: pd.Series(dtype=object) for c in EVENT_COLUMNS}),
        meta={"pitch_length": 105.0, "pitch_width": 68.0},
    )
```

---

<a id="CandidateConfig"></a>

## `CandidateConfig`

*class* · [`candidates.py:67`](../../src/tracking_events/candidates.py#L67)

```python
@dataclass(frozen=True)
class CandidateConfig:
```

The settings of the candidate detector, collected in one object. Every field is a threshold or a
window length; nothing is computed here. The dataclass is *frozen*, so a config cannot be changed
after it is created. To try other settings you create a new one, for example with
`dataclasses.replace`.

| Field | Default | Meaning |
| --- | --- | --- |
| `smooth_window_s` | 0.12 s (3 frames) | Length of the moving average that smooths the ball position |
| `accel_window_s` | 0.2 s (5 frames) | The ball's velocity is averaged over this long before and after a frame |
| `accel_threshold` | 10 m/s² | Acceleration rule: the change from the velocity before to the velocity after, divided by `accel_window_s`, must reach this. 10 m/s² over 0.2 s is a velocity change of 2 m/s |
| `direction_change_deg` | 30° | Direction rule: the ball's direction must turn by at least this angle |
| `min_speed` | 2 m/s | The direction rule only counts when the ball is at least this fast before and after |
| `max_player_dist_m` | 2 m | A player must be this close to the ball for a touch to be possible |
| `player_window_s` | 0.2 s (±5 frames) | The player may be that close at any frame within this time of the frame |
| `reach_height_m` | 2 m | Ball height a player can reach. Height above this is added to the player distance |
| `alive_margin_s` | 0.4 s (±10 frames) | The ball must be in play at some frame within this time of the frame |
| `peak_radius_s` | 0.08 s (±2 frames) | The frame must have the highest acceleration within this radius |
| `merge_within_s` | 0.3 s (8 frames) | Qualifying frames this close together are merged into one candidate |
| `nms_rounds` | 3 | Number of passes of the merging step (see [`_bounded_nms`](#u-bounded-nms)) |

The defaults were tuned so that few real touches are missed (high recall). A frame that is not a
touch costs little, because the classifier can still label it "no event" later.

```python
from dataclasses import replace

cfg = CandidateConfig()
print("default acceleration threshold:", cfg.accel_threshold, "m/s^2")

strict = replace(cfg, accel_threshold=20.0, max_player_dist_m=1.0)
print("a stricter copy:               ", strict.accel_threshold, "m/s^2,", strict.max_player_dist_m, "m")
print("the original is unchanged:     ", cfg.accel_threshold, "m/s^2,", cfg.max_player_dist_m, "m")

try:
    cfg.accel_threshold = 5.0
except Exception as e:
    print("assigning to a field fails:    ", type(e).__name__)
```

Output:

```text
default acceleration threshold: 10.0 m/s^2
a stricter copy:                20.0 m/s^2, 1.0 m
the original is unchanged:      10.0 m/s^2, 2.0 m
assigning to a field fails:     FrozenInstanceError
```

**Used by:** [`find_candidates`](#find-candidates) and [`ball_kinematics`](#ball-kinematics) (both fall back to `CandidateConfig()` when
no config is passed), and through them [`build_dataset.build_match_table`](build_dataset.md#build-match-table) and
[`build_dataset.process_match`](build_dataset.md#process-match). [`process_match`](build_dataset.md#process-match) also makes modified copies with `replace` to
report how the number of candidates reacts to each threshold.

---

<a id="u-frames"></a>

## `_frames`

*function, internal helper* · [`candidates.py:84`](../../src/tracking_events/candidates.py#L84)

```python
def _frames(seconds: float) -> int:
```

Converts a duration in seconds into a whole number of tracking frames. The tracking runs at
25 frames per second (`FPS = 25`), so one frame lasts 0.04 s. The result is rounded to the
nearest frame and is never negative.

```python
for seconds in [0.12, 0.2, 0.08, 0.4, 0.3, 0.01, -1.0]:
    print(f"_frames({seconds:>5}) -> {_frames(seconds)}")
```

Output:

```text
_frames( 0.12) -> 3
_frames(  0.2) -> 5
_frames( 0.08) -> 2
_frames(  0.4) -> 10
_frames(  0.3) -> 8
_frames( 0.01) -> 0
_frames( -1.0) -> 0
```

0.12 s is exactly 3 frames. 0.3 s is 7.5 frames, which Python's `round` turns into 8 (halves go
to the even neighbour). 0.01 s is a quarter of a frame and becomes 0. A negative duration gives 0.

**Used by:** [`_period_kinematics`](#u-period-kinematics) (smoothing and velocity windows) and [`_period_candidates`](#u-period-candidates)
(player window, in-play margin, peak radius, merge radius).

---

<a id="u-moving-average"></a>

## `_moving_average`

*function, internal helper* · [`candidates.py:88`](../../src/tracking_events/candidates.py#L88)

```python
def _moving_average(a: np.ndarray, w: int) -> np.ndarray:
```

Smooths a series by replacing every value with the mean of the `w` values centred on it. The
tracking positions jitter by a few centimetres from frame to frame, and velocities computed from
unsmoothed positions would turn that jitter into fake accelerations.

**Inputs** `a`: an array whose first axis is time (one row per frame; any number of columns).
`w`: the window length in frames.

**Returns** an array of the same shape. For `w <= 1` the input is returned unchanged.

**How it works.** The window covers `(w - 1) // 2` frames before and `w // 2` frames after the
frame. At the two ends of the series the missing neighbours are replaced by copies of the first
or last row, so the output has as many rows as the input.

```python
a = np.array([0.0, 0.0, 0.0, 3.0, 3.0, 9.0, 3.0, 3.0])
print("input        :", a)
print("w = 3        :", _moving_average(a, 3))
print("w = 1 (no-op):", _moving_average(a, 1))

xy = np.column_stack([a, 10 * a])           # two columns are smoothed independently
print("two columns, w = 3, first four rows:")
print(_moving_average(xy, 3)[:4])
```

Output:

```text
input        : [0. 0. 0. 3. 3. 9. 3. 3.]
w = 3        : [0. 0. 1. 2. 5. 5. 5. 3.]
w = 1 (no-op): [0. 0. 0. 3. 3. 9. 3. 3.]
two columns, w = 3, first four rows:
[[ 0.  0.]
 [ 0.  0.]
 [ 1. 10.]
 [ 2. 20.]]
```

With `w = 3`, the step from 0 to 3 is spread over frames 2 to 4 (`(0 + 0 + 3) / 3 = 1`, then
`(0 + 3 + 3) / 3 = 2`). The outlier 9 at frame 5 becomes `(3 + 9 + 3) / 3 = 5` and leaks into
both neighbours. The first value is the mean of `[0, 0, 0]`, where the first 0 is the repeated
edge value.

**Used by:** [`_period_kinematics`](#u-period-kinematics), with `w = 3` frames (0.12 s), on the ball's x, y and z.

---

<a id="u-extrapolate"></a>

## `_extrapolate`

*function, internal helper* · [`candidates.py:98`](../../src/tracking_events/candidates.py#L98)

```python
def _extrapolate(a: np.ndarray, pad: int) -> np.ndarray:
```

Lengthens a ball track at both ends by letting the ball continue in a straight line at its
current speed. The detector compares the ball's velocity before and after each frame, and at the
first and last frames of a period one of the two sides does not exist. If the track were padded
by repeating the edge position, a moving ball would look as if it stopped dead at the edge, which
is exactly the pattern of a touch. Continuing the motion avoids this fake touch.

**Inputs** `a`: array `(n, 3)` with columns x, y, z (or `(n, 2)`). `pad`: number of rows to add
at each end.

**Returns** an array with `n + 2 * pad` rows; the original rows sit at `[pad : pad + n]`.

**How it works.**

1. The velocity at the start is the mean step over the first 3 frames, `(a[3] - a[0]) / 3`; the
   velocity at the end is `(a[-1] - a[-4]) / 3`. With fewer than 4 rows it uses what is there, and
   a single row gives velocity zero.
2. Only x and y are extrapolated. For every other column (the height z) the velocity is set to 0,
   so the edge value is repeated.
3. The head rows are `a[0] - k * v0` for `k = pad .. 1`, the tail rows `a[-1] + k * v1` for
   `k = 1 .. pad`.

```python
a = np.array([[0.0, 5.0, 1.0],
              [0.4, 5.0, 1.2],
              [0.8, 5.0, 1.4],
              [1.2, 5.0, 1.6],
              [1.2, 5.0, 1.8]])     # x moves 0.4 m per frame, then stops; z rises
out = _extrapolate(a, pad=2)
print("       x    y    z")
for i, row in enumerate(out):
    tag = "added" if i < 2 or i >= 2 + len(a) else ""
    print(f"{row[0]:8.2f} {row[1]:4.1f} {row[2]:4.1f}  {tag}")
```

Output:

```text
       x    y    z
   -0.80  5.0  1.0  added
   -0.40  5.0  1.0  added
    0.00  5.0  1.0  
    0.40  5.0  1.2  
    0.80  5.0  1.4  
    1.20  5.0  1.6  
    1.20  5.0  1.8  
    1.47  5.0  1.8  added
    1.73  5.0  1.8  added
```

At the start the ball moves 0.4 m per frame in x, so the two added rows are at -0.8 and -0.4.
At the end the mean step over the last three frames is `(1.2 - 0.4) / 3 = 0.27` m, so the tail
continues to 1.47 and 1.73. The height is repeated (1.0 at the head, 1.8 at the tail) even though
it was rising.

**Used by:** [`_period_kinematics`](#u-period-kinematics), with `pad = 7` frames for the default config.

---

<a id="u-min-player-dist"></a>

## `_min_player_dist`

*function, internal helper* · [`candidates.py:116`](../../src/tracking_events/candidates.py#L116)

```python
def _min_player_dist(ball_xy: np.ndarray, player_xy: np.ndarray, chunk: int = 20000) -> np.ndarray:
```

For every frame, the distance in metres from the ball to the closest player, measured on the
ground (x and y only). A ball can only have been touched if somebody was near it.

**Inputs** `ball_xy`: `(n_frames, 2)`. `player_xy`: `(n_frames, n_players, 2)`, with `NaN` for a
player who is not on the pitch at that frame (a substitute on the bench). `chunk`: how many
frames are processed at once; it only limits memory use and does not change the result.

**Returns** an array of `n_frames` distances. Players with `NaN` positions are ignored. A frame
with no player at all gets `inf`.

```python
ball_xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
nan = np.nan
player_xy = np.array([
    # player 0      player 1
    [[3.0, 4.0],   [0.0, 1.0]],     # frame 0: distances 5.0 and 1.0
    [[3.0, 4.0],   [nan, nan]],     # frame 1: player 1 has left the pitch
    [[2.0, 0.5],   [nan, nan]],     # frame 2
    [[nan, nan],   [nan, nan]],     # frame 3: nobody on the pitch
])
print("min distance per frame:", _min_player_dist(ball_xy, player_xy))
print("same with chunk=2     :", _min_player_dist(ball_xy, player_xy, chunk=2))
```

Output:

```text
min distance per frame: [1.   4.47 0.5   inf]
same with chunk=2     : [1.   4.47 0.5   inf]
```

Frame 1: the only player left is at (3, 4) and the ball at (1, 0), which is
`sqrt(2² + 4²) = 4.47` m. Frame 3 has no player, so the distance is infinite and the frame can
never qualify as a touch.

**Used by:** [`_period_candidates`](#u-period-candidates), which afterwards adds the ball's height to this distance.

---

<a id="u-period-kinematics"></a>

## `_period_kinematics`

*function, internal helper* · [`candidates.py:130`](../../src/tracking_events/candidates.py#L130)

```python
def _period_kinematics(ball: np.ndarray, cfg: CandidateConfig) -> dict[str, np.ndarray]:
```

Computes, for every frame of one period, how the ball was moving just before the frame, how it
moves just after, and how different the two are. A touch shows up as a large difference: the
velocity changes within a few frames. This is the measurement on which the whole detector rests.

**Inputs** `ball`: array `(n, 3)` with the ball's x, y, z in metres for the frames of one period,
`NaN` where the ball was not tracked. `cfg`: a [`CandidateConfig`](#CandidateConfig) (only `smooth_window_s` and
`accel_window_s` are used).

**Returns** a dict of arrays with one row per frame:

| Key | Unit | Meaning |
| --- | --- | --- |
| `xy` | m | Smoothed ball position, shape `(n, 2)` |
| `z` | m | Smoothed ball height, 0 where unknown |
| `v_before` | m/s | Mean velocity over the 0.2 s (5 frames) before the frame, shape `(n, 2)` |
| `v_after` | m/s | Mean velocity over the 0.2 s after the frame, shape `(n, 2)` |
| `speed_before`, `speed_after` | m/s | Lengths of those two vectors |
| `dv` | m/s | Length of `v_after - v_before`, the velocity change |
| `accel` | m/s² | `dv / 0.2 s` |
| `dir_change_deg` | degrees | Angle between `v_before` and `v_after`, 0 to 180. `NaN` when the ball is slower than 0.05 m/s on either side, because a ball at rest has no direction |
| `ok` | bool | `False` when any frame within ±6 frames had no ball position, so the numbers rest on filled-in positions |

**How it works.** With the defaults, `w = 3` frames (smoothing) and `k = 5` frames (velocity
window):

1. Frames without a ball position are filled from the nearest valid frame ([`_ffill_bfill`](#u-ffill-bfill)).
2. The track is extended by `pad = w // 2 + k + 1 = 7` frames at each end by straight-line
   continuation ([`_extrapolate`](#u-extrapolate)), then smoothed with a 3-frame moving average
   ([`_moving_average`](#u-moving-average)).
3. `v_before[f] = (p[f] - p[f-5]) / 0.2` and `v_after[f] = (p[f+5] - p[f]) / 0.2`, using the
   smoothed x and y only. Height is left out so that gravity acting on a ball in flight does not
   count as a touch.
4. `dv`, `accel` and the angle follow from the two velocities.
5. `ok[f]` is `True` only if the ball was tracked at every frame from `f - 6` to `f + 6`, the
   frames these numbers depend on.

The example is a ball that lies still at x = 0 and is kicked at frame 12. From then on it moves
at 10 m/s, which is 0.4 m per frame.

```python
ball_xy = ball_path(25, {12: (10.0, 0.0)})
ball = np.column_stack([ball_xy, np.zeros(25)])          # columns x, y, z
kin = _period_kinematics(ball, CandidateConfig())

table = pd.DataFrame({
    "raw_x": ball[:, 0],
    "smooth_x": kin["xy"][:, 0],
    "v_before_x": kin["v_before"][:, 0],
    "v_after_x": kin["v_after"][:, 0],
    "dv": kin["dv"],
    "accel": kin["accel"],
    "dir_change": kin["dir_change_deg"],
})
table.index.name = "frame"
print(table.iloc[5:20].round(2).to_string())
```

Output:

```text
       raw_x  smooth_x  v_before_x  v_after_x    dv  accel  dir_change
frame                                                                 
5        0.0      0.00        0.00       0.00  0.00   0.00         NaN
6        0.0      0.00        0.00       0.00  0.00   0.00         NaN
7        0.0      0.00        0.00       0.67  0.67   3.33         NaN
8        0.0      0.00        0.00       2.00  2.00  10.00         NaN
9        0.0      0.00        0.00       4.00  4.00  20.00         NaN
10       0.0      0.00        0.00       6.00  6.00  30.00         NaN
11       0.0      0.00        0.00       8.00  8.00  40.00         NaN
12       0.0      0.13        0.67       9.33  8.67  43.33         0.0
13       0.4      0.40        2.00      10.00  8.00  40.00         0.0
14       0.8      0.80        4.00      10.00  6.00  30.00         0.0
15       1.2      1.20        6.00      10.00  4.00  20.00         0.0
16       1.6      1.60        8.00      10.00  2.00  10.00         0.0
17       2.0      2.00        9.33      10.00  0.67   3.33         0.0
18       2.4      2.40       10.00      10.00  0.00   0.00         0.0
19       2.8      2.80       10.00      10.00  0.00   0.00         0.0
```

Read the row of frame 12. Smoothing: `smooth_x = (0 + 0 + 0.4) / 3 = 0.13`. Before:
`(smooth_x[12] - smooth_x[7]) / 0.2 = (0.13 - 0) / 0.2 = 0.67` m/s. After:
`(smooth_x[17] - smooth_x[12]) / 0.2 = (2.0 - 0.13) / 0.2 = 9.33` m/s. The difference is
`dv = 8.67` m/s and `accel = 8.67 / 0.2 = 43.3` m/s², the highest value in the table. The true
kick changed the velocity by 10 m/s; the smoothing takes a little off the peak. The acceleration
is not a single spike. It rises from frame 7 and falls back to zero at frame 17, because every
frame whose 5-frame windows straddle the kick sees part of it. The later steps of the detector
(local-peak test and suppression) exist to reduce this triangle to one frame. `dir_change` is
`NaN` up to frame 11 because the ball is at rest before those frames, and 0 afterwards because
the ball does not turn.

The same computation by hand, calling the three helpers in the order the function does:

```python
filled = _ffill_bfill(ball)                 # nothing to fill here
ext = _extrapolate(filled, 7)               # 7 extra frames at each end
sm_ext = _moving_average(ext, 3)
x = sm_ext[:, 0]                            # frame f of the period is row f + 7
f = 12 + 7
v_before = (x[f] - x[f - 5]) / 0.2
v_after = (x[f + 5] - x[f]) / 0.2
print(f"rows after padding: {len(ext)} (25 + 2 * 7)")
print(f"frame 12: v_before = {v_before:.2f} m/s, v_after = {v_after:.2f} m/s, "
      f"accel = {(v_after - v_before) / 0.2:.2f} m/s^2")
print(f"last frame: v_after = {kin['v_after'][-1, 0]:.2f} m/s (from the extrapolated tail, no fake stop)")
```

Output:

```text
rows after padding: 39 (25 + 2 * 7)
frame 12: v_before = 0.67 m/s, v_after = 9.33 m/s, accel = 43.33 m/s^2
last frame: v_after = 10.00 m/s (from the extrapolated tail, no fake stop)
```

A second example shows a change of direction and the `ok` flag. The ball moves at 10 m/s along
x and is turned by 90° at frame 12. The tracking lost the ball at frames 20 and 21.

```python
ball_xy = ball_path(30, {12: (0.0, 10.0)}, v0=(10.0, 0.0))
ball = np.column_stack([ball_xy, np.zeros(30)])
ball[20:22] = np.nan
kin = _period_kinematics(ball, CandidateConfig())
table = pd.DataFrame({
    "speed_before": kin["speed_before"], "speed_after": kin["speed_after"],
    "accel": kin["accel"], "dir_change": kin["dir_change_deg"], "ok": kin["ok"],
})
table.index.name = "frame"
print(table.iloc[[6, 9, 11, 12, 13, 15, 18, 20, 21, 24, 27, 28]].round(2).to_string())
```

Output:

```text
       speed_before  speed_after  accel  dir_change     ok
frame                                                     
6             10.00        10.00   0.00        0.00   True
9             10.00         7.21  28.28       33.69   True
11            10.00         8.25  56.57       75.96   True
12             9.36         9.36  61.28       81.83   True
13             8.25        10.00  56.57       75.96   True
15             7.21         8.00  22.36       33.69  False
18            10.00        10.00   0.00        0.00  False
20             8.00        12.00  20.00        0.00  False
21             8.00        12.00  20.00        0.00  False
24            10.67        10.00   3.33        0.00  False
27            11.33        10.00   6.67        0.00  False
28            10.00        10.00   0.00        0.00   True
```

At frame 12 the acceleration peaks although the speed is the same before and after: the velocity
changed its direction. The measured angle is 82°, a little under the true 90°, because the
smoothing rounds the corner. The gap at frames 20 and 21 was filled with the position of frame 19,
which makes the ball appear to stop and jump: an acceleration appears around frame 20 that no
player caused. `ok` is `False` from frame 14 to frame 27 (6 frames either side of the gap), and
the detector discards those frames.

**Used by:** [`_period_candidates`](#u-period-candidates) (the detector) and [`ball_kinematics`](#ball-kinematics) (the diagnostic table).

**Watch out:** the function expects the frames of exactly one period. If two periods were passed
together, the jump of the ball between the end of one half and the kick-off of the next would
look like an enormous touch.

---

<a id="ball-kinematics"></a>

## `ball_kinematics`

*function* · [`candidates.py:196`](../../src/tracking_events/candidates.py#L196)

```python
def ball_kinematics(match: MatchData, config: CandidateConfig | None = None) -> pd.DataFrame:
```

Returns the smoothed ball position and the touch kinematics for every frame of a match as one
table. It is the per-frame view of what the detector measures, useful for plotting or for
checking why a frame did or did not become a candidate. The work is done by [`_period_kinematics`](#u-period-kinematics),
called once per period so that nothing is computed across the half-time break.

**Inputs** `match`: a [`MatchData`](schema.md#MatchData). `config`: a [`CandidateConfig`](#CandidateConfig), default settings if omitted.

**Returns** a DataFrame with one row per frame, in frame order:

| Column | Meaning |
| --- | --- |
| `frame_idx`, `period_id`, `t` | Copied from `match.frames` (`t` is seconds since the start of the period) |
| `x`, `y`, `z` | Smoothed ball position in m |
| `speed_before`, `speed_after` | Ball speed (m/s) over the 0.2 s before and after the frame |
| `dv` | Size of the velocity change in m/s |
| `accel` | `dv / 0.2`, in m/s² |
| `dir_change_deg` | Angle between the velocity before and after; `NaN` if the ball is still |
| `ok` | `False` near frames without a ball position |

A match of two short periods. In period 1 the ball is kicked from rest at frame 10. Period 2
starts somewhere else, with the ball already moving.

```python
p1 = ball_path(20, {10: (10.0, 0.0)})
p2 = ball_path(20, {}, v0=(0.0, -8.0), start=(30.0, 20.0))
m = make_match(np.vstack([p1, p2]), {"A": ("home", (-0.5, 0.0))}, period=[1] * 20 + [2] * 20)

kin = ball_kinematics(m)
print("columns:", ", ".join(kin.columns))
print(kin.drop(columns="z").iloc[[8, 10, 12, 18, 19, 20, 21, 30]].round(2).to_string(index=False))
```

Output:

```text
columns: frame_idx, period_id, t, x, y, z, speed_before, speed_after, dv, accel, dir_change_deg, ok
 frame_idx  period_id    t     x     y  speed_before  speed_after   dv  accel  dir_change_deg   ok
         8          1 0.32  0.00  0.00          0.00         6.00 6.00  30.00             NaN True
        10          1 0.40  0.13  0.00          0.67         9.33 8.67  43.33             0.0 True
        12          1 0.48  0.80  0.00          4.00        10.00 6.00  30.00             0.0 True
        18          1 0.72  3.20  0.00         10.00        10.00 0.00   0.00             0.0 True
        19          1 0.76  3.60  0.00         10.00        10.00 0.00   0.00             0.0 True
        20          2 0.00 30.00 20.00          8.00         8.00 0.00   0.00             0.0 True
        21          2 0.04 30.00 19.68          8.00         8.00 0.00   0.00             0.0 True
        30          2 0.40 30.00 16.80          8.00         8.00 0.00   0.00             0.0 True
```

Frame 10 shows the kick (`accel` 43.3 m/s²). Frames 19 and 20 are the last frame of period 1 and
the first of period 2. The ball jumps by 30 m between them, yet `accel` is 0 on both sides,
because each period is processed on its own.

On the real match `J03WPY`, around a long pass that the detector places at frame 85:

```python
from tracking_events.data import load_match

real = load_match("J03WPY")
kin = ball_kinematics(real)
print("rows:", len(kin), "= frames in the match:", real.n_frames)
print(kin.iloc[79:92].round(2).to_string(index=False))
```

Output:

```text
rows: 146211 = frames in the match: 146211
 frame_idx  period_id    t      x    y    z  speed_before  speed_after    dv  accel  dir_change_deg   ok
        79          1 3.16 -23.26 1.85 0.14          1.82         1.58  0.30   1.50            6.22 True
        80          1 3.20 -23.27 1.93 0.15          1.78         2.35  1.08   5.40           25.98 True
        81          1 3.24 -23.28 1.99 0.14          1.74         5.01  4.08  20.42           48.99 True
        82          1 3.28 -23.29 2.05 0.13          1.68         9.38  8.65  43.23           59.37 True
        83          1 3.32 -23.30 2.10 0.13          1.61        14.09 13.46  67.28           63.85 True
        84          1 3.36 -23.30 2.17 0.14          1.58        18.69 18.08  90.39           64.99 True
        85          1 3.40 -23.08 2.36 0.26          2.35        21.94 20.05 100.27           34.61 True
        86          1 3.44 -22.57 2.69 0.50          5.01        23.52 18.69  93.44           13.66 True
        87          1 3.48 -21.79 3.17 0.87          9.38        23.48 14.18  70.89            5.79 True
        88          1 3.52 -20.96 3.67 1.25         14.09        23.13  9.08  45.39            2.75 True
        89          1 3.56 -20.14 4.16 1.63         18.69        22.73  4.06  20.31            1.11 True
        90          1 3.60 -19.34 4.65 2.00         21.94        22.31  0.40   2.02            0.43 True
        91          1 3.64 -18.55 5.13 2.35         23.52        21.91  1.61   8.07            0.15 True
```

The ball rolls at about 2 m/s and is then struck: `speed_after` climbs to 22 m/s and `accel`
peaks at 100 m/s² at frame 85. `z` starts to rise after the kick, so the ball was lifted.

**Used by:** nothing else in the repository. It is a diagnostic helper; the label code has its
own kinematics and a test (`tests/test_labels.py`) asserts that it does not call this function.

---

<a id="u-period-slices"></a>

## `_period_slices`

*function, internal helper* · [`candidates.py:228`](../../src/tracking_events/candidates.py#L228)

```python
def _period_slices(period: np.ndarray) -> list[tuple[int, int]]:
```

Finds where each period (half) starts and ends in the frames table, so that the detector can
process the periods one at a time.

**Inputs** `period`: the `period_id` of every frame, in frame order.

**Returns** a list of `(start, stop)` row ranges, one per period in order of first appearance.
`stop` is exclusive, so `ball[start:stop]` selects the period.

```python
period = np.array([1, 1, 1, 1, 2, 2, 2])
print("period ids:", period)
print("slices    :", _period_slices(period))

try:
    _period_slices(np.array([1, 1, 2, 2, 1]))
except ValueError as e:
    print("interleaved periods ->", "ValueError:", e)
```

Output:

```text
period ids: [1 1 1 1 2 2 2]
slices    : [(0, 4), (4, 7)]
interleaved periods -> ValueError: frames of period 1 are not contiguous
```

Period 1 is rows 0 to 3 and period 2 is rows 4 to 6. If the frames of a period are not one
unbroken block, the function raises, because a row range could then not describe the period.

**Used by:** [`find_candidates`](#find-candidates) and [`ball_kinematics`](#ball-kinematics).

---

<a id="u-period-candidates"></a>

## `_period_candidates`

*function, internal helper* · [`candidates.py:240`](../../src/tracking_events/candidates.py#L240)

```python
def _period_candidates(
    ball: np.ndarray,
    alive: np.ndarray,
    player_xy: np.ndarray,
    cfg: CandidateConfig,
) -> dict[str, np.ndarray]:
```

The detector itself, for the frames of one period. It decides for every frame whether it looks
like a ball touch, then keeps one frame per touch. A frame looks like a touch when the ball's
velocity changes sharply and a player is close enough to have done it.

**Inputs**

- `ball`: `(n, 3)` ball x, y, z in metres.
- `alive`: `(n,)` bool, the in-play flag of the tracking feed (`False` while play is stopped).
- `player_xy`: `(n, n_players, 2)` player positions, `NaN` when not on the pitch.
- `cfg`: a [`CandidateConfig`](#CandidateConfig).

**Returns** a dict. `pos` holds the row numbers of the candidates, counted from the start of the
period. The other keys are the nine `cand_` diagnostic columns, each with one value per
candidate (see the table under [`find_candidates`](#find-candidates)).

**How it works.**

1. Kinematics: [`_period_kinematics`](#u-period-kinematics) gives `accel`, the direction change and the speeds for every
   frame.
2. Player distance: [`_min_player_dist`](#u-min-player-dist) gives the ground distance to the nearest player. Ball
   height above `reach_height_m` (2 m) is added: `d = sqrt(d_ground² + max(0, z - 2)²)`. A ball
   5 m up is therefore at least 3 m from everybody. `d_near` is the smallest `d` within ±5 frames,
   because the ball has often left the foot by the frame where the acceleration peaks.
3. In play: the ball must be in play at some frame within ±10 frames. A free kick is taken at the
   moment the ball comes back into play, so the frame of the kick itself may still be flagged as
   stopped.
4. A frame **qualifies** if all of these hold:
   - `accel >= 10` m/s² (rule 1), or the direction changes by at least 30° while the ball is at
     2 m/s or faster both before and after (rule 2);
   - `accel` at the frame is the highest within ±2 frames (a local peak);
   - `d_near <= 2` m;
   - the in-play condition of step 3;
   - `ok` from the kinematics (no missing ball position nearby).
5. Suppression: [`_bounded_nms`](#u-bounded-nms) keeps, among qualifying frames closer than 8 frames (0.3 s), the
   one with the highest `accel`.

The example has three sharp changes of direction. The ball rolls along x at 10 m/s. At frame 20
player A turns it by 90°, and seven frames later (0.28 s) player B plays it on along x at 14 m/s,
a quick one-two. At frame 52 the ball turns again, but the nearest player is more than 10 m away.

```python
ball_xy = ball_path(75, {20: (0.0, 10.0), 27: (14.0, 0.0), 52: (0.0, -10.0)}, v0=(10.0, 0.0))
print("ball at frames 20, 27, 52:", ball_xy[20], ball_xy[27], ball_xy[52])
m = make_match(ball_xy, {"A": ("home", (8.3, 0.3)), "B": ("home", (8.2, 3.1))})
ball = np.column_stack([ball_xy, np.zeros(75)])
alive = np.ones(75, dtype=bool)
cfg = CandidateConfig()

res = _period_candidates(ball, alive, m.player_xy, cfg)
print("candidate rows (pos):", res["pos"])
for key in ("cand_accel", "cand_dir_change_deg", "cand_player_dist", "cand_rule"):
    print(f"{key:20s}", np.round(res[key], 2))
```

Output:

```text
ball at frames 20, 27, 52: [8. 0.] [8.  2.8] [22.   2.8]
candidate rows (pos): [27]
cand_accel           [74.55]
cand_dir_change_deg  [81.37]
cand_player_dist     [0.43]
cand_rule            [1]
```

The ball changes course three times and one candidate comes out, at row 27. The next block rebuilds
the decision frame by frame to show why.

```python
from scipy.ndimage import maximum_filter1d, minimum_filter1d

kin = _period_kinematics(ball, cfg)
accel = kin["accel"]
d_ground = _min_player_dist(kin["xy"], m.player_xy)
d_near = minimum_filter1d(d_ground, size=11, mode="nearest")        # +-5 frames; z is 0 here
over = accel >= cfg.accel_threshold
peak = accel >= maximum_filter1d(accel, size=5, mode="nearest")     # +-2 frames
qualifies = over & peak & (d_near <= cfg.max_player_dist_m)         # in play and ok hold everywhere

steps = pd.DataFrame({"accel": accel.round(1), "over_10": over, "peak": peak,
                      "d_near": d_near.round(2), "qualifies": qualifies})
steps.index.name = "frame"
print(steps.iloc[[14, 16, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 30, 32, 34, 48, 50, 52, 54]].to_string())
print("qualifying frames:", np.flatnonzero(qualifies))
print("after suppression:", _bounded_nms(accel, qualifies, radius=8, rounds=3))
```

Output:

```text
       accel  over_10   peak  d_near  qualifies
frame                                          
14       0.0    False  False    0.76      False
16      14.1     True  False    0.32      False
18      42.4     True  False    0.32      False
19      56.6     True  False    0.32      False
20      61.3     True   True    0.32       True
21      56.6     True  False    0.32      False
22      36.8     True  False    0.32      False
24      20.6     True  False    0.32      False
25      47.0     True  False    0.32      False
26      68.8     True  False    0.32      False
27      74.6     True   True    0.43       True
28      68.8     True  False    0.43      False
30      34.4     True  False    0.43      False
32       5.7    False  False    0.43      False
34       0.0    False  False    0.97      False
48      17.2     True  False    8.77      False
50      51.6     True  False    9.88      False
52      74.6     True   True   11.00      False
54      51.6     True  False   12.12      False
qualifying frames: [20 27]
after suppression: [27]
```

Frames 16 to 30 are all over the acceleration threshold, but only frames 20 and 27 are local
peaks: the two touches. Both have a player within 2 m, so both qualify. They are 7 frames apart,
closer than the merge radius of 8, so the suppression keeps one of them: frame 27, whose
acceleration (74.6 m/s²) is higher than that of frame 20 (61.3 m/s²). Frame 52 is as strong and
is a local peak, but `d_near` is 11 m, so it does not qualify. The first block reports
`cand_dir_change_deg = 81°` for the true 90° turn; the smoothing rounds the corner a little.

**Used by:** [`find_candidates`](#find-candidates), once per period.

**Watch out:** the local-peak test and the suppression both use `accel`, also for frames that
qualify through the direction rule only. `cand_player_dist` is `d_near` (the minimum over ±5
frames, height included), which can be smaller than the distance at the candidate frame itself.

---

<a id="u-ffill-bfill"></a>

## `_ffill_bfill`

*function, internal helper* · [`candidates.py:295`](../../src/tracking_events/candidates.py#L295)

```python
def _ffill_bfill(a: np.ndarray) -> np.ndarray:
```

Repairs frames in which the ball was not tracked, so that smoothing and velocities can be
computed without `NaN` spreading through the windows. A missing frame takes the position of the
last tracked frame before it ("forward fill"). Missing frames at the very start take the first
tracked position ("backward fill").

**Inputs** `a`: `(n, 3)` ball x, y, z (or `(n, 2)`). A row counts as missing when x or y is not
finite. At least one row must be valid.

**Returns** a new float array of the same shape; the input is not modified. A missing height `z`
in an otherwise valid row is set to 0 (ground level).

```python
nan = np.nan
a = np.array([[nan, nan, nan],
              [1.0, 5.0, 0.2],
              [nan, nan, nan],
              [nan, 7.0, 0.9],      # y alone is not enough: the row is missing
              [4.0, 8.0, nan],      # valid position, unknown height
              [nan, nan, nan]])
print("input:")
print(a)
print("filled:")
print(_ffill_bfill(a))
```

Output:

```text
input:
[[nan nan nan]
 [1.  5.  0.2]
 [nan nan nan]
 [nan 7.  0.9]
 [4.  8.  nan]
 [nan nan nan]]
filled:
[[1.  5.  0.2]
 [1.  5.  0.2]
 [1.  5.  0.2]
 [1.  5.  0.2]
 [4.  8.  0. ]
 [4.  8.  0. ]]
```

Row 0 has no earlier valid row and takes row 1. Rows 2 and 3 repeat row 1. Row 4 keeps its
position and gets height 0. Row 5 repeats the filled row 4.

**Used by:** [`_period_kinematics`](#u-period-kinematics), which remembers which frames were missing and marks the frames
around them with `ok = False`, so a filled position never produces a candidate.

**Watch out:** the function fails with an `IndexError` if no row is valid.
[`_period_kinematics`](#u-period-kinematics) handles that case before calling it.

---

<a id="u-bounded-nms"></a>

## `_bounded_nms`

*function, internal helper* · [`candidates.py:313`](../../src/tracking_events/candidates.py#L313)

```python
def _bounded_nms(score: np.ndarray, mask: np.ndarray, radius: int, rounds: int) -> np.ndarray:
```

Thins out a group of neighbouring qualifying frames so that only the strongest one survives.
This is *non-maximum suppression* (NMS). One touch of the ball, or two touches in quick
succession, can make several nearby frames look like a touch, and the detector should report one
frame per touch.

**Inputs**

- `score`: one number per frame (the detector passes the ball's acceleration). `NaN` counts as
  the lowest possible score.
- `mask`: `True` for the frames that qualify at all.
- `radius`: how many frames on each side a kept frame blocks.
- `rounds`: how many passes to make (at least one is always made).

**Returns** the sorted row numbers of the frames that are kept. Any two of them are more than
`radius` frames apart.

**How it works.**

1. Every frame gets a unique rank: higher score first, and for equal scores the earlier frame
   first.
2. All qualifying frames start as *active*.
3. In each round, an active frame is accepted if no other active frame within `radius` has a
   better rank. Accepted frames are kept. Then the accepted frames and every frame within
   `radius` of them become inactive.
4. The loop ends after `rounds` rounds, or earlier when no active frame is left.

An unlimited number of rounds would give the classic greedy suppression. The fixed number keeps
the decision local: whether a frame is kept can only depend on frames within
`rounds * 2 * radius - radius` frames of it (40 frames with the detector's defaults of radius 8
and 3 rounds). Whether a frame qualifies depends on tracking within 10 frames of it, so a
candidate depends only on tracking within 50 frames (2 s) of itself.

```python
score = np.array([0, 3, 9, 4, 0, 0, 5, 6, 0, 0, 0, 2], dtype=float)
mask = score > 0
print("frame :", np.arange(score.size))
print("score :", score.astype(int))
print("kept, radius 2, 1 round:", _bounded_nms(score, mask, radius=2, rounds=1))
```

Output:

```text
frame : [ 0  1  2  3  4  5  6  7  8  9 10 11]
score : [0 3 9 4 0 0 5 6 0 0 0 2]
kept, radius 2, 1 round: [ 2  7 11]
```

Frame 2 (score 9) beats frames 1 and 3. Frame 7 (score 6) beats frame 6. Frame 11 has no rival
within 2 frames.

A descending chain shows what the rounds do:

```python
score = np.array([9, 0, 0, 8, 0, 0, 7, 0, 0, 6], dtype=float)
mask = score > 0
print("frame :", np.arange(score.size))
print("score :", score.astype(int))
for rounds in (1, 2, 3):
    print(f"kept, radius 3, {rounds} round(s):", _bounded_nms(score, mask, radius=3, rounds=rounds))

tie = np.array([5, 5, 5], dtype=float)
print("three equal scores, radius 1:", _bounded_nms(tie, tie > 0, radius=1, rounds=3))
```

Output:

```text
frame : [0 1 2 3 4 5 6 7 8 9]
score : [9 0 0 8 0 0 7 0 0 6]
kept, radius 3, 1 round(s): [0]
kept, radius 3, 2 round(s): [0 6]
kept, radius 3, 3 round(s): [0 6]
three equal scores, radius 1: [0 2]
```

In round 1 only frame 0 is accepted: frame 3 loses to frame 0, frame 6 loses to frame 3, frame 9
loses to frame 6. Accepting frame 0 deactivates frames 0 to 3. In round 2 frame 6 no longer has
a better active neighbour and is accepted, which deactivates frames 3 to 9. With one round the
result is `[0]`, with two or more it is `[0, 6]`. In the tie, the earliest frame wins and blocks
its neighbour; frame 2 is then free and is accepted in the second round.

**Used by:** [`_period_candidates`](#u-period-candidates), with `radius = 8` frames (0.3 s) and `rounds = 3`.

---

<a id="find-candidates"></a>

## `find_candidates`

*function* · [`candidates.py:345`](../../src/tracking_events/candidates.py#L345)

```python
def find_candidates(match: MatchData, config: CandidateConfig | None = None) -> pd.DataFrame:
```

The public entry point of the module: takes one match and returns the table of candidate
ball-touch frames. A *candidate* is a frame where the ball's velocity changes abruptly while a
player is within reach. The function reads only the tracking: ball x, y, z, the in-play flag
`ball_alive` and the player positions. The event feed and the possession flag are never read, so
the same detector could run on a match that has no event data at all.

**Inputs** `match`: a [`MatchData`](schema.md#MatchData). `config`: a [`CandidateConfig`](#CandidateConfig); the defaults are used if
omitted.

**Returns** a DataFrame with one row per candidate, sorted by `frame_idx`, each frame at most
once, with a fresh `0..n-1` index and exactly the columns `CANDIDATE_COLUMNS`:

| Column | Unit | Meaning |
| --- | --- | --- |
| `match_id` | | Copied from the match |
| `period_id` | | 1 or 2 |
| `frame_idx` | | Row number of the frame in `match.frames` |
| `t` | s | Time since the start of the period |
| `cand_accel` | m/s² | Size of the velocity change divided by 0.2 s |
| `cand_dv` | m/s | Size of the velocity change (velocity after minus velocity before) |
| `cand_dir_change_deg` | degrees | Angle between the velocity before and after; `NaN` if the ball was still on one side |
| `cand_speed_before` | m/s | Mean ball speed over the 0.2 s before the frame |
| `cand_speed_after` | m/s | Mean ball speed over the 0.2 s after the frame |
| `cand_player_dist` | m | Smallest ball-to-player distance within ±0.2 s, ball height above 2 m included |
| `cand_ball_z` | m | Smoothed ball height at the frame |
| `cand_alive` | 0 / 1 | 1.0 if the ball is in play at the frame |
| `cand_rule` | 1 / 2 | 1 if the acceleration rule fired, 2 if only the direction rule did |

The `cand_` columns are diagnostics. The models never see them; they get the features built by
[`features.build_features`](features.md#build-features).

**How it works.** It splits the frames into periods ([`_period_slices`](#u-period-slices)), runs
[`_period_candidates`](#u-period-candidates) on each, converts the positions inside the period back to `frame_idx`, and
concatenates the results. The steps inside [`_period_candidates`](#u-period-candidates) are: smooth the ball track,
compute velocity before and after each frame, keep frames with a large change that are a local
peak, have a player within 2 m and the ball in play, and merge frames closer than 0.3 s.

A 4-second scene with three changes of the ball's movement:

- frame 20: player A kicks the resting ball; it rolls along x at 10 m/s;
- frame 45: one second later, at x = 10 m, player B deflects it by 90°;
- frame 70: the ball changes direction again, with the nearest player 8 m away.

```python
ball_xy = ball_path(100, {20: (10.0, 0.0), 45: (0.0, 8.0), 70: (-6.0, 0.0)})
players = {"A": ("home", (-0.5, 0.0)), "B": ("away", (10.3, 0.2))}
m = make_match(ball_xy, players)
print("ball position at frames 20, 45, 70:", ball_xy[20], ball_xy[45], ball_xy[70])

cand = find_candidates(m)
print(cand.round(2).iloc[:, :8].to_string(index=False))
print(cand.round(2).iloc[:, 8:].to_string(index=False))
```

Output:

```text
ball position at frames 20, 45, 70: [0. 0.] [10.  0.] [10.  8.]
match_id  period_id  frame_idx   t  cand_accel  cand_dv  cand_dir_change_deg  cand_speed_before
    DEMO          1         20 0.8       43.33     8.67                 0.00               0.67
    DEMO          1         45 1.8       55.49    11.10                81.63               9.35
 cand_speed_after  cand_player_dist  cand_ball_z  cand_alive  cand_rule
             9.33              0.50          0.0         1.0          1
             7.50              0.32          0.0         1.0          1
```

Two candidates, at frames 20 and 45. The kick takes the ball from about 0 to about 10 m/s
(`cand_dv` 8.67 m/s; the smoothing spreads a little of the kick into the neighbouring frames,
hence 0.67 and 9.33 instead of 0 and 10). The ball does not turn, so `cand_dir_change_deg` is 0.
The deflection turns the ball by about 90° (measured 82°). The turn at frame 70 is as sharp, but
the nearest player is almost 8 m away, so it is not a touch.

Three variations of the same scene show the other conditions:

```python
high = np.zeros(100)
high[35:56] = 6.0                                   # the ball is 6 m up around frame 45
print("ball 6 m high at the deflection  ->", find_candidates(make_match(ball_xy, players, z=high))
      ["frame_idx"].tolist())

dead = np.ones(100, dtype=bool)
dead[:40] = False                                   # play is stopped until frame 39
print("ball out of play for frames 0-39 ->", find_candidates(make_match(ball_xy, players, alive=dead))
      ["frame_idx"].tolist())

strict = CandidateConfig(max_player_dist_m=0.4)     # A stands 0.5 m from the ball, B 0.36 m
print("player must be within 0.4 m      ->", find_candidates(m, strict)["frame_idx"].tolist())
```

Output:

```text
ball 6 m high at the deflection  -> [20]
ball out of play for frames 0-39 -> [45]
player must be within 0.4 m      -> [45]
```

A ball 6 m in the air is 4 m above what a player can reach, so the deflection at frame 45 is
dropped. A kick at frame 20 with play stopped until frame 39 is dropped as well: the nearest
in-play frame is 20 frames away and the margin is 10. With a 0.4 m limit only B is close enough.

On the real match `J03WPY` (a full 2. Bundesliga game, 146,211 frames):

```python
from tracking_events.data import load_match

real = load_match("J03WPY")
cand = find_candidates(real)
print(f"{len(cand)} candidates in {real.n_frames} frames "
      f"({real.n_frames / FPS / 60:.0f} min): one per {real.n_frames / len(cand) / FPS:.1f} s on average")
print("by rule:", cand["cand_rule"].value_counts().to_dict(), " per period:",
      cand["period_id"].value_counts().sort_index().to_dict())
cols = ["frame_idx", "t", "cand_accel", "cand_dir_change_deg", "cand_speed_before",
        "cand_speed_after", "cand_player_dist", "cand_ball_z"]
short = cand[cols].rename(columns=lambda c: c.replace("cand_", ""))     # shorter headers for printing
print(short.head(6).round(2).to_string(index=False))
gap = cand.groupby("period_id")["frame_idx"].diff().min()
print("smallest gap between two candidates:", int(gap), "frames")
```

Output:

```text
2340 candidates in 146211 frames (97 min): one per 2.5 s on average
by rule: {1: 2328, 2: 12}  per period: {1: 1320, 2: 1020}
 frame_idx     t  accel  dir_change_deg  speed_before  speed_after  player_dist  ball_z
        42  1.68  34.71           89.48          6.49         2.54         0.44    0.13
        85  3.40 100.27           34.61          2.35        21.94         0.86    0.26
       156  6.24  52.53           51.12         12.87        11.24         0.68    2.50
       253 10.12  20.78          108.99          3.66         1.11         0.18    0.11
       287 11.48  11.75           72.71          2.39         1.27         0.30    1.12
       299 11.96  63.88            8.21          3.93        16.65         0.55    1.45
smallest gap between two candidates: 9 frames
```

Almost every candidate comes from the acceleration rule; the direction rule alone adds a
handful. The second row (frame 85) is a long ball: the speed goes from 2 to 22 m/s. The third
(frame 156) is a touch at a height of 2.5 m, probably a header. No two
candidates are closer than 9 frames, which is the merge radius of 8 plus one.

**Used by:** [`build_dataset.build_match_table`](build_dataset.md#build-match-table) (builds the table of candidates, features and
labels for one match) and [`build_dataset.process_match`](build_dataset.md#process-match) (the same plus recall reports and a
sweep over thresholds).

**Locality.** A candidate depends only on tracking within 2 s (50 frames) of its frame. A test
scrambles everything further away and checks that the candidate's row stays identical. The
features rely on this: they are allowed to read 2 s either side of a candidate and no further.

---

<a id="tests"></a>

## Tests: `tests/test_candidates.py`

These tests run the detector on synthetic ball tracks whose touches are known: the ball moves in
straight lines at 10 m/s and changes velocity ("kinks") at chosen frames, with players placed at
or away from the kinks. They establish which situations give a candidate and which do not, that
the output table has the promised form, and that the detector reads neither labels nor anything
further than 2 s from a candidate.

- `path_from_velocities` — helper: integrates per-frame velocities (m/s) into ball positions, starting from a given point.
- `make_match` — helper: builds a [`MatchData`](schema.md#MatchData) with one period per ball track, ball on the ground and always in play, and by default two players standing far away.
- `player_at` — helper: player positions with player 0 standing at a given point for the whole match and player 1 far away.
- `kink_path` — helper: a 500-frame ball path with constant velocity that switches to new velocities at the given frames.
- `test_straight_line_no_candidate` — a ball rolling straight with a player running next to it all the time gives no candidate: closeness alone is not a touch.
- `test_kink_next_to_player_gives_one_candidate` — a 90° turn with a player 0.3 m away gives exactly one candidate within 2 frames of the turn, with a direction change between 60° and 120°.
- `test_kink_without_player_gives_none` — the same turn with the nearest player 14 m away gives no candidate.
- `test_kicked_from_rest` — a resting ball that starts to move at 12 m/s next to a player gives one candidate within 2 frames of the kick.
- `test_two_kinks_0p2s_apart_merge` — two turns 5 frames (0.2 s) apart give one candidate, not two.
- `test_two_kinks_1s_apart_stay_separate` — two turns 25 frames (1 s) apart give two candidates.
- `test_no_candidate_across_period_boundary` — when period 1 ends with the ball moving one way and period 2 starts elsewhere moving another way, the jump between the halves is not a candidate, even with players standing at both spots.
- `test_output_columns_and_order` — the result starts with the four key columns, all others begin with `cand_`, rows are sorted by unique `frame_idx` with a fresh index, both periods appear, and `t` is the time within the period.
- `_three_kink_match` — helper: one period with three 90° turns at frames 100, 250 and 400, each with its own player standing at the turn; events and the possession flag can be set.
- `test_label_free` — adding events to the match and flipping the possession flag leaves the candidate table identical, so the detector reads neither.
- `test_locality_two_seconds` — scrambling ball, in-play flag and players at every frame more than 2 s from a candidate leaves that candidate's row exactly unchanged.
- `test_deterministic_and_config_thresholds` — two runs give identical tables, and impossible thresholds (acceleration 1e6, direction change 181°) give no candidates.
- `test_missing_ball_positions_do_not_crash` — with the ball untracked for 21 frames around the middle turn, no candidate is reported near the gap, and the two other turns are still found once each.
- `test_real_match_budget` — on the real match `J03WPY` the detector returns between 1,000 and 5,000 candidates with unique frames (skipped if the match is not cached).
