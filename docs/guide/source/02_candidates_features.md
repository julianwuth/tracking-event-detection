# MODULE src/tracking_events/candidates.py

This module finds **candidates**: frames of the tracking data where the ball's movement changes
abruptly while a player is close enough to have caused it. Each candidate is a possible ball
touch (a pass, a shot, a tackle, a deflection). Everything later in the pipeline works on these
frames only: `features.build_features` describes each candidate with numbers, `labels` attaches
the true event class, and the models classify the candidates. The detector uses physics rules on
the tracking alone. It never reads the event feed (the labels) and never reads the possession
flag `ball_owning_team`, which a human operator annotates.

The tracking has 25 frames per second (`FPS = 25`), so one frame lasts 0.04 s. Positions are in
metres with the origin at the pitch centre. A match has two periods (halves) and nothing is
computed across a period boundary.

The call order for one match:

1. `find_candidates` (public entry point) cuts the frames into periods with `_period_slices` and
   calls `_period_candidates` for each period.
2. `_period_candidates` calls `_period_kinematics`, which fills gaps in the ball track
   (`_ffill_bfill`), pads the period ends (`_extrapolate`), smooths (`_moving_average`) and
   computes the ball's velocity before and after every frame and the acceleration between the two.
3. `_period_candidates` then measures the distance to the nearest player (`_min_player_dist`),
   decides which frames *qualify* as a touch, and thins out neighbouring frames with
   `_bounded_nms` so that one touch gives one candidate.
4. `ball_kinematics` is a separate diagnostic entry point that returns the per-frame kinematics
   of step 2 for a whole match.

All thresholds live in `CandidateConfig`; `_frames` converts its durations into frame counts.
The module constant `CANDIDATE_COLUMNS` is the column list of the result: the four key columns
`match_id`, `period_id`, `frame_idx`, `t`, followed by nine diagnostic columns that start with
`cand_` (explained under `find_candidates`). On a real match the detector returns about 2,300
candidates out of about 146,000 frames.

## SETUP

The examples build small synthetic matches with two helpers. `ball_path` makes a ball track from
a start position and a list of touches. `make_match` wraps a ball track and some players into a
`MatchData`, the container that every function of the repository takes (a `frames` table with
one row per frame, and `player_xy`, an array of shape `(n_frames, n_players, 2)`).

```python run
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

## ENTRY CandidateConfig
line: 67
kind: class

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
| `nms_rounds` | 3 | Number of passes of the merging step (see `_bounded_nms`) |

The defaults were tuned so that few real touches are missed (high recall). A frame that is not a
touch costs little, because the classifier can still label it "no event" later.

```python run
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

**Used by:** `find_candidates` and `ball_kinematics` (both fall back to `CandidateConfig()` when
no config is passed), and through them `build_dataset.build_match_table` and
`build_dataset.process_match`. `process_match` also makes modified copies with `replace` to
report how the number of candidates reacts to each threshold.

## ENTRY _frames
line: 84
kind: function

Converts a duration in seconds into a whole number of tracking frames. The tracking runs at
25 frames per second (`FPS = 25`), so one frame lasts 0.04 s. The result is rounded to the
nearest frame and is never negative.

```python run
for seconds in [0.12, 0.2, 0.08, 0.4, 0.3, 0.01, -1.0]:
    print(f"_frames({seconds:>5}) -> {_frames(seconds)}")
```

0.12 s is exactly 3 frames. 0.3 s is 7.5 frames, which Python's `round` turns into 8 (halves go
to the even neighbour). 0.01 s is a quarter of a frame and becomes 0. A negative duration gives 0.

**Used by:** `_period_kinematics` (smoothing and velocity windows) and `_period_candidates`
(player window, in-play margin, peak radius, merge radius).

## ENTRY _moving_average
line: 88
kind: function

Smooths a series by replacing every value with the mean of the `w` values centred on it. The
tracking positions jitter by a few centimetres from frame to frame, and velocities computed from
unsmoothed positions would turn that jitter into fake accelerations.

**Inputs** `a`: an array whose first axis is time (one row per frame; any number of columns).
`w`: the window length in frames.

**Returns** an array of the same shape. For `w <= 1` the input is returned unchanged.

**How it works.** The window covers `(w - 1) // 2` frames before and `w // 2` frames after the
frame. At the two ends of the series the missing neighbours are replaced by copies of the first
or last row, so the output has as many rows as the input.

```python run
a = np.array([0.0, 0.0, 0.0, 3.0, 3.0, 9.0, 3.0, 3.0])
print("input        :", a)
print("w = 3        :", _moving_average(a, 3))
print("w = 1 (no-op):", _moving_average(a, 1))

xy = np.column_stack([a, 10 * a])           # two columns are smoothed independently
print("two columns, w = 3, first four rows:")
print(_moving_average(xy, 3)[:4])
```

With `w = 3`, the step from 0 to 3 is spread over frames 2 to 4 (`(0 + 0 + 3) / 3 = 1`, then
`(0 + 3 + 3) / 3 = 2`). The outlier 9 at frame 5 becomes `(3 + 9 + 3) / 3 = 5` and leaks into
both neighbours. The first value is the mean of `[0, 0, 0]`, where the first 0 is the repeated
edge value.

**Used by:** `_period_kinematics`, with `w = 3` frames (0.12 s), on the ball's x, y and z.

## ENTRY _extrapolate
line: 98
kind: function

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

```python run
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

At the start the ball moves 0.4 m per frame in x, so the two added rows are at -0.8 and -0.4.
At the end the mean step over the last three frames is `(1.2 - 0.4) / 3 = 0.27` m, so the tail
continues to 1.47 and 1.73. The height is repeated (1.0 at the head, 1.8 at the tail) even though
it was rising.

**Used by:** `_period_kinematics`, with `pad = 7` frames for the default config.

## ENTRY _min_player_dist
line: 116
kind: function

For every frame, the distance in metres from the ball to the closest player, measured on the
ground (x and y only). A ball can only have been touched if somebody was near it.

**Inputs** `ball_xy`: `(n_frames, 2)`. `player_xy`: `(n_frames, n_players, 2)`, with `NaN` for a
player who is not on the pitch at that frame (a substitute on the bench). `chunk`: how many
frames are processed at once; it only limits memory use and does not change the result.

**Returns** an array of `n_frames` distances. Players with `NaN` positions are ignored. A frame
with no player at all gets `inf`.

```python run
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

Frame 1: the only player left is at (3, 4) and the ball at (1, 0), which is
`sqrt(2² + 4²) = 4.47` m. Frame 3 has no player, so the distance is infinite and the frame can
never qualify as a touch.

**Used by:** `_period_candidates`, which afterwards adds the ball's height to this distance.

## ENTRY _period_kinematics
line: 130
kind: function

Computes, for every frame of one period, how the ball was moving just before the frame, how it
moves just after, and how different the two are. A touch shows up as a large difference: the
velocity changes within a few frames. This is the measurement on which the whole detector rests.

**Inputs** `ball`: array `(n, 3)` with the ball's x, y, z in metres for the frames of one period,
`NaN` where the ball was not tracked. `cfg`: a `CandidateConfig` (only `smooth_window_s` and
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

1. Frames without a ball position are filled from the nearest valid frame (`_ffill_bfill`).
2. The track is extended by `pad = w // 2 + k + 1 = 7` frames at each end by straight-line
   continuation (`_extrapolate`), then smoothed with a 3-frame moving average
   (`_moving_average`).
3. `v_before[f] = (p[f] - p[f-5]) / 0.2` and `v_after[f] = (p[f+5] - p[f]) / 0.2`, using the
   smoothed x and y only. Height is left out so that gravity acting on a ball in flight does not
   count as a touch.
4. `dv`, `accel` and the angle follow from the two velocities.
5. `ok[f]` is `True` only if the ball was tracked at every frame from `f - 6` to `f + 6`, the
   frames these numbers depend on.

The example is a ball that lies still at x = 0 and is kicked at frame 12. From then on it moves
at 10 m/s, which is 0.4 m per frame.

```python run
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

```python run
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

A second example shows a change of direction and the `ok` flag. The ball moves at 10 m/s along
x and is turned by 90° at frame 12. The tracking lost the ball at frames 20 and 21.

```python run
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

At frame 12 the acceleration peaks although the speed is the same before and after: the velocity
changed its direction. The measured angle is 82°, a little under the true 90°, because the
smoothing rounds the corner. The gap at frames 20 and 21 was filled with the position of frame 19,
which makes the ball appear to stop and jump: an acceleration appears around frame 20 that no
player caused. `ok` is `False` from frame 14 to frame 27 (6 frames either side of the gap), and
the detector discards those frames.

**Used by:** `_period_candidates` (the detector) and `ball_kinematics` (the diagnostic table).

**Watch out:** the function expects the frames of exactly one period. If two periods were passed
together, the jump of the ball between the end of one half and the kick-off of the next would
look like an enormous touch.

## ENTRY ball_kinematics
line: 196
kind: function

Returns the smoothed ball position and the touch kinematics for every frame of a match as one
table. It is the per-frame view of what the detector measures, useful for plotting or for
checking why a frame did or did not become a candidate. The work is done by `_period_kinematics`,
called once per period so that nothing is computed across the half-time break.

**Inputs** `match`: a `MatchData`. `config`: a `CandidateConfig`, default settings if omitted.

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

```python run
p1 = ball_path(20, {10: (10.0, 0.0)})
p2 = ball_path(20, {}, v0=(0.0, -8.0), start=(30.0, 20.0))
m = make_match(np.vstack([p1, p2]), {"A": ("home", (-0.5, 0.0))}, period=[1] * 20 + [2] * 20)

kin = ball_kinematics(m)
print("columns:", ", ".join(kin.columns))
print(kin.drop(columns="z").iloc[[8, 10, 12, 18, 19, 20, 21, 30]].round(2).to_string(index=False))
```

Frame 10 shows the kick (`accel` 43.3 m/s²). Frames 19 and 20 are the last frame of period 1 and
the first of period 2. The ball jumps by 30 m between them, yet `accel` is 0 on both sides,
because each period is processed on its own.

On the real match `J03WPY`, around a long pass that the detector places at frame 85:

```python run
from tracking_events.data import load_match

real = load_match("J03WPY")
kin = ball_kinematics(real)
print("rows:", len(kin), "= frames in the match:", real.n_frames)
print(kin.iloc[79:92].round(2).to_string(index=False))
```

The ball rolls at about 2 m/s and is then struck: `speed_after` climbs to 22 m/s and `accel`
peaks at 100 m/s² at frame 85. `z` starts to rise after the kick, so the ball was lifted.

**Used by:** nothing else in the repository. It is a diagnostic helper; the label code has its
own kinematics and a test (`tests/test_labels.py`) asserts that it does not call this function.

## ENTRY _period_slices
line: 228
kind: function

Finds where each period (half) starts and ends in the frames table, so that the detector can
process the periods one at a time.

**Inputs** `period`: the `period_id` of every frame, in frame order.

**Returns** a list of `(start, stop)` row ranges, one per period in order of first appearance.
`stop` is exclusive, so `ball[start:stop]` selects the period.

```python run
period = np.array([1, 1, 1, 1, 2, 2, 2])
print("period ids:", period)
print("slices    :", _period_slices(period))

try:
    _period_slices(np.array([1, 1, 2, 2, 1]))
except ValueError as e:
    print("interleaved periods ->", "ValueError:", e)
```

Period 1 is rows 0 to 3 and period 2 is rows 4 to 6. If the frames of a period are not one
unbroken block, the function raises, because a row range could then not describe the period.

**Used by:** `find_candidates` and `ball_kinematics`.

## ENTRY _period_candidates
line: 240
kind: function

The detector itself, for the frames of one period. It decides for every frame whether it looks
like a ball touch, then keeps one frame per touch. A frame looks like a touch when the ball's
velocity changes sharply and a player is close enough to have done it.

**Inputs**

- `ball`: `(n, 3)` ball x, y, z in metres.
- `alive`: `(n,)` bool, the in-play flag of the tracking feed (`False` while play is stopped).
- `player_xy`: `(n, n_players, 2)` player positions, `NaN` when not on the pitch.
- `cfg`: a `CandidateConfig`.

**Returns** a dict. `pos` holds the row numbers of the candidates, counted from the start of the
period. The other keys are the nine `cand_` diagnostic columns, each with one value per
candidate (see the table under `find_candidates`).

**How it works.**

1. Kinematics: `_period_kinematics` gives `accel`, the direction change and the speeds for every
   frame.
2. Player distance: `_min_player_dist` gives the ground distance to the nearest player. Ball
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
5. Suppression: `_bounded_nms` keeps, among qualifying frames closer than 8 frames (0.3 s), the
   one with the highest `accel`.

The example has three sharp changes of direction. The ball rolls along x at 10 m/s. At frame 20
player A turns it by 90°, and seven frames later (0.28 s) player B plays it on along x at 14 m/s,
a quick one-two. At frame 52 the ball turns again, but the nearest player is more than 10 m away.

```python run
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

The ball changes course three times and one candidate comes out, at row 27. The next block rebuilds
the decision frame by frame to show why.

```python run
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

Frames 16 to 30 are all over the acceleration threshold, but only frames 20 and 27 are local
peaks: the two touches. Both have a player within 2 m, so both qualify. They are 7 frames apart,
closer than the merge radius of 8, so the suppression keeps one of them: frame 27, whose
acceleration (74.6 m/s²) is higher than that of frame 20 (61.3 m/s²). Frame 52 is as strong and
is a local peak, but `d_near` is 11 m, so it does not qualify. The first block reports
`cand_dir_change_deg = 81°` for the true 90° turn; the smoothing rounds the corner a little.

**Used by:** `find_candidates`, once per period.

**Watch out:** the local-peak test and the suppression both use `accel`, also for frames that
qualify through the direction rule only. `cand_player_dist` is `d_near` (the minimum over ±5
frames, height included), which can be smaller than the distance at the candidate frame itself.

## ENTRY _ffill_bfill
line: 295
kind: function

Repairs frames in which the ball was not tracked, so that smoothing and velocities can be
computed without `NaN` spreading through the windows. A missing frame takes the position of the
last tracked frame before it ("forward fill"). Missing frames at the very start take the first
tracked position ("backward fill").

**Inputs** `a`: `(n, 3)` ball x, y, z (or `(n, 2)`). A row counts as missing when x or y is not
finite. At least one row must be valid.

**Returns** a new float array of the same shape; the input is not modified. A missing height `z`
in an otherwise valid row is set to 0 (ground level).

```python run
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

Row 0 has no earlier valid row and takes row 1. Rows 2 and 3 repeat row 1. Row 4 keeps its
position and gets height 0. Row 5 repeats the filled row 4.

**Used by:** `_period_kinematics`, which remembers which frames were missing and marks the frames
around them with `ok = False`, so a filled position never produces a candidate.

**Watch out:** the function fails with an `IndexError` if no row is valid.
`_period_kinematics` handles that case before calling it.

## ENTRY _bounded_nms
line: 313
kind: function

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

```python run
score = np.array([0, 3, 9, 4, 0, 0, 5, 6, 0, 0, 0, 2], dtype=float)
mask = score > 0
print("frame :", np.arange(score.size))
print("score :", score.astype(int))
print("kept, radius 2, 1 round:", _bounded_nms(score, mask, radius=2, rounds=1))
```

Frame 2 (score 9) beats frames 1 and 3. Frame 7 (score 6) beats frame 6. Frame 11 has no rival
within 2 frames.

A descending chain shows what the rounds do:

```python run
score = np.array([9, 0, 0, 8, 0, 0, 7, 0, 0, 6], dtype=float)
mask = score > 0
print("frame :", np.arange(score.size))
print("score :", score.astype(int))
for rounds in (1, 2, 3):
    print(f"kept, radius 3, {rounds} round(s):", _bounded_nms(score, mask, radius=3, rounds=rounds))

tie = np.array([5, 5, 5], dtype=float)
print("three equal scores, radius 1:", _bounded_nms(tie, tie > 0, radius=1, rounds=3))
```

In round 1 only frame 0 is accepted: frame 3 loses to frame 0, frame 6 loses to frame 3, frame 9
loses to frame 6. Accepting frame 0 deactivates frames 0 to 3. In round 2 frame 6 no longer has
a better active neighbour and is accepted, which deactivates frames 3 to 9. With one round the
result is `[0]`, with two or more it is `[0, 6]`. In the tie, the earliest frame wins and blocks
its neighbour; frame 2 is then free and is accepted in the second round.

**Used by:** `_period_candidates`, with `radius = 8` frames (0.3 s) and `rounds = 3`.

## ENTRY find_candidates
line: 345
kind: function

The public entry point of the module: takes one match and returns the table of candidate
ball-touch frames. A *candidate* is a frame where the ball's velocity changes abruptly while a
player is within reach. The function reads only the tracking: ball x, y, z, the in-play flag
`ball_alive` and the player positions. The event feed and the possession flag are never read, so
the same detector could run on a match that has no event data at all.

**Inputs** `match`: a `MatchData`. `config`: a `CandidateConfig`; the defaults are used if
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
`features.build_features`.

**How it works.** It splits the frames into periods (`_period_slices`), runs
`_period_candidates` on each, converts the positions inside the period back to `frame_idx`, and
concatenates the results. The steps inside `_period_candidates` are: smooth the ball track,
compute velocity before and after each frame, keep frames with a large change that are a local
peak, have a player within 2 m and the ball in play, and merge frames closer than 0.3 s.

A 4-second scene with three changes of the ball's movement:

- frame 20: player A kicks the resting ball; it rolls along x at 10 m/s;
- frame 45: one second later, at x = 10 m, player B deflects it by 90°;
- frame 70: the ball changes direction again, with the nearest player 8 m away.

```python run
ball_xy = ball_path(100, {20: (10.0, 0.0), 45: (0.0, 8.0), 70: (-6.0, 0.0)})
players = {"A": ("home", (-0.5, 0.0)), "B": ("away", (10.3, 0.2))}
m = make_match(ball_xy, players)
print("ball position at frames 20, 45, 70:", ball_xy[20], ball_xy[45], ball_xy[70])

cand = find_candidates(m)
print(cand.round(2).iloc[:, :8].to_string(index=False))
print(cand.round(2).iloc[:, 8:].to_string(index=False))
```

Two candidates, at frames 20 and 45. The kick takes the ball from about 0 to about 10 m/s
(`cand_dv` 8.67 m/s; the smoothing spreads a little of the kick into the neighbouring frames,
hence 0.67 and 9.33 instead of 0 and 10). The ball does not turn, so `cand_dir_change_deg` is 0.
The deflection turns the ball by about 90° (measured 82°). The turn at frame 70 is as sharp, but
the nearest player is almost 8 m away, so it is not a touch.

Three variations of the same scene show the other conditions:

```python run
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

A ball 6 m in the air is 4 m above what a player can reach, so the deflection at frame 45 is
dropped. A kick at frame 20 with play stopped until frame 39 is dropped as well: the nearest
in-play frame is 20 frames away and the margin is 10. With a 0.4 m limit only B is close enough.

On the real match `J03WPY` (a full 2. Bundesliga game, 146,211 frames):

```python run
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

Almost every candidate comes from the acceleration rule; the direction rule alone adds a
handful. The second row (frame 85) is a long ball: the speed goes from 2 to 22 m/s. The third
(frame 156) is a touch at a height of 2.5 m, probably a header. No two
candidates are closer than 9 frames, which is the merge radius of 8 plus one.

**Used by:** `build_dataset.build_match_table` (builds the table of candidates, features and
labels for one match) and `build_dataset.process_match` (the same plus recall reports and a
sweep over thresholds).

**Locality.** A candidate depends only on tracking within 2 s (50 frames) of its frame. A test
scrambles everything further away and checks that the candidate's row stays identical. The
features rely on this: they are allowed to read 2 s either side of a candidate and no further.

# MODULE src/tracking_events/features.py

This module turns every candidate (a frame where the ball was probably touched, found by
`candidates.find_candidates`) into a row of 33 numbers, the **features**. The models (XGBoost,
TabPFN and the rule baseline) see nothing but these numbers when they decide whether a candidate
is a pass, a shot, another ball contact or no event. The features describe how the ball moved
before and after the frame, who was near it, where the goal is, and what happened to the ball in
the next two seconds.

The features use the tracking only. The event feed, the operator-annotated possession flag
`ball_owning_team`, the clock `t`, the match id and the player identities are never read.

**The window.** A feature may only look at tracking from 2 s before to 2 s after its candidate
and never into the other half of the match. The code enforces this by construction: for each
candidate it builds the list of the 101 frame rows `r - 50 .. r + 50` (`OFFSETS`, with
`BACK = 50` and `FWD = 50` frames at 25 frames per second), and all tracking is read through
that list. Rows that would fall outside the candidate's period are replaced by the first or last
row of the period, so near a period edge the ball appears frozen there.

**Attacking direction.** The home team attacks towards +x in the stored coordinates. For
features about the goal, the coordinates are mirrored when the player nearest to the ball is on
the away team, so "towards the goal" means the same for both teams.

**Caps.** When play restarts, the tracking feed moves the ball to its new position within one
frame, which reads as a speed of hundreds of m/s. Reported ball speeds are therefore limited to
`BALL_SPEED_CAP_MPS = 45`, the nearest player's speed to `PLAYER_SPEED_CAP_MPS = 12` and the ball
acceleration to `BALL_ACCEL_CAP_MPS2 = 500`.

Call order:

1. `build_features` (public) finds the frame row of each candidate with `_candidate_rows` and
   the limits of its period with `_period_bounds`, then builds the window index.
2. `_features_block` computes all features for up to `CHUNK = 1024` candidates at a time. It
   uses `_c` (offset to window column), `_fill_nan_rows` (gaps in the ball track), `_angle_deg`
   and three small nested helpers: `nearest_at`, `team_of`, `finite_dist`.

`FEATURE_DESCRIPTIONS` maps each feature name to a one-line description; `FEATURE_NAMES` is the
tuple of its keys and fixes the column order.

## SETUP

The examples use hand-built scenes: one period of `N = 200` frames (8 s) with the candidate at
frame `C = 100`, so the full ±2 s window fits. `scene` wraps a ball track and players into a
`MatchData`. `keys` makes the candidate table for chosen frames. `pass_scene` is the situation
used in most examples: a free kick played as a 10 m pass.

```python run
import numpy as np
import pandas as pd
from tracking_events.features import (
    BACK, FWD, OFFSETS, FEATURE_NAMES, FEATURE_DESCRIPTIONS, build_features,
    _c, _fill_nan_rows, _angle_deg, _period_bounds, _candidate_rows, _features_block,
)
from tracking_events.schema import EVENT_COLUMNS, FPS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)
N, C = 200, 100


def scene(ball_xy, players, period=None, z=None, alive=None):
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


def keys(match, frame_idx):
    """Candidate table (the four key columns) for the given frames of a match."""
    f = match.frames.iloc[list(frame_idx)]
    return pd.DataFrame({"match_id": match.match_id, "period_id": f["period_id"].to_numpy(),
                         "frame_idx": f["frame_idx"].to_numpy(), "t": f["t"].to_numpy()})


def pass_scene(team="home"):
    """Free kick at frame C: the ball lies at (30, 0), is kicked along +x at 12.5 m/s
    (0.5 m per frame) and is stopped 20 frames later at (40, 0) by a teammate."""
    k = np.arange(N) - C                                  # frames since the kick
    flight = np.clip(k, 0, 20)
    ball = np.column_stack([30.0 + 0.5 * flight, np.zeros(N)])
    z = flight * (20 - flight) / 100.0                    # a low arc, 1 m high in the middle
    alive = (k < -30) | (k >= 0)                          # play is stopped for 1.2 s before the kick
    other = "away" if team == "home" else "home"
    run_up = np.column_stack([29.5 + 4.0 * np.minimum(k, 5) / FPS, np.zeros(N)])
    return scene(ball, {"A": (team, run_up),              # kicker: runs up at 4 m/s, 0.5 m behind the
                                                          # ball at the kick, stops 0.2 s after it
                        "B": (team, (40.5, 0.0)),         # receiver
                        "D": (other, (30.0, 4.0))},       # opponent 4 m to the side
                 z=z, alive=alive)
```

## ENTRY _c
line: 194
kind: function

Translates a time offset in frames, relative to the candidate, into a column number of the
*window*. The window of a candidate is the 101 tracking frames from 50 frames before it to 50
frames after it, stored as columns 0 to 100. Offset 0 (the candidate frame itself) is therefore
column `BACK = 50`.

```python run
print("BACK =", BACK, " FWD =", FWD, " window columns:", len(OFFSETS))
for k in (-50, -10, -2, 0, 2, 25, 50):
    print(f"offset {k:+3d} frames ({k / FPS:+.2f} s) -> column {_c(k)}")
```

**Used by:** `_features_block`, wherever a feature reads the window at a fixed offset, for
example `bx[:, _c(10)]` for the ball's x position 0.4 s after the candidate.

## ENTRY _fill_nan_rows
line: 204
kind: function

Fills gaps in each row of a 2-D array. In `_features_block` a row is the ball's x (or y, or z)
over the 101 frames of one candidate's window, and a `NaN` means the ball was not tracked at
that frame. Every `NaN` is replaced by the nearest earlier valid value of the same row. If there
is none (the gap is at the start of the row), the nearest later valid value is used. A row
without any valid value is set to `fill`.

**Inputs** `a`: array `(n_rows, width)`. `fill`: the value for rows that are entirely `NaN`.

**Returns** an array of the same shape without `NaN`. The input is not modified. If the input
has no `NaN`, the same array object is returned.

```python run
nan = np.nan
a = np.array([[nan, 1.0, nan, nan, 4.0, nan],
              [7.0, nan, 8.0, 9.0, nan, nan],
              [nan, nan, nan, nan, nan, nan]])
print("input:")
print(a)
print("filled (fill=0.0):")
print(_fill_nan_rows(a, 0.0))
```

Row 0: the leading gap takes the next valid value (1), the gaps after it repeat the last valid
value (1, then 4). Row 2 has nothing to copy from and becomes 0, which for ball coordinates
means the pitch centre on the ground. Rows never borrow from each other.

**Used by:** `_features_block`, on the gathered ball x, y and z windows. The cached matches
contain no `NaN` ball positions, so on real data this is a safety net.

## ENTRY _angle_deg
line: 223
kind: function

The angle in degrees between two 2-D vectors `(ux, uy)` and `(vx, vy)`, between 0 (same
direction) and 180 (opposite). It does not matter which vector comes first or whether the turn
is to the left or the right. All four arguments are arrays, and the result has one angle per
element.

**How it works.** The angle is `atan2(|cross product|, dot product)`. If either vector has
length zero, there is no direction and the result is defined as exactly 0.

```python run
ux = np.array([1.0, 1.0, 1.0, 3.0, 0.0, 2.0])
uy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
vx = np.array([0.0, 1.0, -1.0, 3.0, -3.0, 0.0])
vy = np.array([1.0, 1.0, 0.0, -3.0, -4.0, 0.0])
ang = _angle_deg(ux, uy, vx, vy)
for i in range(len(ux)):
    print(f"u = ({ux[i]:4.1f}, {uy[i]:4.1f})   v = ({vx[i]:4.1f}, {vy[i]:4.1f})   angle = {ang[i]:6.1f}")

cross, dot = ux * vy - uy * vx, ux * vx + uy * vy
print("same formula without the zero-length guard:", np.degrees(np.arctan2(np.abs(cross), dot)))
print("dot product of the fifth pair:", dot[4])
```

The first four pairs give 90, 45, 180 and 45 degrees. The last two contain a zero vector and give
0. The last two lines show why the guard is written out. Multiplying 0 by a negative number
gives "negative zero" in floating point, and `atan2(0, -0.0)` is 180°. Without the guard the
fifth pair would come out as 180° and the sixth as 0°: a ball that stands still before a kick
would get a direction change of 0° or 180° depending on which way it is kicked.

**Used by:** `_features_block` for `ball_direction_change_deg` (velocity before against velocity
after), `ball_heading_to_goal_deg` (velocity after against the direction to the goal) and
`goal_angle_deg` (the two lines from the ball to the goal posts).

## ENTRY _period_bounds
line: 236
kind: function

For every frame row of a match, the first and the last row of the period (half) that the frame
belongs to. `build_features` needs these to keep a candidate's window inside its own period.

**Inputs** `period_id`: the period of every frame, in frame order.

**Returns** two integer arrays of the same length: `lo[r]` is the first row and `hi[r]` the last
row (inclusive) of the period of row `r`.

```python run
period_id = np.array([1, 1, 1, 1, 2, 2, 2])
lo, hi = _period_bounds(period_id)
print("row      :", np.arange(7))
print("period_id:", period_id)
print("lo       :", lo)
print("hi       :", hi)

r = 5                                             # a candidate at row 5, window of +-3 rows
wanted = r + np.arange(-3, 4)
print("rows wanted :", wanted)
print("rows clamped:", np.clip(wanted, lo[r], hi[r]))
```

Row 5 is in period 2, which spans rows 4 to 6. A window of ±3 rows around it would reach back to
row 2 in period 1 and forward to row 8, which does not exist. Clamping to `[lo, hi]` repeats
row 4 and row 6 instead. `build_features` does the same with ±50 rows.

**Used by:** `build_features`.

**Watch out:** a period is taken to be an unbroken run of equal `period_id` values. The function
does not check this. If the ids were interleaved, each run would be treated as its own period.

## ENTRY _candidate_rows
line: 247
kind: function

Looks up, for every candidate, which row of `match.frames` it sits on, and refuses candidates
that do not belong to this match. Mixing up matches or periods would silently give features of
the wrong moment, so the function checks first.

**Inputs** `match`: a `MatchData`. `candidates`: a DataFrame with at least `frame_idx` and
`period_id`; `match_id` is checked if present. The column `t` is not read.

**Returns** an integer array with one frame row per candidate, in the order of the candidates.

**How it works.** The row is `frame_idx` minus the `frame_idx` of the first frame. A
`ValueError` is raised if

- `frame_idx` or `period_id` is missing from the candidates;
- the candidates carry a `match_id` different from `match.match_id`;
- a `frame_idx` lies before the first or after the last frame;
- `match.frames["frame_idx"]` does not count up one by one (the subtraction would then be wrong);
- a candidate's `period_id` differs from the period of its frame.

```python run
m = pass_scene()
cand = keys(m, [100, 120, 7])
print(cand.to_string(index=False))
print("rows:", _candidate_rows(m, cand))

bad_inputs = {
    "wrong match_id": cand.assign(match_id="OTHER"),
    "wrong period_id": cand.assign(period_id=2),
    "frame 999 of 200": cand.assign(frame_idx=999),
    "no period_id column": cand.drop(columns="period_id"),
}
for label, bad in bad_inputs.items():
    try:
        _candidate_rows(m, bad)
    except ValueError as e:
        print(f"{label:20s}-> ValueError: {e}")
```

In this scene `frame_idx` starts at 0, so each row equals its `frame_idx`. The order of the
candidates is kept (100, 120, 7); they need not be sorted.

**Used by:** `build_features`, as its first step.

## ENTRY _features_block
line: 276
kind: function

Computes all 33 features for a block of candidates at once. This is where every feature is
defined. `build_features` prepares the inputs and calls it for at most 1,024 candidates at a
time to limit memory.

**Inputs**

- `idx`: integer array `(n, 101)`. Row `i` lists the frame rows of the window of candidate `i`,
  from 50 frames before to 50 frames after, already clamped to the candidate's period.
- `ball_x`, `ball_y`, `ball_z`, `alive`: the per-frame columns of the whole match.
- `player_xy`: `(n_frames, n_players, 2)`, `NaN` for players not on the pitch.
- `is_home_player`: bool per player.
- `half_length`: half the pitch length (52.5 m), the x coordinate of the goal line.

**Returns** a dict with one array of length `n` per feature name. The meaning of every feature
is in the table under `build_features`.

**How it works.**

1. **Gather.** `ball_x[idx]` and the other columns give arrays of shape `(n, 101)`; `player_xy[idx]`
   gives `(n, 101, n_players, 2)`. These are the only reads of tracking, so nothing outside the
   window can influence a feature. Gaps in the ball track are filled with `_fill_nan_rows`.
2. **Nearest player.** The distance from the ball to every player at every window frame is
   computed once. The nested helper `nearest_at(0)` gives the player nearest to the ball at the
   candidate frame; `team_of` gives that player's team. If the team is away, x and y are
   multiplied by -1, so that the attacked goal is always at `(+52.5, 0)`.
3. **Ball movement.** Velocities are *chords*: the straight line between two window frames
   divided by the time between them. Before: from offset -10 to -2 (0.32 s). After: from +2 to
   +10. The two frames either side of the candidate are skipped because the touch itself happens
   there. The acceleration is the second difference `p[c+3] - 2 p[c] + p[c-3]` divided by
   `(0.12 s)²`, maximised over centres `c = -6 .. +6`. The peak speed after is the longest
   3-frame chord that starts between offset 0 and +22.
4. **Players around the ball** at the candidate frame: distances, counts within 3 m and 5 m, and
   the speed of the nearest player from his positions at offsets -2 and +2.
5. **Goal geometry** in the mirrored coordinates: distance and opening angle of the goal, the
   part of the after-velocity that points at the goal, and the angle between the two.
6. **Outcome.** `nearest_at(25)` and `nearest_at(50)` tell who is nearest 1 s and 2 s later. The
   "next other touch" is the first frame from offset +3 to +50 at which a player other than the
   nearest one is within 1.5 m of the ball while the ball is at most 2.5 m high.
7. **Caps.** Speeds and the acceleration are clipped to the caps on output. Angles and directions
   are computed from the unclipped vectors.

The example runs the function on the kick of `pass_scene` (frame 100) and on the frame where the
receiver stops the ball (frame 120). The inputs are prepared the way `build_features` does it.

```python run
m = pass_scene()
fr = m.frames
ball_x, ball_y, ball_z = (fr[c].to_numpy(dtype=float) for c in ("ball_x", "ball_y", "ball_z"))
alive = fr["ball_alive"].to_numpy(dtype=bool)
is_home = m.player_team == "home"

rows = np.array([100, 120])
lo, hi = _period_bounds(fr["period_id"].to_numpy())
idx = np.clip(rows[:, None] + OFFSETS[None, :], lo[rows][:, None], hi[rows][:, None])
print("idx shape:", idx.shape, " first row:", idx[0, :3], "...", idx[0, -3:])

feats = _features_block(idx, ball_x, ball_y, ball_z, alive, m.player_xy, is_home, 52.5)
print("number of features:", len(feats))
show = ["ball_speed_before", "ball_speed_after", "ball_accel_peak", "nearest_player_dist",
        "nearest_player_speed", "goal_dist", "same_player_nearest_1s", "next_other_touch_time_s"]
print(pd.DataFrame({k: feats[k].astype(float) for k in show}, index=["kick (100)", "stop (120)"]).T.round(2))
```

The same numbers for the kick, recomputed from the gathered window:

```python run
bx = ball_x[idx]                                    # (2, 101): ball x in each candidate's window
print("ball x at offsets -10, -2, 0, +2, +10:", bx[0, [_c(-10), _c(-2), _c(0), _c(2), _c(10)]])

dt = 1 / FPS
v_before = (bx[0, _c(-2)] - bx[0, _c(-10)]) / (8 * dt)
v_after = (bx[0, _c(10)] - bx[0, _c(2)]) / (8 * dt)
print(f"speed before = {v_before:.2f} m/s, speed after = (35 - 31) m / 0.32 s = {v_after:.2f} m/s")

second_diff = bx[0, _c(3)] - 2 * bx[0, _c(0)] + bx[0, _c(-3)]
print(f"second difference at the kick = {second_diff:.2f} m -> accel = {second_diff / (3 * dt) ** 2:.2f} m/s^2")

px = m.player_xy[idx][0, :, :, 0]                   # (101, 3): x of players A, B, D in the window
print("kicker A, x at offsets -2 and +2:", px[[_c(-2), _c(2)], 0],
      f"-> speed = {(px[_c(2), 0] - px[_c(-2), 0]) / (4 * dt):.2f} m/s")
print("goal distance = 52.5 - 30 =", 52.5 - bx[0, _c(0)])
print("ball x at offset +18:", bx[0, _c(18)], "-> 1.5 m from B at 40.5; time =", 18 * dt, "s")
```

The ball is still before the kick and covers 4 m between offsets +2 and +10, so the speed after
is 12.5 m/s. One second after the kick the nearest player is B, so `same_player_nearest_1s` is 0
for the kick. For the stop at frame 120 it is 1 (B is still at the ball), and nobody else comes
within 1.5 m in the following 2 s, so `next_other_touch_time_s` is the filler value 2.5.

**Used by:** `build_features`.

**Watch out:** if no player is on the pitch at the candidate frame, the nearest player's team
defaults to home, the distances become 100 m and the same-player and same-team flags are 0.

## ENTRY _features_block.nearest_at
line: 305
kind: nested

Answers "who is nearest to the ball `k` frames after the candidate?" for all candidates of the
block at once. It is defined inside `_features_block` and reads the distance array `dist` of
shape `(n_candidates, 101, n_players)` that the parent computed.

**Inputs** `k`: an offset in frames (0 = the candidate frame, 25 = one second later).

**Returns** three arrays of length `n_candidates`:

- `j`: the column of the nearest player in `player_xy`, or -1 if no player is on the pitch at
  that frame;
- `dmin`: that player's distance to the ball in metres (`inf` if nobody);
- `has`: `True` if there is a nearest player.

The parent calls it with `k = 0`, `25` and `50`. Comparing `j` at 0 with `j` at 25 gives the
feature `same_player_nearest_1s`.

A nested function cannot be imported, so the example rebuilds `dist` and copies the body.

```python run
m = pass_scene()                                    # players: 0 = A (kicker), 1 = B (receiver), 2 = D
lo, hi = _period_bounds(m.frames["period_id"].to_numpy())
rows = np.array([100, 120])                         # the kick, and the frame where B stops the ball
idx = np.clip(rows[:, None] + OFFSETS[None, :], lo[rows][:, None], hi[rows][:, None])
bx, by = m.frames["ball_x"].to_numpy()[idx], m.frames["ball_y"].to_numpy()[idx]
pxy = m.player_xy[idx].astype(float)
dist = np.hypot(pxy[..., 0] - bx[:, :, None], pxy[..., 1] - by[:, :, None])
dist = np.where(np.isnan(dist), np.inf, dist)       # (2 candidates, 101 frames, 3 players)
n, r = len(rows), np.arange(len(rows))


def nearest_at(k):                                  # copy of the nested function
    d = dist[:, _c(k), :]
    j = np.argmin(d, axis=1)
    dmin = d[r, j]
    has = np.isfinite(dmin)
    return np.where(has, j, -1), dmin, has


print("distances at offset 0 (rows: candidates, columns: players A, B, D):")
print(dist[:, _c(0), :])
for k in (0, 25, 50):
    j, dmin, has = nearest_at(k)
    print(f"offset {k:+3d}: nearest player {j}, distance {np.round(dmin, 2)}, has {has}")
```

At the kick (first candidate) player 0 is nearest at 0.5 m; one and two seconds later it is
player 1, the receiver. For the second candidate player 1 is nearest at all three offsets.

**Used by:** `_features_block` only.

**Watch out:** with equal distances the player with the lower column number wins. The original
also handles a match with zero players (it returns -1, `inf`, `False` for every candidate); the
copy above leaves that branch out.

## ENTRY _features_block.team_of
line: 314
kind: nested

Turns player column numbers, as returned by `nearest_at`, into "is this player on the home
team?". It is defined inside `_features_block` and reads the parent's `is_home_player` array (one
bool per player). Where the column number is -1 (no player on the pitch), the answer defaults to
`True`, so the attacking direction falls back to that of the home team.

```python run
is_home_player = np.array([True, True, False])      # players 0 and 1 are home, player 2 is away


def team_of(j):                                     # copy of the nested function
    return np.where(j >= 0, is_home_player[np.maximum(j, 0)], True)


j = np.array([0, 2, 1, -1])
print("nearest player column:", j)
print("is home              :", team_of(j))
```

Player 2 is away, so the second answer is `False`. The last candidate has no nearest player and
gets the default `True`.

**Used by:** `_features_block`, for the team of the nearest player at the candidate frame (which
sets the attacking direction and the feature `nearest_player_is_home`) and for the
`same_team_nearest_1s` / `_2s` comparisons.

**Watch out:** the default for "nobody on the pitch" is home. The same-team flags are still 0 in
that case, because the parent also requires that a nearest player exists.

## ENTRY _features_block.finite_dist
line: 319
kind: nested

Replaces an infinite distance by `NO_PLAYER_DIST_M = 100.0` metres. A distance is infinite when
there was no player to measure to (nobody on the pitch, or no opponent). The models need finite
numbers, and 100 m is longer than any real distance to the nearest player on a 105 m pitch, so
it reads as "very far".

```python run
NO_PLAYER_DIST_M = 100.0


def finite_dist(d):                                 # copy of the nested function
    return np.where(np.isfinite(d), d, NO_PLAYER_DIST_M)


print(finite_dist(np.array([0.5, 12.3, np.inf])))

empty = scene(np.zeros((N, 2)), {"A": ("home", (np.nan, np.nan))})     # nobody on the pitch
f = build_features(empty, keys(empty, [C])).iloc[0]
print(f[["nearest_player_dist", "nearest_opponent_dist", "nearest_player_dist_1s"]].to_string())
```

**Used by:** `_features_block`, for `nearest_player_dist`, `nearest_opponent_dist`,
`nearest_player_dist_1s` and `nearest_player_dist_2s`.

## ENTRY build_features
line: 449
kind: function

The public entry point of the module: takes a match and a table of candidates and returns one
row of 33 features per candidate. A *candidate* is a frame where the ball was probably touched
(found by `candidates.find_candidates`); the features describe that moment to the models.

**Inputs**

- `match`: a `MatchData`.
- `candidates`: a DataFrame with the key columns `match_id`, `period_id`, `frame_idx`, `t`. Only
  `frame_idx` is used to locate the frame; `period_id` and `match_id` are checked for consistency.
  Extra columns are ignored.

**Returns** a DataFrame with the same index and row order as `candidates` and exactly the columns
`FEATURE_NAMES`, all `float64` (flags are 0.0 or 1.0). Each row depends only on the tracking in
its own window, so the result for a candidate is the same whether it is computed alone or with
others, in any order.

**The features.** "Candidate" means the candidate frame; offsets are relative to it. The
"attacked goal" is the goal that the team of the nearest player attacks.

| Feature | Unit | Meaning |
| --- | --- | --- |
| `ball_speed_before` | m/s | Ball speed before the touch: distance between its positions 0.40 s and 0.08 s before the candidate, divided by 0.32 s. Capped at 45 |
| `ball_speed_after` | m/s | The same from 0.08 s to 0.40 s after the candidate. Capped at 45 |
| `ball_direction_change_deg` | degrees | Angle between the velocity before and after, 0 to 180. 0 if the ball is still on either side |
| `ball_accel_peak` | m/s² | Largest ball acceleration within ±0.24 s (second difference of the position with a 0.12 s step). Capped at 500 |
| `ball_speed_peak_after_1s` | m/s | Highest speed over any 0.12 s stretch in the first second after the candidate. Capped at 45 |
| `ball_z` | m | Ball height at the candidate |
| `ball_z_max_after_2s` | m | Greatest ball height from the candidate to 2 s later |
| `ball_x_attacking` | m | Position along the pitch as the nearest player's team sees it: +52.5 is the goal line they attack, -52.5 their own |
| `nearest_player_dist` | m | Ground distance from the ball to the closest player. 100 if nobody is on the pitch |
| `nearest_player_speed` | m/s | Speed of that player from 0.08 s before to 0.08 s after. Capped at 12 |
| `nearest_player_is_home` | 0 / 1 | 1 if that player is on the home team |
| `nearest_opponent_dist` | m | Distance from the ball to the closest player of the other team. 100 if there is none |
| `n_players_within_3m` | count | Players of both teams within 3 m of the ball |
| `n_opponents_within_5m` | count | Opponents of the nearest player within 5 m of the ball (pressure) |
| `goal_dist` | m | Distance from the ball to the centre of the attacked goal |
| `goal_angle_deg` | degrees | Angle between the lines from the ball to the two posts (the goal is 7.32 m wide). Large in front of goal, small from far away or from the side |
| `ball_speed_to_goal_after` | m/s | Part of the after-velocity that points at the attacked goal. Negative means away from it. Capped at ±45 |
| `ball_heading_to_goal_deg` | degrees | Angle between the after-velocity and the direction to the attacked goal: 0 straight at it, 180 straight away. 90 if the ball is still |
| `ball_alive` | 0 / 1 | 1 if the tracking feed marks the ball as in play at the candidate |
| `ball_alive_frac_before` | 0 to 1 | Share of the 50 frames (2 s) before the candidate with the ball in play |
| `ball_goes_dead_within_2s` | 0 / 1 | 1 if the ball is out of play at any of the 50 frames after the candidate |
| `same_player_nearest_1s` | 0 / 1 | 1 if the player nearest to the ball 1 s later is the same player (he kept the ball) |
| `same_team_nearest_1s` | 0 / 1 | 1 if the player nearest to the ball 1 s later is on the same team |
| `same_player_nearest_2s` | 0 / 1 | As above, 2 s later |
| `same_team_nearest_2s` | 0 / 1 | As above, 2 s later |
| `nearest_player_dist_1s` | m | Distance from the ball to its nearest player 1 s later |
| `nearest_player_dist_2s` | m | The same 2 s later |
| `ball_displacement_2s` | m | Straight-line distance between the ball's position at the candidate and 2 s later |
| `goal_dist_2s` | m | Distance from the ball to the attacked goal centre 2 s later |
| `goal_dist_min_after` | m | Smallest such distance at any frame from the candidate to 2 s later |
| `next_other_touch_time_s` | s | Time until a different player is first within 1.5 m of the ball (ball at most 2.5 m high), searched from 0.12 s to 2 s after. 2.5 if nobody is |
| `next_other_touch_teammate` | 0 / 1 | 1 if that next player is a teammate of the nearest player |
| `next_other_touch_opponent` | 0 / 1 | 1 if he is an opponent |

**How it works.**

1. `_candidate_rows` finds the frame row of each candidate and validates the input.
2. `_period_bounds` gives the first and last row of each frame's period.
3. For blocks of 1,024 candidates, the window index `row + (-50 .. +50)` is built and clamped to
   the period, and `_features_block` computes the features from it.
4. If any value is `NaN` or infinite, a `RuntimeError` names the offending features.

The first example is the free kick of `pass_scene` (see SETUP): the ball lies at (30, 0), kicker
A is 0.5 m behind it, opponent D is 4 m to the side, and play has been stopped for the last
1.2 s. At frame 100 the ball is kicked at 12.5 m/s towards teammate B, who stops it at (40, 0)
at frame 120. Three candidates are compared: the kick, B's stop, and the same kick with the teams
swapped (A and B play for the away team).

```python run
home, away = pass_scene("home"), pass_scene("away")
f_home = build_features(home, keys(home, [100, 120]))
f_away = build_features(away, keys(away, [100]))
print("shape:", f_home.shape, " dtypes:", set(f_home.dtypes.astype(str)))
table = pd.DataFrame({"kick": f_home.iloc[0], "stop by B": f_home.iloc[1], "kick, away team": f_away.iloc[0]})
print(table.round(2).to_string())
```

Numbers to check by hand in the column "kick":

- `ball_speed_after`: 0.08 s after the kick the ball is 1 m on, 0.40 s after it is 5 m on, so
  4 m / 0.32 s = 12.5 m/s. It flies straight at the goal: `ball_speed_to_goal_after` is 12.5 and
  `ball_heading_to_goal_deg` is 0.
- `goal_dist` = 52.5 - 30 = 22.5 m, and 2 s later 52.5 - 40 = 12.5 m. `goal_angle_deg` =
  2 · atan(3.66 / 22.5) = 18.5°.
- `nearest_player_dist` 0.5 m (A), `nearest_opponent_dist` 4 m (D). D is outside 3 m and inside
  5 m, so `n_players_within_3m` = 1 and `n_opponents_within_5m` = 1.
- `ball_alive_frac_before`: of the 50 frames before the kick, play was stopped in 30, so 20 / 50
  = 0.4.
- One second later the nearest player is B: a different player (`same_player_nearest_1s` = 0) of
  the same team (`same_team_nearest_1s` = 1). B is within 1.5 m once the ball has travelled 9 m,
  which takes 18 frames = 0.72 s (`next_other_touch_time_s`), and he is a teammate.

The column "stop by B" describes the other end of the pass: the ball arrives at 12.5 m/s and is
still afterwards, the same player is nearest 1 s and 2 s later, and nobody else touches the ball
(2.5 is the filler for "none"). In the column "kick, away team" the tracking is identical but the
kicker's team attacks the goal at x = -52.5. So `ball_x_attacking` is -30, the goal is 82.5 m
away, and the ball moves away from it at 12.5 m/s with a heading of 180°. Features that do not
involve the goal are unchanged.

The second example shows the period edge. The ball moves at 10 m/s through the last frame of
period 1; period 2 starts somewhere else.

```python run
x = 10.0 * (np.arange(2 * N) - (N - 1)) / FPS             # passes x = 0 at frame 199
ball = np.column_stack([x, np.zeros(2 * N)])
ball[N:] = (40.0, 30.0)                                   # period 2: the ball lies elsewhere
m = scene(ball, {"A": ("home", (0.0, 0.5))}, period=[1] * N + [2] * N)
f = build_features(m, keys(m, [100, 199, 200]))
f.index = ["frame 100 (mid period 1)", "frame 199 (last of period 1)", "frame 200 (first of period 2)"]
cols = ["ball_speed_before", "ball_speed_after", "ball_displacement_2s", "goal_dist_2s"]
print(f[cols].round(2).T.to_string())
```

At frame 100 the ball moves at 10 m/s on both sides and travels 20 m in 2 s. At frame 199 the
frames after the candidate are all copies of frame 199, so the ball seems to stop:
`ball_speed_after` and `ball_displacement_2s` are 0, and `goal_dist_2s` is the distance from
where the ball is now (x = 0). Nothing from period 2 leaks in. At frame 200 the frames before the
candidate are copies of frame 200. Within 2 s of a period edge, the
features on the clipped side describe this frozen frame and not what really happened.

On the real match `J03WPY`, for the candidates the detector finds:

```python run
from tracking_events.candidates import find_candidates
from tracking_events.data import load_match

real = load_match("J03WPY")
cand = find_candidates(real)
feats = build_features(real, cand[["match_id", "period_id", "frame_idx", "t"]])
print("candidates:", len(cand), " feature table:", feats.shape, " all finite:", bool(np.isfinite(feats).all().all()))
first = feats.head(3).T
first.columns = [f"frame {f}" for f in cand["frame_idx"].head(3)]
print(first.round(2).to_string())
```

Frame 85 is a long ball: it leaves at 23 m/s, rises to 8 m, and 2 s later it is 36 m away and
26 m closer to the attacked goal, with a teammate nearest to it. Frame
156 is a contested ball in the air (2.4 m high, three players within 3 m, an opponent on it
0.12 s later).

**Used by:** `build_dataset._add_features`, which appends the features to the candidate table of
each match (called from `build_match_table` and `process_match`).

**Watch out:** the caps are applied to the reported speeds only. A restart "teleport" of the ball
still shows in `ball_displacement_2s` and in the goal distances.

# TESTS tests/test_candidates.py

These tests run the detector on synthetic ball tracks whose touches are known: the ball moves in
straight lines at 10 m/s and changes velocity ("kinks") at chosen frames, with players placed at
or away from the kinks. They establish which situations give a candidate and which do not, that
the output table has the promised form, and that the detector reads neither labels nor anything
further than 2 s from a candidate.

- `path_from_velocities` — helper: integrates per-frame velocities (m/s) into ball positions, starting from a given point.
- `make_match` — helper: builds a `MatchData` with one period per ball track, ball on the ground and always in play, and by default two players standing far away.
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

# TESTS tests/test_features.py

These tests establish three things about `build_features`. First, a feature never reads tracking
outside the ±2 s window of its candidate or outside the candidate's period, and never reads
labels, the possession flag, the clock or identities; this is checked by replacing everything
that must not matter with garbage and demanding bit-identical output. Second, the output has the
promised shape and each row is independent of the others. Third, the values are right on
hand-built scenes (a still or straight-moving ball with a few standing or running players) where
the expected numbers are known. Inputs are a random synthetic match with substitutions and
tracking gaps, small hand-built scenes, and the real match `J03WPY` when it is cached.

- `_frames` — helper: an empty frames table for periods of the given lengths, ball at the origin and in play, possession flag alternating.
- `_events` — helper: a few random events on random frames, so that a match has labels that the features must ignore.
- `random_match` — helper: a two-period synthetic match with a randomly moving ball, six players of whom two follow the ball, a late substitute, a sent-off player and a tracking gap across the period boundary.
- `candidates_for` — helper: the key-column candidate table for chosen frames of a match.
- `period_edges` — helper: frame numbers at and near the first and last frame of every period (0, 1, 7, 49, 50, 51 frames from each edge), where window clamping matters.
- `scramble_outside` — helper: a copy of a match in which ball, in-play flag, possession flag and players are replaced by random values and `NaN` at every frame outside a given range.
- `scramble_outside.junk` — helper inside `scramble_outside`: random numbers of a given scale with 10 % `NaN`.
- `set_frame` — helper: a copy of a match with ball, in-play flag and players changed at one single frame.
- `assert_same` — helper: asserts that two feature tables are exactly equal, bit for bit.
- `syn` — fixture: the random synthetic match.
- `syn_cands` — fixture: candidates on every 7th frame of the synthetic match plus all period-edge frames.
- `syn_feats` — fixture: the features of those candidates.
- `real` — fixture: the real match `J03WPY`; tests using it are skipped if it is not cached.
- `real_cands` — fixture: candidates on every 40th frame of the real match plus all period-edge frames.
- `real_feats` — fixture: the features of those candidates.
- `_window_check` — helper: for each chosen candidate, scrambles all tracking outside its ±50-frame window and asserts that its feature row does not change.
- `test_window_synthetic_many_candidates` — on the synthetic match, more than 30 candidates including all period-edge ones depend only on their own ±2 s window.
- `test_window_real_match` — the same on the real match, for the period-edge candidates and 12 spread over the match.
- `test_window_boundary_is_tight` — changing the frame 51 before or 51 after a candidate changes nothing, while changing the frame exactly 50 before or after does change some feature, so the window is exactly ±50 frames and the check is not vacuous.
- `test_other_period_never_read` — scrambling the whole other period leaves the features of a period's candidates unchanged (synthetic match).
- `test_other_period_never_read_real` — the same on the real match for the candidates near the period edges.
- `test_labels_and_possession_flag_not_read` — removing or shuffling the events, randomising the possession flag or dropping its column leaves all features unchanged.
- `test_identity_columns_not_used` — changing the candidates' `t`, the frames' `t` or the player ids changes nothing, and no feature name mentions match, frame, period or possession.
- `test_feature_names_and_descriptions` — there are between 25 and 40 uniquely named features, each with a non-empty description in the same order, none clashing with a key column, and a fixed list of essential features (same player and same team after 1 s and 2 s, speed after, speed towards goal, goal distance) is present.
- `test_finite_and_shape` — the output has exactly the `FEATURE_NAMES` columns as `float64`, the candidates' index, and no `NaN` or infinite value.
- `test_order_shuffle_duplicates_and_custom_index` — shuffled candidates give the same rows shuffled, duplicated candidates give duplicated rows, and a custom string index is carried over.
- `test_empty_candidates` — an empty candidate table gives an empty feature table with the right columns and dtype.
- `test_independence_alone_vs_together` — a candidate computed alone, in a subset or with all others gets exactly the same row.
- `test_independence_across_chunks` — candidates just before and after the internal block boundaries (multiples of 1,024) get the same row as when computed alone.
- `test_deterministic` — a second run gives an identical table.
- `test_input_validation` — a wrong `period_id`, a foreign `match_id` or a `frame_idx` beyond the match raises `ValueError`.
- `scene` — helper: a two-period match of 300 frames each from a ball track and named players with teams, optionally with in-play flags and ball heights.
- `kink` — helper: a ball path through the origin at the candidate frame with one constant velocity before it and another after it.
- `still` — helper: a position track that stays at one point.
- `one` — helper: the feature row of a single candidate frame (frame 150 by default).
- `test_speed_and_direction_change_90_degrees` — a ball arriving at 10 m/s and leaving at 5 m/s at a right angle reports exactly those speeds, a 90° direction change and a peak speed after of 5 m/s.
- `test_straight_line_has_no_direction_change_or_acceleration` — a ball moving straight at 10 m/s has zero direction change and zero acceleration and is displaced 20 m in 2 s.
- `test_nearest_player_and_opponent_distances` — with players at known distances (one of them off the pitch), the nearest-player and nearest-opponent distances, the counts within 3 m and 5 m and the home flag are right.
- `test_nearest_player_speed` — a nearest player running at 6 m/s is reported at 6 m/s, and being away gives home flag 0.
- `test_same_player_after_1s_true_for_a_dribble` — when a player runs along with the ball, he is still the nearest player 1 s and 2 s later and no other player's touch is found (time 2.5 s, both flags 0).
- `test_pass_to_teammate_then_interception` — a 10 m pass to a teammate gives a different nearest player of the same team after 1 s and a teammate touch after 18 frames; with the receiver switched to the other team, the same-team flag is 0 and the opponent flag is 1.
- `test_goal_distance_and_direction_home_vs_away` — a ball at x = 40 is 12.5 m from the attacked goal when a home player is nearest and 92.5 m when an away player is, with `ball_x_attacking` +40 and -40 and the matching goal angles.
- `test_speed_towards_goal_sign` — a 20 m/s shot towards +x is +20 m/s towards goal with heading 0° for the home team and -20 m/s with heading 180° for the away team, and only the home version gets close to the attacked goal.
- `test_ball_alive_flags_and_height` — the in-play flag, the in-play share of the previous 2 s, "goes dead within 2 s" and the height features come out right, including that a dead frame exactly 2 s back counts as history and not as outcome.
- `test_period_edge_clamps_instead_of_crossing` — at the last frame of period 1 the speed after and the 2 s displacement are 0 (frozen ball), nothing is read from period 2, and all edge frames give finite features.
- `test_no_player_on_pitch_is_finite` — with no player on the pitch all features are finite, the nearest-player distance is 100 and the same-player flag is 0.
- `test_nan_ball_is_filled_within_window` — a 7-frame gap in the ball track around the candidate is filled, so the features are finite and the nearest-player distance is right.
- `test_real_match_table` — on the real match there are at least 3,000 finite rows, no feature is constant, both teams appear as nearest, and the median nearest-player distance is under 5 m.
- `test_direction_change_zero_when_still_before_kick` — a ball that is still before the kick has a direction change of exactly 0°, whichever way it is kicked and whichever team kicks.
- `test_direction_change_zero_when_moving_ball_stops` — a moving ball that stops has a direction change of exactly 0°, a heading to goal of exactly 90° and zero speed towards goal.
- `test_direction_change_zero_at_period_edges` — at the first and last frame of a period, where clamping freezes the ball on one side, the direction change is 0°.
- `test_direction_change_real_restart_frame` — a real frame of match `J03WMX` where the moving ball is frozen as play stops reports speed before 5.26 m/s, speed after 0 and direction change 0° (skipped if the match is not cached).
- `_mirror` — helper: a copy of a match rotated by 180° (all x and y of ball and players negated).
- `test_direction_change_mirror_symmetry` — rotating the pitch by 180° leaves the direction change bit-identical, on the synthetic match and on scenes with a still ball.
- `teleport` — helper: a ball that stands at the origin and from a given frame on stands at another point (the "teleport" of a restart).
- `test_teleporting_ball_and_player_hit_the_caps` — when the ball jumps 40 m and a player 10 m from one frame to the next, the speeds and the acceleration are reported at their caps (45 m/s, 12 m/s, 500 m/s²) while heading and direction change still come from the true vectors.
- `test_ordinary_values_below_the_caps_are_exact` — a 40 m/s shot and an 11 m/s sprinter are reported unchanged.
- `test_caps_only_change_values_above_the_cap` — compared with a run without caps, values below a cap are bit-identical, values above equal the cap, all other features are untouched, and over 90 % of rows are below each cap.
