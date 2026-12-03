# features

`src/tracking_events/features.py` · Describe each candidate with numbers · 10 definitions explained · [back to the guide](README.md)

This module turns every candidate (a frame where the ball was probably touched, found by
[`candidates.find_candidates`](candidates.md#find-candidates)) into a row of 33 numbers, the **features**. The models (XGBoost,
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

1. [`build_features`](#build-features) (public) finds the frame row of each candidate with [`_candidate_rows`](#u-candidate-rows) and
   the limits of its period with [`_period_bounds`](#u-period-bounds), then builds the window index.
2. [`_features_block`](#u-features-block) computes all features for up to `CHUNK = 1024` candidates at a time. It
   uses [`_c`](#u-c) (offset to window column), [`_fill_nan_rows`](#u-fill-nan-rows) (gaps in the ball track), [`_angle_deg`](#u-angle-deg)
   and three small nested helpers: `nearest_at`, `team_of`, `finite_dist`.

`FEATURE_DESCRIPTIONS` maps each feature name to a one-line description; `FEATURE_NAMES` is the
tuple of its keys and fixes the column order.

## Contents

- [`_c`](#u-c) · function
- [`_fill_nan_rows`](#u-fill-nan-rows) · function
- [`_angle_deg`](#u-angle-deg) · function
- [`_period_bounds`](#u-period-bounds) · function
- [`_candidate_rows`](#u-candidate-rows) · function
- [`_features_block`](#u-features-block) · function
  - [`_features_block.nearest_at`](#u-features-block--nearest-at) · nested function
  - [`_features_block.team_of`](#u-features-block--team-of) · nested function
  - [`_features_block.finite_dist`](#u-features-block--finite-dist) · nested function
- [`build_features`](#build-features) · function
- [Tests](#tests)

## Setup for the examples

The examples use hand-built scenes: one period of `N = 200` frames (8 s) with the candidate at
frame `C = 100`, so the full ±2 s window fits. `scene` wraps a ball track and players into a
[`MatchData`](schema.md#MatchData). `keys` makes the candidate table for chosen frames. `pass_scene` is the situation
used in most examples: a free kick played as a 10 m pass.

```python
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

---

<a id="u-c"></a>

## `_c`

*function, internal helper* · [`features.py:194`](../../src/tracking_events/features.py#L194)

```python
def _c(k: int) -> int:
```

Translates a time offset in frames, relative to the candidate, into a column number of the
*window*. The window of a candidate is the 101 tracking frames from 50 frames before it to 50
frames after it, stored as columns 0 to 100. Offset 0 (the candidate frame itself) is therefore
column `BACK = 50`.

```python
print("BACK =", BACK, " FWD =", FWD, " window columns:", len(OFFSETS))
for k in (-50, -10, -2, 0, 2, 25, 50):
    print(f"offset {k:+3d} frames ({k / FPS:+.2f} s) -> column {_c(k)}")
```

Output:

```text
BACK = 50  FWD = 50  window columns: 101
offset -50 frames (-2.00 s) -> column 0
offset -10 frames (-0.40 s) -> column 40
offset  -2 frames (-0.08 s) -> column 48
offset  +0 frames (+0.00 s) -> column 50
offset  +2 frames (+0.08 s) -> column 52
offset +25 frames (+1.00 s) -> column 75
offset +50 frames (+2.00 s) -> column 100
```

**Used by:** [`_features_block`](#u-features-block), wherever a feature reads the window at a fixed offset, for
example `bx[:, _c(10)]` for the ball's x position 0.4 s after the candidate.

---

<a id="u-fill-nan-rows"></a>

## `_fill_nan_rows`

*function, internal helper* · [`features.py:204`](../../src/tracking_events/features.py#L204)

```python
def _fill_nan_rows(a: np.ndarray, fill: float) -> np.ndarray:
```

Fills gaps in each row of a 2-D array. In [`_features_block`](#u-features-block) a row is the ball's x (or y, or z)
over the 101 frames of one candidate's window, and a `NaN` means the ball was not tracked at
that frame. Every `NaN` is replaced by the nearest earlier valid value of the same row. If there
is none (the gap is at the start of the row), the nearest later valid value is used. A row
without any valid value is set to `fill`.

**Inputs** `a`: array `(n_rows, width)`. `fill`: the value for rows that are entirely `NaN`.

**Returns** an array of the same shape without `NaN`. The input is not modified. If the input
has no `NaN`, the same array object is returned.

```python
nan = np.nan
a = np.array([[nan, 1.0, nan, nan, 4.0, nan],
              [7.0, nan, 8.0, 9.0, nan, nan],
              [nan, nan, nan, nan, nan, nan]])
print("input:")
print(a)
print("filled (fill=0.0):")
print(_fill_nan_rows(a, 0.0))
```

Output:

```text
input:
[[nan  1. nan nan  4. nan]
 [ 7. nan  8.  9. nan nan]
 [nan nan nan nan nan nan]]
filled (fill=0.0):
[[1. 1. 1. 1. 4. 4.]
 [7. 7. 8. 9. 9. 9.]
 [0. 0. 0. 0. 0. 0.]]
```

Row 0: the leading gap takes the next valid value (1), the gaps after it repeat the last valid
value (1, then 4). Row 2 has nothing to copy from and becomes 0, which for ball coordinates
means the pitch centre on the ground. Rows never borrow from each other.

**Used by:** [`_features_block`](#u-features-block), on the gathered ball x, y and z windows. The cached matches
contain no `NaN` ball positions, so on real data this is a safety net.

---

<a id="u-angle-deg"></a>

## `_angle_deg`

*function, internal helper* · [`features.py:223`](../../src/tracking_events/features.py#L223)

```python
def _angle_deg(ux: np.ndarray, uy: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
```

The angle in degrees between two 2-D vectors `(ux, uy)` and `(vx, vy)`, between 0 (same
direction) and 180 (opposite). It does not matter which vector comes first or whether the turn
is to the left or the right. All four arguments are arrays, and the result has one angle per
element.

**How it works.** The angle is `atan2(|cross product|, dot product)`. If either vector has
length zero, there is no direction and the result is defined as exactly 0.

```python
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

Output:

```text
u = ( 1.0,  0.0)   v = ( 0.0,  1.0)   angle =   90.0
u = ( 1.0,  0.0)   v = ( 1.0,  1.0)   angle =   45.0
u = ( 1.0,  0.0)   v = (-1.0,  0.0)   angle =  180.0
u = ( 3.0,  0.0)   v = ( 3.0, -3.0)   angle =   45.0
u = ( 0.0,  0.0)   v = (-3.0, -4.0)   angle =    0.0
u = ( 2.0,  1.0)   v = ( 0.0,  0.0)   angle =    0.0
same formula without the zero-length guard: [ 90.  45. 180.  45. 180.   0.]
dot product of the fifth pair: -0.0
```

The first four pairs give 90, 45, 180 and 45 degrees. The last two contain a zero vector and give
0. The last two lines show why the guard is written out. Multiplying 0 by a negative number
gives "negative zero" in floating point, and `atan2(0, -0.0)` is 180°. Without the guard the
fifth pair would come out as 180° and the sixth as 0°: a ball that stands still before a kick
would get a direction change of 0° or 180° depending on which way it is kicked.

**Used by:** [`_features_block`](#u-features-block) for `ball_direction_change_deg` (velocity before against velocity
after), `ball_heading_to_goal_deg` (velocity after against the direction to the goal) and
`goal_angle_deg` (the two lines from the ball to the goal posts).

---

<a id="u-period-bounds"></a>

## `_period_bounds`

*function, internal helper* · [`features.py:236`](../../src/tracking_events/features.py#L236)

```python
def _period_bounds(period_id: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
```

For every frame row of a match, the first and the last row of the period (half) that the frame
belongs to. [`build_features`](#build-features) needs these to keep a candidate's window inside its own period.

**Inputs** `period_id`: the period of every frame, in frame order.

**Returns** two integer arrays of the same length: `lo[r]` is the first row and `hi[r]` the last
row (inclusive) of the period of row `r`.

```python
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

Output:

```text
row      : [0 1 2 3 4 5 6]
period_id: [1 1 1 1 2 2 2]
lo       : [0 0 0 0 4 4 4]
hi       : [3 3 3 3 6 6 6]
rows wanted : [2 3 4 5 6 7 8]
rows clamped: [4 4 4 5 6 6 6]
```

Row 5 is in period 2, which spans rows 4 to 6. A window of ±3 rows around it would reach back to
row 2 in period 1 and forward to row 8, which does not exist. Clamping to `[lo, hi]` repeats
row 4 and row 6 instead. [`build_features`](#build-features) does the same with ±50 rows.

**Used by:** [`build_features`](#build-features).

**Watch out:** a period is taken to be an unbroken run of equal `period_id` values. The function
does not check this. If the ids were interleaved, each run would be treated as its own period.

---

<a id="u-candidate-rows"></a>

## `_candidate_rows`

*function, internal helper* · [`features.py:247`](../../src/tracking_events/features.py#L247)

```python
def _candidate_rows(match: MatchData, candidates: pd.DataFrame) -> np.ndarray:
```

Looks up, for every candidate, which row of `match.frames` it sits on, and refuses candidates
that do not belong to this match. Mixing up matches or periods would silently give features of
the wrong moment, so the function checks first.

**Inputs** `match`: a [`MatchData`](schema.md#MatchData). `candidates`: a DataFrame with at least `frame_idx` and
`period_id`; `match_id` is checked if present. The column `t` is not read.

**Returns** an integer array with one frame row per candidate, in the order of the candidates.

**How it works.** The row is `frame_idx` minus the `frame_idx` of the first frame. A
`ValueError` is raised if

- `frame_idx` or `period_id` is missing from the candidates;
- the candidates carry a `match_id` different from `match.match_id`;
- a `frame_idx` lies before the first or after the last frame;
- `match.frames["frame_idx"]` does not count up one by one (the subtraction would then be wrong);
- a candidate's `period_id` differs from the period of its frame.

```python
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

Output:

```text
match_id  period_id  frame_idx    t
    DEMO          1        100 4.00
    DEMO          1        120 4.80
    DEMO          1          7 0.28
rows: [100 120   7]
wrong match_id      -> ValueError: candidates of ['OTHER'] passed for match DEMO
wrong period_id     -> ValueError: candidate period_id disagrees with the frames table
frame 999 of 200    -> ValueError: candidate frame_idx outside the match
no period_id column -> ValueError: candidates lack column 'period_id'
```

In this scene `frame_idx` starts at 0, so each row equals its `frame_idx`. The order of the
candidates is kept (100, 120, 7); they need not be sorted.

**Used by:** [`build_features`](#build-features), as its first step.

---

<a id="u-features-block"></a>

## `_features_block`

*function, internal helper* · [`features.py:276`](../../src/tracking_events/features.py#L276)

```python
def _features_block(
    idx: np.ndarray,
    ball_x: np.ndarray,
    ball_y: np.ndarray,
    ball_z: np.ndarray,
    alive: np.ndarray,
    player_xy: np.ndarray,
    is_home_player: np.ndarray,
    half_length: float,
) -> dict[str, np.ndarray]:
```

Computes all 33 features for a block of candidates at once. This is where every feature is
defined. [`build_features`](#build-features) prepares the inputs and calls it for at most 1,024 candidates at a
time to limit memory.

**Inputs**

- `idx`: integer array `(n, 101)`. Row `i` lists the frame rows of the window of candidate `i`,
  from 50 frames before to 50 frames after, already clamped to the candidate's period.
- `ball_x`, `ball_y`, `ball_z`, `alive`: the per-frame columns of the whole match.
- `player_xy`: `(n_frames, n_players, 2)`, `NaN` for players not on the pitch.
- `is_home_player`: bool per player.
- `half_length`: half the pitch length (52.5 m), the x coordinate of the goal line.

**Returns** a dict with one array of length `n` per feature name. The meaning of every feature
is in the table under [`build_features`](#build-features).

**How it works.**

1. **Gather.** `ball_x[idx]` and the other columns give arrays of shape `(n, 101)`; `player_xy[idx]`
   gives `(n, 101, n_players, 2)`. These are the only reads of tracking, so nothing outside the
   window can influence a feature. Gaps in the ball track are filled with [`_fill_nan_rows`](#u-fill-nan-rows).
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
receiver stops the ball (frame 120). The inputs are prepared the way [`build_features`](#build-features) does it.

```python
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

Output:

```text
idx shape: (2, 101)  first row: [50 51 52] ... [148 149 150]
number of features: 33
                         kick (100)  stop (120)
ball_speed_before              0.00       12.50
ball_speed_after              12.50        0.00
ball_accel_peak              104.17      104.17
nearest_player_dist            0.50        0.50
nearest_player_speed           4.00        0.00
goal_dist                     22.50       12.50
same_player_nearest_1s         0.00        1.00
next_other_touch_time_s        0.72        2.50
```

The same numbers for the kick, recomputed from the gathered window:

```python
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

Output:

```text
ball x at offsets -10, -2, 0, +2, +10: [30. 30. 30. 31. 35.]
speed before = 0.00 m/s, speed after = (35 - 31) m / 0.32 s = 12.50 m/s
second difference at the kick = 1.50 m -> accel = 104.17 m/s^2
kicker A, x at offsets -2 and +2: [29.18 29.82] -> speed = 4.00 m/s
goal distance = 52.5 - 30 = 22.5
ball x at offset +18: 39.0 -> 1.5 m from B at 40.5; time = 0.72 s
```

The ball is still before the kick and covers 4 m between offsets +2 and +10, so the speed after
is 12.5 m/s. One second after the kick the nearest player is B, so `same_player_nearest_1s` is 0
for the kick. For the stop at frame 120 it is 1 (B is still at the ball), and nobody else comes
within 1.5 m in the following 2 s, so `next_other_touch_time_s` is the filler value 2.5.

**Used by:** [`build_features`](#build-features).

**Watch out:** if no player is on the pitch at the candidate frame, the nearest player's team
defaults to home, the distances become 100 m and the same-player and same-team flags are 0.

---

<a id="u-features-block--nearest-at"></a>

## `_features_block.nearest_at`

*nested function* · [`features.py:305`](../../src/tracking_events/features.py#L305)

```python
def nearest_at(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
```

Answers "who is nearest to the ball `k` frames after the candidate?" for all candidates of the
block at once. It is defined inside [`_features_block`](#u-features-block) and reads the distance array `dist` of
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

```python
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

Output:

```text
distances at offset 0 (rows: candidates, columns: players A, B, D):
[[ 0.5  10.5   4.  ]
 [ 9.7   0.5  10.77]]
offset  +0: nearest player [0 1], distance [0.5 0.5], has [ True  True]
offset +25: nearest player [1 1], distance [0.5 0.5], has [ True  True]
offset +50: nearest player [1 1], distance [0.5 0.5], has [ True  True]
```

At the kick (first candidate) player 0 is nearest at 0.5 m; one and two seconds later it is
player 1, the receiver. For the second candidate player 1 is nearest at all three offsets.

**Used by:** [`_features_block`](#u-features-block) only.

**Watch out:** with equal distances the player with the lower column number wins. The original
also handles a match with zero players (it returns -1, `inf`, `False` for every candidate); the
copy above leaves that branch out.

---

<a id="u-features-block--team-of"></a>

## `_features_block.team_of`

*nested function* · [`features.py:314`](../../src/tracking_events/features.py#L314)

```python
def team_of(j: np.ndarray) -> np.ndarray:
```

Turns player column numbers, as returned by `nearest_at`, into "is this player on the home
team?". It is defined inside [`_features_block`](#u-features-block) and reads the parent's `is_home_player` array (one
bool per player). Where the column number is -1 (no player on the pitch), the answer defaults to
`True`, so the attacking direction falls back to that of the home team.

```python
is_home_player = np.array([True, True, False])      # players 0 and 1 are home, player 2 is away


def team_of(j):                                     # copy of the nested function
    return np.where(j >= 0, is_home_player[np.maximum(j, 0)], True)


j = np.array([0, 2, 1, -1])
print("nearest player column:", j)
print("is home              :", team_of(j))
```

Output:

```text
nearest player column: [ 0  2  1 -1]
is home              : [ True False  True  True]
```

Player 2 is away, so the second answer is `False`. The last candidate has no nearest player and
gets the default `True`.

**Used by:** [`_features_block`](#u-features-block), for the team of the nearest player at the candidate frame (which
sets the attacking direction and the feature `nearest_player_is_home`) and for the
`same_team_nearest_1s` / `_2s` comparisons.

**Watch out:** the default for "nobody on the pitch" is home. The same-team flags are still 0 in
that case, because the parent also requires that a nearest player exists.

---

<a id="u-features-block--finite-dist"></a>

## `_features_block.finite_dist`

*nested function* · [`features.py:319`](../../src/tracking_events/features.py#L319)

```python
def finite_dist(d: np.ndarray) -> np.ndarray:
```

Replaces an infinite distance by `NO_PLAYER_DIST_M = 100.0` metres. A distance is infinite when
there was no player to measure to (nobody on the pitch, or no opponent). The models need finite
numbers, and 100 m is longer than any real distance to the nearest player on a 105 m pitch, so
it reads as "very far".

```python
NO_PLAYER_DIST_M = 100.0


def finite_dist(d):                                 # copy of the nested function
    return np.where(np.isfinite(d), d, NO_PLAYER_DIST_M)


print(finite_dist(np.array([0.5, 12.3, np.inf])))

empty = scene(np.zeros((N, 2)), {"A": ("home", (np.nan, np.nan))})     # nobody on the pitch
f = build_features(empty, keys(empty, [C])).iloc[0]
print(f[["nearest_player_dist", "nearest_opponent_dist", "nearest_player_dist_1s"]].to_string())
```

Output:

```text
[  0.5  12.3 100. ]
nearest_player_dist       100.0
nearest_opponent_dist     100.0
nearest_player_dist_1s    100.0
```

**Used by:** [`_features_block`](#u-features-block), for `nearest_player_dist`, `nearest_opponent_dist`,
`nearest_player_dist_1s` and `nearest_player_dist_2s`.

---

<a id="build-features"></a>

## `build_features`

*function* · [`features.py:449`](../../src/tracking_events/features.py#L449)

```python
def build_features(match: MatchData, candidates: pd.DataFrame) -> pd.DataFrame:
```

The public entry point of the module: takes a match and a table of candidates and returns one
row of 33 features per candidate. A *candidate* is a frame where the ball was probably touched
(found by [`candidates.find_candidates`](candidates.md#find-candidates)); the features describe that moment to the models.

**Inputs**

- `match`: a [`MatchData`](schema.md#MatchData).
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

1. [`_candidate_rows`](#u-candidate-rows) finds the frame row of each candidate and validates the input.
2. [`_period_bounds`](#u-period-bounds) gives the first and last row of each frame's period.
3. For blocks of 1,024 candidates, the window index `row + (-50 .. +50)` is built and clamped to
   the period, and [`_features_block`](#u-features-block) computes the features from it.
4. If any value is `NaN` or infinite, a `RuntimeError` names the offending features.

The first example is the free kick of `pass_scene` (see SETUP): the ball lies at (30, 0), kicker
A is 0.5 m behind it, opponent D is 4 m to the side, and play has been stopped for the last
1.2 s. At frame 100 the ball is kicked at 12.5 m/s towards teammate B, who stops it at (40, 0)
at frame 120. Three candidates are compared: the kick, B's stop, and the same kick with the teams
swapped (A and B play for the away team).

```python
home, away = pass_scene("home"), pass_scene("away")
f_home = build_features(home, keys(home, [100, 120]))
f_away = build_features(away, keys(away, [100]))
print("shape:", f_home.shape, " dtypes:", set(f_home.dtypes.astype(str)))
table = pd.DataFrame({"kick": f_home.iloc[0], "stop by B": f_home.iloc[1], "kick, away team": f_away.iloc[0]})
print(table.round(2).to_string())
```

Output:

```text
shape: (2, 33)  dtypes: {'float64'}
                             kick  stop by B  kick, away team
ball_speed_before            0.00      12.50             0.00
ball_speed_after            12.50       0.00            12.50
ball_direction_change_deg    0.00       0.00             0.00
ball_accel_peak            104.17     104.17           104.17
ball_speed_peak_after_1s    12.50       0.00            12.50
ball_z                       0.00       0.00             0.00
ball_z_max_after_2s          1.00       0.00             1.00
ball_x_attacking            30.00      40.00           -30.00
nearest_player_dist          0.50       0.50             0.50
nearest_player_speed         4.00       0.00             4.00
nearest_player_is_home       1.00       1.00             0.00
nearest_opponent_dist        4.00      10.77             4.00
n_players_within_3m          1.00       1.00             1.00
n_opponents_within_5m        1.00       0.00             1.00
goal_dist                   22.50      12.50            82.50
goal_angle_deg              18.48      32.64             5.08
ball_speed_to_goal_after    12.50       0.00           -12.50
ball_heading_to_goal_deg     0.00      90.00           180.00
ball_alive                   1.00       1.00             1.00
ball_alive_frac_before       0.40       0.40             0.40
ball_goes_dead_within_2s     0.00       0.00             0.00
same_player_nearest_1s       0.00       1.00             0.00
same_team_nearest_1s         1.00       1.00             1.00
same_player_nearest_2s       0.00       1.00             0.00
same_team_nearest_2s         1.00       1.00             1.00
nearest_player_dist_1s       0.50       0.50             0.50
nearest_player_dist_2s       0.50       0.50             0.50
ball_displacement_2s        10.00       0.00            10.00
goal_dist_2s                12.50      12.50            92.50
goal_dist_min_after         12.50      12.50            82.50
next_other_touch_time_s      0.72       2.50             0.72
next_other_touch_teammate    1.00       0.00             1.00
next_other_touch_opponent    0.00       0.00             0.00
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

```python
x = 10.0 * (np.arange(2 * N) - (N - 1)) / FPS             # passes x = 0 at frame 199
ball = np.column_stack([x, np.zeros(2 * N)])
ball[N:] = (40.0, 30.0)                                   # period 2: the ball lies elsewhere
m = scene(ball, {"A": ("home", (0.0, 0.5))}, period=[1] * N + [2] * N)
f = build_features(m, keys(m, [100, 199, 200]))
f.index = ["frame 100 (mid period 1)", "frame 199 (last of period 1)", "frame 200 (first of period 2)"]
cols = ["ball_speed_before", "ball_speed_after", "ball_displacement_2s", "goal_dist_2s"]
print(f[cols].round(2).T.to_string())
```

Output:

```text
                      frame 100 (mid period 1)  frame 199 (last of period 1)  frame 200 (first of period 2)
ball_speed_before                         10.0                          10.0                            0.0
ball_speed_after                          10.0                           0.0                            0.0
ball_displacement_2s                      20.0                           0.0                            0.0
goal_dist_2s                              72.1                          52.5                           32.5
```

At frame 100 the ball moves at 10 m/s on both sides and travels 20 m in 2 s. At frame 199 the
frames after the candidate are all copies of frame 199, so the ball seems to stop:
`ball_speed_after` and `ball_displacement_2s` are 0, and `goal_dist_2s` is the distance from
where the ball is now (x = 0). Nothing from period 2 leaks in. At frame 200 the frames before the
candidate are copies of frame 200. Within 2 s of a period edge, the
features on the clipped side describe this frozen frame and not what really happened.

On the real match `J03WPY`, for the candidates the detector finds:

```python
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

Output:

```text
candidates: 2340  feature table: (2340, 33)  all finite: True
                           frame 42  frame 85  frame 156
ball_speed_before              6.92      1.69      13.14
ball_speed_after               3.07     22.85      11.60
ball_direction_change_deg    107.10     61.00      59.33
ball_accel_peak               60.85    185.46      91.98
ball_speed_peak_after_1s       3.62     24.15      11.96
ball_z                         0.13      0.15       2.44
ball_z_max_after_2s            2.68      8.05       2.70
ball_x_attacking             -23.32    -23.31      17.54
nearest_player_dist            0.73      0.84       0.46
nearest_player_speed           0.76      2.50       1.04
nearest_player_is_home         1.00      1.00       1.00
nearest_opponent_dist         15.04      5.38       1.01
n_players_within_3m            1.00      1.00       3.00
n_opponents_within_5m          0.00      0.00       2.00
goal_dist                     75.84     75.84      43.98
goal_angle_deg                 5.52      5.52       7.59
ball_speed_to_goal_after       0.53     19.21      11.49
ball_heading_to_goal_deg      79.99     32.81       7.83
ball_alive                     1.00      1.00       1.00
ball_alive_frac_before         1.00      1.00       1.00
ball_goes_dead_within_2s       0.00      0.00       0.00
same_player_nearest_1s         1.00      0.00       0.00
same_team_nearest_1s           1.00      1.00       0.00
same_player_nearest_2s         0.00      0.00       0.00
same_team_nearest_2s           0.00      1.00       0.00
nearest_player_dist_1s         1.51      4.71       6.92
nearest_player_dist_2s         4.54      3.49       3.06
ball_displacement_2s           9.11     36.24      16.84
goal_dist_2s                  70.48     49.46      28.15
goal_dist_min_after           70.48     49.46      28.15
next_other_touch_time_s        2.50      2.50       0.12
next_other_touch_teammate      0.00      0.00       0.00
next_other_touch_opponent      0.00      0.00       1.00
```

Frame 85 is a long ball: it leaves at 23 m/s, rises to 8 m, and 2 s later it is 36 m away and
26 m closer to the attacked goal, with a teammate nearest to it. Frame
156 is a contested ball in the air (2.4 m high, three players within 3 m, an opponent on it
0.12 s later).

**Used by:** [`build_dataset._add_features`](build_dataset.md#u-add-features), which appends the features to the candidate table of
each match (called from [`build_match_table`](build_dataset.md#build-match-table) and [`process_match`](build_dataset.md#process-match)).

**Watch out:** the caps are applied to the reported speeds only. A restart "teleport" of the ball
still shows in `ball_displacement_2s` and in the goal distances.

---

<a id="tests"></a>

## Tests: `tests/test_features.py`

These tests establish three things about [`build_features`](#build-features). First, a feature never reads tracking
outside the ±2 s window of its candidate or outside the candidate's period, and never reads
labels, the possession flag, the clock or identities; this is checked by replacing everything
that must not matter with garbage and demanding bit-identical output. Second, the output has the
promised shape and each row is independent of the others. Third, the values are right on
hand-built scenes (a still or straight-moving ball with a few standing or running players) where
the expected numbers are known. Inputs are a random synthetic match with substitutions and
tracking gaps, small hand-built scenes, and the real match `J03WPY` when it is cached.

- [`_frames`](candidates.md#u-frames) — helper: an empty frames table for periods of the given lengths, ball at the origin and in play, possession flag alternating.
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
