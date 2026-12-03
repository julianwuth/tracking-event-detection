# MODULE src/tracking_events/build_dataset.py

This module is the driver behind `make dataset`. It turns the cached matches into the tables the
models are trained on, and it writes the report that says how well the first stage of the method
works (`results/candidate_recall.json` and `results/candidate_recall.md`).

Four terms come up in every entry:

- A **candidate** is a frame of the tracking data where the ball's movement changes abruptly while
  a player is close. Candidates come from `candidates.find_candidates` and use tracking only.
- The **event feed** is the hand-annotated list of passes, shots and other ball contacts. Its
  timestamps can be seconds away from the moment the ball is really played.
- A **label variant** is one way to put the feed's events on the tracking clock before they are
  matched to candidates. `rawclock` adds one constant offset per *period* (half of the match).
  `synced` then also moves each pass and shot onto the kick of its own player in the tracking.
- **Candidate recall** is the share of events with any candidate within a tolerance. The
  **label matching rate** is stricter: each candidate may serve one event only.

Order of the calls:

1. `main` reads the command line, calls `_setup_logging` and then `run`.
2. `run` loads each match and calls `process_match`.
3. `process_match` builds the candidates, adds the features (`_add_features`), builds the events
   of both variants (`variant_events`), labels the candidates and checks that the two tables
   differ only in their labels (`_assert_same_base`). It then collects the report entries:
   `_recall_rows`, `_matching_rows`, the threshold sweep, `_clock_crossfit`, `_miss_analysis`,
   `_restart_rows`, `_variant_agreement`, `_event_location_check`.
4. `run` writes four parquet files and calls `summarise` (`_sum_rows`, `_variant_summary`,
   `_miss_summary`), then `_jsonable`, `render_markdown` (`_variant_markdown`, `_recall_matrix`,
   `_md_table`, `_pct`) and `_print_recall_table`.

`build_match_table` and `load_dataset` are small conveniences around the same pieces.

| Constant | Value | Meaning |
| --- | --- | --- |
| `LABEL_CLOCKS` | `("synced", "rawclock")` | the two label variants |
| `VARIANT_TOLERANCE_S` | 0.5 s / 1.0 s | how far a candidate may be from its event, per variant |
| `OFFSET_TOLERANCE_S` | 0.5 s | tolerance used to estimate the per-period offsets |
| `TOLERANCES`, `MATCHING_TOLERANCES` | (0.25, 0.5, 1.0), (0.5, 1.0) | tolerances reported for recall and for matching |
| `REPORT_CLASSES` | pass, shot, pass+shot, other, all | the rows of every recall table |
| `VARIANT_FILES` | two file names per variant | the parquet files `run` writes |
| `LABEL_COLUMNS` | label, label_name, event_id, event_dt | the only columns that differ between the variants |
| `SWEEP` | 7 settings | detector settings compared in the threshold trade-off |

## SETUP

The examples use a toy match that can be checked by hand, and the real cached match `J03WPY`
(`load_match("J03WPY")`). The toy match has two periods of 30 s and two players. In each period:

| Time | What the tracking shows |
| --- | --- |
| 5.0 s | P0 kicks the resting ball, it rolls 50 m along x at 10 m/s |
| 10.0 s | the ball stops at the feet of P1 |
| 11.0 s to 14.8 s | the ball is flagged as out of play (`ball_alive` is False) |
| 15.0 s | P1 kicks the ball away at 10 m/s |

The candidate detector finds three candidates per period, at 5.0 s, 10.0 s and 15.0 s. The event
feed of the toy match (`TOY_EVENTS`) is deliberately late in places.

```python run
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from tracking_events import build_dataset as B
from tracking_events import labels as L
from tracking_events.candidates import CandidateConfig, find_candidates
from tracking_events.data import load_match
from tracking_events.schema import FPS, MatchData

np.set_printoptions(precision=2, suppress=True, linewidth=100)
pd.set_option("display.width", 110)

TOY_EVENTS = [
    # id, period, time on the event clock, type, team, player, x, y, set piece
    ("1a", 1, 6.2, "pass", "home", "P0", 0.0, 0.0, None),  # logged 1.2 s after the kick
    ("1b", 1, 9.8, "OtherBallAction", None, None, 50.0, 0.0, None),  # class "other"
    ("1c", 1, 10.3, "TacklingGame", None, None, 50.0, 0.0, None),  # class "other"
    ("1d", 1, 15.0, "pass", "away", "P1", 50.0, 0.0, "FREE_KICK"),  # on time
    ("1e", 1, 25.0, "substitution", "home", "P0", 0.0, 0.0, None),  # not a ball contact
    ("2a", 2, 5.8, "pass", "home", "P0", 0.0, 0.0, None),  # period 2: both passes 0.8 s late
    ("2b", 2, 15.8, "pass", "away", "P1", 50.0, 0.0, "FREE_KICK"),
]


def toy_match(match_id="TOY", events=TOY_EVENTS):
    n = 750  # frames per period: 30 s at 25 frames per second
    t = np.arange(n) / FPS
    vel = np.zeros((n, 2))
    vel[125:250] = (10.0, 0.0)  # 5 s to 10 s
    vel[375:500] = (-8.0, 6.0)  # 15 s to 20 s
    ball = np.vstack([[0.0, 0.0], np.cumsum(vel[:-1] / FPS, axis=0)])
    players = np.empty((n, 2, 2), dtype=np.float32)
    players[:, 0] = (-0.4, 0.0)  # P0 stands at the first kick
    players[:, 1] = (50.3, 0.0)  # P1 stands where the ball stops
    alive = (t < 11.0) | (t >= 14.8)
    one = pd.DataFrame({"t": t, "ball_x": ball[:, 0], "ball_y": ball[:, 1], "ball_z": 0.0,
                        "ball_alive": alive, "ball_owning_team": "home"})
    frames = pd.concat([one.assign(period_id=p) for p in (1, 2)], ignore_index=True)
    frames.insert(0, "frame_idx", np.arange(2 * n))
    ev = pd.DataFrame(events, columns=["event_id", "period_id", "t", "event_type", "team",
                                       "player_id", "x", "y", "set_piece_type"])
    ev["frame_idx"] = np.round(ev["t"] * FPS).astype(int) + (ev["period_id"] - 1) * n
    ev["result"] = None
    return MatchData(match_id, frames, np.concatenate([players, players]), ("P0", "P1"),
                     np.array(["home", "away"]), ev, {})


def clip(line, width=104):
    """Shorten a long line of text for display."""
    return line if len(line) <= width else line[: width - 3] + "..."
```

## ENTRY _features_available
line: 98
kind: function

Answers one question: does the feature module define any feature columns? It looks at
`features.FEATURE_NAMES`, the tuple of column names that `features.build_features` produces, and
returns `True` when that tuple is not empty. The check dates from the time when the feature module
was still an empty stub and the dataset had to be buildable without it.

```python run
from tracking_events import features

print("features available:", B._features_available())
print("number of feature columns:", len(features.FEATURE_NAMES))
print("the first three:", features.FEATURE_NAMES[:3])
```

**Used by:** `run`, which logs one warning before the first match if features were requested and
none exist.

## ENTRY _add_features
line: 104
kind: function

Glues the model features onto a candidate table. A *candidate* is a frame where the ball's
movement changes abruptly while a player is close. `features.build_features` computes one row of
numeric features (ball speed before and after, distance of the nearest player and so on) for each
candidate. This function puts those columns to the right of the candidate columns.

**Inputs** `match` (tracking and events of one match) and `table`, a candidate table that has at
least the four key columns `match_id`, `period_id`, `frame_idx`, `t`.

**Returns** a pair `(table, added)`. `added` is `False`, and the table comes back unchanged, when
`features.FEATURE_NAMES` is empty or `build_features` raises `NotImplementedError`.

**How it works.**

1. Calls `build_features(match, table[key columns])`.
2. Raises `ValueError` if a feature column has the same name as a column that is already in the
   table. Feature columns and candidate columns must stay distinguishable.
3. Gives the feature rows the index of `table` (they are in the same order) and concatenates the
   two side by side.

```python run
m = toy_match()
cand = find_candidates(m)
table, added = B._add_features(m, cand)
print("candidate table:", cand.shape, "-> with features:", table.shape, "| added:", added)

new = [c for c in table.columns if c not in cand.columns]
print("new columns:", len(new), "for example", new[:3])
print(table[["period_id", "t", "ball_speed_before", "ball_speed_after", "nearest_player_dist"]])

try:
    B._add_features(m, table)  # the table already has the feature columns
except ValueError as e:
    print("ValueError:", clip(str(e), 70))
```

The candidates at 5.0 s and 15.0 s are kicks (ball speed 0 m/s before, 10 m/s after) and the one
at 10.0 s is the ball being stopped. The second call fails because the 33 feature names are
already in the table.

**Used by:** `build_match_table` and `process_match`.

## ENTRY _check_clock
line: 120
kind: function

Guards against a misspelt label variant. The module knows two variants, `"synced"` and
`"rawclock"` (the tuple `LABEL_CLOCKS`). Any other name raises `ValueError`; a valid name returns
`None`.

```python run
print("valid names:", B.LABEL_CLOCKS)
print("_check_clock('synced') returns", B._check_clock("synced"))
try:
    B._check_clock("raw")
except ValueError as e:
    print("ValueError:", e)
```

**Used by:** `build_match_table` and `load_dataset`.

## ENTRY variant_events
line: 125
kind: function

Builds the two versions of the ground truth for one match. The event feed says "pass by player P0
at 6.2 s", but its clock does not agree with the tracking clock, and single timestamps can be more
than a second late or early. Before events can be compared with candidates (frames where the ball
is visibly touched), they must be put on the tracking clock. The module keeps two answers to
that problem, the *label variants*:

- `rawclock`: one constant offset per period (half of the match) is added to all event times.
- `synced`: the same, and then each pass and shot is moved onto the moment its own player kicks
  the ball in the tracking.

**Inputs** `match` and `cand`, the candidate table of that match (only used to estimate the
offsets).

**Returns** `(events, offsets)`. `events` is a dict with the keys `"synced"` and `"rawclock"`,
each a table of *scoring events* (passes, shots and other ball contacts; substitutions, fouls and
the like are dropped). `offsets` maps the period number to the seconds added to the event clock.

**How it works.** Three calls into `labels.py`:

1. `estimate_time_offsets(cand, match.events, 0.5, match=match)` tries every offset from -2 s to
   +2 s in steps of 0.04 s and keeps, per period, the one for which most passes have a candidate
   within 0.5 s at which the passer is within 2 m of the ball. Ties go to the offset closest to 0.
2. `labelled_events(...)` keeps the scoring events, adds the offset to their times and merges
   events logged within one frame of each other. This is the `rawclock` table.
3. `synchronise_events(aligned, match)` searches, for each pass and shot, a kick by the event's
   own player within 3 s and moves the event there. It reads events and tracking, never the
   candidates. This is the `synced` table.

| Column | Meaning |
| --- | --- |
| `t_raw` | time in the event feed, seconds from the start of the period |
| `t_aligned` | `t_raw` plus the period's offset |
| `t` | the time used for labelling: `t_aligned`, or the kick time if the event was moved |
| `sync_shift_s` | `t - t_aligned`, 0 if not moved |
| `synced` | `True` if the event was moved onto a kick |

```python run
m = toy_match()
cand = find_candidates(m)
print("candidates (period, t):", list(zip(cand["period_id"].tolist(), cand["t"].tolist())))

evs, offsets = B.variant_events(m, cand)
print("offsets, seconds added to the event clock per period:", offsets)

cols = ["event_id", "period_id", "label_name", "t_raw", "t_aligned", "t", "sync_shift_s", "synced"]
print("\nrawclock:")
print(evs["rawclock"][cols].to_string(index=False))
print("\nsynced:")
print(evs["synced"][cols].to_string(index=False))
```

Period 1 gets offset 0.0: pass `1a` would need -1.2 s and pass `1d` needs 0 s, so every offset
makes exactly one of them hit, and the tie goes to 0. Period 2 gets -0.32 s: both passes are 0.8 s
late, any offset from -1.3 s to -0.3 s brings both within 0.5 s of their kick, and -0.32 s is the
one on the grid closest to 0. The aligned passes of period 2 therefore still sit 0.48 s after
the kick. The synchronisation closes that gap: all four passes end exactly on the kicks at 5.0 s
and 15.0 s. The two "other" events have no player and keep their aligned time. The substitution
`1e` is not a ball contact and appears in neither table.

The function adds nothing to the three calls, which the next block confirms:

```python run
offsets2 = L.estimate_time_offsets(cand, m.events, B.OFFSET_TOLERANCE_S, match=m)
aligned = L.labelled_events(m.events, m.match_id, offsets2, m.frames)
synced = L.synchronise_events(aligned, m)
print("same offsets:       ", offsets2 == offsets)
print("same rawclock table:", aligned.equals(evs["rawclock"]))
print("same synced table:  ", synced.equals(evs["synced"]))
print("rows in the event feed:", len(m.events), "-> scoring events:", len(aligned))
```

**Used by:** `build_match_table` and `process_match`.

## ENTRY _assert_same_base
line: 140
kind: function

Checks the promise that the label variants differ in their labels and in nothing else. Each
variant has its own candidate table, and the experiments later compare models across variants.
That comparison is only fair if both tables have the same rows in the same order with the same
candidate and feature columns.

**How it works.** Drops the four `LABEL_COLUMNS` (`label`, `label_name`, `event_id`, `event_dt`)
from every table and compares the rest with the first table, exactly (no float tolerance). A
difference raises `AssertionError`; otherwise the function returns `None`.

```python run
a = pd.DataFrame({"t": [1.0, 2.0], "cand_accel": [12.0, 30.0], "label": [0, 1],
                  "label_name": ["no_event", "pass"], "event_id": [None, "e1"],
                  "event_dt": [np.nan, 0.1]})
b = a.assign(label=[1, 0], label_name=["pass", "no_event"])  # other labels, same candidates
c = a.assign(cand_accel=[12.0, 31.0])                        # a candidate column differs

print("a vs b:", B._assert_same_base({"synced": a, "rawclock": b}))
try:
    B._assert_same_base({"synced": a, "rawclock": c})
except AssertionError as e:
    print("a vs c: AssertionError,", str(e).splitlines()[0])
```

**Used by:** `process_match` (per match) and `run` (once more on the concatenated tables of all
matches).

## ENTRY build_match_table
line: 151
kind: function

Produces the modelling table of one match for one label variant: one row per candidate, with its
label. A *candidate* is a frame where the ball's movement changes abruptly while a player is
close. The label says which event of the feed, if any, belongs to that candidate: `no_event`,
`pass`, `shot` or `other`.

**Inputs**

- `match`: tracking and events of one match.
- `config`: settings of the candidate detector (`None` means the defaults).
- `label_clock`: `"synced"` (default) or `"rawclock"`, the label variant.
- `tolerance_s`: how far in time a candidate may be from its event. `None` means the variant's
  default: 0.5 s for `synced`, 1.0 s for `rawclock`.
- `with_features`: add the 33 feature columns.

**Returns** `(table, events)`. `table` has the key columns (`match_id`, `period_id`, `frame_idx`,
`t`), the `cand_*` diagnostics of the detector, the feature columns and four label columns.
`events` is the table of scoring events of the chosen variant.

| Label column | Meaning |
| --- | --- |
| `label` | 0 = no_event, 1 = pass, 2 = shot, 3 = other |
| `label_name` | the same as text |
| `event_id` | id of the matched event, `None` for no_event |
| `event_dt` | candidate time minus event time in seconds, NaN for no_event |

**How it works.**

1. `find_candidates(match, config)`.
2. `_add_features` if `with_features`.
3. `variant_events` gives the events of both variants; the requested one is picked.
4. `labels.label_candidates(table, events, tolerance)` matches candidates and events one to one
   inside each period: as many pairs as possible within the tolerance, then the smallest total
   time difference.

```python run
m = toy_match()
show = ["period_id", "frame_idx", "t", "cand_accel", "label", "label_name", "event_id", "event_dt"]
for clock in ("synced", "rawclock"):
    table, ev = B.build_match_table(m, with_features=False, label_clock=clock)
    print(f"{clock}: tolerance {B.VARIANT_TOLERANCE_S[clock]} s, {len(ev)} scoring events")
    print(table[show].round(2).to_string(index=False))
    print()
```

Both tables have the same six candidates. In `synced`, the kick at 5.0 s of period 1 is a pass:
event `1a` was moved from 6.2 s onto it. In `rawclock`, `1a` is still at 6.2 s, which is 1.2 s
from the kick and outside the 1.0 s tolerance, so the same candidate is `no_event`. The candidate
at 10.0 s of period 1 has two "other" events nearby (9.8 s and 10.3 s). It can take only one and
takes the nearer, `1b`; `1c` stays without a candidate. `event_dt` of -0.48 in `rawclock` says
that the candidate is 0.48 s before the event time.

The same call on the real match `J03WPY`, with features:

```python run
m = load_match("J03WPY")
for clock in ("synced", "rawclock"):
    table, ev = B.build_match_table(m, label_clock=clock)
    n = table["label_name"].value_counts()
    print(f"{clock:8s} table {table.shape}, {len(ev)} events, labels:",
          {k: int(n[k]) for k in ("no_event", "pass", "shot", "other")})
print("first columns:", list(table.columns[:5]))
print("last columns: ", list(table.columns[-5:]))
```

**Used by:** only the tests. The command-line path goes through `process_match`, which does the
same steps and also collects the report.

**Watch out:** `events` always has all scoring events, including those that found no candidate.
End-to-end scores need them, because an event without a candidate can never be detected.

## ENTRY _recall_rows
line: 174
kind: function

Counts, for several tolerances, how many events have a candidate nearby. *Candidate recall* is
the share of events with at least one candidate within `tolerance` seconds in the same period. It
is an upper bound for everything that follows: a model can only classify candidates, so an event
without a candidate is lost.

**Inputs** `cand` (candidate table; `period_id` and `t` are used), `ev` (scoring events with
`period_id`, `t`, `label_name`) and a list of tolerances in seconds.

**Returns** a list of dicts, one per tolerance and class, with `tolerance_s`, `label_name`,
`n_events` and `n_matched`. The classes are `pass`, `shot`, `pass+shot`, `other`, `all`. Counts
are returned, and the share is computed later, so that counts of several matches can be added up.

**How it works.** For each tolerance it calls `labels.candidate_recall(cand, ev, tol)`, which
gives the rows `pass`, `shot`, `other`, `all`. It calls it a second time on the passes and shots
only and stores that call's `all` row as `pass+shot`.

```python run
m = toy_match()
cand = find_candidates(m)
ev = B.variant_events(m, cand)[0]["rawclock"]
print("candidates at 5.0, 10.0 and 15.0 s in both periods. Events (aligned clock):")
print(ev[["event_id", "period_id", "t", "label_name"]].T.to_string(header=False))

print("\nlabels.candidate_recall at 0.5 s:")
print(L.candidate_recall(cand, ev, 0.5).to_string(index=False))

print("\n_recall_rows for 0.25 s and 0.5 s:")
print(pd.DataFrame(B._recall_rows(cand, ev, [0.25, 0.5])).to_string(index=False))
```

At 0.25 s only one pass hits (`1d`, exactly on its kick) and one "other" event (`1b`, 0.2 s from
the candidate at 10.0 s). At 0.5 s the two passes of period 2 (0.48 s away) and `1c` (0.3 s away)
come in. Pass `1a` is 1.2 s from the nearest candidate and never hits. Both "other" events count
at 0.5 s although they share one candidate: recall is not one to one.

**Used by:** `process_match`, once per clock (raw, aligned, two diagnostic clocks, synced) with
`TOLERANCES = (0.25, 0.5, 1.0)`.

## ENTRY _matching_rows
line: 195
kind: function

Counts, for several tolerances, how many events get a candidate of their own. This is the *label
matching rate*. It differs from candidate recall in one point: a candidate can be given to one
event only. An event that loses its only candidate to another event counts as unmatched here, and
it will be an unavoidable miss in the end-to-end scores.

**Inputs and returns** as in `_recall_rows`: candidates, scoring events, tolerances in; a list of
dicts with `tolerance_s`, `label_name`, `n_events`, `n_matched` out, for the classes `pass`,
`shot`, `pass+shot`, `other`, `all`.

**How it works.** For each tolerance, `labels.label_candidates(cand, ev, tol)` does the one-to-one
matching and writes the matched `event_id` next to each candidate.
`labels.matching_rate(labelled, ev)` then counts the events whose id appears there.

```python run
m = toy_match()
cand = find_candidates(m)
ev = B.variant_events(m, cand)[0]["rawclock"]

lab = L.label_candidates(cand, ev, 0.5)
print("candidates after one-to-one labelling at 0.5 s:")
print(lab[["period_id", "t", "label_name", "event_id"]].T.to_string(header=False))

rows = pd.DataFrame(B._matching_rows(cand, ev, [0.5]))
recall = pd.DataFrame(B._recall_rows(cand, ev, [0.5]))
rows["n_with_any_candidate"] = recall["n_matched"]
print("\n_matching_rows at 0.5 s, with the candidate recall count for comparison:")
print(rows.to_string(index=False))
```

The candidate at 10.0 s of period 1 goes to event `1b`. Event `1c` is also within 0.5 s of it,
so it counts for recall (2 of 2 "other" events) and is left over in the matching (1 of 2).

**Used by:** `process_match`, for the raw, aligned and synced clocks with
`MATCHING_TOLERANCES = (0.5, 1.0)`. The pooled value for passes and shots at 0.5 s on the aligned
clock drives the tolerance decision rule in `summarise`.

## ENTRY _restart_rows
line: 217
kind: function

Collects, for every pass and shot, what is needed to study set pieces. Corners, free kicks,
throw-ins and kick-offs are often logged in the event feed when the referee gives them, seconds
before the ball is played. The tracking has a flag `ball_alive` that says whether the ball is in
play. A *restart* is a frame where that flag switches from False to True. If an event has a
restart nearby, the distance between the two shows how wrong the event time is.

**Inputs** `match` (only `match.frames` is used), `cand` (candidate table) and `ev` (scoring
events on the aligned clock, with `set_piece_type`).

**Returns** one dict per pass and shot:

| Key | Meaning |
| --- | --- |
| `set_piece_type` | the feed's set-piece type, or `"open play"` if it has none |
| `hit_0.5`, `hit_1.0` | a candidate within 0.5 s / 1.0 s of the event |
| `restart_lag_s` | restart time minus event time for the nearest restart between 3 s before and 5 s after the event; NaN if there is none |
| `cand_at_restart` | a candidate within 0.25 s of that restart (`False` without a restart) |

```python run
m = toy_match()
cand = find_candidates(m)
ev = B.variant_events(m, cand)[0]["rawclock"]

alive = m.frames["ball_alive"].to_numpy().astype(int)
first_alive = np.flatnonzero(np.diff(alive) == 1) + 1
print("restart frames:", first_alive, "at t =", m.frames["t"].to_numpy()[first_alive], "s")

ps = ev[ev["label_name"].isin(["pass", "shot"])]
out = pd.DataFrame(B._restart_rows(m, cand, ev))
out.insert(0, "t", ps["t"].to_numpy())
out.insert(0, "event_id", ps["event_id"].to_numpy())
print(out.to_string(index=False))
```

Each period has one restart, at 14.8 s. The free-kick pass `1d` is logged at 15.0 s, so the lag is
-0.2 s, and the candidate at 15.0 s is within 0.25 s of the restart. Pass `2b` sits at 15.48 s
after alignment, lag -0.68 s. The passes at 6.2 s and 5.48 s have no restart within their window
(14.8 s is more than 5 s later), so the lag is NaN.

On the real match `J03WPY`, averaged per set-piece type (this is what `summarise` does over all
matches):

```python run
m = load_match("J03WPY")
cand = find_candidates(m)
ev = B.variant_events(m, cand)[0]["rawclock"]
rows = pd.DataFrame(B._restart_rows(m, cand, ev))
print(rows.groupby("set_piece_type").agg(
    events=("hit_0.5", "size"), hit_05=("hit_0.5", "mean"), hit_10=("hit_1.0", "mean"),
    with_restart=("restart_lag_s", lambda s: s.notna().mean()),
    median_lag_s=("restart_lag_s", "median")).round(2))
```

Corner kicks have a median lag of more than a second: the event is logged well before the ball is
played, and few of them have a candidate within 0.5 s.

**Used by:** `process_match` (report key `restarts`); `summarise` turns the rows into the table
"Passes and shots by restart type".

**Watch out:** a positive lag means the event is logged before the ball comes into play. A
restart is only searched inside the event's own period.

## ENTRY _miss_analysis
line: 254
kind: function

Lists the passes and shots that have no candidate within the tolerance, and adds what is needed
to tell two causes apart. Either the event's timestamp is wrong (then there is a candidate at the
real kick, just far from the logged time), or the detector did not see the touch.

**Inputs**

- `cand`: candidate table.
- `ev`: scoring events on the aligned clock (per-period offset only).
- `synced`: the same events after `labels.synchronise_events`, which moved passes and shots onto
  a kick of the event's own player if it found one within 3 s.
- `tol`: tolerance in seconds.
- `match`: used for the ball height.

**Returns** a list of dicts, one per missed pass or shot, empty if nothing was missed:

| Key | Meaning |
| --- | --- |
| `match_id`, `event_id`, `period_id`, `t`, `label_name`, `set_piece_type` | the event, `t` on the aligned clock |
| `nearest_cand_s` | time to the nearest candidate in the period (greater than `tol`) |
| `kick_found` | the synchronisation found a kick by the event's player |
| `cand_at_kick` | a kick was found and a candidate lies within 0.25 s of it |
| `kick_offset_s` | kick time minus aligned event time, 0.0 if no kick was found |
| `kick_ball_z` | ball height in metres at the kick frame, NaN if no kick was found |

**How it works.**

1. Computes for each pass and shot the time to the nearest candidate and keeps those above `tol`.
2. Looks each missed event up in `synced` by `event_id`: was it moved, and to which time and
   frame.
3. Measures the time from that kick to the nearest candidate.
4. Reads `ball_z` at the kick frame.

```python run
m = toy_match()
cand = find_candidates(m)
evs, _ = B.variant_events(m, cand)
rows = B._miss_analysis(m, cand, evs["rawclock"], evs["synced"], tol=0.5)
print("number of misses:", len(rows))
for key, value in rows[0].items():
    print(f"  {key:15s} {value}")
```

The one miss is pass `1a`, logged at 6.2 s, 1.2 s from the nearest candidate. The synchronisation
found P0's kick 1.2 s earlier, and a candidate sits at that kick. So the detector did its job and
the timestamp is to blame. The first misses of the real match `J03WPY`:

```python run
m = load_match("J03WPY")
cand = find_candidates(m)
evs, _ = B.variant_events(m, cand)
miss = pd.DataFrame(B._miss_analysis(m, cand, evs["rawclock"], evs["synced"], tol=0.5))
print(len(miss), "of", int(evs["rawclock"]["label_name"].isin(["pass", "shot"]).sum()),
      "passes and shots have no candidate within 0.5 s")
print(miss.drop(columns=["match_id", "event_id"]).head(6).round(2).to_string(index=False))
print("kick found:", int(miss["kick_found"].sum()), "| candidate at that kick:",
      int(miss["cand_at_kick"].sum()))
```

**Used by:** `process_match` with `tol = OFFSET_TOLERANCE_S` (0.5 s), report key `misses`;
`_miss_summary` condenses the rows of all matches.

## ENTRY _clock_crossfit
line: 301
kind: function

A fairness check for the clock offsets. The per-period offset is chosen so that as many passes as
possible have a candidate nearby, and the recall is then measured on those same passes. A more
flexible clock model always looks better that way. This function fits each clock model on half of
the passes and counts the hits on the other half.

**Inputs** `match`, `cand` (candidate table) and `tolerance_s` (the tolerance used while fitting
the offsets).

**Returns** ten dicts, five clock models times two halves:

| Key | Meaning |
| --- | --- |
| `clock` | name of the clock model |
| `half` | 0 or 1: the half of the passes the offsets were fitted on |
| `n_events` | number of held-out passes |
| `n_matched_0.5`, `n_matched_1.0` | held-out passes with a candidate within 0.5 s / 1.0 s |

**How it works.**

1. Sorts the passes by period and time and numbers them 0, 1, 0, 1, ... That gives two halves
   that are spread evenly over the match.
2. For `k` = 0 and 1: removes the passes of the other half from the event feed and fits five
   models on what is left: `none` (no offset), `per match` (one offset), `per period (chosen)`
   (the one used for the labels), `per period, time only` (the same without the check that the
   passer is at the ball) and `slowly varying` (an offset that drifts over the period, estimated
   in windows of 5 minutes to each side).
3. Applies each model to all events, keeps the passes that were held out and counts those with a
   candidate within 0.5 s and 1.0 s.

```python run
m = load_match("J03WPY")
cand = find_candidates(m)
rows = pd.DataFrame(B._clock_crossfit(m, cand, 0.5))
rows["recall_0.5"] = (rows["n_matched_0.5"] / rows["n_events"]).round(3)
print(rows.to_string(index=False))
```

`J03WPY` has 891 passes, so each half has 445 or 446. On held-out passes all five models are
within a few percentage points of using no offset at all. The offset is therefore a small
correction, and the large timing errors are per event.

**Used by:** `process_match` (report key `clock_crossfit`); `summarise` adds the counts up over
both halves and all matches for the table "Held-out check of the clock models".

## ENTRY _variant_agreement
line: 338
kind: function

Compares where the two label variants put the label of the same event. `synced` moves a pass onto
its player's kick and labels the candidate there. `rawclock` leaves the pass at its logged time
and labels the nearest candidate within 1 s, which may be a different touch, such as the
reception of the pass. This function counts how often the two agree.

**Inputs** `tables`: the labelled candidate table of each variant (columns `event_id`,
`frame_idx`, `t` are used). `evs`: the events of each variant; from `evs["synced"]` it takes the
ids of the passes and shots that were moved onto a kick (`synced` is True).

**Returns** a dict of counts over those events:

| Key | Meaning |
| --- | --- |
| `n_synced_pass_shot` | passes and shots that were moved onto a kick |
| `n_matched_synced` | of these, labelled on some candidate in the `synced` table |
| `same_candidate` | `rawclock` labels the same candidate |
| `other_candidate_within_0.5s` | `rawclock` labels another candidate, at most 0.5 s away |
| `other_candidate_beyond_0.5s` | `rawclock` labels another candidate, further away |
| `no_candidate_in_rawclock` | the event has no candidate in `rawclock` |
| `n_matched_rawclock_only` | labelled in `rawclock`, without a candidate in `synced` |

The four middle counts add up to `n_matched_synced`.

```python run
events = pd.DataFrame({"event_id": ["e1", "e2", "e3", "e4", "e5", "e6", "e7"],
                       "label_name": ["pass"] * 5 + ["pass", "other"],
                       "synced": [True] * 5 + [False, False]})
# labelled candidates: (event_id, frame_idx, t)
synced_tab = pd.DataFrame([("e1", 100, 4.0), ("e2", 200, 8.0), ("e3", 300, 12.0), ("e4", 400, 16.0),
                           (None, 500, 20.0)], columns=["event_id", "frame_idx", "t"])
raw_tab = pd.DataFrame([("e1", 100, 4.0), ("e2", 210, 8.4), ("e3", 330, 13.2), (None, 400, 16.0),
                        ("e5", 500, 20.0)], columns=["event_id", "frame_idx", "t"])

out = B._variant_agreement({"synced": synced_tab, "rawclock": raw_tab},
                           {"synced": events, "rawclock": events})
for key, value in out.items():
    print(f"{key:28s} {value}")
```

Five events were moved onto a kick (`e6` was not, `e7` is not a pass or shot). `e1` sits on frame
100 in both tables. `e2` is on another candidate 0.4 s away, `e3` on one 1.2 s away. `e4` has a
candidate only in `synced`, `e5` only in `rawclock`.

**Used by:** `process_match` (report key `variant_agreement`); `_variant_summary` adds the counts
of all matches. In the committed report only 40.9% of the events are on the same candidate in both
variants, which is why scores of the two variants cannot be compared directly.

## ENTRY _event_location_check
line: 375
kind: function

An independent test of the synchronisation. Every event in the feed carries the pitch position
(`x`, `y`) where the annotator saw it. The synchronisation never reads these coordinates. If
moving an event onto a kick is right, the tracked ball should be closer to the annotated position
at the new time than at the old one.

**Inputs** `match` (raw events with `x`, `y`; ball position per frame) and `evs`, the events of
both variants as returned by `variant_events`.

**Returns** a dict: `n` (number of events used), `dist_aligned` and `dist_synced`, two lists with
the distance in metres between the annotated position and the ball, at the aligned time and at
the synchronised time. Only passes and shots that were moved onto a kick and have finite
coordinates are used.

```python run
m = toy_match()
cand = find_candidates(m)
evs, _ = B.variant_events(m, cand)
out = B._event_location_check(m, evs)

moved = evs["synced"][evs["synced"]["synced"]]
print("moved events:      ", moved["event_id"].tolist())
print("shift in seconds:  ", moved["sync_shift_s"].round(2).tolist())
print("n:", out["n"])
print("dist_aligned (m):  ", np.round(out["dist_aligned"], 2))
print("dist_synced (m):   ", np.round(out["dist_synced"], 2))
```

In the toy feed every pass is annotated at the spot where it is kicked. Pass `1a` is logged 1.2 s
late; by then the ball has rolled 12 m at 10 m/s. The passes of period 2 are 0.48 s late after
alignment, which is 4.8 m. After the synchronisation all distances are 0. On the real match:

```python run
m = load_match("J03WPY")
cand = find_candidates(m)
out = B._event_location_check(m, B.variant_events(m, cand)[1 - 1])
print("moved passes and shots:", out["n"])
print("median distance at the aligned time:      %.2f m" % np.median(out["dist_aligned"]))
print("median distance at the synchronised time: %.2f m" % np.median(out["dist_synced"]))
```

**Used by:** `process_match` (report key `event_location`); `_variant_summary` pools the lists of
all matches and reports the two medians (4.73 m and 1.79 m in the committed report).

## ENTRY process_match
line: 397
kind: function

Does all the work for one match: builds the labelled candidate tables of both label variants and
measures everything the candidate-recall report needs. A *candidate* is a frame where the ball's
movement changes abruptly while a player is close; the two *label variants* (`synced` and
`rawclock`) are two ways to put the event feed on the tracking clock before events and candidates
are matched.

**Inputs**

- `match`: tracking and events of one match.
- `config`: detector settings, default `CandidateConfig()`.
- `with_features`: add the feature columns.
- `sweep`: also run the detector with the alternative settings in `SWEEP`.
- `tolerances`: overrides for the labelling tolerance per variant, for example
  `{"rawclock": 0.5}`. Defaults: 0.5 s for `synced`, 1.0 s for `rawclock`.

**Returns** `(tables, events, report)`. `tables` and `events` are dicts with the keys `"synced"`
and `"rawclock"`. `report` is a dict of plain numbers and lists.

**How it works.**

1. `find_candidates`, then `_add_features`.
2. `variant_events` gives the events of both variants and the per-period offsets.
3. `labels.label_candidates` labels the same base table once per variant; `_assert_same_base`
   checks that only the label columns differ.
4. Three more versions of the events are built for the report only: on the raw clock (no
   offset), with a time-only offset (no check that the passer is at the ball) and with a slowly
   varying offset.
5. `_recall_rows` on five clocks and `_matching_rows` on three.
6. The sweep: for each of the 7 settings in `SWEEP` the detector runs again and two things are
   counted. First, passes and shots on the aligned clock with a candidate within 0.5 s and 1.0 s.
   Second, synchronised kicks with a candidate within 0.12 s and 0.25 s (*kick recall*). The
   events stay those of the default setting; only the candidates change.
7. `_variant_agreement`, `_event_location_check`, `_clock_crossfit`, `_miss_analysis`,
   `_restart_rows`.

| Report key | Content |
| --- | --- |
| `match_id`, `n_frames`, `n_candidates` | sizes |
| `candidates_per_label` | per variant, candidates per class |
| `events_per_type`, `events_per_class` | feed rows per raw type; scoring events per class |
| `n_scoring_events...` (4 keys) | ball-contact events in the feed, how many lie outside the tracked frames, how many were merged with a co-timed event, and how many remain |
| `offsets_s` | the per-period offsets used for the labels (keys are strings) |
| `offsets_time_only_s`, `offset_per_match_s`, `offset_profile`, `local_offset_range_s` | diagnostic offsets, not used for labels |
| `recall` | `_recall_rows` for `raw`, `aligned`, `diag_aligned_time_only`, `diag_local_offset`, `synced` |
| `matching` | `_matching_rows` for `raw`, `aligned`, `synced` |
| `sync_counts`, `sync_abs_shifts` | passes and shots moved onto a kick, and by how many seconds |
| `variant_agreement`, `event_location`, `clock_crossfit`, `misses`, `restarts` | outputs of the helpers of the same name |
| `sweep` | one row per setting, empty when `sweep=False` |
| `features_added`, `seconds_candidates`, `seconds_total` | bookkeeping |

```python run
m = toy_match()
tables, evs, rep = B.process_match(m, with_features=False)
print("tables:", {v: t.shape for v, t in tables.items()})
print("events:", {v: e.shape for v, e in evs.items()})
for key in ("n_candidates", "events_per_type", "n_scoring_events", "events_per_class", "offsets_s",
            "sync_counts", "sync_abs_shifts"):
    value = rep[key]
    print(f"{key}: {np.round(value, 2).tolist() if key == 'sync_abs_shifts' else value}")
for v, counts in rep["candidates_per_label"].items():
    print(f"candidates_per_label[{v}]: {counts}")
al = pd.DataFrame(rep["recall"]["aligned"])
print("recall rows on the aligned clock for pass+shot:")
print(al[al["label_name"] == "pass+shot"].to_string(index=False))
```

The feed has 7 rows; the substitution is not a ball contact, so 6 scoring events remain. All four
passes were moved onto a kick, by 1.2 s, 0 s and twice 0.48 s. On the aligned clock one pass has a
candidate within 0.25 s and three within 0.5 s or 1.0 s.

The sweep rows of the real match `J03WPY`:

```python run
m = load_match("J03WPY")
tables, evs, rep = B.process_match(m)
print("table shape:", tables["synced"].shape, "| features added:", rep["features_added"])
print(pd.DataFrame(rep["sweep"]).drop(columns=["config"]).to_string(index=False))

committed = json.loads(Path("results/candidate_recall.json").read_text())["per_match"][0]
print("same as the committed report for", committed["match_id"], ":",
      all(rep[k] == committed[k] for k in ("n_candidates", "candidates_per_label", "offsets_s")))
```

A lower acceleration threshold gives more candidates and a little more recall. The kick recall
hardly moves, because nearly every kick the synchronisation found already has a candidate. The
row "no ball-in-play filter" equals the default: widening the in-play margin beyond the default
0.4 s adds no candidate in this match.

**Used by:** `run`, once per match.

**Watch out:** the report mixes clocks on purpose. The keys `misses`, `restarts`, `sweep` and
`clock_crossfit` are measured on the aligned clock (per-period offset only), because recall
against synchronised times is high partly by construction.

## ENTRY _sum_rows
line: 516
kind: function

Stacks the recall counts of all matches into one table and adds a pooled row group for all
matches together. Each match report holds lists of count rows (`tolerance_s`, `label_name`,
`n_events`, `n_matched`) under `report[kind][clock]`, where `kind` is `"recall"` or `"matching"`
and `clock` names the event clock (for example `"aligned"`).

**Returns** a DataFrame with the rows of every match (column `match_id`), followed by rows with
`match_id = "ALL"` that hold the sums per tolerance and class, and a new column
`recall = n_matched / n_events`. The share is NaN where a class has no events.

```python run
def rows(n_pass, hit_pass, n_shot, hit_shot):
    return [{"tolerance_s": 0.5, "label_name": "pass", "n_events": n_pass, "n_matched": hit_pass},
            {"tolerance_s": 0.5, "label_name": "shot", "n_events": n_shot, "n_matched": hit_shot}]

reports = [{"match_id": "A", "recall": {"aligned": rows(10, 7, 0, 0)}},
           {"match_id": "B", "recall": {"aligned": rows(30, 27, 2, 1)}}]
print(B._sum_rows(reports, "recall", "aligned").to_string(index=False))
```

The pooled pass recall is 34 / 40 = 0.85: counts are added, so the larger match weighs more. The
mean of the two match recalls would be 0.80. Match A has no shots, so its shot recall is NaN and
does not disturb the pooled row.

**Used by:** `summarise`, for every clock of `recall` and `matching`.

## ENTRY _variant_summary
line: 529
kind: function

Builds the part of the report that describes the two label variants side by side. `synced` and
`rawclock` are two ways to put the event feed on the tracking clock; `synced` also moves each
pass and shot onto its player's kick. The summary says, for each variant at its own tolerance,
how many events have a candidate, and it describes the synchronisation: how many events were
moved, how far, and whether the two variants label the same candidates.

**Inputs** `reports` (the per-match reports of `process_match`), `recall` and `matching` (dicts
from clock name to the DataFrame of `_sum_rows`) and `tols` (tolerance per variant).

**Returns** a dict with five keys:

| Key | Content |
| --- | --- |
| `synced`, `rawclock` | `tolerance_s`; `rows`: the recall and matching rows at that tolerance, each tagged with `measure` = `candidate_recall` or `matching_rate`; `candidates_per_label` per match |
| `sync` | search window, passes and shots moved (`counts`, `share_synced`), median and 90th percentile of the absolute shift in seconds, share of shifts over 1 s, and the same per match |
| `agreement` | the counts of `_variant_agreement` added over the matches |
| `event_location` | number of moved events and the median distance in metres from the annotated event position to the ball, before and after the move |

For `rawclock` the rows come from the `aligned` clock (per-period offset only), which is the
clock that variant uses.

```python run
_, _, rep = B.process_match(toy_match(), with_features=False)
recall = {c: B._sum_rows([rep], "recall", c) for c in rep["recall"]}
matching = {c: B._sum_rows([rep], "matching", c) for c in rep["matching"]}
vs = B._variant_summary([rep], recall, matching, B.VARIANT_TOLERANCE_S)
print("keys:", list(vs))

for v in ("synced", "rawclock"):
    rows = pd.DataFrame(vs[v]["rows"])
    wide = rows[rows["match_id"] == "ALL"].pivot(index="label_name", columns="measure",
                                                 values="recall")
    print(f"\n{v}, tolerance {vs[v]['tolerance_s']} s:")
    print(wide.loc[["pass", "other", "all"]].round(2))

sync = vs["sync"]
print("\nmoved:", sync["counts"], "| share:", sync["share_synced"])
print("abs shift: median %.2f s, 90th percentile %.2f s, share over 1 s %.2f"
      % (sync["abs_shift_median_s"], sync["abs_shift_p90_s"], sync["share_abs_shift_over_1s"]))
print("event_location:", vs["event_location"])
```

The toy match has four passes, all moved. Their absolute shifts are 1.2, 0, 0.48 and 0.48 s, so
the median is 0.48 s and one of four is over 1 s. There are no shots, so that share is NaN. With
`synced` labels every pass has its own candidate; with `rawclock` three of four.

**Used by:** `summarise` (key `variants` of the summary).

## ENTRY summarise
line: 596
kind: function

Turns the list of per-match reports into the one summary that is written to
`results/candidate_recall.json` and rendered to `results/candidate_recall.md`. Everything that is
pooled over matches is pooled here, by adding counts and dividing once.

**Inputs** `reports` (one dict per match from `process_match`), `config` (the detector settings,
stored in the summary) and `tolerances` (optional overrides of the tolerance per variant).

**Returns** a dict:

| Key | Content |
| --- | --- |
| `variant_tolerance_s`, `offset_tolerance_s`, `candidate_config`, `label_clock`, `event_type_to_class` | settings and descriptions |
| `variants` | output of `_variant_summary` |
| `decision_rule` | the tolerance rule, see below |
| `recall`, `matching` | per clock, all rows of `_sum_rows` as records |
| `sweep` | per detector setting: mean and maximum number of candidates per match, pooled recall for passes and shots at 0.5 s and 1.0 s, pooled kick recall at 0.12 s and 0.25 s |
| `misses_summary` | output of `_miss_summary` on the misses of all matches |
| `recall_by_restart_type` | per set-piece type: events, recall, share with a restart nearby, median lag, share with a candidate at the restart |
| `clock_crossfit` | per clock model: held-out passes and their recall at 0.5 s and 1.0 s |
| `per_match` | each match report without its long lists |
| `_recall_frames`, `_matching_frames` | the `_sum_rows` DataFrames, kept for the renderers and left out of the JSON |

**The decision rule.** The project plan said: label with a tolerance of 0.5 s, and if fewer than
80% of the passes and shots then get a candidate of their own, widen the tolerance to 1 s.
`summarise` reads the pooled one-to-one matching rate for `pass+shot` on the aligned clock at
0.5 s and stores it with the verdict (`triggered`, `recommended_tolerance_s`). The rule only
reports. The tolerances actually used are fixed in `VARIANT_TOLERANCE_S`.

```python run
_, _, rep = B.process_match(toy_match(), with_features=False)
summary = B.summarise([rep], CandidateConfig())
print("keys:", ", ".join(summary))
rule = summary["decision_rule"]
print("\ndecision rule:", {k: v for k, v in rule.items() if k != "rule"})
print("sweep, first setting:", {k: v for k, v in summary["sweep"][0].items() if k != "config"})
print("restart types:")
print(pd.DataFrame(summary["recall_by_restart_type"]).round(2).T.to_string(header=False))
```

In the toy match three of four passes get their own candidate at 0.5 s on the aligned clock. 75%
is under 80%, so the rule triggers and recommends 1.0 s. The committed summary of the seven real
matches has the same keys:

```python run
committed = json.loads(Path("results/candidate_recall.json").read_text())
_, _, rep = B.process_match(toy_match(), with_features=False)
summary = B.summarise([rep], CandidateConfig())
print("same keys as the committed JSON:", list(B._jsonable(summary)) == list(committed))
print("matches in the committed JSON:", [r["match_id"] for r in committed["per_match"]])
print("committed decision rule:", {k: v for k, v in committed["decision_rule"].items() if k != "rule"})
print("committed held-out clock check:")
print(pd.DataFrame(committed["clock_crossfit"]).round(3).to_string(index=False))
```

**Used by:** `run`; the tests call it directly.

**Watch out:** the list of clocks is taken from the first report, so all reports must come from
the same version of `process_match`. With an empty list the function raises `IndexError`.

## ENTRY summarise.pick
line: 605
kind: nested

A lookup helper defined inside `summarise`. It reads one recall value out of a `_sum_rows` table:
the row with the given `match_id`, tolerance and class. The tolerance is compared with
`np.isclose`, so 0.5 matches a stored 0.5 regardless of float noise. If no row matches it
returns NaN.

`summarise` calls it twice, for the pooled matching rate of passes and shots on the aligned clock
at 0.5 s and at 1.0 s, the two numbers of the decision rule. It cannot be imported, so the example
uses a copy of its body.

```python run
def pick(df, mid, tol, cls):  # copy of the nested function
    sel = df[(df["match_id"] == mid) & np.isclose(df["tolerance_s"], tol) & (df["label_name"] == cls)]
    return float(sel["recall"].iloc[0]) if len(sel) else float("nan")

_, _, rep = B.process_match(toy_match(), with_features=False)
df = B._sum_rows([rep], "matching", "aligned")
print(df[df["label_name"] == "pass+shot"].to_string(index=False))
print("pick(df, 'ALL', 0.5, 'pass+shot') ->", pick(df, "ALL", 0.5, "pass+shot"))
print("pick(df, 'ALL', 0.25, 'pass+shot') ->", pick(df, "ALL", 0.25, "pass+shot"))
```

The matching rows exist for 0.5 s and 1.0 s only, so asking for 0.25 s gives NaN.

**Used by:** `summarise` only.

## ENTRY _miss_summary
line: 711
kind: function

Condenses the list of missed passes and shots into a handful of counts. A *miss* is a pass or
shot without a candidate within 0.5 s on the aligned clock; `_miss_analysis` produces one row per
miss. The counts answer the question "are the misses the detector's fault or the timestamp's?".

**Input** a DataFrame of the `_miss_analysis` rows of all matches.

**Returns** `{"n": 0}` for an empty table, otherwise:

| Key | Meaning |
| --- | --- |
| `n` | number of misses |
| `by_class`, `by_set_piece` | misses per class and per set-piece type (`open play` if none) |
| `kick_found_within_3s` | the synchronisation found a kick by the event's own player |
| `kick_found_and_candidate_at_kick` | ... and a candidate lies within 0.25 s of that kick: the timestamp is off, the detector is fine |
| `kick_found_no_candidate_at_kick` | ... and no candidate is there: a detector miss |
| `no_kick_by_event_player_within_3s` | no such kick: undecided |
| `kick_offset_abs_median_s` | median distance in seconds between event time and kick, over the misses with a kick |
| `headers_or_aerial_at_kick` | misses with a kick at which the ball is higher than 1.2 m |
| `nearest_candidate_s_quantiles` | 25%, 50%, 75%, 90% quantiles of the time to the nearest candidate |

```python run
misses = pd.DataFrame(
    [("pass", None, 0.8, True, True, -0.8, 0.1),
     ("pass", "THROW_IN", 1.4, True, True, 1.4, 1.6),
     ("shot", None, 0.6, True, False, 0.3, 0.2),
     ("pass", None, 2.0, False, False, 0.0, np.nan),
     ("pass", "CORNER_KICK", 1.1, False, False, 0.0, np.nan)],
    columns=["label_name", "set_piece_type", "nearest_cand_s", "kick_found", "cand_at_kick",
             "kick_offset_s", "kick_ball_z"])
print(misses.to_string(index=False), "\n")
for key, value in B._miss_summary(misses).items():
    print(f"{key:34s} {value}")
print("empty table ->", B._miss_summary(pd.DataFrame()))
```

Three of the five misses have a kick; two of those have a candidate at the kick. The median of
the absolute kick offsets 0.8, 1.4 and 0.3 is 0.8 s. One kick is aerial (ball at 1.6 m). In the
committed report of the seven matches, 1,694 of 2,005 misses have a candidate at the kick.

**Used by:** `summarise` (key `misses_summary`).

## ENTRY _pct
line: 735
kind: function

Formats a share between 0 and 1 as a percentage with one decimal for the report tables. NaN and
infinity become `"n/a"`, which happens for classes without events.

```python run
for x in (0.678325, 1.0, 0.0, float("nan")):
    print(f"_pct({x}) -> {B._pct(x)!r}")
```

**Used by:** `_recall_matrix`, `_variant_markdown`, `render_markdown`, `_print_recall_table`.

## ENTRY _md_table
line: 739
kind: function

Renders a DataFrame as a Markdown table: a header row with the column names, a separator row, and
one row per DataFrame row. Values are converted with `str`, so numbers should be formatted before.
The index is not printed.

```python run
df = pd.DataFrame({"match": ["J03WPY", "ALL"], "recall 0.5 s": ["66.6%", "67.8%"], "events": [917, 6233]})
print(B._md_table(df))
```

**Used by:** every table in `_variant_markdown` and `render_markdown`.

## ENTRY _recall_matrix
line: 747
kind: function

Picks the recall values of one class out of a `_sum_rows` table and formats them for printing: one
list of percentage strings per match, one string per requested tolerance.

**Inputs** `df` (a table from `_sum_rows` with `match_id`, `tolerance_s`, `label_name`,
`recall`), `cls` (a class name such as `"pass+shot"`) and `tols` (tolerances in seconds).

**Returns** a dict from match id to a list of strings, in the order of the seven match ids in
`schema.MATCH_IDS`, followed by `"ALL"`.

```python run
def rows(counts):  # counts: {tolerance: (n_events, n_matched)}
    return [{"tolerance_s": t, "label_name": "pass+shot", "n_events": n, "n_matched": k}
            for t, (n, k) in counts.items()]

reports = [{"match_id": "J03WMX", "recall": {"aligned": rows({0.5: (30, 27), 1.0: (30, 30)})}},
           {"match_id": "J03WPY", "recall": {"aligned": rows({0.5: (10, 7), 1.0: (10, 9)})}},
           {"match_id": "TOY", "recall": {"aligned": rows({0.5: (4, 3), 1.0: (4, 3)})}}]
df = B._sum_rows(reports, "recall", "aligned")
print(B._recall_matrix(df, "pass+shot", (0.5, 1.0)))
print(B._recall_matrix(df, "shot", (0.5, 1.0)))
```

`J03WPY` comes first because that is its place in `MATCH_IDS`. The class `shot` has no rows, so
the result is empty.

**Used by:** `_variant_markdown`, `render_markdown` and `_print_recall_table`.

**Watch out:** a match whose id is not one of the seven in `MATCH_IDS` is left out without a
message (`TOY` above), although its counts are part of the `ALL` row: 44 events, 37 hits. A
tolerance that is not in the table raises `IndexError`.

## ENTRY _variant_markdown
line: 759
kind: function

Writes the section "Label variants" of the Markdown report. That section explains the two label
variants (`synced`: passes and shots moved onto their player's kick, tolerance 0.5 s; `rawclock`:
per-period clock offset only, tolerance 1.0 s) and compares them in numbers.

**Input** the summary dict of `summarise`. **Returns** a list of strings: paragraphs, table
blocks and empty strings; `render_markdown` joins them with newlines.

**What it writes, in order:**

1. A paragraph that defines both variants, with the constants of the kick search taken from
   `labels.py`.
2. A caveat: recall against synchronised times is high partly by construction, because the
   synchronisation moves labels onto kick-like moments, which the detector also looks for. A small
   table gives the numbers that do not have this problem: recall on the raw and aligned clock,
   and kick recall (only if the sweep was run).
3. Recall and one-to-one matching rate per class at each variant's tolerance, pooled.
4. The same for passes and shots per match, with the number of candidates per label.
5. Synchronisation statistics: how many passes and shots were moved, the size of the shifts, the
   event-location check, and a table per match.
6. A table of where `rawclock` puts the label of an event that `synced` moved.
7. One sentence on the tolerance rule.

```python run
m = load_match("J03WPY")
_, _, rep = B.process_match(m, with_features=False)
lines = B._variant_markdown(B.summarise([rep], CandidateConfig()))
print(len(lines), "strings. Headings:")
print("\n".join(s for s in lines if s.startswith("#")))
start = lines.index("### Per class, all matches, at each variant's tolerance")
print("\nOne of the sections:")
print("\n".join(clip(s) for s in lines[start:start + 5]))
start = lines.index("### Synchronisation statistics (synced variant)")
print("\n".join(clip(s) for s in lines[start + 2:start + 4]))
```

With one match, "all matches" means `J03WPY` alone. The committed
`results/candidate_recall.md` shows the same section for all seven matches.

**Used by:** `render_markdown`.

**Watch out:** the last sentence always reads "(< 80%: triggered) ... hence the rawclock variant
uses 1.0 s". The words are fixed and do not look at `decision_rule["triggered"]`. On data where
the rule does not trigger the sentence is wrong, as on a toy match whose events are all on time:

```python run
on_time = [(i, p, {6.2: 5.0, 5.8: 5.0, 15.8: 15.0}.get(t, t), *rest) for i, p, t, *rest in TOY_EVENTS]
_, _, rep = B.process_match(toy_match(events=on_time), with_features=False)
summary = B.summarise([rep], CandidateConfig())
print("decision rule triggered:", summary["decision_rule"]["triggered"])
sentence = B._variant_markdown(summary)[-2]
print(sentence[:96])
print(sentence[96:])
```

## ENTRY render_markdown
line: 924
kind: function

Turns the summary of `summarise` into the text of `results/candidate_recall.md`, the
human-readable candidate-recall report. It only formats: every number is taken from the summary.

**Input** the summary dict, including the private keys `_recall_frames` and `_matching_frames`.
**Returns** one string of Markdown.

**Sections, in order:**

1. Title and a paragraph that defines the terms (candidate recall, label matching rate, the raw,
   aligned and synced clocks, the target of 95% of passes and shots within 0.5 s).
2. "Label variants", from `_variant_markdown`.
3. "Detector-independent view": recall and matching rate on the raw and aligned clock, and the
   tolerance decision rule with its verdict.
4. Passes and shots per match, then all classes pooled.
5. The clock offsets per match with their diagnostics.
6. "Label clocks compared", and the held-out check if the summary has one.
7. The threshold trade-off (one row per `SWEEP` setting) and the chosen detector settings.
8. Scoring events per match.
9. Passes and shots by restart type, if any; the misses, if any.
10. The mapping from event type to class.

```python run
m = load_match("J03WPY")
_, _, rep = B.process_match(m, with_features=False)
md = B.render_markdown(B.summarise([rep], CandidateConfig()))
heads = [s for s in md.splitlines() if s.startswith("#")]
print(len(md.splitlines()), "lines,", len(heads), "headings:")
print("\n".join(heads))

committed = Path("results/candidate_recall.md").read_text().splitlines()
print("\nsame headings as the committed report:", heads == [s for s in committed if s.startswith("#")])
```

One of its tables, for this single match:

```python run
m = load_match("J03WPY")
_, _, rep = B.process_match(m, with_features=False)
md = B.render_markdown(B.summarise([rep], CandidateConfig())).splitlines()
start = md.index("## Passes and shots by restart type (aligned clock)")
print("\n".join(clip(s) for s in md[start + 4:start + 13]))
```

**Used by:** `run`, which writes the string to `results_dir / "candidate_recall.md"`; the tests
call it on a synthetic match.

**Watch out:** per-match rows exist only for matches whose id is in `schema.MATCH_IDS` (see
`_recall_matrix`). For any other match the per-match tables show the `ALL` row only.

## ENTRY _jsonable
line: 1203
kind: function

Prepares the summary for `json.dumps`. The summary contains numpy numbers, NaN values and two
DataFrames, none of which the JSON writer accepts as they are.

**How it works.** It walks through the object recursively:

- dict: keys become strings, and keys that start with an underscore are dropped (this removes
  `_recall_frames` and `_matching_frames`);
- list or tuple: becomes a list;
- numpy integer: becomes `int`;
- float (Python or numpy): rounded to 6 decimals; NaN and infinity become `None`;
- numpy bool: becomes `bool`; `pd.NA` becomes `None`;
- anything else is returned unchanged.

```python run
raw = {
    "n": np.int64(7),
    "recall": np.float64(0.6783251234),
    "share_shot": float("nan"),
    "triggered": np.bool_(True),
    "tolerances": (0.25, 0.5),
    1: {"offset": -0.32000000000000006},
    "_recall_frames": pd.DataFrame({"a": [1]}),
}
clean = B._jsonable(raw)
print(clean)
print(json.dumps(clean))
```

**Used by:** `run`, right before writing `candidate_recall.json`.

## ENTRY load_dataset
line: 1225
kind: function

Reads the two tables of one label variant back from disk: the candidate table (one row per
candidate with features and label) and the table of scoring events. The file names per variant
are in `VARIANT_FILES`.

| Variant | Candidate table | Events |
| --- | --- | --- |
| `synced` (default) | `dataset.parquet` | `events_labelled.parquet` |
| `rawclock` | `dataset_rawclock.parquet` | `events_labelled_rawclock.parquet` |

**Inputs** `data_dir` (default `data`) and `variant`. An unknown variant raises `ValueError`.

The example first writes the four files for the real match `J03WPY` into a temporary folder with
`run`, then reads them back.

```python run
tmp = Path(tempfile.mkdtemp())
B.run(["J03WPY"], sweep=False, out_dir=tmp, results_dir=tmp)
for variant in ("synced", "rawclock"):
    ds, ev = B.load_dataset(tmp, variant)
    print(f"{variant:8s} dataset {ds.shape}, events {ev.shape},",
          "passes among the candidates:", int((ds["label_name"] == "pass").sum()))
try:
    B.load_dataset(tmp, "raw")
except ValueError as e:
    print("ValueError:", e)
```

**Used by:** nothing in the repository. `run_experiments.py` reads the same files through its own
copy of the file-name table.

## ENTRY _setup_logging
line: 1235
kind: function

Configures where the progress messages of this module go: to the terminal and to a log file.

**How it works.** It creates the folder of `log_path` if needed, sets the module's logger
(`tracking_events.build_dataset`) to level INFO, removes any handlers the logger already has, and
adds two: one that writes to standard output and one that writes to `log_path`. Both format a
line as `HH:MM:SS message`. It also stops the messages from travelling on to the root logger, so
they are not printed twice.

```python run
import contextlib
import io

tmp = Path(tempfile.mkdtemp())
log_path = tmp / "logs" / "build.log"  # the folder does not exist yet
terminal = io.StringIO()               # stands in for the terminal


def without_time(text):
    return [line.split(" ", 1)[1] for line in text.splitlines()]


with contextlib.redirect_stdout(terminal):
    B._setup_logging(log_path)
    B.log.info("J03WPY: %d candidates", 2340)
    B.log.warning("WARNING: features unavailable")
print("terminal:", without_time(terminal.getvalue()))
print("log file:", without_time(log_path.read_text()))
print("handlers:", [type(h).__name__ for h in B.log.handlers], "| propagate:", B.log.propagate)

with contextlib.redirect_stdout(terminal):
    B._setup_logging(log_path)
print("after a second call:", len(B.log.handlers), "handlers | log file empty:",
      log_path.read_text() == "")
```

**Used by:** `main`.

**Watch out:** the log file is opened in write mode, so each call starts an empty file. Without
this function (for example when `run` is called from Python) INFO messages are not shown at all.

## ENTRY run
line: 1246
kind: function

Builds the dataset for a list of matches and writes all outputs. This is the function behind
`make dataset`; `main` only translates the command line into its arguments.

**Inputs**

- `match_ids`: the matches to process (default: all seven).
- `with_features`, `sweep`: passed on to `process_match`.
- `data_dir`: where the cached matches are read from.
- `out_dir`: where the parquet files go (default: `data_dir`).
- `results_dir`: where the report goes.
- `config`: detector settings; `tolerances`: overrides of the tolerance per label variant.

**Returns** the summary dict of `summarise`.

**How it works.**

1. For each match: `load_match`, then `process_match`. The tables and events of both variants
   and the report are kept; one progress line is logged.
2. Concatenates the tables of all matches per variant and runs `_assert_same_base` on the result.
3. Writes four parquet files: `dataset.parquet` and `events_labelled.parquet` for `synced`,
   `dataset_rawclock.parquet` and `events_labelled_rawclock.parquet` for `rawclock`.
4. `summarise`, then `candidate_recall.json` (through `_jsonable`) and `candidate_recall.md`
   (through `render_markdown`).
5. `_print_recall_table` logs the headline numbers.

The example runs the real match `J03WPY` and sends every output to a temporary folder.

```python run
tmp = Path(tempfile.mkdtemp())
summary = B.run(["J03WPY"], out_dir=tmp / "data", results_dir=tmp / "results")

for path in sorted(tmp.rglob("*.*")):
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        print(f"{path.parent.name}/{path.name:33s} {df.shape[0]:5d} rows x {df.shape[1]} columns")
    else:
        print(f"{path.parent.name}/{path.name:33s} {len(path.read_text().splitlines()):5d} lines")

written = json.loads((tmp / "results" / "candidate_recall.json").read_text())
print("matches in the JSON:", [r["match_id"] for r in written["per_match"]])
print("recall of passes and shots at 0.5 s, aligned clock: %.3f" % written["sweep"][0]["recall_pass_shot_0.5"])
print("returned summary has the extra keys:", [k for k in summary if k.startswith("_")])
```

Both dataset files have 2,340 rows (the candidates of this match) and the same 50 columns: 4 key
columns, 9 `cand_*` columns, 33 features and 4 label columns. Both event files have the same
1,361 scoring events, at different times.

**Used by:** `main`, and the `load_dataset` example above.

**Watch out:** a run on a subset of the matches overwrites the dataset files and the report in
the target folders with the subset. Pass `out_dir` and `results_dir` when experimenting.

## ENTRY _print_recall_table
line: 1324
kind: function

Logs the headline numbers of the summary as fixed-width text, so that the terminal and the log
file show the result of a run without opening the report. It writes through the module's logger
at level INFO and returns nothing.

**What it logs:**

1. A table with one line per match and one for `ALL`: candidate recall for passes and shots on
   the raw clock and on the aligned clock at 0.25, 0.5 and 1.0 s, and the one-to-one matching
   rate on the aligned clock at 0.5 and 1.0 s. These numbers do not depend on the
   synchronisation.
2. For each label variant at its own tolerance: recall and matching rate for pass, shot and
   other, and both for passes and shots together.
3. One line on the synchronisation (share of passes and shots moved, size of the shifts), the
   agreement counts of the two variants, and the verdict of the tolerance rule.

```python run
import io
import logging

m = load_match("J03WPY")
_, _, rep = B.process_match(m, with_features=False, sweep=False)
summary = B.summarise([rep], CandidateConfig())

buffer = io.StringIO()
B.log.addHandler(logging.StreamHandler(buffer))
B.log.setLevel(logging.INFO)
B._print_recall_table(summary)
print("\n".join(clip(line) for line in buffer.getvalue().splitlines()))
```

Read the first table like this: on the raw clock 34.1% of the passes and shots of `J03WPY` have
a candidate within 0.25 s, 64.3% within 0.5 s and 89.2% within 1.0 s. The `synced` variant
reaches 93.9% at 0.5 s for passes and shots.

**Used by:** `run`, as its last step.

**Watch out:** matches whose id is not in `schema.MATCH_IDS` get no line of their own; only `ALL`
is printed for them.

## ENTRY _print_recall_table.g
line: 1366
kind: nested

A lookup helper defined inside the loop of `_print_recall_table`. For the match that is being
printed, it returns one cell of the variant table: the value of one measure (`"candidate_recall"`
or `"matching_rate"`) for one class, formatted as a percentage, or `"n/a"` if there is no such
row. The rows of the current match are bound as the default argument `x`, so each pass of the
loop gets its own copy of the helper. The example uses a copy of its body.

```python run
_, _, rep = B.process_match(toy_match(), with_features=False, sweep=False)
summary = B.summarise([rep], CandidateConfig())
df = pd.DataFrame(summary["variants"]["rawclock"]["rows"])
x = df[df["match_id"] == "ALL"]
print(x[["measure", "label_name", "n_events", "n_matched", "recall"]].to_string(index=False))


def g(meas, c, x=x):  # copy of the nested function
    y = x[(x["measure"] == meas) & (x["label_name"] == c)]["recall"]
    return B._pct(float(y.iloc[0])) if len(y) else "n/a"


print("g('candidate_recall', 'pass') ->", g("candidate_recall", "pass"))
print("g('matching_rate', 'other')   ->", g("matching_rate", "other"))
print("g('matching_rate', 'shot')    ->", g("matching_rate", "shot"))
print("g('matching_rate', 'header')  ->", g("matching_rate", "header"))
```

The toy match has no shots, so the shot recall is NaN and prints as `n/a`, the same text as for
a class that does not exist.

**Used by:** `_print_recall_table` only.

## ENTRY main
line: 1396
kind: function

The command-line entry point: `python -m tracking_events.build_dataset`, which is what
`make dataset` runs. It parses the options, sets up logging, calls `run` and returns 0.

| Option | Default | Meaning |
| --- | --- | --- |
| `--matches` | all seven | comma-separated match ids |
| `--tolerance-synced` | 0.5 | labelling tolerance of the `synced` variant in seconds |
| `--tolerance-rawclock` | 1.0 | labelling tolerance of the `rawclock` variant in seconds |
| `--no-features` | off | leave out the feature columns |
| `--no-sweep` | off | skip the threshold trade-off |
| `--data-dir` | `data` | cached matches are read from here, and the parquet files are written here |
| `--results-dir` | `results` | folder for `candidate_recall.json` and `.md` |
| `--log` | `logs/p3_build_dataset.log` | log file |

The example runs one real match without the sweep. Every path points into a temporary folder; the
temporary data folder contains only a link to the cached match, so nothing is written into the
repository. The terminal output is captured, because its lines carry clock times.

```python run
import contextlib
import io
import os

tmp = Path(tempfile.mkdtemp())
(tmp / "data").mkdir()
os.symlink(Path("data/J03WPY").resolve(), tmp / "data" / "J03WPY")

argv = ["--matches", "J03WPY", "--no-sweep", "--data-dir", str(tmp / "data"),
        "--results-dir", str(tmp / "results"), "--log", str(tmp / "logs" / "build.log")]
terminal = io.StringIO()
with contextlib.redirect_stdout(terminal):
    code = B.main(argv)

print("return code:", code)
print("files:", sorted(p.relative_to(tmp).as_posix() for p in tmp.rglob("*") if p.is_file()))
lines = [line.split(" ", 1)[1] for line in terminal.getvalue().splitlines()]
print(len(lines), "log lines. Those of the variant tables:")
start = next(i for i, line in enumerate(lines) if line.startswith("Variant synced"))
print("\n".join(clip(line) for line in lines[start:start + 8]))
```

**Used by:** the `__main__` block of the module, and through it `make dataset`.

**Watch out:**

- There is no option for a separate output folder. The four parquet files always go into
  `--data-dir`, so `--matches J03WPY` with the default folder replaces the full dataset by a
  one-match dataset.
- The module docstring advertises `--tolerance 0.5`. That option does not exist; the two options
  are `--tolerance-synced` and `--tolerance-rawclock`.

# TESTS tests/test_build_dataset.py

The tests run the per-match build on a small synthetic match where the right answer is known, and
once on a real cached match. The synthetic match has two periods of 30 s with two kicks each and
an event feed with two passes and one substitution per period.

- `_synthetic_match` — helper: builds a two-period match in which player P0 kicks the ball at 5 s and P1 at 15 s, with passes logged at 5.1 s and 15.0 s and a substitution at 25 s.
- `test_build_match_table_synthetic` — the table has the key and label columns, unique increasing frames and consistent label names; the substitution is dropped, and each of the four passes is matched to its own candidate in its own period within 0.5 s.
- `test_build_match_table_variants_and_tolerance_defaults` — `synced` and `rawclock` tables share everything except the labels, `rawclock` events are never moved while `synced` moves the pass logged 0.1 s late, the default tolerances are 0.5 s and 1.0 s, and an unknown variant name raises `ValueError`.
- `test_assert_same_base_detects_differences` — two tables that differ only in `label` pass the check; a difference in a `cand_*` column raises `AssertionError`.
- `test_process_match_report_synthetic` — the report counts 4 of 4 passes with a candidate at 0.5 s on the aligned clock, the first sweep row equals the default detector, and `summarise` plus `render_markdown` run on a single report and produce the expected sections.
- `test_integration_real_match` — on the real match `J03WN1` (skipped if not cached) both variants give 1,000 to 5,000 candidates with valid labels, every matched candidate is within its variant's tolerance of its event, no two moved events land on the same kick, and only passes and shots are moved.
