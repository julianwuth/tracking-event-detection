"""P3 build_dataset: per-match table on synthetic data, and an integration test on one match."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tracking_events import build_dataset as B
from tracking_events.schema import CLASS_NAMES, FPS, KEY_COLUMNS, MatchData

N = 750  # 30 s per period


def _synthetic_match() -> MatchData:
    """Two periods; ball kicked by player 0 at 5 s and 15 s, received by player 1 later."""
    frames, pxy, ball_all = [], [], []
    for p in (1, 2):
        vel = np.zeros((N, 2))
        vel[125:] = (10.0, 0.0)  # kick at 5 s
        vel[250:] = (0.0, 0.0)  # stopped at 10 s
        vel[375:] = (-8.0, 6.0)  # kick at 15 s
        vel[500:] = (0.0, 0.0)  # stopped at 20 s
        ball = np.vstack([np.zeros((1, 2)), np.cumsum(vel[:-1] / FPS, axis=0)])
        players = np.full((N, 2, 2), 40.0)
        players[:, 0] = ball[125] - [0.4, 0.0]
        players[:375, 1] = ball[250] + [0.3, 0.0]
        players[375:, 1] = ball[375] + [0.3, 0.0]
        frames.append(
            pd.DataFrame(
                {
                    "period_id": p,
                    "t": np.arange(N) / FPS,
                    "ball_x": ball[:, 0],
                    "ball_y": ball[:, 1],
                    "ball_z": 0.0,
                    "ball_alive": True,
                    "ball_owning_team": "home",
                }
            )
        )
        pxy.append(players)
        ball_all.append(ball)
    fr = pd.concat(frames, ignore_index=True)
    fr.insert(0, "frame_idx", np.arange(len(fr)))
    ev_rows = []
    for p in (1, 2):
        ev_rows += [
            (f"{p}a", p, 5.1, "pass", "home", "P0"),
            (f"{p}b", p, 15.0, "pass", "away", "P1"),
            (f"{p}c", p, 25.0, "substitution", "home", "P0"),
        ]
    ev = pd.DataFrame(
        ev_rows, columns=["event_id", "period_id", "t", "event_type", "team", "player_id"]
    )
    ev["frame_idx"] = np.round(ev["t"] * FPS).astype(int) + (ev["period_id"] - 1) * N
    ev["x"], ev["y"], ev["result"], ev["set_piece_type"] = 0.0, 0.0, None, None
    return MatchData(
        match_id="SYN",
        frames=fr,
        player_xy=np.concatenate(pxy).astype(np.float32),
        player_ids=("P0", "P1"),
        player_team=np.array(["home", "away"]),
        events=ev,
        meta={},
    )


def test_build_match_table_synthetic() -> None:
    m = _synthetic_match()
    table, ev = B.build_match_table(m, with_features=False)
    for c in (*KEY_COLUMNS, "label", "label_name", "event_id", "event_dt"):
        assert c in table.columns
    assert table["frame_idx"].is_monotonic_increasing and table["frame_idx"].is_unique
    assert set(table["label"]) <= set(range(len(CLASS_NAMES)))
    assert (table["label_name"] == [CLASS_NAMES[i] for i in table["label"]]).all()
    # 4 passes, substitution dropped, both kicks per period found and labelled
    assert len(ev) == 4 and set(ev["label_name"]) == {"pass"}
    matched = table.dropna(subset=["event_id"])
    assert len(matched) == 4 and matched["event_id"].is_unique
    assert set(matched["event_id"]) == set(ev["event_id"])
    assert (matched["event_dt"].abs() <= 0.5 + 1e-6).all()
    # every matched candidate lies in its event's period
    per = ev.set_index("event_id")["period_id"]
    assert (matched["period_id"].to_numpy() == per.loc[matched["event_id"]].to_numpy()).all()


def test_build_match_table_variants_and_tolerance_defaults() -> None:
    m = _synthetic_match()
    t_sync, ev_sync = B.build_match_table(m, with_features=False, label_clock="synced")
    t_raw, ev_raw = B.build_match_table(m, with_features=False, label_clock="rawclock")
    # same candidates; only label columns may differ
    B._assert_same_base({"synced": t_sync, "rawclock": t_raw})
    for ev in (ev_sync, ev_raw):
        for c in (
            "match_id",
            "event_id",
            "period_id",
            "t",
            "label_name",
            "t_raw",
            "t_aligned",
            "sync_shift_s",
            "synced",
        ):
            assert c in ev.columns
    assert not ev_raw["synced"].any() and (ev_raw["t"] == ev_raw["t_aligned"]).all()
    # the 5.1 s passes are logged 0.1 s after the kick at 5.0 s: synced moves them
    assert ev_sync["synced"].any()
    # default tolerances: 0.5 s synced, 1.0 s rawclock
    assert B.VARIANT_TOLERANCE_S == {"synced": 0.5, "rawclock": 1.0}
    assert (t_sync["event_dt"].dropna().abs() <= 0.5 + 1e-6).all()
    assert t_sync["event_id"].notna().sum() == 4  # all four synced passes labelled
    with pytest.raises(ValueError):
        B.build_match_table(m, with_features=False, label_clock="nope")


def test_assert_same_base_detects_differences() -> None:
    a = pd.DataFrame(
        {
            "t": [1.0, 2.0],
            "cand_x": [1, 2],
            "label": [0, 1],
            "label_name": ["no_event", "pass"],
            "event_id": [None, "e"],
            "event_dt": [np.nan, 0.1],
        }
    )
    b = a.copy()
    b["label"] = [1, 0]  # labels may differ
    B._assert_same_base({"synced": a, "rawclock": b})
    c = a.copy()
    c["cand_x"] = [1, 3]
    with pytest.raises(AssertionError):
        B._assert_same_base({"synced": a, "rawclock": c})


def test_process_match_report_synthetic() -> None:
    tables, evs, rep = B.process_match(_synthetic_match(), with_features=False, sweep=True)
    assert set(tables) == set(evs) == {"synced", "rawclock"}
    assert rep["n_candidates"] == len(tables["synced"]) == len(tables["rawclock"])
    al = pd.DataFrame(rep["recall"]["aligned"])
    row = al[(al["tolerance_s"] == 0.5) & (al["label_name"] == "pass+shot")].iloc[0]
    assert row["n_events"] == 4 and row["n_matched"] == 4
    assert rep["sweep"][0]["n_candidates"] == len(tables["synced"])
    summary = B.summarise([rep], B.CandidateConfig())
    md = B.render_markdown(summary)
    assert "Candidate recall" in md and "Label variants" in md and "by construction" in md
    assert summary["variants"]["sync"]["counts"]["pass"]["n"] == 4


@pytest.mark.skipif(not Path("data/J03WN1/frames.parquet").exists(), reason="cache missing")
def test_integration_real_match() -> None:
    from tracking_events.data import load_match

    m = load_match("J03WN1")
    for clock, tol in (("synced", 0.5), ("rawclock", 1.0)):
        table, ev = B.build_match_table(m, with_features=False, label_clock=clock)
        assert list(table.columns[:4]) == list(KEY_COLUMNS)
        assert table["label"].between(0, len(CLASS_NAMES) - 1).all()
        assert table["frame_idx"].is_unique
        assert 1000 <= len(table) <= 5000
        matched = table.dropna(subset=["event_id"])
        assert matched["event_id"].is_unique
        ev_t = ev.set_index("event_id")["t"]
        dt = matched["t"].to_numpy() - ev_t.loc[matched["event_id"]].to_numpy()
        assert np.all(np.abs(dt) <= tol + 1e-6)
        np.testing.assert_allclose(dt, matched["event_dt"].to_numpy())
        assert set(ev["label_name"]) <= {"pass", "shot", "other"}
        assert {"t_raw", "t_aligned", "sync_shift_s", "synced", "frame_idx"} <= set(ev.columns)
        # synchronised events never collide on one kick
        s = ev[ev["synced"]]
        assert not s.duplicated(["period_id", "frame_idx"]).any()
        # only passes and shots move
        assert set(s["label_name"]) <= {"pass", "shot"}
