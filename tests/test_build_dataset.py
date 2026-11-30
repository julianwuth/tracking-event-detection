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


def test_process_match_report_synthetic() -> None:
    table, _ev, rep = B.process_match(_synthetic_match(), with_features=False, sweep=True)
    assert rep["n_candidates"] == len(table)
    al = pd.DataFrame(rep["recall"]["aligned"])
    row = al[(al["tolerance_s"] == 0.5) & (al["label_name"] == "pass+shot")].iloc[0]
    assert row["n_events"] == 4 and row["n_matched"] == 4
    assert rep["sweep"][0]["n_candidates"] == len(table)
    summary = B.summarise([rep], 0.5, B.CandidateConfig())
    md = B.render_markdown(summary)
    assert "Candidate recall" in md and "Tolerance decision rule" in md


@pytest.mark.skipif(not Path("data/J03WN1/frames.parquet").exists(), reason="cache missing")
def test_integration_real_match() -> None:
    from tracking_events.data import load_match

    m = load_match("J03WN1")
    table, ev = B.build_match_table(m, tolerance_s=0.5, with_features=False)
    assert list(table.columns[:4]) == list(KEY_COLUMNS)
    assert table["label"].between(0, len(CLASS_NAMES) - 1).all()
    assert table["frame_idx"].is_unique
    assert 1000 <= len(table) <= 5000
    matched = table.dropna(subset=["event_id"])
    assert matched["event_id"].is_unique
    ev_t = ev.set_index("event_id")["t"]
    dt = matched["t"].to_numpy() - ev_t.loc[matched["event_id"]].to_numpy()
    assert np.all(np.abs(dt) <= 0.5 + 1e-6)
    np.testing.assert_allclose(dt, matched["event_dt"].to_numpy())
    assert set(ev["label_name"]) <= {"pass", "shot", "other"}
    assert {"t_raw", "frame_idx", "event_type"} <= set(ev.columns)
