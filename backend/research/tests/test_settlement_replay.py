import numpy as np
import pandas as pd
import pytest

from backend.research.settlement_replay import (
    MINUTE,
    TICK_DELAY,
    attach_quotes,
    forecast_metrics,
    quote_columns,
    replay,
    tick_bars,
)


def test_recorded_bar_uses_only_trades_received_before_it_closes():
    ticks = pd.DataFrame(
        [(10, 12, 100), (MINUTE - 2, MINUTE - 1, 101), (MINUTE - 1, MINUTE, 900)],
        columns=["ts", "recv", "price"],
    )
    bar = tick_bars(ticks).loc[0]
    assert (bar.open, bar.close, bar.last_ts) == (100, 101, MINUTE - 2)


def test_books_respect_receive_time_staleness_and_empty_updates():
    rows = pd.DataFrame(
        [("A", 3_000), ("A", 6_000), ("B", 3_000)], columns=["ticker", "decision_ms"]
    )
    books = pd.DataFrame(
        [
            ("A", 2_999, 0.40, 0.42),
            ("A", 3_000, 0.43, 0.45),
            ("A", 3_500, np.nan, np.nan),
            ("B", 999, 0.50, 0.52),
            ("B", 3_020, 0.51, 0.53),
        ],
        columns=["ticker", "clock_ms", "yes_bid", "yes_ask"],
    ).assign(yes_ask_size=10, no_ask_size=11)
    attached = attach_quotes(rows, quote_columns(books), 1_000, recorded=True)
    assert attached.yes_ask.iloc[0] == pytest.approx(0.42)
    assert attached.no_ask.iloc[0] == pytest.approx(0.60)
    assert attached.yes_ask.iloc[1:].isna().all()
    assert attached.yes_ask_delayed.iloc[:2].isna().all()
    assert attached.yes_ask_delayed.iloc[2] == pytest.approx(0.53)


def test_latency_replay_uses_last_quote_available_within_100_ms():
    rows = pd.DataFrame({"ticker": ["A", "B"], "decision_ms": [1_000, 1_000]})
    books = pd.DataFrame(
        [
            ("A", 999, 0.40, 0.42),
            ("A", 1_099, 0.43, 0.45),
            ("A", 1_101, 0.44, 0.46),
            ("B", 999, 0.40, 0.42),
            ("B", 1_101, 0.44, 0.46),
        ],
        columns=["ticker", "clock_ms", "yes_bid", "yes_ask"],
    ).assign(yes_ask_size=1, no_ask_size=1)
    attached = attach_quotes(rows, quote_columns(books), TICK_DELAY, recorded=True)
    assert attached.yes_ask_delayed.to_list() == pytest.approx([0.45, 0.42])
    assert attached.book_recv_ms_delayed.to_list() == [1_099, 999]


def test_forecast_accuracy_uses_matched_settled_rows_and_counts_ties():
    rows = pd.DataFrame(
        [
            ("A", "yes", 0.50, 0.62),
            ("B", "no", 0.40, 0.65),
            ("C", "no", 0.40, np.nan),
            ("D", None, 0.42, 0.60),
        ],
        columns=["ticker", "result", "midpoint", "model"],
    ).assign(close_ms=900_000, decision_ms=300_000)
    result = pd.DataFrame(forecast_metrics(rows, "recording", "all", ["model"]))
    summary = result.loc[result.checkpoint.eq("600s")].set_index("policy")
    assert summary.observations.to_dict() == {"midpoint": 2, "model": 2}
    assert summary.direction_ties.to_dict() == {"midpoint": 1, "model": 0}
    assert summary.direction_accuracy.to_dict() == {"midpoint": 0.75, "model": 0.5}


def test_limit_replays_first_signal_once_and_scores_only_resolved_fills():
    rows = pd.DataFrame(
        [
            ("A", 10, 0.3, "no", 0.53, 5),
            ("A", 20, 0.3, "no", 0.51, 5),
            ("B", 10, 0.3, "no", 0.51, 5),
            ("C", 10, 0.3, None, 0.51, 5),
            ("D", 10, 0.3, "no", 0.51, 0.5),
            ("E", 10, 0.5, "yes", 0.51, 5),
        ],
        columns=[
            "ticker",
            "decision_ms",
            "model",
            "result",
            "no_ask_delayed",
            "no_ask_size_delayed",
        ],
    ).assign(yes_ask=0.51, no_ask=0.52, spread=0.03, yes_ask_delayed=0.51, yes_ask_size_delayed=5)
    entries = replay(rows, "model", delayed=True, recorded=True).set_index("ticker")
    assert entries.status.to_dict() == {
        "A": "above_limit",
        "B": "assumed_fill",
        "C": "assumed_fill",
        "D": "insufficient_depth",
    }
    assert entries.loc["B", "net_pnl"] == pytest.approx(1 - 0.51 - 0.02)
    assert np.isnan(entries.loc["C", "net_pnl"])
