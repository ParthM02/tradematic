import numpy as np
import pandas as pd
import pytest

from backend.research.expiry_buffer import known_basis, projected_distance
from backend.research.linked_expiries import probability_bounds
from backend.research.passive_settlement import crossing
from backend.research.strike_pairs import first_pair, settle_pair, tick_matrix


def test_ordered_pair_never_reuses_equal_strikes_or_a_later_better_signal():
    # The cheap second-column NO at t0 has the same strike as column zero.
    yes = np.array([[0.29, 0.6, 0.9], [0.28, 0.6, 0.9], [0.05, 0.1, 0.15]])
    no = np.array([[0.4, 0.2, 0.8], [0.5, 0.3, 0.67], [0.2, 0.22, 0.23]])
    assert first_pair(yes, no, np.array([100.0, 100.0, 101.0])) == (1, 0, 2)


def test_receipt_clock_for_signal_and_source_clock_for_execution():
    m = pd.DataFrame([{"ticker": "a", "known": 10, "open_ms": 0, "close_ms": 10_000}])
    books = {
        "a": pd.DataFrame(
            {
                "ts": [70, 170, 220],
                "recv": [130, 230, 280],
                "yes": [0.50, 0.55, 0.49],
                "no": [0.55, 0.50, 0.54],
            }
        )
    }
    sig, _ = tick_matrix(m, books, np.array([150]), "recv")
    fill, _ = tick_matrix(m, books, np.array([200]), "ts")
    following, _ = tick_matrix(m, books, np.array([200]), "ts", next_packet=True)
    assert [sig.item(), fill.item(), following.item()] == [0.50, 0.55, 0.49]
    stale, _ = tick_matrix(m, books, np.array([2000]), "ts")
    assert np.isnan(stale.item())


def test_losing_unhedged_leg_and_unknown_settlement():
    markets = pd.DataFrame(
        {"ticker": ["low", "high"], "strike": [100, 105], "result": ["no", "no"]}
    )
    partial = settle_pair(markets, [0, 1], [0.48, 0.45], [0.47, 0.49])
    assert partial["fills"] == 1 and partial["net_pnl"] == pytest.approx(-0.49)
    markets.loc[0, "result"] = None
    assert np.isnan(settle_pair(markets, [0, 1], [0.48, 0.45], [0.47, 0.44])["net_pnl"])


def test_transferring_quote_across_strikes_preserves_bounds_and_direction():
    assert probability_bounds(0.6, 0.45, 0.0) == pytest.approx((0.55, 0.60))
    below, above = probability_bounds(0.6, 0.45, -0.7)
    assert 0 < below < above < 0.55


def test_passive_bid_requires_strict_cross_during_its_lifetime():
    ts = np.array([10, 30, 40, 1000])
    when, endpoint = crossing(ts, np.array([0.55, 0.50, 0.48, 0.35]), 20, 1000, 0.50)
    assert when == 40 and endpoint
    when, endpoint = crossing(ts, np.array([0.55, 0.50, 0.55, 0.35]), 20, 1000, 0.50)
    assert np.isnan(when) and not endpoint


def test_future_anchor_and_future_spot_do_not_change_early_projection():
    anchors = pd.DataFrame(
        {
            "known": [0, 20_000, 120_000],
            "open_ms": [0, 18_000, 110_000],
            "log_basis": [0.0, 0.0002, 0.4],
        }
    )
    clocks = np.array([75_000, 76_000, 77_000])
    close = 120_000
    adj, noise = known_basis(anchors, clocks)
    assert adj == pytest.approx([0.0001] * 3)
    assert noise == pytest.approx([0.0002] * 3)
    mids = pd.Series(100.0, index=np.arange(0, close + 1000, 1000))
    vol = pd.Series(0.0001, index=mids.index)
    strikes = np.array([99.9, 100.0])
    original = projected_distance(clocks, close, mids, vol, adj, noise, strikes)
    mids.loc[clocks[1] :] = 120.0
    changed = projected_distance(clocks, close, mids, vol, adj, noise, strikes)
    assert changed[0] == pytest.approx(original[0])
    assert changed[1, 0] > original[1, 0]


def test_trade_prints_must_pass_limit_on_correct_side_inside_resting_window():
    from backend.research.expiry_flip import trade_through

    ticks = pd.DataFrame(
        {
            "time": [1000, 2000, 2000, 2000, 2000, 3000],
            "side": ["no", "yes", "no", "no", "no", "no"],
            "yes_price": [0.40, 0.40, 0.50, 0.49, 0.49, 0.20],
            "volume": [20, 20, 20, 0.75, 0.75, 200],
            "trade_id": ["before", "wrong-side", "touch", "hit", "hit", "late"],
        }
    )
    n, volume = trade_through(ticks, "yes", 1100, 3100, 0.50)
    assert n == 3 and volume == 0.75


def test_opening_dislocation_uses_signal_only_and_can_choose_either_side():
    from backend.research.directional_entries import states

    panel = pd.DataFrame(
        {
            "ticker": ["discount_yes", "discount_no", "fair"],
            "minutes_left": [14] * 3,
            "result": ["no", "yes", None],
            "spot_z": [0.0, 0.0, 0.0],
            "spread": [0.02] * 3,
            "midpoint": [0.39, 0.61, 0.5],
            "yes_ask": [0.40, 0.62, 0.51],
            "no_ask": [0.62, 0.40, 0.51],
        }
    )
    entries = states(panel).set_index("ticker")
    assert entries.yes.to_dict() == {"discount_yes": True, "discount_no": False}
    other = states(panel.assign(result="yes")).set_index("ticker")
    assert other.yes.equals(entries.yes)


def test_public_batch_reads_exact_decision_and_delay_clocks(tmp_path, monkeypatch):
    from backend.research import hourly_holdout

    close_s = 3600

    def cached(*args):
        bars = [
            {
                "end_period_ts": ts,
                "yes_ask": {"close_dollars": "0.53"},
                "yes_bid": {"close_dollars": "0.51"},
            }
            for ts in [1800, 1860, 1920]
        ]
        return {"markets": [{"market_ticker": "ticker", "candlesticks": bars}]}

    monkeypatch.setattr(hourly_holdout, "cached_json", cached)
    rows = hourly_holdout.fetch_batch(tmp_path, "BTC", close_s * 1000, 0, ["ticker"])
    assert [r["end_ts"] for r in rows] == [1800, 1860]
    assert rows[1]["yes_ask"] == 0.53 and rows[0]["yes_bid"] == 0.51
