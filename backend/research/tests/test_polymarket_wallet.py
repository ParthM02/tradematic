from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from backend.research.polymarket_wallet import buy_rows, positions, reports


def test_mixed_prices_group_by_local_day_and_exclude_future_resolution():
    condition = "0x" + "a" * 64
    future = "0x" + "b" * 64
    midnight = int(datetime(2026, 11, 19, 6, tzinfo=UTC).timestamp())
    template = {
        "type": "TRADE",
        "side": "BUY",
        "condition_id": condition,
        "token_id": "33",
        "slug": "btc-updown-15m-example",
        "outcome": "Down",
        "outcome_index": 1,
        "size": 10,
        "usdc_size": 3,
        "price": 0.30,
        "timestamp": midnight - 1,
    }
    rows = [
        template,
        template | {"price": 0.5, "usdc_size": 5},
        template | {"timestamp": midnight},
        template | {"side": "SELL", "timestamp": midnight},
        template | {"condition_id": future, "token_id": "44", "timestamp": midnight},
    ]
    as_of = datetime(2026, 11, 19, 18, tzinfo=UTC)
    resolved = {
        condition: {"payouts": [0, 2], "resolved_at": "2026-11-19T09:00:00Z"},
        future: {"payouts": [1, 0], "resolved_at": "2026-11-19T19:00:00Z"},
    }
    zone = ZoneInfo("America/Chicago")
    entries = positions(buy_rows(rows, None), rows, resolved, as_of, zone, 0.35, 0.65)
    summary, _, _ = reports(entries, as_of.astimezone(zone).date(), 30)
    prior = summary.set_index(["period", "band"]).loc[("prior_30d", "low_medium")]
    today = summary.set_index(["period", "band"]).loc[("today", "low_medium")]
    assert prior.resolved == 1 and prior.fills == 2
    assert prior.hold_pnl == pytest.approx(12)
    assert today.resolved == 1 and today.unresolved == 1
    assert today.entries_with_observed_sells == 1


def test_inverse_uses_fee_per_fill_and_flat_stake_on_first_fill():
    from datetime import date

    import pandas as pd

    from backend.research.polymarket_inverse import replay, summary

    source = pd.DataFrame(
        [
            {
                "day": date(2026, 11, 19),
                "entry_price": 0.4,
                "first_fill_price": 0.3,
                "shares": 20,
                "fee_basis_shares": 10 * 0.3 * 0.7 + 10 * 0.5 * 0.5,
                "payout_per_share": 0,
                "resolved_outcomes": 2,
            }
        ]
    )
    result = replay(source, 0.07, 1).set_index("sizing")
    matched = result.loc["match_shares"]
    assert matched.net_pnl == pytest.approx(8 - 0.07 * 4.6)
    flat = result.loc["flat_stake_first"]
    assert flat.total_cost == pytest.approx(1)
    assert flat.inverse_price == pytest.approx(0.7)
    s = summary(result.loc[["flat_stake_first"]])
    assert s["break_even_extra_cents_per_share"] == pytest.approx(28.53)
    assert s["net_at_extra_2c"] == pytest.approx(flat.net_pnl - 0.02 * flat.inverse_shares)


def test_scaled_copy_respects_minimums_and_cannot_reuse_unsettled_cash():
    import pandas as pd

    from backend.research.polymarket_scaled_copy import simulate

    buys = pd.DataFrame(
        [(10, "a", 1000), (20, "b", 1000), (25, "c", 400), (50, "d", 1000)],
        columns=["timestamp", "condition_id", "size"],
    ).assign(token_id="x", price=0.52, minimum=5)
    settlements = {("a", "x"): (40, 1), ("b", "x"): (40, 0), ("d", "x"): (60, 1)}
    result = simulate(buys, settlements, 0.005, minimums=True, bankroll=3)
    assert result["copied_fills"] == 2
    assert result["below_minimum"] == 1
    assert result["insufficient_cash"] == 1
    assert result["max_per_market"] == pytest.approx(2.50)
    assert result["net_pnl"] == pytest.approx(5)


def test_scaled_copy_batches_at_the_current_price_and_keeps_markets_separate():
    import pandas as pd

    from backend.research.polymarket_scaled_copy import simulate

    buys = pd.DataFrame(
        [(10, "a", 500, 0.4), (20, "b", 600, 0.3), (25, "a", 600, 0.5)],
        columns=["timestamp", "condition_id", "size", "price"],
    ).assign(token_id="x", minimum=5)
    settled = {("a", "x"): (40, 1), ("b", "x"): (40, 1)}
    result = simulate(buys, settled, 0.005, minimums=True, bankroll=3, accumulate=True)
    assert result["copied_fills"] == 1
    assert result["max_per_market"] == pytest.approx(5.5 * 0.52)
    assert result["net_pnl"] == pytest.approx(5.5 * 0.48)
