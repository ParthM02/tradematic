import numpy as np
import pytest

pytest.importorskip("gymnasium")

from backend.trading.env.kalshi_15m_env import (
    BUY_NO,
    BUY_YES,
    HOLD,
    SELL_YES,
    ExecutionConfig,
    Kalshi15mMultiAssetEnv,
    MarketTape,
)


def order(*directions):
    return {"direction": np.asarray(directions), "size": np.ones(3, dtype=np.float32)}


def environment(panel, **kwargs):
    config = ExecutionConfig(
        bankroll=100, liquidity=(0.1, 0.1, 0.1), session="continuous", **kwargs
    )
    return Kalshi15mMultiAssetEnv(
        MarketTape(panel, config), panel.starts, episode_windows=1, log=True
    )


def test_exact_fees_and_fill_uses_next_bar_quotes_and_volume(panel):
    start = panel.starts[0]
    panel.quotes[start + 1, 0] = [0.5, 0.60, 0.4, 0.5]
    panel.quotes[start + 2, 0] = [0.7, 0.8, 0.2, 0.3]
    panel.volume[start + 1, 0] = 32
    env = environment(panel)
    obs, _ = env.reset(options={"start": 0})
    assert obs["quotes"][0, 1] == 0.5
    env.step(order(BUY_YES, HOLD, HOLD))
    assert env.fills[0]["qty"] == 3
    assert env.fills[0]["decision_ts"] + 60 == env.fills[0]["fill_ts"]
    assert env.fills[0]["price"] == 0.60
    assert env.cash == 1_000_000 - 3 * 6_200
    assert env.fees == 600
    env.step(order(SELL_YES, HOLD, HOLD))
    assert env.fills[1]["price"] == 0.70
    assert env.fills[1]["fees_ticks"] == 600
    assert env.cash == 1_000_000 + 3 * 600
    assert env.fees == 1_200
    assert env.closed[0]["fees_ticks"] == 1_200


def test_all_assets_settle_together_without_an_extra_fee(panel):
    env = Kalshi15mMultiAssetEnv(
        MarketTape(
            panel, ExecutionConfig(bankroll=100, liquidity=(0.1,) * 3, session="continuous")
        ),
        panel.starts,
        episode_windows=2,
        log=True,
    )
    _, info = env.reset(options={"start": 0})
    start = info["timestamp"]
    env.step(order(BUY_YES, BUY_YES, BUY_YES))
    assert len(env.fills) == 3
    qtd = [fill["qty"] for fill in env.fills]
    assert sum(qtd) * 5_200 <= 180_000
    for _ in range(13):
        env.step(order(HOLD, HOLD, HOLD))
    obs, _, done, _, info = env.step(order(HOLD, HOLD, BUY_NO))
    assert not done
    assert not env.quantity.any()
    assert not env.committed.any()
    assert obs["portfolio"][4] == 1
    assert obs["portfolio"][0] == 1
    assert len(env.fills) == 3
    assert {lot["exit_ts"] for lot in env.closed} == {start + 900} == {info["timestamp"]}
    assert {lot["asset"]: lot["exit_price"] for lot in env.closed} == {"BTC": 1, "ETH": 0, "SOL": 1}
    assert env.fees == sum(qtd) * 200
    assert env.cash == 1_000_000 - sum(qtd) * 5_200 + (qtd[0] + qtd[2]) * 10_000


def test_missing_execution_quote_does_not_fill_and_marks_stay_in_same_contract(panel):
    start = panel.starts[0]
    panel.quotes[start + 1, 0] = np.nan
    env = environment(panel)
    env.reset(options={"start": 0})
    env.step(order(BUY_YES, BUY_YES, HOLD))
    assert [fill["asset"] for fill in env.fills] == ["ETH"]
    assert env.tape.marks[start + 1, 0, 0] == 3800
    panel.quotes[panel.starts[1], 0] = np.nan
    assert MarketTape(panel, env.config).marks[panel.starts[1], 0, 0] == 0


def test_gymnasium_contract(panel):
    from gymnasium.utils.env_checker import check_env

    check_env(environment(panel), skip_render_check=True)
