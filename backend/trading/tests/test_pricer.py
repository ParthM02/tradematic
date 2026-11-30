import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_residual_model_preserves_fixed_midpoint_and_anchors_calibration(panel):
    from backend.trading.models.pricer import PricingEnsemble, market_anchor_columns
    from backend.trading.models.rl_agent import PortfolioAgent

    columns = market_anchor_columns(panel.names)
    history = torch.from_numpy(panel.inputs(panel.starts[:1]))
    mid, available, fallback = columns
    history[0, -1, :, mid] = torch.tensor([0.85, 0.45, 0.98])
    history[0, -1, :, available] = torch.tensor([1, 1, 0])
    history[0, -1, 2, fallback] = 0.6
    model = PricingEnsemble(len(panel.names), 8, 2, anchor_columns=columns)
    buckets = torch.tensor([0])
    model.temperature.fill_(2)
    _, _, prices, uncertainty = model(history, buckets)
    torch.testing.assert_close(prices, torch.tensor([[0.85, 0.45, 0.6]]))
    torch.testing.assert_close(uncertainty, torch.zeros_like(prices))

    for member in model.members:
        member.output.bias.data.fill_(0.4)
    _, logits, prices, _ = model(history, buckets)
    anchor = torch.tensor([[0.85, 0.45, 0.6]]).logit()
    torch.testing.assert_close(logits, anchor + 0.4)
    torch.testing.assert_close(prices, (anchor + 0.2).sigmoid())
    market, _ = PortfolioAgent(model, 8).encode(history, buckets)
    torch.testing.assert_close(market[..., -2], prices)


def test_fee_audit_freezes_the_side_and_excludes_cutoff_ties(panel):
    from backend.trading.audit_pricer import fee_audit
    from backend.trading.env.kalshi_15m_env import ExecutionConfig, MarketTape

    row = panel.starts[:1]
    panel.quotes[row + 1, :, 1] = 0.9
    panel.quotes[row + 1, :, 3] = 0.15
    tape = MarketTape(panel, ExecutionConfig(session="continuous"))
    cutoff = 0.75 - 0.52
    stats = fee_audit(tape, row, np.array([[0.9, 0.75, 0.5]]), cutoff)[0]
    assert stats["selected"] == stats["filled"] == 1
    assert stats["mean_entry_cost"] == pytest.approx(0.92)
    assert stats["net_pnl_one_contract"] == pytest.approx(0.08)


def test_asset_cutoffs_keep_each_assets_own_decile(panel):
    from backend.trading.audit_pricer import asset_cutoffs, fee_audit
    from backend.trading.env.kalshi_15m_env import ExecutionConfig, MarketTape

    cutoffs = asset_cutoffs(np.array([[0.1, -0.05, -np.inf], [0.3, -0.01, -np.inf]]))
    np.testing.assert_allclose(cutoffs, [0.28, -0.014, np.inf])
    tape = MarketTape(panel, ExecutionConfig(session="continuous"))
    probabilities = np.array([[0.9, 0.51, 0.9]])
    raw = fee_audit(tape, panel.starts[:1], probabilities, cutoffs)
    gated = fee_audit(tape, panel.starts[:1], probabilities, np.maximum(cutoffs, 0))
    assert [record["filled"] for record in raw] == [2, 1, 1, 0]
    assert [record["filled"] for record in gated] == [1, 1, 0, 0]
