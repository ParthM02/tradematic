"""One-minute delayed replay of synchronized, fully collateralized binary markets."""

from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from backend.trading.data.minute import ASSETS, LOOKBACK, MINUTE, WINDOW
from backend.trading.features.panel import VOLATILITY, Panel

DOLLAR = 10_000
FEE = 200
HOLD, BUY_YES, SELL_YES, BUY_NO, SELL_NO = range(5)
BUY = (BUY_YES, BUY_NO)
SELL = (SELL_YES, SELL_NO)
N_ASSETS = len(ASSETS)
ASSET_STATE = 4
PORTFOLIO_STATE = 7


@dataclass(frozen=True)
class ExecutionConfig:
    bankroll: float = 1_000
    liquidity: tuple[float, ...] = (0.15, 0.12, 0.10)
    max_asset: float = 0.10
    max_direction: float = 0.18
    max_gross: float = 0.25
    drawdown_penalty: float = 0.10
    synthetic_spread: float | None = None
    session: str = "webull"

    def __post_init__(self):
        if self.bankroll < 1 or not np.isfinite(self.bankroll):
            raise ValueError("Initial bankroll must be finite and at least $1")
        if len(self.liquidity) != N_ASSETS or not all(0 < x <= 1 for x in self.liquidity):
            raise ValueError("Provide one participation rate in (0, 1] per asset")
        if (
            not 0 < self.max_asset <= self.max_gross < 1
            or not 0 < self.max_direction <= self.max_gross
        ):
            raise ValueError(
                "Asset and directional caps must be positive and at most the gross cap"
            )
        if not np.isfinite(self.drawdown_penalty) or self.drawdown_penalty < 0:
            raise ValueError("Drawdown penalty must be finite and nonnegative")
        if self.synthetic_spread is not None and not 0 < self.synthetic_spread < 1:
            raise ValueError("Synthetic spread must be a dollar amount in (0, 1)")
        if self.session not in ("continuous", "webull"):
            raise ValueError("Unknown venue session")


class MarketTape:
    """Precompute venue hours, same-contract quote marks and integer execution prices."""

    def __init__(self, panel: Panel, config: ExecutionConfig):
        self.panel = panel
        self.config = config
        self.volatility = panel.column(VOLATILITY)
        quotes = panel.quotes.copy()
        self.synthetic = np.zeros(panel.volume.shape, dtype=bool)
        if config.synthetic_spread is not None:
            self.synthetic = (
                np.isnan(quotes).any(axis=-1) & np.isfinite(panel.last_price) & (panel.volume > 0)
            )
            middle = panel.last_price[self.synthetic] * DOLLAR
            half = config.synthetic_spread * DOLLAR / 2
            bid = np.clip(np.floor(middle - half), 0, DOLLAR)
            ask = np.clip(np.ceil(middle + half), 0, DOLLAR)
            quotes[self.synthetic] = (
                np.stack((bid, ask, DOLLAR - ask, DOLLAR - bid), axis=-1) / DOLLAR
            )
        self.quotes = np.rint(np.where(np.isfinite(quotes), quotes, -1 / DOLLAR) * DOLLAR).astype(
            np.int32
        )
        self.capacity = np.floor(panel.volume * np.asarray(config.liquidity)).astype(np.int64)
        self.session_open = np.ones(len(panel.timestamps), bool)
        if config.session == "webull":
            eastern = pd.to_datetime(panel.timestamps, unit="s", utc=True).tz_convert(
                "America/New_York"
            )
            self.session_open = (eastern.weekday < 5) & (eastern.hour >= 8) & (eastern.hour < 18)

        offset = int(panel.starts[0] % WINDOW)
        bids = self.quotes[offset:, :, ::2].reshape(-1, WINDOW, N_ASSETS, 2)
        # Track the last valid bid index within this contract, including missing minutes.
        elapsed = np.arange(WINDOW)[None, :, None, None]
        indices = np.maximum.accumulate(np.where(bids >= 0, elapsed, 0), axis=1)
        self.marks = np.zeros((len(panel.timestamps), N_ASSETS, 2), dtype=np.int32)
        self.marks[offset:] = np.maximum(
            0, np.take_along_axis(bids, indices, axis=1) - FEE
        ).reshape(-1, N_ASSETS, 2)
        self.tickers = {
            int(row): tickers for row, tickers in zip(panel.starts, panel.tickers, strict=True)
        }


@dataclass
class Lot:
    qty: int
    price: int
    row: int


class Kalshi15mMultiAssetEnv(gym.Env):
    """At minute t the action is sized, then crosses the spread at minute t+1."""

    def __init__(self, tape, starts, episode_windows=96, *, log=False):
        self.tape, self.panel, self.config = tape, tape.panel, tape.config
        self.starts = np.asarray(starts, dtype=np.int64)
        if (
            not len(self.starts)
            or not np.isin(self.starts, self.panel.starts).all()
            or np.any(np.diff(self.starts) < WINDOW)
        ):
            raise ValueError("Provide increasing active joint window indices")
        self.episode_windows = len(self.starts) if episode_windows is None else episode_windows
        if not 1 <= self.episode_windows <= len(self.starts):
            raise ValueError("Episode length exceeds available windows")
        if episode_windows is None:
            self.eligible = np.array([0])
        else:
            gaps = np.r_[0, np.cumsum(np.diff(self.starts) != WINDOW)]
            end = np.arange(episode_windows - 1, len(self.starts))
            self.eligible = (
                end[(gaps[end] - gaps[end - episode_windows + 1]) == 0] - episode_windows + 1
            )
            if not len(self.eligible):
                raise ValueError("No contiguous sequences meet the requested episode length")

        self.log = log
        self.action_space = spaces.Dict(
            {
                "direction": spaces.MultiDiscrete(np.full(N_ASSETS, 5)),
                "size": spaces.Box(0, 1, (N_ASSETS,), dtype=np.float32),
            }
        )
        self.observation_space = spaces.Dict(
            {
                "history": spaces.Box(
                    -np.inf, np.inf, (LOOKBACK, N_ASSETS, len(self.panel.names)), np.float32
                ),
                "asset": spaces.Box(-np.inf, np.inf, (N_ASSETS, ASSET_STATE), np.float32),
                "portfolio": spaces.Box(-np.inf, np.inf, (PORTFOLIO_STATE,), np.float32),
                "quotes": spaces.Box(-1, 1, (N_ASSETS, 4), np.float32),
                "action_mask": spaces.MultiBinary((N_ASSETS, 5)),
            }
        )

    @property
    def tau(self):
        return WINDOW - (self.row - self.starts[self.window])

    @property
    def wealth(self):
        return self.cash + int((self.quantity * self.tape.marks[self.row]).sum())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        selected = None if options is None else options.get("start")
        if selected is None:
            selected = self.np_random.choice(self.eligible)
        if selected not in self.eligible:
            raise ValueError("Requested start has no complete consecutive episode")
        self.window = int(selected)
        self.stop = self.window + self.episode_windows
        self.row = int(self.starts[self.window])
        self.cash = round(self.config.bankroll * DOLLAR)
        self.peak = self.cash
        self.drawdown = 0.0
        self.quantity = np.zeros((N_ASSETS, 2), np.int64)
        self.committed = np.zeros_like(self.quantity)
        self.lots = [[deque(), deque()] for _ in ASSETS]
        self.fills, self.closed = [], []
        self.fees = 0
        self.finished = False
        return self.observation(), {"timestamp": int(self.panel.timestamps[self.row])}

    def action_mask(self):
        quotes = self.tape.quotes[self.row]
        trade = (
            self.tau > 1
            and self.tape.session_open[self.row]
            and self.tape.session_open[self.row + 1]
        )
        mask = np.ones((N_ASSETS, 5), dtype=np.int8)
        mask[:, BUY_YES] = trade & (quotes[:, 1] > 0) & (quotes[:, 1] < DOLLAR)
        mask[:, BUY_NO] = trade & (quotes[:, 3] > 0) & (quotes[:, 3] < DOLLAR)
        mask[:, SELL_YES] = trade & (self.quantity[:, 0] > 0) & (quotes[:, 0] > 0)
        mask[:, SELL_NO] = trade & (self.quantity[:, 1] > 0) & (quotes[:, 2] > 0)
        return mask

    def observation(self):
        wealth = max(1, self.wealth)
        average = np.divide(
            self.committed, self.quantity, out=np.zeros((N_ASSETS, 2)), where=self.quantity > 0
        )
        average = np.where(self.quantity > 0, (average - FEE) / DOLLAR, 0)
        normalized_counts = self.quantity * DOLLAR / wealth
        yes, no = self.committed.sum(axis=0) / wealth
        state = [
            self.cash / wealth,
            yes,
            no,
            yes - no,
            self.tau / WINDOW,
            self.drawdown,
            np.log(wealth / (self.config.bankroll * DOLLAR)),
        ]
        quotes = self.tape.quotes[self.row]
        return {
            "history": self.panel.features[self.row - LOOKBACK + 1 : self.row + 1].copy(),
            "asset": np.concatenate((normalized_counts, average), axis=-1).astype(np.float32),
            "portfolio": np.asarray(state, dtype=np.float32),
            "quotes": np.where(quotes >= 0, quotes / DOLLAR, -1).astype(np.float32),
            "action_mask": self.action_mask(),
        }

    def asset_room(self, wealth):
        return np.maximum(0, int(self.config.max_asset * wealth) - self.committed.sum(axis=1))

    def _fill_record(self, a, side, buying, qty, price, decision, fill):
        if self.log:
            self.fills.append(
                {
                    "asset": ASSETS[a],
                    "ticker": self.tape.tickers[int(self.starts[self.window])][a],
                    "side": ("YES", "NO")[side],
                    "order": "buy" if buying else "sell",
                    "decision_ts": int(self.panel.timestamps[decision]),
                    "fill_ts": int(self.panel.timestamps[fill]),
                    "price": price / DOLLAR,
                    "qty": qty,
                    "fees_ticks": FEE * qty,
                    "synthetic": self.tape.synthetic[fill, a],
                    "bar_volume": self.panel.volume[fill, a],
                }
            )

    def _close(self, a, side, qty, price, settlement, timestamp):
        fee = 0 if settlement else FEE
        self.cash += qty * (price - fee)
        self.fees += qty * fee
        self.quantity[a, side] -= qty
        lots = self.lots[a][side]
        while qty:
            lot = lots[0]
            matched = min(qty, lot.qty)
            self.committed[a, side] -= matched * (lot.price + FEE)
            if self.log:
                self.closed.append(
                    {
                        "asset": ASSETS[a],
                        "ticker": self.tape.tickers[int(self.starts[self.window])][a],
                        "side": ("YES", "NO")[side],
                        "qty": matched,
                        "entry_ts": int(self.panel.timestamps[lot.row]),
                        "exit_ts": timestamp,
                        "entry_price": lot.price / DOLLAR,
                        "exit_price": price / DOLLAR,
                        "gross_ticks": matched * (price - lot.price),
                        "fees_ticks": matched * (fee + FEE),
                        "settlement": settlement,
                        "tau": WINDOW - (lot.row - self.starts[self.window]),
                        "volatility": self.tape.volatility[lot.row, a],
                    }
                )
            lot.qty -= matched
            qty -= matched
            if lot.qty == 0:
                lots.popleft()

    def _execute(self, decision, fill, directions, fractions, wealth):
        quotes_now, fill_quotes = self.tape.quotes[[decision, fill]]
        room = self.asset_room(wealth)
        requested = np.zeros(N_ASSETS, np.int64)
        for a, direction in enumerate(directions):
            if direction in BUY:
                side = int(direction == BUY_NO)
                requested[a] = int(fractions[a] * room[a] / (quotes_now[a, 2 * side + 1] + FEE))
            elif direction in SELL:
                side = int(direction == SELL_NO)
                requested[a] = int(fractions[a] * self.quantity[a, side] + 0.5)
        quantities = np.minimum(requested, self.tape.capacity[fill])
        for a, direction in enumerate(directions):
            if direction not in SELL or not quantities[a]:
                continue
            side = int(direction == SELL_NO)
            price = int(fill_quotes[a, side * 2])
            if price <= 0:
                continue
            qty = int(quantities[a])
            if price < FEE:
                qty = min(qty, self.cash // (FEE - price))
            if qty:
                self._fill_record(a, side, False, qty, price, decision, fill)
                self._close(a, side, qty, price, False, int(self.panel.timestamps[fill]))

        # Simultaneous buys share directional and cash budgets pro rata.
        prices = np.zeros(N_ASSETS, dtype=np.int64)
        demand = np.zeros_like(prices)
        sides = directions == BUY_NO
        room = self.asset_room(wealth)
        for a, direction in enumerate(directions):
            if direction not in BUY or not quantities[a]:
                continue
            price = int(fill_quotes[a, 2 * int(sides[a]) + 1])
            if 0 < price < DOLLAR:
                prices[a] = price
                demand[a] = min(quantities[a], room[a] // (price + FEE))
        unit_cost = prices + FEE
        desired = demand * unit_cost
        side_room = np.maximum(
            0, int(self.config.max_direction * wealth) - self.committed.sum(axis=0)
        )
        for side in (False, True):
            selected = sides == side
            total = int(desired[selected].sum())
            if total > side_room[int(side)]:
                demand[selected] = demand[selected] * side_room[int(side)] // total
        budget = min(
            self.cash, max(0, int(self.config.max_gross * wealth) - int(self.committed.sum()))
        )
        total = int(demand @ unit_cost)
        if total > budget:
            demand = demand * budget // total
        for a in np.flatnonzero(demand):
            side, qty, price = int(sides[a]), int(demand[a]), int(prices[a])
            cost = qty * (price + FEE)
            self.cash -= cost
            self.fees += qty * FEE
            self.committed[a, side] += cost
            self.quantity[a, side] += qty
            self.lots[a][side].append(Lot(qty, price, fill))
            self._fill_record(a, side, True, qty, price, decision, fill)

    def step(self, action):
        if self.finished:
            raise RuntimeError("Reset an episode before stepping again")
        directions = np.asarray(action["direction"])
        fractions = np.asarray(action["size"], dtype=float)
        if (
            directions.shape != (N_ASSETS,)
            or not np.issubdtype(directions.dtype, np.integer)
            or (directions < 0).any()
            or (directions > SELL_NO).any()
            or fractions.shape != (N_ASSETS,)
            or not np.isfinite(fractions).all()
            or (fractions < 0).any()
            or (fractions > 1).any()
        ):
            raise ValueError("Invalid portfolio action")

        before = self.wealth
        timestamp = int(self.panel.timestamps[self.row]) + MINUTE
        if self.tau > 1:
            valid = self.action_mask()[np.arange(N_ASSETS), directions]
            if (valid & (directions != HOLD) & (fractions > 0)).any():
                self._execute(
                    self.row, self.row + 1, np.where(valid, directions, HOLD), fractions, before
                )
            self.row += 1
        else:
            start = self.starts[self.window]
            for a, outcome in enumerate(self.panel.outcomes[start]):
                for side in (0, 1):
                    qty = int(self.quantity[a, side])
                    if qty:
                        self._close(
                            a, side, qty, int(outcome == (1 - side)) * DOLLAR, True, timestamp
                        )
            self.window += 1
            self.finished = self.window == self.stop
            if not self.finished:
                self.row = int(self.starts[self.window])

        after = self.wealth
        self.peak = max(self.peak, after)
        drawdown = 1 - after / self.peak
        growth = float(np.log(max(after, 1) / max(before, 1)))
        reward = growth - self.config.drawdown_penalty * max(0, drawdown - self.drawdown)
        self.drawdown = drawdown
        info = {
            "timestamp": timestamp,
            "wealth_ticks": after,
            "fees_ticks": self.fees,
            "drawdown": drawdown,
        }
        if self.finished:
            observation = {
                key: np.zeros(space.shape, dtype=space.dtype)
                for key, space in self.observation_space.spaces.items()
            }
            observation["action_mask"][:, HOLD] = 1
        else:
            observation = self.observation()
        return observation, reward, self.finished, False, info
