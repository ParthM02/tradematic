from types import SimpleNamespace

import numpy as np

from backend.research.fifteen_minute_opening_swings import opening_signals
from backend.research.subsecond_scalp import Book


def test_opening_signal_waits_for_the_move_and_for_a_confirmed_reversal():
    clock = np.array([120, 220, 320, 420, 520])
    mids = np.array([0.50, 0.53, 0.56, 0.61, 0.55])
    ask = np.stack([mids + 0.005, 1 - mids + 0.005])
    bid = 1 - ask[::-1]
    market = SimpleNamespace(open_ms=100, known_ms=110)
    b = Book(clock, clock + 20, ask, bid, np.zeros(len(clock)))
    d = opening_signals(market, b)
    assert d["follow"][:2] == (341, 0)
    assert d["fade"][:2] == (341, 1)
    assert d["reversal"][:2] == (541, 1)
    prefix = Book(b.ts[:-1], b.recv[:-1], b.ask[:, :-1], b.bid[:, :-1], b.imbalance[:-1])
    assert set(opening_signals(market, prefix)) == {"follow", "fade"}
