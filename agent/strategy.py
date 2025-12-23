from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from agent.types import MarketState


@dataclass
class Signal:
    action: str
    side: str
    qty: int
    reason: str


def _safe_float(x: float, lo: float = 0.01, hi: float = 0.99) -> float:
    return float(max(lo, min(hi, x)))


def momentum_signal(
    market: MarketState,
    price_history: List[float],
    lookback: int,
    enter_edge: float,
    base_qty: int
) -> Optional[Signal]:
    if len(price_history) < max(lookback + 1, 3):
        return None

    recent = np.array(price_history[-lookback:], dtype=float)
    prev = np.array(price_history[-(lookback + 1):-1], dtype=float)
    delta = float(np.mean(recent) - np.mean(prev))

    if abs(delta) < enter_edge:
        return None

    if delta > 0:
        return Signal(action="TRADE", side="yes", qty=base_qty, reason=f"momentum_up delta={delta:.3f}")
    return Signal(action="TRADE", side="no", qty=base_qty, reason=f"momentum_down delta={delta:.3f}")


def mean_reversion_signal(
    market: MarketState,
    price_history: List[float],
    lookback: int,
    enter_edge: float,
    base_qty: int
) -> Optional[Signal]:
    if len(price_history) < max(lookback, 3):
        return None

    recent = np.array(price_history[-lookback:], dtype=float)
    mu = float(np.mean(recent))
    p = _safe_float(market.yes_price)
    dev = float(p - mu)

    if abs(dev) < enter_edge:
        return None

    if dev > 0:
        return Signal(action="TRADE", side="no", qty=base_qty, reason=f"mr_short_yes dev={dev:.3f}")
    return Signal(action="TRADE", side="yes", qty=base_qty, reason=f"mr_long_yes dev={dev:.3f}")
