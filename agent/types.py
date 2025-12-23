from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict


@dataclass
class MarketState:
    market_id: str
    ticker: str
    title: str
    category: str
    underlying: Optional[str]
    yes_price: float
    no_price: float
    close_time: datetime
    volume: int = 0
    liquidity: int = 0
    features: Dict[str, float] = field(default_factory=dict)

    @property
    def implied_prob(self) -> float:
        return float(self.yes_price)

    @property
    def time_to_expiry_hours(self) -> float:
        delta = self.close_time - datetime.utcnow()
        return max(0.0, delta.total_seconds() / 3600.0)


@dataclass
class Position:
    market_id: str
    ticker: str
    yes_qty: int = 0
    no_qty: int = 0
    avg_yes_price: float = 0.0
    avg_no_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    def exposure_contracts(self) -> int:
        return int(abs(self.yes_qty) + abs(self.no_qty))


@dataclass
class PortfolioState:
    cash: float
    positions: List[Position] = field(default_factory=list)
    total_realized_pnl: float = 0.0
    total_unrealized_pnl: float = 0.0
    episode_trades: int = 0
    episode_pnl: float = 0.0

    @property
    def total_pnl(self) -> float:
        return float(self.total_realized_pnl + self.total_unrealized_pnl)

    def get_position(self, market_id: str) -> Optional[Position]:
        for p in self.positions:
            if p.market_id == market_id:
                return p
        return None


@dataclass
class OrderResult:
    success: bool
    order_id: Optional[str] = None
    fill_price: Optional[float] = None
    filled_qty: int = 0
    error: Optional[str] = None
