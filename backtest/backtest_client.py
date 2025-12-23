from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from agent.types import MarketState, PortfolioState, Position, OrderResult
from backtest.synthetic_markets import SyntheticUniverse


@dataclass
class Fill:
    market_id: str
    side: str
    qty: int
    price: float


class BacktestClient:
    def __init__(self, universe: SyntheticUniverse, initial_cash: float = 10000.0):
        self.universe = universe
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)

        self.positions: Dict[str, Position] = {}
        self.episode_trades = 0
        self.last_outcomes: Optional[Dict[str, int]] = None

        # Totals tracked across the episode so PnL does not disappear when positions are cleared
        self.realized_pnl_total = 0.0
        self.unrealized_pnl_total = 0.0

    def reset_episode(self) -> None:
        self.cash = float(self.initial_cash)
        self.positions.clear()
        self.episode_trades = 0
        self.last_outcomes = None

        self.realized_pnl_total = 0.0
        self.unrealized_pnl_total = 0.0

    def get_markets(self, limit: int = 100) -> List[MarketState]:
        return self.universe.get_active_markets(limit=limit)

    def place_order(self, market_id: str, side: str, qty: int) -> OrderResult:
        m = self.universe.markets.get(market_id)
        if m is None:
            return OrderResult(success=False, error="market_not_found")
        if m.time_to_expiry_hours <= 0:
            return OrderResult(success=False, error="market_expired")

        qty = int(qty)
        if qty <= 0:
            return OrderResult(success=False, error="qty_zero")

        price = float(m.yes_price if side == "yes" else m.no_price)
        cost = price * qty
        if cost > self.cash:
            return OrderResult(success=False, error="insufficient_cash")

        self.cash -= cost
        self.episode_trades += 1

        pos = self.positions.get(market_id)
        if pos is None:
            pos = Position(market_id=market_id, ticker=m.ticker)
            self.positions[market_id] = pos

        if side == "yes":
            old_val = pos.yes_qty * pos.avg_yes_price
            pos.yes_qty += qty
            pos.avg_yes_price = (old_val + cost) / pos.yes_qty
        else:
            old_val = pos.no_qty * pos.avg_no_price
            pos.no_qty += qty
            pos.avg_no_price = (old_val + cost) / pos.no_qty

        self._mark_to_market()
        return OrderResult(
            success=True,
            order_id=f"BT_{market_id}_{self.episode_trades}",
            fill_price=price,
            filled_qty=qty,
        )

    def get_portfolio_state(self) -> PortfolioState:
        realized = float(self.realized_pnl_total)
        unreal = float(self.unrealized_pnl_total)
        ps = PortfolioState(
            cash=float(self.cash),
            positions=list(self.positions.values()),
            total_realized_pnl=realized,
            total_unrealized_pnl=unreal,
            episode_trades=int(self.episode_trades),
            episode_pnl=float(realized + unreal),
        )
        return ps

    def mark_and_settle(self) -> None:
        self._mark_to_market()
        outcomes = self.universe.settle_outcomes()
        self.last_outcomes = outcomes

        for mid, pos in list(self.positions.items()):
            outcome_yes = int(outcomes.get(mid, 0))
            pnl = 0.0

            if pos.yes_qty > 0:
                pnl += pos.yes_qty * (outcome_yes - pos.avg_yes_price)

            if pos.no_qty > 0:
                outcome_no = 1 - outcome_yes
                pnl += pos.no_qty * (outcome_no - pos.avg_no_price)

            # accumulate totals BEFORE wiping the position quantities
            self.realized_pnl_total += float(pnl)

            pos.realized_pnl += float(pnl)
            pos.unrealized_pnl = 0.0
            pos.yes_qty = 0
            pos.no_qty = 0
            self.cash += float(pnl)

        # after settlement, no open risk
        self.unrealized_pnl_total = 0.0

        # prune closed positions (safe either way)
        self.positions = {k: v for k, v in self.positions.items() if v.exposure_contracts() > 0}

    def _mark_to_market(self) -> None:
        for mid, pos in self.positions.items():
            m = self.universe.markets.get(mid)
            if m is None:
                continue

            unreal = 0.0
            if pos.yes_qty > 0:
                unreal += pos.yes_qty * (float(m.yes_price) - float(pos.avg_yes_price))
            if pos.no_qty > 0:
                unreal += pos.no_qty * (float(m.no_price) - float(pos.avg_no_price))

            pos.unrealized_pnl = float(unreal)

        # keep a portfolio-level unrealized number for reporting
        self.unrealized_pnl_total = float(sum(p.unrealized_pnl for p in self.positions.values()))
