from __future__ import annotations

from dataclasses import dataclass

from agent.types import PortfolioState, MarketState


@dataclass
class RiskLimits:
    max_contracts_per_trade: int
    max_exposure_per_market: int
    daily_loss_limit: float
    max_trades_per_episode: int


class RiskManager:
    def __init__(self, limits: RiskLimits):
        self.limits = limits

    def can_trade(
        self,
        portfolio: PortfolioState,
        market: MarketState,
        requested_qty: int
    ) -> tuple[bool, str]:
        if portfolio.episode_trades >= self.limits.max_trades_per_episode:
            return False, "trade_cap"

        if portfolio.episode_pnl <= -abs(self.limits.daily_loss_limit):
            return False, "loss_limit"

        qty = int(max(0, requested_qty))
        if qty <= 0:
            return False, "qty_zero"

        if qty > self.limits.max_contracts_per_trade:
            return False, "per_trade_cap"

        pos = portfolio.get_position(market.market_id)
        if pos is None:
            return True, "ok_new"
        if pos.exposure_contracts() + qty > self.limits.max_exposure_per_market:
            return False, "per_market_exposure_cap"

        return True, "ok"
