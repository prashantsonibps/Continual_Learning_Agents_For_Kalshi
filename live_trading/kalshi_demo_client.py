from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent.types import MarketState, PortfolioState, Position, OrderResult
from kalshi_client import KalshiClient


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(float(x))
    except Exception:
        return int(default)


class KalshiDemoClient:
    def __init__(self, config: Any):
        self.client = KalshiClient(config)

    async def fetch_markets(self, limit: int = 100) -> List[MarketState]:
        events = await self.client.get_events(limit=50)

        raw_markets: List[Dict[str, Any]] = []
        if isinstance(events, list):
            for ev in events:
                if not isinstance(ev, dict):
                    continue
                ms = ev.get("markets", [])
                if isinstance(ms, list) and ms:
                    for m in ms:
                        if not isinstance(m, dict):
                            continue
                        m2 = dict(m)
                        if "category" not in m2:
                            m2["category"] = ev.get("category", "unknown")
                        if "event_title" not in m2:
                            m2["event_title"] = ev.get("title", "")
                        raw_markets.append(m2)

        markets: List[MarketState] = []
        for m in raw_markets[:limit]:
            ticker = str(m.get("ticker") or m.get("market_ticker") or m.get("id") or "").strip()
            if not ticker:
                continue

            title = str(m.get("title") or m.get("name") or ticker)
            category = str(m.get("category") or "unknown")

            close_time_str = m.get("close_time", "")
            close_dt = datetime.now(timezone.utc)
            if isinstance(close_time_str, str) and close_time_str:
                try:
                    if close_time_str.endswith("Z"):
                        close_dt = datetime.fromisoformat(close_time_str.replace("Z", "+00:00"))
                    else:
                        close_dt = datetime.fromisoformat(close_time_str)
                    if close_dt.tzinfo is None:
                        close_dt = close_dt.replace(tzinfo=timezone.utc)
                except Exception:
                    close_dt = datetime.now(timezone.utc)

            yes_price = _safe_float(m.get("yes_price") or m.get("yes_ask") or 0.5, 0.5)
            no_price = _safe_float(m.get("no_price") or m.get("no_ask") or (1.0 - yes_price), 1.0 - yes_price)

            markets.append(
                MarketState(
                    market_id=ticker,
                    ticker=ticker,
                    title=title,
                    category=category,
                    underlying=str(m.get("event_title") or ""),
                    yes_price=yes_price,
                    no_price=no_price,
                    close_time=close_dt,
                    volume=_safe_int(m.get("volume") or 0, 0),
                    liquidity=_safe_int(m.get("liquidity") or 0, 0),
                )
            )

        return markets

    async def place_order(self, ticker: str, side: str, amount: float) -> OrderResult:
        if not hasattr(self.client, "place_order"):
            return OrderResult(success=False, error="place_order_missing")

        resp = await self.client.place_order(ticker, side, float(amount))
        if isinstance(resp, dict) and resp.get("success"):
            return OrderResult(success=True, order_id=str(resp.get("order_id") or ""))
        return OrderResult(success=False, error=str(resp.get("error") or "order_failed"))

    async def get_positions(self) -> PortfolioState:
        raw: Any = None

        if hasattr(self.client, "get_user_positions"):
            raw = await getattr(self.client, "get_user_positions")()
        elif hasattr(self.client, "get_positions"):
            raw = await getattr(self.client, "get_positions")()
        elif hasattr(self.client, "get_user_portfolio_positions"):
            raw = await getattr(self.client, "get_user_portfolio_positions")()
        else:
            return PortfolioState(
                cash=0.0,
                positions=[],
                total_realized_pnl=0.0,
                total_unrealized_pnl=0.0,
                episode_trades=0,
                episode_pnl=0.0,
            )

        pos_list: List[Dict[str, Any]] = []
        if isinstance(raw, list):
            pos_list = raw
        elif isinstance(raw, dict):
            if isinstance(raw.get("market_positions"), list):
                pos_list = raw["market_positions"]
            elif isinstance(raw.get("positions"), list):
                pos_list = raw["positions"]

        positions: List[Position] = []
        for p in pos_list:
            if not isinstance(p, dict):
                continue
            t = str(p.get("ticker") or p.get("market_ticker") or "").strip()
            if not t:
                continue

            pos = _safe_int(p.get("position") or 0, 0)
            yes_qty = pos if pos > 0 else 0
            no_qty = abs(pos) if pos < 0 else 0

            positions.append(
                Position(
                    market_id=t,
                    ticker=t,
                    yes_qty=yes_qty,
                    no_qty=no_qty,
                    avg_yes_price=0.0,
                    avg_no_price=0.0,
                    realized_pnl=0.0,
                    unrealized_pnl=0.0,
                )
            )

        return PortfolioState(
            cash=0.0,
            positions=positions,
            total_realized_pnl=0.0,
            total_unrealized_pnl=0.0,
            episode_trades=0,
            episode_pnl=0.0,
        )
