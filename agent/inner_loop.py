from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import random
import pandas as pd

from agent.types import MarketState
from agent.strategy import momentum_signal, mean_reversion_signal
from agent.risk import RiskManager, RiskLimits


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _hash_configs(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


class InnerLoopAgent:
    def __init__(self, client, config_dir: Path, logs_dir: Path):
        self.client = client
        self.config_dir = config_dir
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.market_prefs_path = self.config_dir / "market_prefs.json"
        self.strategy_params_path = self.config_dir / "strategy_params.json"
        self.risk_limits_path = self.config_dir / "risk_limits.json"

        self.price_hist: Dict[str, List[float]] = {}
        self.outer_loop_run_id: str = "init"

    def set_outer_loop_run_id(self, run_id: str) -> None:
        self.outer_loop_run_id = run_id

    def step(self, mode: str, episode_id: int, t: int) -> None:
        mp = _load_json(self.market_prefs_path)
        sp = _load_json(self.strategy_params_path)
        rl = _load_json(self.risk_limits_path)

        config_hash = _hash_configs(self.market_prefs_path, self.strategy_params_path, self.risk_limits_path)

        limits = RiskLimits(
            max_contracts_per_trade=int(rl["max_contracts_per_trade"]),
            max_exposure_per_market=int(rl["max_exposure_per_market"]),
            daily_loss_limit=float(rl["daily_loss_limit"]),
            max_trades_per_episode=int(rl["max_trades_per_episode"])
        )
        risk = RiskManager(limits)

        markets = self.client.get_markets(limit=int(mp["max_markets_considered"]))
        portfolio = self.client.get_portfolio_state()

        scored = self._score_markets(markets, mp, portfolio)
        targets = [m for _, m in scored[: int(mp["top_k_target_markets"]) ]]

        trade_made = False
        for m in targets:
            self._update_hist(m)

            signal = self._pick_signal(m, sp)
            if signal is None:
                self._log_decision(
                    mode=mode,
                    episode_id=episode_id,
                    step=t,
                    market=m,
                    portfolio=portfolio,
                    strategy_name="none",
                    action="HOLD",
                    qty=0,
                    fill_price=None,
                    reason="no_signal",
                    config_hash=config_hash
                )
                continue

            ok, why = risk.can_trade(portfolio, m, signal.qty)
            if not ok:
                self._log_decision(
                    mode=mode,
                    episode_id=episode_id,
                    step=t,
                    market=m,
                    portfolio=portfolio,
                    strategy_name=self._strategy_name_from_reason(signal.reason),
                    action="HOLD",
                    qty=0,
                    fill_price=None,
                    reason=f"risk_block {why}",
                    config_hash=config_hash
                )
                continue

            res = self.client.place_order(market_id=m.market_id, side=signal.side, qty=signal.qty)
            trade_made = trade_made or res.success

            portfolio = self.client.get_portfolio_state()

            self._log_decision(
                mode=mode,
                episode_id=episode_id,
                step=t,
                market=m,
                portfolio=portfolio,
                strategy_name=self._strategy_name_from_reason(signal.reason),
                action="BUY_" + signal.side.upper() if res.success else "REJECT",
                qty=int(res.filled_qty if res.success else 0),
                fill_price=res.fill_price if res.success else None,
                reason=signal.reason if res.success else (res.error or "order_failed"),
                config_hash=config_hash
            )

        if not trade_made:
            if len(targets) == 0:
                self._log_global(mode, episode_id, t, portfolio, config_hash, "no_targets")
            else:
                self._log_global(mode, episode_id, t, portfolio, config_hash, "no_fills")

    def _strategy_name_from_reason(self, reason: str) -> str:
        if reason.startswith("momentum"):
            return "momentum"
        if reason.startswith("mr_"):
            return "mean_reversion"
        return "unknown"

    def _pick_signal(self, market: MarketState, sp: dict):
        w = sp["strategy_weights"]
        total = float(sum(max(0.0, float(v)) for v in w.values()))
        if total <= 0:
            return None

        r = random.random() * total
        acc = 0.0
        chosen = None
        for name, val in w.items():
            acc += max(0.0, float(val))
            if r <= acc:
                chosen = str(name)
                break
        if chosen is None:
            chosen = "momentum"

        hist = self.price_hist.get(market.market_id, [])
        base_qty = 10

        if chosen == "momentum":
            p = sp["momentum"]
            return momentum_signal(market, hist, int(p["lookback"]), float(p["enter_edge"]), base_qty)
        if chosen == "mean_reversion":
            p = sp["mean_reversion"]
            return mean_reversion_signal(market, hist, int(p["lookback"]), float(p["enter_edge"]), base_qty)
        return None

    def _update_hist(self, market: MarketState) -> None:
        h = self.price_hist.setdefault(market.market_id, [])
        h.append(float(market.yes_price))
        if len(h) > 2000:
            del h[:1000]

    def _score_markets(self, markets: List[MarketState], mp: dict, portfolio):
        cw = mp["category_weights"]
        scored = []
        for m in markets:
            cat_w = float(cw.get(m.category, 0.0))
            liq = float(m.liquidity)
            vol = float(m.volume)
            tte = float(m.time_to_expiry_hours)
            tte_score = 1.0 if (1.0 <= tte <= 48.0) else 0.6
            exposure_penalty = 0.0
            pos = portfolio.get_position(m.market_id)
            if pos is not None:
                exposure_penalty = 0.02 * float(pos.exposure_contracts())
            score = cat_w * (0.6 * tte_score + 0.00008 * vol + 0.00015 * liq) - exposure_penalty
            scored.append((score, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def _log_global(self, mode: str, episode_id: int, step: int, portfolio, config_hash: str, note: str):
        path = self.logs_dir / ("trades_" + mode + ".csv")
        row = {
            "timestamp": _utc_now_iso(),
            "mode": mode,
            "episode_id": episode_id,
            "step": step,
            "market_id": "",
            "category": "",
            "underlying": "",
            "yes_price": "",
            "no_price": "",
            "implied_prob": "",
            "time_to_expiry_hours": "",
            "strategy_name": "",
            "action": "GLOBAL",
            "qty": 0,
            "fill_price": "",
            "realized_pnl": portfolio.total_realized_pnl,
            "unrealized_pnl": portfolio.total_unrealized_pnl,
            "episode_pnl": portfolio.episode_pnl,
            "cash": portfolio.cash,
            "config_hash": config_hash,
            "outer_loop_run_id": self.outer_loop_run_id,
            "reason": note
        }
        self._append_csv(path, row)

    def _log_decision(
        self,
        mode: str,
        episode_id: int,
        step: int,
        market: MarketState,
        portfolio,
        strategy_name: str,
        action: str,
        qty: int,
        fill_price: Optional[float],
        reason: str,
        config_hash: str
    ):
        path = self.logs_dir / ("trades_" + mode + ".csv")
        row = {
            "timestamp": _utc_now_iso(),
            "mode": mode,
            "episode_id": episode_id,
            "step": step,
            "market_id": market.market_id,
            "category": market.category,
            "underlying": market.underlying or "",
            "yes_price": float(market.yes_price),
            "no_price": float(market.no_price),
            "implied_prob": float(market.implied_prob),
            "time_to_expiry_hours": float(market.time_to_expiry_hours),
            "strategy_name": strategy_name,
            "action": action,
            "qty": int(qty),
            "fill_price": float(fill_price) if fill_price is not None else "",
            "realized_pnl": float(portfolio.total_realized_pnl),
            "unrealized_pnl": float(portfolio.total_unrealized_pnl),
            "episode_pnl": float(portfolio.episode_pnl),
            "cash": float(portfolio.cash),
            "config_hash": config_hash,
            "outer_loop_run_id": self.outer_loop_run_id,
            "reason": reason
        }
        self._append_csv(path, row)

    def _append_csv(self, path: Path, row: dict) -> None:
        df = pd.DataFrame([row])
        if path.exists():
            df.to_csv(path, mode="a", header=False, index=False)
        else:
            df.to_csv(path, mode="w", header=True, index=False)
