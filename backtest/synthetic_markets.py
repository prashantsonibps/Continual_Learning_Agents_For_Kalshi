from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List
import random
import numpy as np

from agent.types import MarketState


@dataclass
class SyntheticSpec:
    category: str
    underlying: str
    drift: float
    vol: float
    resolution_bias: float


class SyntheticUniverse:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.specs = self._make_specs()
        self.markets: Dict[str, MarketState] = {}
        self.true_probs: Dict[str, float] = {}
        self.history: Dict[str, List[float]] = {}

    def _make_specs(self) -> List[SyntheticSpec]:
        return [
            SyntheticSpec("crypto", "BTC", drift=0.004, vol=0.040, resolution_bias=0.52),
            SyntheticSpec("crypto", "ETH", drift=0.003, vol=0.045, resolution_bias=0.50),
            SyntheticSpec("macro", "CPI", drift=0.001, vol=0.018, resolution_bias=0.54),
            SyntheticSpec("macro", "UNEMP", drift=0.001, vol=0.016, resolution_bias=0.48),
            SyntheticSpec("sports", "TEAMX", drift=0.000, vol=0.030, resolution_bias=0.50),
            SyntheticSpec("weather", "NYC", drift=0.000, vol=0.028, resolution_bias=0.51)
        ]

    def reset_episode(self, episode_id: int, n_markets: int = 36) -> None:
        self.markets.clear()
        self.true_probs.clear()
        self.history.clear()

        now = datetime.utcnow()
        for i in range(n_markets):
            spec = self.rng.choice(self.specs)
            close_h = self.rng.randint(6, 72)
            close_time = now + timedelta(hours=int(close_h))
            base_p = float(self._clip(self.np_rng.normal(loc=spec.resolution_bias, scale=0.12)))
            market_id = f"SYNTH_{episode_id}_{i:03d}"
            yes_price = float(self._clip(base_p + self.np_rng.normal(0.0, 0.05)))
            no_price = float(1.0 - yes_price)

            m = MarketState(
                market_id=market_id,
                ticker=f"{spec.category.upper()}_{spec.underlying}_{i:03d}",
                title=f"Synthetic {spec.category} event {spec.underlying} {i}",
                category=spec.category,
                underlying=spec.underlying,
                yes_price=yes_price,
                no_price=no_price,
                close_time=close_time,
                volume=int(self.rng.randint(100, 15000)),
                liquidity=int(self.rng.randint(200, 8000)),
                features={"drift": spec.drift, "vol": spec.vol}
            )
            self.markets[market_id] = m
            self.true_probs[market_id] = base_p
            self.history[market_id] = [yes_price]

    def step(self, dt_hours: float = 1.0) -> None:
        for mid, m in list(self.markets.items()):
            if m.time_to_expiry_hours <= 0:
                continue
            drift = float(m.features.get("drift", 0.0))
            vol = float(m.features.get("vol", 0.02))
            shock = float(self.np_rng.normal(loc=drift * dt_hours, scale=vol * (dt_hours ** 0.5)))
            new_yes = float(self._clip(m.yes_price + shock))
            m.yes_price = new_yes
            m.no_price = float(1.0 - new_yes)
            self.history[mid].append(new_yes)

    def settle_outcomes(self) -> Dict[str, int]:
        outcomes: Dict[str, int] = {}
        for mid, p in self.true_probs.items():
            outcomes[mid] = 1 if self.rng.random() < float(p) else 0
        return outcomes

    def get_active_markets(self, limit: int = 100) -> List[MarketState]:
        active = [m for m in self.markets.values() if m.time_to_expiry_hours > 0]
        active.sort(key=lambda x: (x.category, x.time_to_expiry_hours))
        return active[:limit]

    def _clip(self, x: float) -> float:
        return float(max(0.01, min(0.99, x)))
