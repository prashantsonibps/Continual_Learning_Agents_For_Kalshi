from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class EpisodeResult:
    episode_id: int
    pnl: float
    trades: int


def sharpe_like(pnls: List[float]) -> float:
    if len(pnls) < 2:
        return 0.0
    x = np.array(pnls, dtype=float)
    mu = float(np.mean(x))
    sd = float(np.std(x) + 1e-9)
    return float(mu / sd)
