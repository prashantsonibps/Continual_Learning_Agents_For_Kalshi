from __future__ import annotations

import argparse
from pathlib import Path
import random
import pandas as pd
import matplotlib.pyplot as plt

from backtest.synthetic_markets import SyntheticUniverse
from backtest.backtest_client import BacktestClient
from backtest.metrics import sharpe_like


def ensure_dirs() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("backtest/results").mkdir(parents=True, exist_ok=True)


def run(args) -> None:
    ensure_dirs()

    rng = random.Random(args.seed)

    universe = SyntheticUniverse(seed=args.seed)
    client = BacktestClient(universe=universe, initial_cash=args.cash)

    episode_pnls = []

    for ep in range(args.episodes):
        universe.reset_episode(episode_id=ep, n_markets=args.n_markets)
        client.reset_episode()

        for t in range(args.steps):
            universe.step(dt_hours=1.0)

            markets = client.get_markets(limit=60)
            if not markets:
                continue

            m = rng.choice(markets)
            side = "yes" if rng.random() < 0.5 else "no"
            qty = int(args.qty)

            client.place_order(market_id=m.market_id, side=side, qty=qty)

        client.mark_and_settle()
        ps = client.get_portfolio_state()
        episode_pnls.append(ps.episode_pnl)

    df = pd.DataFrame({"episode": list(range(args.episodes)), "pnl": episode_pnls})
    df.to_csv("backtest/results/episode_pnls_baseline.csv", index=False)

    plt.figure()
    plt.plot(df["episode"], df["pnl"])
    plt.title("Baseline Episode PnL (random selection, fixed rules)")
    plt.xlabel("episode")
    plt.ylabel("pnl")
    plt.savefig("backtest/results/pnl_curve_baseline.png", dpi=160)
    plt.close()

    s = sharpe_like(episode_pnls)
    print(f"BASELINE episodes={args.episodes} avg_pnl={sum(episode_pnls)/max(1,len(episode_pnls)):.3f} sharpe_like={s:.3f}")
    print("wrote backtest/results/episode_pnls_baseline.csv and pnl_curve_baseline.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cash", type=float, default=10000.0)
    p.add_argument("--n_markets", type=int, default=36)
    p.add_argument("--qty", type=int, default=10)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
