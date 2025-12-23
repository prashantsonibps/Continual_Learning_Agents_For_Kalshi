from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from backtest.synthetic_markets import SyntheticUniverse
from backtest.backtest_client import BacktestClient
from agent.inner_loop import InnerLoopAgent
from meta.outer_loop import run_outer_loop_once
from backtest.metrics import sharpe_like


def ensure_dirs() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("backtest/results").mkdir(parents=True, exist_ok=True)


def run(args) -> None:
    ensure_dirs()

    universe = SyntheticUniverse(seed=args.seed)
    client = BacktestClient(universe=universe, initial_cash=args.cash)
    agent = InnerLoopAgent(client=client, config_dir=Path("config"), logs_dir=Path("logs"))

    episode_pnls = []

    for ep in range(args.episodes):
        universe.reset_episode(episode_id=ep, n_markets=args.n_markets)
        client.reset_episode()

        agent.set_outer_loop_run_id(f"ep{ep:03d}")

        for t in range(args.steps):
            universe.step(dt_hours=1.0)
            agent.step(mode="backtest", episode_id=ep, t=t)

        client.mark_and_settle()
        ps = client.get_portfolio_state()
        episode_pnls.append(ps.episode_pnl)

        run_outer_loop_once(
            logs_dir=Path("logs"),
            config_dir=Path("config"),
            mode="backtest",
            outer_loop_run_id=f"outer_{ep:03d}"
        )

    df = pd.DataFrame({"episode": list(range(args.episodes)), "pnl": episode_pnls})
    df.to_csv("backtest/results/episode_pnls.csv", index=False)

    plt.figure()
    plt.plot(df["episode"], df["pnl"])
    plt.title("Episode PnL")
    plt.xlabel("episode")
    plt.ylabel("pnl")
    plt.savefig("backtest/results/pnl_curve.png", dpi=160)
    plt.close()

    weights_path = Path("logs") / "outer_loop_events.csv"
    if weights_path.exists():
        ev = pd.read_csv(weights_path)
        plt.figure(figsize=(10, 4))
        for col in [c for c in ev.columns if c.startswith("cat_w_")]:
            plt.plot(ev["timestamp"], ev[col], label=col)
        plt.xticks(rotation=30, ha="right")
        plt.title("Category weights over time")
        plt.tight_layout()
        plt.savefig("backtest/results/weights_over_time.png", dpi=160)
        plt.close()

    s = sharpe_like(episode_pnls)
    print(f"episodes={args.episodes} avg_pnl={sum(episode_pnls)/max(1,len(episode_pnls)):.3f} sharpe_like={s:.3f}")
    print("wrote backtest/results and logs")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cash", type=float, default=10000.0)
    p.add_argument("--n_markets", type=int, default=36)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
