from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from live_trading.kalshi_demo_client import KalshiDemoClient
from live_trading.kalshi_config import load_kalshi_config


LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)


def write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)


async def one_cycle(client: KalshiDemoClient, mode: str, limit: int) -> None:
    now = datetime.now(timezone.utc).isoformat()

    markets = await client.fetch_markets(limit=limit)
    print(f"Fetched {len(markets)} markets")

    snapshot_rows = []
    for m in markets:
        snapshot_rows.append(
            {
                "ts": now,
                "mode": mode,
                "market_id": m.market_id,
                "ticker": m.ticker,
                "category": m.category,
                "title": m.title,
                "yes_price": m.yes_price,
                "no_price": m.no_price,
                "close_time": m.close_time.isoformat(),
            }
        )

    write_rows_csv(LOGS_DIR / "markets_live_snapshot.csv", snapshot_rows)

    # Portfolio snapshot (safe even if empty)
    portfolio = await client.get_positions()
    portfolio_row = {
        "ts": now,
        "mode": mode,
        "cash": portfolio.cash,
        "positions": len(portfolio.positions),
        "realized_pnl": portfolio.total_realized_pnl,
        "unrealized_pnl": portfolio.total_unrealized_pnl,
        "episode_pnl": portfolio.episode_pnl,
    }
    write_rows_csv(LOGS_DIR / "portfolio_snapshot.csv", [portfolio_row])

    runner_row = {
        "ts": now,
        "mode": mode,
        "event": "LIVE_CYCLE_COMPLETE",
        "markets_seen": len(markets),
    }
    write_rows_csv(LOGS_DIR / "live_runner_events.csv", [runner_row])

    print("Cycle complete")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dry_run", "live"], default="dry_run")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--loop", action="store_true", help="Run continuously")
    args = parser.parse_args()

    load_dotenv()

    cfg = load_kalshi_config()
    client = KalshiDemoClient(cfg)

    if args.loop:
        print("Starting continuous live loop (CTRL+C to stop)")
        while True:
            await one_cycle(client, args.mode, args.limit)
            await asyncio.sleep(30)
    else:
        await one_cycle(client, args.mode, args.limit)


if __name__ == "__main__":
    asyncio.run(main())
