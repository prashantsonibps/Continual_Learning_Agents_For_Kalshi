from __future__ import annotations

import subprocess
from pathlib import Path
import pandas as pd
import json


def run(cmd: str) -> None:
    print(cmd)
    r = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    print(r.stdout)


def main() -> None:
    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("backtest/results").mkdir(parents=True, exist_ok=True)

    mp_path = Path("config/market_prefs.json")
    sp_path = Path("config/strategy_params.json")
    mp0 = json.loads(mp_path.read_text())
    sp0 = json.loads(sp_path.read_text())

    run("python -m backtest.run_backtest --episodes 3 --steps 120 --seed 3")

    assert Path("logs/trades_backtest.csv").exists()
    assert Path("logs/outer_loop_events.csv").exists()

    trades = pd.read_csv("logs/trades_backtest.csv")
    cats = set(trades["category"].dropna().astype(str).tolist())
    strats = set(trades["strategy_name"].dropna().astype(str).tolist())

    cats = {c for c in cats if len(c) > 0}
    strats = {s for s in strats if len(s) > 0 and s != "none"}

    assert len(cats) >= 2
    assert len(strats) >= 1

    mp1 = json.loads(mp_path.read_text())
    sp1 = json.loads(sp_path.read_text())

    changed_cat = mp0["category_weights"] != mp1["category_weights"]
    changed_strat = sp0["strategy_weights"] != sp1["strategy_weights"]

    assert changed_cat or changed_strat

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
