import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

Path("backtest/results").mkdir(parents=True, exist_ok=True)

a = pd.read_csv("backtest/results/episode_pnls.csv")
b = pd.read_csv("backtest/results/episode_pnls_baseline.csv")

plt.figure()
plt.plot(a["episode"], a["pnl"], label="adaptive")
plt.plot(b["episode"], b["pnl"], label="baseline_random")
plt.title("Adaptive vs Baseline PnL")
plt.xlabel("episode")
plt.ylabel("pnl")
plt.legend()
plt.savefig("backtest/results/pnl_compare.png", dpi=160)
plt.close()

print("wrote backtest/results/pnl_compare.png")
