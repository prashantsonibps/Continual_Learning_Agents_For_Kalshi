from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict
import pandas as pd
import math


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


def _softmax(xs: Dict[str, float], temp: float = 1.0) -> Dict[str, float]:
    keys = list(xs.keys())
    vals = [float(xs[k]) for k in keys]
    m = max(vals) if vals else 0.0
    exps = [math.exp((v - m) / max(1e-6, temp)) for v in vals]
    s = sum(exps) if exps else 1.0
    return {k: (e / s) for k, e in zip(keys, exps)}


def _bandit_update(old_w: Dict[str, float], perf: Dict[str, float], lr: float = 0.35) -> Dict[str, float]:
    if not perf:
        return old_w
    base = {k: float(old_w.get(k, 1.0)) for k in old_w.keys()}
    score = {k: float(perf.get(k, 0.0)) for k in base.keys()}
    probs = _softmax(score, temp=1.0)
    new_w = {}
    for k in base.keys():
        new_w[k] = max(0.05, (1.0 - lr) * base[k] + lr * (1.0 + 3.0 * probs.get(k, 0.0)))
    return new_w


def _risk_adjusted_pnl(group: pd.DataFrame) -> float:
    if group.empty:
        return 0.0
    x = group["episode_pnl"].astype(float).values
    mu = float(x.mean())
    sd = float(x.std() + 1e-6)
    return float(mu / sd)


def run_outer_loop_once(logs_dir: Path, config_dir: Path, mode: str, outer_loop_run_id: str) -> None:
    trades_path = logs_dir / f"trades_{mode}.csv"
    if not trades_path.exists():
        return

    trades = pd.read_csv(trades_path)
    trades = trades[trades["mode"] == mode].copy()
    if trades.empty:
        return

    mp_path = config_dir / "market_prefs.json"
    sp_path = config_dir / "strategy_params.json"

    mp = _load_json(mp_path)
    sp = _load_json(sp_path)

    cat_old = {k: float(v) for k, v in mp["category_weights"].items()}
    strat_old = {k: float(v) for k, v in sp["strategy_weights"].items()}

    recent = trades.tail(4000).copy()

    cat_perf = {}
    for cat, g in recent.groupby("category"):
        if isinstance(cat, str) and cat.strip():
            cat_perf[str(cat)] = _risk_adjusted_pnl(g)

    strat_perf = {}
    for sname, g in recent.groupby("strategy_name"):
        if sname in strat_old:
            strat_perf[str(sname)] = _risk_adjusted_pnl(g)

    cat_new = _bandit_update(cat_old, cat_perf, lr=0.40)
    strat_new = _bandit_update(strat_old, strat_perf, lr=0.35)

    mp["category_weights"] = {k: float(v) for k, v in cat_new.items()}
    sp["strategy_weights"] = {k: float(v) for k, v in strat_new.items()}

    _write_json(mp_path, mp)
    _write_json(sp_path, sp)

    ev_path = logs_dir / "outer_loop_events.csv"
    row = {"timestamp": _utc_now_iso(), "mode": mode, "outer_loop_run_id": outer_loop_run_id}
    for k, v in cat_old.items():
        row[f"cat_old_{k}"] = v
    for k, v in cat_new.items():
        row[f"cat_w_{k}"] = v
    for k, v in strat_old.items():
        row[f"strat_old_{k}"] = v
    for k, v in strat_new.items():
        row[f"strat_w_{k}"] = v

    df = pd.DataFrame([row])
    if ev_path.exists():
        df.to_csv(ev_path, mode="a", header=False, index=False)
    else:
        df.to_csv(ev_path, mode="w", header=True, index=False)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="backtest")
    args = p.parse_args()
    run_outer_loop_once(Path("logs"), Path("config"), args.mode, outer_loop_run_id="manual")
    print("outer loop done")


if __name__ == "__main__":
    main()
