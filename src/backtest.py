import os
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load

from features import FEATURE_COLS

def load_latest_ticker_frame(symbol: str):
    path = f"data/processed/features_{symbol}.csv"
    return pd.read_csv(path).sort_values("date")

def make_strategy_curve(sym="AAPL", threshold=0.55):
    df = load_latest_ticker_frame(sym)
    model = load("models/model.pkl")
    proba = model.predict_proba(df[FEATURE_COLS])[:,1]
    df["proba_up"] = proba
    df["pred_up"] = (df["proba_up"] >= threshold).astype(int)

    # Realized next-day return (we use close shift already baked in target; recompute)
    df["ret1"] = df.groupby("symbol")["close"].pct_change(1).shift(-1)  # next-day return
    # Strategy: invest only when pred_up=1
    df["strat_ret"] = df["ret1"] * df["pred_up"]

    # Cumulative growth of $1
    df["strat_curve"] = (1 + df["strat_ret"].fillna(0)).cumprod()
    df["buy_hold_curve"] = (1 + df["ret1"].fillna(0)).cumprod()

    os.makedirs("outputs", exist_ok=True)
    plt.figure()
    plt.plot(pd.to_datetime(df["date"]), df["buy_hold_curve"], label=f"{sym} Buy&Hold")
    plt.plot(pd.to_datetime(df["date"]), df["strat_curve"], label=f"Strategy (p>{threshold})")
    plt.legend(); plt.title(f"Strategy vs Buy&Hold — {sym}")
    plt.xlabel("Date"); plt.ylabel("Growth of $1")
    plt.tight_layout()
    outp = f"outputs/cumulative_returns_{sym}.png"
    plt.savefig(outp); plt.close()
    print(f"[OK] Saved {outp}")

if __name__ == "__main__":
    make_strategy_curve("AAPL", 0.55)
