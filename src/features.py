# src/features.py
import argparse
import os
import pandas as pd
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands

FEATURE_COLS = [
    "ma_5","ma_10","ma_20",
    "return_1d","return_5d",
    "vol_std_10","vol_std_20",
    "rsi_14","bb_high_dev","bb_low_dev",
    "dow","month"
]

NUMERIC_COLS = ["open","high","low","close","adj_close","volume"]

def _coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names (handle MultiIndex), dtypes, and required fields."""
    # 1) Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            "_".join([str(x) for x in tup if x is not None]).strip("_")
            for tup in df.columns.to_list()
        ]
    else:
        df.columns = [str(c) for c in df.columns]

    # 2) Lowercase all names
    df = df.rename(columns={c: c.lower() for c in df.columns})

    # 3) Normalize common variants
    # - yfinance sometimes gives 'adj close', 'adj_close', or 'adjclose'
    norm_map = {}
    for cand in ("adj close", "adj_close", "adjclose"):
        if cand in df.columns:
            norm_map[cand] = "adj_close"
            break
    if norm_map:
        df = df.rename(columns=norm_map)

    # Ensure symbol exists (the app sets it; CSVs from download.py also have it)
    if "symbol" not in df.columns:
        df["symbol"] = "UNKNOWN"

    # 4) Parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    elif "datetime" in df.columns:
        df["date"] = pd.to_datetime(df["datetime"], errors="coerce")
    else:
        # Sometimes the index is the date (e.g., straight from yfinance)
        if df.index.name and "date" in str(df.index.name).lower():
            df = df.reset_index().rename(columns={df.index.name: "date"})
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        else:
            raise ValueError("No date column found in input data.")

    # 5) Coerce numeric price columns where present
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 6) Sort & drop unusable rows
    df = (
        df.sort_values(["symbol", "date"])
          .dropna(subset=["date", "close"])
          .reset_index(drop=True)
    )
    return df

def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = _coerce_schema(df).copy()

    # Simple returns
    df["return_1d"] = df.groupby("symbol")["close"].pct_change(1)
    df["return_5d"] = df.groupby("symbol")["close"].pct_change(5)

    # Moving averages
    gclose = df.groupby("symbol")["close"]
    df["ma_5"]  = gclose.transform(lambda s: s.rolling(5).mean())
    df["ma_10"] = gclose.transform(lambda s: s.rolling(10).mean())
    df["ma_20"] = gclose.transform(lambda s: s.rolling(20).mean())

    # Volatility of returns
    gret = df.groupby("symbol")["return_1d"]
    df["vol_std_10"] = gret.transform(lambda s: s.rolling(10).std())
    df["vol_std_20"] = gret.transform(lambda s: s.rolling(20).std())

    # RSI & Bollinger (per symbol windowed)
    parts = []
    for sym, dx in df.groupby("symbol", group_keys=False):
        # guard against too-short segments
        if len(dx) < 25:
            continue
        rsi = RSIIndicator(close=dx["close"], window=14)
        bb  = BollingerBands(close=dx["close"], window=20, window_dev=2)

        tmp = dx.copy()
        tmp["rsi_14"] = rsi.rsi()

        mid  = bb.bollinger_mavg()
        high = bb.bollinger_hband()
        low  = bb.bollinger_lband()

        width = (high - low).replace(0, 1e-9)
        tmp["bb_high_dev"] = (high - tmp["close"]) / width
        tmp["bb_low_dev"]  = (tmp["close"] - low) / width

        parts.append(tmp)

    if not parts:
        return pd.DataFrame(columns=df.columns.tolist() + FEATURE_COLS + ["target_up"])

    df = pd.concat(parts, ignore_index=True)

    # Calendar features
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Target: tomorrow up/down
    df["target_up"] = (df.groupby("symbol")["close"].shift(-1) > df["close"]).astype(int)

    # Drop rows with any NaNs from rolling windows + features used
    df = df.dropna(subset=FEATURE_COLS + ["target_up"]).reset_index(drop=True)
    return df

def process_all():
    os.makedirs("data/processed", exist_ok=True)
    for path in os.listdir("data/raw"):
        if not path.endswith(".csv"):
            continue
        sym = path.replace(".csv","")
        df = pd.read_csv(f"data/raw/{path}")
        if df.empty:
            print(f"[WARN] {sym}: empty raw file")
            continue
        out = _build_features(df)
        if out.empty:
            print(f"[WARN] {sym}: not enough data after feature build")
            continue
        out_path = f"data/processed/features_{sym}.csv"
        out.to_csv(out_path, index=False)
        print(f"[OK] {sym}: features -> {out_path} ({len(out)} rows)")

if __name__ == "__main__":
    process_all()
