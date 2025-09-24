# src/download.py
import argparse
import os
from datetime import date
import pandas as pd
import yfinance as yf


DEFAULT_TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "SPY"]


def _flatten_cols(cols):
    """Flatten possible MultiIndex columns and lowercase them."""
    flat = []
    for c in cols:
        if isinstance(c, tuple):
            c = "_".join([str(x) for x in c if x is not None]).strip("_")
        flat.append(str(c).strip().lower())
    return flat


def _normalize_df(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Convert yfinance output into a tidy DataFrame with:
      - 'date' column (datetime)
      - lowercase column names
      - guaranteed 'close' (using adj_close if needed)
      - 'symbol' column
    """
    # Ensure index has a name so reset_index produces a date-like column
    if raw.index.name is None:
        raw.index.name = "date"

    df = raw.reset_index()
    df.columns = _flatten_cols(df.columns)

    # Find or create 'date'
    if "date" not in df.columns:
        # Try any datetime-typed column
        dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if dt_cols:
            df = df.rename(columns={dt_cols[0]: "date"})
        else:
            # Try common patterns or first column that parses as datetime
            found = False
            for c in df.columns:
                if any(tok in c for tok in ("date", "time", "index")):
                    trycol = pd.to_datetime(df[c], errors="coerce")
                    if trycol.notna().any():
                        df["date"] = trycol
                        found = True
                        break
            if not found:
                trycol = pd.to_datetime(df.iloc[:, 0], errors="coerce")
                if trycol.notna().any():
                    df["date"] = trycol
                else:
                    # Debug info to help diagnose rare cases
                    print("[DEBUG] Columns:", list(df.columns))
                    print("[DEBUG] dtypes:\n", df.dtypes.astype(str))
                    raise ValueError("Download produced no recognizable date column.")

    # Normalize 'adj close' variants → 'adj_close'
    if "adj close" in df.columns and "adj_close" not in df.columns:
        df = df.rename(columns={"adj close": "adj_close"})
    if "adjclose" in df.columns and "adj_close" not in df.columns:
        df = df.rename(columns={"adjclose": "adj_close"})

    # Ensure we have a 'close' column (fallback to adj_close or any *close*)
    if "close" not in df.columns:
        if "adj_close" in df.columns:
            df["close"] = pd.to_numeric(df["adj_close"], errors="coerce")
        else:
            close_like = [c for c in df.columns if "close" in c]
            if close_like:
                df["close"] = pd.to_numeric(df[close_like[0]], errors="coerce")
            else:
                raise KeyError("No 'close' or 'adj_close' column found in data.")

    # Basic numeric coercions (present columns only)
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Final tidy up
    df["symbol"] = ticker
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    keep = [c for c in ["date", "open", "high", "low", "close", "adj_close", "volume", "symbol"] if c in df.columns]
    df = (
        df[keep]
        .sort_values("date")
        .dropna(subset=["date"])
        .reset_index(drop=True)
    )
    return df


def download_ticker(ticker: str, start: str, end: str):
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,    # adjusted prices are OK for this project
        group_by="column",   # avoids MultiIndex for single ticker
        progress=False
    )
    if raw is None or raw.empty:
        print(f"[WARN] No data found for {ticker}.")
        return

    df = _normalize_df(raw, ticker)

    os.makedirs("data/raw", exist_ok=True)
    out_path = f"data/raw/{ticker}.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] Saved {ticker} to {out_path} ({len(df)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*", default=DEFAULT_TICKERS)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=str(date.today()))
    args = ap.parse_args()

    for t in args.tickers:
        try:
            download_ticker(t.upper(), args.start, args.end)
        except Exception as e:
            print(f"[ERROR] {t}: {e}")


if __name__ == "__main__":
    main()
