# src/app.py
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from joblib import load
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.inspection import permutation_importance

# app.py and features.py are siblings in src/
from features import _build_features, FEATURE_COLS

# ---------- Page config ----------
st.set_page_config(page_title="Stock ML Demo", layout="wide")
st.title("📈 Stock Chart + Next-Day Prediction")

# ---------- Helpers ----------
def _flatten_cols(cols):
    """Flatten possible MultiIndex columns and lowercase them."""
    out = []
    for c in cols:
        if isinstance(c, tuple):
            c = "_".join([str(x) for x in c if x is not None]).strip("_")
        out.append(str(c).strip().lower())
    return out

def _normalize_live_df(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return df with guaranteed 'date', 'close', and 'symbol' columns."""
    if raw.index.name is None:
        raw.index.name = "date"
    df = raw.reset_index()
    df.columns = _flatten_cols(df.columns)

    # Detect/ensure 'date'
    if "date" not in df.columns:
        dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if dt_cols:
            df = df.rename(columns={dt_cols[0]: "date"})
        else:
            found = False
            for c in df.columns:
                if any(tok in c for tok in ("date", "time", "index")):
                    trycol = pd.to_datetime(df[c], errors="coerce")
                    if trycol.notna().any():
                        df["date"] = trycol; found = True; break
            if not found:
                trycol = pd.to_datetime(df.iloc[:, 0], errors="coerce")
                if trycol.notna().any():
                    df["date"] = trycol
                else:
                    st.error(f"Could not detect a date column. Columns: {list(df.columns)}")
                    st.stop()

    # Normalize adj close variants → adj_close
    if "adj close" in df.columns and "adj_close" not in df.columns:
        df = df.rename(columns={"adj close": "adj_close"})
    if "adjclose" in df.columns and "adj_close" not in df.columns:
        df = df.rename(columns={"adjclose": "adj_close"})

    # Ensure 'close'
    if "close" not in df.columns:
        if "adj_close" in df.columns:
            df["close"] = pd.to_numeric(df["adj_close"], errors="coerce")
        else:
            close_like = [c for c in df.columns if "close" in c]
            if close_like:
                df["close"] = pd.to_numeric(df[close_like[0]], errors="coerce")
            else:
                st.error("Couldn't find a 'close' or 'adj close' column in the data."); st.stop()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["symbol"] = ticker
    return df

@st.cache_data(show_spinner=False)
def fetch_prices(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Cached yfinance download + normalization."""
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,    # adjusted prices are fine
        group_by="column",   # avoids MultiIndex for single ticker
        progress=False
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    return _normalize_live_df(raw, ticker)

@st.cache_resource(show_spinner=False)
def load_model():
    """Load model from models/ regardless of running from root or src/."""
    try:
        return load(os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl"))
    except FileNotFoundError:
        return load("models/model.pkl")

# ---------- Sidebar controls ----------
with st.sidebar:
    ticker = st.text_input("Ticker", "AAPL").upper().strip()
    start  = st.date_input("Start", date.today() - timedelta(days=365*2))
    end    = st.date_input("End", date.today())
    threshold = st.slider("Decision threshold (Up)", 0.50, 0.80, 0.55, 0.01)

# ---------- Tabs ----------
tabs = st.tabs(["🔮 Predict", "📊 Performance"])

# ---------- Predict tab ----------
with tabs[0]:
    col1, col2 = st.columns([2, 1])
    if st.button("Get chart & predict", key="predict"):
        df = fetch_prices(ticker, start, end)
        if df.empty:
            st.error("No data found. Try another ticker or broaden the date range.")
            st.stop()

        with col1:
            st.subheader(f"{ticker} Price (Close/Adj Close)")
            chart_data = df.dropna(subset=["date", "close"]).set_index("date")[["close"]]
            st.line_chart(chart_data)

        try:
            feat = _build_features(df)
        except Exception as e:
            st.error(f"Feature build failed: {e}")
            st.stop()

        if feat.empty:
            st.error("Not enough data to compute features; expand the date range.")
            st.stop()

        model = load_model()
        # Pass a DataFrame with named columns to avoid sklearn warnings
        X_last = feat[FEATURE_COLS].iloc[[-1]]
        proba = float(model.predict_proba(X_last)[0, 1])
        pred_up = proba >= threshold

        with col2:
            st.subheader("Prediction (Next Trading Day)")
            st.metric("Direction", "Up" if pred_up else "Down", f"{proba:.2%}")
            st.caption("Based on last available day’s indicators")
            cols_to_show = [c for c in ["date","close","rsi_14","ma_10","ma_20","return_1d"] if c in feat.columns]
            st.dataframe(feat.tail(5)[cols_to_show].reset_index(drop=True))
        st.success("Done ✅")

# ---------- Performance tab ----------
with tabs[1]:
    st.write("Backtest on the selected date range using time-aware splits.")
    if st.button("Run backtest", key="backtest"):
        df = fetch_prices(ticker, start, end)
        if df.empty:
            st.error("No data found."); st.stop()
        feat = _build_features(df)
        if feat.empty:
            st.error("Not enough data to compute features."); st.stop()

        model = load_model()
        X = feat[FEATURE_COLS]        # keep names for sklearn
        y = feat["target_up"]

        # TimeSeries CV
        tscv = TimeSeriesSplit(n_splits=5)
        proba_oof = np.zeros(len(y))
        for tr, te in tscv.split(X):
            model.fit(X.iloc[tr], y.iloc[tr])
            proba_oof[te] = model.predict_proba(X.iloc[te])[:, 1]

        y_pred = (proba_oof >= 0.5).astype(int)
        metrics = {
            "Accuracy": accuracy_score(y, y_pred),
            "Precision (Up)": precision_score(y, y_pred, zero_division=0),
            "Recall (Up)": recall_score(y, y_pred, zero_division=0),
            "F1 (Up)": f1_score(y, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, proba_oof),
            "Hit rate": float((y_pred == y).mean()),
        }
        st.json({k: round(v, 4) for k, v in metrics.items()})

        # Strategy curve (fixed threshold 0.55 for fairness)
        feat = feat.copy()
        feat["proba_up"] = proba_oof
        feat["pred_up"] = (feat["proba_up"] >= 0.55).astype(int)
        feat["ret1"] = feat.groupby("symbol")["close"].pct_change(1).shift(-1)
        feat["strat_ret"] = feat["ret1"] * feat["pred_up"]
        feat["strat_curve"] = (1 + feat["strat_ret"].fillna(0)).cumprod()
        feat["bh_curve"] = (1 + feat["ret1"].fillna(0)).cumprod()

        st.line_chart(
            feat.set_index(pd.to_datetime(feat["date"]))[["bh_curve", "strat_curve"]]
        )

        # Permutation importance (quick, model-agnostic)
        model.fit(X, y)
        pi = permutation_importance(model, X, y, n_repeats=5, random_state=42)
        imp = (
            pd.DataFrame({"feature": FEATURE_COLS, "importance": pi.importances_mean})
            .sort_values("importance", ascending=False)
            .head(10)
            .reset_index(drop=True)
        )
        st.subheader("Top Features (Permutation Importance)")
        st.dataframe(imp)
