# Local Stock ML — Chart + Next-Day Prediction

An end-to-end ML project that runs **entirely on your local PC**:
- Downloads Yahoo Finance data
- Builds technical indicators
- Trains a classifier with time-aware CV
- Serves a Streamlit app with **price chart + next-day “Up/Down” prediction**
- Includes a **Performance** tab (backtest + strategy curve + feature importance)

## Stack
Python • pandas • scikit-learn • yfinance • Streamlit • matplotlib

## Quickstart
```bash
pip install -r requirements.txt
python src/download.py --tickers AAPL MSFT AMZN GOOGL NVDA SPY --start 2015-01-01
python src/features.py
python src/train.py
streamlit run src/app.py
