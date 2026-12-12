
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from io import StringIO
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(
    page_title="AI Stock Scanner V1",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 AI REVERSAL SCANNER")
st.caption("5-Minute Bullish & Bearish Scanner | V1")

st.warning(
    "Yahoo Finance data may be delayed. "
    "Confirm signals with your broker before trading."
)

@st.cache_data(ttl=3600)
def get_stocks():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()
    stocks = pd.read_csv(StringIO(response.text))
    return stocks["Symbol"].dropna().astype(str).tolist()

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def scan_stock(symbol):
    try:
        ticker = symbol + ".NS"

        df = yf.download(
            ticker,
            period="5d",
            interval="5m",
            progress=False,
            auto_adjust=True,
            threads=False
        )

        if df.empty or len(df) < 30:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df = df.dropna()

        # Ignore currently forming candle
        df = df.iloc[:-1].copy()

        if len(df) < 25:
            return None

        df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
        df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
        df["RSI"] = calculate_rsi(df["Close"])

        typical = (df["High"] + df["Low"] + df["Close"]) / 3
        date_key = pd.Series(df.index.date, index=df.index)
        pv = typical * df["Volume"]
        df["VWAP"] = pv.groupby(date_key).cumsum() / (
            df["Volume"].groupby(date_key).cumsum().replace(0, np.nan)
        )

        df["AvgVolume"] = df["Volume"].rolling(20).mean()
        df["RelVolume"] = df["Volume"] / df["AvgVolume"].replace(0, np.nan)

        df["ATR"] = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs()
        ], axis=1).max(axis=1).rolling(14).mean()

        df["PreviousHigh"] = df["High"].shift(1).rolling(10).max()
        df["PreviousLow"] = df["Low"].shift(1).rolling(10).min()

        x = df.iloc[-1]

        if pd.isna(x["RSI"]) or pd.isna(x["ATR"]) or pd.isna(x["VWAP"]):
            return None

        price = float(x["Close"])
        atr = float(x["ATR"])

        if price <= 0 or atr <= 0:
            return None

        # Bullish confirmations
        bull = [
            x["EMA9"] > x["EMA21"],
            price > x["VWAP"],
            50 < x["RSI"] < 75,
            x["RelVolume"] >= 1.2,
            price > x["PreviousHigh"]
        ]

        # Bearish confirmations
        bear = [
            x["EMA9"] < x["EMA21"],
            price < x["VWAP"],
            25 < x["RSI"] < 50,
            x["RelVolume"] >= 1.2,
            price < x["PreviousLow"]
        ]

        buy_score = sum(bull)
        sell_score = sum(bear)

        signal = "WAIT"
        entry = price
        sl = np.nan
        t1 = np.nan
        t2 = np.nan

        if buy_score == 5:
            signal = "FINAL BUY"
            sl = price - atr
            t1 = price + atr * 2
            t2 = price + atr * 3

        elif sell_score == 5:
            signal = "FINAL SELL"
            sl = price + atr
            t1 = price - atr * 2
            t2 = price - atr * 3

        return {
            "Stock": symbol,
            "Price": round(price, 2),
            "RSI": round(float(x["RSI"]), 2),
            "EMA9": round(float(x["EMA9"]), 2),
            "EMA21": round(float(x["EMA21"]), 2),
            "VWAP": round(float(x["VWAP"]), 2),
            "Rel Volume": round(float(x["RelVolume"]), 2),
            "Buy Confirm": f"{buy_score}/5",
            "Sell Confirm": f"{sell_score}/5",
            "Entry": round(entry, 2),
            "Stop Loss": round(float(sl), 2) if pd.notna(sl) else None,
            "Target 1": round(float(t1), 2) if pd.notna(t1) else None,
            "Target 2": round(float(t2), 2) if pd.notna(t2) else None,
            "Signal": signal,
            "Score": max(buy_score, sell_score) * 20
        }

    except Exception:
        return None

if st.button("🔄 START SCANNER", type="primary"):
    try:
        with st.spinner("Loading NIFTY 200 stocks..."):
            stocks = get_stocks()

        st.write(f"Total stocks: {len(stocks)}")

        results = []

        progress = st.progress(0)
        status = st.empty()

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {
                executor.submit(scan_stock, stock): stock
                for stock in stocks
            }

            total = len(futures)

            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                if result is not None:
                    results.append(result)

                progress.progress((i + 1) / total)
                status.write(f"Scanning: {i+1}/{total}")

        if results:
            output = pd.DataFrame(results)
            output = output.sort_values(
                ["Score", "Rel Volume"],
                ascending=False
            )

            st.success("Scanner completed!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Stocks Scanned", len(results))
            col2.metric(
                "BUY Signals",
                int((output["Signal"] == "FINAL BUY").sum())
            )
            col3.metric(
                "SELL Signals",
                int((output["Signal"] == "FINAL SELL").sum())
            )

            st.subheader("🏆 FINAL BUY / SELL SIGNALS")

            signals = output[
                output["Signal"].isin(["FINAL BUY", "FINAL SELL"])
            ]

            st.dataframe(
                signals,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("📊 Complete Stock Ranking")

            st.dataframe(
                output,
                use_container_width=True,
                hide_index=True
            )

            csv = output.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Scanner Results CSV",
                csv,
                "NIFTY200_SCANNER.csv",
                "text/csv"
            )

        else:
            st.warning("No valid stock data found. Try again.")

    except Exception as e:
        st.error(f"Scanner Error: {e}")

st.caption(
    "AI Stock Scanner V1 | Technical rule-based signals | "
    "Not financial advice"
  )
      
