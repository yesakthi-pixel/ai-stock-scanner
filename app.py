
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="NIFTY 200 AI Scanner V2", layout="wide")

st.title("📈 NIFTY 200 AI REVERSAL SCANNER V2")
st.caption("5-Minute | Bullish & Bearish | Confirmation Based")

@st.cache_data(ttl=300)
def get_stocks():
    url = "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
    df = pd.read_csv(url)
    return [s + ".NS" for s in df["Symbol"].tolist()]

def analyze(symbol):
    try:
        df = yf.download(
            symbol, period="5d", interval="5m",
            progress=False, auto_adjust=True
        )

        if df.empty or len(df) < 30:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna()
        df = df.iloc[:-1]

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        ema9 = close.ewm(span=9).mean()
        ema21 = close.ewm(span=21).mean()

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = -delta.clip(upper=0).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))

        typical = (high + low + close) / 3
        vwap = (typical * volume).cumsum() / volume.cumsum()

        avg_volume = volume.rolling(20).mean()
        rel_volume = volume.iloc[-1] / avg_volume.iloc[-1]

        price = float(close.iloc[-1])
        e9 = float(ema9.iloc[-1])
        e21 = float(ema21.iloc[-1])
        rvwap = float(vwap.iloc[-1])
        rsi_value = float(rsi.iloc[-1])

        atr = float(
            pd.concat([
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs()
            ], axis=1).max(axis=1).rolling(14).mean().iloc[-1]
        )

        if not np.isfinite(atr) or atr <= 0:
            return None

        bullish = [
            price > rvwap,
            e9 > e21,
            50 < rsi_value < 75,
            rel_volume >= 1.5,
            price > float(high.iloc[-6:-1].max())
        ]

        bearish = [
            price < rvwap,
            e9 < e21,
            25 < rsi_value < 50,
            rel_volume >= 1.5,
            price < float(low.iloc[-6:-1].min())
        ]

        buy_score = sum(bullish)
        sell_score = sum(bearish)

        signal = "WAIT"
        entry = sl = t1 = t2 = np.nan

        if buy_score == 5:
            signal = "STRONG BUY"
            entry = price
            sl = price - atr * 1.5
            t1 = price + (price - sl) * 2
            t2 = price + (price - sl) * 3

        elif sell_score == 5:
            signal = "STRONG SELL"
            entry = price
            sl = price + atr * 1.5
            t1 = price - (sl - price) * 2
            t2 = price - (sl - price) * 3

        elif buy_score >= 3:
            signal = "BUY WATCH"

        elif sell_score >= 3:
            signal = "SELL WATCH"

        return {
            "Stock": symbol.replace(".NS", ""),
            "Price": round(price, 2),
            "RSI": round(rsi_value, 2),
            "EMA9": round(e9, 2),
            "EMA21": round(e21, 2),
            "VWAP": round(rvwap, 2),
            "Rel Volume": round(float(rel_volume), 2),
            "Buy Confirm": f"{buy_score}/5",
            "Sell Confirm": f"{sell_score}/5",
            "Signal": signal,
            "Entry": round(entry, 2) if np.isfinite(entry) else None,
            "Stop Loss": round(sl, 2) if np.isfinite(sl) else None,
            "Target 1": round(t1, 2) if np.isfinite(t1) else None,
            "Target 2": round(t2, 2) if np.isfinite(t2) else None,
            "RR": "1:2 / 1:3" if signal in ["STRONG BUY", "STRONG SELL"] else "-"
        }

    except Exception:
        return None

if st.button("🔄 RUN LIVE SCANNER", type="primary"):
    with st.spinner("Scanning NIFTY 200 stocks..."):
        stocks = get_stocks()
        results = []

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(analyze, s) for s in stocks]

            for future in as_completed(futures):
                result = future.result()
                if result:
                    results.append(result)

        if results:
            df = pd.DataFrame(results)

            st.success(f"Scanned {len(df)} stocks")

            st.subheader("📊 Signal Summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Strong BUY", len(df[df.Signal == "STRONG BUY"]))
            c2.metric("BUY WATCH", len(df[df.Signal == "BUY WATCH"]))
            c3.metric("Strong SELL", len(df[df.Signal == "STRONG SELL"]))
            c4.metric("SELL WATCH", len(df[df.Signal == "SELL WATCH"]))

            st.subheader("🏆 Strong BUY")
            st.dataframe(
                df[df.Signal == "STRONG BUY"].sort_values("Rel Volume", ascending=False),
                use_container_width=True
            )

            st.subheader("🔻 Strong SELL")
            st.dataframe(
                df[df.Signal == "STRONG SELL"].sort_values("Rel Volume", ascending=False),
                use_container_width=True
            )

            st.subheader("👀 Watchlist")
            st.dataframe(
                df[df.Signal.isin(["BUY WATCH", "SELL WATCH"])],
                use_container_width=True
            )

            st.subheader("📋 All Scanned Stocks")
            st.dataframe(df, use_container_width=True)

            st.download_button(
                "Download CSV",
                df.to_csv(index=False),
                "nifty200_scanner_v2.csv",
                "text/csv"
            )
        else:
            st.warning("No data received. Please try again.")

st.info("Signals are for research only. Confirm price, volume and market conditions before trading.")
        
