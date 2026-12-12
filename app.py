
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2",
    page_icon="📈",
    layout="wide"
)

st.title("📈 NIFTY 200 REVERSAL SCANNER V2")
st.caption("5-Minute Bullish & Bearish | Dynamic Score | 5/5 Confirmation")

st.warning(
    "Yahoo Finance data may be delayed. "
    "Use broker data to verify before trading."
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

    avg_gain = gain.ewm(
        alpha=1/period, min_periods=period, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/period, min_periods=period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

    return rsi


def clamp(value, low=0, high=20):
    return max(low, min(high, float(value)))


def calculate_score(price, ema9, ema21, vwap, rsi,
                    rel_volume, previous_high, previous_low, atr):

    # EMA trend strength
    ema_gap = abs(ema9 - ema21) / atr

    buy_ema = (
        clamp(ema_gap / 0.5 * 20)
        if ema9 > ema21 else 0
    )

    sell_ema = (
        clamp(ema_gap / 0.5 * 20)
        if ema9 < ema21 else 0
    )

    # VWAP strength
    buy_vwap = (
        clamp(((price - vwap) / atr) / 0.5 * 20)
        if price > vwap else 0
    )

    sell_vwap = (
        clamp(((vwap - price) / atr) / 0.5 * 20)
        if price < vwap else 0
    )

    # RSI strength
    buy_rsi = (
        clamp((1 - abs(rsi - 61.5) / 13.5) * 20)
        if 50 < rsi < 75 else 0
    )

    sell_rsi = (
        clamp((1 - abs(rsi - 38.5) / 13.5) * 20)
        if 25 < rsi < 50 else 0
    )

    # Relative volume strength
    volume_score = clamp((rel_volume - 1.0) / 1.0 * 20)

    buy_volume = volume_score
    sell_volume = volume_score

    # Breakout strength
    buy_breakout = (
        clamp(((price - previous_high) / atr) / 0.25 * 20)
        if price > previous_high else 0
    )

    sell_breakout = (
        clamp(((previous_low - price) / atr) / 0.25 * 20)
        if price < previous_low else 0
    )

    buy_score = sum([
        buy_ema, buy_vwap, buy_rsi,
        buy_volume, buy_breakout
    ])

    sell_score = sum([
        sell_ema, sell_vwap, sell_rsi,
        sell_volume, sell_breakout
    ])

    return round(buy_score, 1), round(sell_score, 1)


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

        if df.empty or len(df) < 50:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df[
            ["Open", "High", "Low", "Close", "Volume"]
        ].copy()

        df = df.dropna()
        df = df.iloc[:-1].copy()

        if len(df) < 30:
            return None

        # Indicators
        df["EMA9"] = df["Close"].ewm(
            span=9, adjust=False
        ).mean()

        df["EMA21"] = df["Close"].ewm(
            span=21, adjust=False
        ).mean()

        df["RSI"] = calculate_rsi(df["Close"])

        typical = (
            df["High"] + df["Low"] + df["Close"]
        ) / 3

        date_key = pd.Series(df.index.date, index=df.index)

        pv = typical * df["Volume"]

        df["VWAP"] = (
            pv.groupby(date_key).cumsum() /
            df["Volume"].groupby(date_key).cumsum().replace(0, np.nan)
        )

        # Previous candles volume average
        df["AvgVolume"] = (
            df["Volume"].rolling(20).mean().shift(1)
        )

        df["RelVolume"] = (
            df["Volume"] /
            df["AvgVolume"].replace(0, np.nan)
        )

        # ATR
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift()).abs(),
            (df["Low"] - df["Close"].shift()).abs()
        ], axis=1).max(axis=1)

        df["ATR"] = tr.rolling(14).mean()

        # Previous 10 candle breakout levels
        df["PreviousHigh"] = (
            df["High"].shift(1).rolling(10).max()
        )

        df["PreviousLow"] = (
            df["Low"].shift(1).rolling(10).min()
        )

        x = df.iloc[-1]

        required = [
            "RSI", "ATR", "VWAP", "RelVolume",
            "PreviousHigh", "PreviousLow",
            "EMA9", "EMA21"
        ]

        if x[required].isna().any():
            return None

        price = float(x["Close"])
        atr = float(x["ATR"])
        rsi = float(x["RSI"])
        ema9 = float(x["EMA9"])
        ema21 = float(x["EMA21"])
        vwap = float(x["VWAP"])
        relvol = float(x["RelVolume"])
        prev_high = float(x["PreviousHigh"])
        prev_low = float(x["PreviousLow"])

        if price <= 0 or atr <= 0 or relvol < 0:
            return None

        # Five bullish confirmations
        bull = [
            ema9 > ema21,
            price > vwap,
            50 < rsi < 75,
            relvol >= 1.2,
            price > prev_high
        ]

        # Five bearish confirmations
        bear = [
            ema9 < ema21,
            price < vwap,
            25 < rsi < 50,
            relvol >= 1.2,
            price < prev_low
        ]

        buy_confirm = sum(bull)
        sell_confirm = sum(bear)

        buy_score, sell_score = calculate_score(
            price, ema9, ema21, vwap, rsi,
            relvol, prev_high, prev_low, atr
        )

        signal = "WAIT"
        entry = price
        sl = None
        t1 = None
        t2 = None
        rr1 = None
        rr2 = None

        # Strict 5/5 confirmation
        if buy_confirm == 5:
            signal = "FINAL BUY"
            sl = price - atr
            t1 = price + (atr * 2)
            t2 = price + (atr * 3)

        elif sell_confirm == 5:
            signal = "FINAL SELL"
            sl = price + atr
            t1 = price - (atr * 2)
            t2 = price - (atr * 3)

        if sl is not None:
            risk = abs(entry - sl)
            rr1 = round(abs(t1 - entry) / risk, 2)
            rr2 = round(abs(t2 - entry) / risk, 2)

        score = max(buy_score, sell_score)

        if signal == "FINAL BUY":
            quality = "BUY CONFIRMED"
        elif signal == "FINAL SELL":
            quality = "SELL CONFIRMED"
        elif score >= 70:
            quality = "HIGH WATCH"
        elif score >= 50:
            quality = "WATCH"
        else:
            quality = "LOW"

        if rsi >= 70:
            rsi_status = "OVERBOUGHT"
        elif rsi <= 30:
            rsi_status = "OVERSOLD"
        else:
            rsi_status = "NORMAL"

        return {
            "Stock": symbol,
            "Price": round(price, 2),
            "RSI": round(rsi, 2),
            "RSI Status": rsi_status,
            "EMA9": round(ema9, 2),
            "EMA21": round(ema21, 2),
            "VWAP": round(vwap, 2),
            "Rel Volume": round(relvol, 2),
            "Buy Confirm": f"{buy_confirm}/5",
            "Sell Confirm": f"{sell_confirm}/5",
            "Buy Score": buy_score,
            "Sell Score": sell_score,
            "Entry": round(entry, 2),
            "Stop Loss": round(sl, 2) if sl is not None else None,
            "Target 1": round(t1, 2) if t1 is not None else None,
            "Target 2": round(t2, 2) if t2 is not None else None,
            "RR T1": rr1,
            "RR T2": rr2,
            "Signal": signal,
            "Score": round(score, 1),
            "Quality": quality
        }

    except Exception:
        return None


# SCANNER UI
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

            col1.metric("Stocks Scanned", len(output))

            col2.metric(
                "BUY Signals",
                int((output["Signal"] == "FINAL BUY").sum())
            )

            col3.metric(
                "SELL Signals",
                int((output["Signal"] == "FINAL SELL").sum())
            )

            # BEST BUY
            st.subheader("🟢 TOP 5 BUY WATCHLIST")

            top_buy = output[
                output["Buy Confirm"].isin(["4/5", "5/5"])
            ].sort_values("Buy Score", ascending=False).head(5)

            st.dataframe(
                top_buy,
                use_container_width=True,
                hide_index=True
            )

            # BEST SELL
            st.subheader("🔴 TOP 5 SELL WATCHLIST")

            top_sell = output[
                output["Sell Confirm"].isin(["4/5", "5/5"])
            ].sort_values("Sell Score", ascending=False).head(5)

            st.dataframe(
                top_sell,
                use_container_width=True,
                hide_index=True
            )

            # FINAL SIGNALS
            st.subheader("🏆 FINAL BUY / SELL SIGNALS")

            signals = output[
                output["Signal"].isin(
                    ["FINAL BUY", "FINAL SELL"]
                )
            ]

            st.dataframe(
                signals,
                use_container_width=True,
                hide_index=True
            )

            # COMPLETE RANKING
            st.subheader("📊 COMPLETE STOCK RANKING")

            st.dataframe(
                output,
                use_container_width=True,
                hide_index=True
            )

            # DOWNLOAD
            csv = output.to_csv(index=False).encode("utf-8")

            st.download_button(
                "📥 Download Scanner CSV",
                csv,
                "NIFTY200_SCANNER_V2.csv",
                "text/csv"
            )

        else:
            st.warning("No valid stock data found. Try again.")

    except Exception as e:
        st.error(f"Scanner Error: {e}")


st.caption(
    "NIFTY 200 Scanner V2 | Rule-based technical scoring | "
    "Not financial advice"
        )
        
