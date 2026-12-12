
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2",
    page_icon="📈",
    layout="wide"
)

st.title("🚀 NIFTY 200 AI REVERSAL SCANNER V2")
st.caption("5-Minute | Bullish + Bearish | 5 Confirmations")

# SETTINGS
REFRESH_SECONDS = 180
MAX_WORKERS = 8

# AUTO REFRESH
st.sidebar.header("Scanner Settings")
refresh = st.sidebar.checkbox("Auto Refresh", value=False)
if refresh:
    st.sidebar.caption("Refresh every 3 minutes")
    st.markdown(
        f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">',
        unsafe_allow_html=True
    )

# LOAD NIFTY 200 STOCKS
@st.cache_data(ttl=86400)
def get_stocks():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
    headers = {"User-Agent": "Mozilla/5.0"}

    response = requests.get(
        url, headers=headers, timeout=20
    )
    response.raise_for_status()

    from io import StringIO
    df = pd.read_csv(StringIO(response.text))

    symbols = df["Symbol"].dropna().astype(str).tolist()
    return [s.strip() + ".NS" for s in symbols]

# INDICATORS
def calculate_indicators(df):

    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]

    required = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in required):
        return None

    df = df.dropna(subset=required)

    if len(df) < 30:
        return None

    # EMA
    df["ema9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["ema21"] = df["close"].ewm(
        span=21, adjust=False
    ).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].fillna(50)

    # VWAP
    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    df["vwap"] = (
        (typical * df["volume"]).cumsum()
        / df["volume"].replace(0, np.nan).cumsum()
    )

    # ATR
    prev_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)

    df["atr"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Relative Volume
    df["avg_volume"] = df["volume"].rolling(20).mean()
    df["rel_volume"] = (
        df["volume"] /
        df["avg_volume"].replace(0, np.nan)
    )

    return df

# SIGNAL CALCULATION
def analyze_stock(symbol):

    try:
        raw = yf.Ticker(symbol).history(
            period="5d",
            interval="5m",
            auto_adjust=False
        )

        if raw is None or len(raw) < 35:
            return None

        df = calculate_indicators(raw)

        if df is None:
            return None

        # Exclude currently forming candle
        df = df.iloc[:-1].copy()

        if len(df) < 25:
            return None

        last = df.iloc[-1]
        previous = df.iloc[-2]

        price = float(last["close"])
        atr = float(last["atr"])
        rsi = float(last["rsi"])
        ema9 = float(last["ema9"])
        ema21 = float(last["ema21"])
        vwap = float(last["vwap"])
        rel_vol = float(last["rel_volume"])

        if not np.isfinite([price, atr, rsi, ema9,
                            ema21, vwap, rel_vol]).all():
            return None

        if atr <= 0:
            return None

        # 5 CONFIRMATIONS
        buy_checks = [
            ema9 > ema21,
            price > vwap,
            50 < rsi < 70,
            rel_vol >= 1.2,
            price > previous["high"]
        ]

        sell_checks = [
            ema9 < ema21,
            price < vwap,
            30 < rsi < 50,
            rel_vol >= 1.2,
            price < previous["low"]
        ]

        buy_count = sum(buy_checks)
        sell_count = sum(sell_checks)

        signal = "WAIT"
        side = ""

        if buy_count == 5:
            signal = "FINAL BUY"
            side = "BUY"

        elif sell_count == 5:
            signal = "FINAL SELL"
            side = "SELL"

        elif buy_count >= 3 and buy_count > sell_count:
            signal = "BUY WATCH"

        elif sell_count >= 3 and sell_count > buy_count:
            signal = "SELL WATCH"

        # ENTRY / SL / TARGET
        if side == "BUY":
            entry = price
            sl = entry - (1.5 * atr)
            risk = entry - sl
            target1 = entry + (1.5 * risk)
            target2 = entry + (3 * risk)

        elif side == "SELL":
            entry = price
            sl = entry + (1.5 * atr)
            risk = sl - entry
            target1 = entry - (1.5 * risk)
            target2 = entry - (3 * risk)

        else:
            entry = price
            sl = np.nan
            target1 = np.nan
            target2 = np.nan

        return {
            "Stock": symbol.replace(".NS", ""),
            "Price": round(price, 2),
            "Signal": signal,
            "BUY Confirm": f"{buy_count}/5",
            "SELL Confirm": f"{sell_count}/5",
            "RSI": round(rsi, 2),
            "EMA9": round(ema9, 2),
            "EMA21": round(ema21, 2),
            "VWAP": round(vwap, 2),
            "Rel Volume": round(rel_vol, 2),
            "ATR": round(atr, 2),
            "Entry": round(entry, 2),
            "Stop Loss": round(sl, 2) if np.isfinite(sl) else None,
            "Target 1": round(target1, 2) if np.isfinite(target1) else None,
            "Target 2": round(target2, 2) if np.isfinite(target2) else None,
            "RR T2": "1:3" if side else "-"
        }

    except Exception:
        return None

# RUN SCANNER
if st.button("🔄 RUN SCANNER", type="primary"):

    st.cache_data.clear()

    with st.spinner("Loading NIFTY 200 stocks..."):

        try:
            stocks = get_stocks()
        except Exception as e:
            st.error(f"Stock list error: {e}")
            st.stop()

        results = []

        progress = st.progress(0)
        status = st.empty()

        completed = 0

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(analyze_stock, s): s
                for s in stocks
            }

            for future in as_completed(futures):

                result = future.result()

                if result:
                    results.append(result)

                completed += 1

                progress.progress(
                    completed / len(stocks)
                )

                status.write(
                    f"Scanned {completed}/{len(stocks)}"
                )

    if not results:
        st.warning(
            "No data received. Please try again."
        )
        st.stop()

    result_df = pd.DataFrame(results)

    buys = result_df[
        result_df["Signal"] == "FINAL BUY"
    ].sort_values("Rel Volume", ascending=False)

    sells = result_df[
        result_df["Signal"] == "FINAL SELL"
    ].sort_values("Rel Volume", ascending=False)

    buy_watch = result_df[
        result_df["Signal"] == "BUY WATCH"
    ]

    sell_watch = result_df[
        result_df["Signal"] == "SELL WATCH"
    ]

    # SUMMARY
    st.divider()
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Stocks Scanned", len(result_df))
    c2.metric("FINAL BUY", len(buys))
    c3.metric("FINAL SELL", len(sells))
    c4.metric(
        "WATCH Signals",
        len(buy_watch) + len(sell_watch)
    )

    # TOP 5 BUY
    st.subheader("🟢 TOP 5 BUY WATCHLIST")

    if len(buys):
        st.dataframe(
            buys.head(5),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No 5/5 FINAL BUY signals.")

    # TOP 5 SELL
    st.subheader("🔴 TOP 5 SELL WATCHLIST")

    if len(sells):
        st.dataframe(
            sells.head(5),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No 5/5 FINAL SELL signals.")

    # WATCHLIST
    st.subheader("🟡 WATCHLIST")

    watch = pd.concat(
        [buy_watch, sell_watch],
        ignore_index=True
    )

    st.dataframe(
        watch,
        use_container_width=True,
        hide_index=True
    )

    # ALL STOCKS
    st.subheader("📊 ALL SCANNED STOCKS")

    st.dataframe(
        result_df.sort_values(
            "Rel Volume", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Last updated: " +
        datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).strftime("%d-%m-%Y %I:%M:%S %p")
    )

    st.success("Scanner completed successfully!")

else:
    st.info(
        "Click RUN SCANNER to scan NIFTY 200 stocks."
    )

st.warning(
    "Educational scanner only. Signals are not guaranteed. "
    "Verify live price, liquidity and risk before trading."
  )
      
