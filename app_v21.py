
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from io import StringIO
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.1",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 NIFTY 200 AI DUAL TIMEFRAME SCANNER")
st.caption("3-Min Entry | 5-Min Trend Confirmation")

MAX_WORKERS = 6

# --------------------------------
# STOCK LIST
# --------------------------------

@st.cache_data(ttl=86400)
def get_stocks():

    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20
    )

    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text))

    return [
        str(s).strip() + ".NS"
        for s in data["Symbol"].dropna()
    ]


# --------------------------------
# RESAMPLE 1 MIN DATA
# --------------------------------

def make_timeframe(raw, minutes):

    df = raw.copy()

    if df.empty:
        return None

    df.columns = [str(c).lower() for c in df.columns]

    required = ["open", "high", "low", "close", "volume"]

    if not all(c in df.columns for c in required):
        return None

    df = df[required].dropna()

    frames = []

    # Separate each trading day
    for day, group in df.groupby(df.index.date):

        group = group.sort_index()

        candles = group.resample(
            f"{minutes}min",
            origin="start_day",
            label="right",
            closed="right"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        })

        candles = candles.dropna()

        if len(candles) > 1:
            # Exclude latest candle for safety
            candles = candles.iloc[:-1]

        frames.append(candles)

    if not frames:
        return None

    result = pd.concat(frames).sort_index()

    if len(result) < 25:
        return None

    return result


# --------------------------------
# INDICATORS
# --------------------------------

def indicators(df):

    df = df.copy()

    df["EMA9"] = df["close"].ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = df["close"].ewm(
        span=21, adjust=False
    ).mean()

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

    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)

    # Daily reset VWAP
    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    pv = typical * df["volume"]

    df["VWAP"] = (
        pv.groupby(df.index.date).cumsum()
        /
        df["volume"].groupby(df.index.date).cumsum()
        .replace(0, np.nan)
    )

    # ATR
    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Relative volume against previous 20 candles
    df["AVG_VOL"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["RELVOL"] = (
        df["volume"] /
        df["AVG_VOL"].replace(0, np.nan)
    )

    return df


# --------------------------------
# FIVE CONFIRMATIONS
# --------------------------------

def get_signal(df):

    if df is None or len(df) < 25:
        return None

    df = indicators(df)

    last = df.iloc[-1]
    previous = df.iloc[-2]

    values = [
        last["close"],
        last["EMA9"],
        last["EMA21"],
        last["RSI"],
        last["VWAP"],
        last["ATR"],
        last["RELVOL"]
    ]

    if not np.isfinite(values).all():
        return None

    price = float(last["close"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    rsi = float(last["RSI"])
    vwap = float(last["VWAP"])
    atr = float(last["ATR"])
    relvol = float(last["RELVOL"])

    if atr <= 0:
        return None

    buy_checks = [
        ema9 > ema21,
        price > vwap,
        50 < rsi < 70,
        relvol >= 1.2,
        price > float(previous["high"])
    ]

    sell_checks = [
        ema9 < ema21,
        price < vwap,
        30 < rsi < 50,
        relvol >= 1.2,
        price < float(previous["low"])
    ]

    return {
        "price": price,
        "rsi": rsi,
        "ema9": ema9,
        "ema21": ema21,
        "vwap": vwap,
        "atr": atr,
        "relvol": relvol,
        "buy": sum(buy_checks),
        "sell": sum(sell_checks)
    }


# --------------------------------
# MULTI TIMEFRAME ANALYSIS
# --------------------------------

def analyze_stock(symbol):

    try:

        raw = yf.Ticker(symbol).history(
            period="5d",
            interval="1m",
            auto_adjust=False
        )

        if raw is None or len(raw) < 100:
            return None

        # Build 3-minute and 5-minute candles
        df3 = make_timeframe(raw, 3)
        df5 = make_timeframe(raw, 5)

        signal3 = get_signal(df3)
        signal5 = get_signal(df5)

        if signal3 is None or signal5 is None:
            return None

        b3 = signal3["buy"]
        s3 = signal3["sell"]

        b5 = signal5["buy"]
        s5 = signal5["sell"]

        # Final decision
        signal = "WAIT"
        side = ""

        if b3 == 5 and b5 == 5:
            signal = "STRONG BUY"
            side = "BUY"

        elif s3 == 5 and s5 == 5:
            signal = "STRONG SELL"
            side = "SELL"

        elif b3 >= 4 and b5 >= 4 and b3 > s3 and b5 > s5:
            signal = "BUY WATCH"

        elif s3 >= 4 and s5 >= 4 and s3 > b3 and s5 > b5:
            signal = "SELL WATCH"

        # Entry and risk calculation
        entry = signal3["price"]
        atr = signal3["atr"]

        if side == "BUY":

            sl = entry - 1.5 * atr
            risk = entry - sl

            target1 = entry + 1.5 * risk
            target2 = entry + 3 * risk

        elif side == "SELL":

            sl = entry + 1.5 * atr
            risk = sl - entry

            target1 = entry - 1.5 * risk
            target2 = entry - 3 * risk

        else:

            sl = np.nan
            target1 = np.nan
            target2 = np.nan

        # Combined score
        score = (
            b3 + b5 if b3 + b5 > s3 + s5
            else s3 + s5
        )

        return {
            "Stock": symbol.replace(".NS", ""),
            "Price": round(entry, 2),
            "Signal": signal,

            "3M BUY": f"{b3}/5",
            "3M SELL": f"{s3}/5",

            "5M BUY": f"{b5}/5",
            "5M SELL": f"{s5}/5",

            "RSI 3M": round(signal3["rsi"], 2),
            "RSI 5M": round(signal5["rsi"], 2),

            "VWAP 3M": round(signal3["vwap"], 2),
            "VWAP 5M": round(signal5["vwap"], 2),

            "RelVol 3M": round(signal3["relvol"], 2),
            "RelVol 5M": round(signal5["relvol"], 2),

            "ATR": round(atr, 2),

            "Entry": round(entry, 2),

            "Stop Loss": round(sl, 2)
                if np.isfinite(sl) else None,

            "Target 1": round(target1, 2)
                if np.isfinite(target1) else None,

            "Target 2": round(target2, 2)
                if np.isfinite(target2) else None,

            "RR T2": "1:3" if side else "-",

            "Score": score
        }

    except Exception:
        return None


# --------------------------------
# USER INTERFACE
# --------------------------------

st.sidebar.header("Scanner Controls")

st.sidebar.write("Universe: NIFTY 200")
st.sidebar.write("Timeframes: 3M + 5M")
st.sidebar.write("Confirmations: 5 + 5")

if st.button("🚀 RUN DUAL TIMEFRAME SCANNER",
             type="primary"):

    try:

        stocks = get_stocks()

    except Exception as e:

        st.error(f"Stock list error: {e}")
        st.stop()

    results = []

    progress = st.progress(0)
    status = st.empty()

    with st.spinner("Scanning 3M + 5M data..."):

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(analyze_stock, s): s
                for s in stocks
            }

            completed = 0

            for future in as_completed(futures):

                result = future.result()

                if result is not None:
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
            "No valid data. Try again later."
        )
        st.stop()

    df = pd.DataFrame(results)

    # STRONG SIGNALS
    buys = df[
        df["Signal"] == "STRONG BUY"
    ].sort_values("Score", ascending=False)

    sells = df[
        df["Signal"] == "STRONG SELL"
    ].sort_values("Score", ascending=False)

    buy_watch = df[
        df["Signal"] == "BUY WATCH"
    ]

    sell_watch = df[
        df["Signal"] == "SELL WATCH"
    ]

    # SUMMARY
    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Scanned", len(df))
    c2.metric("Strong Buy", len(buys))
    c3.metric("Strong Sell", len(sells))
    c4.metric(
        "Watch",
        len(buy_watch) + len(sell_watch)
    )

    # BUY
    st.subheader("🟢 TOP 5 STRONG BUY")

    if not buys.empty:

        st.dataframe(
            buys.head(5),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No Strong BUY signals.")

    # SELL
    st.subheader("🔴 TOP 5 STRONG SELL")

    if not sells.empty:

        st.dataframe(
            sells.head(5),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No Strong SELL signals.")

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

    # ALL
    st.subheader("📊 ALL SCANNED STOCKS")

    st.dataframe(
        df.sort_values(
            "Score", ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Updated: " +
        datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).strftime("%d-%m-%Y %I:%M:%S %p")
    )

    st.success("Dual Timeframe Scan Completed!")

else:

    st.info(
        "Press RUN DUAL TIMEFRAME SCANNER to start."
    )

st.warning(
    "Yahoo Finance data may be delayed or incomplete. "
    "This scanner is for research, not guaranteed trading signals. "
    "Verify live market data before placing orders."
  )
  
