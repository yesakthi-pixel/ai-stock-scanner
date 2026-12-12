
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from io import StringIO
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.2",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 NIFTY 200 AI SMART REVERSAL SCANNER V2.2")
st.caption("3M Entry | 5M Confirmation | NIFTY 50 Trend Filter")

IST = ZoneInfo("Asia/Kolkata")
MAX_WORKERS = 5

# --------------------------------
# USER SETTINGS
# --------------------------------

st.sidebar.header("Risk Management")

capital = st.sidebar.number_input(
    "Trading Capital (₹)",
    min_value=1000,
    value=25000,
    step=1000
)

risk_percent = st.sidebar.slider(
    "Risk per Trade (%)",
    0.25, 2.0, 1.0, 0.25
)

st.sidebar.caption("Risk calculation is indicative.")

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
# DOWNLOAD DATA
# --------------------------------

def download_data(symbol):

    try:
        return yf.Ticker(symbol).history(
            period="5d",
            interval="1m",
            auto_adjust=False
        )
    except Exception:
        return None


# --------------------------------
# DATA FRESHNESS
# --------------------------------

def check_freshness(raw):

    if raw is None or raw.empty:
        return False

    latest = raw.index[-1]

    now = pd.Timestamp.now(tz=IST)

    if latest.tzinfo is None:
        latest = latest.tz_localize(IST)
    else:
        latest = latest.tz_convert(IST)

    age = (now - latest).total_seconds() / 60

    return 0 <= age <= 10


# --------------------------------
# CREATE 3M / 5M CANDLES
# --------------------------------

def resample_data(raw, minutes):

    if raw is None or raw.empty:
        return None

    df = raw.copy()
    df.columns = [str(c).lower() for c in df.columns]

    required = ["open", "high", "low", "close", "volume"]

    if not all(c in df.columns for c in required):
        return None

    df = df[required].dropna()

    frames = []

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

        # Exclude latest candle conservatively
        if len(candles) > 1:
            candles = candles.iloc[:-1]

        frames.append(candles)

    if not frames:
        return None

    result = pd.concat(frames).sort_index()

    if len(result) < 30:
        return None

    return result


# --------------------------------
# INDICATORS
# --------------------------------

def calculate_indicators(df):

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

    df["RSI"] = 100 - 100 / (1 + rs)
    df["RSI"] = df["RSI"].fillna(50)

    # Daily reset VWAP

    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    pv = typical * df["volume"]

    daily_pv = pv.groupby(df.index.date).cumsum()
    daily_volume = df["volume"].groupby(
        df.index.date
    ).cumsum()

    df["VWAP"] = (
        daily_pv / daily_volume.replace(0, np.nan)
    )

    # ATR

    previous = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous).abs(),
        (df["low"] - previous).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Relative Volume

    df["AVG_VOL"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["RELVOL"] = (
        df["volume"] /
        df["AVG_VOL"].replace(0, np.nan)
    )

    return df


# --------------------------------
# SIGNAL ENGINE
# --------------------------------

def analyze_timeframe(raw, minutes):

    candles = resample_data(raw, minutes)

    if candles is None:
        return None

    df = calculate_indicators(candles)

    last = df.iloc[-1]
    previous = df.iloc[-2]

    price = float(last["close"])
    rsi = float(last["RSI"])
    ema9 = float(last["EMA9"])
    ema21 = float(last["EMA21"])
    vwap = float(last["VWAP"])
    atr = float(last["ATR"])
    relvol = float(last["RELVOL"])

    values = [
        price, rsi, ema9, ema21,
        vwap, atr, relvol
    ]

    if not np.isfinite(values).all() or atr <= 0:
        return None

    buy = [
        ema9 > ema21,
        price > vwap,
        50 < rsi < 70,
        relvol >= 1.2,
        price > float(previous["high"])
    ]

    sell = [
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
        "buy": sum(buy),
        "sell": sum(sell),
        "time": str(df.index[-1])
    }


# --------------------------------
# NIFTY 50 MARKET FILTER
# --------------------------------

@st.cache_data(ttl=60)
def get_market_trend():

    raw = yf.Ticker("^NSEI").history(
        period="5d",
        interval="1m"
    )

    if raw is None or raw.empty:
        return "UNKNOWN", None

    if not check_freshness(raw):
        return "STALE", None

    signal = analyze_timeframe(raw, 5)

    if signal is None:
        return "UNKNOWN", None

    if (
        signal["buy"] >= 3
        and signal["ema9"] > signal["ema21"]
        and signal["price"] > signal["vwap"]
    ):
        return "BULLISH", signal

    if (
        signal["sell"] >= 3
        and signal["ema9"] < signal["ema21"]
        and signal["price"] < signal["vwap"]
    ):
        return "BEARISH", signal

    return "SIDEWAYS", signal


# --------------------------------
# RISK CALCULATOR
# --------------------------------

def calculate_quantity(entry, sl):

    risk_amount = capital * risk_percent / 100

    risk_per_share = abs(entry - sl)

    if risk_per_share <= 0:
        return 0, risk_amount

    qty_by_risk = int(risk_amount / risk_per_share)

    qty_by_capital = int(capital / entry)

    quantity = min(qty_by_risk, qty_by_capital)

    return max(0, quantity), risk_amount


# --------------------------------
# STOCK SCANNER
# --------------------------------

def scan_stock(symbol, market_trend):

    try:

        raw = download_data(symbol)

        if raw is None or raw.empty:
            return None

        if not check_freshness(raw):
            return None

        s3 = analyze_timeframe(raw, 3)
        s5 = analyze_timeframe(raw, 5)

        if s3 is None or s5 is None:
            return None

        b3, d3 = s3["buy"], s3["sell"]
        b5, d5 = s5["buy"], s5["sell"]

        signal = "WAIT"
        side = ""

        # Both timeframe confirmations
        buy_confirm = (
            b3 == 5 and b5 == 5
        )

        sell_confirm = (
            d3 == 5 and d5 == 5
        )

        if buy_confirm and market_trend == "BULLISH":
            signal = "STRONG BUY"
            side = "BUY"

        elif sell_confirm and market_trend == "BEARISH":
            signal = "STRONG SELL"
            side = "SELL"

        elif b3 >= 4 and b5 >= 4 and market_trend == "BULLISH":
            signal = "BUY WATCH"

        elif d3 >= 4 and d5 >= 4 and market_trend == "BEARISH":
            signal = "SELL WATCH"

        entry = s3["price"]
        atr = s3["atr"]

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

        qty, risk_amount = (
            calculate_quantity(entry, sl)
            if side else (0, capital * risk_percent / 100)
        )

        score = max(
            b3 + b5,
            d3 + d5
        )

        return {
            "Stock": symbol.replace(".NS", ""),
            "Price": round(entry, 2),
            "Signal": signal,
            "Market": market_trend,

            "3M BUY": f"{b3}/5",
            "3M SELL": f"{d3}/5",

            "5M BUY": f"{b5}/5",
            "5M SELL": f"{d5}/5",

            "RSI 3M": round(s3["rsi"], 2),
            "RSI 5M": round(s5["rsi"], 2),

            "RelVol 3M": round(s3["relvol"], 2),
            "RelVol 5M": round(s5["relvol"], 2),

            "Entry": round(entry, 2),
            "Stop Loss": round(sl, 2) if side else None,
            "Target 1": round(target1, 2) if side else None,
            "Target 2": round(target2, 2) if side else None,

            "Quantity": qty,
            "Risk Budget": round(risk_amount, 2),

            "Score": score,
            "Signal Time": s3["time"]
        }

    except Exception:
        return None


# --------------------------------
# DASHBOARD
# --------------------------------

st.sidebar.divider()
st.sidebar.write("Universe: NIFTY 200")
st.sidebar.write("Timeframes: 3M + 5M")
st.sidebar.write("Market Filter: NIFTY 50")

if st.button("🚀 RUN V2.2 SCANNER", type="primary"):

    try:

        with st.spinner("Checking NIFTY 50 trend..."):
            market, market_data = get_market_trend()

        st.subheader("📊 NIFTY 50 MARKET STATUS")

        if market == "BULLISH":
            st.success("NIFTY 50: BULLISH")

        elif market == "BEARISH":
            st.error("NIFTY 50: BEARISH")

        elif market == "SIDEWAYS":
            st.warning("NIFTY 50: SIDEWAYS")

        else:
            st.error("NIFTY 50 data unavailable or stale.")
            st.stop()

        with st.spinner("Loading NIFTY 200 stocks..."):
            stocks = get_stocks()

        results = []

        progress = st.progress(0)
        status = st.empty()

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:

            futures = {
                executor.submit(scan_stock, s, market): s
                for s in stocks
            }

            completed = 0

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
                "No valid fresh data received."
            )
            st.stop()

        df = pd.DataFrame(results)

        buys = df[
            df["Signal"] == "STRONG BUY"
        ].sort_values("Score", ascending=False)

        sells = df[
            df["Signal"] == "STRONG SELL"
        ].sort_values("Score", ascending=False)

        watch = df[
            df["Signal"].isin(
                ["BUY WATCH", "SELL WATCH"]
            )
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Scanned", len(df))
        c2.metric("Strong Buy", len(buys))
        c3.metric("Strong Sell", len(sells))
        c4.metric("Watch", len(watch))

        st.divider()

        st.subheader("🟢 TOP 5 STRONG BUY")

        if not buys.empty:
            st.dataframe(
                buys.head(5),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No Strong BUY signals.")

        st.subheader("🔴 TOP 5 STRONG SELL")

        if not sells.empty:
            st.dataframe(
                sells.head(5),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No Strong SELL signals.")

        st.subheader("🟡 WATCHLIST")

        st.dataframe(
            watch,
            use_container_width=True,
            hide_index=True
        )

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
            datetime.now(IST).strftime(
                "%d-%m-%Y %I:%M:%S %p"
            )
        )

        st.success("V2.2 Scan Completed!")

    except Exception as e:

        st.error(f"Scanner error: {e}")

else:

    st.info(
        "Press RUN V2.2 SCANNER to start."
    )

st.warning(
    "Research tool only. Yahoo Finance data may be delayed, "
    "incomplete or rate-limited. Verify exchange data before trading. "
    "Risk calculations exclude brokerage, taxes and slippage."
  )
  
