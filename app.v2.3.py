
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import requests
from io import StringIO
from datetime import datetime, time
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.3",
    page_icon="🚀",
    layout="wide"
)

IST = ZoneInfo("Asia/Kolkata")
MAX_WORKERS = 5

st.title("🚀 NIFTY 200 AI SMART REVERSAL SCANNER V2.3")
st.caption("3M Entry | 5M Confirmation | NIFTY 50 Filter | Data Validation")

# --------------------------------
# MARKET STATUS
# --------------------------------

def market_status():

    now = datetime.now(IST)

    if now.weekday() >= 5:
        return "CLOSED"

    if time(9, 15) <= now.time() <= time(15, 30):
        return "OPEN"

    return "CLOSED"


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

st.sidebar.write("Universe: NIFTY 200")
st.sidebar.write("Entry: 3 Minutes")
st.sidebar.write("Confirmation: 5 Minutes")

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

    return sorted([
        str(s).strip() + ".NS"
        for s in data["Symbol"].dropna()
    ])


# --------------------------------
# DATA DOWNLOAD
# --------------------------------

def download_data(symbol):

    try:

        raw = yf.Ticker(symbol).history(
            period="5d",
            interval="1m",
            auto_adjust=False
        )

        if raw is None or raw.empty:
            return None

        raw.columns = [
            str(c).lower() for c in raw.columns
        ]

        return raw

    except Exception:
        return None


# --------------------------------
# DATA VALIDATION
# --------------------------------

def validate_data(raw):

    if raw is None or raw.empty:
        return False, "MISSING"

    latest = raw.index[-1]

    now = pd.Timestamp.now(tz=IST)

    if latest.tzinfo is None:
        latest = latest.tz_localize(IST)
    else:
        latest = latest.tz_convert(IST)

    age = (now - latest).total_seconds() / 60

    if age < 0:
        return False, "INVALID TIME"

    if age > 10:
        return False, "STALE"

    required = [
        "open", "high", "low",
        "close", "volume"
    ]

    if not all(c in raw.columns for c in required):
        return False, "INVALID COLUMNS"

    return True, "FRESH"


# --------------------------------
# 3M / 5M CANDLE CREATION
# --------------------------------

def resample_data(raw, minutes):

    if raw is None or raw.empty:
        return None

    required = [
        "open", "high", "low",
        "close", "volume"
    ]

    if not all(c in raw.columns for c in required):
        return None

    df = raw[required].copy()
    df = df.dropna().sort_index()

    frames = []

    for day, group in df.groupby(df.index.date):

        candles = group.resample(
            f"{minutes}min",
            origin="start_day",
            offset="9h15min",
            label="right",
            closed="left"
        ).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        })

        candles = candles.dropna()

        # Keep only completed candles
        now = pd.Timestamp.now(tz=IST)

        if candles.index.tz is None:
            candles.index = candles.index.tz_localize(IST)

        candles = candles[
            candles.index <= now
        ]

        if not candles.empty:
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

    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0), "RSI"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0), "RSI"
    ] = 50

    # Daily VWAP

    typical = (
        df["high"] + df["low"] + df["close"]
    ) / 3

    pv = typical * df["volume"]

    daily_pv = pv.groupby(df.index.date).cumsum()

    daily_volume = df["volume"].groupby(
        df.index.date
    ).cumsum()

    df["VWAP"] = (
        daily_pv /
        daily_volume.replace(0, np.nan)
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

    if not np.isfinite(values).all():
        return None

    if atr <= 0:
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
# NIFTY 50 TREND FILTER
# --------------------------------

def get_market_trend():

    raw = yf.Ticker("^NSEI").history(
        period="5d",
        interval="1m"
    )

    valid, reason = validate_data(raw)

    if not valid:
        return "UNKNOWN", None, reason

    signal = analyze_timeframe(raw, 5)

    if signal is None:
        return "UNKNOWN", None, "INDICATORS"

    if (
        signal["buy"] >= 3
        and signal["ema9"] > signal["ema21"]
        and signal["price"] > signal["vwap"]
    ):
        return "BULLISH", signal, "OK"

    if (
        signal["sell"] >= 3
        and signal["ema9"] < signal["ema21"]
        and signal["price"] < signal["vwap"]
    ):
        return "BEARISH", signal, "OK"

    return "SIDEWAYS", signal, "OK"


# --------------------------------
# RISK MANAGEMENT
# --------------------------------

def calculate_quantity(entry, sl):

    risk_amount = capital * risk_percent / 100

    risk_per_share = abs(entry - sl)

    if risk_per_share <= 0:
        return 0, risk_amount

    qty_risk = int(
        risk_amount / risk_per_share
    )

    qty_capital = int(
        capital / entry
    )

    qty = min(qty_risk, qty_capital)

    return max(0, qty), risk_amount


# --------------------------------
# STOCK SCANNER
# --------------------------------

def scan_stock(symbol, market):

    try:

        raw = download_data(symbol)

        valid, reason = validate_data(raw)

        if not valid:
            return None

        s3 = analyze_timeframe(raw, 3)
        s5 = analyze_timeframe(raw, 5)

        if s3 is None or s5 is None:
            return None

        b3, d3 = s3["buy"], s3["sell"]
        b5, d5 = s5["buy"], s5["sell"]

        signal = "WAIT"
        side = ""

        # Strong confirmation

        if b3 == 5 and b5 == 5 and market == "BULLISH":

            signal = "STRONG BUY"
            side = "BUY"

        elif d3 == 5 and d5 == 5 and market == "BEARISH":

            signal = "STRONG SELL"
            side = "SELL"

        elif b3 >= 4 and b5 >= 4 and market == "BULLISH":

            signal = "BUY WATCH"

        elif d3 >= 4 and d5 >= 4 and market == "BEARISH":

            signal = "SELL WATCH"

        entry = s3["price"]
        atr = s3["atr"]

        sl = np.nan
        target1 = np.nan
        target2 = np.nan
        rr1 = np.nan
        rr2 = np.nan

        if side == "BUY":

            sl = entry - 1.5 * atr
            risk = entry - sl

            target1 = entry + 1.5 * risk
            target2 = entry + 3 * risk

            rr1 = 1.5
            rr2 = 3.0

        elif side == "SELL":

            sl = entry + 1.5 * atr
            risk = sl - entry

            target1 = entry - 1.5 * risk
            target2 = entry - 3 * risk

            rr1 = 1.5
            rr2 = 3.0

        qty, risk_amount = (
            calculate_quantity(entry, sl)
            if side else (0, capital * risk_percent / 100)
        )

        score = max(b3 + b5, d3 + d5)

        return {

            "Stock": symbol.replace(".NS", ""),
            "Price": round(entry, 2),
            "Signal": signal,
            "Market": market,

            "3M BUY": f"{b3}/5",
            "3M SELL": f"{d3}/5",

            "5M BUY": f"{b5}/5",
            "5M SELL": f"{d5}/5",

            "RSI 3M": round(s3["rsi"], 2),
            "RSI 5M": round(s5["rsi"], 2),

            "VWAP": round(s3["vwap"], 2),
            "RelVol 3M": round(s3["relvol"], 2),
            "RelVol 5M": round(s5["relvol"], 2),

            "Entry": round(entry, 2),
            "Stop Loss": round(sl, 2) if side else None,
            "Target 1": round(target1, 2) if side else None,
            "Target 2": round(target2, 2) if side else None,

            "RR T1": rr1,
            "RR T2": rr2,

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

st.subheader("📊 MARKET STATUS")

current_status = market_status()

if current_status == "CLOSED":

    st.warning(
        "MARKET CLOSED - Live scanning is disabled. "
        "Wait for the next NSE trading session."
    )

else:

    st.success("MARKET OPEN - Checking data availability.")

if st.button("🚀 RUN V2.3 SCANNER", type="primary"):

    if current_status != "OPEN":

        st.warning(
            "Market is closed. No live trading signals generated."
        )

    else:

        with st.spinner("Checking NIFTY 50 trend..."):

            market, market_data, reason = get_market_trend()

        if market == "UNKNOWN":

            st.error(
                f"NIFTY 50 validation failed: {reason}. "
                "Scanner stopped to prevent invalid signals."
            )

        else:

            if market == "BULLISH":
                st.success("NIFTY 50: BULLISH")

            elif market == "BEARISH":
                st.error("NIFTY 50: BEARISH")

            else:
                st.warning("NIFTY 50: SIDEWAYS")

            with st.spinner("Loading NIFTY 200 stocks..."):

                try:
                    stocks = get_stocks()
                except Exception as e:
                    st.error(f"Stock list error: {e}")
                    stocks = []

            results = []

            progress = st.progress(0)
            status = st.empty()

            if stocks:

                with ThreadPoolExecutor(
                    max_workers=MAX_WORKERS
                ) as executor:

                    futures = {
                        executor.submit(
                            scan_stock, s, market
                        ): s for s in stocks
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
                    "No valid fresh stock data received. "
                    "No trading signals generated."
                )

            else:

                df = pd.DataFrame(results)

                buys = df[
                    df["Signal"] == "STRONG BUY"
                ].sort_values(
                    "Score", ascending=False
                )

                sells = df[
                    df["Signal"] == "STRONG SELL"
                ].sort_values(
                    "Score", ascending=False
                )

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

                st.subheader("🟢 TOP 10 STRONG BUY")

                if not buys.empty:

                    st.dataframe(
                        buys.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info("No Strong BUY signals.")

                st.subheader("🔴 TOP 10 STRONG SELL")

                if not sells.empty:

                    st.dataframe(
                        sells.head(10),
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

                st.success("V2.3 Scan Completed!")


# --------------------------------
# DISCLAIMER
# --------------------------------

st.warning(
    "Research tool only. Yahoo Finance data may be delayed, "
    "incomplete or rate-limited. Data freshness does not guarantee "
    "real-time exchange data. Verify NSE prices before trading. "
    "Risk calculations exclude brokerage, taxes and slippage."
      )
  
