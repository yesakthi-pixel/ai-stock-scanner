
import pandas as pd
import numpy as np

# ==========================================
# NIFTY 200 AI SCANNER V2.5
# BREAKOUT + RETEST ENGINE
# ==========================================

LOOKBACK = 20
RETEST_WINDOW = 6

BREAKOUT_BUFFER = 0.0005
RETEST_TOLERANCE = 0.0025

MIN_REL_VOLUME = 1.5


def resample_ohlcv(df, timeframe="3min"):
    """Convert completed 1-minute candles to 3m or 5m."""

    data = df.copy()

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not all(col in data.columns for col in required):
        raise ValueError("Missing OHLCV columns")

    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("DatetimeIndex required")

    result = data[required].resample(
        timeframe,
        label="right",
        closed="right"
    ).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    })

    return result.dropna()


def calculate_rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return 100 - (100 / (1 + rs))


def prepare_indicators(df):

    data = df.copy()

    required = ["Open", "High", "Low", "Close", "Volume"]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

    data["EMA9"] = data["Close"].ewm(
        span=9, adjust=False
    ).mean()

    data["EMA21"] = data["Close"].ewm(
        span=21, adjust=False
    ).mean()

    data["RSI"] = calculate_rsi(data["Close"])

    typical_price = (
        data["High"] + data["Low"] + data["Close"]
    ) / 3

    pv = typical_price * data["Volume"]

    if isinstance(data.index, pd.DatetimeIndex):
        session = pd.Series(
            data.index.date, index=data.index
        )

        cumulative_pv = pv.groupby(session).cumsum()
        cumulative_volume = data["Volume"].groupby(
            session
        ).cumsum()
    else:
        cumulative_pv = pv.cumsum()
        cumulative_volume = data["Volume"].cumsum()

    data["VWAP"] = (
        cumulative_pv /
        cumulative_volume.replace(0, np.nan)
    )

    data["Volume_Avg"] = data["Volume"].rolling(
        20
    ).mean()

    data["Rel_Volume"] = (
        data["Volume"] /
        data["Volume_Avg"].replace(0, np.nan)
    )

    data["Previous_High"] = (
        data["High"].rolling(LOOKBACK).max().shift(1)
    )

    data["Previous_Low"] = (
        data["Low"].rolling(LOOKBACK).min().shift(1)
    )

    return data


def analyze_breakout_retest(df, timeframe="5m"):

    empty = {
        "signal": "WAIT",
        "timeframe": timeframe,
        "reason": "Insufficient data",
        "entry": None,
        "stop_loss": None,
        "target1": None,
        "target2": None,
        "rr": None
    }

    if df is None or len(df) < LOOKBACK + 25:
        return empty

    data = prepare_indicators(df).dropna()

    if len(data) < LOOKBACK + 5:
        return empty

    current = data.iloc[-1]

    breakout_found = False
    direction = None
    breakout_level = None
    breakout_volume = 0

    start = max(
        LOOKBACK,
        len(data) - RETEST_WINDOW - 1
    )

    # Find recent confirmed breakout
    for i in range(start, len(data) - 1):

        candle = data.iloc[i]

        if (
            candle["Close"] >
            candle["Previous_High"] *
            (1 + BREAKOUT_BUFFER)
        ):
            breakout_found = True
            direction = "BULLISH"
            breakout_level = candle["Previous_High"]
            breakout_volume = candle["Rel_Volume"]

        elif (
            candle["Close"] <
            candle["Previous_Low"] *
            (1 - BREAKOUT_BUFFER)
        ):
            breakout_found = True
            direction = "BEARISH"
            breakout_level = candle["Previous_Low"]
            breakout_volume = candle["Rel_Volume"]

    if not breakout_found:
        return {
            **empty,
            "reason": "No recent breakout"
        }

    if breakout_volume < MIN_REL_VOLUME:
        return {
            **empty,
            "reason": "Breakout volume insufficient",
            "breakout_level": breakout_level
        }

    # Retest zone
    tolerance = RETEST_TOLERANCE

    if direction == "BULLISH":

        touched = (
            current["Low"] <= breakout_level * (1 + tolerance)
            and current["High"] >= breakout_level * (1 - tolerance)
        )

        confirmed = (
            touched
            and current["Close"] > breakout_level
            and current["Close"] > current["Open"]
            and current["EMA9"] > current["EMA21"]
            and current["Close"] > current["VWAP"]
            and 50 <= current["RSI"] <= 78
        )

    else:

        touched = (
            current["High"] >= breakout_level * (1 - tolerance)
            and current["Low"] <= breakout_level * (1 + tolerance)
        )

        confirmed = (
            touched
            and current["Close"] < breakout_level
            and current["Close"] < current["Open"]
            and current["EMA9"] < current["EMA21"]
            and current["Close"] < current["VWAP"]
            and 22 <= current["RSI"] <= 50
        )

    if not touched:
        return {
            **empty,
            "reason": "WAIT RETEST",
            "direction": direction,
            "breakout_level": round(breakout_level, 2)
        }

    if not confirmed:
        return {
            **empty,
            "reason": "Retest found - confirmation pending",
            "direction": direction,
            "breakout_level": round(breakout_level, 2)
        }

    # Entry and risk management
    entry = float(current["Close"])

    recent = data.tail(3)

    if direction == "BULLISH":

        sl = min(
            float(recent["Low"].min()),
            float(breakout_level)
        )

        risk = entry - sl

        if risk <= 0:
            return {**empty, "reason": "Invalid BUY risk"}

        target1 = entry + (risk * 2)
        target2 = entry + (risk * 3)

        signal = "BUY"

    else:

        sl = max(
            float(recent["High"].max()),
            float(breakout_level)
        )

        risk = sl - entry

        if risk <= 0:
            return {**empty, "reason": "Invalid SELL risk"}

        target1 = entry - (risk * 2)
        target2 = entry - (risk * 3)

        signal = "SELL"

    return {
        "signal": signal,
        "direction": direction,
        "timeframe": timeframe,
        "reason": "Breakout + Retest Confirmed",
        "breakout_level": round(float(breakout_level), 2),
        "entry": round(entry, 2),
        "stop_loss": round(sl, 2),
        "target1": round(target1, 2),
        "target2": round(target2, 2),
        "rr": "1:2 / 1:3",
        "rsi": round(float(current["RSI"]), 2),
        "vwap": round(float(current["VWAP"]), 2),
        "rel_volume": round(float(breakout_volume), 2)
    }
    
