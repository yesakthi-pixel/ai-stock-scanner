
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


def prepare_indicators(df):

    data = df.copy()

    data.columns = [
        str(c).title() for c in data.columns
    ]

    required = ["Open", "High", "Low", "Close", "Volume"]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

    data = data[required].copy()

    data = data.apply(pd.to_numeric, errors="coerce")
    data = data.dropna()

    if len(data) < LOOKBACK + 5:
        return pd.DataFrame()

    # EMA
    data["EMA9"] = data["Close"].ewm(
        span=9, adjust=False
    ).mean()

    data["EMA21"] = data["Close"].ewm(
        span=21, adjust=False
    ).mean()

    # RSI
    delta = data["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["RSI"] = 100 - (100 / (1 + rs))
    data["RSI"] = data["RSI"].fillna(50)

    # VWAP - Intraday session-wise
    typical_price = (
        data["High"] +
        data["Low"] +
        data["Close"]
    ) / 3

    session = pd.Series(
        data.index.date, index=data.index
    )

    pv = typical_price * data["Volume"]

    data["VWAP"] = (
        pv.groupby(session).cumsum() /
        data["Volume"].groupby(session).cumsum()
        .replace(0, np.nan)
    )

    # Relative Volume
    avg_volume = data["Volume"].shift(1).rolling(
        20
    ).mean()

    data["REL_VOLUME"] = (
        data["Volume"] / avg_volume.replace(0, np.nan)
    )

    # ATR
    previous_close = data["Close"].shift(1)

    tr = pd.concat([
        data["High"] - data["Low"],
        (data["High"] - previous_close).abs(),
        (data["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    data["ATR"] = tr.ewm(
        alpha=1/14, adjust=False
    ).mean()

    # Previous resistance and support
    data["RESISTANCE"] = (
        data["High"].shift(1)
        .rolling(LOOKBACK).max()
    )

    data["SUPPORT"] = (
        data["Low"].shift(1)
        .rolling(LOOKBACK).min()
    )

    return data.dropna()


def analyze_breakout_retest(df, timeframe="5m"):

    data = prepare_indicators(df)

    if data.empty:
        return {
            "signal": "INSUFFICIENT DATA",
            "timeframe": timeframe
        }

    last = data.iloc[-1]

    resistance = last["RESISTANCE"]
    support = last["SUPPORT"]

    # Current candle breakout
    bullish_breakout = (
        last["Close"] >
        resistance * (1 + BREAKOUT_BUFFER)
        and last["REL_VOLUME"] >= MIN_REL_VOLUME
    )

    bearish_breakout = (
        last["Close"] <
        support * (1 - BREAKOUT_BUFFER)
        and last["REL_VOLUME"] >= MIN_REL_VOLUME
    )

    # Latest candle must be a closed candle.
    # Caller must remove any currently forming candle.

    if bullish_breakout:
        return {
            "signal": "WAIT RETEST",
            "direction": "BULLISH",
            "timeframe": timeframe,
            "level": round(resistance, 2),
            "price": round(last["Close"], 2),
            "reason": "Bullish breakout detected"
        }

    if bearish_breakout:
        return {
            "signal": "WAIT RETEST",
            "direction": "BEARISH",
            "timeframe": timeframe,
            "level": round(support, 2),
            "price": round(last["Close"], 2),
            "reason": "Bearish breakdown detected"
        }

    # Search for previous breakout
    start = max(
        LOOKBACK,
        len(data) - RETEST_WINDOW - 1
    )

    for i in range(len(data) - 2, start - 1, -1):

        breakout = data.iloc[i]
        retest = last

        level_up = breakout["RESISTANCE"]
        level_down = breakout["SUPPORT"]

        if pd.isna(level_up) or pd.isna(level_down):
            continue

        # Previous bullish breakout
        if (
            breakout["Close"] >
            level_up * (1 + BREAKOUT_BUFFER)
            and breakout["REL_VOLUME"] >= MIN_REL_VOLUME
        ):

            touched = (
                retest["Low"] <=
                level_up * (1 + RETEST_TOLERANCE)
            )

            confirmed = (
                touched
                and retest["Close"] > level_up
                and retest["Close"] > retest["Open"]
                and retest["EMA9"] > retest["EMA21"]
                and retest["Close"] > retest["VWAP"]
                and 50 <= retest["RSI"] <= 75
            )

            if confirmed:

                entry = retest["Close"]
                sl = min(
                    retest["Low"],
                    level_up
                ) - 0.2 * retest["ATR"]

                risk = entry - sl

                if risk <= 0:
                    continue

                target = entry + (2 * risk)

                return {
                    "signal": "BUY",
                    "direction": "BULLISH",
                    "timeframe": timeframe,
                    "entry": round(entry, 2),
                    "stop_loss": round(sl, 2),
                    "target": round(target, 2),
                    "risk_reward": "1:2",
                    "level": round(level_up, 2),
                    "rsi": round(retest["RSI"], 2),
                    "rel_volume": round(
                        breakout["REL_VOLUME"], 2
                    ),
                    "reason": "Breakout + Successful Retest"
                }

        # Previous bearish breakdown
        if (
            breakout["Close"] <
            level_down * (1 - BREAKOUT_BUFFER)
            and breakout["REL_VOLUME"] >= MIN_REL_VOLUME
        ):

            touched = (
                retest["High"] >=
                level_down * (1 - RETEST_TOLERANCE)
            )

            confirmed = (
                touched
                and retest["Close"] < level_down
                and retest["Close"] < retest["Open"]
                and retest["EMA9"] < retest["EMA21"]
                and retest["Close"] < retest["VWAP"]
                and 25 <= retest["RSI"] <= 50
            )

            if confirmed:

                entry = retest["Close"]
                sl = max(
                    retest["High"],
                    level_down
                ) + 0.2 * retest["ATR"]

                risk = sl - entry

                if risk <= 0:
                    continue

                target = entry - (2 * risk)

                return {
                    "signal": "SELL",
                    "direction": "BEARISH",
                    "timeframe": timeframe,
                    "entry": round(entry, 2),
                    "stop_loss": round(sl, 2),
                    "target": round(target, 2),
                    "risk_reward": "1:2",
                    "level": round(level_down, 2),
                    "rsi": round(retest["RSI"], 2),
                    "rel_volume": round(
                        breakout["REL_VOLUME"], 2
                    ),
                    "reason": "Breakdown + Successful Retest"
                }

    return {
        "signal": "WAIT",
        "direction": "NONE",
        "timeframe": timeframe,
        "price": round(last["Close"], 2),
        "reason": "No confirmed breakout retest"
      }
  
