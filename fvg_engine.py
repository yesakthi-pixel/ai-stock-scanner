
import pandas as pd
import numpy as np


def detect_fvg(df, min_gap_pct=0.05):

    data = df.copy()

    required = ["High", "Low", "Close"]

    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column: {col}")

    results = []

    if len(data) < 3:
        return pd.DataFrame()

    for i in range(2, len(data)):

        candle1_high = float(data["High"].iloc[i-2])
        candle1_low = float(data["Low"].iloc[i-2])

        candle3_high = float(data["High"].iloc[i])
        candle3_low = float(data["Low"].iloc[i])

        close_price = float(data["Close"].iloc[i])

        # BULLISH FVG
        if candle3_low > candle1_high:

            gap = candle3_low - candle1_high
            gap_pct = (gap / close_price) * 100

            if gap_pct >= min_gap_pct:

                results.append({
                    "Time": data.index[i],
                    "Type": "BULLISH FVG",
                    "Zone_Low": candle1_high,
                    "Zone_High": candle3_low,
                    "Gap": round(gap, 2),
                    "Gap_Percent": round(gap_pct, 3)
                })

        # BEARISH FVG
        if candle3_high < candle1_low:

            gap = candle1_low - candle3_high
            gap_pct = (gap / close_price) * 100

            if gap_pct >= min_gap_pct:

                results.append({
                    "Time": data.index[i],
                    "Type": "BEARISH FVG",
                    "Zone_Low": candle3_high,
                    "Zone_High": candle1_low,
                    "Gap": round(gap, 2),
                    "Gap_Percent": round(gap_pct, 3)
                })

    return pd.DataFrame(results)


def track_fvg(df, fvg_data):

    if fvg_data.empty:
        return fvg_data

    results = fvg_data.copy()

    statuses = []

    for _, gap in results.iterrows():

        later = df.loc[df.index > gap["Time"]]

        status = "UNFILLED"

        for _, candle in later.iterrows():

            if gap["Type"] == "BULLISH FVG":

                if candle["Low"] <= gap["Zone_Low"]:
                    status = "FILLED"
                    break

                elif candle["Low"] <= gap["Zone_High"]:
                    status = "PARTIALLY FILLED"

            else:

                if candle["High"] >= gap["Zone_High"]:
                    status = "FILLED"
                    break

                elif candle["High"] >= gap["Zone_Low"]:
                    status = "PARTIALLY FILLED"

        statuses.append(status)

    results["Status"] = statuses

    return results
  
