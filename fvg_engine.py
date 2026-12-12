
# ==========================================
# STREAMLIT USER INTERFACE - FVG ENGINE
# ==========================================

import streamlit as st

st.set_page_config(
    page_title="NIFTY 200 AI Scanner V2.4",
    page_icon="📈",
    layout="wide"
)

st.title("🚀 NIFTY 200 AI Scanner V2.4")
st.subheader("Fair Value Gap Detection Engine")

st.info("Upload OHLC CSV data to detect Fair Value Gaps.")

min_gap = st.sidebar.number_input(
    "Minimum FVG Gap (%)",
    min_value=0.001,
    max_value=5.0,
    value=0.05,
    step=0.01
)

uploaded_file = st.file_uploader(
    "Upload Stock OHLC CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        date_col = next(
            (c for c in ["Datetime", "Date", "Timestamp"]
             if c in df.columns),
            None
        )

        if date_col:
            df[date_col] = pd.to_datetime(df[date_col])
            df = df.set_index(date_col)

        required = ["High", "Low", "Close"]

        if not all(c in df.columns for c in required):
            st.error("CSV must contain High, Low and Close columns.")

        else:
            for col in required:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            df = df.dropna(subset=required).sort_index()

            st.success(f"Data Loaded: {len(df)} Candles")

            st.subheader("📊 Price Chart")
            st.line_chart(df["Close"])

            fvg = detect_fvg(
                df,
                min_gap_pct=min_gap
            )

            fvg = track_fvg(df, fvg)

            st.subheader("🎯 FVG Detection Results")

            if not fvg.empty:

                bullish = len(
                    fvg[fvg["Type"] == "BULLISH FVG"]
                )

                bearish = len(
                    fvg[fvg["Type"] == "BEARISH FVG"]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric("Total FVG", len(fvg))
                c2.metric("Bullish FVG", bullish)
                c3.metric("Bearish FVG", bearish)

                st.dataframe(
                    fvg.sort_values(
                        "Time", ascending=False
                    ),
                    use_container_width=True
                )

                st.download_button(
                    "Download FVG Results",
                    fvg.to_csv(index=False),
                    "fvg_results.csv",
                    "text/csv"
                )

            else:
                st.warning("No FVG detected.")

    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.warning("Please upload an OHLC CSV file to start.")
    
