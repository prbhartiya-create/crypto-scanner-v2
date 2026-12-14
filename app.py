import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Pure 5-Candle Crypto Scanner",
    page_icon="📊",
    layout="wide"
)

st.title("📊 प्योर 5-कैंडल क्रिप्टो पैटर्न स्कैनर (No Indicators)")
st.caption("15-मिनट चार्ट | पिछले 60 दिनों का डेटा | Average Price Scaling & Value-Adjusted Volume")

st.sidebar.header("⚙️ स्कैनर सेटिंग्स")
pattern_length = st.sidebar.number_input("पैटर्न कैंडल्स (Pattern Length)", min_value=3, max_value=10, value=5)
future_candles = st.sidebar.number_input("आगे की जांच कैंडल्स (Future Candles)", min_value=12, max_value=96, value=48)
sample_matches = st.sidebar.number_input("ऐतिहासिक मैच संख्या (Matches)", min_value=5, max_value=20, value=10)
rr_ratio = st.sidebar.number_input("रिस्क-रिवॉर्ड रेशियो (1 : X)", min_value=1.0, max_value=5.0, value=2.5, step=0.5)
required_win_rate = st.sidebar.slider("न्यूनतम सफलता दर (Win Rate %)", min_value=50, max_value=90, value=60, step=5)
min_range_pct = st.sidebar.number_input("न्यूनतम रेंज हलचल (%)", min_value=0.10, max_value=2.00, value=0.30, step=0.05)
min_vol_ratio = st.sidebar.number_input("न्यूनतम वॉल्यूम अनुपात", min_value=0.50, max_value=3.00, value=0.85, step=0.05)

if st.button("🔄 नया स्कैन चलाएं (Refresh Data)", type="primary"):
    st.cache_data.clear()

CRYPTO_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "TRX-USD", "AVAX-USD", "DOT-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD", "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD", "MKR-USD", "INJ-USD", "IMX10603-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "THETA-USD", "SUI20947-USD", "SEI-USD", "TIA22861-USD", "RENDER-USD", "FET-USD", "STX4847-USD",
    "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD", "CRV-USD", "SNX-USD", "COMP5692-USD", "1INCH-USD", "BAT-USD",
    "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD", "KAVA-USD", "ZIL-USD", "MINA-USD", "CAKE-USD", "XTZ-USD",
    "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD", "SUSHI-USD", "KNC-USD", "ANKR-USD", "AUDIO-USD", "ICX-USD",
    "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD", "ENJ-USD", "STORJ-USD", "SC-USD", "RVN-USD", "HOT2682-USD",
    "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "EOS-USD", "WAVES-USD", "OMG-USD", "ZEN-USD", "IOST-USD", "CELR-USD",
    "COTI-USD", "LRC-USD", "YFI-USD", "BAL-USD", "DGB-USD", "ONE3945-USD", "SYS-USD", "LSK-USD", "ARDR-USD"
]

def fmt_p(val):
    dec = 8 if val < 0.01 else (4 if val < 10 else 2)
    return f"${val:.{dec}f}"

@st.cache_data(ttl=600, show_spinner=False)
def download_crypto_data(tickers):
    return yf.download(
        tickers=tickers,
        period="60d",
        interval="15m",
        group_by="ticker",
        threads=True,
        progress=False,
        auto_adjust=True
    )

def build_price_vol_vectors(windows_ohlc, windows_vol, curr_avg_price):
    w_avg_price = np.mean(windows_ohlc, axis=(1, 2), keepdims=True)
    w_avg_price = np.where(w_avg_price == 0, 1e-8, w_avg_price)
    price_scale = curr_avg_price / w_avg_price
    scaled_ohlc = windows_ohlc * price_scale
    w_min = scaled_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = scaled_ohlc.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    norm_ohlc = (scaled_ohlc - w_min) / denom
    norm_body = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * 1.5
    candle_color = np.sign(scaled_ohlc[:, :, 3] - scaled_ohlc[:, :, 0]) * 0.4
    vol_adj_factor = w_avg_price[:, :, 0] / max(curr_avg_price, 1e-8)
    adj_vol = windows_vol * vol_adj_factor
    v_max = np.max(adj_vol, axis=1, keepdims=True)
    v_max = np.where(v_max == 0, 1e-8, v_max)
    norm_vol = (adj_vol / v_max) * 0.8
    flat_ohlc = norm_ohlc.reshape(windows_ohlc.shape[0], -1)
    return np.hstack([flat_ohlc, norm_body, candle_color, norm_vol]), adj_vol

def check_real_trade_outcome(fut_ohlc, entry_p, is_buy, sl_pct, target_pct):
    sl_price = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
    tp_price = entry_p * (1 + target_pct / 100.0) if is_buy else entry_p * (1 - target_pct / 100.0)
    for candle in fut_ohlc:
        if (is_buy and candle[2] <= sl_price) or (not is_buy and candle[1] >= sl_price):
            return False, "SL Hit"
        if (is_buy and candle[1] >= tp_price) or (not is_buy and candle[2] <= tp_price):
            return True, "TP Hit"
    return False, "Time Out"

def scan_all_coins():
    raw_data = download_crypto_data(CRYPTO_PAIRS)
    passed = []
    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            df = raw_data[ticker].dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
            if len(df) < 250:
                continue

            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata")
            else:
                df.index = df.index.tz_convert("Asia/Kolkata")

            ohlc_values = df[["Open", "High", "Low", "Close"]].values
            vol_values = df["Volume"].values
            live_price = float(ohlc_values[-1, 3])

            current_ohlc = ohlc_values[-(pattern_length + 1):-1]
            current_vol = vol_values[-(pattern_length + 1):-1]
            current_df = df.iloc[-(pattern_length + 1):-1]

            vol_ratio = float(np.mean(current_vol) / max(np.mean(vol_values[-100:-1]), 1e-8))
            if vol_ratio < min_vol_ratio:
                continue

            c_high = float(np.max(current_ohlc[:, 1]))
            c_low = float(np.min(current_ohlc[:, 2]))
            c_close = float(current_ohlc[-1, 3])
            range_pct = ((c_high - c_low) / max(c_low, 1e-8)) * 100.0

            if range_pct < min_range_pct or np.sum(np.abs(current_ohlc[:, 3] - current_ohlc[:, 0])) == 0:
                continue

            curr_avg_price = float(np.mean(current_ohlc))
            curr_vec_arr, _ = build_price_vol_vectors(
                current_ohlc[np.newaxis, :, :],
                current_vol[np.newaxis, :],
                curr_avg_price
            )
            current_vec = curr_vec_arr[0]

            hist_limit = len(ohlc_values) - (pattern_length + future_candles + 5)
            if hist_limit < sample_matches * pattern_length:
                continue

            all_ohlc_windows = sliding_window_view(
                ohlc_values[:hist_limit + pattern_length],
                window_shape=(pattern_length, 4)
            )[:, 0, :, :]
            all_vol_windows = sliding_window_view(
                vol_values[:hist_limit + pattern_length],
                window_shape=pattern_length
            )

            h_highs = np.max(all_ohlc_windows[:, :, 1], axis=1)
            h_lows = np.min(all_ohlc_windows[:, :, 2], axis=1)
            h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0

            valid_mask = (h_ranges >= min_range_pct)
            if np.sum(valid_mask) < sample_matches:
                continue

            valid_map = np.where(valid_mask)[0]
            hist_vecs, hist_adj_vols = build_price_vol_vectors(
                all_ohlc_windows[valid_mask],
                all_vol_windows[valid_mask],
                curr_avg_price
            )

            distances = np.linalg.norm(hist_vecs - current_vec, axis=1)
            sorted_sub = np.argsort(distances)

            top_indices = []
            top_sub_indices = []
            for sub_idx in sorted_sub:
                orig_idx = int(valid_map[sub_idx])
                if all(abs(orig_idx - chosen) >= pattern_length for chosen in top_indices):
                    top_indices.append(orig_idx)
                    top_sub_indices.append(sub_idx)
                if len(top_indices) == sample_matches:
                    break

            if len(top_indices) < sample_matches:
                continue

            sl_pct = max(0.50, min(range_pct * 0.65, 1.50))
            target_pct = sl_pct * rr_ratio

            buy_wins = 0
            sell_wins = 0
            buy_info = []
            sell_info = []

            for rank, idx in enumerate(top_indices):
                m_close = float(ohlc_values[idx + pattern_length - 1, 3])
                fut = ohlc_values[idx + pattern_length : idx + pattern_length + future_candles]
                b_win, b_txt = check_real_trade_outcome(fut, m_close, True, sl_pct, target_pct)
                s_win, s_txt = check_real_trade_outcome(fut, m_close, False, sl_pct, target_pct)
                if b_win:
                    buy_wins += 1
                if s_win:
                    sell_wins += 1
                t_start = df.index[idx].strftime("%d %b %Y %H:%M")
                t_end = df.index[idx + pattern_length - 1].strftime("%d %b %Y %H:%M")
                buy_info.append({"मैच #": rank + 1, "शुरुआत (IST)": t_start, "समाप्ति (IST)": t_end, "परिणाम": b_txt})
                sell_info.append({"मैच #": rank + 1, "शुरुआत (IST)": t_start, "समाप्ति (IST)": t_end, "परिणाम": s_txt})

            buy_wr = (buy_wins / sample_matches) * 100.0
            sell_wr = (sell_wins / sample_matches) * 100.0

            if buy_wr >= sell_wr:
                is_buy_zone = True
                win_rate = buy_wr
                real_wins = buy_wins
                matches_info = buy_info
            else:
                is_buy_zone = False
                win_rate = sell_wr
                real_wins = sell_wins
                matches_info = sell_info

            if win_rate < required_win_rate:
                continue

            best_idx = top_indices[0]
            best_sub = top_sub_indices[0]
