import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Crypto Momentum Scanner", layout="wide")

st.title("🚀 क्रिप्टो मोमेंटम पैटर्न स्कैनर (15m)")
st.caption("1:2.5 Risk-Reward | 10 ऐतिहासिक मैच | फिक्स्ड SL (No Trail)")

if st.button("🔍 अभी स्कैन करें (Run Scan)", type="primary", use_container_width=True):

    crypto_pairs = [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
        "ADA-USD", "DOGE-USD", "AVAX-USD", "TRX-USD", "DOT-USD",
        "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD",
        "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
        "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD",
        "ARB11841-USD", "OP-USD", "INJ-USD", "IMX10603-USD", "RENDER-USD",
        "GRT6719-USD", "AAVE-USD", "ALGO-USD", "S-USD", "THETA-USD",
        "SUI20947-USD", "SEI-USD", "TIA-USD", "FET-USD", "PEPE24478-USD",
        "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD",
        "CRV-USD", "SNX-USD", "COMP5692-USD", "MKR-USD", "LDO-USD",
        "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD",
        "KAVA-USD", "ZIL-USD", "BAT-USD", "1INCH-USD", "ANKR-USD",
        "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD",
        "SUSHI-USD", "KNC-USD", "CTSI-USD", "SPELL-USD", "ILV-USD",
        "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD",
        "ENJ-USD", "STORJ-USD", "ICX-USD", "OMG-USD", "SC-USD",
        "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "XTZ-USD",
        "EOS-USD", "WAVES-USD", "RVN-USD", "DGB-USD", "HOT2682-USD",
        "IOST-USD", "CELR-USD", "COTI-USD", "LRC-USD", "YFI-USD",
        "BAL-USD", "ZEN-USD", "ONE3945-USD", "HNT-USD", "MINA-USD"
    ]

    pattern_length = 6
    future_candles = 48
    sample_matches = 10
    min_range_pct = 0.30
    min_vol_ratio = 0.85
    rr_ratio = 2.5
    required_win_rate = 50.0

    def normalize_ohlc_windows(windows_ohlc):
        w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
        w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
        denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
        norm_ohlc = (windows_ohlc - w_min) / denom
        norm_body = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * 1.5
        candle_color = np.sign(windows_ohlc[:, :, 3] - windows_ohlc[:, :, 0]) * 0.4
        flat_ohlc = norm_ohlc.reshape(windows_ohlc.shape[0], -1)
        return np.hstack([flat_ohlc, norm_body, candle_color])

    def check_real_trade_outcome(fut_ohlc, entry_p, is_buy, sl_pct, target_pct):
        if is_buy:
            sl_price = entry_p * (1 - sl_pct / 100.0)
            tp_price = entry_p * (1 + target_pct / 100.0)
            for candle in fut_ohlc:
                c_high, c_low = candle[1], candle[2]
                if c_low <= sl_price:
                    return False, "SL Hit"
                if c_high >= tp_price:
                    return True, "TP Hit"
        else:
            sl_price = entry_p * (1 + sl_pct / 100.0)
            tp_price = entry_p * (1 - target_pct / 100.0)
            for candle in fut_ohlc:
                c_high, c_low = candle[1], candle[2]
                if c_high >= sl_price:
                    return False, "SL Hit"
                if c_low <= tp_price:
                    return True, "TP Hit"
        return False, "Time Out"

    with st.spinner("100 क्रिप्टो पेयर्स का डेटा डाउनलोड और स्कैन हो रहा है... कृपया 15-20 सेकंड रुकें..."):
        raw_data = yf.download(
            tickers=crypto_pairs,
            period="60d",
            interval="15m",
            group_by='ticker',
            threads=True,
            progress=False,
            auto_adjust=True
        )

        all_passed_coins = []

        for ticker in crypto_pairs:
            try:
                if ticker not in raw_data.columns.get_level_values(0):
                    continue
                df = raw_data[ticker].copy()
                df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'], inplace=True)
                if len(df) < 250:
                    continue

                if df.index.tz is None:
                    df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
                else:
                    df.index = df.index.tz_convert('Asia/Kolkata')

                ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
                vol_values = df['Volume'].values
                live_price = float(ohlc_values[-1, 3])

                current_ohlc = ohlc_values[-(pattern_length + 1):-1]
                current_df = df.iloc[-(pattern_length + 1):-1]
                current_vols = vol_values[-(pattern_length + 1):-1]
                prev_vols = vol_values[-(pattern_length + 21):-(pattern_length + 1)]

                avg_curr_vol = np.mean(current_vols)
                avg_prev_vol = np.mean(prev_vols)
                vol_ratio = avg_curr_vol / avg_prev_vol if avg_prev_vol > 0 else 0
                if vol_ratio < min_vol_ratio:
                    continue

                c_high = float(np.max(current_ohlc[:, 1]))
                c_low = float(np.min(current_ohlc[:, 2]))
                c_open = float(current_ohlc[0, 0])
                c_close = float(current_ohlc[-1, 3])
                range_pct = ((c_high - c_low) / c_low) * 100.0
                flat_candles = np.sum(np.abs(current_ohlc[:, 3] - current_ohlc[:, 0]) < (c_low * 0.0005))
                if range_pct < min_range_pct or flat_candles > 2:
                    continue

                price_pos_in_range = (c_close - c_low) / (c_high - c_low)
                net_move = c_close - c_open
                if price_pos_in_range >= 0.60 and net_move > 0:
                    is_current_buy_zone = True
                elif price_pos_in_range <= 0.40 and net_move < 0:
                    is_current_buy_zone = False
                else:
                    continue

                current_vec = normalize_ohlc_windows(current_ohlc[np.newaxis, :, :])[0]

                hist_limit = len(ohlc_values) - (pattern_length + future_candles + 10)
                all_windows = sliding_window_view(
                    ohlc_values[:hist_limit + pattern_length],
                    window_shape=(pattern_length, 4)
                )[:, 0, :, :]

                h_highs = np.max(all_windows[:, :, 1], axis=1)
                h_lows = np.min(all_windows[:, :, 2], axis=1)
                h_opens = all_windows[:, 0, 0]
                h_closes = all_windows[:, -1, 3]
                h_denom = np.where((h_highs - h_lows) == 0, 1e-8, (h_highs - h_lows))
                h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
                h_zone_pos = (h_closes - h_lows) / h_denom
                h_net_move = h_closes - h_opens

                if is_current_buy_zone:
                    valid_hist_mask = (h_ranges >= min_range_pct) & (h_zone_pos >= 0.60) & (h_net_move > 0)
                else:
                    valid_hist_mask = (h_ranges >= min_range_pct) & (h_zone_pos <= 0.40) & (h_net_move < 0)

                if np.sum(valid_hist_mask) < sample_matches:
                    continue

                valid_indices_map = np.where(valid_hist_mask)[0]
                filtered_windows = all_windows[valid_hist_mask]
                all_vecs = normalize_ohlc_windows(filtered_windows)

                distances = np.linalg.norm(all_vecs - current_vec, axis=1)
                sorted_sub_indices = np.argsort(distances)

                top_indices = []
                for sub_idx in sorted_sub_indices:
                    orig_idx = int(valid_indices_map[sub_idx])
                    if all(abs(orig_idx - chosen) >= pattern_length for chosen in top_indices):
                        top_indices.append(orig_idx)
                    if len(top_indices) == sample_matches:
                        break

                if len(top_indices) < sample_matches:
                    continue

                sl_pct = max(0.50, min(range_pct * 0.65, 2.0))
                target_pct = sl_pct * rr_ratio

                real_wins = 0
                matches_info = []

                for rank, idx in enumerate(top_indices):
                    m_window = ohlc_values[idx : idx + pattern_length]
                    m_close = float(m_window[-1, 3])
                    fut = ohlc_values[idx + pattern_length : idx + pattern_length + future_candles]

                    is_win, status_txt = check_real_trade_outcome(fut, m_close, is_current_buy_zone, sl_pct, target_pct)
                    if is_win:
                        real_wins += 1

                    matches_info.append({
                        'Rank': rank + 1,
                        'Start (IST)': df.index[idx].strftime('%d %b %Y %H:%M'),
                        'End (IST)': df.index[idx + pattern_length - 1].strftime('%d %b %Y %H:%M'),
                        'Result': f"✅ {status_txt}" if status_txt == "TP Hit" else f"❌ {status_txt}"
                    })

                win_rate = (real_wins / sample_matches) * 100.0
                if win_rate < required_win_rate:
                    continue

                best_idx = top_indices[0]
                best_dist = float(distances[sorted_sub_indices[0]])
                max_possible_dist = np.sqrt(pattern_length * 4 + pattern_length * (1.5**2 + 0.8**2))
                exactness_pct = max(0.0, (1.0 - (best_dist / max_possible_dist)) * 100.0)
                combined_score = (win_rate * 1.5) + exactness_pct + (vol_ratio * 5.0)

                all_passed_coins.append({
                    'ticker': ticker,
                    'score': combined_score,
                    'current_df': current_df,
                    'hist_df': df.iloc[best_idx : best_idx + pattern_length + future_candles],
