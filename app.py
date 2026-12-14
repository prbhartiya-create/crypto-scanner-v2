import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="प्रो क्रिप्टो स्कैनर", layout="wide")
st.title("🏆 प्रो क्रिप्टो स्कैनर (वॉल्यूम + असली SL/TP क्रम)")

if st.button("🔄 दोबारा लाइव स्कैन करें"):
    st.cache_data.clear()

crypto_pairs = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
    "ADA-USD", "DOGE-USD", "AVAX-USD", "TRX-USD", "DOT-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD",
    "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD",
    "ARB11841-USD", "OP-USD", "INJ-USD", "IMX10603-USD", "RENDER-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "THETA-USD",
    "SUI20947-USD", "SEI-USD", "FET-USD", "PEPE24478-USD",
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
            if candle[2] <= sl_price:
                return False, "SL Hit"
            if candle[1] >= tp_price:
                return True, "TP Hit"
    else:
        sl_price = entry_p * (1 + sl_pct / 100.0)
        tp_price = entry_p * (1 - target_pct / 100.0)
        for candle in fut_ohlc:
            if candle[1] >= sl_price:
                return False, "SL Hit"
            if candle[2] <= tp_price:
                return True, "TP Hit"
    return False, "Time Out"

@st.cache_data(ttl=300)
def run_scanner():
    raw_data = yf.download(tickers=crypto_pairs, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    pattern_length, future_candles, sample_matches = 6, 24, 5
    min_range_pct, min_vol_ratio, rr_ratio, required_win_rate = 0.60, 1.20, 3.5, 80.0
    best_overall, best_score = None, -1.0
    valid_pairs_count = skipped_flat_count = skipped_vol_count = skipped_bad_zone_count = passed_all_filters_count = 0

    for ticker in crypto_pairs:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            df = raw_data[ticker].copy()
            df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'], inplace=True)
            if len(df) < 250:
                continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')

            ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
            vol_values = df['Volume'].values
            current_ohlc = ohlc_values[-(pattern_length + 1):-1]
            current_df = df.iloc[-(pattern_length + 1):-1]
            vol_ratio = np.mean(vol_values[-(pattern_length + 1):-1]) / max(np.mean(vol_values[-(pattern_length + 21):-(pattern_length + 1)]), 1e-8)
            if vol_ratio < min_vol_ratio:
                skipped_vol_count += 1
                continue

            c_high, c_low, c_close = float(np.max(current_ohlc[:, 1])), float(np.min(current_ohlc[:, 2])), float(current_ohlc[-1, 3])
            range_pct = ((c_high - c_low) / c_low) * 100.0
            flat_candles = np.sum(np.abs(current_ohlc[:, 3] - current_ohlc[:, 0]) < (c_high - c_low) * 0.05)
            if range_pct < min_range_pct or flat_candles > 2:
                skipped_flat_count += 1
                continue

            price_pos_in_range = (c_close - c_low) / (c_high - c_low)
            if 0.35 < price_pos_in_range < 0.65:
                skipped_bad_zone_count += 1
                continue

            is_current_buy_zone = (price_pos_in_range <= 0.35)
            valid_pairs_count += 1
            current_vec = normalize_ohlc_windows(current_ohlc[np.newaxis, :, :])[0]

            hist_limit = len(ohlc_values) - (pattern_length + future_candles + 10)
            all_windows = sliding_window_view(ohlc_values[:hist_limit + pattern_length], window_shape=(pattern_length, 4))[:, 0, :, :]
            h_highs, h_lows, h_closes = np.max(all_windows[:, :, 1], axis=1), np.min(all_windows[:, :, 2], axis=1), all_windows[:, -1, 3]
            h_denom = np.where((h_highs - h_lows) == 0, 1e-8, (h_highs - h_lows))
            h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
            h_zone_pos = (h_closes - h_lows) / h_denom

            valid_hist_mask = (h_ranges >= min_range_pct) & (h_zone_pos <= 0.35) if is_current_buy_zone else (h_ranges >= min_range_pct) & (h_zone_pos >= 0.65)
            if np.sum(valid_hist_mask) < sample_matches:
                continue

            valid_indices_map = np.where(valid_hist_mask)[0]
            all_vecs = normalize_ohlc_windows(all_windows[valid_hist_mask])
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
            real_wins, matches_info = 0, []

            for rank, idx in enumerate(top_indices):
                m_close = float(ohlc_values[idx + pattern_length - 1, 3])
                fut = ohlc_values[idx + pattern_length : idx + pattern_length + future_candles]
                max_h, min_l = float(np.max(fut[:, 1])), float(np.min(fut[:, 2]))
                gain_v = ((max_h - m_close) / m_close) * 100.0 if is_current_buy_zone else ((m_close - min_l) / m_close) * 100.0
                dd_v = ((m_close - min_l) / m_close) * 100.0 if is_current_buy_zone else ((max_h - m_close) / m_close) * 100.0
                is_win, status_txt = check_real_trade_outcome(fut, m_close, is_current_buy_zone, sl_pct, target_pct)
                if is_win:
                    real_wins += 1
                matches_info.append({'rank': rank + 1, 'start': df.index[idx].strftime('%d %b %Y %H:%M'), 'end': df.index[idx + pattern_length - 1].strftime('%d %b %Y %H:%M'), 'max_gain': round(gain_v, 2), 'max_dd': round(dd_v, 2), 'outcome': status_txt})

            win_rate = (real_wins / sample_matches) * 100.0
            if win_rate < required_win_rate:
                continue

            passed_all_filters_count += 1
            best_idx = top_indices[0]
            best_dist = float(distances[sorted_sub_indices[0]])
            exactness_pct = max(0.0, (1.0 - (best_dist / np.sqrt(pattern_length * 6.89))) * 100.0)
            combined_score = (win_rate * 1.5) + exactness_pct + (vol_ratio * 5.0)

            if combined_score > best_score:
                best_score = combined_score
                best_overall = {'ticker': ticker, 'current_df': current_df, 'hist_df': df.iloc[best_idx : best_idx + pattern_length + future_candles], 'exactness': exactness_pct, 'vol_ratio': vol_ratio, 'is_buy_zone': is_current_buy_zone, 'curr_start': current_df.index[0].strftime('%d %b %Y %H:%M'), 'curr_end': current_df.index[-1].strftime('%d %b %Y %H:%M'), 'hist_start': df.index[best_idx].strftime('%d %b %Y %H:%M'), 'hist_end': df.index[best_idx + pattern_length - 1].strftime('%d %b %Y %H:%M'), 'current_price': c_close, 'sl_pct': sl_pct, 'target_pct': target_pct, 'real_wins': real_wins, 'win_rate': win_rate, 'sample_count': sample_matches, 'matches_info': matches_info}
        except Exception:
            continue

    stats = f"सक्रिय पेयर्स: {valid_pairs_count} | कम वॉल्यूम हटाए: {skipped_vol_count} | फ्लैट हटाए: {skipped_flat_count} | Mid-Zone हटाए: {skipped_bad_zone_count} | सभी शर्तें पास: {passed_all_filters_count}"
    return best_overall, stats

with st.spinner("100 क्रिप्टो पेयर्स का लाइव डेटा और वॉल्यूम स्कैन हो रहा है..."):
    best_overall, stats_msg = run_scanner()

st.info(stats_msg)

if best_overall is not None:
    b = best_overall
    cp = b['current_price']
    dec = 8 if cp < 0.01 else (4 if cp < 10 else 2)
    better_side = "BUY (LONG)" if b['is_buy_zone'] else "SELL (SHORT)"
    sl_price = cp * (1 - b['sl_pct'] / 100.0) if b['is_buy_zone'] else cp * (1 + b['sl_pct'] / 100.0)
    rr_target_price = cp * (1 + b['target_pct'] / 100.0) if b['is_buy_zone'] else cp * (1 - b['target_pct'] / 100.0)

