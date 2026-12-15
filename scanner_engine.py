import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')

CRYPTO_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD", "NEAR-USD", "UNI7083-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "THETA-USD", "SUI20947-USD", "SEI-USD",
    "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD", "CRV-USD", "SNX-USD",
    "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD", "KAVA-USD", "ZIL-USD",
    "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD", "SUSHI-USD", "KNC-USD",
    "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD", "ENJ-USD", "STORJ-USD",
    "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "XTZ-USD", "EOS-USD", "WAVES-USD",
    "IOST-USD", "CELR-USD", "COTI-USD", "LRC-USD", "YFI-USD", "BAL-USD", "ZEN-USD",
    "TRX-USD", "AVAX-USD", "DOT-USD", "ICP-USD", "APT21794-USD", "INJ-USD", "RENDER-USD",
    "FET-USD", "PEPE24478-USD", "BONK-USD", "WIF-USD", "FLOKI-USD", "JASMY-USD", "PYTH-USD",
    "TIA22861-USD", "STX4847-USD", "IMX10603-USD", "MKR-USD", "LDO-USD", "COMP5692-USD",
    "RPL-USD", "ANKR-USD", "BAT-USD", "OMG-USD", "ICX-USD", "SC-USD", "RVN-USD", "HOT2682-USD"
]

def check_breakout_confirmation(pat_ohlc, live_candle):
    """
    नया नियम:
    - चलती हुई लाइव कैंडल (6वीं) का रंग ठीक पिछले (5वें) कैंडल से अलग होना चाहिए।
    - BUY: 5वां कैंडल लाल हो + 6वां लाइव कैंडल हरा होकर 5वें कैंडल का High तोड़े।
    - SELL: 5वां कैंडल हरा हो + 6वां लाइव कैंडल लाल होकर 5वें कैंडल का Low तोड़े।
    """
    prev_open, prev_high, prev_low, prev_close = pat_ohlc[-1]
    curr_open, curr_high, curr_low, curr_close = live_candle

    is_prev_red = prev_close < prev_open
    is_prev_green = prev_close > prev_open

    is_curr_green = curr_close > curr_open
    is_curr_red = curr_close < curr_open

    # BUY: पिछला (5वां) लाल हो + चलती हुई लाइव कैंडल हरी होकर उसका High तोड़े
    if is_prev_red and is_curr_green and curr_high > prev_high:
        return "BUY", float(prev_high)

    # SELL: पिछला (5वां) हरा हो + चलती हुई लाइव कैंडल लाल होकर उसका Low तोड़े
    if is_prev_green and is_curr_red and curr_low < prev_low:
        return "SELL", float(prev_low)

    return None, None

def build_enriched_vectors(windows_ohlc, windows_vol, macro_12h, macro_24h):
    w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    norm_ohlc = (windows_ohlc - w_min) / denom

    norm_body = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * 1.5
    candle_color = np.sign(windows_ohlc[:, :, 3] - windows_ohlc[:, :, 0]) * 0.4

    v_max = np.max(windows_vol, axis=1, keepdims=True)
    v_max = np.where(v_max == 0, 1e-8, v_max)
    norm_vol_shape = (windows_vol / v_max) * 0.8

    m12 = np.clip(macro_12h / 5.0, -1.5, 1.5).reshape(-1, 1) * 1.2
    m24 = np.clip(macro_24h / 8.0, -1.5, 1.5).reshape(-1, 1) * 1.2

    flat_ohlc = norm_ohlc.reshape(windows_ohlc.shape[0], -1)
    return np.hstack([flat_ohlc, norm_body, candle_color, norm_vol_shape, m12, m24])

def measure_excursions(fut_ohlc, entry_p, is_buy):
    if is_buy:
        max_fav = ((np.max(fut_ohlc[:, 1]) - entry_p) / entry_p) * 100.0
        max_adv = ((entry_p - np.min(fut_ohlc[:, 2])) / entry_p) * 100.0
    else:
        max_fav = ((entry_p - np.min(fut_ohlc[:, 2])) / entry_p) * 100.0
        max_adv = ((np.max(fut_ohlc[:, 1]) - entry_p) / entry_p) * 100.0
    return max(0.0, float(max_fav)), max(0.0, float(max_adv))

def check_real_trade_outcome(fut_ohlc, entry_p, is_buy, sl_pct, target_pct):
    sl_price = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
    tp_price = entry_p * (1 + target_pct / 100.0) if is_buy else entry_p * (1 - target_pct / 100.0)

    for candle in fut_ohlc:
        c_open, c_high, c_low, c_close = candle
        hit_sl = (is_buy and c_low <= sl_price) or (not is_buy and c_high >= sl_price)
        hit_tp = (is_buy and c_high >= tp_price) or (not is_buy and c_low <= tp_price)

        if hit_sl and hit_tp:
            is_bullish = c_close >= c_open
            if is_buy:
                return (True, "TP Hit (Same-Candle Bullish)") if is_bullish else (False, "SL Hit (Same-Candle Bearish)")
            else:
                return (True, "TP Hit (Same-Candle Bearish)") if not is_bullish else (False, "SL Hit (Same-Candle Bullish)")
        elif hit_sl:
            return False, "SL Hit"
        elif hit_tp:
            return True, "TP Hit"

    return False, "Time Out"
def analyze_single_coin(df, ticker, required_win_rate, min_rr_ratio, min_range_pct, min_vol_ratio, future_candles, stats):
    pattern_length = 5
    total_seq = 6
    sample_matches = 10

    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
    if len(df) < 350:
        return None

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
    else:
        df.index = df.index.tz_convert('Asia/Kolkata')

    ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
    vol_values = df['Volume'].values
    # सटीक सेकंड्स टाइमस्टैम्प (Pandas के सभी वर्ज़न के लिए 100% सुरक्षित)
    ts_ns = ((df.index.tz_convert('UTC') - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta('1s')).to_numpy(dtype=np.int64)
    live_price = float(ohlc_values[-1, 3])

    curr_seq_ohlc = ohlc_values[-total_seq:]
    curr_seq_vol = vol_values[-total_seq:]
    curr_seq_ts = ts_ns[-total_seq:]
    curr_seq_df = df.iloc[-total_seq:]

    if (curr_seq_ts[-1] - curr_seq_ts[0]) != (total_seq - 1) * 900:
        return None

    curr_pat_ohlc = curr_seq_ohlc[:pattern_length]
    curr_pat_vol = curr_seq_vol[:pattern_length]
    curr_live_candle = curr_seq_ohlc[-1]

    trade_dir, break_level = check_breakout_confirmation(curr_pat_ohlc, curr_live_candle)
    if trade_dir is None:
        return None

    stats['breakout_found'] += 1
    is_buy_zone = (trade_dir == "BUY")

    vol_ratio = float(np.mean(curr_pat_vol) / max(np.mean(vol_values[-105:-1]), 1e-8))
    if vol_ratio < (min_vol_ratio * 0.50):
        stats['vol_rejected'] += 1
        return None

    curr_avg_price = float(np.mean(curr_pat_ohlc))
    curr_dollar_vol = float(np.mean(curr_pat_vol) * curr_avg_price)

    c_high = float(np.max(curr_pat_ohlc[:, 1]))
    c_low = float(np.min(curr_pat_ohlc[:, 2]))
    entry_close = float(curr_live_candle[3])
    range_pct = ((c_high - c_low) / max(c_low, 1e-8)) * 100.0
    if range_pct < (min_range_pct * 0.60):
        stats['range_rejected'] += 1
        return None

    curr_m12 = ((curr_pat_ohlc[-1, 3] - ohlc_values[-(total_seq + 48), 3]) / ohlc_values[-(total_seq + 48), 3]) * 100.0
    curr_m24 = ((curr_pat_ohlc[-1, 3] - ohlc_values[-(total_seq + 96), 3]) / ohlc_values[-(total_seq + 96), 3]) * 100.0

    current_vec = build_enriched_vectors(
        curr_pat_ohlc[np.newaxis, :, :],
        curr_pat_vol[np.newaxis, :],
        np.array([curr_m12]),
        np.array([curr_m24])
    )[0]

    start_min = 96
    hist_limit = len(ohlc_values) - (total_seq + future_candles + 6)
    if hist_limit - start_min < sample_matches * total_seq:
        return None

    all_seq_ohlc = sliding_window_view(ohlc_values[start_min : hist_limit + total_seq], (total_seq, 4))[:, 0, :, :]
    all_seq_vol = sliding_window_view(vol_values[start_min : hist_limit + total_seq], total_seq)
    all_seq_ts = sliding_window_view(ts_ns[start_min : hist_limit + total_seq], total_seq)

    no_gap_mask = (all_seq_ts[:, -1] - all_seq_ts[:, 0]) == (total_seq - 1) * 900
    pat_only_ohlc = all_seq_ohlc[:, :pattern_length, :]
    h_highs = np.max(pat_only_ohlc[:, :, 1], axis=1)
    h_lows = np.min(pat_only_ohlc[:, :, 2], axis=1)
    h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
    range_mask = (h_ranges >= (min_range_pct * 0.60))

    candidate_indices = np.where(no_gap_mask & range_mask)[0]
    if len(candidate_indices) < sample_matches:
        return None

    confirmed_sub = [idx for idx in candidate_indices if check_breakout_confirmation(all_seq_ohlc[idx, :pattern_length, :], all_seq_ohlc[idx, -1, :])[0] == trade_dir]
    if len(confirmed_sub) < sample_matches:
        stats['hist_rejected'] += 1
        return None

    confirmed_sub = np.array(confirmed_sub)
    orig_positions = confirmed_sub + start_min

    h_m12 = ((ohlc_values[orig_positions + pattern_length - 1, 3] - ohlc_values[orig_positions - 48, 3]) / ohlc_values[orig_positions - 48, 3]) * 100.0
    h_m24 = ((ohlc_values[orig_positions + pattern_length - 1, 3] - ohlc_values[orig_positions - 96, 3]) / ohlc_values[orig_positions - 96, 3]) * 100.0

    hist_vecs = build_enriched_vectors(all_seq_ohlc[confirmed_sub, :pattern_length, :], all_seq_vol[confirmed_sub, :pattern_length], h_m12, h_m24)
    distances = np.linalg.norm(hist_vecs - current_vec, axis=1)
    sorted_order = np.argsort(distances)

    top_orig_indices = list()
    top_dist_indices = list()
    for s_i in sorted_order:
        o_idx = int(orig_positions[s_i])
        if all(abs(o_idx - chosen) >= total_seq for chosen in top_orig_indices):
            top_orig_indices.append(o_idx)
            top_dist_indices.append(s_i)
        if len(top_orig_indices) == sample_matches:
            break

    if len(top_orig_indices) < sample_matches:
        return None

    fav_moves, adv_moves = list(), list()
    for o_idx in top_orig_indices:
        m_entry = float(ohlc_values[o_idx + total_seq - 1, 3])
        fut = ohlc_values[o_idx + total_seq : o_idx + total_seq + future_candles]
        mfe, mae = measure_excursions(fut, m_entry, is_buy_zone)
        fav_moves.append(mfe)
        adv_moves.append(mae)

    fav_arr, adv_arr = np.array(fav_moves), np.array(adv_moves)
    best_6_idx = np.argsort(fav_arr)[-6:]
    majority_tp_pct = float(np.mean(fav_arr[best_6_idx])) * 0.85
    majority_sl_pct = float(np.median(adv_arr[best_6_idx])) * 1.15

    sl_pct = max(0.45, min(majority_sl_pct, 1.80))
    target_pct = max(sl_pct * min_rr_ratio, min(majority_tp_pct, 6.0))
    actual_rr = target_pct / sl_pct

    wins = 0
    matches_info = list()
    for rank, o_idx in enumerate(top_orig_indices):
        m_entry = float(ohlc_values[o_idx + total_seq - 1, 3])
        fut = ohlc_values[o_idx + total_seq : o_idx + total_seq + future_candles]
        is_win, out_txt = check_real_trade_outcome(fut, m_entry, is_buy_zone, sl_pct, target_pct)
        if is_win:
            wins += 1
        matches_info.append({
            'Rank': f"#{rank + 1:02d}",
            'Start (IST)': df.index[o_idx].strftime('%d %b %Y %H:%M'),
            'End (IST)': df.index[o_idx + total_seq - 1].strftime('%d %b %Y %H:%M'),
            'Outcome': f"✅ {out_txt}" if is_win else f"❌ {out_txt}",
            'Max Profit': f"+{fav_moves[rank]:.2f}%",
            'Max Drawdown': f"-{adv_moves[rank]:.2f}%"
        })

    win_rate = (wins / sample_matches) * 100.0
    if win_rate < required_win_rate:
        stats['winrate_rejected'] += 1
        return None

    best_o_idx = top_orig_indices[0]
    best_d_idx = top_dist_indices[0]
    exactness_pct = max(0.0, (1.0 - (float(distances[best_d_idx]) / 7.5)) * 100.0)
    combined_score = (win_rate * 2.0) + exactness_pct + (vol_ratio * 5.0) + (actual_rr * 4.0)

    return {
        'ticker': ticker, 'score': combined_score, 'current_df': curr_seq_df,
        'hist_df': df.iloc[best_o_idx : best_o_idx + total_seq + future_candles],
        'exactness': exactness_pct, 'vol_ratio': vol_ratio, 'dollar_vol': curr_dollar_vol,
        'is_buy_zone': is_buy_zone, 'trade_dir': trade_dir, 'break_level': break_level,
        'curr_start': curr_seq_df.index[0].strftime('%d %b %Y %H:%M'),
        'curr_end': curr_seq_df.index[-1].strftime('%d %b %Y %H:%M') + " (LIVE)",
        'hist_start': df.index[best_o_idx].strftime('%d %b %Y %H:%M'),
        'hist_end': df.index[best_o_idx + total_seq - 1].strftime('%d %b %Y %H:%M'),
        'entry_price': entry_close, 'live_price': live_price,
        'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': actual_rr,
        'real_wins': wins, 'win_rate': win_rate, 'matches_info': matches_info
    }

def run_crypto_scanner(required_win_rate=60.0, min_rr_ratio=2.0, min_range_pct=0.30, min_vol_ratio=0.85, future_candles=48):
    raw_data = yf.download(
        tickers=CRYPTO_PAIRS,
        period="60d",
        interval="15m",
        group_by='ticker',
        threads=True,
        progress=False,
        auto_adjust=True
    )

    stats = {'breakout_found': 0, 'vol_rejected': 0, 'range_rejected': 0, 'hist_rejected': 0, 'winrate_rejected': 0}
    passed_coins = list()
    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            res = analyze_single_coin(
                raw_data[ticker], ticker, required_win_rate,
                min_rr_ratio, min_range_pct, min_vol_ratio, future_candles, stats
            )
            if res is not None:
                passed_coins.append(res)
        except Exception:
            continue

    passed_coins.sort(key=lambda x: x['score'], reverse=True)
    if passed_coins:
        passed_coins[0]['scan_stats'] = stats
    return passed_coins
