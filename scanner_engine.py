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
    prev_open, prev_high, prev_low, prev_close = pat_ohlc[-1]
    curr_open, curr_high, curr_low, curr_close = live_candle

    is_prev_red = prev_close < prev_open
    is_prev_green = prev_close > prev_open
    is_curr_green = curr_close > curr_open
    is_curr_red = curr_close < curr_open

    if is_prev_red and is_curr_green and curr_high > prev_high:
        return "BUY", float(prev_high)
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

    for idx, candle in enumerate(fut_ohlc, start=1):
        c_open, c_high, c_low, c_close = candle
        hit_sl = (is_buy and c_low <= sl_price) or (not is_buy and c_high >= sl_price)
        hit_tp = (is_buy and c_high >= tp_price) or (not is_buy and c_low <= tp_price)

        if hit_sl and hit_tp:
            is_bullish = c_close >= c_open
            if is_buy:
                return (True, "TP Hit (Same-Candle)", idx) if is_bullish else (False, "SL Hit (Same-Candle)", idx)
            else:
                return (True, "TP Hit (Same-Candle)", idx) if not is_bullish else (False, "SL Hit (Same-Candle)", idx)
        elif hit_sl:
            return False, "SL Hit", idx
        elif hit_tp:
            return True, "TP Hit", idx

    return False, "Time Out", len(fut_ohlc)

def evaluate_oos_direction(ohlc_values, df_index, top_orig_indices, total_seq, future_candles, is_buy_side, min_rr_ratio):
    """
    Out-of-Sample (OOS) मूल्यांकन:
    - पुराने 7 मैचों (Train) से Median SL और TP निकाला जाएगा।
    - सबसे ताज़ा 3 मैचों (OOS Test) पर उसकी असली परीक्षा होगी।
    """
    # समय के अनुसार क्रमबद्ध करें ताकि सबसे ताज़ा 3 मैच अलग हो सकें
    chrono_indices = sorted(top_orig_indices)
    train_indices = chrono_indices[:7]
    oos_indices = chrono_indices[7:]

    # 1. केवल 7 पुराने (Train) मैचों से SL और TP तय करना
    tr_fav, tr_adv = list(), list()
    for o_idx in train_indices:
        m_entry = float(ohlc_values[o_idx + total_seq - 1, 3])
        fut = ohlc_values[o_idx + total_seq : o_idx + total_seq + future_candles]
        mfe, mae = measure_excursions(fut, m_entry, is_buy_side)
        tr_fav.append(mfe)
        tr_adv.append(mae)

    fav_arr, adv_arr = np.array(tr_fav), np.array(tr_adv)
    top_5_tr = np.argsort(fav_arr)[-5:]
    med_sl = float(np.percentile(adv_arr[top_5_tr], 75)) * 1.05
    med_tp = float(np.median(fav_arr[top_5_tr])) * 0.85

    sl_pct = max(0.45, min(med_sl, 1.40))
    raw_tp = max(sl_pct * min_rr_ratio, med_tp)
    target_pct = min(raw_tp, sl_pct * 3.0)
    actual_rr = target_pct / sl_pct

    # 2. सभी 10 मैचों (7 Train + 3 OOS Test) का अलग-अलग परिणाम जांचना
    total_wins, train_wins, oos_wins = 0, 0, 0
    win_candles = list()
    matches_info = list()

    # डिस्प्ले के लिए मूल समानता (Similarity) क्रम में दिखाना
    oos_set = set(oos_indices)
    for rank, o_idx in enumerate(top_orig_indices):
        m_entry = float(ohlc_values[o_idx + total_seq - 1, 3])
        fut = ohlc_values[o_idx + total_seq : o_idx + total_seq + future_candles]
        mfe, mae = measure_excursions(fut, m_entry, is_buy_side)
        is_win, out_txt, c_taken = check_real_trade_outcome(fut, m_entry, is_buy_side, sl_pct, target_pct)
        is_oos = o_idx in oos_set

        if is_win:
            total_wins += 1
            win_candles.append(c_taken)
            if is_oos:
                oos_wins += 1
            else:
                train_wins += 1

        mins = c_taken * 15
        time_str = f"{c_taken}c ({mins//60}h {mins%60}m)"
        matches_info.append({
            'Rank': f"#{rank + 1:02d}",
            'Sample Type': "🧪 OOS TEST (New)" if is_oos else "📘 Train (Old)",
            'Pattern Time (IST)': df_index[o_idx + total_seq - 1].strftime('%d %b %H:%M'),
            'Outcome': f"✅ {out_txt}" if is_win else f"❌ {out_txt}",
            'Time Taken': time_str,
            'Max Fav': f"+{mfe:.2f}%",
            'Max Adv': f"-{mae:.2f}%"
        })

    overall_wr = (total_wins / len(top_orig_indices)) * 100.0
    oos_wr = (oos_wins / len(oos_indices)) * 100.0
    avg_win_c = int(round(np.mean(win_candles))) if win_candles else 0

    return overall_wr, oos_wr, total_wins, oos_wins, sl_pct, target_pct, actual_rr, avg_win_c, matches_info

def analyze_single_coin(df, ticker, required_win_rate, min_rr_ratio, min_range_pct, min_vol_ratio, future_candles, stats):
    pattern_length = 5
    total_seq = 6
    sample_matches = 10

    df = df.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
    if len(df) < 350:
        return None

    stats['valid_data'] += 1

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata')
    else:
        df.index = df.index.tz_convert('Asia/Kolkata')

    ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
    vol_values = df['Volume'].values
    ts_ns = ((df.index.tz_convert('UTC') - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta('1s')).to_numpy(dtype=np.int64)
    live_price = float(ohlc_values[-1, 3])

    curr_seq_ohlc = ohlc_values[-total_seq:]
    curr_seq_vol = vol_values[-total_seq:]
    curr_seq_ts = ts_ns[-total_seq:]
    curr_seq_df = df.iloc[-total_seq:]
    candle_mode = "LIVE"

    raw_dir, break_level = check_breakout_confirmation(curr_seq_ohlc[:pattern_length], curr_seq_ohlc[-1])
    if raw_dir is None:
        curr_seq_ohlc = ohlc_values[-(total_seq + 1):-1]
        curr_seq_vol = vol_values[-(total_seq + 1):-1]
        curr_seq_ts = ts_ns[-(total_seq + 1):-1]
        curr_seq_df = df.iloc[-(total_seq + 1):-1]
        candle_mode = "CLOSED"
        raw_dir, break_level = check_breakout_confirmation(curr_seq_ohlc[:pattern_length], curr_seq_ohlc[-1])

    if raw_dir is None:
        return None

    if (curr_seq_ts[-1] - curr_seq_ts[0]) != (total_seq - 1) * 900:
        return None

    stats['breakout_found'] += 1
    curr_pat_ohlc = curr_seq_ohlc[:pattern_length]
    curr_pat_vol = curr_seq_vol[:pattern_length]
    curr_conf_candle = curr_seq_ohlc[-1]

    vol_ratio = float(np.mean(curr_pat_vol) / max(np.mean(vol_values[-105:-1]), 1e-8))
    if vol_ratio < (min_vol_ratio * 0.40):
        return None

    c_high = float(np.max(curr_pat_ohlc[:, 1]))
    c_low = float(np.min(curr_pat_ohlc[:, 2]))
    entry_close = float(curr_conf_candle[3])
    range_pct = ((c_high - c_low) / max(c_low, 1e-8)) * 100.0
    if range_pct < (min_range_pct * 0.50):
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
    range_mask = (h_ranges >= (min_range_pct * 0.50))

    candidate_indices = np.where(no_gap_mask & range_mask)[0]
    if len(candidate_indices) < sample_matches:
        return None

    confirmed_sub = [idx for idx in candidate_indices if check_breakout_confirmation(all_seq_ohlc[idx, :pattern_length, :], all_seq_ohlc[idx, -1, :])[0] == raw_dir]
    if len(confirmed_sub) < sample_matches:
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

    # सीधे (Breakout) और उल्टे (Trap Reversal) दोनों का Out-of-Sample मूल्यांकन
    direct_is_buy = (raw_dir == "BUY")
    d_res = evaluate_oos_direction(ohlc_values, df.index, top_orig_indices, total_seq, future_candles, direct_is_buy, min_rr_ratio)
    r_res = evaluate_oos_direction(ohlc_values, df.index, top_orig_indices, total_seq, future_candles, not direct_is_buy, min_rr_ratio)

    # दोनों में से जिसका OOS विन-रेट और कुल विन-रेट बेहतर हो, उसे चुनना
    d_key = (d_res[1], d_res[0])
    r_key = (r_res[1], r_res[0])

    if d_key >= r_key:
        overall_wr, oos_wr, wins, oos_wins, sl_pct, target_pct, actual_rr, avg_win_c, matches_info = d_res
        is_buy_zone = direct_is_buy
        final_dir = raw_dir
        setup_type = f"DIRECT {raw_dir} (Breakout)"
    else:
        overall_wr, oos_wr, wins, oos_wins, sl_pct, target_pct, actual_rr, avg_win_c, matches_info = r_res
        is_buy_zone = not direct_is_buy
        final_dir = "BUY" if is_buy_zone else "SELL"
        setup_type = f"TRAP REVERSAL ➔ {final_dir} (Opposite)"

    best_o_idx = top_orig_indices[0]
    best_d_idx = top_dist_indices[0]
    exactness_pct = max(0.0, (1.0 - (float(distances[best_d_idx]) / 7.5)) * 100.0)
    combined_score = (oos_wr * 2.0) + (overall_wr * 1.5) + exactness_pct + (vol_ratio * 5.0)

    return {
        'ticker': ticker, 'score': combined_score, 'current_df': curr_seq_df,
        'hist_df': df.iloc[best_o_idx : best_o_idx + total_seq + future_candles],
        'exactness': exactness_pct, 'vol_ratio': vol_ratio,
        'is_buy_zone': is_buy_zone, 'trade_dir': final_dir, 'setup_type': setup_type,
        'break_level': break_level, 'candle_mode': candle_mode, 'avg_win_c': avg_win_c,
        'curr_start': curr_seq_df.index[0].strftime('%d %b %Y %H:%M'),
        'curr_end': curr_seq_df.index[-1].strftime('%d %b %Y %H:%M') + f" ({candle_mode})",
        'hist_start': df.index[best_o_idx].strftime('%d %b %Y %H:%M'),
        'hist_end': df.index[best_o_idx + total_seq - 1].strftime('%d %b %Y %H:%M'),
        'entry_price': entry_close, 'live_price': live_price,
        'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': actual_rr,
        'real_wins': wins, 'sample_count': sample_matches, 'win_rate': overall_wr,
        'oos_wins': oos_wins, 'oos_wr': oos_wr, 'matches_info': matches_info
    }

def run_crypto_scanner(required_win_rate=70.0, min_rr_ratio=2.0, min_range_pct=0.25, min_vol_ratio=0.75, future_candles=48):
    raw_data = yf.download(
        tickers=CRYPTO_PAIRS,
        period="60d",
        interval="15m",
        group_by='ticker',
        threads=True,
        progress=False,
        auto_adjust=True
    )

    stats = {'valid_data': 0, 'breakout_found': 0}
    passed_coins = list()
    watchlist_coins = list()

    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            res = analyze_single_coin(
                raw_data[ticker], ticker, required_win_rate,
                min_rr_ratio, min_range_pct, min_vol_ratio, future_candles, stats
            )
            if res is not None:
                # मुख्य पास-लिस्ट के लिए कुल विन-रेट >= required_win_rate और OOS में कम से कम 2/3 (67%) जीत अनिवार्य
                if res['win_rate'] >= required_win_rate and res['oos_wins'] >= 2:
                    passed_coins.append(res)
                else:
                    watchlist_coins.append(res)
        except Exception:
            continue

    passed_coins.sort(key=lambda x: x['score'], reverse=True)
    watchlist_coins.sort(key=lambda x: x['score'], reverse=True)
    return passed_coins, watchlist_coins, stats

