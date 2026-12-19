
import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from datetime import datetime, timedelta
import pytz
import warnings

warnings.filterwarnings('ignore')

TARGET_COINS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD",
    "XRP-USD", "BNB-USD", "DOGE-USD", "ADA-USD",
    "TRX-USD", "AVAX-USD", "LINK-USD", "SUI-USD",
    "TON-USD", "DOT-USD", "BCH-USD", "NEAR-USD",
    "LTC-USD", "UNI-USD", "APT-USD", "ATOM-USD"
]

def get_coindcx_expiry_candles(expiry_choice="Today 1:30 PM IST"):
    ist = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.now(ist)
    today_exp = now_ist.replace(hour=13, minute=30, second=0, microsecond=0)
    if now_ist >= today_exp:
        today_exp = today_exp + timedelta(days=1)
    target_exp = today_exp if "Today" in expiry_choice else (today_exp + timedelta(days=1))
    mins_left = max(30, int((target_exp - now_ist).total_seconds() // 60))
    candles_left = max(4, min(192, int(round(mins_left / 15.0))))
    return candles_left, target_exp.strftime("%d %b %I:%M %p IST"), f"{mins_left//60}h {mins_left%60}m ({candles_left}c)"

def build_96_block_vectors(windows_ohlc, windows_vol):
    w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
    norm_ohlc = (windows_ohlc - w_min) / np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    v_mean = np.where(np.mean(windows_vol, axis=1, keepdims=True) == 0, 1e-8, np.mean(windows_vol, axis=1, keepdims=True))
    rel_vol = np.clip(windows_vol / v_mean, 0.0, 5.0)
    vol_adj_price = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * rel_vol * 1.5
    tp = (norm_ohlc[:, :, 1] + norm_ohlc[:, :, 2] + norm_ohlc[:, :, 3]) / 3.0
    cum_v = np.where(np.cumsum(rel_vol, axis=1) == 0, 1e-8, np.cumsum(rel_vol, axis=1))
    vwap_diff = (norm_ohlc[:, :, 3] - (np.cumsum(tp * rel_vol, axis=1) / cum_v)) * 1.2
    return np.hstack([norm_ohlc[:, :, 3], vol_adj_price, vwap_diff])

def evaluate_block_future(ohlc_values, df_index, top_orig_indices, block_len, future_len, is_gold=False):
    chrono = sorted(top_orig_indices)
    train_idx, oos_set = chrono[:10], set(chrono[10:])
    up_moves = [max(0.0, ((np.max(ohlc_values[i+block_len:i+block_len+future_len, 1]) - ohlc_values[i+block_len-1, 3]) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    dn_moves = [max(0.0, ((ohlc_values[i+block_len-1, 3] - np.min(ohlc_values[i+block_len:i+block_len+future_len, 2])) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    all_up = [max(0.0, ((np.max(ohlc_values[i+block_len:i+block_len+future_len, 1]) - ohlc_values[i+block_len-1, 3]) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in top_orig_indices]
    all_dn = [max(0.0, ((ohlc_values[i+block_len-1, 3] - np.min(ohlc_values[i+block_len:i+block_len+future_len, 2])) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in top_orig_indices]
    avg_up, avg_dn = float(np.mean(up_moves)), float(np.mean(dn_moves))
    is_buy = avg_up >= avg_dn
    min_sl, max_sl = (0.40, 1.80) if is_gold else (0.60, 2.50)
    adv_arr, fav_arr = (dn_moves, up_moves) if is_buy else (up_moves, dn_moves)
    sl_pct = max(min_sl, min(float(np.percentile(adv_arr, 75)) * 1.05, max_sl))
    target_pct = max(sl_pct * 1.15, min(float(np.percentile(fav_arr, 30)) * 0.85, sl_pct * 1.80))
    min_opt = 0.5 if is_gold else 1.0
    ce_sell_pct = max(min_opt, float(np.percentile(all_up, 85 if is_buy else 75)))
    pe_sell_pct = max(min_opt, float(np.percentile(all_dn, 75 if is_buy else 85)))
    both_zero, oos_zero = 0, 0
    total_wins, oos_wins, win_candles, matches_info = 0, 0, list(), list()
    for rank, o_idx in enumerate(top_orig_indices):
        ep = float(ohlc_values[o_idx + block_len - 1, 3])
        fut = ohlc_values[o_idx + block_len : o_idx + block_len + future_len]
        exp_ret = ((float(fut[-1, 3]) - ep) / ep) * 100.0
        if -pe_sell_pct < exp_ret < ce_sell_pct:
            both_zero += 1
            if o_idx in oos_set: oos_zero += 1
        sl_p = ep * (1 - sl_pct/100.0) if is_buy else ep * (1 + sl_pct/100.0)
        tp_p = ep * (1 + target_pct/100.0) if is_buy else ep * (1 - target_pct/100.0)
        is_win, out_txt, c_taken = False, "Expiry Time Out", future_len
        for c_idx, c in enumerate(fut, start=1):
            h_sl = (is_buy and c[2] <= sl_p) or (not is_buy and c[1] >= sl_p)
            h_tp = (is_buy and c[1] >= tp_p) or (not is_buy and c[2] <= tp_p)
            if h_sl and h_tp:
                is_win = (c[3] >= c[0]) if is_buy else (c[3] < c[0])
                out_txt, c_taken = ("TP Hit (Same)" if is_win else "SL Hit (Same)"), c_idx
                break
            elif h_sl:
                is_win, out_txt, c_taken = False, "SL Hit", c_idx
                break
            elif h_tp:
                is_win, out_txt, c_taken = True, "TP Hit", c_idx
                break
        if is_win:
            total_wins += 1
            win_candles.append(c_taken)
            if o_idx in oos_set: oos_wins += 1
        m_fav = ((np.max(fut[:, 1]) - ep)/ep*100.0) if is_buy else ((ep - np.min(fut[:, 2]))/ep*100.0)
        m_adv = ((ep - np.min(fut[:, 2]))/ep*100.0) if is_buy else ((np.max(fut[:, 1]) - ep)/ep*100.0)
        matches_info.append({
            'Rank': f"#{rank+1:02d}",
            'Sample': "OOS (New 5)" if o_idx in oos_set else "Train (Old 10)",
            'Block End (IST)': df_index[o_idx+block_len-1].strftime('%d %b %H:%M'),
            'Result': f"{'WIN' if is_win else 'LOSS'} - {out_txt}",
            'Time': f"{c_taken}c ({(c_taken*15)//60}h {(c_taken*15)%60}m)",
            'Max Fav': f"+{max(0.0, m_fav):.2f}%",
            'Max Adv': f"-{max(0.0, m_adv):.2f}%",
            'Expiry Move': f"{exp_ret:+.2f}%"
        })
    overall_wr = (total_wins / len(top_orig_indices)) * 100.0
    oos_wr = (oos_wins / len(oos_set)) * 100.0
    zero_rate = (both_zero / len(top_orig_indices)) * 100.0
    badge = "✅ PRIME OPTION SELL" if (zero_rate >= 75.0 and oos_zero >= 4) else ("🟡 GOOD OPTION SELL" if zero_rate >= 65.0 else "⛔ AVOID (High Move)")
    return {
        'is_buy': is_buy, 'is_valid': (zero_rate >= 75.0), 'action_badge': badge,
        'direction': "BUY (Bullish to Expiry)" if is_buy else "SELL (Bearish to Expiry)",
        'best_opt_play': f"SELL PE Below ({oos_zero}/5 OOS Zero)" if is_buy else f"SELL CE Above ({oos_zero}/5 OOS Zero)",
        'overall_wr': overall_wr, 'oos_wr': oos_wr, 'total_wins': total_wins, 'oos_wins': oos_wins,
        'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': target_pct/sl_pct,
        'ce_sell_pct': ce_sell_pct, 'pe_sell_pct': pe_sell_pct, 'opt_zero_rate': zero_rate,
        'avg_win_c': int(round(np.mean(win_candles))) if win_candles else 0,
        'avg_up_24h': avg_up, 'avg_dn_24h': avg_dn, 'matches_info': matches_info
    }

def compute_flip_countdown(ohlc, hist_vecs, c_ohlc, c_vol, current_is_buy, avg_up, avg_dn, block_len, future_len, sample_matches=15, max_lookahead=24):
    target_dir = "BUY" if not current_is_buy else "SELL"
    curr_dir = "BUY" if current_is_buy else "SELL"
    total_power = max(avg_up + avg_dn, 1e-8)
    minority_power = avg_up if not current_is_buy else avg_dn
    base_pressure = min(99, max(5, int(round((minority_power / total_power) * 180))))

    last_close = float(c_ohlc[-1, 3])
    last_vol = float(np.mean(c_vol[-4:]))
    flip_candles = None

    sim_ohlc = c_ohlc.copy()
    sim_vol = c_vol.copy()
    flat_candle = np.array([[last_close, last_close * 1.0005, last_close * 0.9995, last_close]])
    for step in range(1, max_lookahead + 1):
        sim_ohlc = np.vstack([sim_ohlc[1:], flat_candle])
        sim_vol = np.append(sim_vol[1:], last_vol)
        s_vec = build_96_block_vectors(sim_ohlc[np.newaxis, :, :], sim_vol[np.newaxis, :])[0]
        s_dists = np.linalg.norm(hist_vecs - s_vec, axis=1)
        s_top = list()
        for s_i in np.argsort(s_dists):
            if all(abs(int(s_i) - ch) >= 24 for ch in s_top):
                s_top.append(int(s_i))
            if len(s_top) == sample_matches:
                break
        if len(s_top) < sample_matches:
            continue
        s_chrono = sorted(s_top)[:10]
        s_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in s_chrono]))
        s_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in s_chrono]))
        if (s_up >= s_dn) != current_is_buy:
            flip_candles = step
            break

    instant_flip_price = None
    pct_steps = [0.4, 0.8, 1.2, 1.8, 2.5, 3.5] if not current_is_buy else [-0.4, -0.8, -1.2, -1.8, -2.5, -3.5]
    for pct in pct_steps:
        test_p = last_close * (1.0 + pct / 100.0)
        t_candle = np.array([[last_close, max(last_close, test_p), min(last_close, test_p), test_p]])
        t_ohlc = np.vstack([c_ohlc[1:], t_candle])
        t_vol = np.append(c_vol[1:], last_vol * 1.2)
        t_vec = build_96_block_vectors(t_ohlc[np.newaxis, :, :], t_vol[np.newaxis, :])[0]
        t_dists = np.linalg.norm(hist_vecs - t_vec, axis=1)
        t_top = list()
        for s_i in np.argsort(t_dists):
            if all(abs(int(s_i) - ch) >= 24 for ch in t_top):
                t_top.append(int(s_i))
            if len(t_top) == sample_matches:
                break
        if len(t_top) < sample_matches:
            continue
        t_chrono = sorted(t_top)[:10]
        t_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in t_chrono]))
        t_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in t_chrono]))
        if (t_up >= t_dn) != current_is_buy:
            instant_flip_price = test_p
            break

