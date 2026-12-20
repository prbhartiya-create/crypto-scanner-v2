import yfinance as yf
import pandas as pd
import numpy as np
import urllib.request
import json
from numpy.lib.stride_tricks import sliding_window_view
from datetime import datetime, timedelta
import pytz
import warnings

warnings.filterwarnings('ignore')

TARGET_COINS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD",
    "XRP-USD", "BNB-USD", "DOGE-USD", "ADA-USD",
    "TRX-USD", "AVAX-USD", "LINK-USD", "SUI-USD",
    "TON11419-USD", "DOT-USD", "BCH-USD", "NEAR-USD",
    "LTC-USD", "UNI-USD", "APT-USD", "ATOM-USD"
]

def get_live_usdt_inr(default_rate=89.5):
    try:
        fx = yf.download("INR=X", period="5d", interval="1h", progress=False)
        if not fx.empty:
            val = float(fx['Close'].dropna().iloc[-1])
            if 80.0 <= val <= 105.0:
                return round(val + 1.5, 2)
    except Exception:
        pass
    return default_rate

def get_live_funding_map():
    f_map = dict()
    try:
        url = "https://bybit.com"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            for item in data.get('result', {}).get('list', []):
                sym = item.get('symbol', '')
                if sym.endswith('USDT'):
                    base = sym[:-4]
                    fr = item.get('fundingRate', '')
                    if fr != '':
                        key = "TON11419-USD" if base == "TON" else f"{base}-USD"
                        f_map[key] = float(fr) * 100.0
    except Exception:
        pass
    return f_map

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
            if o_idx in oos_set:
                oos_zero += 1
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
            if o_idx in oos_set:
                oos_wins += 1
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
def compute_prev_pressure(ohlc, hist_vecs, prev_ohlc, prev_vol, current_is_buy, block_len, future_len, sample_matches=15):
    p_vec = build_96_block_vectors(prev_ohlc[np.newaxis, :, :], prev_vol[np.newaxis, :])[0]
    p_dists = np.linalg.norm(hist_vecs - p_vec, axis=1)
    p_top = list()
    for s_i in np.argsort(p_dists):
        if all(abs(int(s_i) - ch) >= 24 for ch in p_top):
            p_top.append(int(s_i))
        if len(p_top) == sample_matches:
            break
    if len(p_top) < sample_matches:
        return 0
    p_chrono = sorted(p_top)[:10]
    p_up = float(np.mean([max(0.0, ((np.max(ohlc[i+block_len:i+block_len+future_len, 1]) - ohlc[i+block_len-1, 3]) / ohlc[i+block_len-1, 3]) * 100.0) for i in p_chrono]))
    p_dn = float(np.mean([max(0.0, ((ohlc[i+block_len-1, 3] - np.min(ohlc[i+block_len:i+block_len+future_len, 2])) / ohlc[i+block_len-1, 3]) * 100.0) for i in p_chrono]))
    tot = max(p_up + p_dn, 1e-8)
    minority = p_up if not current_is_buy else p_dn
    return min(99, max(5, int(round((minority / tot) * 180))))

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
    pct_steps = [0.25, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0] if not current_is_buy else [-0.25, -0.5, -0.8, -1.2, -1.8, -2.5, -3.5, -5.0]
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
    if flip_candles is not None:
        f_mins = flip_candles * 15
        time_msg = f"{curr_dir} -> {target_dir} in ~{f_mins//60}h {f_mins%60}m ({flip_candles}c)"
        pressure = max(base_pressure, min(98, int(round(100 - (flip_candles / max_lookahead) * 45))))
    else:
        time_msg = f"{curr_dir} Strong (>6h / 24c+ to {target_dir})"
        pressure = base_pressure
    price_msg = f"Instant {target_dir} at ${instant_flip_price:,.4f}" if instant_flip_price else f"No Instant {target_dir} within ±5.0%"
    return {
        'flip_target': target_dir,
        'flip_candles': flip_candles if flip_candles is not None else 999,
        'instant_flip_price': instant_flip_price,
        'flip_countdown_str': time_msg,
        'flip_price_str': price_msg,
        'flip_pressure_pct': pressure
    }
def compute_relative_reaction(close_dict):
    df = pd.DataFrame(close_dict).ffill().dropna()
    if len(df) < 97:
        return None
    last_96 = df.iloc[-97:-1]
    base_p = last_96.iloc[0]
    end_p = last_96.iloc[-1]
    mid_p = last_96.iloc[-25]
    r24 = ((end_p - base_p) / base_p) * 100.0
    r6 = ((end_p - mid_p) / mid_p) * 100.0
    corr = last_96.pct_change().dropna().corr()
    b24 = float(r24.get('BTC-USD', 0))
    x24 = float(r24.get('XAUT-USD', 0))
    e24 = float(r24.get('ETH-USD', 0))
    s24 = float(r24.get('SOL-USD', 0))
    regime = "RISK-ON (SOL/ETH Leading)" if (b24 > 0.5 and (e24 > b24 or s24 > b24) and x24 <= 0.5) else (
        "RISK-OFF (Money Moving to Gold/XAUT)" if (b24 < -0.5 and x24 > 0.2) else (
            "BTC DOMINANCE (Altcoins Lagging)" if (b24 > 0.5 and e24 < b24 and s24 < b24) else "MIXED / CONSOLIDATION"
        )
    )
    rows = list()
    metrics_map = dict()
    for c in TARGET_COINS:
        if c in r24:
            disp_name = "TON-USD" if c == "TON11419-USD" else c
            m24_val = float(r24[c])
            m6_val = float(r6[c])
            alpha_val = m24_val - b24
            role_val = "Anchor" if c == "BTC-USD" else (
                "Safe-Haven" if c == "XAUT-USD" else (
                    "Leader" if alpha_val > 0.5 else ("Lagging" if alpha_val < -0.5 else "In-Line")
                )
            )
            metrics_map[disp_name] = {'m24': m24_val, 'm6': m6_val, 'alpha': alpha_val, 'role': role_val}
            rows.append({
                'Asset': disp_name,
                '24h Move (96c)': f"{m24_val:+.2f}%",
                'Last 6h Move (24c)': f"{m6_val:+.2f}%",
                'Vs BTC (Alpha)': f"{alpha_val:+.2f}%",
                'Vs Gold (XAUT)': f"{m24_val-x24:+.2f}%",
                'BTC Sync (Corr)': f"{float(corr.loc[c, 'BTC-USD']) if 'BTC-USD' in corr else 0.0:+.2f}",
                'Gold Sync (Corr)': f"{float(corr.loc[c, 'XAUT-USD']) if 'XAUT-USD' in corr else 0.0:+.2f}",
                'Relative Role': role_val
            })
    core_cols = [c for c in ["BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD"] if c in corr.columns]
    return {'regime': regime, 'table': rows, 'metrics_map': metrics_map, 'corr_matrix': corr.loc[core_cols, core_cols].round(2)}

def evaluate_chakravyuh_v4(results, rel_analysis, funding_map, capital_inr=14000.0, net_sl_inr=450.0, usdt_inr=89.5):
    if not results or not rel_analysis or 'metrics_map' not in rel_analysis:
        return {'has_trade': False, 'conclusion': "अभी कोई Short/Long Squeeze सेटअप नहीं है — कोई ट्रेड न लें", 'setup_row': None, 'reversals': list()}
    m_map = rel_analysis['metrics_map']
    btc_6h = m_map.get('BTC-USD', {}).get('m6', 0.0)
    pos_6h = [v['m6'] for v in m_map.values() if v['m6'] > 0]
    neg_6h = [abs(v['m6']) for v in m_map.values() if v['m6'] < 0]
    avg_pos_6h = float(np.mean(pos_6h)) if pos_6h else 0.0
    avg_neg_6h = float(np.mean(neg_6h)) if neg_6h else 0.0
    candidates = list()
    reversals = list()
    has_fr_data = len(funding_map) > 0
    for r in results:
        tkr = r['ticker']
        raw_tkr = r.get('raw_ticker', tkr)
        if tkr not in m_map:
            continue
        m = m_map[tkr]
        fp = float(r['flip_pressure_pct'])
        prev_fp = float(r.get('prev_flip_pressure_pct', 0))
        vol_r = float(r.get('vol_ratio', 1.0))
        fr = funding_map.get(raw_tkr, 0.0)

        buy_btc_ok = (-1.0 <= btc_6h <= 2.2)
        buy_alpha = (m['alpha'] >= 2.50) and (m['role'] == 'Leader')
        buy_6h = (m['m6'] > 0) and (avg_pos_6h > 0) and (m['m6'] >= 2.0 * avg_pos_6h)
        buy_fp = (not r['is_buy']) and (55.0 <= fp <= 85.0) and (fp > prev_fp)
        buy_exh = (m['m24'] <= 8.50)
        buy_vol = (vol_r >= 1.35)
        buy_fr = (fr <= 0.025)
        if buy_btc_ok and buy_alpha and buy_6h and buy_fp and buy_exh and buy_vol and buy_fr:
            score = abs(m['alpha']) + (2.0 if (has_fr_data and fr < 0.0) else 0.0) + vol_r
            candidates.append((score, "BUY", r, m, fr, vol_r))

        sell_btc_ok = (-2.2 <= btc_6h <= 1.0)
        sell_alpha = (m['alpha'] <= -2.50) and (m['role'] == 'Lagging')
        sell_6h = (m['m6'] < 0) and (avg_neg_6h > 0) and (abs(m['m6']) >= 2.0 * avg_neg_6h)
        sell_fp = r['is_buy'] and (55.0 <= fp <= 85.0) and (fp > prev_fp)
        sell_exh = (m['m24'] >= -8.50)
        sell_vol = (vol_r >= 1.35)
        sell_fr = (fr >= -0.01)
        if sell_btc_ok and sell_alpha and sell_6h and sell_fp and sell_exh and sell_vol and sell_fr:
            score = abs(m['alpha']) + (2.0 if (has_fr_data and fr >= 0.015) else 0.0) + vol_r
            candidates.append((score, "SELL", r, m, fr, vol_r))

        if fp > 90.0 and r.get('flip_candles', 999) <= 2:
            reversals.append(f"{tkr} (Pressure: {fp:.0f}%, {r['flip_countdown_str']}, {r['flip_price_str']})")

    if not candidates:
        return {
            'has_trade': False,
            'conclusion': f"अभी कोई Short/Long Squeeze सेटअप नहीं है — कोई ट्रेड न लें (BTC 6h: {btc_6h:+.2f}%)",
            'setup_row': None,
            'reversals': reversals
        }

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, side, best_r, best_m, best_fr, best_vol = candidates[0]
    tkr = best_r['ticker']
    base_coin = tkr.split('-')[0]
    ep = float(best_r['live_price'] if best_r['live_price'] > 0 else best_r['entry_price'])
    sl_pct = min(float(best_r['sl_pct']), 2.50)
    fmt_fn = lambda v: f"${v:,.4f}" if v < 10 else f"${v:,.2f}"

    if side == "BUY":
        ce_strike = float(best_r['ce_sell_strike'])
        sl_price = ep * (1.0 - sl_pct / 100.0)
        min_rr_tp = ep * (1.0 + (sl_pct * 2.5) / 100.0)
        tp_price = max(ce_strike * 0.998, min_rr_tp)
        tp_label = f"{fmt_fn(tp_price)} (CE: {fmt_fn(ce_strike)})"
        dir_label = "BUY (तेज़ी — Short Squeeze)"
        opt_type = "Call (CE)"
        tag = "🔥 MASTER BUY" if (has_fr_data and best_fr < 0.0) else "✅ VALID BUY"
    else:
        pe_strike = float(best_r['pe_sell_strike'])
        sl_price = ep * (1.0 + sl_pct / 100.0)
        min_rr_tp = ep * (1.0 - (sl_pct * 2.5) / 100.0)
        tp_price = min(pe_strike * 1.002, min_rr_tp)
        tp_label = f"{fmt_fn(tp_price)} (PE: {fmt_fn(pe_strike)})"
        dir_label = "SELL (मंदी — Long Squeeze)"
        opt_type = "Put (PE)"
        tag = "🔥 MASTER SELL" if (has_fr_data and best_fr >= 0.015) else "✅ VALID SELL"

    risk_per_unit_inr = abs(ep - sl_price) * usdt_inr
    if base_coin in ["BTC", "ETH", "SOL"]:
        if float(best_r['opt_zero_rate']) >= 85.0:
            instrument = f"3-Day Expiry Option Spread (85%+ Zero Rate) / ATM {opt_type} Buy"
        else:
            instrument = f"3-Day Expiry ATM / 1-Step OTM {opt_type} Option Buy"
        qty_display = "₹450 प्रीमियम रिस्क के अनुसार लॉट चुनें (फीस सहित कुल SL ≤ ₹500)"
    else:
        instrument = "CoinDCX Futures (अधिकतम 5x Leverage)"
        raw_qty = (net_sl_inr / risk_per_unit_inr) if risk_per_unit_inr > 0 else 0.0
        max_leveraged_qty = (capital_inr * 5.0) / (ep * usdt_inr)
        final_qty = min(raw_qty, max_leveraged_qty)
        qty_display = f"{final_qty:.2f} {base_coin} (₹450 नेट रिस्क + फीस ≤ ₹500)"

    setup_row = {
        'कॉइन': f"{tkr} [{tag}]",
        'दिशा': dir_label,
        'स्ट्राइक / लेवरेज': instrument,
        'एंट्री भाव': fmt_fn(ep),
        'सटीक मात्रा (Qty)': qty_display,
        '₹500 सख्त Stop-Loss': f"{fmt_fn(sl_price)} ({sl_pct:.2f}%)",
        'Take Profit (Strike / 1:2.5 RR)': tp_label
    }
    return {
        'has_trade': True,
        'conclusion': f"{tkr} [{side}] मास्टर शॉट शर्तें पूरी कर रहा है (Alpha: {best_m['alpha']:+.2f}%, 6h: {best_m['m6']:+.2f}%, Vol: {best_vol:.2f}x, Funding: {best_fr:+.4f}%, Flip: {best_r['prev_flip_pressure_pct']}%→{best_r['flip_pressure_pct']}%)",
        'setup_row': setup_row,
        'reversals': reversals
    }

def analyze_96_candle_blocks(block_len=96, expiry_choice="Today 1:30 PM IST", sample_matches=15):
    future_len, exp_label, rem_str = get_coindcx_expiry_candles(expiry_choice)
    usdt_inr = get_live_usdt_inr()
    funding_map = get_live_funding_map()
    raw = yf.download(tickers=TARGET_COINS, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    results, close_dict = list(), dict()
    for ticker in TARGET_COINS:
        try:
            if ticker not in raw.columns.get_level_values(0):
                continue
            df = raw[ticker][['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            df[['Open', 'High', 'Low', 'Close']] = df[['Open', 'High', 'Low', 'Close']].ffill()
            df['Volume'] = df['Volume'].fillna(0)
            df = df.dropna(subset=['Close'])
            if len(df) < (block_len + future_len + 200):
                continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
            close_dict[ticker] = df['Close']
            ohlc, vol = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values
            c_ohlc, c_vol, c_df = ohlc[-(block_len+1):-1], vol[-(block_len+1):-1], df.iloc[-(block_len+1):-1]
            c_vec = build_96_block_vectors(c_ohlc[np.newaxis, :, :], c_vol[np.newaxis, :])[0]
            h_lim = len(ohlc) - (block_len + future_len + 2)
            hist_vecs = build_96_block_vectors(
                sliding_window_view(ohlc[:h_lim+block_len], (block_len, 4))[:, 0, :, :],
                sliding_window_view(vol[:h_lim+block_len], block_len)
            )
            dists = np.linalg.norm(hist_vecs - c_vec, axis=1)
            top_o, top_d = list(), list()
            for s_i in np.argsort(dists):
                if all(abs(int(s_i) - ch) >= 24 for ch in top_o):
                    top_o.append(int(s_i))
                    top_d.append(s_i)
                if len(top_o) == sample_matches:
                    break
            if len(top_o) < sample_matches:
                continue
            ev = evaluate_block_future(ohlc, df.index, top_o, block_len, future_len, is_gold=("XAUT" in ticker))
            flip_info = compute_flip_countdown(ohlc, hist_vecs, c_ohlc, c_vol, ev['is_buy'], ev['avg_up_24h'], ev['avg_dn_24h'], block_len, future_len, sample_matches)
            prev_ohlc, prev_vol = ohlc[-(block_len+5):-5], vol[-(block_len+5):-5]
            prev_fp = compute_prev_pressure(ohlc, hist_vecs, prev_ohlc, prev_vol, ev['is_buy'], block_len, future_len, sample_matches)
            bo, bd, ep = top_o[0], top_d[0], float(c_ohlc[-1, 3])
            disp_name = "TON-USD" if ticker == "TON11419-USD" else ticker
            results.append({
                'ticker': disp_name,
                'raw_ticker': ticker,
                'live_price': float(ohlc[-1, 3]),
                'entry_price': ep,
                'ce_sell_strike': ep * (1 + ev['ce_sell_pct']/100.0),
                'pe_sell_strike': ep * (1 - ev['pe_sell_pct']/100.0),
                'similarity': max(0.0, (1.0 - (float(dists[bd])/18.0)) * 100.0),
                'vol_ratio': float(np.mean(c_vol[-24:]) / max(np.mean(c_vol[:72]), 1e-8)),
                'curr_start': c_df.index[0].strftime('%d %b %Y %H:%M'),
                'curr_end': c_df.index[-1].strftime('%d %b %Y %H:%M'),
                'hist_start': df.index[bo].strftime('%d %b %Y %H:%M'),
                'hist_end': df.index[bo+block_len-1].strftime('%d %b %Y %H:%M'),
                'curr_df': c_df,
                'hist_df': df.iloc[bo:bo+block_len+future_len],
                'prev_flip_pressure_pct': prev_fp,
                **ev,
                **flip_info
            })
        except Exception:
            continue
    rel_analysis = compute_relative_reaction(close_dict)
    chakravyuh_v4 = evaluate_chakravyuh_v4(results, rel_analysis, funding_map, usdt_inr=usdt_inr)
    return results, rel_analysis, {'exp_label': exp_label, 'rem_str': rem_str, 'future_len': future_len, 'chakravyuh_v4': chakravyuh_v4}

