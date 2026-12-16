import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')

TARGET_COINS = ["BTC-USD", "ETH-USD", "SOL-USD", "XAUT-USD"]

def build_96_block_vectors(windows_ohlc, windows_vol):
    w_min = windows_ohlc.min(axis=(1, 2), keepdims=True)
    w_max = windows_ohlc.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    norm_ohlc = (windows_ohlc - w_min) / denom
    norm_body = norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]
    v_mean = np.mean(windows_vol, axis=1, keepdims=True)
    v_mean = np.where(v_mean == 0, 1e-8, v_mean)
    rel_vol = np.clip(windows_vol / v_mean, 0.0, 5.0)
    vol_adj_price = norm_body * rel_vol * 1.5
    typical_price = (norm_ohlc[:, :, 1] + norm_ohlc[:, :, 2] + norm_ohlc[:, :, 3]) / 3.0
    cum_pv = np.cumsum(typical_price * rel_vol, axis=1)
    cum_v = np.cumsum(rel_vol, axis=1)
    cum_v = np.where(cum_v == 0, 1e-8, cum_v)
    vwap_line = cum_pv / cum_v
    vwap_diff = (norm_ohlc[:, :, 3] - vwap_line) * 1.2
    flat_close = norm_ohlc[:, :, 3]
    return np.hstack([flat_close, vol_adj_price, vwap_diff])

def evaluate_block_future(ohlc_values, df_index, top_orig_indices, block_len, future_len, is_gold=False):
    chrono_indices = sorted(top_orig_indices)
    train_indices = chrono_indices[:10]
    oos_indices = chrono_indices[10:]
    up_moves, down_moves = list(), list()
    for o_idx in train_indices:
        entry_p = float(ohlc_values[o_idx + block_len - 1, 3])
        fut = ohlc_values[o_idx + block_len : o_idx + block_len + future_len]
        up_moves.append(max(0.0, ((np.max(fut[:, 1]) - entry_p) / entry_p) * 100.0))
        down_moves.append(max(0.0, ((entry_p - np.min(fut[:, 2])) / entry_p) * 100.0))
    avg_up, avg_dn = float(np.mean(up_moves)), float(np.mean(down_moves))
    is_buy = avg_up >= avg_dn
    min_sl = 0.45 if is_gold else 0.80
    max_sl = 2.00 if is_gold else 3.50
    if is_buy:
        sl_pct = max(min_sl, min(float(np.percentile(down_moves, 75)) * 1.05, max_sl))
        target_pct = max(sl_pct * 1.35, min(float(np.percentile(up_moves, 40)) * 0.90, sl_pct * 2.50))
    else:
        sl_pct = max(min_sl, min(float(np.percentile(up_moves, 75)) * 1.05, max_sl))
        target_pct = max(sl_pct * 1.35, min(float(np.percentile(down_moves, 40)) * 0.90, sl_pct * 2.50))
    total_wins, oos_wins = 0, 0
    win_candles, matches_info = list(), list()
    oos_set = set(oos_indices)
    for rank, o_idx in enumerate(top_orig_indices):
        entry_p = float(ohlc_values[o_idx + block_len - 1, 3])
        fut = ohlc_values[o_idx + block_len : o_idx + block_len + future_len]
        sl_price = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
        tp_price = entry_p * (1 + target_pct / 100.0) if is_buy else entry_p * (1 - target_pct / 100.0)
        is_win, outcome_txt, c_taken = False, "Time Out (24h)", future_len
        for c_idx, candle in enumerate(fut, start=1):
            c_open, c_high, c_low, c_close = candle
            hit_sl = (is_buy and c_low <= sl_price) or (not is_buy and c_high >= sl_price)
            hit_tp = (is_buy and c_high >= tp_price) or (not is_buy and c_low <= tp_price)
            if hit_sl and hit_tp:
                is_bull = c_close >= c_open
                is_win = is_bull if is_buy else (not is_bull)
                outcome_txt = "TP Hit (Same-Candle)" if is_win else "SL Hit (Same-Candle)"
                c_taken = c_idx
                break
            elif hit_sl:
                is_win, outcome_txt, c_taken = False, "SL Hit", c_idx
                break
            elif hit_tp:
                is_win, outcome_txt, c_taken = True, "TP Hit", c_idx
                break
        is_oos = o_idx in oos_set
        if is_win:
            total_wins += 1
            win_candles.append(c_taken)
            if is_oos:
                oos_wins += 1
        max_fav = ((np.max(fut[:, 1]) - entry_p) / entry_p * 100.0) if is_buy else ((entry_p - np.min(fut[:, 2])) / entry_p * 100.0)
        max_adv = ((entry_p - np.min(fut[:, 2])) / entry_p * 100.0) if is_buy else ((np.max(fut[:, 1]) - entry_p) / entry_p * 100.0)
        end_24h = ((float(fut[-1, 3]) - entry_p) / entry_p) * 100.0
        mins = c_taken * 15
        matches_info.append({
            'Rank': f"#{rank + 1:02d}", 'Sample': "OOS (New 5)" if is_oos else "Train (Old 10)",
            'Block End (IST)': df_index[o_idx + block_len - 1].strftime('%d %b %H:%M'),
            'Result': f"WIN - {outcome_txt}" if is_win else f"LOSS - {outcome_txt}",
            'Time': f"{c_taken}c ({mins//60}h {mins%60}m)",
            'Max Fav': f"+{max(0.0, max_fav):.2f}%", 'Max Adv': f"-{max(0.0, max_adv):.2f}%",
            '24h Net Move': f"{end_24h:+.2f}%"
        })
    return {
        'is_buy': is_buy, 'direction': "BUY (Bullish Next 24h)" if is_buy else "SELL (Bearish Next 24h)",
        'overall_wr': (total_wins / len(top_orig_indices)) * 100.0,
        'oos_wr': (oos_wins / len(oos_indices)) * 100.0,
        'total_wins': total_wins, 'oos_wins': oos_wins,
        'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': target_pct / sl_pct,
        'avg_win_c': int(round(np.mean(win_candles))) if win_candles else 0,
        'avg_up_24h': avg_up, 'avg_dn_24h': avg_dn, 'matches_info': matches_info
    }

def compute_relative_reaction(close_series_dict):
    aligned_df = pd.DataFrame(close_series_dict).dropna()
    if len(aligned_df) < 97:
        return None
    last_96 = aligned_df.iloc[-97:-1]
    ret_24h = ((last_96.iloc[-1] - last_96.iloc[0]) / last_96.iloc[0]) * 100.0
    ret_6h = ((last_96.iloc[-1] - last_96.iloc[-25]) / last_96.iloc[-25]) * 100.0
    corr_matrix = last_96.pct_change().dropna().corr()
    btc_24, xaut_24 = float(ret_24h.get('BTC-USD', 0.0)), float(ret_24h.get('XAUT-USD', 0.0))
    eth_24, sol_24 = float(ret_24h.get('ETH-USD', 0.0)), float(ret_24h.get('SOL-USD', 0.0))
    if btc_24 > 0.5 and (eth_24 > btc_24 or sol_24 > btc_24) and xaut_24 <= 0.5:
        regime = "RISK-ON (Altcoin Rotation - SOL/ETH Leading)"
    elif btc_24 < -0.5 and xaut_24 > 0.2:
        regime = "RISK-OFF (Safe Haven Flight - Money Moving to Gold/XAUT)"
    elif btc_24 > 0.5 and eth_24 < btc_24 and sol_24 < btc_24:
        regime = "BTC DOMINANCE (BTC Strong, Altcoins Lagging)"
    else:
        regime = "MIXED / CONSOLIDATION (No Clear Dominance)"
    rel_rows = list()
    for coin in TARGET_COINS:
        if coin not in ret_24h:
            continue
        c24, c6 = float(ret_24h[coin]), float(ret_6h[coin])
        vs_btc, vs_gold = c24 - btc_24, c24 - xaut_24
        corr_btc = float(corr_matrix.loc[coin, 'BTC-USD']) if 'BTC-USD' in corr_matrix else 0.0
        corr_gold = float(corr_matrix.loc[coin, 'XAUT-USD']) if 'XAUT-USD' in corr_matrix else 0.0
        if coin == "BTC-USD":
            role = "Anchor (Benchmark)"
        elif coin == "XAUT-USD":
            role = "Safe-Haven Hedge" if corr_btc < 0 else "Moving With Crypto"
        else:
            role = "Outperformer (Leader)" if vs_btc > 0.5 else ("Underperformer (Lagging)" if vs_btc < -0.5 else "In-Line with BTC")
        rel_rows.append({
            'Asset': coin, '24h Move (96c)': f"{c24:+.2f}%", 'Last 6h Move (24c)': f"{c6:+.2f}%",
            'Vs BTC (Alpha)': f"{vs_btc:+.2f}%", 'Vs Gold (XAUT)': f"{vs_gold:+.2f}%",
            'BTC Sync (Corr)': f"{corr_btc:+.2f}", 'Gold Sync (Corr)': f"{corr_gold:+.2f}", 'Relative Role': role
        })
    return {'regime': regime, 'table': rel_rows, 'corr_matrix': corr_matrix.round(2)}

def analyze_96_candle_blocks(block_len=96, future_len=96, sample_matches=15):
    raw_data = yf.download(tickers=TARGET_COINS, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    results, close_series_dict = list(), dict()
    for ticker in TARGET_COINS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            df = raw_data[ticker].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
            if len(df) < (block_len + future_len + 200):
                continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
            close_series_dict[ticker] = df['Close']
            ohlc_values = df[['Open', 'High', 'Low', 'Close']].values
            vol_values = df['Volume'].values
            curr_block_ohlc = ohlc_values[-(block_len + 1):-1]
            curr_block_vol = vol_values[-(block_len + 1):-1]
            curr_block_df = df.iloc[-(block_len + 1):-1]
            curr_vec = build_96_block_vectors(curr_block_ohlc[np.newaxis, :, :], curr_block_vol[np.newaxis, :])[0]
            hist_limit = len(ohlc_values) - (block_len + future_len + 2)
            all_blocks_ohlc = sliding_window_view(ohlc_values[:hist_limit + block_len], (block_len, 4))[:, 0, :, :]
            all_blocks_vol = sliding_window_view(vol_values[:hist_limit + block_len], block_len)
            distances = np.linalg.norm(build_96_block_vectors(all_blocks_ohlc, all_blocks_vol) - curr_vec, axis=1)
            top_orig_indices, top_dist_indices = list(), list()
            for s_i in np.argsort(distances):
                idx = int(s_i)
                if all(abs(idx - chosen) >= 24 for chosen in top_orig_indices):
                    top_orig_indices.append(idx)
                    top_dist_indices.append(s_i)
                if len(top_orig_indices) == sample_matches:
                    break
            if len(top_orig_indices) < sample_matches:
                continue
            eval_res = evaluate_block_future(ohlc_values, df.index, top_orig_indices, block_len, future_len, is_gold=("XAUT" in ticker))
            best_o_idx, best_d_idx = top_orig_indices[0], top_dist_indices[0]
            results.append({
