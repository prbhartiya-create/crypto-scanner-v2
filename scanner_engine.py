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
    v_mean = np.where(np.mean(windows_vol, axis=1, keepdims=True) == 0, 1e-8, np.mean(windows_vol, axis=1, keepdims=True))
    rel_vol = np.clip(windows_vol / v_mean, 0.0, 5.0)
    vol_adj_price = norm_body * rel_vol * 1.5
    tp = (norm_ohlc[:, :, 1] + norm_ohlc[:, :, 2] + norm_ohlc[:, :, 3]) / 3.0
    cum_v = np.where(np.cumsum(rel_vol, axis=1) == 0, 1e-8, np.cumsum(rel_vol, axis=1))
    vwap_diff = (norm_ohlc[:, :, 3] - (np.cumsum(tp * rel_vol, axis=1) / cum_v)) * 1.2
    return np.hstack([norm_ohlc[:, :, 3], vol_adj_price, vwap_diff])

def evaluate_block_future(ohlc_values, df_index, top_orig_indices, block_len, future_len, is_gold=False):
    chrono = sorted(top_orig_indices)
    train_idx, oos_set = chrono[:10], set(chrono[10:])
    up_moves = [max(0.0, ((np.max(ohlc_values[i+block_len:i+block_len+future_len, 1]) - ohlc_values[i+block_len-1, 3]) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    dn_moves = [max(0.0, ((ohlc_values[i+block_len-1, 3] - np.min(ohlc_values[i+block_len:i+block_len+future_len, 2])) / ohlc_values[i+block_len-1, 3]) * 100.0) for i in train_idx]
    avg_up, avg_dn = float(np.mean(up_moves)), float(np.mean(dn_moves))
    is_buy = avg_up >= avg_dn
    min_sl, max_sl = (0.45, 2.00) if is_gold else (0.80, 3.50)
    adv_arr, fav_arr = (dn_moves, up_moves) if is_buy else (up_moves, dn_moves)
    sl_pct = max(min_sl, min(float(np.percentile(adv_arr, 75)) * 1.05, max_sl))
    target_pct = max(sl_pct * 1.35, min(float(np.percentile(fav_arr, 40)) * 0.90, sl_pct * 2.50))
    total_wins, oos_wins, win_candles, matches_info = 0, 0, list(), list()
    for rank, o_idx in enumerate(top_orig_indices):
        ep = float(ohlc_values[o_idx + block_len - 1, 3])
        fut = ohlc_values[o_idx + block_len : o_idx + block_len + future_len]
        sl_p = ep * (1 - sl_pct/100.0) if is_buy else ep * (1 + sl_pct/100.0)
        tp_p = ep * (1 + target_pct/100.0) if is_buy else ep * (1 - target_pct/100.0)
        is_win, out_txt, c_taken = False, "Time Out (24h)", future_len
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
        matches_info.append({'Rank': f"#{rank+1:02d}", 'Sample': "OOS (New 5)" if o_idx in oos_set else "Train (Old 10)", 'Block End (IST)': df_index[o_idx+block_len-1].strftime('%d %b %H:%M'), 'Result': f"{'WIN' if is_win else 'LOSS'} - {out_txt}", 'Time': f"{c_taken}c ({(c_taken*15)//60}h {(c_taken*15)%60}m)", 'Max Fav': f"+{max(0.0, m_fav):.2f}%", 'Max Adv': f"-{max(0.0, m_adv):.2f}%", '24h Net Move': f"{((float(fut[-1, 3])-ep)/ep)*100.0:+.2f}%"})
    return {'is_buy': is_buy, 'direction': "BUY (Bullish Next 24h)" if is_buy else "SELL (Bearish Next 24h)", 'overall_wr': (total_wins/len(top_orig_indices))*100.0, 'oos_wr': (oos_wins/len(oos_set))*100.0, 'total_wins': total_wins, 'oos_wins': oos_wins, 'sl_pct': sl_pct, 'target_pct': target_pct, 'actual_rr': target_pct/sl_pct, 'avg_win_c': int(round(np.mean(win_candles))) if win_candles else 0, 'avg_up_24h': avg_up, 'avg_dn_24h': avg_dn, 'matches_info': matches_info}

def compute_relative_reaction(close_dict):
    df = pd.DataFrame(close_dict).dropna()
    if len(df) < 97: return None
    last_96 = df.iloc[-97:-1]
    r24 = ((last_96.iloc[-1] - last_96.iloc[0]) / last_96.iloc[0]) * 100.0
    r6 = ((last_96.iloc[-1] - last_96.iloc[-25]) / last_96.iloc[-25]) * 100.0
    corr = last_96.pct_change().dropna().corr()
    b24, x24, e24, s24 = float(r24.get('BTC-USD', 0)), float(r24.get('XAUT-USD', 0)), float(r24.get('ETH-USD', 0)), float(r24.get('SOL-USD', 0))
    regime = "RISK-ON (SOL/ETH Leading)" if (b24 > 0.5 and (e24 > b24 or s24 > b24) and x24 <= 0.5) else ("RISK-OFF (Money Moving to Gold/XAUT)" if (b24 < -0.5 and x24 > 0.2) else ("BTC DOMINANCE (Altcoins Lagging)" if (b24 > 0.5 and e24 < b24 and s24 < b24) else "MIXED / CONSOLIDATION"))
    rows = list()
    for c in TARGET_COINS:
        if c not in r24: continue
        vs_b, cb = float(r24[c]) - b24, float(corr.loc[c, 'BTC-USD']) if 'BTC-USD' in corr else 0.0
        role = "Anchor (Benchmark)" if c == "BTC-USD" else (("Safe-Haven Hedge" if cb < 0 else "Moving With Crypto") if c == "XAUT-USD" else ("Outperformer (Leader)" if vs_b > 0.5 else ("Underperformer (Lagging)" if vs_b < -0.5 else "In-Line with BTC")))
        rows.append({'Asset': c, '24h Move (96c)': f"{float(r24[c]):+.2f}%", 'Last 6h Move (24c)': f"{float(r6[c]):+.2f}%", 'Vs BTC (Alpha)': f"{vs_b:+.2f}%", 'Vs Gold (XAUT)': f"{float(r24[c])-x24:+.2f}%", 'BTC Sync (Corr)': f"{cb:+.2f}", 'Gold Sync (Corr)': f"{float(corr.loc[c, 'XAUT-USD']) if 'XAUT-USD' in corr else 0.0:+.2f}", 'Relative Role': role})
    return {'regime': regime, 'table': rows, 'corr_matrix': corr.round(2)}

def analyze_96_candle_blocks(block_len=96, future_len=96, sample_matches=15):
    raw = yf.download(tickers=TARGET_COINS, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    results, close_dict = list(), dict()
    for ticker in TARGET_COINS:
        try:
            if ticker not in raw.columns.get_level_values(0): continue
            df = raw[ticker].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
            if len(df) < (block_len + future_len + 200): continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
            close_dict[ticker] = df['Close']
            ohlc, vol = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values
            c_ohlc, c_vol, c_df = ohlc[-(block_len+1):-1], vol[-(block_len+1):-1], df.iloc[-(block_len+1):-1]
            c_vec = build_96_block_vectors(c_ohlc[np.newaxis, :, :], c_vol[np.newaxis, :])[0]
            h_lim = len(ohlc) - (block_len + future_len + 2)
            h_vecs = build_96_block_vectors(sliding_window_view(ohlc[:h_lim+block_len], (block_len, 4))[:, 0, :, :], sliding_window_view(vol[:h_lim+block_len], block_len))
            dists = np.linalg.norm(h_vecs - c_vec, axis=1)
            top_o, top_d = list(), list()
            for s_i in np.argsort(dists):
                if all(abs(int(s_i) - ch) >= 24 for ch in top_o):
                    top_o.append(int(s_i))
                    top_d.append(s_i)
                if len(top_o) == sample_matches: break
            if len(top_o) < sample_matches: continue
            ev = evaluate_block_future(ohlc, df.index, top_o, block_len, future_len, is_gold=("XAUT" in ticker))
            bo, bd = top_o[0], top_d[0]
            results.append({'ticker': ticker, 'live_price': float(ohlc[-1, 3]), 'entry_price': float(c_ohlc[-1, 3]), 'similarity': max(0.0, (1.0 - (float(dists[bd])/18.0))*100.0), 'vol_ratio': float(np.mean(c_vol[-24:])/max(np.mean(c_vol[:72]), 1e-8)), 'curr_start': c_df.index[0].strftime('%d %b %Y %H:%M'), 'curr_end': c_df.index[-1].strftime('%d %b %Y %H:%M'), 'hist_start': df.index[bo].strftime('%d %b %Y %H:%M'), 'hist_end': df.index[bo+block_len-1].strftime('%d %b %Y %H:%M'), 'curr_df': c_df, 'hist_df': df.iloc[bo:bo+block_len+future_len], **ev})
        except Exception: continue
    return results, compute_relative_reaction(close_dict)
