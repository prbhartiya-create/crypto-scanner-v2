import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import warnings
warnings.filterwarnings('ignore')

CRYPTO_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "TRX-USD", "AVAX-USD", "DOT-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD", "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD", "INJ-USD", "RNDR-USD", "IMX10603-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "THETA-USD", "SUI20947-USD", "SEI-USD", "TIA22861-USD", "FTM-USD", "EGLD-USD", "AXS-USD",
    "GALA-USD", "SAND-USD", "MANA-USD", "CHZ-USD", "CRV-USD", "SNX-USD", "RUNE-USD", "DYDX-USD", "ENS-USD", "FLOW-USD",
    "KAVA-USD", "ZIL-USD", "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD", "SUSHI-USD", "KNC-USD", "COMP5692-USD",
    "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD", "ENJ-USD", "STORJ-USD", "ANKR-USD", "BAT-USD", "ICX-USD",
    "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "XTZ-USD", "EOS-USD", "WAVES-USD", "OMG-USD", "RVN-USD", "SC-USD",
    "IOST-USD", "CELR-USD", "COTI-USD", "LRC-USD", "YFI-USD", "BAL-USD", "ZEN-USD", "1INCH-USD", "MINA-USD",
    "HOT2682-USD", "DENT-USD", "WIN-USD", "BTT-USD", "CKB-USD", "ONE-USD", "TFUEL-USD", "STX4847-USD", "KAS-USD", "FET-USD"
]

def build_price_vol_vectors(windows_ohlc, windows_vol, curr_avg_price):
    w_avg = np.where(np.mean(windows_ohlc, axis=(1, 2), keepdims=True) == 0, 1e-8, np.mean(windows_ohlc, axis=(1, 2), keepdims=True))
    scaled = windows_ohlc * (curr_avg_price / w_avg)
    w_min, w_max = scaled.min(axis=(1, 2), keepdims=True), scaled.max(axis=(1, 2), keepdims=True)
    norm_ohlc = (scaled - w_min) / np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    norm_body = (norm_ohlc[:, :, 3] - norm_ohlc[:, :, 0]) * 1.5
    candle_color = np.sign(scaled[:, :, 3] - scaled[:, :, 0]) * 0.4
    adj_vol = windows_vol * (w_avg[:, :, 0] / max(curr_avg_price, 1e-8))
    v_max = np.where(np.max(adj_vol, axis=1, keepdims=True) == 0, 1e-8, np.max(adj_vol, axis=1, keepdims=True))
    norm_vol = (adj_vol / v_max) * 0.8
    return np.hstack([norm_ohlc.reshape(windows_ohlc.shape[0], -1), norm_body, candle_color, norm_vol]), adj_vol

def check_real_trade_outcome(fut_ohlc, entry_p, is_buy, sl_pct, target_pct):
    sl_p = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
    tp_p = entry_p * (1 + target_pct / 100.0) if is_buy else entry_p * (1 - target_pct / 100.0)
    for c in fut_ohlc:
        if (is_buy and c[2] <= sl_p) or (not is_buy and c[1] >= sl_p):
            return False, "SL Hit"
        if (is_buy and c[1] >= tp_p) or (not is_buy and c[2] <= tp_p):
            return True, "TP Hit"
    return False, "Time Out"

def run_crypto_scan(pattern_length=5, future_candles=48, sample_matches=10, min_range_pct=0.30, min_vol_ratio=1.10, rr_ratio=2.5, required_win_rate=60.0):
    raw_data = yf.download(tickers=CRYPTO_PAIRS, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
    all_passed = []
    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0): continue
            df = raw_data[ticker].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
            if len(df) < 250: continue
            df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
            ohlc, vol = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values
            live_p = float(ohlc[-1, 3])
            c_ohlc, c_vol, c_df = ohlc[-(pattern_length + 1):-1], vol[-(pattern_length + 1):-1], df.iloc[-(pattern_length + 1):-1]
            
            # 1. मिसिंग/फ्लैट डेटा फ़िल्टर
            if np.any((c_ohlc[:, 1] - c_ohlc[:, 2]) <= 0) or np.any(c_vol <= 0): continue
            if (c_df.index[-1] - c_df.index[0]).total_seconds() / 60.0 > (pattern_length - 1) * 15: continue
            
            # 2. मज़बूत वॉल्यूम फ़िल्टर (औसत से 1.10x अधिक + आखिरी 2 कैंडल्स में बढ़ता वॉल्यूम)
            vol_ratio = float(np.mean(c_vol) / max(np.mean(vol[-100:-1]), 1e-8))
            if vol_ratio < min_vol_ratio: continue
            if np.mean(c_vol[-2:]) <= np.mean(c_vol[:3]): continue
            
            c_high, c_low, c_close = float(np.max(c_ohlc[:, 1])), float(np.min(c_ohlc[:, 2])), float(c_ohlc[-1, 3])
            range_pct = ((c_high - c_low) / max(c_low, 1e-8)) * 100.0
            if range_pct < min_range_pct or np.sum(np.abs(c_ohlc[:, 3] - c_ohlc[:, 0])) == 0: continue
            
            # 3. 5-घंटे का ट्रेंड और क्लोजिंग मज़बूती
            trend_5hr_pct = ((c_close - float(ohlc[-21, 0])) / max(float(ohlc[-21, 0]), 1e-8)) * 100.0
            last_c_range = max(float(c_ohlc[-1, 1] - c_ohlc[-1, 2]), 1e-8)
            close_pos = (c_close - float(c_ohlc[-1, 2])) / last_c_range
            
            curr_avg = float(np.mean(c_ohlc))
            curr_vec = build_price_vol_vectors(c_ohlc[np.newaxis, :, :], c_vol[np.newaxis, :], curr_avg)[0][0]
            h_limit = len(ohlc) - (pattern_length + future_candles + 5)
            if h_limit < sample_matches * pattern_length: continue
            all_w_ohlc = sliding_window_view(ohlc[:h_limit + pattern_length], window_shape=(pattern_length, 4))[:, 0, :, :]
            all_w_vol = sliding_window_view(vol[:h_limit + pattern_length], window_shape=pattern_length)
            h_highs, h_lows = np.max(all_w_ohlc[:, :, 1], axis=1), np.min(all_w_ohlc[:, :, 2], axis=1)
            h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
            valid_mask = (h_ranges >= min_range_pct) & np.all((all_w_ohlc[:, :, 1] - all_w_ohlc[:, :, 2]) > 0, axis=1) & np.all(all_w_vol > 0, axis=1)
            if np.sum(valid_mask) < sample_matches: continue
            valid_map = np.where(valid_mask)[0]
            h_vecs, h_adj_vols = build_price_vol_vectors(all_w_ohlc[valid_mask], all_w_vol[valid_mask], curr_avg)
            dists = np.linalg.norm(h_vecs - curr_vec, axis=1)
            top_idx, top_sub = [], []
            for sub in np.argsort(dists):
                orig = int(valid_map[sub])
                if all(abs(orig - ch) >= pattern_length for ch in top_idx):
                    top_idx.append(orig)
                    top_sub.append(sub)
                if len(top_idx) == sample_matches: break
            if len(top_idx) < sample_matches: continue
            
            # 4. सटीकता फ़िल्टर (कम से कम 80% सटीकता)
            best_i, best_s = top_idx[0], top_sub[0]
            exact_pct = max(0.0, (1.0 - (float(dists[best_s]) / 6.5)) * 100.0)
            if exact_pct < 80.0: continue
            
            sl_pct = max(0.50, min(range_pct * 0.65, 1.50))
            target_pct = sl_pct * rr_ratio
            b_wins, s_wins, b_info, s_info = 0, 0, [], []
            for r, idx in enumerate(top_idx):
                m_close = float(ohlc[idx + pattern_length - 1, 3])
                fut = ohlc[idx + pattern_length : idx + pattern_length + future_candles]
                bw, bt = check_real_trade_outcome(fut, m_close, True, sl_pct, target_pct)
                sw, st_txt = check_real_trade_outcome(fut, m_close, False, sl_pct, target_pct)
                if bw: b_wins += 1
                if sw: s_wins += 1
                ts, te = df.index[idx].strftime('%d %b %Y %H:%M'), df.index[idx + pattern_length - 1].strftime('%d %b %Y %H:%M')
                b_info.append({'rank': r + 1, 'start': ts, 'end': te, 'outcome': bt})
                s_info.append({'rank': r + 1, 'start': ts, 'end': te, 'outcome': st_txt})
            b_wr, s_wr = (b_wins / sample_matches) * 100.0, (s_wins / sample_matches) * 100.0
            is_buy = b_wr >= s_wr
            win_rate, real_wins, m_info = (b_wr, b_wins, b_info) if is_buy else (s_wr, s_wins, s_info)
            if win_rate < required_win_rate: continue
            
            if is_buy and (trend_5hr_pct < 0 or close_pos < 0.45): continue
            if not is_buy and (trend_5hr_pct > 0 or close_pos > 0.55): continue
            
            adj_ratio = float(np.mean(c_vol) / max(float(np.mean(h_adj_vols[best_s])), 1e-8))
            all_passed.append({
                'ticker': ticker, 'score': (win_rate * 2.0) + exact_pct + (vol_ratio * 8.0),
                'current_df': c_df, 'hist_df': df.iloc[best_i : best_i + pattern_length + future_candles],
                'exactness': exact_pct, 'vol_ratio': vol_ratio, 'adj_vol_ratio': adj_ratio, 'is_buy_zone': is_buy,
                'curr_start': c_df.index[0].strftime('%d %b %Y %H:%M'), 'curr_end': c_df.index[-1].strftime('%d %b %Y %H:%M'),
                'hist_start': df.index[best_i].strftime('%d %b %Y %H:%M'), 'hist_end': df.index[best_i + pattern_length - 1].strftime('%d %b %Y %H:%M'),
                'pattern_close': c_close, 'live_price': live_p, 'sl_pct': sl_pct, 'target_pct': target_pct,
                'real_wins': real_wins, 'win_rate': win_rate, 'sample_count': sample_matches, 'matches_info': m_info
            })
        except Exception: continue
    all_passed.sort(key=lambda x: x['score'], reverse=True)
    return all_passed
