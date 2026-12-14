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
CRYPTO_PAIRS = list(dict.fromkeys(CRYPTO_PAIRS))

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

def run_crypto_scan(
    pattern_length=5,
    future_candles=48,
    sample_matches=10,
    min_range_pct=0.30,
    min_vol_ratio=0.85,
    rr_ratio=2.5,
    required_win_rate=60.0
):
    raw_data = yf.download(
        tickers=CRYPTO_PAIRS,
        period="60d",
        interval="15m",
        group_by='ticker',
        threads=True,
        progress=False,
        auto_adjust=True
    )
    
    all_passed_coins = []
    
    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            
            df = raw_data[ticker].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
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
            current_vol = vol_values[-(pattern_length + 1):-1]
            current_df = df.iloc[-(pattern_length + 1):-1]
            
            candle_ranges = current_ohlc[:, 1] - current_ohlc[:, 2]
            if np.any(candle_ranges <= 0) or np.any(current_vol <= 0):
                continue
                
            time_diff_mins = (current_df.index[-1] - current_df.index[0]).total_seconds() / 60.0
            if time_diff_mins > (pattern_length - 1) * 15:
                continue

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
                
            all_ohlc_windows = sliding_window_view(ohlc_values[:hist_limit + pattern_length], window_shape=(pattern_length, 4))[:, 0, :, :]
            all_vol_windows = sliding_window_view(vol_values[:hist_limit + pattern_length], window_shape=pattern_length)
            
            h_highs = np.max(all_ohlc_windows[:, :, 1], axis=1)
            h_lows = np.min(all_ohlc_windows[:, :, 2], axis=1)
            h_ranges = ((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0
            
            no_flat_candles = np.all((all_ohlc_windows[:, :, 1] - all_ohlc_windows[:, :, 2]) > 0, axis=1)
            no_zero_vol = np.all(all_vol_windows > 0, axis=1)
            
            valid_mask = (h_ranges >= min_range_pct) & no_flat_candles & no_zero_vol
            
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
            
            buy_wins, sell_wins = 0, 0
            buy_info, sell_info = [], []
            
            for rank, idx in enumerate(top_indices):
                m_close = float(ohlc_values[idx + pattern_length - 1, 3])
                fut = ohlc_values[idx + pattern_length : idx + pattern_length + future_candles]
                
                b_win, b_txt = check_real_trade_outcome(fut, m_close, True, sl_pct, target_pct)
                s_win, s_txt = check_real_trade_outcome(fut, m_close, False, sl_pct, target_pct)
                
                if b_win: buy_wins += 1
                if s_win: sell_wins += 1
                
                t_start = df.index[idx].strftime('%d %b %Y %H:%M')
                t_end = df.index[idx + pattern_length - 1].strftime('%d %b %Y %H:%M')
                buy_info.append({'rank': rank + 1, 'start': t_start, 'end': t_end, 'outcome': b_txt})
                sell_info.append({'rank': rank + 1, 'start': t_start, 'end': t_end, 'outcome': s_txt})
                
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
            exactness_pct = max(0.0, (1.0 - (float(distances[best_sub]) / 6.5)) * 100.0)
            
            match1_adj_vol_mean = float(np.mean(hist_adj_vols[best_sub]))
            adj_vol_match_ratio = float(np.mean(current_vol) / max(match1_adj_vol_mean, 1e-8))
            
            combined_score = (win_rate * 2.0) + exactness_pct + (vol_ratio * 5.0)
            
            all_passed_coins.append({
                'ticker': ticker,
                'score': combined_score,
