import yfinance as yf
import pandas as pd
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings("ignore")

CRYPTO_PAIRS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "TRX-USD", "AVAX-USD", "DOT-USD",
    "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD", "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
    "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD", "MKR-USD", "INJ-USD", "IMX10603-USD",
    "GRT6719-USD", "AAVE-USD", "ALGO-USD", "THETA-USD", "SUI20947-USD", "SEI-USD", "TIA22861-USD", "RENDER-USD", "FET-USD", "STX4847-USD",
    "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD", "CRV-USD", "SNX-USD", "COMP5692-USD", "1INCH-USD", "BAT-USD",
    "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD", "KAVA-USD", "ZIL-USD", "MINA-USD", "CAKE-USD", "XTZ-USD",
    "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD", "SUSHI-USD", "KNC-USD", "ANKR-USD", "AUDIO-USD", "ICX-USD",
    "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD", "ENJ-USD", "STORJ-USD", "SC-USD", "RVN-USD", "HOT2682-USD",
    "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "EOS-USD", "WAVES-USD", "OMG-USD", "ZEN-USD", "IOST-USD", "CELR-USD",
    "COTI-USD", "LRC-USD", "YFI-USD", "BAL-USD", "DGB-USD", "ONE3945-USD", "SYS-USD", "LSK-USD", "ARDR-USD"
]

def build_vectors(w_ohlc, w_vol, curr_avg):
    w_avg = np.where(np.mean(w_ohlc, axis=(1, 2), keepdims=True) == 0, 1e-8, np.mean(w_ohlc, axis=(1, 2), keepdims=True))
    s_ohlc = w_ohlc * (curr_avg / w_avg)
    w_min, w_max = s_ohlc.min(axis=(1, 2), keepdims=True), s_ohlc.max(axis=(1, 2), keepdims=True)
    n_ohlc = (s_ohlc - w_min) / np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    n_body = (n_ohlc[:, :, 3] - n_ohlc[:, :, 0]) * 1.5
    c_col = np.sign(s_ohlc[:, :, 3] - s_ohlc[:, :, 0]) * 0.4
    adj_vol = w_vol * (w_avg[:, :, 0] / max(curr_avg, 1e-8))
    v_max = np.where(np.max(adj_vol, axis=1, keepdims=True) == 0, 1e-8, np.max(adj_vol, axis=1, keepdims=True))
    return np.hstack([n_ohlc.reshape(w_ohlc.shape[0], -1), n_body, c_col, (adj_vol / v_max) * 0.8]), adj_vol

def check_outcome(fut, entry_p, is_buy, sl_pct, tp_pct):
    sl_p = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
    tp_p = entry_p * (1 + tp_pct / 100.0) if is_buy else entry_p * (1 - tp_pct / 100.0)
    for c in fut:
        if (is_buy and c[2] <= sl_p) or (not is_buy and c[1] >= sl_p):
            return False, "SL Hit"
        if (is_buy and c[1] >= tp_p) or (not is_buy and c[2] <= tp_p):
            return True, "TP Hit"
    return False, "Time Out"

def run_scanner(pattern_length, future_candles, sample_matches, rr_ratio, required_win_rate, min_range_pct, min_vol_ratio):
    raw_data = yf.download(tickers=CRYPTO_PAIRS, period="60d", interval="15m", group_by="ticker", threads=True, progress=False, auto_adjust=True)
    passed = []
    for ticker in CRYPTO_PAIRS:
        try:
            if ticker not in raw_data.columns.get_level_values(0):
                continue
            df = raw_data[ticker].dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
            if len(df) < 250:
                continue
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata") if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
            ohlc, vol = df[["Open", "High", "Low", "Close"]].values, df["Volume"].values
            live_price = float(ohlc[-1, 3])
            curr_ohlc, curr_vol, curr_df = ohlc[-(pattern_length + 1):-1], vol[-(pattern_length + 1):-1], df.iloc[-(pattern_length + 1):-1]
            vol_ratio = float(np.mean(curr_vol) / max(np.mean(vol[-100:-1]), 1e-8))
            if vol_ratio < min_vol_ratio:
                continue
            c_high, c_low, c_close = float(np.max(curr_ohlc[:, 1])), float(np.min(curr_ohlc[:, 2])), float(curr_ohlc[-1, 3])
            range_pct = ((c_high - c_low) / max(c_low, 1e-8)) * 100.0
            if range_pct < min_range_pct or np.sum(np.abs(curr_ohlc[:, 3] - curr_ohlc[:, 0])) == 0:
                continue
            curr_avg = float(np.mean(curr_ohlc))
            curr_vec = build_vectors(curr_ohlc[np.newaxis, :, :], curr_vol[np.newaxis, :], curr_avg)[0][0]
            hist_limit = len(ohlc) - (pattern_length + future_candles + 5)
            if hist_limit < sample_matches * pattern_length:
                continue
            all_w_ohlc = sliding_window_view(ohlc[:hist_limit + pattern_length], window_shape=(pattern_length, 4))[:, 0, :, :]
            all_w_vol = sliding_window_view(vol[:hist_limit + pattern_length], window_shape=pattern_length)
            h_highs, h_lows = np.max(all_w_ohlc[:, :, 1], axis=1), np.min(all_w_ohlc[:, :, 2], axis=1)
            valid_mask = (((h_highs - h_lows) / np.where(h_lows == 0, 1e-8, h_lows)) * 100.0) >= min_range_pct
            if np.sum(valid_mask) < sample_matches:
                continue
            valid_map = np.where(valid_mask)[0]
            hist_vecs, hist_adj_vols = build_vectors(all_w_ohlc[valid_mask], all_w_vol[valid_mask], curr_avg)
            distances = np.linalg.norm(hist_vecs - curr_vec, axis=1)
            top_indices, top_sub = [], []
            for sub_idx in np.argsort(distances):
                orig_idx = int(valid_map[sub_idx])
                if all(abs(orig_idx - ch) >= pattern_length for ch in top_indices):
                    top_indices.append(orig_idx)
                    top_sub.append(int(sub_idx))
                if len(top_indices) == sample_matches:
                    break
            if len(top_indices) < sample_matches:
                continue
            sl_pct = max(0.50, min(range_pct * 0.65, 1.50))
            target_pct = sl_pct * rr_ratio
            b_wins, s_wins, b_info, s_info = 0, 0, [], []
            for rank, idx in enumerate(top_indices):
                m_close = float(ohlc[idx + pattern_length - 1, 3])
                fut = ohlc[idx + pattern_length : idx + pattern_length + future_candles]
                bw, bt = check_outcome(fut, m_close, True, sl_pct, target_pct)
                sw, stxt = check_outcome(fut, m_close, False, sl_pct, target_pct)
                b_wins += int(bw)
                s_wins += int(sw)
                ts, te = df.index[idx].strftime("%d %b %Y %H:%M"), df.index[idx + pattern_length - 1].strftime("%d %b %Y %H:%M")
                b_info.append({"मैच #": rank + 1, "शुरुआत (IST)": ts, "समाप्ति (IST)": te, "परिणाम": bt})
                s_info.append({"मैच #": rank + 1, "शुरुआत (IST)": ts, "समाप्ति (IST)": te, "परिणाम": stxt})
            b_wr, s_wr = (b_wins / sample_matches) * 100.0, (s_wins / sample_matches) * 100.0
            is_buy = b_wr >= s_wr
            win_rate = b_wr if is_buy else s_wr
            if win_rate < required_win_rate:
                continue
            best_idx, best_s = top_indices[0], top_sub[0]
            exactness = max(0.0, (1.0 - (float(distances[best_s]) / 6.5)) * 100.0)
            adj_v_ratio = float(np.mean(curr_vol) / max(float(np.mean(hist_adj_vols[best_s])), 1e-8))
            passed.append({
                "ticker": ticker, "score": (win_rate * 2.0) + exactness + (vol_ratio * 5.0),
                "current_df": curr_df, "hist_df": df.iloc[best_idx : best_idx + pattern_length + future_candles],
                "exactness": exactness, "vol_ratio": vol_ratio, "adj_vol_ratio": adj_v_ratio,
                "is_buy_zone": is_buy, "curr_start": curr_df.index[0].strftime("%d %b %Y %H:%M"),
                "curr_end": curr_df.index[-1].strftime("%d %b %Y %H:%M"),
                "hist_start": df.index[best_idx].strftime("%d %b %Y %H:%M"),
                "hist_end": df.index[best_idx + pattern_length - 1].strftime("%d %b %Y %H:%M"),
                "pattern_close": c_close, "live_price": live_price, "sl_pct": sl_pct, "target_pct": target_pct,
                "real_wins": b_wins if is_buy else s_wins, "win_rate": win_rate,
                "sample_count": sample_matches, "matches_info": b_info if is_buy else s_info
            })
        except Exception:
            continue
    passed.sort(key=lambda x: x["score"], reverse=True)
    return passed
