import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mplfinance as mpf
from numpy.lib.stride_tricks import sliding_window_view
import warnings

warnings.filterwarnings('ignore')
st.set_page_config(page_title="Crypto Pro ATR Scanner", layout="wide")
st.title("🚀 क्रिप्टो प्रो ATR मोमेंटम स्कैनर (15m)")
st.caption("1.5x ATR Fixed SL (Max 1.5%) | 60%+ सफलता दर | 50-EMA + RSI | 1:2.5 RR")

def fmt_p(val):
    dec = 8 if val < 0.01 else (4 if val < 10 else 2)
    return f"${val:.{dec}f}"

def norm_win(w):
    w_min, w_max = w.min(axis=(1, 2), keepdims=True), w.max(axis=(1, 2), keepdims=True)
    denom = np.where((w_max - w_min) == 0, 1e-8, (w_max - w_min))
    n_ohlc = (w - w_min) / denom
    n_body = (n_ohlc[:, :, 3] - n_ohlc[:, :, 0]) * 1.5
    c_col = np.sign(w[:, :, 3] - w[:, :, 0]) * 0.4
    return np.hstack([n_ohlc.reshape(w.shape[0], -1), n_body, c_col])

def check_trade(fut, entry_p, is_buy, sl_pct, tp_pct):
    sl_p = entry_p * (1 - sl_pct / 100.0) if is_buy else entry_p * (1 + sl_pct / 100.0)
    tp_p = entry_p * (1 + tp_pct / 100.0) if is_buy else entry_p * (1 - tp_pct / 100.0)
    for c in fut:
        if (is_buy and c[2] <= sl_p) or (not is_buy and c[1] >= sl_p):
            return False, "SL Hit"
        if (is_buy and c[1] >= tp_p) or (not is_buy and c[2] <= tp_p):
            return True, "TP Hit"
    return False, "Time Out"

if st.button("🔍 प्रो ATR स्कैन चलाएं (Run Pro Scan)", type="primary", use_container_width=True):
    pairs = [
        "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "AVAX-USD", "TRX-USD", "DOT-USD",
        "LINK-USD", "TON11419-USD", "SHIB-USD", "LTC-USD", "BCH-USD", "NEAR-USD", "UNI7083-USD", "APT21794-USD", "ICP-USD", "ETC-USD",
        "XLM-USD", "HBAR-USD", "ATOM-USD", "FIL-USD", "VET-USD", "ARB11841-USD", "OP-USD", "INJ-USD", "IMX10603-USD", "RENDER-USD",
        "GRT6719-USD", "AAVE-USD", "ALGO-USD", "S-USD", "THETA-USD", "SUI20947-USD", "SEI-USD", "TIA-USD", "FET-USD", "PEPE24478-USD",
        "GALA-USD", "SAND-USD", "MANA-USD", "AXS-USD", "CHZ-USD", "CRV-USD", "SNX-USD", "COMP5692-USD", "MKR-USD", "LDO-USD",
        "RUNE-USD", "DYDX-USD", "ENS-USD", "EGLD-USD", "FLOW-USD", "KAVA-USD", "ZIL-USD", "BAT-USD", "1INCH-USD", "ANKR-USD",
        "ROSE-USD", "CELO-USD", "SKL-USD", "UMA-USD", "BAND-USD", "SUSHI-USD", "KNC-USD", "CTSI-USD", "SPELL-USD", "ILV-USD",
        "QTUM-USD", "GLM-USD", "KSM-USD", "ONT-USD", "ZRX-USD", "ENJ-USD", "STORJ-USD", "ICX-USD", "OMG-USD", "SC-USD",
        "ZEC-USD", "DASH-USD", "NEO-USD", "IOTA-USD", "XTZ-USD", "EOS-USD", "WAVES-USD", "RVN-USD", "DGB-USD", "HOT2682-USD",
        "IOST-USD", "CELR-USD", "COTI-USD", "LRC-USD", "YFI-USD", "BAL-USD", "ZEN-USD", "ONE3945-USD", "HNT-USD", "MINA-USD"
    ]
    p_len, fut_len, samples, min_rng, min_vol, rr, req_wr = 6, 48, 10, 0.35, 1.00, 2.5, 60.0

    with st.spinner("100 कॉइन्स पर 14-ATR SL, 50-EMA और 60%+ Win-Rate फ़िल्टर चल रहा है..."):
        raw = yf.download(tickers=pairs, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
        passed = []

        for t in pairs:
            try:
                if t not in raw.columns.get_level_values(0): continue
                df = raw[t].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
                if len(df) < 250: continue
                df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')

                # 50-EMA, 14-RSI और 14-ATR गणना
                df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
                delta = df['Close'].diff()
                gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                df['RSI'] = 100 - (100 / (1 + (gain / np.where(loss == 0, 1e-8, loss))))

                prev_close = df['Close'].shift(1)
                tr = pd.concat([df['High'] - df['Low'], (df['High'] - prev_close).abs(), (df['Low'] - prev_close).abs()], axis=1).max(axis=1)
                df['ATR14'] = tr.ewm(alpha=1/14, adjust=False).mean()

                ohlc, vols = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values
                ema_vals, rsi_vals, atr_vals = df['EMA50'].values, df['RSI'].values, df['ATR14'].values
                live_p = float(ohlc[-1, 3])
                curr_ohlc, curr_df = ohlc[-(p_len + 1):-1], df.iloc[-(p_len + 1):-1]

                # 1. वॉल्यूम फ़िल्टर (>= 1.0x)
                vol_r = np.mean(vols[-(p_len + 1):-1]) / np.mean(vols[-(p_len + 21):-(p_len + 1)])
                if vol_r < min_vol: continue

                # 2. रेंज और फ्लैट फ़िल्टर
                c_h, c_l, c_o, c_c = float(np.max(curr_ohlc[:, 1])), float(np.min(curr_ohlc[:, 2])), float(curr_ohlc[0, 0]), float(curr_ohlc[-1, 3])
                rng = ((c_h - c_l) / c_l) * 100.0
                if rng < min_rng or np.sum(np.abs(curr_ohlc[:, 3] - curr_ohlc[:, 0]) < (c_l * 0.0005)) > 2: continue

                # 3. मोमेंटम + 50-EMA ट्रेंड + RSI सुरक्षित ज़ोन फ़िल्टर
                c_ema, c_rsi, c_atr = float(ema_vals[-2]), float(rsi_vals[-2]), float(atr_vals[-2])
                pos = (c_c - c_l) / (c_h - c_l)
                if pos >= 0.60 and (c_c - c_o) > 0 and c_c > c_ema and (35 <= c_rsi <= 74):
                    is_buy = True
                elif pos <= 0.40 and (c_c - c_o) < 0 and c_c < c_ema and (26 <= c_rsi <= 65):
                    is_buy = False
                else:
                    continue

                c_vec = norm_win(curr_ohlc[np.newaxis, :, :])[0]
                h_lim = len(ohlc) - (p_len + fut_len + 10)
                wins = sliding_window_view(ohlc[:h_lim + p_len], window_shape=(p_len, 4))[:, 0, :, :]
                h_ema = ema_vals[p_len - 1 : h_lim + p_len]
                h_h, h_l, h_o, h_c = np.max(wins[:, :, 1], axis=1), np.min(wins[:, :, 2], axis=1), wins[:, 0, 0], wins[:, -1, 3]
                h_rng = ((h_h - h_l) / np.where(h_l == 0, 1e-8, h_l)) * 100.0
                h_pos = (h_c - h_l) / np.where((h_h - h_l) == 0, 1e-8, (h_h - h_l))

                mask = (h_rng >= min_rng) & (h_pos >= 0.60) & ((h_c - h_o) > 0) & (h_c > h_ema) if is_buy else (h_rng >= min_rng) & (h_pos <= 0.40) & ((h_c - h_o) < 0) & (h_c < h_ema)
                if np.sum(mask) < samples: continue

                v_map = np.where(mask)[0]
                dists = np.linalg.norm(norm_win(wins[mask]) - c_vec, axis=1)
                s_idx = np.argsort(dists)
                top_idx = []
                for si in s_idx:
                    oi = int(v_map[si])
                    if all(abs(oi - ch) >= p_len for ch in top_idx): top_idx.append(oi)
                    if len(top_idx) == samples: break
                if len(top_idx) < samples: continue

                # 4. 1.5x ATR आधारित Fixed SL (न्यूनतम 0.50%, अधिकतम 1.50%)
                atr_pct = ((c_atr * 1.5) / c_c) * 100.0
                sl_pct = max(0.50, min(atr_pct, 1.50))
                tp_pct = sl_pct * rr

                r_wins, m_info = 0, []
                for rk, ix in enumerate(top_idx):
                    ok, st_txt = check_trade(ohlc[ix + p_len : ix + p_len + fut_len], float(ohlc[ix + p_len - 1, 3]), is_buy, sl_pct, tp_pct)
                    if ok: r_wins += 1
                    m_info.append({'Rank': rk + 1, 'Start (IST)': df.index[ix].strftime('%d %b %Y %H:%M'), 'End (IST)': df.index[ix + p_len - 1].strftime('%d %b %Y %H:%M'), 'Result': f"✅ {st_txt}" if ok else f"❌ {st_txt}"})

                wr = (r_wins / samples) * 100.0
                if wr < req_wr: continue
                exact = max(0.0, (1.0 - (float(dists[s_idx[0]]) / np.sqrt(p_len * 4 + p_len * 2.89))) * 100.0)
                passed.append({'t': t, 'sc': (wr * 2.0) + exact + (vol_r * 5.0), 'cdf': curr_df, 'hdf': df.iloc[top_idx[0] : top_idx[0] + p_len + fut_len], 'ex': exact, 'vr': vol_r, 'rsi': c_rsi, 'buy': is_buy, 'cs': curr_df.index[0].strftime('%d %b %H:%M'), 'ce': curr_df.index[-1].strftime('%d %b %H:%M'), 'hs': df.index[top_idx[0]].strftime('%d %b %H:%M'), 'he': df.index[top_idx[0] + p_len - 1].strftime('%d %b %H:%M'), 'cp': c_c, 'lp': live_p, 'sl': sl_pct, 'tp': tp_pct, 'rw': r_wins, 'wr': wr, 'mi': m_info})
            except Exception: continue

    if passed:
        passed.sort(key=lambda x: x['sc'], reverse=True)
        st.success(f"✅ कुल {len(passed)} हाई-प्रोबेबिलिटी कॉइन्स (ATR SL + 60%+ Win Rate) पास हुए!")
        b = passed[0]
        cp, lp = b['cp'], b['lp']
        side = "🟢 BUY (LONG)" if b['buy'] else "🔴 SELL (SHORT)"
        sl_p = cp * (1 - b['sl'] / 100.0) if b['buy'] else cp * (1 + b['sl'] / 100.0)
        tp_p = cp * (1 + b['tp'] / 100.0) if b['buy'] else cp * (1 - b['tp'] / 100.0)

        st.subheader(f"🏆 सर्वश्रेष्ठ सेटअप: {b['t']} ({side})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Limit Entry", fmt_p(cp))
        c2.metric("Live Price", fmt_p(lp))
        c3.metric("ATR Fixed SL", fmt_p(sl_p), f"-{b['sl']:.2f}%", delta_color="inverse")
        c4.metric("1:2.5 Target", fmt_p(tp_p), f"+{b['tp']:.2f}%")
        st.info(f"**सफलता दर:** {b['wr']:.0f}% ({b['rw']}/10) | **सटीकता:** {b['ex']:.1f}% | **वॉल्यूम:** {b['vr']:.2f}x | **RSI:** {b['rsi']:.1f} | **वर्तमान:** {b['cs']} - {b['ce']}")

        fig, ax = plt.subplots(1, 2, figsize=(16, 5))
        mpf.plot(b['cdf'], type='candle', style='charles', ax=ax[0], warn_too_much_data=1000)
        ax[0].set_title(f"{b['t']} - Current 6 Candles (15m)")
        mpf.plot(b['hdf'], type='candle', style='charles', ax=ax[1], warn_too_much_data=1000)
        ax[1].axvline(x=p_len - 0.5, color='blue', linestyle='--')
        ax[1].set_title(f"{b['t']} - #1 Match ({b['ex']:.1f}%) + Next {fut_len} Candles")
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("📋 पिछले 10 ऐतिहासिक मैचों का परिणाम")
