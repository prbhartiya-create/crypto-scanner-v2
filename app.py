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
st.caption("1.5x ATR Fixed SL | 60%+ सफलता दर | 50-EMA + RSI + Live Safety | 1:2.5 RR")

def fmt_p(v):
    return f"${v:.{8 if v < 0.01 else (4 if v < 10 else 2)}f}"

def norm_w(w):
    mn, mx = w.min(axis=(1, 2), keepdims=True), w.max(axis=(1, 2), keepdims=True)
    no = (w - mn) / np.where((mx - mn) == 0, 1e-8, (mx - mn))
    return np.hstack([no.reshape(w.shape[0], -1), (no[:, :, 3] - no[:, :, 0]) * 1.5, np.sign(w[:, :, 3] - w[:, :, 0]) * 0.4])

def chk_tr(fut, ep, buy, sl, tp):
    slp = ep * (1 - sl / 100.0) if buy else ep * (1 + sl / 100.0)
    tpp = ep * (1 + tp / 100.0) if buy else ep * (1 - tp / 100.0)
    for c in fut:
        if (buy and c[2] <= slp) or (not buy and c[1] >= slp): return False, "SL Hit"
        if (buy and c[1] >= tpp) or (not buy and c[2] <= tpp): return True, "TP Hit"
    return False, "Time Out"

if st.button("🔍 प्रो ATR स्कैन चलाएं (Run Pro Scan)", type="primary", use_container_width=True):
    pairs = ["BTC-USD","ETH-USD","SOL-USD","BNB-USD","XRP-USD","ADA-USD","DOGE-USD","AVAX-USD","TRX-USD","DOT-USD","LINK-USD","TON11419-USD","SHIB-USD","LTC-USD","BCH-USD","NEAR-USD","UNI7083-USD","APT21794-USD","ICP-USD","ETC-USD","XLM-USD","HBAR-USD","ATOM-USD","FIL-USD","VET-USD","ARB11841-USD","OP-USD","INJ-USD","IMX10603-USD","RENDER-USD","GRT6719-USD","AAVE-USD","ALGO-USD","S-USD","THETA-USD","SUI20947-USD","SEI-USD","TIA-USD","FET-USD","PEPE24478-USD","GALA-USD","SAND-USD","MANA-USD","AXS-USD","CHZ-USD","CRV-USD","SNX-USD","COMP5692-USD","MKR-USD","LDO-USD","RUNE-USD","DYDX-USD","ENS-USD","EGLD-USD","FLOW-USD","KAVA-USD","ZIL-USD","BAT-USD","1INCH-USD","ANKR-USD","ROSE-USD","CELO-USD","SKL-USD","UMA-USD","BAND-USD","SUSHI-USD","KNC-USD","CTSI-USD","SPELL-USD","ILV-USD","QTUM-USD","GLM-USD","KSM-USD","ONT-USD","ZRX-USD","ENJ-USD","STORJ-USD","ICX-USD","OMG-USD","SC-USD","ZEC-USD","DASH-USD","NEO-USD","IOTA-USD","XTZ-USD","EOS-USD","WAVES-USD","RVN-USD","DGB-USD","HOT2682-USD","IOST-USD","CELR-USD","COTI-USD","LRC-USD","YFI-USD","BAL-USD","ZEN-USD","ONE3945-USD","HNT-USD","MINA-USD"]
    with st.spinner("100 कॉइन्स का ताज़ा डेटा समानांतर डाउनलोड और स्कैन हो रहा है..."):
        raw = yf.download(tickers=pairs, period="60d", interval="15m", group_by='ticker', threads=True, progress=False, auto_adjust=True)
        passed, loaded = [], 0
        for t in pairs:
            try:
                if t not in raw.columns.get_level_values(0): continue
                df = raw[t].dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume']).copy()
                if len(df) < 250: continue
                loaded += 1
                df.index = df.index.tz_localize('UTC').tz_convert('Asia/Kolkata') if df.index.tz is None else df.index.tz_convert('Asia/Kolkata')
                df['EMA'] = df['Close'].ewm(span=50, adjust=False).mean()
                d = df['Close'].diff()
                g = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
                l = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
                df['RSI'] = 100 - (100 / (1 + (g / np.where(l == 0, 1e-8, l))))
                pc = df['Close'].shift(1)
                df['ATR'] = pd.concat([df['High'] - df['Low'], (df['High'] - pc).abs(), (df['Low'] - pc).abs()], axis=1).max(axis=1).ewm(alpha=1/14, adjust=False).mean()
                ohlc, vols, ema_v, rsi_v, atr_v = df[['Open', 'High', 'Low', 'Close']].values, df['Volume'].values, df['EMA'].values, df['RSI'].values, df['ATR'].values
                co, cdf, lp = ohlc[-7:-1], df.iloc[-7:-1], float(ohlc[-1, 3])
                vr = np.mean(vols[-7:-1]) / np.mean(vols[-27:-7])
                if vr < 0.85: continue
                ch, cl, c_o, cc = float(np.max(co[:, 1])), float(np.min(co[:, 2])), float(co[0, 0]), float(co[-1, 3])
                rng = ((ch - cl) / cl) * 100.0
                if rng < 0.30 or np.sum(np.abs(co[:, 3] - co[:, 0]) < (cl * 0.0005)) > 2: continue
                ce, cr, ca, pos = float(ema_v[-2]), float(rsi_v[-2]), float(atr_v[-2]), (cc - cl) / (ch - cl)
                if pos >= 0.60 and (cc - c_o) > 0 and cc > ce and (30 <= cr <= 75): buy = True
                elif pos <= 0.40 and (cc - c_o) < 0 and cc < ce and (25 <= cr <= 70): buy = False
                else: continue

                sl = max(0.60, min(((ca * 1.5) / cc) * 100.0, 1.50))
                # लाइव प्राइस सेफ्टी चेक: अगर लाइव भाव SL की तरफ 50% से ज्यादा जा चुका है तो छोड़ दें
                if buy and ((cc - lp) / cc * 100.0) > (sl * 0.5): continue
                if not buy and ((lp - cc) / cc * 100.0) > (sl * 0.5): continue

                cv = norm_w(co[np.newaxis, :, :])[0]
                hlim = len(ohlc) - 64
                wins = sliding_window_view(ohlc[:hlim + 6], window_shape=(6, 4))[:, 0, :, :]
                hh, hl, ho, hc = np.max(wins[:, :, 1], axis=1), np.min(wins[:, :, 2], axis=1), wins[:, 0, 0], wins[:, -1, 3]
                hrng = ((hh - hl) / np.where(hl == 0, 1e-8, hl)) * 100.0
                hpos = (hc - hl) / np.where((hh - hl) == 0, 1e-8, (hh - hl))
                mask = (hrng >= 0.30) & (hpos >= 0.60) & ((hc - ho) > 0) & (hc > ema_v[5:hlim + 6]) if buy else (hrng >= 0.30) & (hpos <= 0.40) & ((hc - ho) < 0) & (hc < ema_v[5:hlim + 6])
                if np.sum(mask) < 10: continue
                vmap = np.where(mask)[0]
                dists = np.linalg.norm(norm_w(wins[mask]) - cv, axis=1)
                sidx = np.argsort(dists)
                tidx = []
                for si in sidx:
                    oi = int(vmap[si])
                    if all(abs(oi - x) >= 6 for x in tidx): tidx.append(oi)
                    if len(tidx) == 10: break
                if len(tidx) < 10: continue

                tp = sl * 2.5
                rw, mi = 0, []
                for rk, ix in enumerate(tidx):
                    ok, stx = chk_tr(ohlc[ix + 6 : ix + 54], float(ohlc[ix + 5, 3]), buy, sl, tp)
                    if ok: rw += 1
                    mi.append({'Rank': rk + 1, 'Start (IST)': df.index[ix].strftime('%d %b %Y %H:%M'), 'End (IST)': df.index[ix + 5].strftime('%d %b %Y %H:%M'), 'Result': f"✅ {stx}" if ok else f"❌ {stx}"})
                wr = (rw / 10.0) * 100.0
                if wr < 60.0: continue
                ex = max(0.0, (1.0 - (float(dists[sidx[0]]) / 6.43)) * 100.0)
                passed.append({'t': t, 'sc': wr * 2 + ex + vr * 5, 'cdf': cdf, 'hdf': df.iloc[tidx[0] : tidx[0] + 54], 'ex': ex, 'vr': vr, 'rsi': cr, 'buy': buy, 'cs': cdf.index[0].strftime('%d %b %H:%M'), 'ce': cdf.index[-1].strftime('%d %b %H:%M'), 'cp': cc, 'lp': lp, 'sl': sl, 'tp': tp, 'rw': rw, 'wr': wr, 'mi': mi})
            except Exception: continue

    st.caption(f"📊 कुल लोड हुए कॉइन्स: {loaded}/100 | पास हुए कॉइन्स: {len(passed)}")
    if passed:
        passed.sort(key=lambda x: x['sc'], reverse=True)
        b = passed[0]
        slp = b['cp'] * (1 - b['sl'] / 100.0) if b['buy'] else b['cp'] * (1 + b['sl'] / 100.0)
        tpp = b['cp'] * (1 + b['tp'] / 100.0) if b['buy'] else b['cp'] * (1 - b['tp'] / 100.0)
        st.subheader(f"🏆 सर्वश्रेष्ठ: {b['t']} ({'🟢 BUY' if b['buy'] else '🔴 SELL'})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Limit Entry", fmt_p(b['cp']))
        c2.metric("Live Price", fmt_p(b['lp']))
        c3.metric("ATR Fixed SL", fmt_p(slp), f"-{b['sl']:.2f}%", delta_color="inverse")
        c4.metric("1:2.5 Target", fmt_p(tpp), f"+{b['tp']:.2f}%")
        st.info(f"सफलता: {b['wr']:.0f}% ({b['rw']}/10) | सटीकता: {b['ex']:.1f}% | वॉल्यूम: {b['vr']:.2f}x | RSI: {b['rsi']:.1f} | समय: {b['cs']} - {b['ce']}")
        fig, ax = plt.subplots(1, 2, figsize=(16, 5))
        mpf.plot(b['cdf'], type='candle', style='charles', ax=ax[0], warn_too_much_data=1000)
        mpf.plot(b['hdf'], type='candle', style='charles', ax=ax[1], warn_too_much_data=1000)
        ax[1].axvline(x=5.5, color='blue', linestyle='--')
        st.pyplot(fig)
        st.dataframe(pd.DataFrame(b['mi']), use_container_width=True, hide_index=True)
        if len(passed) > 1:
            st.subheader("📌 अन्य पास हुए कॉइन्स")
            st.dataframe(pd.DataFrame([{"कॉइन": i['t'], "दिशा": "BUY" if i['buy'] else "SELL", "सफलता": f"{i['wr']:.0f}% ({i['rw']}/10)", "SL%": f"{i['sl']:.2f}%", "Entry": fmt_p(i['cp']), "Live": fmt_p(i['lp']), "SL": fmt_p(i['cp']*(1-i['sl']/100) if i['buy'] else i['cp']*(1+i['sl']/100)), "Target": fmt_p(i['cp']*(1+i['tp']/100) if i['buy'] else i['cp']*(1-i['tp']/100))} for i in passed[1:]]), use_container_width=True, hide_index=True)
    else:
        st.warning("❌ अभी सुरक्षित एंट्री और 60%+ सफलता दर पास करने वाला कोई कॉइन नहीं मिला। थोड़ी देर बाद पुनः प्रयास करें।")
