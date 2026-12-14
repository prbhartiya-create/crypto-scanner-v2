import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from scanner_engine import run_scanner

st.set_page_config(page_title="Pure 5-Candle Crypto Scanner", page_icon="📊", layout="wide")
st.title("📊 प्योर 5-कैंडल क्रिप्टो पैटर्न स्कैनर (No Indicators)")
st.caption("15-मिनट चार्ट | 60-दिन डेटा | Average Price Scaling & Value-Adjusted Volume")

st.sidebar.header("⚙️ स्कैनर सेटिंग्स")
pattern_length = st.sidebar.number_input("पैटर्न कैंडल्स", 3, 10, 5)
future_candles = st.sidebar.number_input("आगे की जांच कैंडल्स", 12, 96, 48)
sample_matches = st.sidebar.number_input("ऐतिहासिक मैच संख्या", 5, 20, 10)
rr_ratio = st.sidebar.number_input("रिस्क-रिवॉर्ड रेशियो (1 : X)", 1.0, 5.0, 2.5, 0.5)
required_win_rate = st.sidebar.slider("न्यूनतम सफलता दर (%)", 50, 90, 60, 5)
min_range_pct = st.sidebar.number_input("न्यूनतम रेंज हलचल (%)", 0.10, 2.00, 0.30, 0.05)
min_vol_ratio = st.sidebar.number_input("न्यूनतम वॉल्यूम अनुपात", 0.50, 3.00, 0.85, 0.05)

def fmt_p(val):
    dec = 8 if val < 0.01 else (4 if val < 10 else 2)
    return f"${val:.{dec}f}"

@st.cache_data(ttl=600, show_spinner=False)
def cached_scan(pl, fc, sm, rr, wr, mr, mv):
    return run_scanner(pl, fc, sm, rr, wr, mr, mv)

if st.button("🔄 नया स्कैन चलाएं (Refresh Data)", type="primary"):
    st.cache_data.clear()

with st.spinner("⏳ क्रिप्टो पेयर्स का 60-दिन (15m) डेटा स्कैन हो रहा है..."):
    all_passed = cached_scan(pattern_length, future_candles, sample_matches, rr_ratio, required_win_rate, min_range_pct, min_vol_ratio)

if all_passed:
    st.success(f"✅ कुल {len(all_passed)} हाई-प्रोबेबिलिटी कॉइन्स ({required_win_rate}%+ सफलता दर) पास हुए!")
    names = [f"{c['ticker']} ({'BUY' if c['is_buy_zone'] else 'SELL'} | {c['win_rate']:.0f}% Win)" for c in all_passed]
    b = all_passed[names.index(st.selectbox("🔍 विवरण और चार्ट देखने के लिए कॉइन चुनें:", names))]
    cp, lp = b["pattern_close"], b["live_price"]
    side_lbl = "BUY (LONG)" if b["is_buy_zone"] else "SELL (SHORT)"
    sl_p = cp * (1 - b["sl_pct"] / 100.0) if b["is_buy_zone"] else cp * (1 + b["sl_pct"] / 100.0)
    tp_p = cp * (1 + b["target_pct"] / 100.0) if b["is_buy_zone"] else cp * (1 - b["target_pct"] / 100.0)

    st.subheader(f"🏆 {b['ticker']} — {side_lbl}")
    st.write(f"**वर्तमान {pattern_length}-कैंडल अवधि (IST):** `{b['curr_start']}` से `{b['curr_end']}` | **#1 मैच अवधि:** `{b['hist_start']}` से `{b['hist_end']}`")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("सफलता दर", f"{b['win_rate']:.0f}% ({b['real_wins']}/{b['sample_count']})")
    m2.metric("पैटर्न सटीकता", f"{b['exactness']:.2f}%")
    m3.metric("Price-Adj Vol Ratio", f"{b['adj_vol_ratio']:.2f}x")
    m4.metric("सामान्य वॉल्यूम अनुपात", f"{b['vol_ratio']:.2f}x")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Limit Entry (Close)", fmt_p(cp))
    p2.metric("लाइव भाव (Live)", fmt_p(lp))
    p3.metric(f"Fixed SL ({b['sl_pct']:.2f}%)", fmt_p(sl_p))
    p4.metric(f"1:{rr_ratio} Target ({b['target_pct']:.2f}%)", fmt_p(tp_p))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        f1, a1 = plt.subplots(figsize=(8, 4.5))
        mpf.plot(b["current_df"], type="candle", style="charles", ax=a1, warn_too_much_data=1000)
        a1.set_title(f"{b['ticker']} - वर्तमान {pattern_length} कैंडल्स (15m IST)")
        st.pyplot(f1)
    with c2:
        f2, a2 = plt.subplots(figsize=(8, 4.5))
        mpf.plot(b["hist_df"], type="candle", style="charles", ax=a2, warn_too_much_data=1000)
        a2.axvline(x=pattern_length - 0.5, color="blue", linestyle="--", linewidth=1.5, label="Entry Point")
        a2.set_title(f"{b['ticker']} - #1 मैच ({b['exactness']:.2f}%) + अगली {future_candles} कैंडल्स")
        a2.legend()
        st.pyplot(f2)

    st.subheader(f"📋 पिछले {b['sample_count']} ऐतिहासिक मैचों का असली परिणाम")
    st.dataframe(pd.DataFrame(b["matches_info"]), use_container_width=True, hide_index=True)

    if len(all_passed) > 1:
        st.subheader("📌 सभी पास हुए कॉइन्स की सूची")
        rows = []
        for it in all_passed:
            stxt = "BUY" if it["is_buy_zone"] else "SELL"
            sl_i = it["pattern_close"] * (1 - it["sl_pct"] / 100.0) if it["is_buy_zone"] else it["pattern_close"] * (1 + it["sl_pct"] / 100.0)
            tp_i = it["pattern_close"] * (1 + it["target_pct"] / 100.0) if it["is_buy_zone"] else it["pattern_close"] * (1 - it["target_pct"] / 100.0)
            rows.append({
                "कॉइन": it["ticker"], "दिशा": stxt, "विन-रेट": f"{it['win_rate']:.0f}%",
                "सटीकता": f"{it['exactness']:.2f}%", "Price-Adj Vol": f"{it['adj_vol_ratio']:.2f}x",
                "Limit Entry": fmt_p(it["pattern_close"]), "Fixed SL": fmt_p(sl_i), f"1:{rr_ratio} Target": fmt_p(tp_i)
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.warning(f"❌ वर्तमान में {required_win_rate}%+ सफलता दर पास करने वाला कोई कॉइन नहीं मिला। थोड़ी देर बाद 'नया स्कैन चलाएं' दबाएं।")
