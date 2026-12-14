import streamlit as st
import matplotlib.pyplot as plt
import mplfinance as mpf
from scanner_engine import run_crypto_scan

st.set_page_config(page_title="Crypto 5-Candle Scanner", layout="wide")

st.title("📊 Crypto 5-Candle Pure Pattern Scanner (15m IST)")
st.caption("Yahoo Finance Missing/Flat Data Filter Active • Fixed SL (No Trail) • 1:2.5 Risk-Reward")

def fmt_p(val):
    dec = 8 if val < 0.01 else (4 if val < 10 else 2)
    return f"${val:.{dec}f}"

if st.button("🚀 नया स्कैन चलाएं (Run Scan)", type="primary", use_container_width=True):
    with st.spinner("100 क्रिप्टो पेयर्स का डेटा डाउनलोड और स्कैन हो रहा है (15-20 सेकंड)..."):
        passed_coins = run_crypto_scan(
            pattern_length=5,
            future_candles=48,
            sample_matches=10,
            min_range_pct=0.30,
            min_vol_ratio=0.85,
            rr_ratio=2.5,
            required_win_rate=60.0
        )

    if passed_coins:
        b = passed_coins[0]
        cp, lp = b['pattern_close'], b['live_price']
        
        if b['is_buy_zone']:
            better_side = "BUY (LONG) 🟢"
            sl_price = cp * (1 - b['sl_pct'] / 100.0)
            rr_target_price = cp * (1 + b['target_pct'] / 100.0)
        else:
            better_side = "SELL (SHORT) 🔴"
            sl_price = cp * (1 + b['sl_pct'] / 100.0)
            rr_target_price = cp * (1 - b['target_pct'] / 100.0)

        st.success(f"🏆 सर्वश्रेष्ठ सेटअप: **{b['ticker']}** | सटीकता: **{b['exactness']:.2f}%** | वॉल्यूम: **{b['vol_ratio']:.2f}x**")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ट्रेड दिशा (Action)", better_side, f"Win Rate: {b['win_rate']:.0f}% ({b['real_wins']}/10)")
        col2.metric("पैटर्न क्लोज़ (Limit Entry)", fmt_p(cp), f"Live: {fmt_p(lp)}")
        col3.metric("फिक्स्ड SL (No Trail)", fmt_p(sl_price), f"-{b['sl_pct']:.2f}% Risk", delta_color="inverse")
        col4.metric("1:2.5 टारगेट (Target)", fmt_p(rr_target_price), f"+{b['target_pct']:.2f}% Target")

        st.info(f"📅 **वर्तमान 5-कैंडल अवधि (IST):** {b['curr_start']} से {b['curr_end']}  \n🔎 **नंबर 1 मैच अवधि (IST):** {b['hist_start']} से {b['hist_end']}")

        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        mpf.plot(b['current_df'], type='candle', style='charles', ax=axes[0], warn_too_much_data=1000)
        axes[0].set_title(f"{b['ticker']} - Current 5 Candles (15m IST)")

        mpf.plot(b['hist_df'], type='candle', style='charles', ax=axes[1], warn_too_much_data=1000)
        axes[1].axvline(x=4.5, color='blue', linestyle='--', linewidth=1.5, label='Entry Point')
        axes[1].set_title(f"{b['ticker']} - #1 Match ({b['exactness']:.2f}%) + Next 48 Candles")
        axes[1].legend()
        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("📋 पिछले 10 ऐतिहासिक मैचों का असली परिणाम (48 कैंडल्स के भीतर)")
        for m in b['matches_info']:
            icon = "✅" if m['outcome'] == "TP Hit" else "❌"
            st.write(f"{icon} **मैच #{m['rank']}** | {m['start']} से {m['end']} | परिणाम: **{m['outcome']}**")

        if len(passed_coins) > 1:
            st.divider()
            st.subheader("📌 अन्य पास हुए कॉइन्स (60%+ सफलता दर)")
            for item in passed_coins[1:]:
                s_txt = "BUY" if item['is_buy_zone'] else "SELL"
                sl_p = item['pattern_close'] * (1 - item['sl_pct']/100) if item['is_buy_zone'] else item['pattern_close'] * (1 + item['sl_pct']/100)
                tp_p = item['pattern_close'] * (1 + item['target_pct']/100) if item['is_buy_zone'] else item['pattern_close'] * (1 - item['target_pct']/100)
                st.write(f"• **{item['ticker']}** | {s_txt} | Win: **{item['win_rate']:.0f}%** | Exact: **{item['exactness']:.1f}%** | Entry: `{fmt_p(item['pattern_close'])}` | SL: `{fmt_p(sl_p)}` | TP: `{fmt_p(tp_p)}`")
    else:
        st.warning("❌ वर्तमान में 60%+ सफलता दर और साफ डेटा पास करने वाला कोई कॉइन नहीं मिला। थोड़ी देर बाद दोबारा स्कैन करें।")
