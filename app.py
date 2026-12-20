import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from datetime import datetime
from scanner_engine import analyze_96_candle_blocks

st.set_page_config(page_title="CoinDCX Option Selling & 96c Analyzer (Top 20)", layout="wide")
st.title("Top 20 Coins — CoinDCX 1:30 PM Expiry & Option Selling Analyzer")

def fmt_p(val):
    return f"${val:,.4f}" if val < 10 else f"${val:,.2f}"

expiry_choice = st.radio(
    "Select CoinDCX Option Expiry Target (1:30 PM IST):",
    ["Today 1:30 PM IST", "Tomorrow 1:30 PM IST"],
    horizontal=True
)

if st.button("Analyze Last 96 Candles & CoinDCX Expiry Strikes (20 Coins)", type="primary", use_container_width=True):
    with st.spinner("Top 20 कॉइन्स के 60 दिनों के 15m डेटा और Flip Countdown का विश्लेषण हो रहा है..."):
        res_list, rel_analysis, exp_info = analyze_96_candle_blocks(block_len=96, expiry_choice=expiry_choice, sample_matches=15)
        st.session_state['block96_res'] = res_list
        st.session_state['block96_rel'] = rel_analysis
        st.session_state['block96_exp'] = exp_info
        st.session_state['block96_time'] = datetime.now().strftime("%Y-%m-%d %H:%M IST")

res_list = st.session_state.get('block96_res', None)
rel_analysis = st.session_state.get('block96_rel', None)
exp_info = st.session_state.get('block96_exp', None)
scan_time = st.session_state.get('block96_time', "")

if res_list is not None and exp_info is not None:
    st.success(f"Target Expiry: **{exp_info['exp_label']}** | Time Remaining: **{exp_info['rem_str']}** | Updated: {scan_time}")

    cv4 = exp_info.get('chakravyuh_v4', None)
    if cv4 is not None:
        st.markdown("---")
        st.header("🎯 चक्रव्यूह मोड v4 (Short Squeeze + Liquidity Hunt | ₹14,000 Strict Rules)")
        if not cv4['has_trade']:
            st.error(f"### 1. एकमात्र निष्कर्ष: {cv4['conclusion']}")
            st.write("**2. सीधा ट्रेड सेटअप तालिका:** अभी चारों शर्तें पूरी न होने के कारण कोई ट्रेड सक्रिय नहीं है।")
        else:
            st.success(f"### 1. एकमात्र निष्कर्ष: {cv4['conclusion']}")
            st.write("**2. सीधा ट्रेड सेटअप तालिका:**")
            st.dataframe(pd.DataFrame([cv4['setup_row']]), use_container_width=True, hide_index=True)

        warn_msg = "**3. रिस्क चेतावनी:** एक समय में केवल 1 ट्रेड लें, एवरेजिंग सख्त मना है, +2% मुनाफा दिखते ही SL को एंट्री भाव पर लाएं, और कुल नुकसान ₹1,000 से ऊपर न जाने दें।"
        if cv4.get('reversals'):
            warn_msg += "\n\n⚠️ **रिवर्सल वॉच (Flip Pressure > 90% व 15–30m Countdown — केवल Instant Flip Price टूटने पर देखें):** " + " | ".join(cv4['reversals'])
        st.warning(warn_msg)
        st.markdown("---")

    if rel_analysis is not None:
        st.subheader(f"Cross-Asset Relative Reaction (Top {len(rel_analysis['table'])} Coins)")
        st.info(f"Market Regime: {rel_analysis['regime']}")
        c_rel1, c_rel2 = st.columns([2.2, 1])
        c_rel1.dataframe(pd.DataFrame(rel_analysis['table']), use_container_width=True, hide_index=True, height=740)
        c_rel2.dataframe(rel_analysis['corr_matrix'], use_container_width=True)

    if len(res_list) > 0:
        opt_rows, fut_rows = list(), list()
        for r in res_list:
            ep = r['entry_price']
            sl_p = ep * (1 - r['sl_pct']/100) if r['is_buy'] else ep * (1 + r['sl_pct']/100)
            tp_p = ep * (1 + r['target_pct']/100) if r['is_buy'] else ep * (1 - r['target_pct']/100)
            opt_rows.append({
                'Coin': r['ticker'],
                'Status': r['action_badge'],
                'Best Option Play': r['best_opt_play'],
                'Sell Call (CE) Above': f"{fmt_p(r['ce_sell_strike'])} (+{r['ce_sell_pct']:.2f}%)",
                'Sell Put (PE) Below': f"{fmt_p(r['pe_sell_strike'])} (-{r['pe_sell_pct']:.2f}%)",
                'Zero Expiry Rate': f"{r['opt_zero_rate']:.0f}%",
                'OOS (New 5)': f"{r['oos_wins']}/5 ({r['oos_wr']:.0f}%)"
            })
            fut_rows.append({
                'Coin': r['ticker'],
                'Status': r['action_badge'],
                'Forecast to Expiry': r['direction'],
                'Flip Countdown': r['flip_countdown_str'],
                'Instant Flip Price': r['flip_price_str'],
                'Flip Pressure': f"{r['flip_pressure_pct']}%",
                'OOS (5)': f"{r['oos_wins']}/5 ({r['oos_wr']:.0f}%)",
                'Total (15)': f"{r['overall_wr']:.0f}% ({r['total_wins']}/15)",
                'Entry': fmt_p(ep),
                'Safe SL': f"{fmt_p(sl_p)} ({r['sl_pct']:.2f}%)",
                'Fast TP': f"{fmt_p(tp_p)} ({r['target_pct']:.2f}%)",
                'R:R': f"1:{r['actual_rr']:.2f}"
            })
        st.subheader(f"CoinDCX Option Selling Strikes (Expiring: {exp_info['exp_label']})")
        st.dataframe(pd.DataFrame(opt_rows), use_container_width=True, hide_index=True, height=740)
        st.subheader(f"Futures / Directional Forecast & Flip Radar (Next {exp_info['future_len']} Candles)")
        st.dataframe(pd.DataFrame(fut_rows), use_container_width=True, hide_index=True, height=740)

        tab_coins = [r for r in res_list if "AVOID" not in r['action_badge']] or res_list[:6]
        tabs = st.tabs([f"{r['action_badge']} | {r['ticker']}" for r in tab_coins])
        for tab, b in zip(tabs, tab_coins):
            with tab:
                ep, lp = b['entry_price'], b['live_price']
                sl_price = ep * (1 - b['sl_pct']/100.0) if b['is_buy'] else ep * (1 + b['sl_pct']/100.0)
                tp_price = ep * (1 + b['target_pct']/100.0) if b['is_buy'] else ep * (1 - b['target_pct']/100.0)
                st.write(f"**Current 96c:** {b['curr_start']} to {b['curr_end']} | **Best Match:** {b['hist_start']} to {b['hist_end']}")
                st.info(f"🔄 **Flip Radar:** {b['flip_countdown_str']}  |  🎯 **{b['flip_price_str']}**  |  📊 **Flip Pressure:** {b['flip_pressure_pct']}%")
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Status & OOS", b['action_badge'], f"OOS: {b['oos_wins']}/5 | Tot: {b['overall_wr']:.0f}%")
                c2.metric("Entry / Live", fmt_p(ep), f"Live: {fmt_p(lp)}")
                c3.metric("Sell Call (CE)", fmt_p(b['ce_sell_strike']), f"+{b['ce_sell_pct']:.2f}% OTM")
                c4.metric("Sell Put (PE)", fmt_p(b['pe_sell_strike']), f"-{b['pe_sell_pct']:.2f}% OTM")
                c5.metric("Futures SL / TP", f"SL {fmt_p(sl_price)}", f"TP {fmt_p(tp_price)}")

                fig, axes = plt.subplots(2, 2, figsize=(16, 7), gridspec_kw={'height_ratios': [3, 1]})
                mpf.plot(b['curr_df'], type='candle', volume=axes[1, 0], style='charles', ax=axes[0, 0], warn_too_much_data=200)
                axes[0, 0].set_title(f"{b['ticker']} - Last 96 Candles")
                mpf.plot(b['hist_df'], type='candle', volume=axes[1, 1], style='charles', ax=axes[0, 1], warn_too_much_data=200)
                axes[0, 1].axvline(x=95.5, color='blue', linestyle='--', linewidth=1.8)
                axes[0, 1].set_title(f"{b['ticker']} - #1 Match ({b['similarity']:.1f}%) + Next {exp_info['future_len']}c")
                plt.tight_layout()
                st.pyplot(fig)
                st.dataframe(pd.DataFrame(b['matches_info']), use_container_width=True, hide_index=True)
