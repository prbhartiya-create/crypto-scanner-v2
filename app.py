import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from datetime import datetime
from scanner_engine import analyze_96_candle_blocks

st.set_page_config(page_title="BTC / ETH / SOL / XAUT - 96 Candle & Relative Analyzer", layout="wide")
st.title("📊 BTC • ETH • SOL • XAUT — 96-Candle (24h) & Relative Reaction Analyzer")
st.caption("60 Days 15m Data • Volume-Adjusted Price • 10-Train / 5-OOS Validation • Cross-Asset Relative Reaction")

def fmt_p(val):
    return f"${val:,.2f}"

if st.button("🚀 Analyze Last 96 Candles & Relative Reaction", type="primary", use_container_width=True):
    with st.spinner("60 दिनों के 15m डेटा और चारों एसेट्स के आपसी तालमेल का विश्लेषण हो रहा है..."):
        res_list, rel_analysis = analyze_96_candle_blocks(block_len=96, future_len=96, sample_matches=15)
        st.session_state['block96_res'] = res_list
        st.session_state['block96_rel'] = rel_analysis
        st.session_state['block96_time'] = datetime.now().strftime("%Y-%m-%d %H:%M IST")

res_list = st.session_state.get('block96_res', None)
rel_analysis = st.session_state.get('block96_rel', None)
scan_time = st.session_state.get('block96_time', "")

if res_list is not None:
    st.caption(f"🕒 **Last Updated:** {scan_time} | **Analyzed Window:** Last 96 Closed Candles (24 Hours)")

    # 1. चारों का Relative Reaction (आपसी तालमेल) सेक्शन
    if rel_analysis is not None:
        st.subheader("🔄 Cross-Asset Relative Reaction (BTC • ETH • SOL • XAUT)")
        st.info(f"**Market Regime (24h Money Flow):** {rel_analysis['regime']}")
        col_rel1, col_rel2 = st.columns([2.2, 1])
        with col_rel1:
            st.dataframe(pd.DataFrame(rel_analysis['table']), use_container_width=True, hide_index=True)
        with col_rel2:
            st.caption("**96-Candle Return Correlation Matrix**")
            st.dataframe(rel_analysis['corr_matrix'], use_container_width=True)

    if len(res_list) == 0:
        st.error("⚠️ डेटा लोड करने में समस्या आई। कृपया थोड़ी देर बाद पुनः प्रयास करें।")
    else:
        summary_rows = list()
        for r in res_list:
            ep = r['entry_price']
            sl_p = ep * (1 - r['sl_pct']/100) if r['is_buy'] else ep * (1 + r['sl_pct']/100)
            tp_p = ep * (1 + r['target_pct']/100) if r['is_buy'] else ep * (1 - r['target_pct']/100)
            summary_rows.append({
                'Coin': r['ticker'],
                'Next 24h Forecast': r['direction'],
                'OOS (New 5)': f"{r['oos_wins']}/5 ({r['oos_wr']:.0f}%)",
                'Total Win (15)': f"{r['overall_wr']:.0f}% ({r['total_wins']}/15)",
                'Entry (Last Close)': fmt_p(ep),
                'Safe SL': f"{fmt_p(sl_p)} ({r['sl_pct']:.2f}%)",
                'Target TP': f"{fmt_p(tp_p)} ({r['target_pct']:.2f}%)",
                'R:R': f"1:{r['actual_rr']:.2f}",
                'Avg Time': f"{r['avg_win_c']}c (~{r['avg_win_c']*15//60}h)",
                'Pattern Match': f"{r['similarity']:.1f}%"
            })
        st.subheader("📌 अगले 96 कैंडल्स (24 घंटे) का संभावित परिणाम")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        tabs = st.tabs([f"🪙 {r['ticker']} ({'🟢 BUY' if r['is_buy'] else '🔴 SELL'})" for r in res_list])

        for tab, b in zip(tabs, res_list):
            with tab:
                ep, lp = b['entry_price'], b['live_price']
                if b['is_buy']:
                    sl_price = ep * (1 - b['sl_pct'] / 100.0)
                    tp_price = ep * (1 + b['target_pct'] / 100.0)
                    st.success(f"### 🟢 {b['ticker']} संभावित परिणाम: **ऊपर की चाल (BUY)** | OOS: **{b['oos_wins']}/5 ({b['oos_wr']:.0f}%)** | Total: **{b['overall_wr']:.0f}%**")
                else:
                    sl_price = ep * (1 + b['sl_pct'] / 100.0)
                    tp_price = ep * (1 - b['target_pct'] / 100.0)
                    st.error(f"### 🔴 {b['ticker']} संभावित परिणाम: **नीचे की चाल (SELL)** | OOS: **{b['oos_wins']}/5 ({b['oos_wr']:.0f}%)** | Total: **{b['overall_wr']:.0f}%**")

                st.write(f"📅 **वर्तमान 96 कैंडल विंडो:** `{b['curr_start']}` से `{b['curr_end']}` | **सबसे सटीक ऐतिहासिक मैच:** `{b['hist_start']}` से `{b['hist_end']}`")

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("OOS Test (New 5)", f"{b['oos_wr']:.0f}% ({b['oos_wins']}/5)", f"Total: {b['overall_wr']:.0f}% ({b['total_wins']}/15)")
                c2.metric("Entry Price", fmt_p(ep), f"Live: {fmt_p(lp)}")
                c3.metric("Stop Loss", fmt_p(sl_price), f"-{b['sl_pct']:.2f}% Risk", delta_color="inverse")
                c4.metric(f"Target (1:{b['actual_rr']:.2f})", fmt_p(tp_price), f"+{b['target_pct']:.2f}% Target")
                c5.metric("24h Avg Range", f"↑{b['avg_up_24h']:.2f}% / ↓{b['avg_dn_24h']:.2f}%", f"Vol Shift: {b['vol_ratio']:.2f}x")

                fig, axes = plt.subplots(2, 2, figsize=(16, 7), gridspec_kw={'height_ratios': [3, 1]})
                mpf.plot(b['curr_df'], type='candle', volume=axes[1, 0], style='charles', ax=axes[0, 0], warn_too_much_data=200)
                axes[0, 0].set_title(f"{b['ticker']} - Last 96 Candles (24h Volume-Price Pattern)")

                mpf.plot(b['hist_df'], type='candle', volume=axes[1, 1], style='charles', ax=axes[0, 1], warn_too_much_data=200)
                axes[0, 1].axvline(x=95.5, color='blue', linestyle='--', linewidth=1.8, label='96th Candle End (Forecast Start)')
                axes[0, 1].set_title(f"{b['ticker']} - #1 Historical Match ({b['similarity']:.1f}%) + Next 96 Candles")
                axes[0, 1].legend()

                plt.tight_layout()
                st.pyplot(fig)

                st.subheader(f"📋 {b['ticker']} के पिछले 15 मिलते-जुलते 96-कैंडल ब्लॉक्स का इतिहास")
                st.dataframe(pd.DataFrame(b['matches_info']), use_container_width=True, hide_index=True)
