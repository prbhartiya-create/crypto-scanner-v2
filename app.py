import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from datetime import datetime
from scanner_engine import analyze_96_candle_blocks

st.set_page_config(page_title="BTC / ETH / SOL / XAUT Analyzer", layout="wide")
st.title("BTC • ETH • SOL • XAUT — 96-Candle (24h) & Relative Analyzer")

def fmt_p(val):
    return f"${val:,.2f}"

if st.button("Analyze Last 96 Candles & Relative Reaction", type="primary", use_container_width=True):
    with st.spinner("60 दिनों के 15m डेटा का विश्लेषण हो रहा है..."):
        res_list, rel_analysis = analyze_96_candle_blocks(block_len=96, future_len=96, sample_matches=15)
        st.session_state['block96_res'] = res_list
        st.session_state['block96_rel'] = rel_analysis
        st.session_state['block96_time'] = datetime.now().strftime("%Y-%m-%d %H:%M IST")

res_list = st.session_state.get('block96_res', None)
rel_analysis = st.session_state.get('block96_rel', None)
scan_time = st.session_state.get('block96_time', "")

if res_list is not None:
    st.caption(f"Last Updated: {scan_time} | Window: Last 96 Closed Candles (24h)")
    if rel_analysis is not None:
        st.subheader("Cross-Asset Relative Reaction (BTC • ETH • SOL • XAUT)")
        st.info(f"Market Regime: {rel_analysis['regime']}")
        c_rel1, c_rel2 = st.columns([2.2, 1])
        c_rel1.dataframe(pd.DataFrame(rel_analysis['table']), use_container_width=True, hide_index=True)
        c_rel2.dataframe(rel_analysis['corr_matrix'], use_container_width=True)

    if len(res_list) > 0:
        summary_rows = list()
        for r in res_list:
            ep = r['entry_price']
            sl_p = ep * (1 - r['sl_pct']/100) if r['is_buy'] else ep * (1 + r['sl_pct']/100)
            tp_p = ep * (1 + r['target_pct']/100) if r['is_buy'] else ep * (1 - r['target_pct']/100)
            summary_rows.append({
                'Coin': r['ticker'],
                'Forecast (Next 24h)': r['direction'],
                'OOS (New 5)': f"{r['oos_wins']}/5 ({r['oos_wr']:.0f}%)",
                'Total (15)': f"{r['overall_wr']:.0f}% ({r['total_wins']}/15)",
                'Entry': fmt_p(ep),
                'Safe SL': f"{fmt_p(sl_p)} ({r['sl_pct']:.2f}%)",
                'Target TP': f"{fmt_p(tp_p)} ({r['target_pct']:.2f}%)",
                'R:R': f"1:{r['actual_rr']:.2f}",
                'Avg Time': f"{r['avg_win_c']}c",
                'Match': f"{r['similarity']:.1f}%"
            })
        st.subheader("अगले 96 कैंडल्स (24 घंटे) का संभावित परिणाम")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        tabs = st.tabs([f"{r['ticker']} ({'BUY' if r['is_buy'] else 'SELL'})" for r in res_list])
        for tab, b in zip(tabs, res_list):
            with tab:
                ep, lp = b['entry_price'], b['live_price']
                sl_price = ep * (1 - b['sl_pct']/100.0) if b['is_buy'] else ep * (1 + b['sl_pct']/100.0)
                tp_price = ep * (1 + b['target_pct']/100.0) if b['is_buy'] else ep * (1 - b['target_pct']/100.0)
                st.write(f"**Current 96c:** {b['curr_start']} to {b['curr_end']} | **Best Match:** {b['hist_start']} to {b['hist_end']}")
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("OOS (New 5)", f"{b['oos_wr']:.0f}% ({b['oos_wins']}/5)", f"Total: {b['overall_wr']:.0f}%")
                c2.metric("Entry", fmt_p(ep), f"Live: {fmt_p(lp)}")
                c3.metric("Stop Loss", fmt_p(sl_price), f"-{b['sl_pct']:.2f}%", delta_color="inverse")
                c4.metric(f"Target (1:{b['actual_rr']:.2f})", fmt_p(tp_price), f"+{b['target_pct']:.2f}%")
                c5.metric("24h Range", f"+{b['avg_up_24h']:.2f}% / -{b['avg_dn_24h']:.2f}%", f"Vol: {b['vol_ratio']:.2f}x")

                fig, axes = plt.subplots(2, 2, figsize=(16, 7), gridspec_kw={'height_ratios': [3, 1]})
                mpf.plot(b['curr_df'], type='candle', volume=axes[1, 0], style='charles', ax=axes[0, 0], warn_too_much_data=200)
                axes[0, 0].set_title(f"{b['ticker']} - Last 96 Candles")
                mpf.plot(b['hist_df'], type='candle', volume=axes[1, 1], style='charles', ax=axes[0, 1], warn_too_much_data=200)
                axes[0, 1].axvline(x=95.5, color='blue', linestyle='--', linewidth=1.8)
                axes[0, 1].set_title(f"{b['ticker']} - #1 Match ({b['similarity']:.1f}%) + Next 96c")
                plt.tight_layout()
                st.pyplot(fig)
                st.dataframe(pd.DataFrame(b['matches_info']), use_container_width=True, hide_index=True)
