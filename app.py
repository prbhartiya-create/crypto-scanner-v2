import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf
from scanner_engine import run_crypto_scanner

st.set_page_config(page_title="OOS-Verified Breakout & Reversal Scanner", layout="wide")
st.title("🚀 Out-of-Sample Verified Breakout & Trap Reversal Scanner")
st.caption("7-Train / 3-OOS Test Validation • 1:2 to 1:3 Median SL/TP • Exact Candle Timing")

def fmt_p(val):
    dec = 8 if val < 0.01 else (4 if val < 10 else 2)
    return f"${val:.{dec}f}"

with st.sidebar:
    st.header("⚙️ Scanner Settings")
    required_win_rate = st.slider("Min Overall Win Rate (%)", 50, 90, 70, step=10)
    min_rr_ratio = st.slider("Min Risk-Reward (1 : X)", 2.0, 3.0, 2.0, step=0.2)
    min_range_pct = st.number_input("Min 5-Candle Range (%)", value=0.25, step=0.05)
    min_vol_ratio = st.number_input("Min Volume Ratio (x)", value=0.75, step=0.05)
    window_options = (24, 48, 72)
    future_candles = st.selectbox(
        "Future Check Window",
        window_options,
        index=1,
        format_func=lambda x: f"{x} Candles ({x*15//60} Hours)"
    )

if st.button("🔍 Scan 97 Pairs with Out-of-Sample Test", type="primary", use_container_width=True):
    with st.spinner("Running 7-Train / 3-OOS Test across 97 pairs (15-20s)..."):
        passed, watchlist, stats = run_crypto_scanner(
            required_win_rate=required_win_rate,
            min_rr_ratio=min_rr_ratio,
            min_range_pct=min_range_pct,
            min_vol_ratio=min_vol_ratio,
            future_candles=future_candles
        )
        st.session_state['scan_passed_v3'] = passed
        st.session_state['scan_watch_v3'] = watchlist
        st.session_state['scan_stats_v3'] = stats
        st.session_state['scan_fut_v3'] = future_candles

passed = st.session_state.get('scan_passed_v3', None)
watchlist = st.session_state.get('scan_watch_v3', list())
stats = st.session_state.get('scan_stats_v3', None)
used_fut = st.session_state.get('scan_fut_v3', future_candles)

if stats is not None:
    st.caption(
        f"📊 **Scan Summary:** Active Data: {stats.get('valid_data', 0)} coins | "
        f"Pattern Matched: {stats.get('breakout_found', 0)} coins | "
        f"OOS-Verified (**{required_win_rate}%+** Overall & **2/3+** OOS): **{len(passed)} coins**"
    )

if passed is not None:
    display_list = passed if len(passed) > 0 else watchlist

    if len(passed) == 0 and len(watchlist) > 0:
        st.warning(f"⚠️ अभी OOS परीक्षा (2/3+ OOS और {required_win_rate}%+ कुल विन-रेट) पास करने वाला कॉइन नहीं मिला, नीचे उच्चतम OOS स्कोर वाले **{len(watchlist)} कॉइन्स** दिखाए गए हैं:")

    if len(display_list) > 0:
        coin_names = [
            f"#{i+1} {r.get('ticker')} | {r.get('setup_type')} | OOS: {r.get('oos_wins', 0)}/3 ({r.get('oos_wr', 0):.0f}%) | Total: {r.get('win_rate', 0):.0f}%"
            for i, r in enumerate(display_list)
        ]
        selected_label = st.selectbox("📌 Select Coin to Inspect Chart & OOS Test Results:", coin_names)
        sel_idx = coin_names.index(selected_label)
        b = display_list[sel_idx]

        ep, lp = b['entry_price'], b['live_price']
        if b['is_buy_zone']:
            sl_price = ep * (1 - b['sl_pct'] / 100.0)
            tp_price = ep * (1 + b['target_pct'] / 100.0)
            badge_icon = "🟢"
        else:
            sl_price = ep * (1 + b['sl_pct'] / 100.0)
            tp_price = ep * (1 - b['target_pct'] / 100.0)
            badge_icon = "🔴"

        st.success(f"🏆 Action for **{b['ticker']}**: {badge_icon} **{b['setup_type']}** | 🧪 OOS Pass: **{b.get('oos_wins', 0)}/3 ({b.get('oos_wr', 0):.0f}%)**")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("OOS Test (Unseen 3)", f"{b.get('oos_wr', 0):.0f}% ({b.get('oos_wins', 0)}/3)", f"Total: {b['win_rate']:.0f}% ({b['real_wins']}/10)")
        c2.metric("Entry Price", fmt_p(ep), f"Live: {fmt_p(lp)}")
        c3.metric("Train Median SL", fmt_p(sl_price), f"-{b['sl_pct']:.2f}% Risk", delta_color="inverse")
        c4.metric(f"Train TP (1:{b['actual_rr']:.2f})", fmt_p(tp_price), f"+{b['target_pct']:.2f}% Target")
        c5.metric("Avg Win Time", f"~{b['avg_win_c']} Candles", f"Exact: {b['exactness']:.1f}%")

        st.info(
            f"**6-Candle Window (IST):** {b['curr_start']} ➔ {b['curr_end']}  |  "
            f"**Broken Level:** {fmt_p(b['break_level'])}  |  "
            f"**#1 Match (IST):** {b['hist_start']} ➔ {b['hist_end']}"
        )

        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        mpf.plot(b['current_df'], type='candle', style='charles', ax=axes[0], warn_too_much_data=100)
        axes[0].axvline(x=4.5, color='orange', linestyle=':', linewidth=1.5, label='Trigger Candle')
        axes[0].axhline(y=b['break_level'], color='purple', linestyle='--', linewidth=1.2, label='Broken High/Low')
        axes[0].set_title(f"{b['ticker']} - Current Pattern ({b['candle_mode']})")
        axes[0].legend()

        mpf.plot(b['hist_df'], type='candle', style='charles', ax=axes[1], warn_too_much_data=100)
        axes[1].axvline(x=5.5, color='blue', linestyle='--', linewidth=1.5, label='Entry Point')
        axes[1].set_title(f"{b['ticker']} - #1 Match ({b['exactness']:.2f}%) + Next {used_fut} Candles")
        axes[1].legend()

        plt.tight_layout()
        st.pyplot(fig)

        st.subheader("📋 7-Train & 3-OOS Test Matches Breakdown")
        st.dataframe(pd.DataFrame(b['matches_info']), use_container_width=True, hide_index=True)

        if len(display_list) > 1:
            st.subheader("📌 All Scanned Coins Ranked by OOS & Total Win Rate")
            all_rows = list()
            for item in display_list:
                sl_p = item['entry_price'] * (1 - item['sl_pct']/100) if item['is_buy_zone'] else item['entry_price'] * (1 + item['sl_pct']/100)
                tp_p = item['entry_price'] * (1 + item['target_pct']/100) if item['is_buy_zone'] else item['entry_price'] * (1 - item['target_pct']/100)
                all_rows.append({
                    'Coin': item['ticker'],
                    'Best Strategy': item['setup_type'],
                    'OOS Test (New 3)': f"{item.get('oos_wins', 0)}/3 ({item.get('oos_wr', 0):.0f}%)",
                    'Total Win Rate': f"{item['win_rate']:.0f}% ({item['real_wins']}/10)",
                    'Avg Time': f"{item['avg_win_c']}c",
                    'Entry': fmt_p(item['entry_price']),
                    'SL': f"{fmt_p(sl_p)} ({item['sl_pct']:.2f}%)",
                    'TP': f"{fmt_p(tp_p)} ({item['target_pct']:.2f}%)",
                    'R:R': f"1:{item['actual_rr']:.2f}"
                })
            st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
    else:
        st.error("❌ अभी किसी भी कॉइन में डेटा या पैटर्न नहीं मिला। 2-3 मिनट बाद दोबारा स्कैन करें।")
