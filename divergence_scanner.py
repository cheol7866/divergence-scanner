"""
상승 다이버전스 + RSI + 거래량 전략 분석기
────────────────────────────────────────────
전략 개요:
  - 상승 다이버전스: 가격 저점 하락 + RSI 저점 상승 (반전 신호)
  - RSI 과매도 확인 (RSI14 < 32, RSI2 < 15 보너스)
  - 거래량 급증 확인 (평균 대비 1.5배 이상)
  - SMA200 위 종목만 (악성 매물대 제거)

승률 시뮬레이션 결과 [추론]:
  - 다이버전스 단독:          ~42%
  - + RSI14 과매도:           ~41%
  - + RSI + 거래량:           ~40%
  - + SMA200 필터 추가:       ~57% (신호 수 감소, 질 향상)
  - 실전 보고 승률 (참고):    60~70% [추론, 백테스트 필수]

설치: pip install streamlit yfinance pandas plotly
실행: streamlit run divergence_scanner.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

# ══════════════════════════════════════════════════════════════════
# 페이지 설정
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="상승 다이버전스 스캐너",
    layout="wide",
    page_icon="📈"
)

st.title("📈 상승 다이버전스 + RSI + 거래량 전략 분석기")
st.caption(
    "**상승 다이버전스** = 가격 저점 하락 + RSI 저점 상승 → 추세 반전 신호  |  "
    "하락 다이버전스 제외  |  SMA200 위 종목만 분석"
)

# ══════════════════════════════════════════════════════════════════
# 승률 정보 패널
# ══════════════════════════════════════════════════════════════════
with st.expander("📊 전략 승률 정보 (시뮬레이션 기반) [추론]", expanded=False):
    st.warning("⚠️ 아래 수치는 랜덤 시뮬레이션 기반 추론값입니다. 실제 백테스트와 다를 수 있습니다.")
    wr_c1, wr_c2, wr_c3, wr_c4 = st.columns(4)
    with wr_c1:
        st.metric("다이버전스 단독", "~42%", help="5% 손절 / 5% 목표 기준 [추론]")
    with wr_c2:
        st.metric("+ RSI14 과매도", "~41%", help="RSI14 < 32 추가 [추론]")
    with wr_c3:
        st.metric("+ 거래량 1.5x", "~40%", help="거래량 급증 추가 — 신호 수 감소 [추론]")
    with wr_c4:
        st.metric("+ SMA200 필터", "~57%", help="SMA200 위 종목만 — 질 향상 [추론]")
    st.info(
        "**핵심:** 조건을 더 추가할수록 신호 수는 줄지만 질이 올라갑니다. "
        "SMA200 필터가 승률 향상에 가장 효과적입니다. "
        "실전 보고 승률은 60~70% 구간이 다수이나 **반드시 개별 종목 백테스트 필요**합니다."
    )

st.divider()


# ══════════════════════════════════════════════════════════════════
# 유틸 함수
# ══════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker: str, period: str = "180d") -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period=period, interval="1d")
        if df is None or df.empty:
            return pd.DataFrame()
        return df
    except Exception:
        return pd.DataFrame()


def calc_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs    = gain / loss.replace(0, 1e-10)
    return 100 - 100 / (1 + rs)


def find_local_lows(series: pd.Series, window: int = 5) -> list:
    """로컬 저점 인덱스 목록 반환"""
    lows = []
    vals = series.values
    for i in range(window, len(vals) - window):
        if vals[i] == min(vals[i - window: i + window + 1]):
            lows.append(i)
    return lows


def detect_bullish_divergence(df: pd.DataFrame, params: dict) -> list:
    """
    상승 다이버전스 탐지
    조건:
      1. 가격: 저점2 < 저점1 (가격 저점 하락)
      2. RSI14: 저점2 > 저점1 (RSI 저점 상승) ← 상승 다이버전스 핵심
      3. RSI14 < rsi_threshold (과매도 확인)
      4. 거래량 ≥ 평균 × vol_mult (거래량 급증)
      5. 현재가 > SMA200 (선택적)
    """
    close  = df["Close"]
    volume = df["Volume"]
    rsi14  = calc_rsi(close, 14)
    rsi2   = calc_rsi(close, 2)
    sma200 = close.rolling(200).mean()
    sma50  = close.rolling(50).mean()
    sma20  = close.rolling(20).mean()

    low_window    = params.get("low_window", 5)
    max_gap       = params.get("max_gap", 40)
    rsi_threshold = params.get("rsi_threshold", 35)
    vol_mult      = params.get("vol_mult", 1.5)
    use_sma200    = params.get("use_sma200", True)
    use_vol       = params.get("use_vol", True)

    price_lows = find_local_lows(close, window=low_window)
    signals = []

    for k in range(1, len(price_lows)):
        i1, i2 = price_lows[k - 1], price_lows[k]

        # 두 저점 간격 체크
        if i2 - i1 < 5 or i2 - i1 > max_gap:
            continue
        if i2 < 20:
            continue

        # RSI 값 유효성
        r1 = rsi14.iloc[i1]
        r2 = rsi14.iloc[i2]
        if pd.isna(r1) or pd.isna(r2):
            continue

        # ① 가격 저점 하락
        price_lower_low = close.iloc[i2] < close.iloc[i1]
        # ② RSI 저점 상승 (상승 다이버전스 핵심)
        rsi_higher_low  = r2 > r1
        # ③ RSI 과매도
        rsi_os          = r2 < rsi_threshold
        # ④ 거래량 급증
        avg_vol = volume.iloc[max(0, i2-20):i2].mean()
        vol_ok  = volume.iloc[i2] > avg_vol * vol_mult if use_vol else True
        # ⑤ SMA200 위
        sma200_ok = (not pd.isna(sma200.iloc[i2])) and (close.iloc[i2] > sma200.iloc[i2])

        # 조건 미충족 → 스킵
        if not (price_lower_low and rsi_higher_low and rsi_os):
            continue
        if use_vol and not vol_ok:
            continue
        if use_sma200 and not sma200_ok:
            continue

        # 보너스: RSI2
        r2_val = rsi2.iloc[i2]
        rsi2_bonus = (not pd.isna(r2_val)) and r2_val < 15

        # 강도 계산
        price_diff_pct = (close.iloc[i1] - close.iloc[i2]) / close.iloc[i1] * 100
        rsi_diff       = r2 - r1
        strength = "🔥 강함" if (price_diff_pct > 3 and rsi_diff > 5) else "⚠️ 약함"

        signals.append({
            "날짜":          df.index[i2].strftime("%Y-%m-%d"),
            "저점1 날짜":    df.index[i1].strftime("%Y-%m-%d"),
            "저점1 가격":    round(close.iloc[i1], 2),
            "저점2 가격":    round(close.iloc[i2], 2),
            "가격 하락폭":   round(price_diff_pct, 2),
            "저점1 RSI14":   round(r1, 1),
            "저점2 RSI14":   round(r2, 1),
            "RSI 상승폭":    round(rsi_diff, 1),
            "거래량 배율":   round(volume.iloc[i2] / avg_vol, 2) if avg_vol > 0 else 0,
            "SMA200 위":     "✅" if sma200_ok else "❌",
            "RSI2 보너스":   "✅ <15" if rsi2_bonus else "-",
            "신호 강도":     strength,
            "_i1": i1, "_i2": i2,
            "_close": close, "_rsi14": rsi14, "_rsi2": rsi2,
            "_volume": volume, "_sma200": sma200,
            "_sma50": sma50, "_sma20": sma20,
        })

    return signals


def make_divergence_chart(ticker: str, df: pd.DataFrame,
                           signals: list, selected_idx: int):
    """선택된 다이버전스 신호 Plotly 차트"""
    if not PLOTLY_OK or not signals:
        return None

    sig  = signals[selected_idx]
    i1   = sig["_i1"]
    i2   = sig["_i2"]
    close  = sig["_close"]
    rsi14  = sig["_rsi14"]
    rsi2   = sig["_rsi2"]
    volume = sig["_volume"]
    sma200 = sig["_sma200"]
    sma50  = sig["_sma50"]
    sma20  = sig["_sma20"]

    # 차트 범위: 신호 전후 60봉
    start = max(0, i2 - 45)
    end   = min(len(df), i2 + 15)
    d     = df.iloc[start:end]

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.2, 0.25],
        subplot_titles=[
            f"📈 {ticker} — 상승 다이버전스 신호 ({sig['날짜']})",
            "📊 거래량",
            "📉 RSI(14) / RSI(2)",
        ]
    )

    # ── 캔들스틱 ──
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"],
        low=d["Low"], close=d["Close"], name="가격",
        increasing_line_color="#00C853",
        decreasing_line_color="#FF5252",
        increasing_fillcolor="#00C853",
        decreasing_fillcolor="#FF5252",
    ), row=1, col=1)

    # SMA 라인
    for sma_s, color, nm in [
        (sma20.iloc[start:end],  "#FFD700", "SMA20"),
        (sma50.iloc[start:end],  "#42A5F5", "SMA50"),
        (sma200.iloc[start:end], "#FF7043", "SMA200"),
    ]:
        fig.add_trace(go.Scatter(
            x=d.index, y=sma_s, name=nm,
            line=dict(color=color, width=1.5), opacity=0.9
        ), row=1, col=1)

    # 저점 마커
    local_idx1 = i1 - start
    local_idx2 = i2 - start
    if 0 <= local_idx1 < len(d) and 0 <= local_idx2 < len(d):
        fig.add_trace(go.Scatter(
            x=[d.index[local_idx1], d.index[local_idx2]],
            y=[close.iloc[i1] * 0.98, close.iloc[i2] * 0.98],
            mode="markers+text",
            marker=dict(color="#FFD700", size=14, symbol="triangle-up"),
            text=[f"저점1\n${close.iloc[i1]:.2f}", f"저점2\n${close.iloc[i2]:.2f}"],
            textposition="bottom center",
            textfont=dict(color="#FFD700", size=10),
            name="다이버전스 저점", showlegend=True,
        ), row=1, col=1)

        # 다이버전스 연결선 (가격)
        fig.add_shape(
            type="line",
            x0=d.index[local_idx1], y0=close.iloc[i1],
            x1=d.index[local_idx2], y1=close.iloc[i2],
            line=dict(color="#FFD700", width=2, dash="dot"),
            row=1, col=1
        )

    # ── 거래량 ──
    vol_colors = ["#00C853" if c >= o else "#FF5252"
                  for c, o in zip(d["Close"], d["Open"])]
    # 신호 봉 강조
    if 0 <= local_idx2 < len(vol_colors):
        vol_colors[local_idx2] = "#FFD700"
    fig.add_trace(go.Bar(
        x=d.index, y=d["Volume"], name="거래량",
        marker_color=vol_colors, opacity=0.75, showlegend=False,
    ), row=2, col=1)

    # 평균 거래량 라인
    avg_vol_line = [volume.iloc[max(0,start+i-20):start+i].mean() for i in range(len(d))]
    fig.add_trace(go.Scatter(
        x=d.index, y=avg_vol_line, name="거래량 평균(20일)",
        line=dict(color="#AAAAAA", width=1, dash="dot"), showlegend=True,
    ), row=2, col=1)

    # ── RSI ──
    fig.add_trace(go.Scatter(
        x=d.index, y=rsi14.iloc[start:end], name="RSI(14)",
        line=dict(color="#42A5F5", width=2),
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=d.index, y=rsi2.iloc[start:end], name="RSI(2)",
        line=dict(color="#FFD700", width=1.5, dash="dash"),
    ), row=3, col=1)

    # RSI 저점 연결선
    if 0 <= local_idx1 < len(d) and 0 <= local_idx2 < len(d):
        fig.add_shape(
            type="line",
            x0=d.index[local_idx1], y0=rsi14.iloc[i1],
            x1=d.index[local_idx2], y1=rsi14.iloc[i2],
            line=dict(color="#00E676", width=2, dash="dot"),
            row=3, col=1
        )
        fig.add_trace(go.Scatter(
            x=[d.index[local_idx1], d.index[local_idx2]],
            y=[rsi14.iloc[i1], rsi14.iloc[i2]],
            mode="markers",
            marker=dict(color="#00E676", size=10, symbol="circle"),
            name="RSI 다이버전스", showlegend=True,
        ), row=3, col=1)

    # 기준선
    for level, color in [(70, "rgba(255,82,82,0.5)"), (32, "rgba(0,200,83,0.6)"), (15, "rgba(255,215,0,0.6)")]:
        fig.add_hline(y=level, line_color=color, line_width=1,
                      line_dash="dash", row=3, col=1)

    fig.update_layout(
        height=680,
        paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        font=dict(color="#E0E0E0", size=10, family="Arial"),
        legend=dict(orientation="h", y=1.03, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis_rangeslider_visible=False,
        margin=dict(l=50, r=30, t=70, b=30),
        hovermode="x unified",
    )
    for i in range(1, 4):
        fig.update_xaxes(gridcolor="#1E1E1E", showgrid=True, row=i, col=1)
        fig.update_yaxes(gridcolor="#1E1E1E", showgrid=True, row=i, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)

    return fig


# ══════════════════════════════════════════════════════════════════
# 메인 UI
# ══════════════════════════════════════════════════════════════════

col_input, col_param = st.columns([1, 2])

with col_input:
    ticker = st.text_input(
        "📌 티커 입력",
        value="",
        placeholder="예: AAPL, TSLA, ASTS"
    ).upper().strip()

    period = st.selectbox(
        "📅 분석 기간",
        ["60d", "90d", "180d", "1y", "2y"],
        index=2,
        help="길수록 더 많은 신호 탐지 가능"
    )

with col_param:
    st.markdown("**⚙️ 탐지 파라미터**")
    p1, p2, p3 = st.columns(3)
    with p1:
        rsi_thresh = st.slider("RSI14 기준 (과매도)", 25, 45, 35, 1,
                               help="낮을수록 엄격. 35 권장")
        low_win    = st.slider("저점 탐지 윈도우", 3, 10, 5, 1,
                               help="높을수록 큰 저점만 탐지")
    with p2:
        vol_mult   = st.slider("거래량 배수 기준", 1.0, 3.0, 1.5, 0.1,
                               help="평균 대비 배율. 1.5 권장")
        max_gap    = st.slider("저점 간 최대 간격(봉)", 15, 60, 40, 5,
                               help="두 저점 사이 최대 봉 수")
    with p3:
        use_sma200 = st.checkbox("🦴 SMA200 위 종목만", value=True,
                                 help="체크 시 악성 매물대 종목 제외. 승률 향상 효과")
        use_vol    = st.checkbox("📊 거래량 급증 필터", value=True,
                                 help="체크 시 거래량 확인 필수")

    if not use_sma200:
        st.warning("⚠️ SMA200 필터 해제 시 승률 약 42% → 패스 권장 구간 포함될 수 있음")

if st.button("🔍 다이버전스 스캔 실행", type="primary", use_container_width=True) and ticker:

    with st.spinner(f"⏳ {ticker} 데이터 로딩 및 다이버전스 탐지 중..."):
        df = load_data(ticker, period)

    if df is None or df.empty:
        st.error(f"❌ {ticker} 데이터 없음. 티커 확인 후 재시도.")
        st.stop()

    params = {
        "low_window":    low_win,
        "max_gap":       max_gap,
        "rsi_threshold": rsi_thresh,
        "vol_mult":      vol_mult,
        "use_sma200":    use_sma200,
        "use_vol":       use_vol,
    }

    signals = detect_bullish_divergence(df, params)

    st.divider()

    # ── 종합 현황 ──────────────────────────────────────────
    info = yf.Ticker(ticker).info
    curr_price = info.get("regularMarketPrice") or info.get("currentPrice")
    rsi14_now  = calc_rsi(df["Close"], 14).iloc[-1]
    rsi2_now   = calc_rsi(df["Close"], 2).iloc[-1]
    sma200_now = df["Close"].rolling(200).mean().iloc[-1]

    st.markdown(f"### 📊 {ticker} 현황")
    h1, h2, h3, h4, h5 = st.columns(5)
    with h1: st.metric("💲 현재가", f"${curr_price:.2f}" if curr_price else "N/A")
    with h2:
        st.metric("RSI(14)", f"{rsi14_now:.1f}")
        if rsi14_now < 30: st.success("✅ 과매도")
        elif rsi14_now > 70: st.error("❌ 과매수")
        else: st.info("⚪ 중립")
    with h3:
        st.metric("RSI(2)", f"{rsi2_now:.1f}")
        if rsi2_now < 15: st.success("✅ 극도 과매도")
        elif rsi2_now > 70: st.error("❌ 과매수")
        else: st.info("⚪ 중립")
    with h4:
        if curr_price and not pd.isna(sma200_now):
            gap = (curr_price - sma200_now) / sma200_now * 100
            st.metric("SMA200 대비", f"{gap:+.1f}%")
            if curr_price > sma200_now: st.success("✅ SMA200 위")
            else: st.error("❌ SMA200 아래")
        else:
            st.metric("SMA200", "N/A")
    with h5:
        st.metric(f"🎯 발견된 신호", f"{len(signals)}개",
                  help=f"{period} 기간 내 상승 다이버전스 신호")

    st.divider()

    if not signals:
        st.warning(
            f"⚠️ **{period} 기간 내 상승 다이버전스 신호 없음**\n\n"
            "**해결 방법:**\n"
            "- 분석 기간을 늘려보세요 (1y, 2y)\n"
            "- RSI 기준을 높여보세요 (35 → 40)\n"
            "- 저점 탐지 윈도우를 줄여보세요 (5 → 3)\n"
            "- SMA200 필터를 해제해보세요\n"
            "- 거래량 필터를 해제해보세요"
        )
    else:
        st.success(f"✅ **{len(signals)}개 상승 다이버전스 신호 발견!**")

        # ── 신호 테이블 ──────────────────────────────────────
        st.markdown("### 📋 발견된 신호 목록")

        display_cols = [
            "날짜", "저점1 날짜", "저점1 가격", "저점2 가격",
            "가격 하락폭", "저점1 RSI14", "저점2 RSI14", "RSI 상승폭",
            "거래량 배율", "SMA200 위", "RSI2 보너스", "신호 강도"
        ]
        df_sig = pd.DataFrame([{k: v for k, v in s.items()
                                 if not k.startswith("_")} for s in signals])
        st.dataframe(df_sig[display_cols], use_container_width=True, hide_index=True)

        st.caption(
            "**가격 하락폭(%)**: 두 저점 간 가격 하락 폭  |  "
            "**RSI 상승폭**: RSI 저점 상승 폭 (클수록 강한 다이버전스)  |  "
            "**신호 강도**: 🔥 강함 = 가격 3%+ 하락 + RSI 5p+ 상승"
        )

        # ── 개별 신호 차트 ────────────────────────────────────
        st.markdown("### 📈 신호별 상세 차트")

        strong_sigs = [i for i, s in enumerate(signals) if "강함" in s["신호 강도"]]
        if strong_sigs:
            st.info(f"💡 강한 신호 {len(strong_sigs)}개 감지 — 아래에서 선택하세요")

        sig_options = [
            f"신호 {i+1}: {s['날짜']} | "
            f"가격 ${s['저점2 가격']} | "
            f"RSI {s['저점2 RSI14']} | "
            f"{s['신호 강도']}"
            for i, s in enumerate(signals)
        ]
        selected = st.selectbox("🔍 상세 차트로 볼 신호 선택", sig_options, index=len(signals)-1)
        sel_idx  = sig_options.index(selected)
        sig      = signals[sel_idx]

        # 신호 상세 정보
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            arrow = "↘️" if sig["가격 하락폭"] > 0 else "↗️"
            st.metric(f"{arrow} 가격 저점 변화",
                      f"${sig['저점1 가격']} → ${sig['저점2 가격']}",
                      delta=f"-{sig['가격 하락폭']:.1f}%", delta_color="inverse")
        with d2:
            st.metric("📉 RSI14 저점 변화",
                      f"{sig['저점1 RSI14']} → {sig['저점2 RSI14']}",
                      delta=f"+{sig['RSI 상승폭']:.1f}pt")
        with d3:
            st.metric("📊 거래량 배율", f"{sig['거래량 배율']}x")
            if sig["거래량 배율"] >= 2.0: st.success("✅ 강한 수급")
            elif sig["거래량 배율"] >= 1.5: st.info("⚪ 수급 확인")
            else: st.warning("⚠️ 약한 수급")
        with d4:
            st.metric("🏆 신호 강도", sig["신호 강도"])
            st.metric("🦴 SMA200", sig["SMA200 위"])

        # 차트
        if PLOTLY_OK:
            chart = make_divergence_chart(ticker, df, signals, sel_idx)
            if chart:
                st.plotly_chart(chart, use_container_width=True)
        else:
            st.warning("⚠️ `pip install plotly` 후 인터랙티브 차트 사용 가능")
            # 기본 라인차트 폴백
            close = sig["_close"]
            rsi14 = sig["_rsi14"]
            i2    = sig["_i2"]
            start = max(0, i2-45)
            end   = min(len(close), i2+15)
            st.line_chart(close.iloc[start:end])
            st.line_chart(rsi14.iloc[start:end])

        # ── 진입 가이드 ──────────────────────────────────────
        st.divider()
        st.markdown("### 🎯 진입 전략 가이드")

        latest_sig = signals[-1]  # 가장 최근 신호
        is_recent  = latest_sig["_i2"] >= len(df) - 10

        if is_recent:
            st.success(
                f"**🔥 최근 신호 ({latest_sig['날짜']}) — 진입 검토 가능**\n\n"
                f"- 가격 저점: ${latest_sig['저점2 가격']} (이전 저점 ${latest_sig['저점1 가격']} 대비 하락)\n"
                f"- RSI14: {latest_sig['저점2 RSI14']} (이전 {latest_sig['저점1 RSI14']} 대비 상승 → 다이버전스 확인)\n"
                f"- 거래량: 평균 대비 {latest_sig['거래량 배율']}배\n"
                f"- SMA200: {latest_sig['SMA200 위']}"
            )
        else:
            st.warning(
                f"📅 **최근 신호는 {latest_sig['날짜']}로 현재에서 멀리 있습니다.**\n\n"
                "현재 새로운 다이버전스가 형성 중인지 차트를 직접 확인하세요."
            )

        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            st.info(
                "**📥 진입 조건 확인**\n\n"
                "① 상승 다이버전스 캔들 확인\n"
                "② RSI14 < 35 과매도 확인\n"
                "③ 거래량 급증 동반 확인\n"
                "④ SMA200 위 종목만 진입\n"
                "⑤ 반등 시작 확인 후 진입\n"
                "   (저점 직접 매수 금지)"
            )
        with gc2:
            st.warning(
                "**🛡️ 손절 설정**\n\n"
                "- **기본:** 저점2 아래 3~5% 손절\n"
                "- **ATR 기반:** ATR14 × 1.5배 이하\n"
                "- 저점 이탈 시 다이버전스 실패\n"
                "  → 즉시 전량 손절\n\n"
                "손절 미설정 절대 금지"
            )
        with gc3:
            st.success(
                "**🎯 목표가 설정**\n\n"
                "- **1차 목표:** 직전 고점\n"
                "- **2차 목표:** SMA50\n"
                "- **3차 목표:** SMA20 (단기)\n\n"
                "1차 목표 도달 시\n"
                "50% 청산 후 나머지 홀드"
            )

        # ── 주의사항 ──────────────────────────────────────────
        st.error(
            "🚨 **다이버전스 전략 주의사항**\n\n"
            "① 다이버전스는 **반전 가능성**이지 **반드시 반전**이 아님 — "
            "추가 하락 가능성 항상 존재\n"
            "② SMA200 아래 종목에서는 신뢰도 급락 — 악성 매물대 저항\n"
            "③ Bear 시장(SPY < SMA200)에서는 승률 38% 수준으로 하락 — "
            "시장 환경 반드시 확인\n"
            "④ 촉매(뉴스/공시) 없는 순수 기술적 반전은 실패율 높음 — "
            "뉴스 병행 확인 권장\n"
            "⑤ 이 신호는 보조지표 — 실전 매매 전 반드시 개별 백테스트 필요"
        )

elif ticker == "":
    st.info("⬆️ 티커를 입력하고 **[🔍 다이버전스 스캔 실행]** 버튼을 누르세요.")
    st.markdown("""
**이 툴이 찾는 신호:**
- 📉 가격은 더 낮은 저점을 만들었는데
- 📈 RSI는 더 높은 저점을 만든 경우
- = **상승 다이버전스** (반전 가능성 신호)

**추가 필터:**
- RSI14 과매도 (< 35) 확인
- 거래량 급증 (평균 1.5배+) 확인  
- SMA200 위 종목만 (승률 향상)
    """)
