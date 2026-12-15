# ============================================================
# 국내 시장 체온계 화면
# 데이터: data/krx_market.csv (KRX 정보데이터시스템 + 금융투자협회 국고채 금리)
# app.py가 이 파일의 show() 함수를 불러서 화면을 그림
# ============================================================

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).parent / "data" / "krx_market.csv"
PERIOD_DAYS = {"1개월": 22, "3개월": 66, "6개월": 132, "1년": 260, "전체": 100000}


@st.cache_data(ttl=600)
def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=["date"]).sort_values("date")
    df["spread_bp"] = (df["y10"] - df["y5"]) * 100          # 10년-5년 금리차 (bp)
    df["pcr"] = df["put_total"] / df["call_total"]           # 풋/콜 비율 (매수량 기준)
    df["pcr_5d"] = df["put_total"].rolling(5).mean() / df["call_total"].rolling(5).mean()
    df["ind_cum"] = df["ind_net"].cumsum()                   # 개인 누적 순매수 (억원)
    return df


def line(df, cols, names, title, y_title="", zero=False):
    """여러 열을 한 차트에 선으로 그림"""
    long = df.melt("date", value_vars=cols, var_name="항목", value_name="값")
    long["항목"] = long["항목"].map(dict(zip(cols, names)))
    chart = (
        alt.Chart(long, title=title)
        .mark_line()
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%y.%m")),
            y=alt.Y("값:Q", title=y_title, scale=alt.Scale(zero=zero)),
            color=alt.Color("항목:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "항목:N", alt.Tooltip("값:Q", format=",.2f")],
        )
        .properties(height=260)
    )
    return chart


def metric(col, label, now, prev, fmt="{:,.2f}", unit="", inverse=True, diff_fmt=None):
    delta = now - prev
    d = (diff_fmt or fmt).format(delta)
    col.metric(label, fmt.format(now) + unit, ("+" if delta > 0 else "") + d,
               delta_color="inverse" if inverse else "normal")


def show():
    st.title("국내 시장 체온계")
    df_all = load_data()
    last_day = df_all["date"].iloc[-1]
    st.caption(f"KRX 정보데이터시스템 · 금융투자협회 최종호가수익률 | 마지막 데이터: {last_day:%Y-%m-%d}")

    period = st.sidebar.selectbox("기간", list(PERIOD_DAYS), index=3, key="kr_period")
    df = df_all.tail(PERIOD_DAYS[period])

    # ---------- 1) 핵심 숫자 ----------
    a, b = df_all.iloc[-1], df_all.iloc[-2]
    c = st.columns(6)
    metric(c[0], "코스피", a.kospi, b.kospi)
    metric(c[1], "코스닥", a.kosdaq, b.kosdaq)
    metric(c[2], "VKOSPI", a.vkospi, b.vkospi, inverse=False)       # 변동성 상승 = 빨강 아님
    metric(c[3], "국고 10년", a.y10, b.y10, fmt="{:.3f}", unit="%", inverse=False)
    metric(c[4], "10년-5년", a.spread_bp, b.spread_bp, fmt="{:.1f}", unit="bp", inverse=False)
    c[5].metric("개인 순매수(코스피)", f"{a.ind_net:,.0f}억",
                f"5일 합계 {df_all['ind_net'].tail(5).sum():+,.0f}억", delta_color="off")

    # ---------- 2) 지수 ----------
    st.subheader("지수와 변동성")
    norm = df[["date"]].copy()
    norm["kospi"] = df["kospi"] / df["kospi"].iloc[0] * 100
    norm["kosdaq"] = df["kosdaq"] / df["kosdaq"].iloc[0] * 100
    l, r = st.columns(2)
    l.altair_chart(line(norm, ["kospi", "kosdaq"], ["코스피", "코스닥"], "코스피 vs 코스닥 (시작=100)"), width="stretch")
    r.altair_chart(line(df, ["vkospi"], ["VKOSPI"], "코스피200 변동성지수 (VKOSPI)"), width="stretch")

    # ---------- 3) 금리 ----------
    st.subheader("금리")
    l, r = st.columns(2)
    l.altair_chart(line(df, ["y5", "y10"], ["국고 5년", "국고 10년"], "국고채 금리 (%)"), width="stretch")
    r.altair_chart(line(df, ["spread_bp"], ["10년-5년"], "장단기 금리차 (bp) — 0에 가까울수록 경기둔화 반영", zero=True), width="stretch")
    st.altair_chart(line(df, ["f5", "f10"], ["5년 국채선물 추종", "10년 국채선물"], "국채선물지수 (금리와 반대로 움직임)"), width="stretch")

    # ---------- 4) 옵션 수급 ----------
    st.subheader("코스피200 옵션 수급")
    l, r = st.columns(2)
    l.altair_chart(line(df, ["pcr", "pcr_5d"], ["풋/콜 비율", "5일 평균"], "풋/콜 비율 (1 이상 = 하락 대비 수요 우세)", zero=True), width="stretch")
    share = df[["call_frgn", "call_ind", "put_frgn", "put_ind"]].sum()
    tot_c, tot_p = df["call_total"].sum(), df["put_total"].sum()
    r.markdown("**기간 중 매수 주체 비중**")
    r.dataframe(
        pd.DataFrame(
            {"콜 매수": [share.call_frgn / tot_c, share.call_ind / tot_c],
             "풋 매수": [share.put_frgn / tot_p, share.put_ind / tot_p]},
            index=["외국인", "개인"],
        ).style.format("{:.0%}"),
        width="stretch",
    )
    r.caption("옵션 만기일(매월 둘째 목요일)에는 거래량이 급증하고 다음 날 급감하니 해석에 주의")

    # ---------- 5) 개인 수급 ----------
    st.subheader("개인 순매수 (KRX 코스피, 억원)")
    bars = (
        alt.Chart(df, title="일별 개인 순매수")
        .mark_bar()
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%y.%m")),
            y=alt.Y("ind_net:Q", title="억원"),
            color=alt.condition(alt.datum.ind_net > 0, alt.value("#d9534f"), alt.value("#2b7bba")),
            tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), alt.Tooltip("ind_net:Q", format=",.0f")],
        )
        .properties(height=260)
    )
    l, r = st.columns(2)
    l.altair_chart(bars, width="stretch")
    cum = df[["date"]].copy()
    cum["개인누적"] = df["ind_net"].cumsum()
    cum["코스피"] = df["kospi"]
    base = alt.Chart(cum).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%y.%m")))
    dual = alt.layer(
        base.mark_area(opacity=0.3, color="#d9534f").encode(y=alt.Y("개인누적:Q", title="개인 누적(억원)")),
        base.mark_line(color="#333").encode(y=alt.Y("코스피:Q", title="코스피", scale=alt.Scale(zero=False))),
    ).resolve_scale(y="independent").properties(title="개인 누적 순매수 vs 코스피", height=260)
    r.altair_chart(dual, width="stretch")

    with st.expander("원자료 보기 / 내려받기"):
        st.dataframe(df_all.sort_values("date", ascending=False), width="stretch")
        st.download_button("CSV 내려받기", df_all.to_csv(index=False).encode("utf-8-sig"), "krx_market.csv")
