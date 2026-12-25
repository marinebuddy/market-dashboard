# ============================================================
# 국내 시장 체온계 화면
# 데이터: data/public_market.csv (공공데이터포털 지수·파생 + 한국은행 ECOS 국고채 금리)
#        + data/krx_market.csv (투자자별 옵션 매수·개인 순매수, 2026-12-18까지만: KRX 자동수집 금지로 중단)
# app.py가 이 파일의 show() 함수를 불러서 화면을 그림
# ============================================================

from pathlib import Path

import public_data
import altair as alt
import pandas as pd
import streamlit as st

DATA_FILE = Path(__file__).parent / "data" / "krx_market.csv"
PUB_FILE = Path(__file__).parent / "data" / "public_market.csv"
INVESTOR_COLS = ["call_inst", "call_corp", "call_ind", "call_frgn", "put_inst", "put_corp", "put_ind", "put_frgn", "ind_net"]
PERIOD_DAYS = {"1개월": 22, "3개월": 66, "6개월": 132, "1년": 260, "전체": 100000}


@st.cache_data(ttl=600)
def load_data():
    pub = pd.read_csv(PUB_FILE, parse_dates=["date"])
    krx = pd.read_csv(DATA_FILE, parse_dates=["date"])[["date", "call_total", "put_total"] + INVESTOR_COLS]
    df = pub.merge(krx, on="date", how="left").sort_values("date").reset_index(drop=True)
    for c in ["f5", "f10", "y5", "y10"]:
        if c not in df:
            df[c] = float("nan")
    df["spread_bp"] = (df["y10"] - df["y5"]) * 100          # 10년-5년 금리차 (bp)
    df["pcr"] = df["put_vol"] / df["call_vol"]               # 풋/콜 비율 (거래량 기준)
    df["pcr_5d"] = df["put_vol"].rolling(5).mean() / df["call_vol"].rolling(5).mean()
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
    public_data.update_button("kr_temp_update")
    df_all = load_data()
    inv = df_all.dropna(subset=["ind_net"])                  # 투자자별 자료는 12/18까지
    inv_last = inv["date"].iloc[-1]
    st.caption(f"{public_data.SOURCE_NOTE} · {public_data.ECOS_NOTE} · "
               f"투자자별 자료는 KRX 정보데이터시스템({inv_last:%Y-%m-%d}까지)")

    period = st.sidebar.selectbox("기간", list(PERIOD_DAYS), index=3, key="kr_period")
    df = df_all.tail(PERIOD_DAYS[period])

    # ---------- 1) 핵심 숫자 ----------
    a, b = df_all.iloc[-1], df_all.iloc[-2]
    yd = df_all.dropna(subset=["y10"])                       # 금리는 ECOS 키가 없으면 비어 있을 수 있음
    ya, yb = yd.iloc[-1], yd.iloc[-2]
    c = st.columns(6)
    metric(c[0], "코스피", a.kospi, b.kospi)
    metric(c[1], "코스닥", a.kosdaq, b.kosdaq)
    metric(c[2], "VKOSPI", a.vkospi, b.vkospi, inverse=False)       # 변동성 상승 = 빨강 아님
    metric(c[3], "국고 10년", ya.y10, yb.y10, fmt="{:.3f}", unit="%", inverse=False)
    metric(c[4], "10년-5년", ya.spread_bp, yb.spread_bp, fmt="{:.1f}", unit="bp", inverse=False)
    c[5].metric(f"개인 순매수 ({inv_last:%m/%d})", f"{inv['ind_net'].iloc[-1]:,.0f}억",
                f"5일 합계 {inv['ind_net'].tail(5).sum():+,.0f}억", delta_color="off")
    st.caption(f"기준일 {a.date:%Y-%m-%d}" + (f" · 국고채 금리는 {ya.date:%Y-%m-%d}" if ya.date != a.date else ""))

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
    if df_all["y10"].tail(1).isna().any():
        st.info("국고채 금리 최신값이 비어 있습니다. Streamlit Secrets에 ECOS_KEY(한국은행 경제통계시스템 무료 키)를 넣으면 업데이트 때 함께 받아옵니다.")
    l, r = st.columns(2)
    l.altair_chart(line(df, ["y5", "y10"], ["국고 5년", "국고 10년"], "국고채 금리 (%)"), width="stretch")
    r.altair_chart(line(df, ["spread_bp"], ["10년-5년"], "장단기 금리차 (bp) — 0에 가까울수록 경기둔화 반영", zero=True), width="stretch")
    st.altair_chart(line(df, ["f5", "f10"], ["5년 국채선물 추종", "10년 국채선물"], "국채선물지수 (금리와 반대로 움직임)"), width="stretch")

    # ---------- 4) 옵션 수급 ----------
    st.subheader("코스피200 옵션 수급")
    l, r = st.columns(2)
    l.altair_chart(line(df, ["pcr", "pcr_5d"], ["풋/콜 비율", "5일 평균"], "풋/콜 비율 (1 이상 = 하락 대비 수요 우세)", zero=True), width="stretch")
    di = df.dropna(subset=["call_total"])
    share = di[["call_frgn", "call_ind", "put_frgn", "put_ind"]].sum()
    tot_c, tot_p = di["call_total"].sum(), di["put_total"].sum()
    r.markdown(f"**기간 중 매수 주체 비중** (KRX, {inv_last:%m/%d}까지)")
    r.dataframe(
        pd.DataFrame(
            {"콜 매수": [share.call_frgn / tot_c, share.call_ind / tot_c],
             "풋 매수": [share.put_frgn / tot_p, share.put_ind / tot_p]},
            index=["외국인", "개인"],
        ).style.format("{:.0%}"),
        width="stretch",
    )
    r.caption("옵션 만기일(매월 둘째 목요일)에는 거래량이 급증하고 다음 날 급감하니 해석에 주의. "
              "투자자별 매수 비중은 공공데이터에 없어 KRX 자동수집 금지(2026-12-25) 이후 갱신되지 않습니다.")

    # ---------- 5) 개인 수급 ----------
    st.subheader("개인 순매수 (KRX 코스피, 억원)")
    st.caption(f"{inv_last:%Y-%m-%d}까지 고정 — 무료 공공 출처가 없어 KRX 자동수집 금지 이후 갱신이 멈췄습니다.")
    dfi = df[df["date"] <= inv_last]
    bars = (
        alt.Chart(dfi, title="일별 개인 순매수")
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
    cum = dfi[["date"]].copy()
    cum["개인누적"] = dfi["ind_net"].cumsum()
    cum["코스피"] = dfi["kospi"]
    base = alt.Chart(cum).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%y.%m")))
    dual = alt.layer(
        base.mark_area(opacity=0.3, color="#d9534f").encode(y=alt.Y("개인누적:Q", title="개인 누적(억원)")),
        base.mark_line(color="#333").encode(y=alt.Y("코스피:Q", title="코스피", scale=alt.Scale(zero=False))),
    ).resolve_scale(y="independent").properties(title="개인 누적 순매수 vs 코스피", height=260)
    r.altair_chart(dual, width="stretch")

    with st.expander("원자료 보기 / 내려받기"):
        st.dataframe(df_all.sort_values("date", ascending=False), width="stretch")
        st.download_button("CSV 내려받기", df_all.to_csv(index=False).encode("utf-8-sig"), "market_thermometer.csv")
