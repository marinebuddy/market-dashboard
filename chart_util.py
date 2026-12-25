# 시장 지표 화면에서 쓰는 큰 선 차트 (세로축을 0이 아닌 데이터 범위에 맞춰 움직임이 잘 보이게)
import altair as alt
import pandas as pd


def big_line(data, height=360):
    df = data.to_frame() if isinstance(data, pd.Series) else data.copy()
    df = df.reset_index()
    df.columns = ["date"] + list(df.columns[1:])
    long = df.melt("date", var_name="항목", value_name="값").dropna()
    enc = dict(
        x=alt.X("date:T", title=None),
        y=alt.Y("값:Q", title=None, scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("date:T", format="%Y-%m-%d"), "항목:N", alt.Tooltip("값:Q", format=",.2f")],
    )
    if long["항목"].nunique() > 1:
        enc["color"] = alt.Color("항목:N", legend=alt.Legend(orient="top", title=None))
    return alt.Chart(long).mark_line().encode(**enc).properties(height=height)
