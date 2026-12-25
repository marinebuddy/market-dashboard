# ============================================================
# 미국 피어앤그리드 화면
# Colab 코드의 계산·그래프 함수는 그대로 두고,
# 화면에 보여주는 부분만 Streamlit용으로 바꾼 파일
#   plt.show()  ->  st.pyplot(fig)
#   print(...)  ->  st.metric / st.dataframe / st.info
# ============================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np

plt.rcParams['axes.unicode_minus'] = False

# 색상
COL_FG_INDEX = '#1565C0'
COL_FG_EMA20 = '#F57C00'
COL_OSC = '#6A5ACD'
COL_PRICE = '#555555'
GRID_ALPHA = 0.30

TICKERS = ['^GSPC', '^IXIC', '^VIX', '^TNX', '^FVX', 'HYG', 'IEF', 'QQQ', 'SPY']

REQUIRED_COLS = ['S&P500', 'NASDAQ', 'VIX', '10Y', '5Y', 'HYG', 'IEF', 'QQQ', 'SPY']


# ============================================================
# 1) 데이터 다운로드 (1시간 동안 저장해 두고 다시 씀)
# ============================================================

@st.cache_data(ttl=3600)
def load_data():
    raw = yf.download(
        TICKERS,
        start='2024-01-01',
        auto_adjust=False,
        progress=False,
        group_by='column'
    )

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)
        if 'Close' in level0:
            data = raw['Close'].copy()
        elif 'Close' in level1:
            data = raw.xs('Close', axis=1, level=1).copy()
        else:
            raise KeyError('yfinance 결과에서 Close 컬럼을 찾을 수 없습니다.')
    else:
        data = raw.copy()

    data = data.rename(
        columns={
            '^GSPC': 'S&P500',
            '^IXIC': 'NASDAQ',
            '^VIX': 'VIX',
            '^TNX': '10Y',
            '^FVX': '5Y'
        }
    )

    missing_cols = [col for col in REQUIRED_COLS if col not in data.columns]
    if missing_cols:
        raise KeyError(f'다운로드되지 않은 컬럼이 있습니다: {missing_cols}')

    data = data[REQUIRED_COLS].copy()
    for col in REQUIRED_COLS:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data = data.replace([np.inf, -np.inf], np.nan)
    return data


# ============================================================
# 2) 계산 함수 (Colab 코드 그대로)
# ============================================================

def calculate_rsi(
    series,
    window=10
):
    delta = series.diff()

    gain = (
        delta.where(delta > 0, 0)
        .rolling(window=window)
        .mean()
    )

    loss = (
        -delta.where(delta < 0, 0)
        .rolling(window=window)
        .mean()
    )

    rs = (
        gain
        / loss.replace(0, np.nan)
    )

    rsi = (
        100
        - (100 / (1 + rs))
    )

    rsi.loc[
        (loss == 0)
        & (gain > 0)
    ] = 100

    return rsi


# ============================================================
# 3) MACD 함수
# ============================================================

def calculate_macd_components(
    series
):
    ema12 = (
        series
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )

    ema26 = (
        series
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )

    macd = ema12 - ema26

    signal = (
        macd
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    oscillator = macd - signal

    return macd, signal, oscillator


def calculate_macd(
    df,
    column
):
    _, _, oscillator = (
        calculate_macd_components(
            df[column]
        )
    )

    return oscillator


def calculate_fear_greed(
    df,
    index_col,
    label
):
    """
    Yahoo에서 충분히 제공되는 데이터만 사용:
    - 125일 Momentum
    - RSI(10)
    - VIX
    - Risk Appetite (HYG / IEF)

    10Y / 5Y 금리 스프레드는 현재 Yahoo 장기 데이터가
    부족하므로 Fear & Greed 계산에서 제외한다.

    4개 지표를 동일가중 25%로 계산한다.
    결측값은 채우지 않고 실제 값이 존재하는 날짜만 사용한다.
    """

    result = df.copy()

    output_cols = [
        f'{label}_125MA',
        f'{label}_Momentum',
        f'{label}_RSI',
        f'{label}_VIX',
        f'{label}_RiskAppetite',
        f'{label}_FGI',
        f'{label}_FG_Score',
        f'{label}_FG_EMA20',
        f'{label}_FG_EMA20_Score',
        f'{label}_MACD',
        f'{label}_Signal',
        f'{label}_Oscillator'
    ]

    for col in output_cols:
        result[col] = np.nan

    # 지수 가격이 실제로 있는 날짜만 사용
    price_work = (
        result[[index_col]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[index_col])
        .copy()
    )

    if price_work.empty:
        return result

    # 125일 Momentum
    price_work[f'{label}_125MA'] = (
        price_work[index_col]
        .rolling(window=125)
        .mean()
    )

    price_work[f'{label}_Momentum'] = (
        (
            price_work[index_col]
            - price_work[f'{label}_125MA']
        )
        / price_work[f'{label}_125MA']
        * 100
    )

    # RSI 10
    price_work[f'{label}_RSI'] = (
        calculate_rsi(
            price_work[index_col],
            window=10
        )
    )

    result.loc[
        price_work.index,
        f'{label}_125MA'
    ] = price_work[f'{label}_125MA']

    result.loc[
        price_work.index,
        f'{label}_Momentum'
    ] = price_work[f'{label}_Momentum']

    result.loc[
        price_work.index,
        f'{label}_RSI'
    ] = price_work[f'{label}_RSI']

    # VIX
    result[f'{label}_VIX'] = result['VIX']

    # Risk Appetite
    result[f'{label}_RiskAppetite'] = (
        result['HYG']
        / result['IEF'].replace(0, np.nan)
    )

    # 금리 스프레드 제외: 4개 지표만 사용
    feature_cols = [
        f'{label}_Momentum',
        f'{label}_RSI',
        f'{label}_VIX',
        f'{label}_RiskAppetite'
    ]

    valid = (
        result[feature_cols]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=feature_cols)
        .copy()
    )

    if valid.empty:
        return result

    scaler = MinMaxScaler()

    scaled = scaler.fit_transform(
        valid[feature_cols]
    )

    scaled_cols = [
        f'{label}_Momentum_Scaled',
        f'{label}_RSI_Scaled',
        f'{label}_VIX_Scaled',
        f'{label}_RiskAppetite_Scaled'
    ]

    scaled_df = pd.DataFrame(
        scaled,
        index=valid.index,
        columns=scaled_cols
    )

    # 4개 지표 동일가중 25%
    fgi = (
        scaled_df[f'{label}_Momentum_Scaled'] * 0.25
        + scaled_df[f'{label}_RiskAppetite_Scaled'] * 0.25
        + (1 - scaled_df[f'{label}_VIX_Scaled']) * 0.25
        + scaled_df[f'{label}_RSI_Scaled'] * 0.25
    )

    fg_series = pd.Series(
        fgi,
        index=valid.index,
        name=f'{label}_FGI'
    )

    # EMA20
    fg_ema20 = (
        fg_series
        .ewm(
            span=20,
            adjust=False
        )
        .mean()
    )

    # 기존 정상 코드와 같은 MACD / Signal / Oscillator
    macd, signal, oscillator = (
        calculate_macd_components(
            fg_series
        )
    )

    result.loc[
        valid.index,
        f'{label}_FGI'
    ] = fg_series

    result.loc[
        valid.index,
        f'{label}_FG_Score'
    ] = fg_series * 100

    result.loc[
        valid.index,
        f'{label}_FG_EMA20'
    ] = fg_ema20

    result.loc[
        valid.index,
        f'{label}_FG_EMA20_Score'
    ] = fg_ema20 * 100

    result.loc[
        valid.index,
        f'{label}_MACD'
    ] = macd

    result.loc[
        valid.index,
        f'{label}_Signal'
    ] = signal

    result.loc[
        valid.index,
        f'{label}_Oscillator'
    ] = oscillator

    return result


def add_super_ma_gap(
    df,
    price_col,
    label,
    windows=(20, 60, 120, 200)
):
    """
    해당 가격 데이터가 실제로 존재하는 날짜만 사용해
    SuperMA와 Gap%를 계산한다.
    """

    result = df.copy()

    price = (
        result[[price_col]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[price_col])
        .copy()
    )

    for window in windows:
        price[f'{label}_MA{window}'] = (
            price[price_col]
            .rolling(window=window, min_periods=window)
            .mean()
        )

    ma_cols = [
        f'{label}_MA{window}'
        for window in windows
    ]

    # 200일선까지 실제로 존재하는 구간에서만 SuperMA 계산
    price[f'{label}_SuperMA'] = (
        price[ma_cols]
        .mean(axis=1, skipna=False)
    )

    price[f'{label}_GapPct'] = (
        (
            price[price_col]
            - price[f'{label}_SuperMA']
        )
        / price[f'{label}_SuperMA']
        * 100
    )

    for col in ma_cols + [
        f'{label}_SuperMA',
        f'{label}_GapPct'
    ]:
        result[col] = np.nan
        result.loc[price.index, col] = price[col]

    return result


def add_impulse_components(
    df,
    price_col,
    label
):
    """
    해당 가격이 존재하는 날짜만 사용해 Elder Impulse 구성값 계산.
    """

    result = df.copy()

    work = (
        result[[price_col]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[price_col])
        .copy()
    )

    work[f'{label}_EMA13'] = (
        work[price_col]
        .ewm(
            span=13,
            adjust=False
        )
        .mean()
    )

    work[f'{label}_MACD_Hist'] = (
        calculate_macd(
            work,
            price_col
        )
    )

    result[f'{label}_EMA13'] = np.nan
    result[f'{label}_MACD_Hist'] = np.nan

    result.loc[
        work.index,
        f'{label}_EMA13'
    ] = work[f'{label}_EMA13']

    result.loc[
        work.index,
        f'{label}_MACD_Hist'
    ] = work[f'{label}_MACD_Hist']

    return result


def get_impulse_colors(
    df,
    ema_col,
    macd_col
):
    colors = []

    ema = df[ema_col]
    macd = df[macd_col]

    for i in range(len(df)):
        if i == 0:
            colors.append('gray')
            continue

        ema_up = (
            ema.iloc[i]
            > ema.iloc[i - 1]
        )

        ema_down = (
            ema.iloc[i]
            < ema.iloc[i - 1]
        )

        macd_up = (
            macd.iloc[i]
            > macd.iloc[i - 1]
        )

        macd_down = (
            macd.iloc[i]
            < macd.iloc[i - 1]
        )

        if ema_up and macd_up:
            colors.append('green')

        elif ema_down and macd_down:
            colors.append('red')

        else:
            colors.append('blue')

    return colors


def add_td_setup_counts(
    df,
    price_col,
    label
):
    """
    가격이 존재하는 거래일만 이어 붙여 TD Setup 계산.
    """

    result = df.copy()

    work = (
        result[[price_col]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[price_col])
        .copy()
    )

    n = len(work)

    sell = np.zeros(n)
    buy = np.zeros(n)

    prices = work[price_col].to_numpy()

    for i in range(n):

        # Sell Setup
        if (
            i >= 4
            and np.isfinite(prices[i])
            and np.isfinite(prices[i - 4])
            and prices[i] > prices[i - 4]
        ):
            sell[i] = sell[i - 1] + 1
        else:
            sell[i] = 0

        # Buy Setup
        if (
            i >= 2
            and np.isfinite(prices[i])
            and np.isfinite(prices[i - 2])
            and prices[i] < prices[i - 2]
        ):
            buy[i] = buy[i - 1] + 1
        else:
            buy[i] = 0

    work[f'{label}_TD_SellSetup'] = sell
    work[f'{label}_TD_BuySetup'] = buy

    result[f'{label}_TD_SellSetup'] = np.nan
    result[f'{label}_TD_BuySetup'] = np.nan

    result.loc[
        work.index,
        f'{label}_TD_SellSetup'
    ] = work[f'{label}_TD_SellSetup']

    result.loc[
        work.index,
        f'{label}_TD_BuySetup'
    ] = work[f'{label}_TD_BuySetup']

    return result


# ============================================================
# 3) 그래프 함수 (Colab 코드에서 plt.show()만 st.pyplot으로 변경)
# ============================================================

def plot_fear_greed_combined(
    df,
    label,
    price_col,
    market_name
):
    required = [
        f'{label}_FG_Score',
        f'{label}_FG_EMA20_Score',
        f'{label}_Oscillator',
        price_col
    ]

    chart_df = (
        df
        .dropna(
            subset=required
        )
        .copy()
    )

    if chart_df.empty:
        st.info(
            f'{market_name}: '
            f'그래프로 표시할 데이터가 없습니다.'
        )
        return

    fig, ax_fg = plt.subplots(
        figsize=(16, 8)
    )

    fig.subplots_adjust(
        right=0.82
    )

    # ----------------------------------
    # 왼쪽 축: F&G Index + EMA20
    # ----------------------------------

    line_fg, = ax_fg.plot(
        chart_df.index,
        chart_df[
            f'{label}_FG_Score'
        ],
        color=COL_FG_INDEX,
        linewidth=2.5,
        label='Fear & Greed Index'
    )

    line_ema, = ax_fg.plot(
        chart_df.index,
        chart_df[
            f'{label}_FG_EMA20_Score'
        ],
        color=COL_FG_EMA20,
        linewidth=2.1,
        label='F&G EMA20'
    )

    ax_fg.set_ylim(
        0,
        100
    )

    ax_fg.set_ylabel(
        'Fear & Greed Index',
        color=COL_FG_INDEX
    )

    ax_fg.tick_params(
        axis='y',
        labelcolor=COL_FG_INDEX
    )

    for level in [20, 50, 80]:
        ax_fg.axhline(
            level,
            color='gray',
            linestyle='--',
            linewidth=0.8,
            alpha=0.5,
            label='_nolegend_'
        )

    ax_fg.grid(
        True,
        alpha=GRID_ALPHA
    )

    ax_fg.set_xlabel('Date')


    # ----------------------------------
    # 오른쪽 축 1: 시장 지수
    # ----------------------------------

    ax_price = ax_fg.twinx()

    line_price, = ax_price.plot(
        chart_df.index,
        chart_df[price_col],
        color=COL_PRICE,
        linewidth=1.5,
        alpha=0.50,
        label=market_name
    )

    ax_price.set_ylabel(
        market_name,
        color=COL_PRICE
    )

    ax_price.tick_params(
        axis='y',
        labelcolor=COL_PRICE
    )


    # ----------------------------------
    # 오른쪽 축 2: Oscillator
    # ----------------------------------

    ax_osc = ax_fg.twinx()

    ax_osc.spines[
        'right'
    ].set_position(
        ('axes', 1.11)
    )

    line_osc, = ax_osc.plot(
        chart_df.index,
        chart_df[
            f'{label}_Oscillator'
        ],
        color=COL_OSC,
        linewidth=2.0,
        label='Fear & Greed Oscillator'
    )

    ax_osc.axhline(
        0,
        color=COL_OSC,
        linewidth=0.9,
        alpha=0.7,
        label='_nolegend_'
    )

    ax_osc.set_ylabel(
        'Oscillator',
        color=COL_OSC
    )

    ax_osc.tick_params(
        axis='y',
        labelcolor=COL_OSC
    )


    # ----------------------------------
    # 최신값
    # ----------------------------------

    latest = chart_df.iloc[-1]

    latest_fg = (
        latest[
            f'{label}_FG_Score'
        ]
    )

    latest_ema = (
        latest[
            f'{label}_FG_EMA20_Score'
        ]
    )

    latest_osc = (
        latest[
            f'{label}_Oscillator'
        ]
    )


    # ----------------------------------
    # 범례
    # ----------------------------------

    lines = [
        line_fg,
        line_ema,
        line_osc,
        line_price
    ]

    labels = [
        line.get_label()
        for line in lines
    ]

    ax_fg.legend(
        lines,
        labels,
        loc='upper left',
        ncol=2,
        frameon=True
    )


    # ----------------------------------
    # 제목
    # ----------------------------------

    ax_fg.set_title(
        f'{market_name} – '
        f'Fear & Greed Index + EMA20 + Oscillator\n'
        f'Fear & Greed {latest_fg:.1f} | '
        f'EMA20 {latest_ema:.1f} | '
        f'Oscillator {latest_osc:.4f}',
        fontsize=14
    )

    st.pyplot(fig)
    plt.close(fig)


def plot_super_ma_gap(
    df,
    price_col,
    label,
    title
):
    chart_df = df.dropna(
        subset=[
            price_col,
            f'{label}_SuperMA',
            f'{label}_GapPct'
        ]
    ).copy()

    if chart_df.empty:
        st.info(
            f'{title}: 표시할 데이터가 없습니다.'
        )
        return

    fig, ax1 = plt.subplots(
        figsize=(14, 7)
    )

    ax1.plot(
        chart_df.index,
        chart_df[price_col],
        label=f'{label} Price',
        color='black'
    )

    ax1.plot(
        chart_df.index,
        chart_df[
            f'{label}_SuperMA'
        ],
        label=(
            f'{label} SuperMA '
            f'(20/60/120/200 avg)'
        ),
        linestyle='--',
        color='orange'
    )

    ax1.set_ylabel(
        f'{label} Price'
    )

    ax1.grid(True)

    ax2 = ax1.twinx()

    ax2.plot(
        chart_df.index,
        chart_df[
            f'{label}_GapPct'
        ],
        label=(
            f'{label} Gap% '
            f'vs SuperMA'
        ),
        color='purple',
        alpha=0.7
    )

    ax2.set_ylabel(
        'Gap %',
        color='purple'
    )

    lines1, labels1 = (
        ax1.get_legend_handles_labels()
    )

    lines2, labels2 = (
        ax2.get_legend_handles_labels()
    )

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc='upper left'
    )

    plt.title(title)

    st.pyplot(fig)
    plt.close(fig)


def plot_impulse(
    df,
    price_col,
    ema_col,
    macd_col,
    title
):
    chart_df = df.dropna(
        subset=[
            price_col,
            ema_col,
            macd_col
        ]
    ).copy()

    if chart_df.empty:
        st.info(
            f'{title}: 표시할 데이터가 없습니다.'
        )
        return

    impulse_colors = (
        get_impulse_colors(
            chart_df,
            ema_col,
            macd_col
        )
    )

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    ax.plot(
        chart_df.index,
        chart_df[price_col],
        color='black',
        label=f'{price_col} Price'
    )

    ax.scatter(
        chart_df.index,
        chart_df[price_col],
        c=impulse_colors,
        s=20,
        label='Impulse'
    )

    ax.set_ylabel(
        f'{price_col} Price'
    )

    ax.grid(True)

    ax.legend(
        loc='upper left'
    )

    plt.title(title)

    st.pyplot(fig)
    plt.close(fig)


def plot_td_setup(
    df,
    price_col,
    label,
    title
):
    sell_col = (
        f'{label}_TD_SellSetup'
    )

    buy_col = (
        f'{label}_TD_BuySetup'
    )

    chart_df = df.dropna(
        subset=[
            price_col,
            sell_col,
            buy_col
        ]
    ).copy()

    if chart_df.empty:
        st.info(
            f'{title}: 표시할 데이터가 없습니다.'
        )
        return

    fig, ax1 = plt.subplots(
        figsize=(14, 7)
    )

    line_price, = ax1.plot(
        chart_df.index,
        chart_df[price_col],
        color='black',
        label=f'{label} Price'
    )

    ax1.set_ylabel(
        f'{label} Price',
        color='black'
    )

    ax1.tick_params(
        axis='y',
        labelcolor='black'
    )

    ax1.grid(True)


    ax2 = ax1.twinx()

    line_sell, = ax2.plot(
        chart_df.index,
        chart_df[sell_col],
        color='red',
        label='TD Sell Setup'
    )

    line_buy, = ax2.plot(
        chart_df.index,
        chart_df[buy_col],
        color='blue',
        label='TD Buy Setup'
    )

    ax2.set_ylabel(
        'TD Setup Count',
        color='gray'
    )

    ax2.tick_params(
        axis='y',
        labelcolor='gray'
    )

    max_td = (
        chart_df[
            [
                sell_col,
                buy_col
            ]
        ]
        .max()
        .max()
    )

    ax2.set_ylim(
        0,
        max_td + 2
    )

    lines = [
        line_price,
        line_sell,
        line_buy
    ]

    ax1.legend(
        lines,
        [
            line.get_label()
            for line in lines
        ],
        loc='upper left'
    )

    plt.title(title)

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 4) 전체 계산을 한 번에 실행
# ============================================================

def build_all(data):
    data = data.copy()
    data['Risk_Appetite'] = data['HYG'] / data['IEF'].replace(0, np.nan)
    data = calculate_fear_greed(data, index_col='S&P500', label='SPX')
    data = calculate_fear_greed(data, index_col='NASDAQ', label='NDX')
    for label in ['QQQ', 'SPY']:
        data = add_super_ma_gap(data, price_col=label, label=label)
        data = add_impulse_components(data, price_col=label, label=label)
        data = add_td_setup_counts(data, price_col=label, label=label)
    return data


# ============================================================
# 5) 최신 수치를 숫자 카드로 표시 (Colab의 print 부분)
# ============================================================

def show_latest_fear_greed(df, label, market_name, price_col):
    required = [
        f'{label}_FG_Score',
        f'{label}_FG_EMA20_Score',
        f'{label}_Oscillator',
        price_col
    ]
    valid = df.dropna(subset=required)
    if valid.empty:
        st.info(f'{market_name}: 계산 가능한 데이터가 없습니다.')
        return
    latest = valid.iloc[-1]
    st.caption(f'{market_name} · 기준일 {latest.name.strftime("%Y-%m-%d")}')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(market_name, f'{latest[price_col]:,.2f}')
    c2.metric('Fear & Greed', f'{latest[f"{label}_FG_Score"]:.1f}')
    c3.metric('F&G EMA20', f'{latest[f"{label}_FG_EMA20_Score"]:.1f}')
    c4.metric('Oscillator', f'{latest[f"{label}_Oscillator"]:.4f}')


# ============================================================
# 6) 화면 구성: app.py가 이 함수를 불러서 화면을 그림
# ============================================================

def show():
    st.title('미국 피어앤그리드')
    st.caption(
        '125일 모멘텀 · RSI 10일 · VIX · Risk Appetite(HYG/IEF) 동일가중 '
        '+ EMA20 + Oscillator'
    )

    # Colab의 DISPLAY_MONTHS를 사이드바 선택 상자로 바꿈
    display_months = st.sidebar.selectbox(
        '그래프 표시 기간',
        [6, 12, 18],
        format_func=lambda m: f'최근 {m}개월'
    )

    try:
        data = build_all(load_data())
    except Exception as error:
        st.error(f'데이터를 불러오지 못했습니다: {error}')
        return

    cutoff_date = data.index.max() - pd.DateOffset(months=display_months)
    recent = data[data.index >= cutoff_date].copy()

    show_latest_fear_greed(data, 'SPX', 'S&P500', 'S&P500')
    show_latest_fear_greed(data, 'NDX', 'NASDAQ', 'NASDAQ')

    tab_fg, tab_ma, tab_impulse, tab_td = st.tabs(
        ['Fear & Greed', 'SuperMA · 괴리율', 'Elder Impulse', 'DeMark TD Setup']
    )

    with tab_fg:
        plot_fear_greed_combined(recent, label='SPX', price_col='S&P500', market_name='S&P500')
        plot_fear_greed_combined(recent, label='NDX', price_col='NASDAQ', market_name='NASDAQ')

    with tab_ma:
        for label in ['QQQ', 'SPY']:
            plot_super_ma_gap(
                recent, price_col=label, label=label,
                title=f'{label} vs SuperMA and Gap% (Last {display_months} Months)'
            )

    with tab_impulse:
        for label in ['QQQ', 'SPY']:
            plot_impulse(
                recent, price_col=label,
                ema_col=f'{label}_EMA13', macd_col=f'{label}_MACD_Hist',
                title=f'{label} Price with Elder Impulse System (Last {display_months} Months)'
            )

    with tab_td:
        for label in ['SPY', 'QQQ']:
            plot_td_setup(
                recent, price_col=label, label=label,
                title=f'{label} Price with DeMark TD Setup Counts (Last {display_months} Months)'
            )

    # Colab에서 print로 찍던 데이터 상태 확인
    with st.expander('데이터 상태 확인'):
        st.write(f'전체 기간: {data.index.min().date()} ~ {data.index.max().date()} · 전체 행 수: {len(data)}')
        st.write('각 데이터 유효값 개수')
        st.dataframe(data[REQUIRED_COLS].notna().sum().rename('유효값 개수'))
        st.write('최근 데이터')
        st.dataframe(data[REQUIRED_COLS].tail())


# ============================================================
# 7) 국내 피어앤그리드 (코스피 · 코스닥) — 원본 Colab 코드(안2 + MA60) 그대로
#    - 125일 모멘텀, RSI 10일, VKOSPI(역), Put/Call(역) 각 20%
#    - 국채선물지수 차이(10년 - 5년 추종) 10%, 국고채 10년-5년 금리차 10%
#    - 전체 표본 Min-Max (사후 비교용), EMA20, MACD 오실레이터
#    - Put/Call = 풋 매수량 5일 평균 / 콜 매수량 5일 평균 (엑셀 '최근월물 PUT/CALL ATM' 열과 동일)
#    - 시장 국면: 지수 MA60 상회/이하, 반대 국면 3거래일 연속이면 전환
# ============================================================

from pathlib import Path
from matplotlib.patches import Patch
from matplotlib.dates import MonthLocator, DateFormatter

KR_CSV = Path(__file__).parent / 'data' / 'krx_market.csv'
REGIME_MA = 60
REGIME_CONFIRM_DAYS = 3


@st.cache_data(ttl=600)
def load_korea_data():
    k = pd.read_csv(KR_CSV, parse_dates=['date']).set_index('date').sort_index()
    return pd.DataFrame({
        'KOSPI': k['kospi'], 'KOSDAQ': k['kosdaq'], 'VKOSPI': k['vkospi'],
        'F5': k['f5'], 'F10': k['f10'], 'Y5': k['y5'], 'Y10': k['y10'],
        'CALL5': k['call_total'].rolling(5, min_periods=1).mean(),
        'PUT5': k['put_total'].rolling(5, min_periods=1).mean(),
    })


PUB_CSV = Path(__file__).parent / 'data' / 'public_market.csv'


@st.cache_data(ttl=600)
def load_korea_public():
    """공공데이터(+ 12/18까지 KRX) 기반 데이터: 지수, VKOSPI, 코스피200 옵션 콜·풋 거래량"""
    k = pd.read_csv(PUB_CSV, parse_dates=['date']).set_index('date').sort_index()
    return pd.DataFrame({
        'KOSPI': k['kospi'], 'KOSDAQ': k['kosdaq'], 'VKOSPI': k['vkospi'],
        'CALL5': k['call_vol'].rolling(5, min_periods=1).mean(),
        'PUT5': k['put_vol'].rolling(5, min_periods=1).mean(),
    })


def calculate_fear_greed_kr(df, index_col, label, variant='C'):
    """variant='C' : 모멘텀·RSI·VKOSPI·풋콜 각 25% (공공데이터, 현재 사용)
       variant='orig': 원본 안2 (모멘텀·RSI·VKOSPI·풋콜 20%, 국채선물차·금리차 10%)
       + EMA20 + MACD 오실레이터 + MA60 국면(3거래일 확인)"""
    r = df.copy()
    px = r[index_col]
    ma125 = px.rolling(125).mean()
    feats = {
        'Momentum': (px - ma125) / ma125 * 100,
        'PutCall': r['PUT5'] / r['CALL5'].replace(0, np.nan),
        'Volatility': r['VKOSPI'],
        'RSI_10': calculate_rsi(px, window=10),
    }
    if variant == 'orig':
        feats['BondDiff'] = r['Y10'] - r['Y5']
        feats['FuturesDiff'] = r['F10'] - r['F5']
    feats = pd.DataFrame(feats).replace([np.inf, -np.inf], np.nan)
    valid = feats.dropna()

    for c in ['FG_Score', 'FG_EMA20_Score', 'Oscillator']:
        r[f'{label}_{c}'] = np.nan
    if not valid.empty:
        sc = pd.DataFrame(MinMaxScaler().fit_transform(valid), index=valid.index, columns=valid.columns)
        if variant == 'orig':
            fgi = (sc['Momentum'] * 0.20 + (1 - sc['PutCall']) * 0.20 + (1 - sc['Volatility']) * 0.20
                   + sc['BondDiff'] * 0.10 + sc['FuturesDiff'] * 0.10 + sc['RSI_10'] * 0.20)
        else:
            fgi = (sc['Momentum'] + (1 - sc['PutCall']) + (1 - sc['Volatility']) + sc['RSI_10']) * 0.25
        full = pd.Series(np.nan, index=r.index)
        full.loc[fgi.index] = fgi
        # 원본과 같이 NaN 포함 전체 열에 EMA/MACD 적용
        ema12 = full.ewm(span=12, adjust=False).mean()
        ema26 = full.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        osc = macd - macd.ewm(span=9, adjust=False).mean()
        r[f'{label}_FG_Score'] = full * 100
        r[f'{label}_FG_EMA20_Score'] = full.ewm(span=20, adjust=False).mean() * 100
        r[f'{label}_Oscillator'] = osc

    ma60 = px.rolling(REGIME_MA, min_periods=REGIME_MA).mean()
    state, streak, regimes = None, 0, []
    for close, ma in zip(px, ma60):
        if not (np.isfinite(close) and np.isfinite(ma)):
            regimes.append(None); streak = 0; continue
        raw = 'Bull' if close > ma else 'Bear'
        if state is None:
            state = raw
        elif raw == state:
            streak = 0
        else:
            streak += 1
            if streak >= REGIME_CONFIRM_DAYS:
                state, streak = raw, 0
        regimes.append(state)
    r[f'{label}_MA60'] = ma60
    r[f'{label}_Regime'] = regimes
    osc_valid = r.loc[r[f'{label}_FG_Score'].notna(), f'{label}_Oscillator'].dropna()
    r[f'{label}_P10'] = osc_valid.quantile(.10) if len(osc_valid) else np.nan
    r[f'{label}_P90'] = osc_valid.quantile(.90) if len(osc_valid) else np.nan
    return r


def plot_fear_greed_kr(df, label, price_col, market):
    fg, ema, oc = f'{label}_FG_Score', f'{label}_FG_EMA20_Score', f'{label}_Oscillator'
    df = df.copy()
    if df.empty or df[fg].dropna().empty:
        st.info(f'{market}: 표시할 데이터가 없습니다. (125거래일 필요)')
        return
    fig, ax_fg = plt.subplots(figsize=(18, 8))
    fig.subplots_adjust(left=.08, right=.80, bottom=.19, top=.85)

    dates = df.index.tolist()
    states = df[f'{label}_Regime'].fillna('Unknown').tolist()
    palette = {'Bull': '#DDF1E5', 'Bear': '#F7E1E4', 'Unknown': '#EEEEEE'}
    start, prev = dates[0], states[0]
    for date, state in zip(dates[1:], states[1:]):
        if state != prev:
            ax_fg.axvspan(start, date, color=palette[prev], alpha=.75, lw=0)
            start, prev = date, state
    ax_fg.axvspan(start, dates[-1] + pd.Timedelta(days=1), color=palette[prev], alpha=.75, lw=0)

    l_fg, = ax_fg.plot(df.index, df[fg], color=COL_FG_INDEX, lw=2.5, label='Fear & Greed')
    l_ema, = ax_fg.plot(df.index, df[ema].where(df[fg].notna()), color=COL_FG_EMA20, lw=2.1, label='F&G EMA20')
    ax_fg.set_ylim(0, 100)
    ax_fg.set_ylabel('Fear & Greed Index', color=COL_FG_INDEX)
    ax_fg.tick_params(axis='y', labelcolor=COL_FG_INDEX)
    for level in [20, 50, 80]:
        ax_fg.axhline(level, color='gray', ls='--', lw=.8, alpha=.5)
    ax_fg.grid(True, alpha=GRID_ALPHA)
    ax_fg.xaxis.set_major_locator(MonthLocator())
    ax_fg.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    ax_fg.set_xlim(dates[0], dates[-1] + pd.Timedelta(days=1))

    ax_price = ax_fg.twinx()
    l_price, = ax_price.plot(df.index, df[price_col], color='#777777', lw=1.6, alpha=.72, label=market)
    l_ma, = ax_price.plot(df.index, df[f'{label}_MA60'], color='#319C94', ls='--', lw=1.5, label=f'Price MA{REGIME_MA}')
    ax_price.set_ylabel(market, color='#777777')
    ax_price.tick_params(axis='y', labelcolor='#777777')

    ax_osc = ax_fg.twinx()
    ax_osc.spines['right'].set_position(('axes', 1.12))
    l_osc, = ax_osc.plot(df.index, df[oc].where(df[fg].notna()), color=COL_OSC, lw=2, label='Oscillator')
    ax_osc.axhline(0, color=COL_OSC, lw=.9, alpha=.7)
    ax_osc.axhline(df[f'{label}_P10'].iloc[-1], color='#2374C6', ls='--', lw=1, alpha=.85)
    ax_osc.axhline(df[f'{label}_P90'].iloc[-1], color='#D64545', ls='--', lw=1, alpha=.85)
    ax_osc.set_ylabel('Oscillator', color=COL_OSC)
    ax_osc.tick_params(axis='y', labelcolor=COL_OSC)

    latest = df.dropna(subset=[fg, oc]).iloc[-1]
    fig.suptitle(f'{market} | Option C (4 x 25%) + MA{REGIME_MA} ({REGIME_CONFIRM_DAYS}-day confirmation)', fontsize=18, y=.98)
    ax_fg.set_title(f"{latest.name:%Y-%m-%d}   Fear & Greed {latest[fg]:.1f} | EMA20 {latest[ema]:.1f} | "
                    f"Oscillator {latest[oc]:+.4f}", fontsize=13, pad=10)
    ax_fg.legend(handles=[l_fg, l_ema, l_osc, l_price, l_ma], loc='upper left', ncol=3, frameon=True)
    fig.legend(handles=[Patch(facecolor=palette[k], label=v) for k, v in
                        [('Bull', 'Bull regime'), ('Bear', 'Bear regime'), ('Unknown', 'Not available')]],
               loc='lower center', bbox_to_anchor=(.47, .09), ncol=3, frameon=False)
    fig.text(.08, .055, 'Option C: Momentum(125d), RSI(10d), VKOSPI, Put/Call(KOSPI200 options, 5d) 25% each. '
             'Source: FSC / data.go.kr (KOGL Type 1); KRX until 2026-12-18.', fontsize=10, color='#666666')
    fig.text(.08, .028, 'Dashed horizontal lines: full-sample oscillator P10/P90 (retrospective reference only). '
             'F&G requires 125 trading days.', fontsize=10, color='#666666')
    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------------------------------
# 원본 코드 13) Elder Impulse · 14) DeMark TD Setup · 16) 개인 항복 산점도
# ------------------------------------------------------------
KR_PRICE_COLOR = '#2F2F2F'
CAPITULATION_MIN_DAYS = 2
LABEL_RETURN_THRESHOLD = 5.0   # 수익률 절대값(%)이 이 이상이면 날짜 표시
LABEL_FLOW_THRESHOLD = 1.5     # 개인 순매수 절대값(조원)이 이 이상이면 날짜 표시


def add_kr_price_indicators(kr):
    kr = kr.copy()
    for lb in ['KOSPI', 'KOSDAQ']:
        px = kr[lb]
        kr[f'{lb}_EMA13'] = px.ewm(span=13, adjust=False).mean()
        macd = px.ewm(span=12, adjust=False).mean() - px.ewm(span=26, adjust=False).mean()
        kr[f'{lb}_MACD_Hist'] = macd - macd.ewm(span=9, adjust=False).mean()
        kr = add_td_setup_counts(kr, price_col=lb, label=lb)
    return kr


def plot_impulse_kr(df, lb, title):
    if df.empty:
        st.info(f'{title}: 표시할 데이터가 없습니다.')
        return
    colors = get_impulse_colors(df, f'{lb}_EMA13', f'{lb}_MACD_Hist')
    fig, ax = plt.subplots(figsize=(18, 7))
    ax.plot(df.index, df[lb], color=KR_PRICE_COLOR, lw=1.5)
    ax.scatter(df.index, df[lb], c=colors, s=20)
    ax.grid(True, alpha=GRID_ALPHA)
    ax.set_title(title)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    last = {'green': '초록 (상승 임펄스)', 'red': '빨강 (하락 임펄스)', 'blue': '파랑 (중립)'}.get(colors[-1], '-')
    st.caption(f'{lb} 최근 색: **{last}**')


def plot_td_kr(df, lb, title):
    if df.empty:
        st.info(f'{title}: 표시할 데이터가 없습니다.')
        return
    sell, buy = f'{lb}_TD_SellSetup', f'{lb}_TD_BuySetup'
    fig, ax = plt.subplots(figsize=(18, 7))
    l1, = ax.plot(df.index, df[lb], color=KR_PRICE_COLOR, lw=1.5, label=lb)
    ax.set_ylabel(lb, color=KR_PRICE_COLOR)
    ax.grid(True, alpha=GRID_ALPHA)
    ax2 = ax.twinx()
    l2, = ax2.plot(df.index, df[sell], color='red', lw=1.2, label='TD Sell Setup')
    l3, = ax2.plot(df.index, df[buy], color='blue', lw=1.2, label='TD Buy Setup')
    ax2.set_ylabel('TD Setup Count')
    ax2.set_ylim(0, float(df[[sell, buy]].max().max()) + 2)
    ax.legend([l1, l2, l3], [l.get_label() for l in [l1, l2, l3]], loc='upper left')
    ax.set_title(title)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f'{lb} 현재 카운트: Sell Setup **{int(df[sell].iloc[-1])}** · Buy Setup **{int(df[buy].iloc[-1])}**')


def latest_true_streak(mask, min_length=2):
    mask = pd.Series(mask).fillna(False).astype(bool).reset_index(drop=True)
    latest, cur = [], []
    for i, flag in enumerate(mask):
        if flag:
            cur.append(i)
        else:
            if len(cur) >= min_length:
                latest = cur.copy()
            cur = []
    if len(cur) >= min_length:
        latest = cur.copy()
    return latest


def plot_capitulation_kr(display_months):
    k = pd.read_csv(KR_CSV, parse_dates=['date']).set_index('date').sort_index()
    df = pd.DataFrame({'KOSPI': k['kospi'], 'Flow': k['ind_net']})
    df['Ret'] = df['KOSPI'].pct_change() * 100
    df['FlowT'] = df['Flow'] / 10000          # 억원 -> 조원
    df['Q3'] = (df['Ret'] < 0) & (df['FlowT'] < 0)
    df = df.dropna(subset=['Ret', 'FlowT'])
    cutoff = df.index.max() - pd.DateOffset(months=display_months)
    d = df[df.index >= cutoff].reset_index()
    if d.empty:
        st.info('표시할 데이터가 없습니다.')
        return
    latest_year = int(d['date'].max().year)
    cur_year = d['date'].dt.year == latest_year
    d['Cap'] = False
    pos = latest_true_streak(d['Q3'], CAPITULATION_MIN_DAYS)
    if pos:
        d.loc[pos, 'Cap'] = True

    fig, ax = plt.subplots(figsize=(14, 10))
    x, y = d['Ret'], d['FlowT']
    xl = max(5, np.ceil(np.nanmax(np.abs(x)) / 5) * 5)
    yl = max(2, np.ceil(np.nanmax(np.abs(y)) / 2) * 2)
    ax.set_xlim(-xl, xl); ax.set_ylim(-yl, yl)
    ax.axvspan(-xl, 0, ymin=0, ymax=0.5, color='#FFCDD2', alpha=0.45, zorder=0)
    ax.axhline(0, color='gray', lw=1.1); ax.axvline(0, color='gray', lw=1.1)
    hist = ~cur_year
    ax.scatter(x[hist], y[hist], s=90, color='#B0BEC5', edgecolor='#546E7A', lw=1, alpha=.82, label='Historical Data', zorder=2)
    normal = cur_year & ~d['Q3'] & ~d['Cap']
    ax.scatter(x[normal], y[normal], s=135, color='#F57C00', edgecolor='#455A64', lw=1.2, alpha=.9, label=f'{latest_year}', zorder=3)
    q3 = cur_year & d['Q3'] & ~d['Cap']
    ax.scatter(x[q3], y[q3], s=155, color='#FFC107', edgecolor='#455A64', lw=1.3, alpha=.95, label='Third Quadrant (Single Day)', zorder=4)
    ax.scatter(x[d['Cap']], y[d['Cap']], s=300, color='red', edgecolor='darkred', lw=1.5, alpha=.95, label='Capitulation Candidate', zorder=6)
    if len(d) >= 2 and x.nunique() >= 2:
        slope, inter = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 200)
        ax.plot(xs, slope * xs + inter, ls=':', lw=3, color='#1565C0', label=f'Regression Line (Correlation {x.corr(y):.2f})', zorder=1)
    lab = cur_year & ((x.abs() >= LABEL_RETURN_THRESHOLD) | (y.abs() >= LABEL_FLOW_THRESHOLD) | d['Cap'])
    for _, r in d[lab].iterrows():
        colr, fs = ('red', 13) if r['Cap'] else (('#8D6E00', 10) if r['Q3'] else ('#E65100', 10))
        xo = 8 if r['Ret'] >= 0 else -8
        yo = 10 if r['FlowT'] >= 0 else -14
        ax.annotate(r['date'].strftime('%b %d'), xy=(r['Ret'], r['FlowT']), xytext=(xo, yo), textcoords='offset points',
                    ha='left' if xo > 0 else 'right', va='bottom' if yo > 0 else 'top', fontsize=fs, fontweight='bold', color=colr, zorder=7)
    ax.text(-xl * .92, -yl * .88, 'Third Quadrant\nKOSPI Down + Individuals Net Selling', color='red', fontsize=15, fontweight='bold', ha='left', va='bottom')
    last = d.iloc[-1]
    if last['Cap']:
        status = f'Capitulation candidate: {int(d["Cap"].sum())} consecutive trading days in Q3'
    elif last['Q3']:
        status = 'Entered Q3: confirmation requires another day'
    else:
        status = 'No individual capitulation signal'
    ax.set_title(f'KOSPI Daily Return vs Individual Net Buying\nAs of {last["date"]:%Y-%m-%d} | {status}', fontsize=16, fontweight='bold')
    ax.set_xlabel('KOSPI Daily Return (%)', fontsize=12)
    ax.set_ylabel('Individual Net Buying (KRW Trillion)', fontsize=12)
    ax.grid(True, ls=':', alpha=.35)
    ax.legend(loc='best', frameon=True)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    streak = 0
    for f in d['Q3'].iloc[::-1]:
        if bool(f):
            streak += 1
        else:
            break
    verdict = ('개인 항복(Capitulation) 후보 발생' if streak >= CAPITULATION_MIN_DAYS
               else '3사분면 진입, 하루 더 확인 필요' if streak == 1 else '개인 항복 신호 없음')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('코스피 일간 수익률', f'{last["Ret"]:+.2f}%')
    c2.metric('개인 순매수', f'{last["FlowT"]:+.2f}조원')
    c3.metric('3사분면 연속', f'{streak}거래일')
    c4.metric('판정', verdict)


KR_GUIDE = """
### 이 화면은 무엇인가
국내 증시(코스피·코스닥)의 **투자 심리 온도**를 0~100 점수로 만들고, 그 점수의 **방향 전환(오실레이터)**과
**시장 국면(MA60)**, **단기 추세 신호(Elder Impulse·TD Setup)**, **개인 투자자 항복 여부**를 함께 보는 화면입니다.
미국 피어앤그리드와 같은 틀로 만들었고, 계산식은 원본 Colab 코드(안2 + MA60)와 똑같습니다.

---

### 1. Fear & Greed 지수 (0~100)
4개 지표를 각각 0~1로 환산한 뒤 25%씩 합산해 100을 곱합니다 (**C안**, 2026-12-25부터).

| 지표 | 계산 | 비중 | 높을수록 |
|---|---|---|---|
| 125일 모멘텀 | (지수 − 125일 평균) ÷ 125일 평균 × 100 | 25% | 탐욕 |
| RSI 10일 | 최근 10일 상승폭 평균 ÷ (상승+하락폭 평균) | 25% | 탐욕 |
| VKOSPI | 코스피200 변동성지수 | 25% | **공포** (역으로 반영) |
| Put/Call | 코스피200 옵션(월물) 풋 거래량 5일 평균 ÷ 콜 거래량 5일 평균 | 25% | **공포** (역으로 반영) |

- **원본(안2)과의 차이**: 원본에는 국채선물지수 차이(10%)와 국고채 10년−5년 금리차(10%)가 더 있었습니다. 두 지표가 거의 정반대로 움직여(상관 −0.91) 합계가 늘 10점 안팎으로 일정했기 때문에 빼고, 나머지 4개를 25%씩 씁니다. 원본과의 상관은 약 0.99입니다(Fear & Greed 탭의 「원본 공식과 비교」 참고).
- **데이터 출처**: 2026-12-18까지는 KRX 정보데이터시스템, 그 뒤로는 금융위원회·공공데이터포털 무료 API(기준일 다음 영업일 오후 1시 이후 갱신). KRX는 2026-12-25부터 자동 수집을 금지했습니다.
- 풋/콜은 KRX 시절 "전체 투자자 매수량", 공공데이터는 "거래량 합계"입니다. 정규장 기준이라 수치가 약 10% 작지만 비율은 거의 같습니다.

- **0~1 환산**: 전체 기간의 최솟값=0, 최댓값=1로 바꿉니다(Min-Max). 그래서 **새 데이터가 들어오면 과거 점수도 조금씩 바뀔 수 있습니다.** 사후 비교용이지, 그날그날 확정되는 신호가 아닙니다.
- **125거래일 필요**: 모멘텀 계산에 125일 평균이 필요해서 데이터 시작(2025-12-12) 후 약 6개월이 지나야 점수가 나옵니다.
- **읽는 법**: 20 이하는 극단적 공포, 50은 중립, 80 이상은 극단적 탐욕입니다. 점선 20/50/80이 기준선입니다.

### 2. F&G EMA20 (주황선)
피어앤그리드 점수의 20일 지수이동평균입니다. 하루하루의 흔들림을 걸러 **심리의 큰 흐름**을 봅니다.
파란선(당일 점수)이 주황선 위로 올라가면 심리가 좋아지는 중, 아래로 내려가면 나빠지는 중입니다.

### 3. Oscillator (보라선, 오른쪽 끝 축)
피어앤그리드 점수에 MACD를 적용한 값입니다. (12일 EMA − 26일 EMA) − 그 값의 9일 EMA.
- **0 위**: 심리 개선 속도가 빨라지는 중 / **0 아래**: 심리 악화 속도가 빨라지는 중
- **0선을 아래→위로 뚫을 때**: 공포가 꺾이기 시작하는 신호로 많이 봅니다.
- **빨간 점선(P90) / 파란 점선(P10)**: 전체 기간 오실레이터의 상위 10%·하위 10% 값입니다. P90 위는 과열, P10 아래는 과매도 구간 참고선입니다(사후 기준).

### 4. 시장 국면 배경 (MA60, 3일 확인)
- **초록 배경 = 상승장**: 지수가 60일 이동평균(청록 점선) 위
- **분홍 배경 = 하락장**: 지수가 60일 이동평균 아래
- **회색 = 판단 불가**: 60일 평균이 아직 계산되지 않은 구간
- 반대 국면이 **3거래일 연속**이어야 바뀝니다. 하루 이틀 잠깐 넘나드는 속임 신호를 거르기 위해서입니다.
- 같은 피어앤그리드 점수라도 **상승장의 공포(눌림목)**와 **하락장의 공포(추세 하락)**는 의미가 다릅니다.

### 5. Elder Impulse
지수 위에 점 색으로 단기 추세의 힘을 표시합니다.
- **초록**: 13일 EMA 상승 + MACD 히스토그램 상승 → 매수 힘 우세 (공매도·매도 자제 구간)
- **빨강**: 13일 EMA 하락 + MACD 히스토그램 하락 → 매도 힘 우세 (신규 매수 자제 구간)
- **파랑**: 둘이 엇갈림 → 중립, 추세 전환 가능성
- 빨강이 이어지다 **파랑으로 바뀌는 시점**이 하락 힘이 약해지는 첫 신호로 쓰입니다.

### 6. DeMark TD Setup (Sell=4, Buy=2, 사용자 설정)
- **Sell Setup(빨강)**: 오늘 종가가 **4거래일 전** 종가보다 높은 날이 연속된 일수 → 숫자가 클수록 단기 과열
- **Buy Setup(파랑)**: 오늘 종가가 **2거래일 전** 종가보다 낮은 날이 연속된 일수 → 숫자가 클수록 단기 과매도
- 원래 디마크 방식은 둘 다 4일 전 비교·9카운트 완성이지만, 이 화면은 원본 코드의 설정(Sell=4, Buy=2)을 그대로 씁니다.
- 카운트가 길게 쌓인 뒤 0으로 끊기는 시점이 단기 반전 후보입니다.

### 7. 개인 항복(Capitulation) 산점도
- **X축**: 코스피 일간 수익률(%) / **Y축**: 개인 순매수(조원, KRX 코스피 시장 기준)
- **3사분면(왼쪽 아래, 빨간 음영)**: 지수가 빠지는데 개인도 판 날 = 개인이 버티지 못하고 던진 날
- **노란 점**: 올해의 하루짜리 3사분면 / **빨간 큰 점**: 3사분면이 **2거래일 이상 연속**된 가장 최근 구간 = **개인 항복 후보**
- **파란 점선**: 회귀선. 상관계수가 음수(−)면 "오르면 팔고 내리면 사는" 역추세 매매가 강하다는 뜻입니다.
- 개인이 연속으로 던진 뒤에는 매도 물량이 바닥나 **단기 바닥**이 나오는 경우가 많아 참고합니다.
- ※ 개인 순매수는 KRX 코스피 시장 기준으로 바꿔서, 원본 엑셀의 값과 조금 다릅니다.

---

### 함께 보는 법 (예시)
| 상황 | 해석 |
|---|---|
| 상승장(초록) + F&G 30 이하 + 오실레이터 0선 상향 돌파 | 상승 추세 속 눌림목 매수 후보 |
| 하락장(분홍) + F&G 낮음 + 개인 항복 후보(빨간 점) + Impulse 빨강→파랑 | 투매 막바지·단기 반등 후보 |
| F&G 80 이상 + 오실레이터 P90 위 + TD Sell 카운트 길게 누적 | 단기 과열, 비중 축소 검토 |
| 하락장 + F&G 하락 지속 + Impulse 빨강 | 추세 하락 중, 바닥 확인 전 관망 |

### 데이터와 한계
- **출처**: 금융위원회·공공데이터포털(지수, VKOSPI, 코스피200 옵션 거래량), 2026-12-18까지 KRX 정보데이터시스템. 개인 순매수는 KRX 데이터(2026-12-18까지)
- **기간**: 2025-12-12부터. 자료가 쌓일수록 Min-Max 기준과 분위선이 안정됩니다.
- **옵션 만기일**(매월 둘째 목요일) 전후에는 옵션 거래량이 크게 변해 Put/Call이 왜곡될 수 있어 5일 평균을 씁니다.
- 이 화면은 투자 판단을 돕는 참고 도구이며, 매매 신호를 보장하지 않습니다.
"""


def show_variant_comparison(kr_c):
    """C안 vs 원본 안2 (KRX 데이터가 있는 2026-12-18까지)"""
    with st.expander('원본 공식(안2, 6개 지표)과 비교'):
        try:
            o = load_korea_data()
            rows = []
            for lb in ['KOSPI', 'KOSDAQ']:
                oo = calculate_fear_greed_kr(o, lb, lb, variant='orig')
                a = kr_c[f'{lb}_FG_Score']; b = oo[f'{lb}_FG_Score']
                both = pd.concat([a, b], axis=1, keys=['C', 'O']).dropna()
                oc = pd.concat([kr_c[f'{lb}_Oscillator'], oo[f'{lb}_Oscillator']], axis=1, keys=['C', 'O']).loc[both.index]
                rows.append({'지수': lb, '비교 기간': f'{both.index.min():%Y-%m-%d} ~ {both.index.max():%Y-%m-%d}',
                             '상관계수': round(both['C'].corr(both['O']), 3),
                             '평균 차이(점)': round((both['C'] - both['O']).abs().mean(), 1),
                             '오실레이터 방향 일치': f"{(np.sign(oc['C']) == np.sign(oc['O'])).mean():.0%}",
                             f'{both.index.max():%m/%d} C안': round(both['C'].iloc[-1], 1),
                             f'{both.index.max():%m/%d} 원본': round(both['O'].iloc[-1], 1)})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
            st.caption('원본의 국채선물지수 차이와 국고채 금리차는 서로 반대로 움직여(상관 −0.91) 합계가 거의 일정했기 때문에, '
                       '두 항목을 빼고 나머지 4개를 25%씩 쓰는 C안으로 바꿨습니다.')
        except Exception as e:
            st.info(f'비교할 수 없습니다: {e}')


def show_korea():
    st.title('국내 피어앤그리드')
    display_months = st.sidebar.selectbox(
        '그래프 표시 기간', [6, 12, 18], index=1,
        format_func=lambda m: f'최근 {m}개월', key='kr_fg_months')
    st.caption('C안: 125일 모멘텀 · RSI 10일 · VKOSPI · 풋/콜 비율(코스피200 옵션 5일) 각 25% + EMA20 + Oscillator '
               '| 배경: MA60 국면(3거래일 확인)')
    import public_data
    public_data.update_button('kr_pub_update')
    st.caption(public_data.SOURCE_NOTE + ' · 2026-12-18까지는 KRX 정보데이터시스템')
    try:
        kr = load_korea_public()
        kr = calculate_fear_greed_kr(kr, 'KOSPI', 'KOSPI')
        kr = calculate_fear_greed_kr(kr, 'KOSDAQ', 'KOSDAQ')
        kr = add_kr_price_indicators(kr)
    except Exception as error:
        st.error(f'국내 데이터를 불러오지 못했습니다: {error}')
        return

    for lb in ['KOSPI', 'KOSDAQ']:
        v = kr.dropna(subset=[f'{lb}_FG_Score'])
        if v.empty:
            st.info(f'{lb}: 125거래일이 쌓인 뒤부터 계산됩니다.')
            continue
        last = v.iloc[-1]
        regime = {'Bull': '상승장', 'Bear': '하락장'}.get(kr[f'{lb}_Regime'].iloc[-1], '-')
        st.caption(f'{lb} · 기준일 {last.name:%Y-%m-%d}')
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(lb, f'{last[lb]:,.2f}')
        c2.metric('Fear & Greed', f'{last[f"{lb}_FG_Score"]:.1f}')
        c3.metric('F&G EMA20', f'{last[f"{lb}_FG_EMA20_Score"]:.1f}')
        c4.metric('Oscillator', f'{last[f"{lb}_Oscillator"]:+.4f}')
        c5.metric(f'국면 (MA{REGIME_MA})', regime)

    cutoff = kr.index.max() - pd.DateOffset(months=display_months)
    recent = kr[kr.index >= cutoff]
    n = display_months
    tab_fg, tab_imp, tab_td, tab_cap, tab_help = st.tabs(
        ['Fear & Greed', 'Elder Impulse', 'DeMark TD Setup', '개인 항복(Capitulation)', '📖 상세 설명'])
    with tab_fg:
        plot_fear_greed_kr(recent, 'KOSPI', 'KOSPI', 'KOSPI')
        plot_fear_greed_kr(recent, 'KOSDAQ', 'KOSDAQ', 'KOSDAQ')
        st.caption('보는 법: 파란선(당일 심리)이 주황선(EMA20) 위면 심리 개선, 보라선(오실레이터)이 0선을 위로 뚫으면 공포 둔화. '
                   '자세한 내용은 「📖 상세 설명」 탭.')
        show_variant_comparison(kr)
    with tab_imp:
        plot_impulse_kr(recent, 'KOSPI', f'KOSPI – Elder Impulse System (Last {n} Months)')
        plot_impulse_kr(recent, 'KOSDAQ', f'KOSDAQ – Elder Impulse System (Last {n} Months)')
        st.caption('초록 = EMA13·MACD히스토그램 동반 상승(매수 힘), 빨강 = 동반 하락(매도 힘), 파랑 = 엇갈림(중립)')
    with tab_td:
        plot_td_kr(recent, 'KOSPI', f'KOSPI – Daily DeMark TD Setup (Sell=4, Buy=2, Last {n} Months)')
        plot_td_kr(recent, 'KOSDAQ', f'KOSDAQ – Daily DeMark TD Setup (Sell=4, Buy=2, Last {n} Months)')
        st.caption('Sell Setup = 종가 > 4일 전 종가 연속 일수(단기 과열), Buy Setup = 종가 < 2일 전 종가 연속 일수(단기 과매도)')
    with tab_cap:
        st.warning('개인 순매수는 공공데이터에 없어 2026-12-18(KRX 마지막 데이터)에서 멈춰 있습니다.')
        plot_capitulation_kr(display_months)
        st.caption('3사분면(지수 하락 + 개인 순매도)이 2거래일 이상 이어지면 개인 항복 후보(빨간 점). 개인 순매수는 KRX 코스피 기준.')
    with tab_help:
        st.markdown(KR_GUIDE)
