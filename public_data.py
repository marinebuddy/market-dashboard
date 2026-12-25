# ============================================================
# 공공데이터포털(금융위원회) 무료 API로 국내 시장 데이터 받기
#   - 주가지수시세: 코스피, 코스닥 종가
#   - 파생상품지수시세: 코스피 200 변동성지수(VKOSPI)
#   - 파생상품지수시세: 5년·10년 국채선물지수
#   - 옵션시세: 코스피200 옵션(월물) 콜·풋 거래량 합계 → 풋/콜 비율
#   - 한국은행 ECOS: 국고채 5년·10년 금리 (시장금리 일별, 817Y002)
# 출처: 금융위원회, 공공데이터포털(data.go.kr), 공공누리 제1유형 / 한국은행 경제통계시스템(ECOS)
# 갱신: 기준일 다음 영업일 오후 1시 이후
# 필요한 Streamlit Secrets: DATA_GO_KR_KEY, ECOS_KEY(없으면 금리는 비워 둠), GITHUB_TOKEN(없으면 화면에만 반영)
# ============================================================

import base64
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

CSV = Path(__file__).parent / "data" / "public_market.csv"
REPO = "marinebuddy/market-dashboard"
CSV_IN_REPO = "data/public_market.csv"
KST = ZoneInfo("Asia/Seoul")
BASE = "https://apis.data.go.kr/1160100"
INDEX_API = BASE + "/GetMarketIndexInfoService_V3"
DRV_API = BASE + "/GetDerivativeProductInfoService_V3"
ECOS_API = "https://ecos.bok.or.kr/api/StatisticSearch"
ECOS_ITEMS = {"y5": "010200001", "y10": "010210000"}        # 817Y002 국고채(5년)·국고채(10년)
COLS = ["date", "kospi", "kosdaq", "vkospi", "call_vol", "put_vol", "f5", "f10", "y5", "y10", "source"]
EXTRA = ["f5", "f10", "y5", "y10"]                           # 나중에 채워 넣을 수 있는 열
SOURCE_NOTE = "출처: 금융위원회 · 공공데이터포털(data.go.kr) 지수시세정보·파생상품시세정보 (공공누리 제1유형)"
ECOS_NOTE = "국고채 금리: 한국은행 경제통계시스템(ECOS) 시장금리(일별)"


def _get(url, **params):
    """공공데이터 API 호출 (일시 오류는 잠시 쉬고 최대 3번 재시도)"""
    p = {"serviceKey": st.secrets["DATA_GO_KR_KEY"], "resultType": "json", "numOfRows": "1000", "pageNo": "1"}
    p.update(params)
    last = ""
    for attempt in range(3):
        try:
            r = requests.get(url, params=p, timeout=30)
            body = r.json()["response"]["body"]
            items = body["items"]["item"] if body.get("items") else []
            return items, int(body.get("totalCount") or 0)
        except Exception as e:
            last = f"{type(e).__name__}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"공공데이터 API 호출 실패 ({last})")


def index_series(api_op, name, start, end):
    """기간 내 지수 종가 {YYYYMMDD: 종가}. 기간 조회에서 빠진 평일은 날짜별로 다시 조회"""
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y%m%d")   # endBasDt는 미만 조건
    items, _ = _get(f"{INDEX_API}/{api_op}", idxNm=name, beginBasDt=start, endBasDt=end_excl)
    out = {x["basDt"]: float(x["clpr"]) for x in items if x.get("idxNm") == name}
    for d in pd.bdate_range(start, end).strftime("%Y%m%d"):
        if d not in out:
            items, _ = _get(f"{INDEX_API}/{api_op}", idxNm=name, basDt=d)
            out.update({x["basDt"]: float(x["clpr"]) for x in items if x.get("idxNm") == name})
    return out


def ecos_yields(start, end):
    """국고채 5년·10년 금리 {열: {YYYYMMDD: 값}}. ECOS_KEY가 없으면 빈 값"""
    key = st.secrets.get("ECOS_KEY") if hasattr(st, "secrets") else None
    out = {k: {} for k in ECOS_ITEMS}
    if not key:
        return out
    for col, item in ECOS_ITEMS.items():
        url = f"{ECOS_API}/{key}/json/kr/1/1000/817Y002/D/{start}/{end}/{item}"
        for attempt in range(3):
            try:
                rows = requests.get(url, timeout=30).json().get("StatisticSearch", {}).get("row", [])
                out[col] = {r["TIME"]: float(r["DATA_VALUE"]) for r in rows}
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
    return out


def extra_series(start, end):
    """국채선물지수·국고채 금리 {열: {YYYYMMDD: 값}} (기간 조회라 빠름)"""
    out = {"f5": index_series("getDerivationProductMarketIndex_V3", "5년 국채선물 추종 지수", start, end),
           "f10": index_series("getDerivationProductMarketIndex_V3", "10년국채선물지수", start, end)}
    out.update(ecos_yields(start, end))
    return out


def option_volume(day):
    """하루치 코스피200 옵션(월물) 콜·풋 거래량 합계. 데이터 없으면 None"""
    call = put = 0
    page, seen = 1, 0
    while True:
        items, total = _get(f"{DRV_API}/getOptionsPriceInfo_V3", basDt=day, pageNo=str(page))
        if not items:
            break
        for x in items:
            if x.get("prdCtg") != "파생 옵션 코스피200":
                continue
            parts = str(x.get("itmsNm", "")).split()
            vol = int(float(x.get("trqu") or 0))
            if len(parts) > 1 and parts[1] == "C":
                call += vol
            elif len(parts) > 1 and parts[1] == "P":
                put += vol
        seen += len(items)
        if seen >= total:
            break
        page += 1
    return (call, put) if (call + put) > 0 else None


def fetch_range(start, end, log=print):
    """start~end(YYYYMMDD) 데이터 → DataFrame"""
    log("지수 조회 중…")
    k = index_series("getStockMarketIndex_V3", "코스피", start, end)
    q = index_series("getStockMarketIndex_V3", "코스닥", start, end)
    v = index_series("getDerivationProductMarketIndex_V3", "코스피 200 변동성지수", start, end)
    ex = extra_series(start, end)
    rows = []
    days = sorted(set(k) & set(q) & set(v))
    for i, d in enumerate(days, 1):
        log(f"옵션 거래량 조회 중… {d} ({i}/{len(days)})")
        ov = option_volume(d)
        if ov is None:
            continue
        rows.append({"date": pd.Timestamp(d), "kospi": k[d], "kosdaq": q[d], "vkospi": v[d],
                     "call_vol": ov[0], "put_vol": ov[1], "source": "public",
                     **{c: ex[c].get(d) for c in EXTRA}})
    return pd.DataFrame(rows, columns=COLS)


def save_to_github(csv_text, message):
    token = st.secrets.get("GITHUB_TOKEN") if hasattr(st, "secrets") else None
    if not token:
        return False
    url = f"https://api.github.com/repos/{REPO}/contents/{CSV_IN_REPO}"
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    cur = requests.get(url, headers=h, params={"ref": "main"}, timeout=20).json()
    sha = cur.get("sha")
    try:
        if base64.b64decode(cur.get("content", "")).decode("utf-8") == csv_text:
            return True   # 이미 GitHub과 같음
    except Exception:
        pass
    r = requests.put(url, headers=h, timeout=30, json={
        "message": message, "branch": "main", "sha": sha,
        "content": base64.b64encode(csv_text.encode("utf-8")).decode()})
    if r.status_code not in (200, 201):
        raise RuntimeError(f"GitHub 저장 실패 (HTTP {r.status_code} {r.json().get('message', '')})")
    return True


def fill_extra(df, log=print):
    """최근 60일 중 국채선물지수·금리가 빈 날을 다시 채움. 채운 칸 수 반환"""
    recent = df["date"] >= df["date"].max() - timedelta(days=60)
    miss = df[recent & df[EXTRA].isna().any(axis=1)]
    if miss.empty:
        return 0
    log("국채선물지수·국고채 금리 채우는 중…")
    ex = extra_series(miss["date"].min().strftime("%Y%m%d"), miss["date"].max().strftime("%Y%m%d"))
    n = 0
    for i in miss.index:
        d = df.at[i, "date"].strftime("%Y%m%d")
        for c in EXTRA:
            if pd.isna(df.at[i, c]) and d in ex[c]:
                df.at[i, c] = ex[c][d]
                n += 1
    return n


def run_update(log=print):
    df = pd.read_csv(CSV, parse_dates=["date"])
    for c in COLS:
        if c not in df:
            df[c] = None
    df = df[COLS]
    filled = fill_extra(df, log)
    if filled:
        log(f"빈 칸 {filled}개 채움")
    last = df["date"].max()
    now = datetime.now(KST)
    # 공공데이터는 다음 영업일 오후 1시 이후 갱신 → 오늘 13시 이후면 어제까지, 전이면 그저께까지
    end = (now - timedelta(days=1 if now.hour >= 13 else 2)).date()
    # 마지막 날 이후 + 그 전 7일 중 빠진 평일도 다시 확인 (공공데이터 늦은 반영 대비)
    have = set(df["date"].dt.strftime("%Y%m%d"))
    gaps = [d for d in pd.bdate_range(last - timedelta(days=7), last).strftime("%Y%m%d") if d not in have]
    start = (pd.Timestamp(gaps[0]) if gaps else last + timedelta(days=1)).date()
    def _sync(msg):   # 화면에만 있고 GitHub에 없던 데이터도 저장
        saved = save_to_github(df.to_csv(index=False, date_format="%Y-%m-%d"), f"공공데이터 동기화 ~{last:%Y%m%d}")
        if filled:
            CSV.write_text(df.to_csv(index=False, date_format="%Y-%m-%d"))
            msg += f" · 국채선물·금리 빈 칸 {filled}개 채움"
        return msg + (" · GitHub 저장 확인" if saved else "")
    if end < start:
        return _sync(f"이미 최신입니다 (마지막 {last:%Y-%m-%d})")
    new = fetch_range(start.strftime("%Y%m%d"), end.strftime("%Y%m%d"), log)
    new = new[~new["date"].isin(df.loc[df["source"] == "krx", "date"])]   # KRX 확정치는 유지
    if new.empty:
        return _sync(f"새로 받을 데이터가 없습니다 ({start} ~ {end}, 휴장일이거나 아직 갱신 전)")
    df = pd.concat([df[~df["date"].isin(new["date"])], new]).sort_values("date")[COLS]
    csv_text = df.to_csv(index=False, date_format="%Y-%m-%d")
    CSV.write_text(csv_text)
    saved = save_to_github(csv_text, f"공공데이터 업데이트 {new['date'].min():%Y%m%d}~{new['date'].max():%Y%m%d}")
    msg = f"{len(new)}일 추가: {new['date'].min():%Y-%m-%d} ~ {new['date'].max():%Y-%m-%d}"
    if saved:
        msg += " · GitHub 저장 완료"
    else:
        msg += " (GITHUB_TOKEN이 없어 이번 실행에만 반영됨 — 앱이 다시 시작되면 다시 받아야 함)"
    return msg


def update_button(key):
    df = pd.read_csv(CSV, parse_dates=["date"])
    if st.session_state.get("pub_upd_msg"):
        st.success(st.session_state.pop("pub_upd_msg"))
    c1, c2 = st.columns([1, 3])
    clicked = c1.button("🔄 공공데이터로 업데이트", key=key, width="stretch")
    c2.caption(f"마지막 데이터: **{df['date'].max():%Y-%m-%d}** · 공공데이터는 기준일 다음 영업일 오후 1시 이후 갱신")
    if clicked:
        with st.status("공공데이터 업데이트 중…", expanded=True) as status:
            try:
                msg = run_update(st.write)
                status.update(label=msg, state="complete")
                st.cache_data.clear()
                st.session_state["pub_upd_msg"] = msg
                st.rerun()
            except Exception as e:
                status.update(label="업데이트 실패", state="error")
                st.error(str(e))
