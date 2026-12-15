# ============================================================
# 데이터 업데이트 (대시보드의 [데이터 업데이트] 버튼)
#   1) KRX 로그인 → 지수·VKOSPI·국채선물지수·옵션 투자자별 매수량·개인 순매수 조회
#   2) 금융투자협회 최종호가수익률(확정치) → 국고채 5년·10년
#   3) data/krx_market.csv 에 합쳐서 GitHub에 저장
# 필요한 Streamlit Secrets: KRX_ID, KRX_PW, GITHUB_TOKEN
# ============================================================

import base64
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st

CSV = Path(__file__).parent / "data" / "krx_market.csv"
REPO = "marinebuddy/market-dashboard"
CSV_PATH_IN_REPO = "data/krx_market.csv"
KST = ZoneInfo("Asia/Seoul")
FINAL_HOUR = 18          # 투자자별 데이터가 확정되는 시각(오후 6시) 이후에만 오늘 값을 저장

KRX = "https://data.krx.co.kr"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Referer": KRX + "/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201010101",
}
COLS = ["date", "kospi", "kosdaq", "vkospi", "f5", "f10", "y5", "y10",
        "call_inst", "call_corp", "call_ind", "call_frgn", "call_total",
        "put_inst", "put_corp", "put_ind", "put_frgn", "put_total", "ind_net"]


def _num(s):
    return float(str(s).replace(",", ""))


# ---------------- KRX ----------------
def krx_login(session, kid, kpw):
    session.get(KRX + "/contents/MDC/MAIN/main/index.cmd", timeout=20)
    url = KRX + "/contents/MDC/COMS/client/MDCCOMS001D1.cmd"
    j = session.post(url, data={"mbrId": kid, "pw": kpw}, timeout=20).json()
    code = j.get("_error_code", "")
    if code == "CD011":   # 중복 로그인 -> 기존 접속을 끊고 다시 로그인 (KRX 로그인 화면과 같은 방식)
        j = session.post(url, data={"mbrId": kid, "pw": kpw, "skipDup": "Y"}, timeout=20).json()
        code = j.get("_error_code", "")
    if code != "CD001":
        raise RuntimeError(f"KRX 로그인 실패 ({code} {j.get('_error_message', '')})")


def krx_json(session, **params):
    r = session.post(KRX + "/comm/bldAttendant/getJsonData.cmd",
                     data={"locale": "ko_KR", "csvxls_isNo": "false", **params}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"KRX 조회 실패 (HTTP {r.status_code} {r.text[:40]})")
    return r.json().get("output", [])


def fetch_krx(session, start, end):
    d = {"strtDd": start, "endDd": end}
    key = lambda x: x["TRD_DD"].replace("/", "")

    def stock(i1):
        rows = krx_json(session, bld="dbms/MDC/STAT/standard/MDCSTAT00301", indIdx=i1, indIdx2="001",
                        share="2", money="3", **d)
        return {key(x): _num(x["CLSPRC_IDX"]) for x in rows}

    def drv(c, t):
        rows = krx_json(session, bld="dbms/MDC/STAT/standard/MDCSTAT01201", indTpCd=c, idxIndCd=t,
                        idxCd=c, idxCd2=t, **d)
        return {key(x): _num(x["CLSPRC_IDX"]) for x in rows}

    def opt(cp):
        rows = krx_json(session, bld="dbms/MDC/STAT/standard/MDCSTAT13102", inqTpCd="2", prtType="QTY",
                        prtCheck="SU", isuCd="KR___OPK2I", isuCd2="", isuOpt=cp, aggBasTpCd="", prodId="", **d)
        return {key(x): [_num(x[k]) for k in ("A07", "A08", "A09", "A12", "AMT_OR_QTY")] for x in rows}

    inv = krx_json(session, bld="dbms/MDC/STAT/standard/MDCSTAT02203", mktId="STK", inqTpCd="2",
                   trdVolVal="2", askBid="3", **d)
    ind = {key(x): round(_num(x["TRDVAL9"]) / 1e8) for x in inv}

    K, Q = stock("1"), stock("2")
    V, F5, F10 = drv("1", "300"), drv("D", "896"), drv("1", "309")
    C, P = opt("C"), opt("P")
    rows = {}
    for day in K:
        try:
            rows[day] = dict(kospi=K[day], kosdaq=Q[day], vkospi=V[day], f5=F5[day], f10=F10[day],
                             call_inst=C[day][0], call_corp=C[day][1], call_ind=C[day][2],
                             call_frgn=C[day][3], call_total=C[day][4],
                             put_inst=P[day][0], put_corp=P[day][1], put_ind=P[day][2],
                             put_frgn=P[day][3], put_total=P[day][4], ind_net=ind[day])
        except KeyError:
            pass   # 일부 데이터가 아직 없는 날은 건너뜀
    return rows


# ---------------- 금융투자협회 최종호가수익률 ----------------
def fetch_bond(day):
    """day: 'YYYYMMDD' -> (5년, 10년) 확정치. 확정 전이면 None"""
    body = ('<?xml version="1.0" encoding="utf-8"?><message><proframeHeader>'
            '<pfmAppName>BIS-KOFIABOND</pfmAppName><pfmSvcName>BISLastAskPrcROPSrchSO</pfmSvcName>'
            '<pfmFnName>listDay</pfmFnName></proframeHeader><systemHeader></systemHeader>'
            f'<BISComDspDatDTO><val1>{day}</val1></BISComDspDatDTO></message>')
    r = requests.post("https://www.kofiabond.or.kr/proframeWeb/XMLSERVICES/", data=body.encode("utf-8"),
                      headers={"Content-Type": "text/xml; charset=UTF-8", "User-Agent": HEADERS["User-Agent"]},
                      timeout=20)
    root = ET.fromstring(r.content)
    vals = {}
    for e in root.iter("BISComDspDatDTO"):
        name = (e.findtext("val1") or "").strip()
        final = (e.findtext("val4") or "").strip()     # val4 = 당일 확정(오후) 최종호가수익률
        if name in ("국고채권(5년)", "국고채권(10년)") and final:
            vals[name] = float(final)
    if len(vals) == 2:
        return vals["국고채권(5년)"], vals["국고채권(10년)"]
    return None


# ---------------- GitHub 저장 ----------------
def save_to_github(token, csv_text, message):
    url = f"https://api.github.com/repos/{REPO}/contents/{CSV_PATH_IN_REPO}"
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    sha = requests.get(url, headers=h, params={"ref": "main"}, timeout=20).json().get("sha")
    r = requests.put(url, headers=h, timeout=30, json={
        "message": message, "branch": "main", "sha": sha,
        "content": base64.b64encode(csv_text.encode("utf-8")).decode()})
    if r.status_code not in (200, 201):
        raise RuntimeError(f"GitHub 저장 실패 (HTTP {r.status_code} {r.json().get('message', '')})")


# ---------------- 전체 실행 ----------------
def run_update(log):
    try:
        kid, kpw, token = st.secrets["KRX_ID"], st.secrets["KRX_PW"], st.secrets["GITHUB_TOKEN"]
    except Exception:
        raise RuntimeError("Streamlit Secrets에 KRX_ID, KRX_PW, GITHUB_TOKEN이 모두 있어야 합니다.")

    df = pd.read_csv(CSV, parse_dates=["date"])
    last = df["date"].max()
    now = datetime.now(KST)
    end = now.date() if now.hour >= FINAL_HOUR else now.date() - timedelta(days=1)
    start = last.date()              # 마지막 날도 다시 받아 확정치로 덮어씀
    if end < start:
        return f"이미 최신입니다 (마지막 {last:%Y-%m-%d}). 오늘 데이터는 오후 {FINAL_HOUR}시 이후에 받을 수 있습니다."

    s = requests.Session()
    s.headers.update(HEADERS)
    log("KRX 로그인 중…")
    krx_login(s, kid, kpw)
    log(f"KRX 조회 중… ({start:%Y-%m-%d} ~ {end:%Y-%m-%d})")
    rows = fetch_krx(s, start.strftime("%Y%m%d"), end.strftime("%Y%m%d"))

    added, skipped = [], []
    log("금융투자협회 국고채 금리 조회 중…")
    for day in sorted(rows):
        bond = fetch_bond(day)
        if bond is None:
            skipped.append(day)
            continue
        rec = {"date": pd.Timestamp(day), "y5": bond[0], "y10": bond[1], **rows[day]}
        df = df[df["date"] != rec["date"]]
        df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
        added.append(day)

    if not added:
        return "새로 저장할 확정 데이터가 없습니다." + (f" (금리 미확정: {', '.join(skipped)})" if skipped else "")

    df = df.sort_values("date")[COLS]
    int_cols = [c for c in COLS if c.startswith(("call_", "put_")) or c == "ind_net"]
    df[int_cols] = df[int_cols].round().astype("Int64")
    csv_text = df.to_csv(index=False, date_format="%Y-%m-%d")
    CSV.write_text(csv_text)                              # 서버 파일 즉시 반영
    log("GitHub에 저장 중…")
    save_to_github(token, csv_text, f"데이터 업데이트 {added[0]}~{added[-1]} (대시보드 버튼)")
    msg = f"{len(added)}일 저장 완료: {added[0]} ~ {added[-1]}"
    if skipped:
        msg += f" · 금리 미확정으로 건너뜀: {', '.join(skipped)}"
    return msg


def update_button(key):
    """화면에 [데이터 업데이트] 버튼 표시"""
    df = pd.read_csv(CSV, parse_dates=["date"])
    if st.session_state.get("upd_msg"):
        st.success(st.session_state.pop("upd_msg"))
    c1, c2 = st.columns([1, 3])
    clicked = c1.button("🔄 데이터 업데이트", key=key, width="stretch")
    c2.caption(f"마지막 데이터: **{df['date'].max():%Y-%m-%d}** · 버튼을 누르면 KRX·금융투자협회에서 "
               f"빠진 날짜를 받아 저장합니다 (오늘 값은 오후 {FINAL_HOUR}시 이후)")
    if clicked:
        with st.status("데이터 업데이트 중…", expanded=True) as status:
            try:
                msg = run_update(st.write)
                status.update(label=msg, state="complete")
                st.cache_data.clear()
                st.session_state["upd_msg"] = msg
                st.rerun()
            except Exception as e:
                status.update(label="업데이트 실패", state="error")
                st.error(str(e))
