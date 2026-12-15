# 임시 시험: Streamlit 서버에서 KRX 접속·로그인이 되는지 확인 (주소 뒤에 ?krxtest=1)
import requests
import streamlit as st

BASE = "https://data.krx.co.kr"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Referer": BASE + "/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201010101"}
Q = {"bld": "dbms/MDC/STAT/standard/MDCSTAT00301", "locale": "ko_KR", "indIdx": "1", "indIdx2": "001",
     "strtDd": "20261210", "endDd": "20261214", "share": "2", "money": "3", "csvxls_isNo": "false"}


def step(name, fn):
    try:
        st.write(f"**{name}**: {fn()}")
    except Exception as e:
        st.write(f"**{name}**: ❌ {type(e).__name__}: {str(e)[:200]}")


def run():
    st.title("KRX 접속 시험")
    s = requests.Session()
    s.headers.update(UA)

    step("서버 위치", lambda: requests.get("https://ipinfo.io/json", timeout=10).json().get("country", "?"))
    step("1) KRX 첫 화면 접속", lambda: f"HTTP {s.get(BASE + '/contents/MDC/MAIN/main/index.cmd', timeout=15).status_code}")

    def nologin():
        r = s.post(BASE + "/comm/bldAttendant/getJsonData.cmd", data=Q, timeout=15)
        return f"HTTP {r.status_code} · 응답 앞부분: {r.text[:120]!r}"
    step("2) 로그인 없이 데이터 요청", nologin)

    try:
        kid, kpw = st.secrets.get("KRX_ID"), st.secrets.get("KRX_PW")
    except Exception:
        kid = kpw = None
    if not (kid and kpw):
        st.info("3) 로그인 시험: Streamlit Secrets에 KRX_ID, KRX_PW가 없어 건너뜀")
        return

    def login():
        r = s.post(BASE + "/contents/MDC/COMS/client/MDCCOMS001D1.cmd",
                   data={"mbrId": kid, "pw": kpw}, timeout=15)
        try:
            j = r.json()
            return f"HTTP {r.status_code} · 결과코드 {j.get('_error_code', j.get('errorCode', '-'))} · 메시지 {str(j.get('_error_message', j.get('errorMessage', '')))[:80]}"
        except Exception:
            return f"HTTP {r.status_code} · {r.text[:120]!r}"
    step("3) KRX 로그인", login)

    def afterlogin():
        r = s.post(BASE + "/comm/bldAttendant/getJsonData.cmd", data=Q, timeout=15)
        try:
            out = r.json()["output"]
            return "✅ " + ", ".join(f"{x['TRD_DD']} {x['CLSPRC_IDX']}" for x in out)
        except Exception:
            return f"HTTP {r.status_code} · {r.text[:120]!r}"
    step("4) 로그인 후 코스피 데이터 요청", afterlogin)
