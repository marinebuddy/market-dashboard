# 임시 진단: 서버에서 KRX 로그인 후 '채권수익률' 메뉴의 데이터 주소 확인 (?krxdiag=1)
import re

import requests
import streamlit as st

import krx_update as U


def run():
    st.title("KRX 채권수익률 진단")
    s = requests.Session()
    s.headers.update(U.HEADERS)
    s.get(U.KRX + "/contents/MDC/MAIN/main/index.cmd", timeout=20)
    r = s.post(U.KRX + "/contents/MDC/COMS/client/MDCCOMS001D1.cmd",
               data={"mbrId": st.secrets["KRX_ID"], "pw": st.secrets["KRX_PW"]}, timeout=20)
    j = r.json()
    st.write("로그인 응답 코드:", j.get("_error_code"), j.get("_error_message"))
    if j.get("_error_code") != "CD001":
        st.stop()
    st.write("로그인 성공")
    for day in ["20261210", "20261211", "20261214"]:
        for b, extra in [("MDCSTAT11401", {"inqTpCd": "T", "trdDd": day}),
                         ("MDCSTAT11402", {"inqTpCd": "E", "strtDd": day, "endDd": day, "bndKindTpCd": "3006"})]:
            r = s.post(U.KRX + "/comm/bldAttendant/getJsonData.cmd", timeout=20,
                       data={"bld": "dbms/MDC/STAT/standard/" + b, "locale": "ko_KR", "csvxls_isNo": "false", **extra})
            st.write(day, b, r.status_code, r.text[:900])
