# 임시 진단: 채권수익률 기간조회(MDCSTAT11402) 채권 코드 찾기 (?krxdiag=1)
import requests
import streamlit as st

import krx_update as U


def run():
    st.title("KRX 채권 코드 진단")
    s = requests.Session()
    s.headers.update(U.HEADERS)
    U.krx_login(s, st.secrets["KRX_ID"], st.secrets["KRX_PW"])
    st.write("로그인 성공 · 기준: 2026-12-11 국고채 5년 3.598, 10년 3.642")
    found = []
    for code in list(range(3000, 3031)) + list(range(3100, 3111)):
        try:
            out = U.krx_json(s, bld="dbms/MDC/STAT/standard/MDCSTAT11402", inqTpCd="E",
                             strtDd="20261210", endDd="20261211", bndKindTpCd=str(code))
            vals = [f"{x.get('DISCLS_DD')} {x.get('LST_ORD_BAS_YD')}" for x in out]
            if vals:
                found.append(f"{code}: {' | '.join(vals)}")
        except Exception as e:
            found.append(f"{code}: 오류 {e}")
    st.code("\n".join(found))
