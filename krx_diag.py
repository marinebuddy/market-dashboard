# 임시 진단: 서버에서 KRX 로그인 후 '채권수익률' 메뉴의 데이터 주소 확인 (?krxdiag=1)
import re

import requests
import streamlit as st

import krx_update as U


def run():
    st.title("KRX 채권수익률 진단")
    s = requests.Session()
    s.headers.update(U.HEADERS)
    U.krx_login(s, st.secrets["KRX_ID"], st.secrets["KRX_PW"])
    st.write("로그인 성공")
    h = s.get(U.KRX + "/contents/MDC/MDI/mdiLoader/index.cmd", params={"menuId": "MDC0201040404"}, timeout=20).text
    blds = sorted(set(re.findall(r"dbms/[A-Za-z0-9_/]+", h)))
    st.write("bld:", blds)
    names = sorted(set(re.findall(r'name="([A-Za-z_0-9]+)"', h)))
    st.write("입력 이름:", names)
    for sel in re.findall(r'<select[^>]*name="([^"]+)"[^>]*>(.*?)</select>', h, re.S):
        opts = re.findall(r'value="([^"]*)"[^>]*>([^<]*)<', sel[1])
        st.write(f"select {sel[0]}:", opts[:40])
    radios = re.findall(r'<input[^>]*type="radio"[^>]*>', h)
    st.write("radio:", [re.sub(r'\s+', ' ', r)[:160] for r in radios[:20]])
    for b in blds:
        if "finder" in b or "component" in b:
            continue
        for extra in [{}, {"inqTpCd": "2"}, {"inqTpCd": "1"}]:
            try:
                r = s.post(U.KRX + "/comm/bldAttendant/getJsonData.cmd", timeout=20,
                           data={"bld": b, "locale": "ko_KR", "trdDd": "20261211", "strtDd": "20261210",
                                 "endDd": "20261211", "csvxls_isNo": "false", **extra})
                st.write(b, extra, r.status_code, r.text[:600])
            except Exception as e:
                st.write(b, extra, "오류", e)
