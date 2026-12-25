# 임시 진단: 공공데이터포털 API 응답 확인 (?apidiag=1)
import requests
import streamlit as st

BASE = "https://apis.data.go.kr/1160100/service"


def call(path, **params):
    p = {"serviceKey": st.secrets["DATA_GO_KR_KEY"], "resultType": "json", "numOfRows": "50", "pageNo": "1", **params}
    try:
        r = requests.get(f"{BASE}/{path}", params=p, timeout=20)
        return r.status_code, r.text[:1500].replace(st.secrets["DATA_GO_KR_KEY"], "***")
    except Exception as e:
        return "ERR", str(e)[:200]


def run():
    st.title("공공데이터 API 진단")
    tests = [
        ("GetMarketIndexInfoService/getStockMarketIndex", {"basDt": "20261218", "idxNm": "코스피"}),
        ("GetMarketIndexInfoService/getDerivationProductMarketIndex", {"basDt": "20261218"}),
        ("GetMarketIndexInfoService/getDerivativesMarketIndex", {"basDt": "20261218"}),
        ("GetDerivativeProductInfoService/getOptionsPriceInfo", {"basDt": "20261218"}),
        ("GetDerivativeProductInfoService/getOptionPriceInfo", {"basDt": "20261218"}),
    ]
    for path, params in tests:
        code, text = call(path, **params)
        st.markdown(f"**{path}** → {code}")
        st.code(text)
