# 임시 진단: 공공데이터포털 API 응답 확인 (?apidiag=1)
import requests
import streamlit as st

BASE = "https://apis.data.go.kr/1160100"


def call(path, **params):
    p = {"serviceKey": st.secrets["DATA_GO_KR_KEY"], "resultType": "json", "numOfRows": "1000", "pageNo": "1", **params}
    r = requests.get(f"{BASE}/{path}", params=p, timeout=30)
    try:
        j = r.json()
        body = j["response"]["body"]
        items = body["items"]["item"] if body.get("items") else []
        return r.status_code, body.get("totalCount"), items
    except Exception:
        return r.status_code, None, r.text[:500].replace(st.secrets["DATA_GO_KR_KEY"], "***")


def run():
    st.title("공공데이터 API 진단")
    d = "20261218"
    code, tot, items = call("GetMarketIndexInfoService_V3/getStockMarketIndex_V3", basDt=d, idxNm="코스피")
    st.markdown(f"**주가지수 코스피** → {code}, total {tot}")
    st.write(items[:3] if isinstance(items, list) else items)

    code, tot, items = call("GetMarketIndexInfoService_V3/getDerivationProductMarketIndex_V3", basDt=d)
    st.markdown(f"**파생상품지수** → {code}, total {tot}")
    if isinstance(items, list):
        st.write(items[:1])
        names = [f"{x.get('idxNm')}={x.get('clpr')}" for x in items]
        st.code(" | ".join(n for n in names if any(k in n for k in ["변동성", "국채", "VKOSPI"])) or "없음")
        st.code(" | ".join(names)[:3000])
    else:
        st.code(items)

    code, tot, items = call("GetDerivativeProductInfoService_V3/getOptionsPriceInfo_V3", basDt=d)
    st.markdown(f"**옵션시세** → {code}, total {tot}")
    if isinstance(items, list):
        st.write(items[:2])
        st.code(", ".join(sorted({str(x.get('itmsNm', ''))[:14] for x in items}))[:2000])
    else:
        st.code(items)
