# 임시 진단: 옵션 거래량 합계 vs KRX 전체 매수량 (?apidiag=1)
from collections import defaultdict

import requests
import streamlit as st

BASE = "https://apis.data.go.kr/1160100"


def items(path, **params):
    out, page = [], 1
    while True:
        p = {"serviceKey": st.secrets["DATA_GO_KR_KEY"], "resultType": "json", "numOfRows": "1000", "pageNo": str(page), **params}
        b = requests.get(f"{BASE}/{path}", params=p, timeout=30).json()["response"]["body"]
        it = b["items"]["item"] if b.get("items") else []
        out += it
        if page * 1000 >= int(b.get("totalCount", 0)) or not it:
            return out, int(b.get("totalCount", 0))
        page += 1


def run():
    st.title("옵션 거래량 검증")
    for d in ["20261217", "20261218"]:
        its, tot = items("GetDerivativeProductInfoService_V3/getOptionsPriceInfo_V3", basDt=d, beginTrqu="1")
        agg = defaultdict(lambda: [0, 0, 0])
        for x in its:
            nm = x["itmsNm"].split()
            cp = nm[1] if len(nm) > 1 else "?"
            k = 0 if cp == "C" else 1 if cp == "P" else 2
            agg[x["prdCtg"]][k] += int(float(x["trqu"]))
        st.markdown(f"**{d}** 거래 있는 종목 {tot}개")
        st.code("\n".join(f"{c}: 콜 {v[0]:,} / 풋 {v[1]:,} / 기타 {v[2]:,}" for c, v in sorted(agg.items())))
        idx, _ = items("GetMarketIndexInfoService_V3/getStockMarketIndex_V3", basDt=d, idxNm="코스닥")
        st.write("코스닥", [x["clpr"] for x in idx])
