# market-dashboard

## 국내 시장 체온계 데이터 업데이트 (data/krx_market.csv)
1. data.krx.co.kr 로그인 → 개발자 콘솔에서 `tools/krx_fetch.js` 실행 → `await krxFetch('시작일','종료일')`
2. 출력 줄을 rows.txt로 저장 → `python tools/append_krx.py rows.txt --bond 20261215,3.61,3.65`
   (국고채 금리: 금융투자협회 채권정보센터 최종호가수익률 5년·10년)
3. data/krx_market.csv 커밋
