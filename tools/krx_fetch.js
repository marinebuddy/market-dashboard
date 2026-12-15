// KRX 정보데이터시스템(data.krx.co.kr)에 로그인한 탭의 개발자 콘솔에서 실행
// 결과: 날짜별 한 줄 "YYYYMMDD,kospi,kosdaq,vkospi,f5,f10,콜5개,풋5개,개인순매수(억원)"
// 사용: await krxFetch('20261215','20261215')
async function krxFetch(strtDd, endDd) {
  const q = async (o) => (await (await fetch('/comm/bldAttendant/getJsonData.cmd', {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8' },
    body: new URLSearchParams({ locale: 'ko_KR', csvxls_isNo: 'false', strtDd, endDd, ...o }),
  })).json()).output;
  const n = (s) => String(s).replace(/,/g, '');
  const dd = (x) => x.TRD_DD.replace(/\//g, '');
  const map = (rows, f) => Object.fromEntries(rows.map((x) => [dd(x), f(x)]));
  const stock = (i1) => q({ bld: 'dbms/MDC/STAT/standard/MDCSTAT00301', indIdx: i1, indIdx2: '001', share: '2', money: '3' })
    .then((r) => map(r, (x) => n(x.CLSPRC_IDX)));
  const drv = (c, t) => q({ bld: 'dbms/MDC/STAT/standard/MDCSTAT01201', indTpCd: c, idxIndCd: t, idxCd: c, idxCd2: t })
    .then((r) => map(r, (x) => n(x.CLSPRC_IDX)));
  const opt = (cp) => q({ bld: 'dbms/MDC/STAT/standard/MDCSTAT13102', inqTpCd: '2', prtType: 'QTY', prtCheck: 'SU',
    isuCd: 'KR___OPK2I', isuCd2: '', isuOpt: cp, aggBasTpCd: '', prodId: '' })
    .then((r) => map(r, (x) => [x.A07, x.A08, x.A09, x.A12, x.AMT_OR_QTY].map(n).join(',')));
  const ind = q({ bld: 'dbms/MDC/STAT/standard/MDCSTAT02203', mktId: 'STK', inqTpCd: '2', trdVolVal: '2', askBid: '3' })
    .then((r) => map(r, (x) => Math.round(+n(x.TRDVAL9) / 1e8)));
  const [K, Q, V, F5, F10, C, P, I] = await Promise.all([
    stock('1'), stock('2'), drv('1', '300'), drv('D', '896'), drv('1', '309'), opt('C'), opt('P'), ind]);
  return Object.keys(K).sort().map((d) => [d, K[d], Q[d], V[d], F5[d], F10[d], C[d], P[d], I[d]].join(',')).join('\n');
}
