"""krx_fetch.js 결과(여러 줄)를 data/krx_market.csv에 합치기
사용: python tools/append_krx.py rows.txt [--bond 20261215,3.61,3.65 ...]
  rows.txt : krxFetch() 출력 그대로 붙여넣은 파일
  --bond   : 날짜,국고5년,국고10년 (금융투자협회 최종호가수익률)
같은 날짜가 이미 있으면 새 값으로 덮어씀 (국고채 값은 새로 주지 않으면 기존 값 유지)
"""
import sys
from pathlib import Path

import pandas as pd

CSV = Path(__file__).resolve().parent.parent / "data" / "krx_market.csv"
COLS = ["date", "kospi", "kosdaq", "vkospi", "f5", "f10",
        "call_inst", "call_corp", "call_ind", "call_frgn", "call_total",
        "put_inst", "put_corp", "put_ind", "put_frgn", "put_total", "ind_net"]


def main():
    args = sys.argv[1:]
    bonds = {}
    if "--bond" in args:
        i = args.index("--bond")
        for b in args[i + 1:]:
            d, y5, y10 = b.split(",")
            bonds[pd.Timestamp(d)] = (float(y5), float(y10))
        args = args[:i]

    df = pd.read_csv(CSV, parse_dates=["date"]).set_index("date")
    if args:
        rows = [l.strip().split(",") for l in Path(args[0]).read_text().splitlines() if l.strip()]
        new = pd.DataFrame(rows, columns=COLS)
        new["date"] = pd.to_datetime(new["date"], format="%Y%m%d")
        new = new.set_index("date").apply(pd.to_numeric, errors="coerce")
        for d, r in new.iterrows():
            for c in new.columns:
                df.loc[d, c] = r[c]
    for d, (y5, y10) in bonds.items():
        df.loc[d, ["y5", "y10"]] = [y5, y10]
    df = df.sort_index()
    df.reset_index().to_csv(CSV, index=False, date_format="%Y-%m-%d")
    miss = df[df[["y5", "y10"]].isna().any(axis=1)].index.strftime("%Y-%m-%d").tolist()
    print(f"저장 완료: {len(df)}행, 마지막 {df.index[-1]:%Y-%m-%d}")
    if miss:
        print("국고채 금리 비어 있는 날:", ", ".join(miss))


if __name__ == "__main__":
    main()
