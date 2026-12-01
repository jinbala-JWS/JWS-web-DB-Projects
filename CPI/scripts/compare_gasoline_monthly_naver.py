"""
네이버 증권 휘발유(OIL_GSL, 출처=오피넷) 일별 시계열의 월평균 vs 오피넷 월평균(raw_opinet_gasoline_diesel_kerosene.tsv 보통휘발유)
월평균·전월비 비교. 네이버 API는 2008-04-15부터 제공한다.
주의: tsv의 최근 몇 달(2026-08~11)은 부분월 평균이라 네이버 전체월 평균과 기간이 다르다.
사용: python compare_gasoline_monthly_naver.py  -> gasoline_monthly_naver_vs_opinet.csv
"""
import re
from pathlib import Path
import pandas as pd
import requests

SCRIPTS = Path(__file__).resolve().parent
H = {"User-Agent": "Mozilla/5.0", "Referer": "https://stock.naver.com/"}

rows, page = [], 1
while True:
    r = requests.get(f"https://api.stock.naver.com/marketindex/energy/OIL_GSL/prices?page={page}&pageSize=40",
                     headers=H, timeout=20).json()
    if not r:
        break
    rows += r
    page += 1
nv = pd.DataFrame(rows)
nv["date"] = pd.to_datetime(nv["localTradedAt"].str[:10])
nv["naver"] = nv["closePrice"].str.replace(",", "").astype(float)
nv = nv[["date", "naver"]].drop_duplicates("date")
nm = nv.groupby(nv["date"].dt.strftime("%Y-%m"))["naver"].agg(["mean", "count"]).rename(columns={"mean": "naver", "count": "n_naver"})

op = []
for line in open(SCRIPTS / "raw_opinet_gasoline_diesel_kerosene.tsv", encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    m = re.match(r"(\d{4})년(\d{2})월", p[0])
    if m and len(p) > 2:
        try:
            op.append((f"{m[1]}-{m[2]}", float(p[2].replace(",", "")), p[0]))
        except ValueError:
            pass
op = pd.DataFrame(op, columns=["ym", "opinet", "label"]).set_index("ym")

d = nm.join(op, how="inner")
d["diff"] = d["naver"] - d["opinet"]
d["diff%"] = d["diff"] / d["opinet"] * 100
d["naver_mom%"] = d["naver"].pct_change() * 100
d["opinet_mom%"] = d["opinet"].pct_change() * 100
d["mom_gap_pp"] = d["naver_mom%"] - d["opinet_mom%"]
d.to_csv(SCRIPTS / "gasoline_monthly_naver_vs_opinet.csv", encoding="utf-8-sig")
core = d.loc["2010-01":"2026-07"]
print(f"{len(d)}개월 {d.index.min()}~{d.index.max()} | 2010-01~2026-07 월평균차 MAE {core['diff'].abs().mean():.3f}원 "
      f"최대 {core['diff'].abs().max():.2f}원 | 전월비 차이 MAE {core['mom_gap_pp'].abs().mean():.3f}%p 최대 {core['mom_gap_pp'].abs().max():.3f}%p")
