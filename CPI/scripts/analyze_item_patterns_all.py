"""
전 품목(458개 중 실측 데이터를 직접 넣는 7개 제외) 월 변동 패턴 분류 — 2026-12-02 사용자 요청.
제외: 휘발유·경유·등유·자동차용LPG·취사용LPG(오피넷 월평균 회귀), 전세·월세(R-ONE).
분류 규칙은 item_pattern.py. 표본 2016-01~2026-11.
출력: item_patterns_all.csv (품목별), item_patterns_by_category.csv (대분류×패턴 개수·가중치)
"""
from pathlib import Path
import pandas as pd
from item_pattern import pattern_stats, KINDS

SCRIPTS = Path(__file__).resolve().parent
EXCLUDE = ["휘발유", "경유", "등유", "자동차용LPG", "취사용LPG", "전세", "월세"]
CATS = {"A": "01 식료품 및 비주류음료", "B": "02 주류 및 담배", "C": "03 의류 및 신발", "D": "04 주택, 수도, 전기 및 연료",
        "E": "05 가정용품 및 가사 서비스", "F": "06 보건", "G": "07 교통", "H": "08 통신", "I": "09 오락 및 문화",
        "J": "10 교육", "K": "11 음식 및 숙박", "L": "12 기타 상품 및 서비스"}

p = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
p.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(p.columns[6:])
months = [c for c in p.columns if c[:2] in ("19", "20")]
rows = []
for _, r in p.iterrows():
    if r["품목명"] in EXCLUDE:
        continue
    st = pattern_stats(pd.Series(r[months].astype(float).values, index=months))
    rows.append({"품목코드": r["품목코드"], "품목명": r["품목명"], "대분류": CATS[r["품목코드"][0]],
                 "가중치": r["가중치"], "Tier": r["Tier"], **st})
d = pd.DataFrame(rows)
d.to_csv(SCRIPTS / "item_patterns_all.csv", index=False, encoding="utf-8-sig")

cnt = d.pivot_table(index="대분류", columns="패턴", values="품목코드", aggfunc="count", fill_value=0).reindex(columns=KINDS, fill_value=0)
wt = d.pivot_table(index="대분류", columns="패턴", values="가중치", aggfunc="sum", fill_value=0).reindex(columns=KINDS, fill_value=0)
cnt.columns = [f"{c}_개수" for c in cnt.columns]; wt.columns = [f"{c}_가중치" for c in wt.columns]
s = pd.concat([cnt, wt], axis=1)
s.to_csv(SCRIPTS / "item_patterns_by_category.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("품목수", len(d), "가중치합", round(d["가중치"].sum(), 1))
print("\n[개수]"); print(cnt.assign(합=cnt.sum(axis=1)).to_string())
print("\n[가중치]"); print(wt.round(1).assign(합=wt.sum(axis=1).round(1)).to_string())
tot = d.groupby("패턴")["가중치"].agg(["count", "sum"]).reindex(KINDS)
tot["가중치%"] = (tot["sum"] / d["가중치"].sum() * 100).round(1)
print("\n[전체]"); print(tot.to_string())
print("\n[Tier × 패턴 개수]"); print(pd.crosstab(d["Tier"], d["패턴"]).reindex(columns=KINDS, fill_value=0).to_string())
