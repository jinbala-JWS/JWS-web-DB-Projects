"""점프혼재형 29개 품목의 1%↑ 변동이 특정 달력월에 몰리는지 확인(2016-01~2026-11). 결과: jump_month_concentration.csv
집중p = 12개월 균등분포 가정 카이제곱(변동 10회 이상일 때만). 표본이 작고 29개를 동시에 보므로 참고용(다중비교 보정 안 함)."""
import pandas as pd, numpy as np
from pathlib import Path
from scipy.stats import chisquare
S = Path(__file__).resolve().parent
d = pd.read_csv(S / "item_patterns_all.csv", encoding="utf-8-sig")
p = pd.read_csv(S / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
p.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(p.columns[6:])
months = [c for c in p.columns if c[:2] in ("19", "20")]
rows = []
for _, r in d[d["패턴"] == "점프혼재형"].sort_values("가중치", ascending=False).iterrows():
    s = pd.Series(p.loc[p["품목코드"] == r["품목코드"], months].iloc[0].astype(float).values, index=months)
    ch = (s[s.index >= "2016-01"].dropna().pct_change() * 100).dropna()
    big = ch[ch.abs() >= 1.0]
    mc = pd.Series([int(i[5:7]) for i in big.index]).value_counts().reindex(range(1, 13), fill_value=0)
    n = int(mc.sum()); top = mc.sort_values(ascending=False)
    sg = []
    for m in top.head(2).index:
        v = big[[int(i[5:7]) == m for i in big.index]]
        sg.append(f"{m}월({(v > 0).sum()}↑/{(v < 0).sum()}↓ 평균{v.mean():+.1f}%)")
    rows.append({"품목": r["품목명"], "가중치": r["가중치"], "1%이상변동": n, "상위월": ", ".join(f"{m}월 {c}회" for m, c in top.head(3).items()),
                 "상위2월비중%": round(top.head(2).sum() / n * 100), "집중p": round(chisquare(mc.values).pvalue, 3) if n >= 10 else None,
                 "부호": " ".join(sg)})
o = pd.DataFrame(rows)
o.to_csv(S / "jump_month_concentration.csv", index=False, encoding="utf-8-sig")
print(o.to_string(index=False))
