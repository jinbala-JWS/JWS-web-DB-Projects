"""
07 교통 비연료 30개 품목의 월 변동 패턴 분류 (표본 2016-01~2026-11).
지표: 무변동월비중(|전월비|<0.005%), 월SD, 큰변동(|전월비|>=1%) 횟수, 월더미 adj R2(달력월 계절성).
분류 규칙(임계값은 경험적, 이 자료 보기 위한 것이지 통계적 검정 아님):
  계단형   무변동월비중>=70 & 큰변동<=10   (평소 고정, 가끔 한 번 변동)
  계절형   월더미 adjR2>=0.2               (특정 달에 반복)
  급변형   월SD>=2                        (불규칙하게 크게 출렁)
  차종형   승용차류·전기동력차             (신차 가격조정으로 무변동·점프 혼재)
  추세형   그 외                           (거의 매월 소폭 변동)
출력: transport_item_patterns.csv
"""
from pathlib import Path
import pandas as pd

CPI = Path(__file__).resolve().parent.parent
FUEL = ["휘발유", "경유", "자동차용LPG"]
p = pd.read_csv(CPI / "scripts" / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
cols = [c for c in p.columns if c[:2] == "20" and c[4] == "-"]
g = p[p["품목코드"].str.startswith("G") & ~p["품목명"].isin(FUEL)].set_index("품목명")
S = g[cols].T.astype(float)
S.index = pd.PeriodIndex(S.index, freq="M")
S = S.loc["2016-01":]
R = (S.pct_change() * 100).iloc[1:]

rows = []
for nm in S.columns:
    r = R[nm].dropna()
    zero = (r.abs() < 0.005).mean() * 100
    nbig = int((r.abs() >= 1.0).sum())
    m = pd.Series(r.index.month, index=r.index)
    mu = r.groupby(m).mean()
    r2 = 1 - ((r - m.map(mu)) ** 2).sum() / ((r - r.mean()) ** 2).sum()
    k = len(r)
    adj = 1 - (1 - r2) * (k - 1) / (k - 12)
    sd = r.std()
    if zero >= 70 and nbig <= 10:
        kind = "계단형"
    elif adj >= 0.2:
        kind = "계절형"
    elif sd >= 2:
        kind = "급변형"
    elif nm.endswith("승용차") or nm == "전기동력차":
        kind = "차종형"
    else:
        kind = "추세형"
    top = mu.abs().sort_values(ascending=False).index[:2]
    ev = r[r.abs() >= 2.0]
    rows.append({
        "품목": nm, "가중치": g.loc[nm, "가중치"], "유형": kind,
        "무변동월비중%": round(zero), "월SD%": round(sd, 2), "큰변동횟수": nbig,
        "월더미adjR2": round(adj, 2),
        "특징월": ",".join(f"{x}월({mu[x]:+.1f})" for x in top),
        "최근12개월%": round((S[nm].iloc[-1] / S[nm].iloc[-13] - 1) * 100, 1),
        "2%이상 변동월": " ".join(f"{i}({v:+.0f})" for i, v in ev.items()) if kind == "계단형" else "",
    })
d = pd.DataFrame(rows)
order = {"계단형": 0, "계절형": 1, "급변형": 2, "차종형": 3, "추세형": 4}
d = d.sort_values(["유형", "가중치"], key=lambda s: s.map(order) if s.name == "유형" else -s)
d.to_csv(CPI / "scripts" / "transport_item_patterns.csv", index=False, encoding="utf-8-sig")
print(d.drop(columns=["2%이상 변동월"]).to_string(index=False))
print(d.groupby("유형")["가중치"].agg(["count", "sum"]))
for _, x in d[d["유형"] == "계단형"].iterrows():
    print(x["품목"], x["2%이상 변동월"])
