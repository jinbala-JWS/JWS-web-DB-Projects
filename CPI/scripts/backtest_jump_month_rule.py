"""
점프혼재형 품목의 "월 규칙" 백테스트(사용자 요청 2026-12-02).
규칙: 예측월(target)과 같은 달력월에 과거 1%↑ 변동이 자주(≥3회, 해당 월 관측의 50%↑) 같은 방향(75%↑)으로 있었던 품목은 그 달에만 점프를 반영하고, 아니면 직전값 유지.
  V1  규칙 + 품목 단위 달력월 집중 검정(카이제곱 p<0.05, 변동 10회 이상)을 통과한 품목만, 점프 크기 = 같은 달 전월비 평균(mean)
  V2  규칙만(품목 검정 없음), 점프 크기 = 같은 달 전월비 평균
  V3  규칙만, 점프 크기 = 그 달 1%↑ 변동의 중앙값(점프 자체의 전형적 크기)
모두 예측월 직전까지의 데이터로만 판정(2016-01~). 선택 구간(2022-12~2024-11)·검증 구간(2024-12~2026-11) 구분은 기존 백테스트와 같다.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chisquare, wilcoxon

S = Path(__file__).resolve().parent
c = pd.read_csv(S / "backtest_pattern_all_cache_ly.csv", encoding="utf-8-sig")
p = pd.read_csv(S / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
p.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(p.columns[6:])
months = sorted([x for x in p.columns if x[:2] in ("19", "20")])
SER = {r["품목코드"]: pd.Series(r[months].astype(float).values, index=months) for _, r in p.iterrows()}


def month_rule(hist, target):
    """반환: dict(V1,V2,V3 예측치 또는 None, 지표)."""
    s = hist.dropna()
    s = s[s.index >= "2016-01"]
    r = (s.pct_change(fill_method=None) * 100).dropna()
    last = float(s.iloc[-1])
    mm = pd.Series([int(i[5:7]) for i in r.index], index=r.index)
    big = r[r.abs() >= 1.0]
    bm = pd.Series([int(i[5:7]) for i in big.index], index=big.index)
    cnt = bm.value_counts().reindex(range(1, 13), fill_value=0)
    m = int(target[5:7])
    obs = int((mm == m).sum())
    k = int(cnt[m])
    out = {"V1": None, "V2": None, "V3": None, "k": k, "obs": obs}
    if obs == 0 or k < 3 or k / obs < 0.5:
        return out
    v = big[bm == m]
    up = (v > 0).mean()
    if max(up, 1 - up) < 0.75:
        return out
    mean_f = last * (1 + r[mm == m].mean() / 100)
    jump_f = last * (1 + v.median() / 100)
    out["V2"], out["V3"] = mean_f, jump_f
    if cnt.sum() >= 10 and chisquare(cnt.values).pvalue < 0.05:
        out["V1"] = mean_f
    return out


rows = []
j = c[c["패턴"] == "점프혼재형"]
for _, r in j.iterrows():
    h = SER[r["품목코드"]][[x for x in months if x < r["월"]]]
    o = month_rule(h, r["월"])
    rows.append({"idx": r.name, **{k: o[k] for k in ("V1", "V2", "V3", "k", "obs")}})
m = pd.DataFrame(rows).set_index("idx")
c = c.join(m)
for k in ("V1", "V2", "V3"):
    c[k + "예측"] = np.where(c[k].notna(), c[k], c["rw"])
c.to_csv(S / "backtest_jump_month_rule_cache.csv", index=False, encoding="utf-8-sig")
ms = sorted(c["월"].unique()); SEL, TEST = ms[:24], ms[24:]
J = c[c["패턴"] == "점프혼재형"]
print("=== 점프혼재형 품목 가중 평균절대오차(%) ===")
for nm, mm_ in (("선택", SEL), ("검증", TEST)):
    x = J[J["월"].isin(mm_)]
    f = lambda col: ((x[col] / x["실제"] - 1).abs() * 100 * x["가중치"]).sum() / x["가중치"].sum()
    print(nm, {k: round(f(col), 3) for k, col in [("직전값", "rw"), ("같은달mchg_med", "mchg_med"), ("V1", "V1예측"), ("V2", "V2예측"), ("V3", "V3예측")]})
    for v in ("V1", "V2", "V3"):
        a = x[x[v].notna()]
        if len(a):
            ea = ((a["rw"] / a["실제"] - 1).abs() * 100); eb = ((a[v] / a["실제"] - 1).abs() * 100)
            print(f"  {v}: 적용 {len(a)}건/{len(x)} (품목 {a['품목명'].nunique()}개), 적용건만 직전값 MAE {ea.mean():.3f} → {eb.mean():.3f}, 더 정확 {int((eb < ea).sum())}건 / 더 나쁨 {int((eb > ea).sum())}건")
print("\n검증 구간 적용 품목:", J[J["월"].isin(TEST) & J["V2"].notna()].groupby("품목명").size().to_dict())
