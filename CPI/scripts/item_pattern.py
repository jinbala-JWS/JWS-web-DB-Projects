"""
품목 월 변동 패턴 분류 공용 모듈(2026-12-02). 07 교통에서 먼저 쓰고 전 품목으로 확장했다.

패턴(우선순위 순):
  계단형    무변동월≥70% & 1%↑변동 비율≤0.08   평소 고정, 가끔 한 번 변동(요금·세금·고시가격류)
  계절형    달력월 더미 adj R²≥0.2              특정 달에 반복(신선식품·항공료·의류 등)
  급변형    월SD≥2%                            불규칙하게 크게 출렁
  점프혼재형 무변동월≥25% & 1%↑변동 비율≥0.07    어떤 달은 고정, 어떤 달은 ±1~3% 점프(신차 가격조정 등)
  추세형    그 외                              거의 매월 소폭 변동
  데이터부족 분류 구간 36개월 미만
계단형 세부유형(1%↑ 변동의 달력월 집중도): 정기개정(최빈월 비중≥60%) / 연2회시즌(상위 2개월≥70%) / 비정기 / 상수(1%↑ 변동 없음).
임계값은 경험적 규칙이다(통계 검정 아님). 분류 구간은 CLASSIFY_START 이후, 예측월 직전까지의 데이터만 쓴다.
"""
import pandas as pd

CLASSIFY_START = "2016-01"
KINDS = ["계단형", "계절형", "급변형", "점프혼재형", "추세형", "데이터부족"]


def pattern_stats(hist: pd.Series) -> dict:
    """hist: 월 문자열(YYYY-MM) index 지수 시계열. 분류에 쓴 지표를 모두 반환."""
    s = hist.dropna()
    s = s[s.index >= CLASSIFY_START]
    r = (s.pct_change(fill_method=None) * 100).dropna()
    st = {"관측월수": len(r)}
    if len(r) < 36:
        st["패턴"] = "데이터부족"
        return st
    zero = (r.abs() < 0.005).mean() * 100
    nbig = int((r.abs() >= 1.0).sum())
    m = pd.Series([int(i[5:7]) for i in r.index], index=r.index)
    mu = r.groupby(m).mean()
    denom = ((r - r.mean()) ** 2).sum()
    adj = -1.0
    if denom > 0 and len(mu) == 12:
        r2 = 1 - ((r - m.map(mu)) ** 2).sum() / denom
        adj = 1 - (1 - r2) * (len(r) - 1) / (len(r) - 12)
    sd = r.std()
    bigrate = nbig / len(r)
    if zero >= 70 and bigrate <= 0.08:
        kind = "계단형"
    elif adj >= 0.2:
        kind = "계절형"
    elif sd >= 2:
        kind = "급변형"
    elif zero >= 25 and bigrate >= 0.07:
        kind = "점프혼재형"
    else:
        kind = "추세형"
    top = mu.abs().sort_values(ascending=False).index[:2]
    st.update({"패턴": kind, "무변동월%": round(zero), "월SD%": round(sd, 2), "큰변동횟수": nbig,
               "월더미adjR2": round(adj, 2), "특징월": ",".join(f"{x}월({mu[x]:+.1f})" for x in top),
               "최근12개월%": round((s.iloc[-1] / s.iloc[-13] - 1) * 100, 1) if len(s) > 13 else None})
    # 계단형 보조: 1%↑ 변동의 달력월 집중도로 세부유형을 가른다
    jumps = r[r.abs() >= 1.0]
    st["1%이상변동횟수"] = len(jumps)
    if len(jumps):
        mc = pd.Series([i[5:7] for i in jumps.index]).value_counts()
        st["최빈변동월"] = f"{int(mc.index[0])}월 {int(mc.iloc[0])}/{len(jumps)}"
        st["최근변동월"] = jumps.index[-1]
        if len(jumps) >= 3 and mc.iloc[0] / len(jumps) >= 0.6:
            sub = f"정기개정({int(mc.index[0])}월)"
        elif len(jumps) >= 4 and len(mc) >= 2 and mc.iloc[:2].sum() / len(jumps) >= 0.7:
            sub = f"연2회시즌({int(mc.index[0])}·{int(mc.index[1])}월)"
        else:
            sub = "비정기"
    else:
        sub = "상수(1%↑ 변동 없음)"
    if kind == "계단형":
        st["세부유형"] = sub
    return st


def classify(hist: pd.Series) -> str:
    return pattern_stats(hist)["패턴"]
