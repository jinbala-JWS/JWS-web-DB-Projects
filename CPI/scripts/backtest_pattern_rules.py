"""
사용자 규칙(2026-12-02) 모델 백테스트: 실측항목=실측, 패턴=패턴 적용, 급변형=과거 동월 변동치 최근치 가중(item_pattern_model.RULES).
backtest_pattern_all_categories.py가 만든 캐시(backtest_pattern_all_cache_ew.csv = 후보 예측치 + 급변형 mchg_ew)를 써서
'규칙 모델'(급변형=mchg_ew 반감기 2년) vs '급변형=직전값 모델' vs 기준(현행 하이브리드)을 같은 검증 구간(2024-12~2026-11)에서 비교한다.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from item_pattern_model import RULES

S = Path(__file__).resolve().parent
CATS = ["01 식료품 및 비주류음료", "02 주류 및 담배", "03 의류 및 신발", "04 주택, 수도, 전기 및 연료", "05 가정용품 및 가사 서비스",
        "06 보건", "07 교통", "08 통신", "09 오락 및 문화", "10 교육", "11 음식 및 숙박", "12 기타 상품 및 서비스"]
c = pd.read_csv(S / "backtest_pattern_all_cache_ew.csv", encoding="utf-8-sig")
ex = pd.read_csv(S / "backtest_pattern_all_excluded.csv", encoding="utf-8-sig")
base = pd.read_csv(S / "backtest_pattern_all_baseline.csv", encoding="utf-8-sig")
off = pd.read_csv(S / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
ic = off.columns[0]
off = off.drop_duplicates(subset=ic, keep="first").set_index(ic)
months = sorted([x for x in off.columns if x[:2] in ("19", "20")])
TEST = sorted(c["월"].unique())[24:]
cm = dict(zip("ABCDEFGHIJKL", CATS))
c["대분류"] = c["품목코드"].str[0].map(cm)
ex["대분류"] = ex["품목코드"].str[0].map(cm)


def pick(r, rules):
    k = rules.get(r["패턴"], "ets_ns")
    return r["ew2"] if k == "mchg_ew" else r[k]


variants = {"규칙모델(급변형=동월가중)": dict(RULES), "급변형=직전값": {**RULES, "급변형": "rw"}}
rows = []
for t in TEST:
    prev = months[months.index(t) - 1]
    ct, et = c[c["월"] == t], ex[ex["월"] == t]
    for cat in CATS:
        cg, eg = ct[ct["대분류"] == cat], et[et["대분류"] == cat]
        rec = {"월": t, "분류": cat, "실제": float(off.loc[cat, t])}
        for k, rules in variants.items():
            pred = np.array([pick(r, rules) for _, r in cg.iterrows()])
            num = (cg["가중치"].values * pred).sum() + (eg["가중치"] * eg["예측"]).sum()
            den = (cg["가중치"].values * cg["직전"].values).sum() + (eg["가중치"] * eg["직전"]).sum()
            rec[k] = float(off.loc[cat, prev]) * num / den
        rows.append(rec)
R = pd.DataFrame(rows).merge(base[["월", "분류", "기준예측", "가중치"]], on=["월", "분류"])
names = ["기준예측"] + list(variants)
for k in names:
    R[f"e_{k}"] = (R[k] / R["실제"] - 1) * 100
R.to_csv(S / "backtest_pattern_rules_category.csv", index=False, encoding="utf-8-sig")
out = []
for cat in CATS:
    g = R[R["분류"] == cat]
    out.append({"분류": cat, **{k: g[f"e_{k}"].abs().mean() for k in names}})
O = pd.DataFrame(out)
O.to_csv(S / "backtest_pattern_rules_category_summary.csv", index=False, encoding="utf-8-sig")
print(O.round(3).to_string(index=False))
tot_act = off.loc["0 총지수", TEST].astype(float)
w = R.groupby("분류")["가중치"].first()
res = {}
for k in names:
    pv = R.pivot_table(index="월", columns="분류", values=k)[CATS]
    prevs = pd.DataFrame({t: [float(off.loc[x, months[months.index(t) - 1]]) for x in CATS] for t in TEST}, index=CATS).T
    growth = (pv * w[CATS]).sum(axis=1) / (prevs * w[CATS]).sum(axis=1)
    pred = growth * pd.Series({t: float(off.loc["0 총지수", months[months.index(t) - 1]]) for t in TEST})
    res[k] = (pred / tot_act - 1) * 100
    print(f"총지수 {k:24s} MAPE {res[k].abs().mean():.4f} bias {res[k].mean():+.4f}")
a, b = res["규칙모델(급변형=동월가중)"].abs(), res["급변형=직전값"].abs()
print("규칙모델 vs 급변형=직전값: 더 정확한 달", int((a < b).sum()), "/24, p=%.3f" % wilcoxon(a, b).pvalue)
a0 = res["기준예측"].abs()
print("규칙모델 vs 기준: 더 정확한 달", int((a < a0).sum()), "/24, p=%.3f" % wilcoxon(a, a0).pvalue)
