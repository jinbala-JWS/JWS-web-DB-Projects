"""
전 품목 패턴별 예측 모델 (사용자 규칙 2026-12-02).
  1. 실제 데이터가 있는 항목은 실제 데이터를 쓴다: 휘발유·경유·등유·자동차용LPG·취사용LPG(오피넷 월평균 회귀), 전세·월세(R-ONE).
  2. 패턴이 보이는 항목은 패턴을 적용한다(item_pattern.py 분류): 계단형·계절형 = 같은 달력월 전월비 중앙값,
     점프혼재형 = 직전값 유지, 추세형·데이터부족 = 비계절 감쇠추세 ETS.
  3. 급변형은 직전값을 유지하고, 특별한 기사(요금·보상·정책 등)가 있는 달에만 품목특별이슈_override.csv로 반영한다
     (사용자 결정 2026-12-02: 급변형 동월 변동치 최근치 가중 방식은 백테스트에서 직전값보다 나빠 기각 — 품목_변동패턴_분석.md §9).
  전년 동월 변동치(ly)로 추세형·점프혼재형을 예측하는 방식도 검증했으나 비계절ETS/직전값보다 나빠 기각(§10).
"""
import numpy as np
import pandas as pd

HALF_LIFE_YEARS = 2.0
LOOKBACK_YEARS = 8
RULES = {"계단형": "mchg_med", "계절형": "mchg_med", "급변형": "rw", "점프혼재형": "rw",
         "추세형": "ets_ns", "데이터부족": "ets_ns"}
REAL_DATA_ITEMS = {"휘발유": "오피넷", "경유": "오피넷", "등유": "오피넷", "자동차용LPG": "오피넷", "취사용LPG": "오피넷",
                   "전세": "R-ONE", "월세": "R-ONE"}


def mchg_ew(hist: pd.Series, target: str, half_life: float = HALF_LIFE_YEARS, lookback: int = LOOKBACK_YEARS) -> float:
    """같은 달력월 전월비의 최근치 가중평균으로 target월을 예측(관측 3개 미만이면 직전값)."""
    s = hist.dropna()
    last = float(s.iloc[-1])
    r = s.pct_change(fill_method=None).dropna()
    y0 = int(target[:4])
    r = r[[i[5:7] == target[5:7] and y0 - int(i[:4]) <= lookback for i in r.index]]
    if len(r) < 3:
        return last
    age = np.array([y0 - int(i[:4]) for i in r.index], dtype=float)
    w = 0.5 ** (age / half_life)
    return last * (1 + float((w * r.values).sum() / w.sum()))


# ---------------------------------------------------------------------------------------------
# 운영용 예측 함수: 전 품목 → 대분류 → 총지수
# ---------------------------------------------------------------------------------------------
from pathlib import Path
import warnings

from item_pattern import classify

SCRIPTS = Path(__file__).resolve().parent
OVERRIDE_CSVS = [SCRIPTS / "품목_특별이슈_override.csv", SCRIPTS / "교통_요금개정_override.csv"]
CAT_OF_LETTER = {"A": "01 식료품 및 비주류음료", "B": "02 주류 및 담배", "C": "03 의류 및 신발", "D": "04 주택, 수도, 전기 및 연료",
                 "E": "05 가정용품 및 가사 서비스", "F": "06 보건", "G": "07 교통", "H": "08 통신", "I": "09 오락 및 문화",
                 "J": "10 교육", "K": "11 음식 및 숙박", "L": "12 기타 상품 및 서비스"}
OPINET_ITEMS = ["휘발유", "경유", "등유", "자동차용LPG", "취사용LPG"]


def load_item_overrides(target: str) -> dict:
    """{품목명: CPI품목변동률%} — 해당 월에 적용되는 특별이슈. 두 CSV(품목_특별이슈_override.csv, 교통_요금개정_override.csv)를 합친다.
    변동률은 지역 요금 인상률이 아니라 '전국 CPI 품목지수가 그 달 변할 폭'의 추정치(교통_요금개정 override와 같은 규칙)."""
    out = {}
    for f in OVERRIDE_CSVS:
        if f.exists():
            df = pd.read_csv(f, encoding="utf-8-sig")
            df = df[df["적용월"].astype(str) == target]
            for _, r in df.iterrows():
                out[r["품목명"]] = float(r["CPI품목변동률%"])
    return out


def forecast_items(target: str, panel: pd.DataFrame, official: pd.DataFrame, item_col: str, months: list,
                   opinet_cache: dict, ets_forecast_fn, regression_fn, rone_forecast: dict = None,
                   rules: dict = None, use_overrides: bool = True) -> dict:
    """전 품목 → 대분류 → 총지수 예측. panel: [품목코드, 품목명, 가중치, ..., 월 컬럼들].
    rone_forecast: {'전세': 예측치, '월세': 예측치}(R-ONE 모델 결과). 없으면 두 항목은 비계절ETS로 대체(경고).
    반환: {'품목': DataFrame, '대분류': DataFrame, '총지수': float}."""
    from transport_pattern_model import candidate_forecasts
    rules = rules or RULES
    train = [c for c in months if c < target]
    prev = train[-1]
    ov = load_item_overrides(target) if use_overrides else {}
    rows = []
    for _, r in panel.iterrows():
        n = r["품목명"]
        s = pd.Series(r[months].astype(float).values, index=months)
        h = s[train]
        x_prev = float(h.iloc[-1])
        if n in OPINET_ITEMS:
            ext = opinet_cache[n]
            fc, how, pat = regression_fn(h, ext[ext.index.isin(train)], ext.get(target, np.nan)), "실측(오피넷회귀)", "실측"
        elif n in ("전세", "월세"):
            pat = "실측"
            if rone_forecast and n in rone_forecast:
                fc, how = float(rone_forecast[n]), "실측(R-ONE)"
            else:
                warnings.warn(f"{n}: R-ONE 예측치가 없어 비계절ETS로 대체")
                fc, how = float(ets_forecast_fn(h, is_seasonal=False)), "ETS(R-ONE 없음)"
        else:
            pat = classify(h)
            key = rules.get(pat, "ets_ns")
            fc, how = candidate_forecasts(h, target, ets_forecast_fn)[key], key
        if n in ov and n not in OPINET_ITEMS:
            fc, how = x_prev * (1 + ov[n] / 100), "특별이슈override"
        rows.append({"품목코드": r["품목코드"], "품목명": n, "가중치": float(r["가중치"]), "패턴": pat, "예측기": how,
                     "직전": x_prev, "예측": float(fc)})
    items = pd.DataFrame(rows)
    items["대분류"] = items["품목코드"].str[0].map(CAT_OF_LETTER)
    cats = []
    for cat, g in items.groupby("대분류"):
        growth = (g["가중치"] * g["예측"]).sum() / (g["가중치"] * g["직전"]).sum()
        prev_cat = float(official.loc[official[item_col] == cat, prev].iloc[0])
        cats.append({"분류": cat, "가중치": g["가중치"].sum(), "직전": prev_cat, "예측": prev_cat * growth})
    cats = pd.DataFrame(cats)
    g_tot = (cats["가중치"] * cats["예측"]).sum() / (cats["가중치"] * cats["직전"]).sum()
    prev_tot = float(official.loc[official[item_col] == "0 총지수", prev].iloc[0])
    return {"품목": items, "대분류": cats, "총지수": prev_tot * g_tot}
