"""
탑다운 채택 카테고리 중, R-ONE처럼 "외부 실측 데이터를 끌어올 수 있는" 세부항목이
있는 경우 그 항목만 바텀업(실측 기반)으로 빼고, 나머지("remainder")만의 변동률로
탑다운을 적용하는 모듈. 2026-10-20 대화에서 논의된 방식을 2026-11-01에 코드화했다.

기존 방식: 카테고리(예: "04 주택,수도,전기및연료") 전체 히스토리에 계절ETS를 직접
적합해 탑다운 예측치를 뽑았다 — 이때 전세·월세처럼 R-ONE 선행지표로 꽤 정확하게
예측 가능한 항목의 정보가 카테고리 전체 추세에 희석되어 버린다.

새 방식:
1. 카테고리 히스토리(official, 가중치 W_cat)에서 pullable 항목들(가중치 w_i, 자체
   실측 히스토리 series_i)의 기여분을 제거해 "remainder" 시계열을 역산한다:
       remainder(t) = (cat(t)*W_cat - sum_i(w_i * series_i(t))) / (W_cat - sum_i(w_i))
2. remainder 시계열 자체에 계절ETS(탑다운과 동일한 모델)를 적합해 예측한다.
3. pullable 항목은 각자의 (R-ONE 등 실측 기반) 예측치를 쓰고, remainder 예측치와
   가중평균으로 재조합해 카테고리 최종예측을 만든다.

현재 pullable로 검증된 항목은 "04 주택,수도,전기및연료" 안의 전세·월세
(R-ONE_CPI_전월세_회귀모델.md, 3개월 연속 바텀업 ETS와 0.02%p 이내로 교차검증됨)와,
2026-12-02에 사용자 결정으로 추가한 "07 교통" 안의 휘발유·경유·자동차용LPG(오피넷 월평균
회귀 — 휘발유·경유 월평균은 네이버 증권 OIL_GSL/OIL_LO에서 가져옴, append_opinet_mtd.py)다.
06 보건·09 오락및문화는 아직 이런 실측 pull 가능 항목이 없어 그대로 카테고리 전체
탑다운을 유지한다.

**특별 이슈 반영(extra_pulled)**: 07 교통의 택시·버스·지하철 요금 인상처럼 뉴스로 확인된
이벤트는 transport_overrides.py가 교통_요금개정_override.csv에서 읽어, 해당 월에 그
품목만 remainder에서 추가로 빼서 "직전월 지수 × (1+인상률)"로 고정한다(이벤트가 없는 달은
빈 dict — 평소엔 remainder 탑다운 그대로).
"""
import numpy as np
import pandas as pd

from fetch_kosis_cpi import MAJOR
from transport_overrides import load_overrides

# {카테고리명(official 라벨): 실측으로 따로 예측하는 품목}. 가중치는 패널에서 읽는다(2025=100 개편 때 하드코딩 제거).
PULLABLE_ITEMS = {
    "07 교통": ["휘발유", "경유", "자동차용LPG"],
}
LETTER = {v: k for k, v in MAJOR.items()}


def remainder_index(rest: pd.DataFrame, months: list) -> pd.Series:
    """rest(패널 행들)의 고정가중 연쇄지수. 두 달 모두 값이 있는 품목만으로 증가율을 이어 붙여
    신규 품목(2025-01~)이 들어오는 시점의 계단이 생기지 않게 하고, 마지막 달 수준을 가중평균에 맞춘다."""
    v = rest[months].astype(float).values
    w = rest["가중치"].astype(float).values[:, None]
    ok = ~np.isnan(v[:, 1:]) & ~np.isnan(v[:, :-1])
    g = np.nansum(np.where(ok, w * v[:, 1:], 0), axis=0) / np.nansum(np.where(ok, w * v[:, :-1], 0), axis=0)
    path = np.concatenate([[1.0], np.cumprod(g)])
    last = ~np.isnan(v[:, -1])
    level = (w[last, 0] * v[last, -1]).sum() / w[last, 0].sum()
    return pd.Series(path / path[-1] * level, index=months)


def residual_topdown_for_category(category_label: str, official: pd.DataFrame, item_col: str, months: list,
                                  target: str, panel: pd.DataFrame, pulled_forecasts: dict, ets_forecast_fn,
                                  remainder_seasonal: bool = True) -> dict:
    """pulled_forecasts의 품목은 그 예측치를, 나머지 품목은 연쇄지수에 ETS를 적용해 합친다.
    대분류 = 공식 직전월 지수 × (Σ 새 값의 가중합) / (Σ 직전월 가중합).
    반환: {"탑다운예측", "remainder예측"(지수), "remainder가중치"}"""
    train = [c for c in months if c < target]
    prev = train[-1]
    rows = panel[(panel["품목코드"].str[0] == LETTER[category_label]) & panel[prev].notna()]
    pulled = rows[rows["품목명"].isin(pulled_forecasts)]
    rest = rows[~rows["품목명"].isin(pulled_forecasts)]
    rem = remainder_index(rest, train)
    pred_rem = ets_forecast_fn(rem, is_seasonal=remainder_seasonal)
    w_rem = float(rest["가중치"].sum())
    prev_rem = w_rem * float(rem[prev])
    num = w_rem * pred_rem + sum(w * pulled_forecasts[n] for n, w in zip(pulled["품목명"], pulled["가중치"]))
    den = prev_rem + float((pulled["가중치"] * pulled[prev].astype(float)).sum())
    cat_prev = float(official.loc[official[item_col] == category_label, prev].iloc[0])
    return {"탑다운예측": cat_prev * num / den, "remainder예측": pred_rem, "remainder가중치": w_rem}


def transport_topdown(target: str, official: pd.DataFrame, item_col: str, months: list, panel: pd.DataFrame,
                      opinet_cache: dict, ets_forecast_fn, regression_fn, remainder_seasonal: bool = True,
                      use_overrides: bool = True, fuel_forecasts: dict = None) -> dict:
    """07 교통 remainder 탑다운(2026-12-02 사용자 결정): 휘발유·경유·자동차용LPG는 오피넷 월평균 회귀,
    교통_요금개정_override.csv에 그 달 이벤트가 있는 품목은 직전월 × (1+변동률), 나머지만 계절ETS."""
    cat = "07 교통"
    train = [c for c in months if c < target]
    prev = train[-1]
    series = lambda n: pd.Series(panel.loc[panel["품목명"] == n, months].iloc[0].astype(float).values, index=months)
    fuel_fc = {}
    for n in PULLABLE_ITEMS[cat]:
        if fuel_forecasts and n in fuel_forecasts:
            fuel_fc[n] = float(fuel_forecasts[n])
            continue
        ext = opinet_cache[n]
        fuel_fc[n] = regression_fn(series(n)[train], ext[ext.index.isin(train)], ext.get(target, np.nan))
    extra = {}
    if use_overrides:
        from transport_overrides import transport_weights
        prev_actual = {n: float(series(n)[prev]) for n in transport_weights() if n not in fuel_fc}
        extra = load_overrides(target, prev_actual)
    res = residual_topdown_for_category(cat, official, item_col, months, target, panel,
                                        {**fuel_fc, **{n: fc for n, (_, fc) in extra.items()}},
                                        ets_forecast_fn, remainder_seasonal=remainder_seasonal)
    res["연료예측"], res["특별이슈"] = fuel_fc, extra
    return res
