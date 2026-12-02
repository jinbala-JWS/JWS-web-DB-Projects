"""
07 교통 비연료 30개 품목의 "변동 패턴별" 품목 단위 예측 모델 (사용자 결정 2026-12-02).

패턴 분류(item_pattern.py, 예측 시점 이전 데이터만 사용):
  (규칙은 item_pattern.py 참고) 계단형 / 계절형 / 급변형 / 점프혼재형(구 '차종형') / 추세형

후보 예측기(품목 시계열 hist → 다음 달 값):
  rw          직전값 유지
  ets_ns      감쇠추세 ETS(비계절)
  ets_s       감쇠추세 ETS(계절, 36개월 이상)
  mchg_mean   직전값 × (1 + 같은 달력월 전월비 최근 8년 평균)
  mchg_med    직전값 × (1 + 같은 달력월 전월비 최근 8년 중앙값)
  drift12     직전값 × (1 + 최근 12개월 평균 전월비)
패턴마다 어떤 예측기를 쓸지는 transport_pattern_model_selection.csv(백테스트로 결정)에 둔다.

07 교통 합산: 연료 3품목(휘발유·경유·LPG)은 오피넷 회귀로 따로 예측하고, 나머지 품목 예측을 합쳐
Σ w·x 가중합의 전월 대비 증가율을 공식 07 지수 직전값에 곱한다(산술 가중합은 공식 07과 수준이 어긋나므로
수준이 아니라 증가율만 사용 — 2026-11 기준 수준 차이 +1.7pt).
특별이슈(교통_요금개정_override.csv)는 해당 월 그 품목의 예측을 "직전월 × (1+변동률)"로 덮어쓴다.
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from residual_topdown import PULLABLE_ITEMS
from transport_overrides import load_overrides, transport_weights
from item_pattern import classify

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
SELECTION_CSV = SCRIPTS / "transport_pattern_model_selection.csv"
FUEL = tuple(PULLABLE_ITEMS["07 교통"])
CLASSIFY_START = "2016-01"
CANDIDATES = ["rw", "ets_ns", "ets_s", "mchg_mean", "mchg_med", "drift12"]


def classify_pattern(name: str, hist: pd.Series) -> str:
    """공용 item_pattern.classify에 위임한다(name은 호환용; 품목명 규칙은 쓰지 않음)."""
    k = classify(hist)
    return "추세형" if k == "데이터부족" else k


def candidate_forecasts(hist: pd.Series, target: str, ets_forecast_fn) -> dict:
    """모든 후보 예측기의 다음 달(target) 예측치."""
    s = hist.dropna()
    last = float(s.iloc[-1])
    out = {"rw": last}
    out["ets_ns"] = float(ets_forecast_fn(s, is_seasonal=False))
    out["ets_s"] = float(ets_forecast_fn(s, is_seasonal=True))
    r = (s.pct_change()).dropna()
    r = r[r.index >= str(int(target[:4]) - 8) + target[4:7]]
    same = r[[i[5:7] == target[5:7] for i in r.index]]
    out["mchg_mean"] = last * (1 + same.mean()) if len(same) >= 3 else last
    out["mchg_med"] = last * (1 + same.median()) if len(same) >= 3 else last
    d12 = s.pct_change().dropna().tail(12).mean()
    out["drift12"] = last * (1 + d12) if pd.notna(d12) else last
    return out


def load_selection() -> dict:
    sel = pd.read_csv(SELECTION_CSV, encoding="utf-8-sig")
    return dict(zip(sel["패턴"], sel["예측기"]))


def transport_pattern_forecast(target: str, official: pd.DataFrame, item_col: str, month_cols_sorted: list,
                               panel: pd.DataFrame, opinet_cache: dict, ets_forecast_fn, regression_fn,
                               selection: dict = None, use_overrides: bool = True,
                               fuel_forecasts: dict = None) -> dict:
    """07 교통을 패턴별 품목 예측으로 합산한 최종값. panel은 [품목코드, 품목명, 가중치, ...월 컬럼] 형태.
    반환: {"탑다운예측"(= 최종 07 예측치), "품목예측": DataFrame, "연료예측", "특별이슈"}"""
    selection = selection or load_selection()
    train = [c for c in month_cols_sorted if c < target]
    prev = train[-1]
    w = transport_weights()
    series = lambda n: pd.Series(panel.loc[panel["품목명"] == n, month_cols_sorted].iloc[0].astype(float).values,
                                 index=month_cols_sorted)
    fuel_fc = {}
    for n in FUEL:
        if fuel_forecasts and n in fuel_forecasts:
            fuel_fc[n] = float(fuel_forecasts[n])
        else:
            ext = opinet_cache[n]
            fuel_fc[n] = regression_fn(series(n)[train], ext[ext.index.isin(train)], ext.get(target, np.nan))
    rows = []
    for n, wi in w.items():
        s = series(n)
        x_prev = float(s[prev])
        if n in FUEL:
            rows.append({"품목": n, "가중치": wi, "패턴": "연료(오피넷회귀)", "예측기": "regression",
                         "직전": x_prev, "예측": fuel_fc[n]})
            continue
        pat = classify_pattern(n, s[train])
        cand = candidate_forecasts(s[train], target, ets_forecast_fn)
        key = selection[pat]
        rows.append({"품목": n, "가중치": wi, "패턴": pat, "예측기": key, "직전": x_prev, "예측": cand[key]})
    df = pd.DataFrame(rows)
    extra = {}
    if use_overrides:
        extra = load_overrides(target, {r["품목"]: r["직전"] for _, r in df.iterrows()})
        for n, (_, fc) in extra.items():
            df.loc[df["품목"] == n, ["예측기", "예측"]] = ["override", fc]
    growth = (df["가중치"] * df["예측"]).sum() / (df["가중치"] * df["직전"]).sum()
    cat_prev = float(official.loc[official[item_col] == "07 교통", prev].iloc[0])
    return {"탑다운예측": cat_prev * growth, "품목예측": df, "연료예측": fuel_fc, "특별이슈": extra}
