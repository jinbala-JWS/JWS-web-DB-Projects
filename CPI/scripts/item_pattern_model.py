"""
전 품목 패턴별 예측 모델 (사용자 규칙 2026-12-02).
  1. 실제 데이터가 있는 항목은 실제 데이터를 쓴다: 휘발유·경유·등유·자동차용LPG·취사용LPG(오피넷 월평균 회귀), 전세·월세(R-ONE).
  2. 패턴이 보이는 항목은 패턴을 적용한다(item_pattern.py 분류): 계단형·계절형 = 같은 달력월 전월비 중앙값,
     점프혼재형 = 직전값 유지, 추세형·데이터부족 = 비계절 감쇠추세 ETS.
  3. 급변형은 과거 같은 달의 변동치를 최근치에 가중해서 예측한다: 직전값 × (1 + Σ w·r / Σ w),
     r = 과거 같은 달력월의 전월비(최근 8년), w = 0.5^(경과연수/반감기).
"""
import numpy as np
import pandas as pd

HALF_LIFE_YEARS = 2.0
LOOKBACK_YEARS = 8
RULES = {"계단형": "mchg_med", "계절형": "mchg_med", "급변형": "mchg_ew", "점프혼재형": "rw",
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
