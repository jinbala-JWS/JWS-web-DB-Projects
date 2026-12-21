"""
카테고리(대분류 12개) 레벨 하이브리드 결합 로직 — 표준 모듈.

[하이브리드_탑다운_바텀업_백테스트.md](../하이브리드_탑다운_바텀업_백테스트.md)에서
24개월 워크포워드 + Wilcoxon 검정(p<0.05)으로 검증한 결과, "확실히 탑다운이 더
정확한" 카테고리는 04(주택,수도,전기및연료)·06(보건)·09(오락및문화) 3개뿐이었고
(하이브리드 가중MAPE 0.392% vs 순수탑다운 0.436% vs 순수바텀업 0.473% — 하이브리드가
둘 다보다 우수), 나머지 카테고리는 바텀업이 같거나 더 나았다.

이 모듈은 그 결론을 코드화한 것이다. **앞으로의 모든 월별 예측(forecast_*_2026.py류
스크립트)은 카테고리/총지수 단계에서 "탑다운 단독"이나 "바텀업 단독"이 아니라 이
하이브리드 결합을 공식 예측치로 채택한다.**

채택 기준 자체는 [category_method_selection.csv](./category_method_selection.csv)에서
읽어온다 — 매달 데이터가 쌓이면 [backtest_hybrid_category.py](./backtest_hybrid_category.py)를
재실행해 이 CSV를 갱신하면 이 모듈은 자동으로 최신 판정을 반영한다(하드코딩 없음).
"""
import numpy as np
import pandas as pd
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

from fetch_kosis_cpi import MAJOR as LETTER_TO_CAT


def load_hybrid_selection() -> dict:
    """카테고리별 채택방식({대분류명: '탑다운'|'바텀업'})을 백테스트 결과 CSV에서 읽는다."""
    sel = pd.read_csv(SCRIPTS / "category_method_selection.csv", encoding="utf-8-sig")
    return dict(zip(sel["분류"], sel["채택방식"]))


def category_weights() -> pd.Series:
    """CPI_Tier_분류.csv(455개 leaf, 품목코드 첫 글자=대분류)로부터 대분류별 총가중치 산출."""
    tier = pd.read_csv(SCRIPTS.parent / "CPI_Tier_분류.csv", encoding="utf-8-sig")
    tier.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"]
    tier["대분류"] = tier["품목코드"].str[0].map(LETTER_TO_CAT)
    return tier.groupby("대분류")["가중치"].sum()


def official_prev(official: pd.DataFrame, item_col: str, month: str):
    """(총지수, {대분류: 지수}) — month의 공식 지수."""
    s = official.drop_duplicates(subset=item_col, keep="first").set_index(item_col)[month]
    return float(s["0 총지수"]), {c: float(s[c]) for c in LETTER_TO_CAT.values()}


def bottomup_to_category(items_df: pd.DataFrame, pred_col: str, cat_prev: dict, prev_col: str = "직전",
                         code_col: str = "품목코드", weight_col: str = "가중치") -> pd.DataFrame:
    """품목 예측 → 대분류: 공식 직전월 대분류 지수 × Σw·예측 / Σw·직전.

    2025=100 개편 때 바꾼 방식(이전: 지수 수준의 산술+기하 50:50 평균). 2025-01 이후는 품목 가중합이 공식 지수와
    일치하므로 산술 Laspeyres가 정확한 식이고, 그 이전은 옛 가중치 연쇄 구간이라 수준 대신 증가율만 쓴다."""
    df = items_df.dropna(subset=[pred_col, prev_col]).copy()
    df["대분류"] = df[code_col].str[0].map(LETTER_TO_CAT)
    rows = []
    for cat, g in df.groupby("대분류"):
        growth = (g[weight_col] * g[pred_col]).sum() / (g[weight_col] * g[prev_col]).sum()
        rows.append({"분류": cat, "바텀업예측": cat_prev[cat] * growth})
    return pd.DataFrame(rows)


def combine_hybrid(bottomup_by_cat: pd.DataFrame, topdown_by_cat: pd.DataFrame,
                    selection: dict = None) -> pd.DataFrame:
    """
    bottomup_by_cat: 컬럼 [분류, 바텀업예측] (12행, bottomup_to_category() 결과)
    topdown_by_cat: 컬럼 [분류, 탑다운예측] (12행, 대분류만 — 총지수/소분류 제외하고 넘길 것)
    selection: {대분류명: '탑다운'|'바텀업'}, None이면 category_method_selection.csv에서 로드

    반환: [분류, 바텀업예측, 탑다운예측, 채택방식, 최종예측] + 가중치 컬럼
    """
    if selection is None:
        selection = load_hybrid_selection()

    out = bottomup_by_cat.merge(topdown_by_cat, on="분류", how="outer")
    out["채택방식"] = out["분류"].map(selection).fillna("바텀업")  # 판정 없는 카테고리는 기본 바텀업(보수적)
    out["최종예측"] = np.where(out["채택방식"] == "탑다운", out["탑다운예측"], out["바텀업예측"])

    w = category_weights()
    out["가중치"] = out["분류"].map(w)
    return out


def hybrid_total(hybrid_df: pd.DataFrame, total_prev: float, cat_prev: dict) -> float:
    """총지수 = 직전 총지수 × Σ W·대분류예측 / Σ W·대분류직전."""
    prev = hybrid_df["분류"].map(cat_prev)
    return float(total_prev * (hybrid_df["가중치"] * hybrid_df["최종예측"]).sum() / (hybrid_df["가중치"] * prev).sum())
