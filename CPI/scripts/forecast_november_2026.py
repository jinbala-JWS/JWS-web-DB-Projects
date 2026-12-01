"""
2026년 11월 CPI 예측(20일 시점 갱신, 2026-11-25) — 오피넷 MTD를 11/2~11/24(20일)로 확장하고,
R-ONE 10월 실측치(전세 +0.34%/월세 +0.40%, 2026-11-25 한국부동산원 API 직접 조회로 확보)를
1개월 시차 회귀모델에 대입해 "remainder 탑다운"(residual_topdown.py)을 이번 회차부터 반영한다.
backtest_jan_aug_2026.py의 월 파라미터화 부품을 그대로 재사용: 바텀업 458개(품목별
자동선택·이상치보정) -> 게이트 편향보정(직전 6개월 동적) -> 탑다운 -> 하이브리드 결합.
학습데이터는 2026-10 실적(KOSIS OpenAPI, 이미 패널에 반영됨)까지 포함.

상반월(11/11)과의 차이:
1. 오피넷 MTD 5일 -> 20일(11/2~11/24)로 확장.
2. R-ONE 10월 실측치가 발표돼(11/15 전후) rone_vs_cpi_monthly.csv에 10월 포인트를 추가해
   재적합(n=14)했다 — 전세 slope=0.4287 intercept=-0.0093 R²=0.6284, 월세 slope=0.3155
   intercept=0.0273 R²=0.5618. 10월 R-ONE(전세 0.34%/월세 0.40%)을 대입해 11월 전세
   106.836 / 월세 106.503을 예측 -> "04 주택,수도,전기및연료" 카테고리에 remainder
   탑다운(residual_topdown.py)으로 반영.

사용 전 준비: (이미 완료) fetch_kosis_cpi.py 202610, append_opinet_mtd.py 2026-11(20일),
R-ONE 10월 조회 후 rone_vs_cpi_monthly.csv 갱신
"""
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

import forecast_september_2026 as fs
from backtest_jan_aug_2026 import (
    bottom_up_for_month, apply_bias_correction_dynamic, top_down_for_month, blend,
)
from hybrid_category_model import bottomup_to_category, combine_hybrid, hybrid_total, category_weights
from residual_topdown import PULLABLE_ITEMS, residual_topdown_for_category

# 전세·월세 R-ONE 1개월시차 회귀모델(10월 R-ONE 실측 0.34%/0.40% 대입) 예측치.
RONE_FORECAST = {"전세": 106.836, "월세": 106.503}

warnings.filterwarnings("ignore")
SCRIPTS = Path(__file__).resolve().parent
TARGET = "2026-11"
PREV = "2026-10"
YEAR_AGO = "2025-11"


def main():
    panel = pd.read_csv(SCRIPTS / "all_tiers_monthly_panel.csv", encoding="utf-8-sig")
    panel.columns = ["품목코드", "품목명", "가중치", "Tier", "분류근거", "비고"] + list(panel.columns[6:])
    month_cols = sorted([c for c in panel.columns if c[:2] in ("19", "20")])
    assert PREV in month_cols, f"{PREV} 실적이 패널에 없음 - fetch_kosis_cpi.py 먼저 실행"
    opinet_cache = {n: fs.load_opinet_series(f, c) for n, (f, c) in fs.OPINET_REGRESSOR.items()}
    item_selection = fs.load_item_model_selection()
    backtest = pd.read_csv(SCRIPTS / "all_tiers_forecast_vs_actual.csv")

    official = pd.read_csv(SCRIPTS / "cpi_official_monthly_wide.csv", encoding="utf-8-sig")
    item_col = official.columns[0]
    official = official.drop_duplicates(subset=item_col, keep="first")

    bu = bottom_up_for_month(panel, month_cols, opinet_cache, item_selection, TARGET)
    bu = apply_bias_correction_dynamic(bu, TARGET, backtest)
    bu.to_csv(SCRIPTS / "november2026_bottomup_items.csv", index=False, encoding="utf-8-sig")
    n_corr = int((bu.get("보정치", 0) != 0).sum()) if "보정치" in bu else 0
    print(f"편향보정 적용 품목: {n_corr}/{len(bu)}")

    bu_total = blend(bu["pred_corr"].values, bu["가중치"].values)
    td = top_down_for_month(official, item_col, month_cols, TARGET)
    td_total = td.loc[td["분류"] == "총지수", "탑다운예측"].iloc[0]
    td_major = td[td["분류"].str.match(r"^\d\d ")].copy()

    # 탑다운 채택 카테고리 중 전세·월세처럼 R-ONE 실측을 끌어올 수 있는 세부항목은
    # 바텀업(R-ONE 반영치)으로 돌리고, 나머지("remainder")만의 변동률로 탑다운한다.
    panel_series = {
        name: pd.Series(panel.loc[panel["품목명"] == name, month_cols].iloc[0].astype(float).values,
                        index=month_cols)
        for name in RONE_FORECAST
    }
    w_cat = category_weights()
    for cat_label in PULLABLE_ITEMS:
        if not all(n in RONE_FORECAST for n in PULLABLE_ITEMS[cat_label]):
            continue  # 07 교통(연료 pull)은 2026-12-02 추가분 — 11월 당시 계산에는 적용하지 않음(백테스트: backtest_transport_remainder_topdown.py)
        res = residual_topdown_for_category(
            cat_label, official, item_col, month_cols, TARGET, w_cat[cat_label],
            panel_series, RONE_FORECAST, fs.ets_forecast,
        )
        old_val = td_major.loc[td_major["분류"] == cat_label, "탑다운예측"].iloc[0]
        print(f"[{cat_label}] 카테고리전체탑다운 {old_val:.3f} -> remainder+R-ONE재조합 "
              f"{res['탑다운예측']:.3f} (remainder예측 {res['remainder예측']:.3f}, "
              f"remainder가중치 {res['remainder가중치']})")
        td_major.loc[td_major["분류"] == cat_label, "탑다운예측"] = res["탑다운예측"]

    cat_sel = pd.read_csv(SCRIPTS / "category_method_selection.csv", encoding="utf-8-sig")
    hybrid = combine_hybrid(bottomup_to_category(bu, pred_col="pred_corr"), td_major,
                            selection=dict(zip(cat_sel["분류"], cat_sel["채택방식"]))).sort_values("분류")
    hyb_total = hybrid_total(hybrid)

    prev = {r[item_col]: r[PREV] for _, r in official.iterrows()}
    ago = {r[item_col]: r[YEAR_AGO] for _, r in official.iterrows()}
    hybrid["10월실제"] = hybrid["분류"].map(prev)
    hybrid["작년11월"] = hybrid["분류"].map(ago)
    hybrid["전월비%"] = (hybrid["최종예측"] / hybrid["10월실제"] - 1) * 100
    hybrid["전년비%"] = (hybrid["최종예측"] / hybrid["작년11월"] - 1) * 100
    hybrid.to_csv(SCRIPTS / "november2026_hybrid_category.csv", index=False, encoding="utf-8-sig")

    p, a = prev["0 총지수"], ago["0 총지수"]
    rows = [("바텀업", bu_total), ("탑다운", td_total), ("하이브리드(공식)", hyb_total)]
    out = pd.DataFrame([{"방식": n, "11월예측": v, "10월실제": p, "전월비%": (v / p - 1) * 100,
                          "작년11월": a, "전년비%": (v / a - 1) * 100} for n, v in rows])
    out.to_csv(SCRIPTS / "november2026_total_summary.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False))
    print(hybrid[["분류", "채택방식", "최종예측", "전월비%", "전년비%"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
